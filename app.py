"""Interface web (Gradio) para gerenciar o Colab 3D Studio MCP diretamente no navegador."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr

DEFAULT_WORKER_REF = os.environ.get("COLAB_3D_WORKER_REF", "v1.0.0")
DEFAULT_OUTPUT_DIR = os.environ.get("COLAB_3D_OUTPUT_DIR", "/content/colab-3d-outputs")
DEFAULT_WORKER_PATH = Path(os.environ.get("COLAB_3D_WORKER_PATH", "/content/colab_3d_remote_worker.py"))

MODELS = [
    "hunyuan3d-2mini",
    "hunyuan3d-2",
    "trellis",
    "triposr",
    "instantmesh",
    "demo",
    "custom",
]
DEMO_SHAPES = ["ring", "earplug", "clock", "gem", "torus"]
STUDIO_PRESETS = ["dark_obsidian", "warm_japandi", "studio_white", "cyber_rim", "transparent"]
MESH_FORMATS = ["glb", "obj", "stl"]


def load_worker(
    worker_module: Any = None,
    worker_ref: str = DEFAULT_WORKER_REF,
    worker_path: Path = DEFAULT_WORKER_PATH,
) -> Any:
    """Retorna o módulo remote_worker já carregado ou baixa do GitHub se necessário."""
    if worker_module is not None:
        return worker_module

    if "colab_3d_remote_worker" in sys.modules:
        return sys.modules["colab_3d_remote_worker"]

    if not worker_path.is_file():
        url = (
            f"https://raw.githubusercontent.com/juliusyolo/colab-3d-studio-mcp/"
            f"{worker_ref}/src/colab_3d_studio/remote_worker.py"
        )
        worker_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, worker_path)

    spec = importlib.util.spec_from_file_location("colab_3d_remote_worker", str(worker_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Não foi possível carregar o worker em {worker_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["colab_3d_remote_worker"] = mod
    spec.loader.exec_module(mod)
    return mod


def _pretty_json(data: Dict[str, Any]) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False)


def _resolve_mesh_input(uploaded_file: Optional[str], url_or_path: str, last_mesh: Optional[str]) -> str:
    if url_or_path and url_or_path.strip():
        return url_or_path.strip()
    if uploaded_file:
        return uploaded_file
    if last_mesh and Path(last_mesh).is_file():
        return last_mesh
    raise ValueError("Envie um arquivo .glb/.obj/.stl, informe uma URL/caminho ou gere um modelo antes.")


def build_app(worker_module: Any = None, output_dir: str = DEFAULT_OUTPUT_DIR) -> gr.Blocks:
    worker = load_worker(worker_module)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    state_last_mesh: Dict[str, Optional[str]] = {"path": None}

    def action_image_to_mesh(
        model: str,
        custom_model_id: str,
        demo_shape: str,
        image_file: Optional[str],
        image_url: str,
        output_name: str,
        output_format: str,
        also_obj: bool,
        also_stl: bool,
        enable_texture: bool,
        steps: int,
        guidance_scale: float,
        octree_resolution: int,
        seed: int,
        normalize_mesh: bool,
        target_faces: int,
        render_turntable: bool,
        studio_preset: str,
        qc_sheet: bool,
    ) -> Tuple[Optional[str], Optional[str], Optional[str], List[str], str, str]:
        try:
            image_input = image_url.strip() if image_url and image_url.strip() else image_file
            if model != "demo" and not image_input:
                raise ValueError("Envie uma imagem ou informe uma URL pública (ou selecione o preset 'demo').")

            safe_name = (output_name or "asset_3d").strip().replace(" ", "_")
            output_mesh = str(out_dir / f"{safe_name}.{output_format}")

            also_fmts: List[str] = []
            if also_obj and output_format != "obj":
                also_fmts.append("obj")
            if also_stl and output_format != "stl":
                also_fmts.append("stl")

            params: Dict[str, Any] = {
                "demo_shape": demo_shape,
                "texture": bool(enable_texture),
                "steps": int(steps),
                "guidance_scale": float(guidance_scale),
                "octree_resolution": int(octree_resolution),
                "seed": int(seed),
                "normalize_mesh": bool(normalize_mesh),
                "render_turntable": bool(render_turntable),
                "studio_preset": studio_preset,
                "qc_sheet": bool(qc_sheet),
                "also_export_formats": also_fmts,
            }
            if target_faces and int(target_faces) > 0:
                params["target_faces"] = int(target_faces)
            if model == "custom" and custom_model_id.strip():
                params["model_id"] = custom_model_id.strip()

            result = worker.run_job(
                {
                    "action": "image_to_mesh",
                    "job_id": uuid.uuid4().hex[:8],
                    "model": model,
                    "image_path": image_input,
                    "output_path": output_mesh,
                    "params": params,
                }
            )

            mesh_path = result["output_path"]
            state_last_mesh["path"] = mesh_path
            files_out = [mesh_path] + list((result.get("extra_exports") or {}).values())
            qc_path = result.get("qc_sheet_path")
            tt_path = result.get("turntable_path")
            if qc_path:
                files_out.append(qc_path)
            if tt_path:
                files_out.append(tt_path)

            summary = {
                "ok": True,
                "output_path": mesh_path,
                "file_size_bytes": result.get("file_size_bytes"),
                "extra_exports": result.get("extra_exports"),
                "mesh_stats": (result.get("metadata") or {}).get("mesh_stats"),
                "elapsed_seconds": result.get("elapsed_seconds"),
            }
            return mesh_path, qc_path, tt_path, files_out, mesh_path, _pretty_json(summary)
        except Exception as exc:
            return None, None, None, [], state_last_mesh["path"] or "", _pretty_json({"ok": False, "error": str(exc)})

    def action_turntable(
        uploaded_mesh: Optional[str],
        mesh_url: str,
        preset: str,
        width: int,
        height: int,
        fps: int,
        duration: float,
        elevation_deg: float,
        fov_deg: float,
        camera_distance: float,
        clockwise: bool,
        crf: int,
        qc_sheet: bool,
    ) -> Tuple[Optional[str], Optional[str], List[str], str]:
        try:
            mesh_in = _resolve_mesh_input(uploaded_mesh, mesh_url, state_last_mesh["path"])
            ext = ".webm" if preset == "transparent" else ".mp4"
            stem = Path(mesh_in.split("?")[0]).stem or "mesh"
            tt_out = str(out_dir / f"{stem}_{preset}_turntable{ext}")

            res = worker.run_job(
                {
                    "action": "render_turntable",
                    "job_id": uuid.uuid4().hex[:8],
                    "mesh_path": mesh_in,
                    "output_path": tt_out,
                    "params": {
                        "studio_preset": preset,
                        "width": int(width),
                        "height": int(height),
                        "fps": int(fps),
                        "duration": float(duration),
                        "elevation_deg": float(elevation_deg),
                        "fov_deg": float(fov_deg),
                        "camera_distance": float(camera_distance),
                        "clockwise": bool(clockwise),
                        "crf": int(crf),
                        "qc_sheet": bool(qc_sheet),
                    },
                }
            )
            video_path = res["output_path"]
            qc_path = res.get("qc_sheet_path")
            files_out = [video_path] + ([qc_path] if qc_path else [])
            return video_path, qc_path, files_out, _pretty_json(
                {
                    "ok": True,
                    "output_path": video_path,
                    "file_size_bytes": res.get("file_size_bytes"),
                    "qc_sheet_path": qc_path,
                    "elapsed_seconds": res.get("elapsed_seconds"),
                }
            )
        except Exception as exc:
            return None, None, [], _pretty_json({"ok": False, "error": str(exc)})

    def action_multiview(
        uploaded_mesh: Optional[str],
        mesh_url: str,
        angles_str: str,
        elevation_deg: float,
        preset: str,
        width: int,
        height: int,
        render_depth: bool,
        render_normals: bool,
        contact_sheet: bool,
    ) -> Tuple[Optional[str], List[str], str]:
        try:
            mesh_in = _resolve_mesh_input(uploaded_mesh, mesh_url, state_last_mesh["path"])
            angles = [float(a.strip()) for a in angles_str.split(",") if a.strip()]
            stem = Path(mesh_in.split("?")[0]).stem or "mesh"
            mv_dir = str(out_dir / f"{stem}_multiview")

            res = worker.run_job(
                {
                    "action": "render_multiview",
                    "job_id": uuid.uuid4().hex[:8],
                    "mesh_path": mesh_in,
                    "output_dir": mv_dir,
                    "params": {
                        "angles": angles,
                        "elevation_deg": float(elevation_deg),
                        "studio_preset": preset,
                        "width": int(width),
                        "height": int(height),
                        "render_depth": bool(render_depth),
                        "render_normals": bool(render_normals),
                        "contact_sheet": bool(contact_sheet),
                    },
                }
            )
            gallery: List[str] = []
            for key in ("views", "depth_maps", "normal_maps"):
                items = res.get(key) or []
                gallery.extend([p for p in items if isinstance(p, str) and Path(p).is_file()])
            return res.get("contact_sheet_path"), gallery, _pretty_json(
                {
                    "ok": True,
                    "views": res.get("views"),
                    "depth_maps": res.get("depth_maps"),
                    "normal_maps": res.get("normal_maps"),
                    "contact_sheet_path": res.get("contact_sheet_path"),
                    "elapsed_seconds": res.get("elapsed_seconds"),
                }
            )
        except Exception as exc:
            return None, [], _pretty_json({"ok": False, "error": str(exc)})

    def action_optimize(
        uploaded_mesh: Optional[str],
        mesh_url: str,
        fmt: str,
        center: bool,
        ground: bool,
        normalize_scale: bool,
        target_size: float,
        target_faces: int,
        recompute_normals: bool,
    ) -> Tuple[Optional[str], Optional[str], str, str]:
        try:
            mesh_in = _resolve_mesh_input(uploaded_mesh, mesh_url, state_last_mesh["path"])
            stem = Path(mesh_in.split("?")[0]).stem or "mesh"
            opt_out = str(out_dir / f"{stem}_optimized.{fmt}")

            res = worker.run_job(
                {
                    "action": "optimize_glb",
                    "job_id": uuid.uuid4().hex[:8],
                    "mesh_path": mesh_in,
                    "output_path": opt_out,
                    "params": {
                        "center": bool(center),
                        "ground": bool(ground),
                        "normalize_scale": bool(normalize_scale),
                        "target_size": float(target_size),
                        "target_faces": int(target_faces) if target_faces and int(target_faces) > 0 else None,
                        "recompute_normals": bool(recompute_normals),
                    },
                }
            )
            out_path = res["output_path"]
            state_last_mesh["path"] = out_path
            return out_path, out_path, out_path, _pretty_json(res)
        except Exception as exc:
            return None, None, state_last_mesh["path"] or "", _pretty_json({"ok": False, "error": str(exc)})

    def action_list_files() -> Tuple[str, Optional[str]]:
        files = sorted(p for p in out_dir.rglob("*") if p.is_file())
        if not files:
            return f"Nenhum arquivo encontrado em {out_dir}.", None
        lines = [f"{p.relative_to(out_dir)} ({p.stat().st_size / 1024:.1f} KB)" for p in files]
        return "\n".join(lines), None

    def action_zip_outputs() -> Tuple[str, Optional[str]]:
        files = sorted(p for p in out_dir.rglob("*") if p.is_file())
        if not files:
            return "Nenhum arquivo para compactar.", None
        zip_path = shutil.make_archive("/content/colab_3d_studio_outputs", "zip", str(out_dir))
        return f"ZIP criado com {len(files)} arquivo(s): {zip_path}", zip_path

    def action_probe() -> str:
        return _pretty_json(worker.run_job({"action": "probe"}))

    def action_clear_cache() -> str:
        return _pretty_json(worker.run_job({"action": "clear_cache"}))

    with gr.Blocks(title="Colab 3D Studio") as demo:
        gr.Markdown(
            f"# 🎨 Colab 3D Studio — Painel Web\n"
            f"Gerencie geração **Image-to-3D**, **Turntable 360°**, **Multi-View (Depth/Normals)** e **Otimização de Malha** "
            f"diretamente na GPU do Google Colab.\n\n"
            f"**Diretório de saída:** `{out_dir}`"
        )
        last_mesh_box = gr.Textbox(
            label="Última malha ativa (usada automaticamente se nenhum arquivo for enviado nas abas seguintes)",
            value="",
            interactive=False,
        )

        with gr.Tabs():
            with gr.Tab("1. Image-to-3D"):
                with gr.Row():
                    with gr.Column(scale=1):
                        i2m_model = gr.Dropdown(MODELS, value="hunyuan3d-2mini", label="Modelo")
                        i2m_custom_id = gr.Textbox(label="Custom HF Repo ID (se Modelo = custom)", placeholder="org/repo")
                        i2m_demo_shape = gr.Dropdown(DEMO_SHAPES, value="ring", label="Forma (se Modelo = demo)")
                        i2m_image = gr.Image(type="filepath", label="Imagem de entrada (upload)")
                        i2m_url = gr.Textbox(label="Ou URL pública da imagem", placeholder="https://...")
                        i2m_name = gr.Textbox(value="meu_asset_3d", label="Nome do arquivo de saída")
                        with gr.Row():
                            i2m_fmt = gr.Dropdown(MESH_FORMATS, value="glb", label="Formato")
                            i2m_also_obj = gr.Checkbox(value=False, label="Exportar também .obj")
                            i2m_also_stl = gr.Checkbox(value=False, label="Exportar também .stl")
                        with gr.Accordion("Parâmetros avançados", open=False):
                            i2m_tex = gr.Checkbox(value=True, label="Textura PBR")
                            i2m_steps = gr.Slider(1, 75, value=20, step=1, label="Steps")
                            i2m_guidance = gr.Slider(1.0, 15.0, value=5.0, step=0.5, label="Guidance Scale")
                            i2m_octree = gr.Slider(64, 512, value=256, step=32, label="Octree Resolution")
                            i2m_seed = gr.Number(value=42, precision=0, label="Seed")
                            i2m_norm = gr.Checkbox(value=True, label="Normalizar malha (Y=0)")
                            i2m_faces = gr.Number(value=0, precision=0, label="Target Faces (0 = sem decimação)")
                        with gr.Row():
                            i2m_tt = gr.Checkbox(value=True, label="Gerar Turntable 360°")
                            i2m_preset = gr.Dropdown(STUDIO_PRESETS, value="dark_obsidian", label="Preset de estúdio")
                            i2m_qc = gr.Checkbox(value=True, label="QC Contact Sheet")
                        i2m_btn = gr.Button("🚀 Gerar Modelo 3D", variant="primary")
                    with gr.Column(scale=1):
                        i2m_3d = gr.Model3D(label="Preview 3D interativo")
                        i2m_qc_img = gr.Image(label="QC Contact Sheet")
                        i2m_video = gr.Video(label="Turntable 360°")
                        i2m_files = gr.File(label="Arquivos gerados", file_count="multiple")
                        i2m_log = gr.Code(language="json", label="Status / Estatísticas")

                i2m_btn.click(
                    action_image_to_mesh,
                    inputs=[
                        i2m_model, i2m_custom_id, i2m_demo_shape, i2m_image, i2m_url,
                        i2m_name, i2m_fmt, i2m_also_obj, i2m_also_stl, i2m_tex,
                        i2m_steps, i2m_guidance, i2m_octree, i2m_seed, i2m_norm,
                        i2m_faces, i2m_tt, i2m_preset, i2m_qc,
                    ],
                    outputs=[i2m_3d, i2m_qc_img, i2m_video, i2m_files, last_mesh_box, i2m_log],
                )

            with gr.Tab("2. Turntable 360°"):
                with gr.Row():
                    with gr.Column(scale=1):
                        tt_upload = gr.File(label="Upload .glb / .obj / .stl (opcional)", file_types=[".glb", ".obj", ".stl"], type="filepath")
                        tt_url = gr.Textbox(label="Ou URL/caminho da malha", placeholder="Deixe vazio para usar a última malha ativa")
                        tt_preset = gr.Dropdown(STUDIO_PRESETS, value="warm_japandi", label="Preset de estúdio")
                        with gr.Row():
                            tt_w = gr.Number(value=768, precision=0, label="Largura")
                            tt_h = gr.Number(value=768, precision=0, label="Altura")
                            tt_fps = gr.Number(value=24, precision=0, label="FPS")
                        with gr.Row():
                            tt_dur = gr.Number(value=4.0, label="Duração (s)")
                            tt_elev = gr.Number(value=18.0, label="Elevação (°)")
                            tt_fov = gr.Number(value=35.0, label="FOV (°)")
                        with gr.Row():
                            tt_dist = gr.Number(value=2.6, label="Distância da câmera")
                            tt_crf = gr.Slider(10, 35, value=18, step=1, label="CRF")
                        with gr.Row():
                            tt_cw = gr.Checkbox(value=False, label="Sentido horário")
                            tt_qc = gr.Checkbox(value=True, label="QC Contact Sheet")
                        tt_btn = gr.Button("🎬 Renderizar Turntable 360°", variant="primary")
                    with gr.Column(scale=1):
                        tt_video = gr.Video(label="Vídeo Turntable")
                        tt_qc_img = gr.Image(label="QC Contact Sheet")
                        tt_files = gr.File(label="Arquivos", file_count="multiple")
                        tt_log = gr.Code(language="json", label="Status")

                tt_btn.click(
                    action_turntable,
                    inputs=[tt_upload, tt_url, tt_preset, tt_w, tt_h, tt_fps, tt_dur, tt_elev, tt_fov, tt_dist, tt_cw, tt_crf, tt_qc],
                    outputs=[tt_video, tt_qc_img, tt_files, tt_log],
                )

            with gr.Tab("3. Multi-View + Depth/Normals"):
                with gr.Row():
                    with gr.Column(scale=1):
                        mv_upload = gr.File(label="Upload .glb / .obj / .stl (opcional)", file_types=[".glb", ".obj", ".stl"], type="filepath")
                        mv_url = gr.Textbox(label="Ou URL/caminho da malha")
                        mv_angles = gr.Textbox(value="0,45,90,135,180,225,270,315", label="Ângulos azimute (separados por vírgula)")
                        mv_preset = gr.Dropdown(STUDIO_PRESETS, value="studio_white", label="Preset de estúdio")
                        with gr.Row():
                            mv_elev = gr.Number(value=15.0, label="Elevação (°)")
                            mv_w = gr.Number(value=768, precision=0, label="Largura")
                            mv_h = gr.Number(value=768, precision=0, label="Altura")
                        with gr.Row():
                            mv_depth = gr.Checkbox(value=True, label="Mapas de Depth")
                            mv_normals = gr.Checkbox(value=True, label="Mapas de Normals")
                            mv_sheet = gr.Checkbox(value=True, label="Contact Sheet")
                        mv_btn = gr.Button("📸 Renderizar Multi-View", variant="primary")
                    with gr.Column(scale=1):
                        mv_sheet_img = gr.Image(label="Contact Sheet")
                        mv_gallery = gr.Gallery(label="Vistas, Depth e Normals", columns=4)
                        mv_log = gr.Code(language="json", label="Status")

                mv_btn.click(
                    action_multiview,
                    inputs=[mv_upload, mv_url, mv_angles, mv_elev, mv_preset, mv_w, mv_h, mv_depth, mv_normals, mv_sheet],
                    outputs=[mv_sheet_img, mv_gallery, mv_log],
                )

            with gr.Tab("4. Otimizar Malha"):
                with gr.Row():
                    with gr.Column(scale=1):
                        opt_upload = gr.File(label="Upload .glb / .obj / .stl (opcional)", file_types=[".glb", ".obj", ".stl"], type="filepath")
                        opt_url = gr.Textbox(label="Ou URL/caminho da malha")
                        opt_fmt = gr.Dropdown(MESH_FORMATS, value="glb", label="Formato de exportação")
                        with gr.Row():
                            opt_center = gr.Checkbox(value=True, label="Centralizar")
                            opt_ground = gr.Checkbox(value=True, label="Apoiar em Y=0")
                            opt_norm = gr.Checkbox(value=True, label="Normalizar escala")
                        with gr.Row():
                            opt_size = gr.Number(value=1.0, label="Tamanho alvo")
                            opt_faces = gr.Number(value=25000, precision=0, label="Target Faces (0 = manter)")
                        opt_recomp = gr.Checkbox(value=False, label="Recalcular normais")
                        opt_btn = gr.Button("🛠️ Otimizar Malha", variant="primary")
                    with gr.Column(scale=1):
                        opt_3d = gr.Model3D(label="Preview 3D otimizado")
                        opt_file = gr.File(label="Download")
                        opt_log = gr.Code(language="json", label="Topologia / Estatísticas")

                opt_btn.click(
                    action_optimize,
                    inputs=[opt_upload, opt_url, opt_fmt, opt_center, opt_ground, opt_norm, opt_size, opt_faces, opt_recomp],
                    outputs=[opt_3d, opt_file, last_mesh_box, opt_log],
                )

            with gr.Tab("5. Arquivos & Sistema"):
                with gr.Row():
                    btn_refresh = gr.Button("🔄 Listar arquivos")
                    btn_zip = gr.Button("📦 Gerar ZIP de tudo", variant="primary")
                    btn_probe = gr.Button("🖥️ Status GPU / Runtime")
                    btn_clear = gr.Button("🧹 Limpar Cache VRAM")
                sys_files_text = gr.Textbox(label="Arquivos em OUTPUT_DIR", lines=10, interactive=False)
                sys_zip_file = gr.File(label="Download ZIP")
                sys_log = gr.Code(language="json", label="Saída do Sistema")

                btn_refresh.click(action_list_files, outputs=[sys_files_text, sys_zip_file])
                btn_zip.click(action_zip_outputs, outputs=[sys_files_text, sys_zip_file])
                btn_probe.click(action_probe, outputs=[sys_log])
                btn_clear.click(action_clear_cache, outputs=[sys_log])

    return demo


def launch(
    worker_module: Any = None,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    share: bool = True,
    inline: bool = False,
) -> None:
    app = build_app(worker_module=worker_module, output_dir=output_dir)
    app.launch(share=share, inline=inline, debug=False)


if __name__ == "__main__":
    launch(share=os.environ.get("GRADIO_SHARE", "true").lower() == "true")
