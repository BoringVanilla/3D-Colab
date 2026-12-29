# 3D-Colab

Notebook e painel web (Gradio) prontos para Google Colab baseados no **[Colab 3D Studio MCP](https://github.com/juliusyolo/colab-3d-studio-mcp)** (`v1.0.0`).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BoringVanilla/3D-Colab/blob/main/Colab_3D_Studio.ipynb)

## Arquivos

- `Colab_3D_Studio.ipynb`: notebook completo para Google Colab com formulários interativos (`#@param`).
- `app.py`: interface web em **Gradio** com visualizador 3D interativo (`gr.Model3D`), geração Image-to-3D, Turntable 360°, Multi-View (Depth/Normals), Otimização de malha e gerenciamento de arquivos/GPU.

## O que está incluído

- **Verificação de GPU / Disco** e carregamento opcional de `HF_TOKEN` (via Colab Secrets ou campo de formulário).
- **Download automático** do `remote_worker.py` oficial de `juliusyolo/colab-3d-studio-mcp`.
- **Image-to-3D** com presets `hunyuan3d-2mini`, `hunyuan3d-2`, `trellis`, `triposr`, `instantmesh`, `demo` (procedural, funciona até em CPU) e `custom`.
- **Turntable 360° de estúdio** (`dark_obsidian`, `warm_japandi`, `studio_white`, `cyber_rim`, `transparent`) em MP4 / WebM com contact sheet de QC.
- **Multi-View + Depth & Normals** com ângulos configuráveis e contact sheet.
- **Otimização de malha** (`.glb`, `.obj`, `.stl`): centralização, grounding em `Y=0`, normalização de escala e decimação de faces.
- **Exportação / Download** em `.zip` ou arquivo individual, além de suporte opcional ao Google Drive e limpeza de cache de VRAM.
- **Painel Web (Gradio)** com link público temporário (`*.gradio.live`) gerado direto pelo Colab.

## Como usar

1. Clique no botão **Open In Colab** acima.
2. Em **Ambiente de execução → Alterar tipo de ambiente de execução**, selecione uma **GPU** (ex.: T4, L4 ou A100). Para um teste rápido sem GPU, use o preset `demo`.
3. Execute as células **1** e **2** para preparar o ambiente e carregar o worker.
4. Execute a célula do fluxo desejado ou vá direto para a célula **9 (Abrir Painel Web Gradio)** para gerenciar tudo pelo navegador com o link `*.gradio.live`.