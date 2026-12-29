# Magi 2 ComfyUI — Custom Nodes

[![Powered by MuAPI](https://img.shields.io/badge/Powered%20by-MuAPI-6366f1?style=flat-square)](https://muapi.ai)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> Magi 2 is live on [MuAPI](https://muapi.ai/magi-2): 1080p video with generated audio, 4-30 second clips, at $0.10 per second.

ComfyUI custom nodes for the **Magi 2 API** via [MuAPI](https://muapi.ai/magi-2): text-to-video, image-to-video and reference-to-video with no GPU. Get a key at [muapi.ai/access-keys](https://muapi.ai/access-keys).

## Nodes

| Node | Endpoint |
| --- | --- |
| 🔑 Magi 2 API Key | — |
| 🌱 Magi 2 Text-to-Video | `magi-2-text-to-video` |
| 🌱 Magi 2 Image-to-Video | `magi-2-image-to-video` |
| 🌱 Magi 2 Reference-to-Video | `magi-2-reference-to-video` |
| 🌱 Magi 2 Save Video | — |

Endpoint IDs can be overridden with `MAGI2_T2V_ENDPOINT`, `MAGI2_I2V_ENDPOINT` and `MAGI2_REF_ENDPOINT`.

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Anil-matcha/magi-2-comfyui.git
pip install -r magi-2-comfyui/requirements.txt
```

Restart ComfyUI and load `Magi2_T2V_Example.json` via **File → Load**.

## API key

Use the **🔑 Magi 2 API Key** node, set `MUAPI_API_KEY`, or configure the MuAPI CLI (`~/.muapi/config.json`).

## Requirements

Python 3.8+, `requests`, `Pillow`, `numpy`, `opencv-python`. ComfyUI supplies PyTorch.

## Related projects

- [Magi 2 on MuAPI](https://muapi.ai/magi-2) — API page
- [Magi-2-API](https://github.com/Anil-matcha/Magi-2-API) — API guide with cURL, Python and JavaScript
- [magi-2-mcp](https://github.com/Anil-matcha/magi-2-mcp) — MCP server
- [magi-2-comfyui](https://github.com/Anil-matcha/magi-2-comfyui) — ComfyUI nodes
- [n8n-nodes-magi2](https://github.com/Anil-matcha/n8n-nodes-magi2) — n8n node
- [Magi 2.5 on MuAPI](https://muapi.ai/magi-2.5) — newer model, with [Magi-2.5-API](https://github.com/Anil-matcha/Magi-2.5-API)
- [MuAPI video generation guide](https://muapi.ai/docs/video-generation) — shared async workflow
- [MuAPI API keys](https://muapi.ai/access-keys) — create a key
- [awesome-ai-video-models](https://github.com/Anil-matcha/awesome-ai-video-models) — video model hub

<sub>Keywords: Magi 2 ComfyUI, Magi 2 API, Magi 2 custom nodes, Magi 2 workflow.</sub>

> ⚠️ Output must comply with MuAPI's and the underlying provider's terms and applicable law.

## License

MIT. See [LICENSE](LICENSE).
