<div align="center">

# 👁️ Fovea

### Saccade: the eyes for small local models

**Your local LLM can plan the task. Saccade tells it where to click.**

Screenshot + instruction → click point · 6M parameters · trained from scratch · runs next to your model

[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Models](https://img.shields.io/badge/🤗%20models-Saccade--1-yellow)](https://huggingface.co/Kuba-Dev)
[![Benchmark](https://img.shields.io/badge/🤗%20benchmark-FoveaBench--Real-yellow)](https://huggingface.co/datasets/Kuba-Dev/foveabench-real)
[![Python](https://img.shields.io/badge/python-3.10+-green)]()
[![Status](https://img.shields.io/badge/status-research%20preview-orange)]()

</div>

---

## 🎯 Who is this for?

Small local models (think 1–14B on **Ollama**, **LM Studio** or **llama.cpp**) are surprisingly good at
*deciding* what to do on a screen, but bad at *finding* the exact pixel. Most have no vision at all, and the
ones that do miss small buttons and icons.

Saccade fills exactly that gap:

| | Big cloud agents | **Small local agents + Saccade** |
|---|---|---|
| Finding the click | built into a huge model | 🎯 a 6M specialist |
| Cost | API fees per screenshot | free, on your machine |
| Privacy | the screen goes to the cloud | 🔒 the screen never leaves your PC |
| Hardware | none locally | ~25 MB of weights, beside your LLM |

> Saccade is **not** a general vision-language model. It does one thing, grounding an instruction to a click
> point on **Windows apps and web pages**, and it is small enough never to compete with your LLM for VRAM.

## ✨ What's inside

- 🪶 **Two tiny models**: Saccade-1-6M and Saccade-1-29M, trained completely from scratch (no pretrained
  weights except the OCR)
- 🧩 **MCP server** for Cline, Roo Code, Continue, Goose, OpenCode and any other MCP client
- 🪟 **Structure assist** on Windows: names that UI Automation already knows (buttons, menus, tabs, and the
  accessibility tree of Edge/Chrome/Brave) are matched too
- 🖥️ **Big screens welcome**: OCR at full resolution, 1440p and 4K work
- 📊 **FoveaBench-Real**: a benchmark that scores *how* an instruction is phrased

## 🚀 Quickstart

```bash
pip install "saccade[mcp] @ git+https://github.com/TimGasch/fovea"   # PyPI package coming later
```

```python
from saccade import Saccade

model = Saccade.from_pretrained("saccade-1-6m")       # downloads ~60 MB from Hugging Face
hit = model.locate("screenshot.png", "the 'Save' button")
print(hit.x, hit.y, hit.confidence)

# many instructions on one screenshot are almost free
hits = model.locate("screenshot.png", ["Anmelden", "the search field in the top bar"])
```

From the command line:

```bash
saccade locate screenshot.png "Versionsgeschichte"     # -> {"x": ..., "y": ..., "confidence": ...}
saccade screen "Anmelden"                              # live primary monitor
saccade screen "Anmelden" --click                      # ... and click it
```

## 🤖 Plug it into your agent (MCP)

```bash
saccade mcp                 # stdio MCP server: find_element, click_element, find_in_image
saccade mcp --no-click      # read-only: never clicks
```

| Agent | Local models via | Setup |
|---|---|---|
| **Cline** | Ollama · LM Studio | [docs/agents/cline.md](docs/agents/cline.md) |
| **Roo Code** | Ollama · LM Studio | [docs/agents/roo-code.md](docs/agents/roo-code.md) |
| **Continue** | Ollama · LM Studio · llama.cpp | [docs/agents/continue.md](docs/agents/continue.md) |
| **Goose** | Ollama | [docs/agents/goose.md](docs/agents/goose.md) |
| **OpenCode** | Ollama · LM Studio | [docs/agents/opencode.md](docs/agents/opencode.md) |

### The one rule for your model's prompt

> Name the **visible text** of the element, or describe the **icon**. Don't describe what it does.

| ✅ Saccade hits these (~90 %) | ❌ Too vague for a tiny model |
|---|---|
| `Anmelden` · `the 'Save' button` · `the 'Code' tab` | `log me in` · `save my work` · `open settings` |

A ready-to-paste system-prompt snippet is in [docs/prompting.md](docs/prompting.md).

## 📦 Models

| Model | Params | FoveaBench-Real<br>with assist / vision only | Literal instructions<br>with assist | Weights |
|---|---|---|---|---|
| **Saccade-1-6M** | 6.3M | 54.8 % / 52.5 % | 89.1 % | [🤗](https://huggingface.co/Kuba-Dev/saccade-1-6m) |
| **Saccade-1-29M** | 28.9M | 55.6 % / 53.0 % | 91.2 % | [🤗](https://huggingface.co/Kuba-Dev/saccade-1-29m) |

**Speed:** about 1–5 s per screenshot on a GPU, 4–16 s on CPU only (OCR at full resolution is most of it;
`Saccade(..., ocr_gpu=True)` with `onnxruntime-directml` runs it on the GPU). Extra instructions on the same screenshot are cheap.

On real screens (FoveaBench-Real) the 29M model is only about one point better; on the public benchmarks
(FoveaBench-Win) it leads by about five points. **Start with 6M**; switch to 29M (still only 110 MB) for the last few points.

## 🔍 How it works

```
screenshot ─┬─► OCR (PP-OCRv5, full resolution, ≤512 lines) ──────────┐
            ├─► element detector ─► icon namer ─► icon names ─────────┤
            ├─► UI Automation / accessibility names (Windows, optional)┤
            │                                                          ▼
            └─► Saccade grounding network ◄──── instruction ─── text matcher
                        │
                        ▼
                 heatmap ─► first guess ─► zoom pass (2× crop) ─► click point
```

All three networks (grounding model, detector, icon namer) are small and were trained from scratch on a single
consumer GPU. Details are in [training/README.md](training/README.md).

## 📊 Benchmarks

**FoveaBench-Real** (internal dev split: 619 instructions on real Windows / web screens, including 1440p desktops)

| Style | Example | 6M | 29M |
|---|---|---|---|
| literal | `Versionsgeschichte` | 89.1 | **91.2** |
| guided | `the 'Diskussion' tab` | **67.6** | 66.7 |
| functional | `reload the page` | 24.7 | **28.0** |
| positional | `the third tab from the left` | 20.4 | 20.4 |
| icon | `the gear icon` | **16.0** | 14.5 |
| **all** | | 54.8 | **55.6** |

*With structure assist where available. The public part of this benchmark is on
[Hugging Face](https://huggingface.co/datasets/Kuba-Dev/foveabench-real).*

**FoveaBench-Win** (public benchmarks: ScreenSpot-v2, WebClick, held-out OS-Atlas, vision only)

| Category | 6M | 29M |
|---|---|---|
| Windows · Text | 60.4 | 64.6 |
| Windows · Symbol | 30.2 | 33.3 |
| Web · Text | 61.1 | 65.4 |
| Web · Symbol | 23.6 | 29.1 |
| Web tasks (WebClick) | 40.6 | 43.7 |
| Windows everyday (known apps) | 73.1 | 81.2 |
| Small elements | 30.5 | 35.9 |
| **mean** | 45.6 | **50.5** |

More in [benchmarks/README.md](benchmarks/README.md).

## ⚠️ Limitations (please read)

- **Research preview.** These numbers are far from what large vision-language models reach. Saccade is
  useful when your agent names visible text; it is weak at everything else.
- **Icons described by their look** (~15 %), **functional** (~25 %) and **positional** (~20 %) instructions
  usually fail.
- **Windows and web only.** No macOS, Linux desktop or mobile training data.
- **Always verify.** Take a new screenshot after each click. Never use Saccade for irreversible or
  safety-critical actions without a confirmation step.

## 🗺️ Roadmap

- **Saccade-2**: a larger generation (hundreds of millions of parameters) for icons and functional wording
- Rust engine + native plugins for agent harnesses
- More structure assist (browser DOM directly, Linux AT-SPI)

## 📜 License & credits

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE).
Training data: **GroundCUA** (MIT), **OS-Atlas** (Apache-2.0).
Evaluation: **ScreenSpot-v2**, **WebClick** (Apache-2.0). OCR: **PP-OCRv5** via **RapidOCR** (Apache-2.0).
