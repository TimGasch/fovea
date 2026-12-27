<p align="center">
  <img src="./assets/logo-saccade-2.webp" width="320" alt="Saccade logo: an eye with a mouse pointer in the pupil">
</p>
<h1 align="center">Fovea · Saccade-2</h1>
<p align="center"><strong>The eyes for local AI agents.</strong></p>
<p align="center">
  <a href="https://github.com/TimGasch/fovea"><img src="https://img.shields.io/badge/GitHub-fovea-24292f" alt="GitHub fovea"></a>
  <a href="https://huggingface.co/collections/TimGasch/saccade-2-6b317b6c974774185c1e1bb1"><img src="https://img.shields.io/badge/Hugging%20Face-Saccade-d59a12" alt="Hugging Face Saccade"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-24745c" alt="License Apache 2.0"></a>
  <a href="#limitations"><img src="https://img.shields.io/badge/Status-Research%20Preview-8051aa" alt="Status Research Preview"></a>
</p>

Fovea is the Python package for the Saccade models. Give a model a screenshot and a short instruction such as `the search icon`, and it returns one click point. Use it from Python, from the command line or as an MCP server for local agents.

This is a research preview. Check a point before you let an agent click it.

## Models

| Model | Parameters | Runs on | Structure assist | Overall accuracy |
|---|---:|---|---|---:|
| [saccade-2](https://huggingface.co/TimGasch/saccade-2) | 43.2M | CPU | no | **78.90%** |
| [saccade-2-nano](https://huggingface.co/TimGasch/saccade-2-nano) | 23.6M | CPU | no | 77.30% |
| [saccade-1.1-6m](https://huggingface.co/TimGasch/saccade-1.1-6m) | 6.3M | CPU or CUDA | yes | 62.23% |
| [saccade-1-29m](https://huggingface.co/TimGasch/saccade-1-29m) | 29M | CPU or CUDA | yes | 58.87% |
| [saccade-1-6m](https://huggingface.co/TimGasch/saccade-1-6m) | 6M | CPU or CUDA | yes | 57.45% |

Accuracy: dev split of [FoveaBench-Real v2](https://huggingface.co/datasets/TimGasch/foveabench-real-v2), 564 instructions, screenshot pixels only. Structure assist means that the model can also read element names from Windows UI Automation.

Start with **saccade-2-nano**. It is close to the large model and needs less memory.

## Quick start

Python 3.10 or later. Saccade-2 was tested with Python 3.13 on Windows 11.

~~~sh
pip install "saccade @ git+https://github.com/TimGasch/fovea"
~~~

~~~python
from saccade import Saccade

model = Saccade.from_pretrained("TimGasch/saccade-2-nano")
hit = model.locate("screenshot.png", "the search icon")
if hit:
    print(hit.x, hit.y)
~~~

The weights are downloaded from Hugging Face on first use. A local model folder works too. The same call loads the Saccade-1 models.

Two things differ from Saccade-1. `locate` returns `None` when Saccade-2 finds no target, and `hit.confidence` is `None` because Saccade-2 has no confidence score.

## Command line and MCP

~~~sh
saccade --model saccade-2-nano locate screenshot.png "Save" "the search icon"
saccade --model saccade-2-nano screen "the search icon"

pip install "saccade[mcp] @ git+https://github.com/TimGasch/fovea"
saccade --model saccade-2-nano mcp --no-click
~~~

Without `--model` the command still uses `saccade-1-6m`, so existing setups keep working. See the [agent guides](./docs/agents/README.md) and [how to phrase instructions](./docs/prompting.md).

## Results

FoveaBench-Real v2, dev split, accuracy in percent by the way the target is described:

| Model | Literal | Guided | Icon | Functional | Positional | Overall |
|---|---:|---:|---:|---:|---:|---:|
| Saccade-1-6M | 97.25 | 72.07 | 20.00 | 29.21 | 28.85 | 57.45 |
| Saccade-1-29M | 97.80 | 71.17 | 20.77 | 33.71 | 34.62 | 58.87 |
| Saccade-1.1-6M | 98.35 | 81.08 | 27.69 | 31.46 | 34.62 | 62.23 |
| saccade-2-nano | 99.45 | 78.38 | 70.00 | 55.06 | 53.85 | 77.30 |
| saccade-2 | 99.45 | 81.08 | 70.77 | 60.67 | 53.85 | 78.90 |

At least 21 frozen saccade-2 versions were scored on this benchmark during development, and some candidates were rejected because of their dev totals. The tasks were not used for training. The saccade-2 scores may therefore be optimistic. They were measured with stored OCR output, so end-to-end results can differ slightly. Details are on the model pages.

## How it works

**Saccade-2** is a system of small networks and fixed rules. OCR reads the text on the screen, and a detector and image rules propose further elements. Rules handle clear cases such as exact labels. Symbol networks and a core that compares the instruction with every element decide the rest.

**Saccade-1** predicts a heatmap from visual features, OCR and optional structure. Saccade-1.1 adds a ranker for five candidate points and a spatial head for explicit relations.

All Saccade networks were trained from scratch. The only pretrained part is the PP-OCRv5 OCR. See the [research notes](./RESEARCH.md).

## Limitations

- On the dev split, 119 (saccade-2) and 128 (saccade-2-nano) of 564 instructions miss the target. Functional and positional instructions are the weakest.
- Saccade-2 was evaluated in English on Windows and web screenshots. Other languages and mobile or macOS screens are untested.
- One instruction gives one point. The models do not plan several steps.
- The Saccade-1 confidence is an uncalibrated heatmap score.

## Tests

~~~sh
python -m unittest discover -s tests
~~~

Set `SACCADE2_DIR` to a local model folder to include a check with real weights.

## License

Apache-2.0, see [LICENSE](./LICENSE) and [NOTICE](./NOTICE). Some symbol shapes come from Fluent UI System Icons (MIT), see [LICENSE-fluentui.txt](./LICENSE-fluentui.txt).
