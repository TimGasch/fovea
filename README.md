<p align="center">
  <img src="./assets/logo.png" width="160" alt="Saccade eye">
</p>
<h1 align="center">Fovea · Saccade-1.1-6M</h1>
<p align="center"><strong>The eyes for local AI agents.</strong></p>
<p align="center">
  <a href="https://github.com/TimGasch/fovea"><img src="https://img.shields.io/badge/GitHub-fovea-24292f" alt="GitHub fovea"></a>
  <a href="https://huggingface.co/collections/TimGasch/saccade-1"><img src="https://img.shields.io/badge/Hugging%20Face-Saccade-d59a12" alt="Hugging Face Saccade"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-24745c" alt="License Apache 2.0"></a>
  <a href="#limitations"><img src="https://img.shields.io/badge/Status-Research%20Preview-8051aa" alt="Status Research Preview"></a>
</p>

## Introduction

This research preview predicts a click point from a screenshot and a short instruction. It falls well below our reliability targets. Review predictions before acting. Confidence is an uncalibrated heatmap score.

[Model weights](https://huggingface.co/TimGasch/saccade-1.1-6m) · [Inference code](https://github.com/TimGasch/fovea) · [FoveaBench-Real](https://huggingface.co/datasets/TimGasch/foveabench-real)

## Benchmarks

**Structure Assist first.** On the internal rb_dev ranker benchmark (619 instructions, 63 screenshots), RC2 scored 368/619 with structure and 347/619 with vision alone. Source: corrected token-selection run in the development record. This replaces 359/619 for Assist. Earlier Saccade-1 Assist scores used different token selection. End-to-end Assist accuracy remains unverified. This split overlaps public development data.

**Vision only.** FoveaBench-Real public development split, exported models, default backend, 399 instructions across 42 screenshots. Source: RC2 plain-environment comparison (compare3.md and per-instruction results).

| Model | Hits | Accuracy |
|---|---:|---:|
| Saccade-1-6M | 222/399 | 55.6% |
| Saccade-1-29M | 220/399 | 55.1% |
| Saccade-1.1-6M | 238/399 | 59.6% |

## Quick start

Install Python 3.10+ and the [Fovea](https://github.com/TimGasch/fovea) source package from the release checkout with `pip install .`. The package includes the spatial head required for this model.

~~~python
from saccade import Saccade

model = Saccade.from_pretrained("TimGasch/saccade-1.1-6m", device="cpu")
hit = model.locate("screenshot.png", "Save")
print(hit.x, hit.y)
~~~

A local model directory also works. Use the same loader for TimGasch/saccade-1-6m and TimGasch/saccade-1-29m.

## Command line

~~~sh
saccade --model TimGasch/saccade-1.1-6m locate screenshot.png Save
pip install ".[mcp]"
saccade --model TimGasch/saccade-1.1-6m mcp --no-click
~~~

The CLI keeps the original 6M default. Select the new model explicitly. For offline use replace the model ID with a local directory. Run the inference tests with python -m unittest discover -s tests.

## Architecture

The model combines visual features, OCR and optional interface structure. A ranker scores five candidate points. A spatial head handles explicit relations. The internal generation field identifies the implementation.

[Research notes and training utilities](./RESEARCH.md)

## Limitations

On the same run, the new model scored 22.8% on icons (92 instructions), 32.3% on functional prompts (62) and 27.0% on positional prompts (37). In 91/399 cases the top five contained no correct candidate (rc2.jsonl). Development decisions used this split, so scores may be optimistic. Backend changes can affect results.

## Future development

We plan to close the Saccade-1 series with this revision. Recent experiments suggest diminishing returns from the current design. We plan to explore a new architecture for Saccade-2.

See LICENSE and NOTICE for licensing and third-party OCR credits.

