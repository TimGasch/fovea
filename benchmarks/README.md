# 📊 Benchmarks

Saccade is measured on two benchmarks, both limited to what it is built for: **Windows apps and web pages**.
Nothing from either benchmark was ever used for training.

## FoveaBench-Win (public benchmarks, regrouped)

| Category | Source | Instructions |
|---|---|---|
| Windows · Text / Symbol | ScreenSpot-v2, desktop rows on Windows | 96 / 63 |
| Web · Text / Symbol | ScreenSpot-v2, web rows | 234 / 203 |
| Web tasks | WebClick (agentbrowse, calendars, humanbrowse) | 1,639 |
| Windows everyday (known style) | 400 held-out OS-Atlas Windows screenshots | 3,022 |
| Small elements (< 32×32 px) | ScreenSpot-v2 + WebClick | 259 |

```bash
python training/scripts/eval_foveabench.py --ckpt runs/x3/last.pt --sel runs/w1/eval_zoom_tta.json \
    --icons --icon-file icon_tokens_v2.pkl --icon-topk 4 --name x3 --ocr-full
```

## FoveaBench-Real (new)

Real screens, scored by **how the instruction is phrased**: the thing that decides success for a small model.

- **Public part:** 59 screenshots from ScreenSpot-v2 and WebClick (Apache-2.0) with **564 new instructions**
  in five styles. Released on Hugging Face as
  [foveabench-real](https://huggingface.co/datasets/TimGasch/foveabench-real).
- **Version 2:** [foveabench-real-v2](https://huggingface.co/datasets/TimGasch/foveabench-real-v2) revises 199 target
  boxes, adds 50 test tasks and contains its own scorer. Use it for new results.
- **Private parts** (not released): 1440p screenshots of the author's own desktop, plus a dev set from the
  same machine. They contain personal data and are only used internally.

| Style | Example |
|---|---|
| literal | `Versionsgeschichte` · `Click 'Suchen'` |
| guided | `the 'Diskussion' tab` · `the search field in the top bar` |
| icon | `the gear icon` · `the X at the top right of the banner` |
| functional | `reload the page` · `go back to the previous page` |
| positional | `the third tab from the left` · `the radio button next to 'Dunkel'` |

How it was made: each screenshot gets numbered candidate boxes (OCR lines, detected icons, the original
dataset's target). An annotator (Claude, Anthropic) picks a candidate and writes an instruction. Nobody guesses
coordinates. Samples were checked by hand, and images annotated without looking at them were dropped.
Instructions written by Claude are **evaluation-only** by project rule.

Tools: `training/tools/realbench_*.py` (capture with a hotkey, candidates, merge, build, score).
