# 🏋️ Training Saccade from scratch

Everything here was run on a single **AMD Radeon RX 7800 XT (16 GB)** with ROCm PyTorch on Windows.
No pretrained weights are used anywhere except the PP-OCRv5 OCR models.

> **Honest note:** Saccade-1 was not trained in one clean run. It grew in stages (below), each stage
> continuing from the previous checkpoint with more data or a bigger preset. The scripts reproduce every
> stage. The exact data mix of each stage is stored in the `args` of each checkpoint.

## Layout

```
training/
├── kftrain/          # model, dataset, detector, icon namer, text matcher, app memory
├── scripts/          # data prep, training, evaluation
└── tools/            # data builders, UI Automation reader, FoveaBench-Real tools
```

Run everything from the repository root. Data lives in `data/` (training sets) and `data/fovea/` (OS-Atlas,
benchmarks); both are git-ignored.

## Pipeline

| Step | Script | Output |
|---|---|---|
| 1. Download GroundCUA subset | `scripts/fetch_groundcua_subset.py` | screenshots + element JSON |
| 2. OS-Atlas Windows / web | `tools/build_osatlas_win.py`, `tools/build_seeclick_web.py` | manifests |
| 3. OCR (PP-OCRv5, full res) | `scripts/ocr_cache.py --dml` | `ocr_cache.jsonl` |
| 4. Canvas + metadata | `scripts/prep_from_cache.py --blob` | `images_u8.npy`, `meta_blob.npy` |
| 5. Element detector | `scripts/train_detector.py` | `detector.pt` |
| 6. Icon namer | `scripts/extract_icon_crops.py` → `scripts/train_namer.py` | `namer.pt` |
| 7. Icon tokens | `scripts/name_icons.py` | `icon_tokens.pkl` |
| 8. App-memory prior (training only) | `scripts/precompute_prior.py` | prior file |
| 9. **Train Saccade** | `scripts/train_m0.py` | `last.pt` |
| 10. Evaluate | `scripts/eval_foveabench.py --ocr-full`, `scripts/eval_bench.py` | JSON reports |

## Stages of Saccade-1

| Stage | Preset | Steps | Started from | Extra data |
|---|---|---|---|---|
| m1a → m1q | sb | 4k + 14k + 40k + 24k | scratch | GroundCUA |
| e2 → m2i | sb | 5k + 16k + 2.5k | m1q | GroundCUA (more apps), icon tokens |
| w1 | sb | 6k | m2i | + OS-Atlas Windows |
| w2 → **w5 = Saccade-1-6M** | sb | 10k + 6k + 7k + 10k | w1 | + OS-Atlas Windows/web |
| x1 | xl | 20k | w5 (weights grown into the xl preset) | + OS-Atlas web (36k pages) |
| x2 | xl | 15k | x1 | + sentence templates (`--para-p 0.3`) |
| **x3 = Saccade-1-29M** | xl | 10k | x2 | + full-vocabulary icon names (`--icon-topk 4`) |

The final command for Saccade-1-29M (x3):

```bash
python training/scripts/train_m0.py --data data/m2 \
  --extra data/fovea/osatlas/win2:0.35,data/fovea/osatlas/web:0.2,data/fovea/osatlas/web3:0.2 \
  --extra-icons icon_tokens_v2.pkl --icon-topk 4 --run runs/x3 --size xl --ckpt --init runs/x2/last.pt \
  --prior --prior-drop 0.4 --zoom-p 0.3 --synth-p 0.25 --synth-q 3 --hard-w 1 --icons data/m2/icon_tokens.pkl \
  --para-p 0.3 --steps 10000 --q-per-img 16 --label-q 3 --eval-every 5000 --warmup 300 --lr 2e-4 --workers 3
```

## Lessons learned (Windows + ROCm)

- **VRAM spill is silent and slow.** When the 16 GB fill up, Windows moves memory to shared RAM and training
  gets 2–8× slower. `--ckpt` (activation checkpointing) keeps the 29M preset at ~13 GB.
- **One GPU job at a time.** Training plus DirectML OCR plus evaluation at once hard-crashed the machine.
- **OCR caps matter.** A 128-line OCR cap and RapidOCR's 2000 px limit cost 17 points on real 1440p screens.
  Inference now keeps 512 lines at full resolution. Set `FOVEA_MAX_OCR` and `FOVEA_OCR_MAXSIDE` to change this.
- **Size alone did not help much.** 29M is only ~1 point better than 6M on FoveaBench-Real (~5 on FoveaBench-Win). The remaining errors
  (icons described by look, functional wording) need knowledge, not capacity.
