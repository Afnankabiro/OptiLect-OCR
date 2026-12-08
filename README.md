# OptiLect-OCR

Fast, standalone **PyTorch** Bangla + English + STEM OCR training pipeline (`BanglaCRNN-v2`) built for [OptiLect](https://github.com/Afnankabiro/OptiLect) (GPLv3).

## Notebooks

1. **`generate_bangla_dataset.ipynb`** *(run locally, no GPU needed)*
   - Renders 150,000 train + 4,000 validation lines (`6–45` chars) across 15 Bangla/English fonts (including Kalpurush, SolaimanLipi, Siyam Rupali, Nikosh, Vrinda, Shonar Bangla) and 4 visual domains (clean B&W, blurred B&W, camera grays/colors/shadow/skew/grain, dark/inverted).
   - Packages `dataset.zip` + expanded `bn_dict.txt` (`~207` tokens including `θ λ π μ ω Ω √ ² ³ ⁿ ≥ ≤ ≠ ≈ ∞`).
   - Saves locally or uploads to GitHub Release `bn-dataset-v2`.

2. **`train_bangla_pytorch.ipynb`** *(run on L4 / L40S / A100 / H100)*
   - Caches all 150k JPGs in RAM (~1.2 GB) for zero disk I/O.
   - Trains **`BanglaCRNN-v2`** (5-stage SE-ResNet with `4×` horizontal stride + 2-layer Transformer Encoder + 2-layer BiGRU + CTC) with `BF16` AMP and `torch.compile`.
   - Exports dynamic-width `rec.onnx` (`opset 17`) and verifies it with `onnxruntime`.

3. **`generate_det_dataset.ipynb`** *(Stage 2 — run locally, no GPU needed)*
   - Renders `8,000` train + `400` val full-page (`768×768`) single/two-column Bangla + English + STEM textbook pages with shrunk text-kernel masks (`~0.44×` line height).
   - Simulates curved book spines, perspective tilt, dark spine margins, and student pen underlines/circles (drawn on the page image only so `det.onnx` learns not to merge lines).

4. **`train_det_pytorch.ipynb`** *(Stage 2 — run on GPU)*
   - Trains **`DBNetMobileV3`** (`MobileNetV3-Large` + FPN + DBHead) with `OHEM BCE + Dice` loss and `BF16` AMP.
   - Exports dynamic-resolution `det.onnx` (`[1, 3, H, W] -> [1, 1, H, W]`), drop-in compatible with `OnnxOcrEngine.kt`.

5. **`train_bangla_svtr.ipynb`** *(Stage 1 Upgrade — run on GPU)*
   - Trains **`BanglaSVTR`** (`models/bangla_svtr.py`: `RepDWConv` + `MetaFormerBlock` + `EncoderWithLightSVTR` + auxiliary NRTR head at `IMG_H=48`) with segmented evaluation (`train/eval_metrics.py`) and fused ONNX + `manifest.json` export (`export/export_bangla_onnx.py`).

6. **`train_det_replk.ipynb`** *(Stage 2 Upgrade — run on GPU)*
   - Trains **`DBNetRepLK`** (`models/replk_dbnet.py`: `MobileNetV3-Large` + `RepLKFPN` `7×7` reparameterizable blocks + `P2/P3/P4` deep supervision) with `DeepSupervisionDetLoss` (`train/det_losses.py`) and fused `det.onnx` export (`export/export_det_onnx.py`).

7. **`train_layout_paddlex.ipynb`** *(Stage 3 — run on CPU/GPU)*
   - Exports or fine-tunes PaddleOCR's `PP-DocLayout-S` / `PP-DocLayout-M` via `paddlex --paddle2onnx` to `layout.onnx` with `manifest.json` packaging.

8. **`export_paddle_onnx.ipynb`** *(PaddleOCR Pack Exporter — CPU-only)*
   - Exports `PP-LCNet_x1_0_doc_ori`, `PP-LCNet_x0_25_textline_ori`, `PP-OCRv5_mobile_det`, and regional `PP-OCRv5` packs to ONNX + `dict.txt` + `manifest.json` (`export/pack_manifest.py`).

## Modules & Tests

- `models/` — `bangla_svtr.py` (`BanglaSVTR`, `RepDWConv`, `EncoderWithLightSVTR`, `AuxiliaryNRTRHead`), `replk_dbnet.py` (`DBNetRepLK`, `RepLKConv`, `RepLKBlock`).
- `train/` — `eval_metrics.py` (`evaluate_segmented`, `norm_edit_dis`), `det_losses.py` (`OhemBceDiceLoss`, `DeepSupervisionDetLoss`).
- `export/` — `pack_manifest.py` (`OcrPackManifest`, `write_manifest`, `extract_dict_from_inference_yml`), `export_bangla_onnx.py`, `export_det_onnx.py`.
- `tests/` — `python3 -m unittest discover -s tests -v`.

## ONNX Tensor Contract

| Property | Value |
| --- | --- |
| Input `x` | `float32`, `[B, 3, 64, W]`, RGB ImageNet-normalized (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) |
| Output `logits` | `float32`, `[B, W / 4, num_classes]` |
| CTC Mapping | `0` = blank, `1..N` = `bn_dict.txt[idx - 1]`, `N + 1` = space `' '` |

## Roadmap

All training, dataset-generation, and ONNX-export upgrades planned inside **`OptiLect-OCR`** (incorporating **PP-OCRv6 / PP-StructureV3** techniques and `paddlex --paddle2onnx` exports):

1. **Stage 1 — Recognition Upgrades (`train_bangla_svtr.ipynb`, `models/bangla_svtr.py` → `rec.onnx`):**
   - [x] **Backbone & Neck (`BanglaCRNN-v2` → `BanglaSVTR`):** Implemented `PPLCNetV4`-style `MetaFormerBlock` (`RepDWConv` fused on export) and `EncoderWithLightSVTR` (`1×7` depthwise local mixing + ONNX-safe Transformer layers) at `IMG_H=48`.
   - [x] **Dual-Head Supervision (`CTC + NRTR`):** Added training-only `AuxiliaryNRTRHead` (`CTCLoss + 0.5 * NRTRLoss`), stripped automatically on `rec.onnx` export.
   - [x] **Segmented Eval & INT8 Export:** Implemented `evaluate_segmented()` (`clean_bangla`, `mixed_ben_eng`, `stem_numeric`, `other`) and `quantize_dynamic` INT8 export in `export/export_bangla_onnx.py`.
   - [ ] **Knowledge Distillation, Hard Samples & Real-Photo Gate:** The first exported BanglaSVTR matched BanglaCRNN-v2 on clean synthetic lines but degraded badly on a real dense textbook page (2026-12-08). `generate_bangla_dataset.ipynb` now adds dense small-print (page-scale down/up-sampling) rendering and dotted-leader index lines with Bengali numerals/glosses/page numbers; `train_bangla_svtr.ipynb` raises `MAX_W` 480→768 and `max_len` 60→90. Still to do: teacher-student distillation (`BanglaSVTR-L` → mobile), a held-out benchmark of real photographed line crops, a GPU training run for `ben_eng_v3`, and beating v2 on that benchmark before the app promotes v3 over v2.

2. **Stage 2 — Detection Upgrades (`train_det_replk.ipynb`, `models/replk_dbnet.py` → `det.onnx`):**
   - [x] **`RepLKFPN` + Deep Supervision (`PP-OCRv6` style):** Implemented `DBNetRepLK` (`7×7` reparameterizable `RepLKConv` FPN + `P2/P3/P4` auxiliary heads stripped on export) and `DeepSupervisionDetLoss`.
   - [ ] **Richer Synthetic Pages & GPU Training:** Add multi-column tables, inline/block equations, headers/footers, and sidebars to `generate_det_dataset.ipynb`, then run `train_det_replk.ipynb` on GPU.

3. **Stage 3 — Layout Analysis (`train_layout_paddlex.ipynb` → `layout.onnx`):**
   - [x] **PaddleX `PP-DocLayout-S` / `M` Exporter & Fine-Tuning Notebook:** Added `train_layout_paddlex.ipynb` and `manifest.json` `layout` support.
   - [ ] **Bangla Layout Dataset & Fine-Tuning Run:** Curate DocLayNet + synthetic Bangla textbook/newspaper pages and run `train_layout_paddlex.ipynb`.

4. **Stage 4 — Tables & STEM Formulas (`table_cls.onnx`, `table_structure.onnx`, `math_rec*.onnx`):**
   - [ ] **Tables:** Fine-tune and export PaddleOCR’s `PP-LCNet_x1_0_table_cls` (`6.6 MB`) + `SLANet_plus` (`6.9 MB`) to ONNX (both are `onnxruntime`-compatible) on Bangla/English tables.
   - [ ] **Equations / Formulas:** Because PaddleOCR’s `PP-FormulaNet` / `LaTeX_OCR_rec` do not support `onnxruntime` out of the box, either train a compact PyTorch formula recognizer (`<40 MB` INT8) or build a split encoder + KV-cached-decoder ONNX export pipeline for `LaTeX_OCR_rec` (`99 MB`) / `PP-FormulaNet-S`.

5. **PaddleOCR ONNX Pack Exporter & Repo Refactor (`export_paddle_onnx.ipynb` → `models/`, `train/`, `export/`):**
   - [x] **Exporter & Packager:** Added `export_paddle_onnx.ipynb` and `export/pack_manifest.py` for `PP-LCNet_x1_0_doc_ori`, `PP-LCNet_x0_25_textline_ori`, `PP-OCRv5_mobile_det`, and regional `PP-OCRv5` packs.
   - [x] **Modular Refactor:** Extracted `models/`, `train/`, `export/`, and `tests/` out of the notebooks.

## License

GNU General Public License v3.0 (GPL-3.0-or-later). See `LICENSE`.
