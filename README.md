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

## ONNX Tensor Contract

| Property | Value |
| --- | --- |
| Input `x` | `float32`, `[B, 3, 64, W]`, RGB ImageNet-normalized (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) |
| Output `logits` | `float32`, `[B, W / 4, num_classes]` |
| CTC Mapping | `0` = blank, `1..N` = `bn_dict.txt[idx - 1]`, `N + 1` = space `' '` |

## Roadmap

All training, dataset-generation, and ONNX-export upgrades planned inside **`OptiLect-OCR`** (incorporating **PP-OCRv6 / PP-StructureV3** techniques and `paddlex --paddle2onnx` exports):

1. **Stage 1 — Recognition Upgrades (`train_bangla_pytorch.ipynb`, `generate_bangla_dataset.ipynb` → `rec.onnx`):**
   - **Backbone & Neck (`BanglaCRNN-v2` → `BanglaSVTR`):** Replace SE-ResNet + BiGRU with `PPLCNetV4`-style MetaFormer blocks (`RepDWConv` fused on export + `ChannelMixer`) and an `EncoderWithLightSVTR` neck (`1×7` depthwise local mixing + lightweight Transformer layers) for faster ONNX CPU inference and stronger long-range context on Bangla conjuncts (*যুক্তাক্ষর*).
   - **Dual-Head Supervision (`CTC + NRTR`):** Add an auxiliary NRTR attention decoder head during training (`CTCLoss + NRTRLoss`) and strip it during `rec.onnx` export (better accuracy at zero Android runtime cost).
   - **Knowledge Distillation & INT8 Quantization:** Distill a larger teacher (`BanglaSVTR-L`) into the mobile `rec.onnx` and add an `onnxruntime` INT8 quantized export (`rec_int8.onnx`).
   - **Data & Eval Improvements:** Blend real photographed Bangla line crops + hard-sample mining (`ক্ষ`, `জ্ঞ`, `হ্ম`, numerals, STEM symbols) into the 150k synthetic dataset, and split `evaluate()` metrics across clean Bangla, mixed `ben+eng`, curved/shadowed, and STEM slices.

2. **Stage 2 — Detection Upgrades (`train_det_pytorch.ipynb`, `generate_det_dataset.ipynb` → `det.onnx`):**
   - **`RepLKFPN` + Deep Supervision (`PP-OCRv6` style):** Upgrade `DBNetMobileV3`’s FPN to dilated `7×7` reparameterizable depthwise convolutions (`RepLKFPN`) with auxiliary `P2/P3/P4` heads (stripped on export) and `Dice + Focal/OHEM BCE` loss—or add a fine-tuning path from `PP-OCRv5_mobile_det` / `PP-OCRv6_tiny_det`.
   - **Richer Synthetic Pages:** Add multi-column tables, inline/block equations, headers/footers, and sidebars to `generate_det_dataset.ipynb` so `det.onnx` stops merging columns or table cells.

3. **Stage 3 — Layout Analysis (`layout.onnx`):**
   - **Fine-Tune `PP-DocLayout-S` / `M` via PaddleOCR:** Fine-tune PaddleOCR’s lightweight `PicoDet`-based `PP-DocLayout-S` (`4.8 MB`) / `PP-DocLayout-M` (`22.6 MB`) on DocLayNet + synthetic Bangla textbook/newspaper pages (with Bangla headings, paragraphs, headers/footers, page numbers, tables, equations, sidebars) and export to `layout.onnx` via `paddlex --paddle2onnx`.

4. **Stage 4 — Tables & STEM Formulas (`table_cls.onnx`, `table_structure.onnx`, `math_rec*.onnx`):**
   - **Tables:** Fine-tune and export PaddleOCR’s `PP-LCNet_x1_0_table_cls` (`6.6 MB`) + `SLANet_plus` (`6.9 MB`) to ONNX (both are `onnxruntime`-compatible) on Bangla/English tables.
   - **Equations / Formulas:** Because PaddleOCR’s `PP-FormulaNet` / `LaTeX_OCR_rec` do not support `onnxruntime` out of the box, either train a compact PyTorch formula recognizer (`<40 MB` INT8) or build a split encoder + KV-cached-decoder ONNX export pipeline for `LaTeX_OCR_rec` (`99 MB`) / `PP-FormulaNet-S`.

5. **PaddleOCR ONNX Pack Exporter & Repo Refactor (`export_paddle_onnx.ipynb` → `datasets/`, `models/`, `train/`, `export/`):**
   - Add a `paddlex --paddle2onnx` conversion, parity-check, INT8 quantization, and `manifest.json` packager for directly-importable PaddleOCR models (`PP-LCNet_x1_0_doc_ori`, `PP-LCNet_x0_25_textline_ori`, `UVDoc`, `PP-OCRv6_tiny/small`, and `PP-OCRv5` regional packs: Devanagari, Arabic, Tamil, Telugu, etc.).
   - Refactor shared dataset loaders, `RepDWConv`/`LightSVTR` blocks, and ONNX export/verification utilities out of the 4 notebooks into reusable Python modules (`datasets/`, `models/`, `train/`, `export/`).

## License

GNU General Public License v3.0 (GPL-3.0-or-later). See `LICENSE`.
