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

OptiLect-OCR is designed to grow into a modular 4-stage offline Document AI pipeline (PyTorch → ONNX):

1. **Stage 1 — Text Line Recognition (`rec.onnx`, Active):**
   `BanglaCRNN-v2` (`64 px` height, `4×` horizontal stride, SE-ResNet + Transformer + BiGRU + CTC) for high-accuracy mixed Bangla, English, and inline STEM text.
2. **Stage 2 — Custom Text Line Detection (`det.onnx`, Active):**
   PyTorch `DBNetMobileV3` fine-tuned on tilted, curved, pen-annotated, and dense Bangla textbook pages so tight lines never merge or clip.
3. **Stage 3 — Document Layout Analysis (`layout.onnx`, Planned):**
   Lightweight `RT-DETR` / `DocLayout-YOLO` (~6–12 MB) trained on DocLayNet + synthetic multi-column Bangla pages to detect *Headings, Paragraphs, Columns, Figures, Equations, and Tables* and enforce clean reading order.
4. **Stage 4 — Table & Formula Recognition (`table.onnx`, `math_rec.onnx`, Planned):**
   Table structure parser (`SLANet` / `Table-Transformer` style) for row/column cell reconstruction + dedicated formula recognition on equation blocks.

As new stages are added, the repo will expand into `datasets/`, `models/`, `train/`, and `export/` modules with shared `BF16` training and ONNX quantization/verification utilities.

## License

GNU General Public License v3.0 (GPL-3.0-or-later). See `LICENSE`.
