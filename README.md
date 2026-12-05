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

## ONNX Tensor Contract

| Property | Value |
| --- | --- |
| Input `x` | `float32`, `[B, 3, 64, W]`, RGB ImageNet-normalized (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) |
| Output `logits` | `float32`, `[B, W / 4, num_classes]` |
| CTC Mapping | `0` = blank, `1..N` = `bn_dict.txt[idx - 1]`, `N + 1` = space `' '` |

## License

GNU General Public License v3.0 (GPL-3.0-or-later). See `LICENSE`.
