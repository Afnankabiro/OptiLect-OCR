"""Export BanglaSVTR to ONNX (with RepDWConv fusion, NRTR strip, and manifest.json)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from export.pack_manifest import (
    DetPreprocessConfig,
    OcrPackManifest,
    RecPreprocessConfig,
    write_manifest,
)
from models.bangla_svtr import BanglaSVTR


def export_bangla_svtr_onnx(
    model: BanglaSVTR,
    out_dir: Path | str,
    dict_path: Path | str,
    det_path: Path | str | None = None,
    version: str = "3.0.0",
    quantize_int8: bool = False,
    opset_version: int = 17,
) -> Path:
    """Export `BanglaSVTR` to `rec.onnx`, verify parity, and write `manifest.json`."""
    pack_dir = Path(out_dir)
    pack_dir.mkdir(parents=True, exist_ok=True)

    exported = model.prepare_for_export()
    h = exported.input_height

    ref_x = torch.randn(2, 3, h, 320)
    with torch.no_grad():
        ref_out = exported(ref_x).numpy()

    rec_onnx = pack_dir / "rec.onnx"
    dummy = torch.randn(1, 3, h, 480)
    torch.onnx.export(
        exported,
        dummy,
        str(rec_onnx),
        input_names=["x"],
        output_names=["logits"],
        dynamic_axes={"x": {0: "batch", 3: "width"}, "logits": {0: "batch", 1: "seq_len"}},
        opset_version=opset_version,
        do_constant_folding=True,
        dynamo=False,
    )

    sess = ort.InferenceSession(str(rec_onnx), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"x": ref_x.numpy()})[0]
    max_diff = float(np.max(np.abs(ref_out - ort_out)))
    if max_diff >= 1e-4:
        raise AssertionError(f"ONNX parity mismatch: max_diff={max_diff:.2e}")

    for shape in [(1, 3, h, 128), (4, 3, h, 480), (1, 3, h, 960)]:
        _ = sess.run(None, {"x": np.zeros(shape, dtype=np.float32)})[0]

    if quantize_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        rec_int8 = pack_dir / "rec_int8.onnx"
        quantize_dynamic(str(rec_onnx), str(rec_int8), weight_type=QuantType.QUInt8)

    dest_dict = pack_dir / "bn_dict.txt"
    if Path(dict_path).resolve() != dest_dict.resolve():
        dest_dict.write_bytes(Path(dict_path).read_bytes())

    det_name: str | None = None
    if det_path is not None and Path(det_path).exists():
        dest_det = pack_dir / "det.onnx"
        if Path(det_path).resolve() != dest_det.resolve():
            dest_det.write_bytes(Path(det_path).read_bytes())
        det_name = "det.onnx"

    manifest = OcrPackManifest(
        id="ben_eng_v3",
        name="Bangla + English + STEM (BanglaSVTR v3)",
        version=version,
        languages=["ben", "eng"],
        det=det_name,
        rec="rec.onnx",
        dict_file="bn_dict.txt",
        recConfig=RecPreprocessConfig(
            inputHeight=h,
            maxWidth=1024,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            spaceAtEnd=True,
            useBanglaCleanup=True,
        ),
        detConfig=DetPreprocessConfig(
            maxSide=1280,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    )
    return write_manifest(manifest, pack_dir)
