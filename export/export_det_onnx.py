"""Export DBNetRepLK to dynamic-resolution `det.onnx` and verify parity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from models.replk_dbnet import DBNetRepLK


def export_det_replk_onnx(
    model: DBNetRepLK,
    out_path: Path | str,
    opset_version: int = 17,
    quantize_int8: bool = False,
) -> Path:
    """Fuse RepLKConv branches, strip aux heads, export `det.onnx`, and verify parity."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    exported = model.prepare_for_export()
    dummy = torch.randn(1, 3, 768, 768)
    with torch.no_grad():
        ref_out = exported(dummy).numpy()

    torch.onnx.export(
        exported,
        dummy,
        str(dest),
        input_names=["x"],
        output_names=["prob_map"],
        dynamic_axes={
            "x": {0: "batch", 2: "height", 3: "width"},
            "prob_map": {0: "batch", 2: "height", 3: "width"},
        },
        opset_version=opset_version,
        do_constant_folding=True,
        dynamo=False,
    )

    sess = ort.InferenceSession(str(dest), providers=["CPUExecutionProvider"])
    ort_ref = sess.run(None, {"x": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(ref_out - ort_ref)))
    if max_diff >= 1e-4:
        raise AssertionError(f"ONNX parity mismatch: max_diff={max_diff:.2e}")

    for shape in [(1, 3, 512, 512), (1, 3, 768, 960), (1, 3, 1280, 960)]:
        _ = sess.run(None, {"x": np.zeros(shape, dtype=np.float32)})[0]

    if quantize_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        dest_int8 = dest.with_name(dest.stem + "_int8.onnx")
        quantize_dynamic(str(dest), str(dest_int8), weight_type=QuantType.QUInt8)

    return dest
