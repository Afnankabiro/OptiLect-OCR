import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from export.pack_manifest import (
    OcrPackManifest,
    RecPreprocessConfig,
    extract_dict_from_inference_yml,
    write_dict_from_tokens,
    write_manifest,
)


class PackManifestTests(unittest.TestCase):
    def test_write_manifest_and_dict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pack_dir = Path(tmp) / "ppocrv6_universal"
            pack_dir.mkdir(parents=True)
            (pack_dir / "det.onnx").write_bytes(b"det")
            (pack_dir / "rec.onnx").write_bytes(b"rec")
            (pack_dir / "doc_ori.onnx").write_bytes(b"ori")
            write_dict_from_tokens(["a", "b", "c"], pack_dir / "dict.txt")

            manifest = OcrPackManifest(
                id="ppocrv6_universal",
                name="Universal 50 Languages (PP-OCRv6 Tiny)",
                version="6.0.0",
                languages=["eng", "fra", "spa"],
                det="det.onnx",
                rec="rec.onnx",
                dict_file="dict.txt",
                docOri="doc_ori.onnx",
                recConfig=RecPreprocessConfig(
                    inputHeight=48,
                    maxWidth=1280,
                    mean=[0.5, 0.5, 0.5],
                    std=[0.5, 0.5, 0.5],
                    spaceAtEnd=True,
                    useBanglaCleanup=False,
                ),
            )
            out = write_manifest(manifest, pack_dir)
            parsed = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(parsed["id"], "ppocrv6_universal")
            self.assertEqual(parsed["files"]["docOri"], "doc_ori.onnx")
            self.assertEqual(parsed["recConfig"]["inputHeight"], 48)
            self.assertFalse(parsed["recConfig"]["useBanglaCleanup"])

    def test_write_manifest_rejects_missing_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest = OcrPackManifest(
                id="broken",
                name="Broken",
                version="1.0.0",
                languages=["eng"],
                det="det.onnx",
            )
            with self.assertRaises(FileNotFoundError):
                write_manifest(manifest, tmp)

    def test_extract_dict_from_inference_yml(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            yml = Path(tmp) / "inference.yml"
            yml.write_text(
                "Global:\n  model_name: test\nPostProcess:\n  name: CTCLabelDecode\n  character_dict:\n    - 'a'\n    - 'b'\n    - 'ক'\n",
                encoding="utf-8",
            )
            self.assertEqual(extract_dict_from_inference_yml(yml), ["a", "b", "ক"])


if __name__ == "__main__":
    unittest.main()
