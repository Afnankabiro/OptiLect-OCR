"""Manifest generator and packager for OptiLect ONNX model packs."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable


@dataclass
class RecPreprocessConfig:
    inputHeight: int = 48
    maxWidth: int = 1024
    mean: list[float] = field(default_factory=lambda: [0.5, 0.5, 0.5])
    std: list[float] = field(default_factory=lambda: [0.5, 0.5, 0.5])
    spaceAtEnd: bool = True
    useBanglaCleanup: bool = False


@dataclass
class DetPreprocessConfig:
    maxSide: int = 1280
    mean: list[float] = field(default_factory=lambda: [0.485, 0.456, 0.406])
    std: list[float] = field(default_factory=lambda: [0.229, 0.224, 0.225])


@dataclass
class OcrPackManifest:
    id: str
    name: str
    version: str
    languages: list[str]
    det: str | None = None
    rec: str | None = None
    dict_file: str | None = None
    docOri: str | None = None
    textlineOri: str | None = None
    layout: str | None = None
    recConfig: RecPreprocessConfig = field(default_factory=RecPreprocessConfig)
    detConfig: DetPreprocessConfig = field(default_factory=DetPreprocessConfig)

    def to_dict(self) -> dict:
        files: dict[str, str] = {}
        if self.det:
            files["det"] = self.det
        if self.rec:
            files["rec"] = self.rec
        if self.dict_file:
            files["dict"] = self.dict_file
        if self.docOri:
            files["docOri"] = self.docOri
        if self.textlineOri:
            files["textlineOri"] = self.textlineOri
        if self.layout:
            files["layout"] = self.layout

        return {
            "id": self.id,
            "name": self.name,
            "version": self.version,
            "languages": list(self.languages),
            "files": files,
            "recConfig": asdict(self.recConfig),
            "detConfig": asdict(self.detConfig),
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False) + "\n"


def write_manifest(manifest: OcrPackManifest, pack_dir: Path | str) -> Path:
    """Write `manifest.json` into `pack_dir` after verifying referenced files exist."""
    out_dir = Path(pack_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = manifest.to_dict()
    for role, filename in data["files"].items():
        target = out_dir / filename
        if not target.exists() or target.stat().st_size == 0:
            raise FileNotFoundError(
                f"Manifest '{manifest.id}' references missing/empty {role} file: {target}"
            )
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(manifest.to_json(), encoding="utf-8")
    return manifest_path


def write_dict_from_tokens(tokens: Iterable[str], dest_path: Path | str) -> Path:
    """Write a newline-delimited dictionary file compatible with OnnxOcrEngine.kt."""
    out_path = Path(dest_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = [tok.rstrip("\r\n") for tok in tokens if tok.rstrip("\r\n") != ""]
    out_path.write_text("\n".join(cleaned) + "\n", encoding="utf-8")
    return out_path


def extract_dict_from_inference_yml(yml_path: Path | str) -> list[str]:
    """Extract `PostProcess.character_dict` from a PaddleX `inference.yml`."""
    text = Path(yml_path).read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        doc = yaml.safe_load(text) or {}
        post = doc.get("PostProcess") or {}
        chars = post.get("character_dict")
        if isinstance(chars, list):
            return [str(c) for c in chars]
    except ImportError:
        pass

    # Lightweight fallback parser if PyYAML is unavailable.
    tokens: list[str] = []
    in_dict = False
    base_indent = 0
    for line in text.splitlines():
        stripped = line.lstrip()
        indent = len(line) - len(stripped)
        if not in_dict:
            if stripped.startswith("character_dict:"):
                in_dict = True
                base_indent = indent
            continue
        if stripped and not stripped.startswith("#") and indent <= base_indent and not stripped.startswith("- "):
            break
        if stripped.startswith("- "):
            val = stripped[2:].strip()
            if (val.startswith("'") and val.endswith("'")) or (val.startswith('"') and val.endswith('"')):
                val = val[1:-1]
            tokens.append(val)
    return tokens
