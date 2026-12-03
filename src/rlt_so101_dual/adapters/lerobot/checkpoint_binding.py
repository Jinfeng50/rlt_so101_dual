"""Bind a learned token representation to its VLA weights and preprocessing."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

PREPROCESSING_VERSION = 1


def checkpoint_fingerprint(path: str | Path) -> str:
    """Content identity, independent of the machine's absolute checkpoint path."""
    root = Path(path)
    weights = sorted(root.glob("model*.safetensors"))
    if not weights:
        raise FileNotFoundError(f"No VLA model safetensors in {root}")
    digest = hashlib.sha256()
    files = set(weights)
    for name in ("config.json", "policy_preprocessor.json", "policy_postprocessor.json"):
        spec = json.loads((root / name).read_text())
        # Runtime location and device do not define the feature representation.
        for key in ("device", "pretrained_path", "tokenizer_path"):
            spec.pop(key, None)
        for step in spec.get("steps", []):
            cfg = step.get("config", {})
            cfg.pop("device", None)
            if step.get("registry_name") == "tokenizer_processor":
                cfg.pop("tokenizer_name", None)
            if step.get("state_file"):
                files.add(root / step["state_file"])
        digest.update(name.encode())
        digest.update(json.dumps(spec, sort_keys=True).encode())
    for file in sorted(files):
        digest.update(file.name.encode())
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def validate_vla_binding(
    recorded_path: str, selected_path: str, fingerprint: str | None,
) -> None:
    """Reject replacing the token's feature extractor; permit identical relocated files."""
    if fingerprint:
        if checkpoint_fingerprint(selected_path) != fingerprint:
            raise ValueError("VLA weights/processors do not match the RL Token checkpoint; use its paired SFT.")
        return
    old, new = Path(recorded_path).expanduser(), Path(selected_path).expanduser()
    if old.resolve() != new.resolve():
        if old.is_dir() and new.is_dir():
            if checkpoint_fingerprint(old) != checkpoint_fingerprint(new):
                raise ValueError("VLA checkpoint mismatch: RL Token was trained with a different SFT.")
        elif old.parts[-3:] != new.parts[-3:]:
            raise ValueError(
                f"Legacy RL Token records {recorded_path!r}, requested {selected_path!r}. "
                "Cannot verify relocation to a different checkpoint; re-export with the paired SFT."
            )
    logging.warning(
        "Legacy RL Token has no VLA content fingerprint or preprocessing guarantee; "
        "path checks alone cannot certify train/deploy parity. Retrain with the aligned Stage2 entrypoint."
    )
