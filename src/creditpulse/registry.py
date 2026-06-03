from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from creditpulse.model import ModelBundle


@dataclass(frozen=True)
class RegisteredModel:
    model_path: Path
    metrics_path: Path
    signature_path: Path


def save_model_bundle(bundle: ModelBundle, path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as handle:
        pickle.dump(bundle, handle)
    return output


def load_model_bundle(path: str | Path) -> ModelBundle:
    with Path(path).open("rb") as handle:
        bundle = pickle.load(handle)
    if not isinstance(bundle, ModelBundle):
        raise TypeError("artifact is not a ModelBundle")
    return bundle


def register_local_model(
    bundle: ModelBundle,
    artifact_dir: str | Path,
    metrics: dict[str, Any],
) -> RegisteredModel:
    root = Path(artifact_dir)
    root.mkdir(parents=True, exist_ok=True)
    model_path = save_model_bundle(bundle, root / "creditpulse_model.pkl")
    metrics_path = root / "metrics.json"
    signature_path = root / "signature.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True))
    signature_path.write_text(json.dumps(bundle.signature, indent=2, sort_keys=True))
    return RegisteredModel(
        model_path=model_path,
        metrics_path=metrics_path,
        signature_path=signature_path,
    )
