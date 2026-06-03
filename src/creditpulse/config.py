from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelSettings:
    learning_rate: float
    epochs: int
    l2_penalty: float
    decision_threshold: float


@dataclass(frozen=True)
class GovernanceSettings:
    minimum_auc: float
    maximum_group_tpr_gap: float
    maximum_group_approval_gap: float
    maximum_psi: float
    blocked_training_columns: tuple[str, ...]


@dataclass(frozen=True)
class FeatureSettings:
    numeric: tuple[str, ...]
    categorical: tuple[str, ...]


@dataclass(frozen=True)
class ProjectConfig:
    project_name: str
    domain: str
    owner: str
    random_seed: int
    model: ModelSettings
    governance: GovernanceSettings
    features: FeatureSettings


def load_config(path: str | Path = "configs/project.json") -> ProjectConfig:
    payload = json.loads(Path(path).read_text())
    return parse_config(payload)


def parse_config(payload: dict[str, Any]) -> ProjectConfig:
    model = payload["model"]
    governance = payload["governance"]
    features = payload["features"]
    return ProjectConfig(
        project_name=payload["project_name"],
        domain=payload["domain"],
        owner=payload["owner"],
        random_seed=int(payload["random_seed"]),
        model=ModelSettings(
            learning_rate=float(model["learning_rate"]),
            epochs=int(model["epochs"]),
            l2_penalty=float(model["l2_penalty"]),
            decision_threshold=float(model["decision_threshold"]),
        ),
        governance=GovernanceSettings(
            minimum_auc=float(governance["minimum_auc"]),
            maximum_group_tpr_gap=float(governance["maximum_group_tpr_gap"]),
            maximum_group_approval_gap=float(governance["maximum_group_approval_gap"]),
            maximum_psi=float(governance["maximum_psi"]),
            blocked_training_columns=tuple(governance["blocked_training_columns"]),
        ),
        features=FeatureSettings(
            numeric=tuple(features["numeric"]),
            categorical=tuple(features["categorical"]),
        ),
    )

