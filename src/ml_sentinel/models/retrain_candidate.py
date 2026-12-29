"""Retrain a model and offer it as the ``candidate``, never as production.

This is what an approved RETRAIN runs, as a Kubernetes Job started by the
API (see ``KubernetesJobLauncher``) or by hand. It trains on the reference
data plus the most recent predictions that received a ground-truth label,
then scores the new model and the ``production`` model on the same held-out
rows, which the new model has not seen.

- If the new model scores at least as well, it gets the ``candidate``
  alias. The API's shadow canary then compares it with production on live
  traffic, and a person decides whether to promote it.
- If it scores worse, no alias changes and the version is tagged as
  rejected, so model rollback never selects it.

The ``production`` alias is never changed; the run checks this at the end.
It refuses to replace a ``candidate`` that a person or the canary demo set.

Usage::

    python -m ml_sentinel.models.retrain_candidate --reason feature_drift
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from mlflow import MlflowClient

from ml_sentinel.config.settings import (
    DATABASE_URL,
    MONITORING_DB_PATH,
    REFERENCE_DATA_PATH,
)
from ml_sentinel.data.loader import load_dataset
from ml_sentinel.data.schema import FEATURE_COLUMNS, TARGET_COLUMN
from ml_sentinel.models.train import split_dataset, train_and_register
from ml_sentinel.models.validation import (
    DEFAULT_VALIDATION_METRIC,
    validate_on_dataset,
)
from ml_sentinel.monitoring.observations import (
    MAX_PRODUCTION_OBSERVATIONS,
    load_labeled_observations,
)
from ml_sentinel.registry.model_registry import (
    MODEL_NAME,
    RETRAIN_ACCEPTED,
    RETRAIN_JOB_TAG,
    RETRAIN_REJECTED,
)

CANDIDATE_ALIAS = "candidate"
PRODUCTION_ALIAS = "production"
MIN_LABELED_OBSERVATIONS = 50


class RetrainError(RuntimeError):
    """Retraining cannot run safely with the current data or registry."""


def _alias_version(client: MlflowClient, alias: str):
    try:
        return client.get_model_version_by_alias(MODEL_NAME, alias)
    except Exception:
        return None


def build_training_data(
    reference_path: str | Path,
    observations: str | Path,
    *,
    limit: int = MAX_PRODUCTION_OBSERVATIONS,
    min_labeled: int = MIN_LABELED_OBSERVATIONS,
) -> tuple[pd.DataFrame, int]:
    """Reference rows plus recent labeled predictions, and how many were added."""

    reference = load_dataset(reference_path)[[*FEATURE_COLUMNS, TARGET_COLUMN]]
    labeled = load_labeled_observations(observations, limit=limit)
    if len(labeled) < min_labeled:
        raise RetrainError(
            f"Only {len(labeled)} recent predictions have a label; retraining "
            f"needs at least {min_labeled}, so the new model reflects current data."
        )
    return pd.concat([reference, labeled], ignore_index=True), len(labeled)


def retrain_candidate(
    *,
    reason: str = "manual",
    reference_path: str | Path = REFERENCE_DATA_PATH,
    observations: str | Path | None = None,
    tracking_uri: str | None = None,
    metric_name: str = DEFAULT_VALIDATION_METRIC,
    min_labeled: int = MIN_LABELED_OBSERVATIONS,
) -> dict[str, Any]:
    """Train, validate against production, and set only the candidate alias."""

    mlflow.set_tracking_uri(
        tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    )
    client = MlflowClient()

    production = _alias_version(client, PRODUCTION_ALIAS)
    if production is None:
        raise RetrainError(
            "No production model is assigned; there is nothing to compare a "
            "retrained model with."
        )
    existing = _alias_version(client, CANDIDATE_ALIAS)
    if existing is not None and RETRAIN_JOB_TAG not in (existing.tags or {}):
        raise RetrainError(
            f"The candidate alias points to version {existing.version}, which "
            "retraining did not register; it was left unchanged. Clear it to "
            "let retraining offer a new candidate."
        )

    dataset, labeled_rows = build_training_data(
        reference_path,
        observations or DATABASE_URL or MONITORING_DB_PATH,
        min_labeled=min_labeled,
    )

    with tempfile.TemporaryDirectory(prefix="ml-sentinel-retrain-") as workdir:
        data_path = Path(workdir) / "training.csv"
        dataset.to_csv(data_path, index=False)
        training = train_and_register(
            data_path=data_path,
            output_path=Path(workdir) / "model.joblib",
            tracking_uri=mlflow.get_tracking_uri(),
        )

    version = training["model_version"]
    _, validation_data = split_dataset(dataset)
    validation = validate_on_dataset(
        candidate_version=version,
        current_version=str(production.version),
        evaluation_data=validation_data,
        metric_name=metric_name,
    )
    accepted = validation.decision == "PROMOTE"

    client.set_model_version_tag(
        MODEL_NAME,
        version,
        RETRAIN_JOB_TAG,
        RETRAIN_ACCEPTED if accepted else RETRAIN_REJECTED,
    )
    client.set_model_version_tag(MODEL_NAME, version, "ml_sentinel.retrain_reason", reason)
    if accepted:
        client.set_registered_model_alias(MODEL_NAME, CANDIDATE_ALIAS, version)

    production_after = _alias_version(client, PRODUCTION_ALIAS)
    if production_after is None or str(production_after.version) != str(
        production.version
    ):
        raise RetrainError(
            "The production alias changed while retraining ran; check the "
            "registry before promoting anything."
        )

    return {
        "decision": "CANDIDATE" if accepted else "REJECTED",
        "candidate_version": str(version),
        "production_version": str(production.version),
        "replaced_candidate": None if existing is None else str(existing.version),
        "metric_name": metric_name,
        "candidate_metric": validation.candidate_metric,
        "production_metric": validation.current_metric,
        "training_rows": len(dataset),
        "labeled_rows": labeled_rows,
        "reason": reason,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reason", default="manual")
    parser.add_argument("--reference", default=str(REFERENCE_DATA_PATH))
    parser.add_argument(
        "--observations",
        default=None,
        help="Observation store: a SQLite path or Postgres URL "
        "(default: DATABASE_URL, then MONITORING_DB_PATH).",
    )
    parser.add_argument("--min-labeled", type=int, default=MIN_LABELED_OBSERVATIONS)
    args = parser.parse_args(argv)

    try:
        result = retrain_candidate(
            reason=args.reason,
            reference_path=args.reference,
            observations=args.observations,
            min_labeled=args.min_labeled,
        )
    except (RetrainError, FileNotFoundError) as exc:
        print(json.dumps({"decision": "FAILED", "error": str(exc)}), flush=True)
        sys.exit(1)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
