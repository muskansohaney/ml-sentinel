from __future__ import annotations

import time

from mlflow import MlflowClient


MODEL_NAME = "ml-sentinel-model"

# Tag on model versions the canary demo registers. Rollback never selects
# them, so a deliberately broken demo model cannot become production.
CANARY_DEMO_TAG = "ml_sentinel.canary_demo"

# Tag on versions a retraining run registers: accepted ones became the
# candidate; rejected ones scored worse than production, and rollback skips
# them like demo versions.
RETRAIN_JOB_TAG = "ml_sentinel.retrain_job"
RETRAIN_ACCEPTED = "accepted"
RETRAIN_REJECTED = "rejected"


def get_client() -> MlflowClient:
    """Return an MLflow client using the configured tracking backend."""
    return MlflowClient()


def register_model(
    model_uri: str,
    model_name: str = MODEL_NAME,
):
    """Register a trained MLflow model and return its model version."""
    client = get_client()

    try:
        client.get_registered_model(model_name)
    except Exception:
        client.create_registered_model(model_name)

    model_version = client.create_model_version(
        name=model_name,
        source=model_uri,
        run_id=None,
    )

    return model_version


def get_latest_version(
    model_name: str = MODEL_NAME,
):
    """Return the latest version of a registered model."""
    client = get_client()

    versions = list(
        client.search_model_versions(
            f"name='{model_name}'"
        )
    )

    if not versions:
        return None

    return max(
        versions,
        key=lambda version: int(version.version),
    )


def get_production_version(
    model_name: str = MODEL_NAME,
    alias: str = "production",
):
    """Return the model version currently assigned to the production alias."""
    client = get_client()

    try:
        return client.get_model_version_by_alias(
            name=model_name,
            alias=alias,
        )
    except Exception:
        return None

def get_previous_version(
    model_name: str = MODEL_NAME,
    current_version: str | None = None,
):
    """Return the highest registered version below the current version.

    Versions tagged by the canary demo, and retrained versions that scored
    worse than production, are skipped.
    """
    client = get_client()

    versions = list(
        client.search_model_versions(
            f"name='{model_name}'"
        )
    )

    if not versions:
        return None

    if current_version is None:
        production = get_production_version(model_name=model_name)

        if production is None:
            return None

        current_version = str(production.version)

    current_number = int(current_version)

    previous_versions = [
        version
        for version in versions
        if int(version.version) < current_number
        and CANARY_DEMO_TAG not in (version.tags or {})
        and (version.tags or {}).get(RETRAIN_JOB_TAG) != RETRAIN_REJECTED
    ]

    if not previous_versions:
        return None

    return max(
        previous_versions,
        key=lambda version: int(version.version),
    )

def get_model_metrics(
    model_version,
    model_name: str = MODEL_NAME,
) -> dict[str, float]:
    """Return metrics logged by the MLflow run for a model version."""
    client = get_client()

    version = client.get_model_version(
        name=model_name,
        version=str(model_version),
    )

    if not version.run_id:
        return {}

    run = client.get_run(version.run_id)

    return dict(run.data.metrics)
def promote_model(
    model_version,
    model_name: str = MODEL_NAME,
    alias: str = "production",
):
    """Point an MLflow alias at a registered model version."""
    client = get_client()

    client.set_registered_model_alias(
        name=model_name,
        alias=alias,
        version=str(model_version),
    )

    return client.get_model_version_by_alias(
        name=model_name,
        alias=alias,
    )


def model_age_days(
    creation_timestamp_ms: int | None,
    now: float | None = None,
) -> float | None:
    """Return days since a model version was registered.

    ``creation_timestamp_ms`` is MLflow's registration time in epoch
    milliseconds; ``now`` is in epoch seconds and defaults to the current
    time.
    """

    if creation_timestamp_ms is None:
        return None

    current_time = time.time() if now is None else now
    age_seconds = current_time - creation_timestamp_ms / 1000
    return max(0.0, age_seconds / 86_400)
