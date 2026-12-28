"""Canary demo: register a candidate model and send labeled traffic.

The demo fills the shadow canary and canary traffic split with data. It
trains a healthy or deliberately broken candidate, registers it, and
assigns it the ``candidate`` alias; it then sends labeled requests to a
running API so the canary comparison has outcomes to score.

The demo never changes the ``production`` alias. Versions it registers
carry the ``ml_sentinel.canary_demo`` tag, and model rollback skips them,
so a broken demo version can never become a rollback target.

Usage::

    python -m ml_sentinel.chaos.canary_demo register --kind bad
    python -m ml_sentinel.chaos.canary_demo traffic --requests 200
    python -m ml_sentinel.chaos.canary_demo clear
"""

from __future__ import annotations

import argparse
import os
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import requests
from mlflow import MlflowClient

from ml_sentinel.chaos.runner import build_bad_candidate
from ml_sentinel.data.generator import DataScenario, generate_data
from ml_sentinel.data.loader import load_dataset
from ml_sentinel.data.schema import FEATURE_COLUMNS, TARGET_COLUMN
from ml_sentinel.models.evaluation import evaluate_model
from ml_sentinel.models.train import split_dataset
from ml_sentinel.models.training import train_model
from ml_sentinel.registry.model_registry import (
    CANARY_DEMO_TAG,
    MODEL_NAME,
)


CANDIDATE_ALIAS = "candidate"
PRODUCTION_ALIAS = "production"
CANDIDATE_KINDS = ("healthy", "bad")
DEFAULT_DATA_PATH = Path("data/reference/reference.csv")
DEFAULT_API_URL = "http://localhost:8000"


class CanaryDemoError(RuntimeError):
    """The registry is not in a state the demo can safely change."""


def _client(tracking_uri: str | None) -> MlflowClient:
    mlflow.set_tracking_uri(
        tracking_uri
        or os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    )
    return MlflowClient()


def _alias_version(client: MlflowClient, alias: str):
    try:
        return client.get_model_version_by_alias(MODEL_NAME, alias)
    except Exception:
        return None


def _is_demo_version(model_version) -> bool:
    return CANARY_DEMO_TAG in (model_version.tags or {})


def register_candidate(
    kind: str,
    data_path: str | Path = DEFAULT_DATA_PATH,
    tracking_uri: str | None = None,
) -> dict[str, Any]:
    """Train, register, and assign a demo model to the candidate alias.

    ``kind`` is ``healthy`` (trained like production) or ``bad`` (trained
    on inverted labels, so the canary blocks it). Refuses to run without a
    production model, and refuses to replace a candidate the demo did not
    register.
    """

    if kind not in CANDIDATE_KINDS:
        raise ValueError(
            f"kind must be one of {', '.join(CANDIDATE_KINDS)}."
        )

    client = _client(tracking_uri)

    production = _alias_version(client, PRODUCTION_ALIAS)
    if production is None:
        raise CanaryDemoError(
            "No model has the production alias; train and promote one "
            "before running the canary demo."
        )

    current_candidate = _alias_version(client, CANDIDATE_ALIAS)
    if current_candidate is not None and not _is_demo_version(
        current_candidate
    ):
        raise CanaryDemoError(
            f"The candidate alias points at version "
            f"{current_candidate.version}, which the demo did not "
            "register; remove that alias first."
        )

    dataset = load_dataset(data_path)
    train_data, validation_data = split_dataset(dataset)

    if kind == "healthy":
        model = train_model(train_data)
    else:
        model = build_bad_candidate(train_data)

    metrics = evaluate_model(model, validation_data)

    mlflow.set_experiment("ml-sentinel")
    with mlflow.start_run(run_name=f"canary-demo-{kind}") as run:
        mlflow.set_tag(CANARY_DEMO_TAG, kind)
        mlflow.log_param("model_type", "logistic_regression")
        mlflow.log_param("canary_demo", kind)
        mlflow.log_metrics(metrics)
        model_info = mlflow.sklearn.log_model(model, name="model")
        run_id = run.info.run_id

    registered = mlflow.register_model(
        model_uri=model_info.model_uri,
        name=MODEL_NAME,
        tags={CANARY_DEMO_TAG: kind},
    )
    version = str(registered.version)

    client.set_registered_model_alias(MODEL_NAME, CANDIDATE_ALIAS, version)

    production_after = _alias_version(client, PRODUCTION_ALIAS)
    if production_after is None or str(production_after.version) != str(
        production.version
    ):
        raise CanaryDemoError("The production alias changed during the demo.")

    return {
        "kind": kind,
        "candidate_version": version,
        "production_version": str(production.version),
        "run_id": run_id,
        "metrics": metrics,
    }


def clear_candidate(tracking_uri: str | None = None) -> str | None:
    """Remove the candidate alias if it points at a demo version.

    Returns the version the alias pointed at, or ``None`` when there was no
    candidate. The registered version itself is kept.
    """

    client = _client(tracking_uri)
    candidate = _alias_version(client, CANDIDATE_ALIAS)
    if candidate is None:
        return None
    if not _is_demo_version(candidate):
        raise CanaryDemoError(
            f"The candidate alias points at version {candidate.version}, "
            "which the demo did not register; leaving it in place."
        )
    client.delete_registered_model_alias(MODEL_NAME, CANDIDATE_ALIAS)
    return str(candidate.version)


def send_traffic(
    api_url: str = DEFAULT_API_URL,
    count: int = 200,
    *,
    seed: int | None = None,
    delay_seconds: float = 0.0,
    session: Any = None,
    timeout: float | None = 10.0,
) -> Counter:
    """Send labeled normal traffic to ``/predict``.

    Each request includes ``actual_target``, so the shadow canary can
    score both models. Returns how many requests each model served, keyed
    by ``(served_by, model_version)``. ``timeout=None`` sends no timeout,
    for HTTP clients that do not accept one.
    """

    if count < 1:
        raise ValueError("count must be at least 1.")

    http = session or requests.Session()
    traffic = generate_data(
        n_samples=count,
        scenario=DataScenario.NORMAL,
        seed=seed,
        start_time=datetime.now(timezone.utc),
    )
    url = api_url.rstrip("/") + "/predict"
    options = {} if timeout is None else {"timeout": timeout}
    served: Counter = Counter()

    for row in traffic.itertuples(index=False):
        payload = {column: float(getattr(row, column)) for column in FEATURE_COLUMNS}
        payload["actual_target"] = int(getattr(row, TARGET_COLUMN))
        response = http.post(url, json=payload, **options)
        response.raise_for_status()
        body = response.json()
        served[(body["served_by"], str(body["model_version"]))] += 1
        if delay_seconds:
            time.sleep(delay_seconds)

    return served


def canary_report(
    api_url: str = DEFAULT_API_URL,
    *,
    session: Any = None,
    timeout: float | None = 60.0,
) -> dict[str, Any] | None:
    """Return the shadow canary section of ``/monitoring/drift``."""

    http = session or requests.Session()
    options = {} if timeout is None else {"timeout": timeout}
    response = http.get(api_url.rstrip("/") + "/monitoring/drift", **options)
    response.raise_for_status()
    return response.json().get("shadow_canary")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Fill the shadow canary and canary traffic split with demo data. "
            "Only the candidate alias is changed."
        )
    )
    commands = parser.add_subparsers(dest="command", required=True)

    register = commands.add_parser(
        "register", help="Train and assign a demo candidate model."
    )
    register.add_argument("--kind", choices=CANDIDATE_KINDS, default="healthy")
    register.add_argument("--data", default=str(DEFAULT_DATA_PATH))

    traffic = commands.add_parser(
        "traffic", help="Send labeled requests to a running API."
    )
    traffic.add_argument("--url", default=DEFAULT_API_URL)
    traffic.add_argument("--requests", type=int, default=200)
    traffic.add_argument("--delay", type=float, default=0.0,
                         help="Seconds to wait between requests.")
    traffic.add_argument("--seed", type=int, default=None)

    commands.add_parser(
        "clear", help="Remove the candidate alias from a demo version."
    )

    args = parser.parse_args(argv)

    if args.command == "register":
        result = register_candidate(args.kind, args.data)
        print(
            f"Registered {result['kind']} candidate version "
            f"{result['candidate_version']} "
            f"(validation accuracy {result['metrics']['accuracy']:.3f}); "
            f"production stays on version {result['production_version']}."
        )
        print(
            "The API loads it within MODEL_REFRESH_INTERVAL_SECONDS of the "
            "next request."
        )
    elif args.command == "traffic":
        served = send_traffic(
            args.url, args.requests, seed=args.seed, delay_seconds=args.delay
        )
        for (served_by, version), total in sorted(served.items()):
            print(f"{served_by} (version {version}): {total} requests")
        report = canary_report(args.url)
        if report is None:
            print("Shadow canary: no candidate loaded yet.")
        else:
            print(
                "Shadow canary: "
                f"{report['decision']} on {report['labeled_count']} labeled "
                f"requests (production {report['production_accuracy']}, "
                f"candidate {report['candidate_accuracy']})."
            )
    else:
        version = clear_candidate()
        if version is None:
            print("No candidate alias to remove.")
        else:
            print(
                f"Removed the candidate alias from demo version {version}; "
                "the version stays registered."
            )


if __name__ == "__main__":
    main()
