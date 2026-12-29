from __future__ import annotations

import hmac
import logging
import os
import random
import threading
import time
from contextlib import asynccontextmanager

import pandas as pd
import mlflow
import mlflow.sklearn
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from ml_sentinel.config.settings import (
    DATABASE_URL,
    DECISION_LOG_PATH as DECISION_LOG_FILE,
    MONITORING_DB_PATH as MONITORING_DB_FILE,
    REFERENCE_DATA_PATH,
)
from ml_sentinel.data.schema import FEATURE_COLUMNS
from ml_sentinel.drift.detector import (
    DRIFT_SHARE_THRESHOLD,
    FEATURE_DRIFT_THRESHOLD,
)
from ml_sentinel.monitoring.metrics import (
    CANARY_FALLBACK_COUNT,
    CANARY_TRAFFIC_ACTIVE,
    MONITORING_SCHEDULER_LEADER,
    CANARY_TRAFFIC_PERCENT,
    DRIFT_DETECTED,
    DRIFTED_FEATURE_COUNT,
    FEATURE_DRIFT_DETECTED,
    FEATURE_DRIFT_SCORE,
    MODEL_AGE_DAYS,
    MODEL_LATENCY_MS,
    MODEL_QUALITY,
    SHADOW_CANARY_ACCURACY,
    SHADOW_CANARY_ACTIVE,
    SHADOW_CANARY_BLOCKED,
    SHADOW_CANARY_LABELED_COUNT,
    PREDICTION_DRIFT_DETECTED,
    PREDICTION_DRIFT_SCORE,
    MONITORING_DRIFT_SHARE,
    MONITORING_EVALUATED,
    MONITORING_EVALUATION_TIMESTAMP,
    MONITORING_AVERAGE_LATENCY_MS,
    MONITORING_P95_LATENCY_MS,
    MODEL_HEALTH_SCORE,
    MONITORING_OBSERVATION_COUNT,
    MONITORING_QUALITY_OBSERVATION_COUNT,
    PENDING_APPROVALS,
    PREDICTION_COUNT,
    PREDICTION_ERRORS,
    PREDICTION_LATENCY,
    QUALITY_COUNT,
)
from ml_sentinel.storage import LeaderLock, locked_document, read_document
from ml_sentinel.monitoring.observations import (
    MAX_PRODUCTION_OBSERVATIONS,
    MIN_PRODUCTION_OBSERVATIONS,
    load_shadow_comparison,
    load_recent_predictions,
    load_recent_latency,
    record_prediction,
)
from ml_sentinel.monitoring.service import (
    collect_monitoring_snapshot,
)
from ml_sentinel.monitoring.signals import QualitySnapshot
from ml_sentinel.control.actions import ActionExecutor
from ml_sentinel.control.canary import evaluate_canary
from ml_sentinel.control.approvals import (
    ApprovalError,
    ApprovalNotFound,
    ApprovalStore,
)
from ml_sentinel.control.controller import ReliabilityController
from ml_sentinel.control.guardrails import GuardedExecutor, GuardPolicy
from ml_sentinel.control.kubernetes import (
    KubernetesConnection,
    KubernetesDeploymentAdapter,
    KubernetesRetrainLauncher,
    default_namespace,
)
from ml_sentinel.policy.engine import PolicyAction, evaluate_policy_with_reason
from ml_sentinel.registry.model_registry import MODEL_NAME, model_age_days


MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "sqlite:///mlflow.db",
)

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

MODEL_REFRESH_INTERVAL_SECONDS = float(
    os.getenv("MODEL_REFRESH_INTERVAL_SECONDS", "60")
)

# Seconds between background monitoring evaluations; 0 disables them.
MONITORING_INTERVAL_SECONDS = float(
    os.getenv("MONITORING_INTERVAL_SECONDS", "60")
)

# Scheduled evaluations repeat an unchanged decision in the audit log at
# most once per heartbeat; 0 records every scheduled evaluation.
MONITORING_AUDIT_HEARTBEAT_SECONDS = float(
    os.getenv("MONITORING_AUDIT_HEARTBEAT_SECONDS", "3600")
)

# Maximum accuracy drop the shadow canary tolerates before blocking a
# candidate; healthy retrained models differ by about one point.
SHADOW_CANARY_THRESHOLD = float(os.getenv("SHADOW_CANARY_THRESHOLD", "0.02"))

CANDIDATE_ALIAS = "candidate"


def _canary_traffic_percent() -> float:
    percent = float(os.getenv("CANARY_TRAFFIC_PERCENT", "0"))
    if not 0 <= percent <= 100:
        raise ValueError("CANARY_TRAFFIC_PERCENT must be between 0 and 100.")
    return percent


# Share of predictions the `candidate` model serves. 0 keeps the candidate
# in shadow mode only.
CANARY_TRAFFIC_PERCENT_SETTING = _canary_traffic_percent()
CANARY_TRAFFIC_PERCENT.set(CANARY_TRAFFIC_PERCENT_SETTING)

logger = logging.getLogger(__name__)

# Recent predictions: a local SQLite file by default, or Postgres when
# DATABASE_URL is set, so every API replica reads and writes the same rows.
MONITORING_DB_PATH = DATABASE_URL or MONITORING_DB_FILE
# The audit log follows the same choice: a JSON Lines file or Postgres.
DECISION_LOG_PATH = DATABASE_URL or DECISION_LOG_FILE

MAX_CHAOS_PREDICTION_DELAY_MS = 10_000.0


def _chaos_prediction_delay_ms(value: str) -> float:
    """Validate CHAOS_PREDICTION_DELAY_MS, a fault-injection setting."""

    delay = float(value or "0")
    if not 0 <= delay <= MAX_CHAOS_PREDICTION_DELAY_MS:
        raise ValueError(
            "CHAOS_PREDICTION_DELAY_MS must be between 0 and "
            f"{MAX_CHAOS_PREDICTION_DELAY_MS:.0f}."
        )
    if delay:
        logger.warning(
            "Chaos testing: every prediction is delayed by %.0f ms.", delay
        )
    return delay


# Chaos testing only: adds this delay to every prediction, inside the
# measured latency, to simulate a slow release. 0 (the default) disables it.
CHAOS_PREDICTION_DELAY_MS = _chaos_prediction_delay_ms(
    os.getenv("CHAOS_PREDICTION_DELAY_MS", "0")
)

# Real actions the API may run. Both act on its own Kubernetes Deployment:
# the API never moves the MLflow alias or retrains inside the pod.
API_REAL_ACTIONS = frozenset(
    {PolicyAction.BLOCK_DEPLOYMENT, PolicyAction.ROLLBACK, PolicyAction.RETRAIN}
)


def build_action_executor(
    allowed_setting: str,
    connect=KubernetesConnection.in_cluster,
) -> ActionExecutor | GuardedExecutor:
    """Dry-run unless ``ALLOWED_REAL_ACTIONS`` names actions to run for real.

    Real actions pause or roll back the API's Deployment through the
    Kubernetes adapter, or start a retraining Job that registers only a
    candidate model, and pass every safeguard, approval included.
    """

    names = {name.strip().upper() for name in allowed_setting.split(",")} - {""}
    if not names:
        return ActionExecutor(dry_run=True)

    supported = sorted(action.value for action in API_REAL_ACTIONS)
    unsupported = names - set(supported)
    if unsupported:
        raise ValueError(
            f"ALLOWED_REAL_ACTIONS accepts only {supported}: {sorted(unsupported)}"
        )
    allowed = frozenset(PolicyAction(name) for name in names)
    adapter = KubernetesDeploymentAdapter(connect(), namespace=default_namespace())
    logger.warning(
        "Real actions enabled for %s: %s, each after approval.",
        adapter.target,
        ", ".join(sorted(names)),
    )
    return GuardedExecutor(
        ActionExecutor(
            dry_run=False,
            deployment_platform=adapter,
            rollback_target="deployment",
            retrain_launcher=(
                KubernetesRetrainLauncher(adapter)
                if PolicyAction.RETRAIN in allowed
                else None
            ),
        ),
        # With DATABASE_URL, every replica shares cooldowns, the daily cap,
        # approvals, and the kill switch.
        GuardPolicy(allowed_actions=allowed, database_url=DATABASE_URL or None),
    )


# Built once so every evaluation shares the safeguards' lock and state.
ACTION_EXECUTOR = build_action_executor(os.getenv("ALLOWED_REAL_ACTIONS", ""))

MIN_APPROVAL_TOKEN_LENGTH = 16


def _approval_token(value: str) -> str | None:
    """The token the /approvals endpoints require, or None to disable them."""

    token = value.strip()
    if token and len(token) < MIN_APPROVAL_TOKEN_LENGTH:
        raise ValueError(
            f"APPROVAL_TOKEN must have at least {MIN_APPROVAL_TOKEN_LENGTH} characters."
        )
    return token or None


APPROVAL_TOKEN = _approval_token(os.getenv("APPROVAL_TOKEN", ""))


def approval_store() -> ApprovalStore:
    """The safeguards' store when real actions are enabled, else the default."""

    store = getattr(ACTION_EXECUTOR, "approvals", None)
    return store if store is not None else ApprovalStore(DATABASE_URL or None)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    stop_event = threading.Event()
    worker = start_scheduled_monitoring(stop_event)
    try:
        yield
    finally:
        stop_event.set()
        if worker is not None:
            worker.join(timeout=30)


app = FastAPI(
    title="ML Sentinel",
    description="Production ML reliability platform",
    version="0.1.0",
    lifespan=lifespan,
)


class PredictionRequest(BaseModel):
    temperature: float
    pressure: float
    vibration: float
    load: float
    actual_target: int | None = Field(default=None, ge=0, le=1)


class PredictionResponse(BaseModel):
    prediction: int
    model_name: str
    model_version: str
    latency_ms: float
    served_by: str = "production"


class FeatureDriftResponse(BaseModel):
    drift_score: float | None
    drift_detected: bool
    drift_threshold: float


class ShadowCanaryResponse(BaseModel):
    candidate_version: str
    labeled_count: int
    production_accuracy: float | None
    candidate_accuracy: float | None
    threshold: float
    decision: str


class DriftMonitoringResponse(BaseModel):
    monitoring_status: str
    observation_count: int
    quality_observation_count: int
    drift_detected: bool
    drifted_feature_count: int
    total_feature_count: int
    drift_share: float
    drift_share_threshold: float
    feature_drift_threshold: float
    model_quality: float | None
    model_health_score: float | None
    model_age_days: float | None
    average_latency_ms: float | None
    p95_latency_ms: float | None
    policy_action: str | None
    policy_reason: str | None
    features: dict[str, FeatureDriftResponse]
    prediction_drift: dict[str, float | bool | None]
    shadow_canary: ShadowCanaryResponse | None = None


def load_model():
    """Load the model assigned to the MLflow production alias."""
    client = mlflow.MlflowClient()

    try:
        production_version = client.get_model_version_by_alias(
            name=MODEL_NAME,
            alias="production",
        )
    except Exception as exc:
        raise RuntimeError(
            f"No production model configured for {MODEL_NAME}"
        ) from exc

    model_uri = (
        f"models:/{MODEL_NAME}@production"
    )

    model = mlflow.sklearn.load_model(model_uri)

    return (
        model,
        str(production_version.version),
        production_version.creation_timestamp,
    )


MODEL, MODEL_VERSION, MODEL_CREATED_AT_MS = load_model()


def load_candidate_model():
    """Load the model assigned to the candidate alias, if there is one."""

    try:
        candidate_version = mlflow.MlflowClient().get_model_version_by_alias(
            name=MODEL_NAME,
            alias=CANDIDATE_ALIAS,
        )
    except Exception:
        return None, None

    version = str(candidate_version.version)
    try:
        model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{version}")
    except Exception:
        logger.warning(
            "Could not load candidate model version %s; shadow scoring is off.",
            version,
            exc_info=True,
        )
        return None, None

    return model, version


CANDIDATE_MODEL, CANDIDATE_VERSION = load_candidate_model()

_model_lock = threading.Lock()
_last_model_check = time.monotonic()


def refresh_model_if_alias_changed() -> bool:
    """Reload served models when the production or candidate alias moves.

    The registry is checked at most once per refresh interval. If the
    production check or load fails, the current model keeps serving. Aliases
    are only read, never changed. Returns whether production was reloaded.
    """

    global _last_model_check

    with _model_lock:
        now = time.monotonic()
        if now - _last_model_check < MODEL_REFRESH_INTERVAL_SECONDS:
            return False
        _last_model_check = now

        production_reloaded = _refresh_production_model()
        _refresh_candidate_model()
        return production_reloaded


def _refresh_production_model() -> bool:
    global MODEL, MODEL_VERSION, MODEL_CREATED_AT_MS

    try:
        production_version = mlflow.MlflowClient().get_model_version_by_alias(
            name=MODEL_NAME,
            alias="production",
        )
        version = str(production_version.version)
        if version == MODEL_VERSION:
            return False

        model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{version}")
    except Exception:
        logger.warning(
            "Could not refresh the production model; "
            "continuing to serve version %s.",
            MODEL_VERSION,
            exc_info=True,
        )
        return False

    logger.info(
        "Production alias moved from version %s to %s; reloaded model.",
        MODEL_VERSION,
        version,
    )
    MODEL = model
    MODEL_VERSION = version
    MODEL_CREATED_AT_MS = production_version.creation_timestamp
    return True


def _refresh_candidate_model() -> None:
    global CANDIDATE_MODEL, CANDIDATE_VERSION

    try:
        candidate_version = mlflow.MlflowClient().get_model_version_by_alias(
            name=MODEL_NAME,
            alias=CANDIDATE_ALIAS,
        )
    except Exception:
        # A missing alias means there is no candidate to shadow.
        if CANDIDATE_VERSION is not None:
            logger.info("Candidate alias removed; shadow scoring is off.")
        CANDIDATE_MODEL, CANDIDATE_VERSION = None, None
        return

    version = str(candidate_version.version)
    if version == CANDIDATE_VERSION:
        return

    try:
        model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{version}")
    except Exception:
        logger.warning(
            "Could not load candidate model version %s; shadow scoring is off.",
            version,
            exc_info=True,
        )
        CANDIDATE_MODEL, CANDIDATE_VERSION = None, None
        return

    logger.info("Shadow scoring candidate model version %s.", version)
    CANDIDATE_MODEL, CANDIDATE_VERSION = model, version


def current_model():
    """Return a consistent model, version, and registration time."""

    refresh_model_if_alias_changed()
    with _model_lock:
        return MODEL, MODEL_VERSION, MODEL_CREATED_AT_MS


def current_candidate():
    """Return the shadow candidate model and version, if one is loaded."""

    with _model_lock:
        return CANDIDATE_MODEL, CANDIDATE_VERSION


def shadow_predict(candidate_model, features: pd.DataFrame) -> int | None:
    """Score the candidate without letting its failures affect serving."""

    try:
        return int(candidate_model.predict(features)[0])
    except Exception:
        logger.warning("Shadow candidate prediction failed.", exc_info=True)
        return None


_traffic_random = random.Random()
_canary_lock = threading.Lock()
# Candidate version whose latest canary comparison said BLOCK; it serves no
# traffic until a later comparison no longer blocks it.
_blocked_candidate_version: str | None = None

# With DATABASE_URL, the block is shared through Postgres, so a replica that
# did not run the comparison also stops routing to a blocked candidate.
CANARY_STATE_DOCUMENT = "canary_traffic"
CANARY_STATE_REFRESH_SECONDS = 5.0
_canary_refresh_lock = threading.Lock()
_canary_state_checked_at: float | None = None
_canary_state_readable = True


def _refresh_shared_canary_state() -> None:
    """Re-read the shared block at most every few seconds.

    Only one thread reads at a time and none holds the canary lock while
    reading, so a slow database delays at most that one request.
    """

    global _blocked_candidate_version, _canary_state_checked_at
    global _canary_state_readable

    if not DATABASE_URL:
        return
    now = time.monotonic()
    if (
        _canary_state_checked_at is not None
        and now - _canary_state_checked_at < CANARY_STATE_REFRESH_SECONDS
    ):
        return
    if not _canary_refresh_lock.acquire(blocking=False):
        return
    try:
        _canary_state_checked_at = now
        try:
            blocked = read_document(DATABASE_URL, CANARY_STATE_DOCUMENT).get(
                "blocked_candidate_version"
            )
        except Exception:
            logger.warning(
                "Could not read the shared canary state; production serves "
                "every request until it can be read.",
                exc_info=True,
            )
            with _canary_lock:
                _canary_state_readable = False
            return
        with _canary_lock:
            _blocked_candidate_version = blocked
            _canary_state_readable = True
    finally:
        _canary_refresh_lock.release()


def canary_traffic_active(candidate_version: str | None) -> bool:
    """Whether the candidate currently serves a share of predictions."""

    if candidate_version is None or CANARY_TRAFFIC_PERCENT_SETTING <= 0:
        return False
    _refresh_shared_canary_state()
    with _canary_lock:
        # Unknown shared state pauses the split: production is the safe side.
        return (
            _canary_state_readable
            and candidate_version != _blocked_candidate_version
        )


def route_to_candidate(candidate_version: str | None) -> bool:
    """Pick the candidate for this request with the configured probability."""

    if not canary_traffic_active(candidate_version):
        return False
    with _canary_lock:
        draw = _traffic_random.random() * 100
    return draw < CANARY_TRAFFIC_PERCENT_SETTING


def update_canary_traffic(
    candidate_version: str | None,
    shadow_canary: ShadowCanaryResponse | None,
) -> None:
    """Pause the traffic split while the comparison blocks the candidate."""

    global _blocked_candidate_version

    with _canary_lock:
        if shadow_canary is not None and shadow_canary.decision == "BLOCK":
            if _blocked_candidate_version != shadow_canary.candidate_version:
                logger.warning(
                    "Canary traffic paused: candidate version %s is blocked.",
                    shadow_canary.candidate_version,
                )
            _blocked_candidate_version = shadow_canary.candidate_version
        elif shadow_canary is not None or candidate_version is None:
            _blocked_candidate_version = None
        blocked = _blocked_candidate_version
    _share_canary_block(blocked)
    CANARY_TRAFFIC_ACTIVE.set(1 if canary_traffic_active(candidate_version) else 0)


def _share_canary_block(blocked: str | None) -> None:
    """Publish this evaluation's block to the other replicas."""

    global _canary_state_checked_at, _canary_state_readable

    if not DATABASE_URL:
        return
    try:
        with locked_document(DATABASE_URL, CANARY_STATE_DOCUMENT) as state:
            state["blocked_candidate_version"] = blocked
    except Exception:
        logger.warning("Could not share the canary state.", exc_info=True)
        return
    with _canary_lock:
        _canary_state_checked_at = time.monotonic()
        _canary_state_readable = True


def update_shadow_canary_metrics(
    shadow_canary: ShadowCanaryResponse | None,
) -> None:
    """Publish the latest shadow canary comparison as Prometheus gauges."""

    def gauge_value(value: float | None) -> float:
        return float("nan") if value is None else value

    if shadow_canary is None:
        SHADOW_CANARY_ACTIVE.set(0)
        SHADOW_CANARY_LABELED_COUNT.set(0)
        for model_role in ("production", "candidate"):
            SHADOW_CANARY_ACCURACY.labels(model=model_role).set(float("nan"))
        SHADOW_CANARY_BLOCKED.set(float("nan"))
        return

    SHADOW_CANARY_ACTIVE.set(1)
    SHADOW_CANARY_LABELED_COUNT.set(shadow_canary.labeled_count)
    SHADOW_CANARY_ACCURACY.labels(model="production").set(
        gauge_value(shadow_canary.production_accuracy)
    )
    SHADOW_CANARY_ACCURACY.labels(model="candidate").set(
        gauge_value(shadow_canary.candidate_accuracy)
    )
    SHADOW_CANARY_BLOCKED.set(
        {"BLOCK": 1.0, "PROMOTE": 0.0}.get(shadow_canary.decision, float("nan"))
    )


def build_shadow_canary(
    model_version: str,
    candidate_version: str | None,
) -> ShadowCanaryResponse | None:
    """Compare production and candidate on the same labeled requests."""

    if candidate_version is None:
        return None

    production_quality, candidate_quality = load_shadow_comparison(
        MONITORING_DB_PATH,
        model_version,
        candidate_version,
        limit=MAX_PRODUCTION_OBSERVATIONS,
    )
    labeled_count = production_quality.correct + production_quality.incorrect

    if labeled_count < MIN_PRODUCTION_OBSERVATIONS:
        decision = "INSUFFICIENT_DATA"
    else:
        decision = evaluate_canary(
            candidate_version=candidate_version,
            candidate_metric=candidate_quality.accuracy,
            baseline_metric=production_quality.accuracy,
            threshold=SHADOW_CANARY_THRESHOLD,
        ).decision

    return ShadowCanaryResponse(
        candidate_version=candidate_version,
        labeled_count=labeled_count,
        production_accuracy=production_quality.accuracy,
        candidate_accuracy=candidate_quality.accuracy,
        threshold=SHADOW_CANARY_THRESHOLD,
        decision=decision,
    )


@app.get("/health")
def health():
    _, model_version, _ = current_model()
    _, candidate_version = current_candidate()
    if candidate_version == model_version:
        candidate_version = None
    return {
        "status": "healthy",
        "model_name": MODEL_NAME,
        "model_version": model_version,
        "candidate_version": candidate_version,
        "canary_traffic_percent": CANARY_TRAFFIC_PERCENT_SETTING,
        "canary_traffic_active": canary_traffic_active(candidate_version),
    }


def require_approval_token(authorization: str | None = Header(default=None)) -> None:
    """Allow a request only with ``Authorization: Bearer <APPROVAL_TOKEN>``."""

    if APPROVAL_TOKEN is None:
        raise HTTPException(
            status_code=403,
            detail="Approval endpoints are disabled; set APPROVAL_TOKEN to enable them.",
        )
    scheme, _, presented = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(
        presented.strip().encode(), APPROVAL_TOKEN.encode()
    ):
        raise HTTPException(
            status_code=401,
            detail="A valid approval token is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )


class ApprovalDecision(BaseModel):
    by: str = Field(min_length=1, max_length=100)


@app.get("/approvals", dependencies=[Depends(require_approval_token)])
def list_approvals():
    """List approval requests, as the approvals command line does."""

    return {"requests": approval_store().list()}


@app.post(
    "/approvals/{request_id}/approve",
    dependencies=[Depends(require_approval_token)],
)
def approve_request(request_id: str, decision: ApprovalDecision):
    """Approve a pending request; the action runs at its next decision."""

    return _decide_request(approval_store().approve, request_id, decision)


@app.post(
    "/approvals/{request_id}/reject",
    dependencies=[Depends(require_approval_token)],
)
def reject_request(request_id: str, decision: ApprovalDecision):
    """Reject a pending request until it expires."""

    return _decide_request(approval_store().reject, request_id, decision)


def _decide_request(decide, request_id: str, decision: ApprovalDecision) -> dict:
    try:
        record = decide(request_id, decision.by.strip())
    except ApprovalNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ApprovalError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    logger.warning(
        "Approval request %s for %s %s by %s through the API.",
        request_id,
        record["action"],
        record["status"],
        record["decided_by"],
    )
    return record


def publish_pending_approvals() -> None:
    """Export pending approval requests so an alert can tell a person."""

    try:
        counts = approval_store().pending_counts()
    except (OSError, ValueError, KeyError):
        logger.exception("Could not read approval requests for metrics.")
        return
    for action in sorted({action.value for action in API_REAL_ACTIONS} | set(counts)):
        PENDING_APPROVALS.labels(action=action).set(counts.get(action, 0))


@app.get("/metrics")
def metrics():
    """Expose Prometheus metrics."""
    publish_pending_approvals()
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )


def update_monitoring_metrics(
    *,
    observation_count: int,
    quality_observation_count: int,
    drift_detected: bool,
    drifted_feature_count: int,
    drift_share: float,
    evaluated: bool,
    model_quality: float | None,
    feature_drift: dict[str, dict[str, float | bool | None]] | None,
    prediction_drift: dict[str, float | bool | None] | None,
    average_latency_ms: float | None,
    p95_latency_ms: float | None,
    model_health_score: float | None,
    model_age_days: float | None,
) -> None:
    MONITORING_OBSERVATION_COUNT.set(observation_count)
    MONITORING_QUALITY_OBSERVATION_COUNT.set(quality_observation_count)
    MONITORING_DRIFT_SHARE.set(drift_share)
    MONITORING_EVALUATED.set(1 if evaluated else 0)
    MONITORING_EVALUATION_TIMESTAMP.set(time.time())
    DRIFT_DETECTED.set(1 if drift_detected else 0)
    DRIFTED_FEATURE_COUNT.set(drifted_feature_count)
    MODEL_QUALITY.set(
        float("nan") if model_quality is None else model_quality
    )
    for feature in FEATURE_COLUMNS:
        feature_result = (feature_drift or {}).get(feature, {})
        drift_score = feature_result.get("drift_score")
        drift_detected = feature_result.get("drift_detected")
        FEATURE_DRIFT_SCORE.labels(feature=feature).set(
            float("nan") if drift_score is None else drift_score
        )
        FEATURE_DRIFT_DETECTED.labels(feature=feature).set(
            float("nan")
            if drift_detected is None
            else 1 if drift_detected else 0
        )
    prediction_result = prediction_drift or {}
    prediction_score = prediction_result.get("drift_score")
    prediction_detected = prediction_result.get("drift_detected")
    PREDICTION_DRIFT_SCORE.set(
        float("nan") if prediction_score is None else prediction_score
    )
    PREDICTION_DRIFT_DETECTED.set(
        float("nan")
        if prediction_detected is None
        else 1 if prediction_detected else 0
    )
    MONITORING_AVERAGE_LATENCY_MS.set(
        float("nan")
        if average_latency_ms is None
        else average_latency_ms
    )
    MONITORING_P95_LATENCY_MS.set(
        float("nan")
        if p95_latency_ms is None
        else p95_latency_ms
    )
    if p95_latency_ms is not None:
        MODEL_LATENCY_MS.set(p95_latency_ms)
    MODEL_HEALTH_SCORE.set(
        float("nan")
        if model_health_score is None
        else model_health_score
    )
    MODEL_AGE_DAYS.set(
        float("nan") if model_age_days is None else model_age_days
    )


@app.get(
    "/monitoring/drift",
    response_model=DriftMonitoringResponse,
)
def monitoring_drift():
    """Report drift and quality from recent predictions served locally."""
    return evaluate_monitoring()


_evaluation_lock = threading.Lock()
_last_scheduled_audit: tuple[tuple[str, str, str], float] | None = None


def evaluate_monitoring(*, scheduled: bool = False) -> DriftMonitoringResponse:
    """Evaluate monitoring once; requests and the scheduler share this."""

    with _evaluation_lock:
        return _evaluate_monitoring(scheduled=scheduled)


def _should_audit_scheduled_decision(key: tuple[str, str, str]) -> bool:
    """Record a scheduled decision when it changes or the heartbeat is due.

    Called while holding the evaluation lock.
    """

    global _last_scheduled_audit

    now = time.monotonic()
    if _last_scheduled_audit is not None:
        last_key, last_recorded_at = _last_scheduled_audit
        if (
            key == last_key
            and now - last_recorded_at < MONITORING_AUDIT_HEARTBEAT_SECONDS
        ):
            return False

    _last_scheduled_audit = (key, now)
    return True


def start_scheduled_monitoring(
    stop_event: threading.Event,
    interval_seconds: float | None = None,
) -> threading.Thread | None:
    """Start background monitoring unless the interval disables it."""

    interval = (
        MONITORING_INTERVAL_SECONDS
        if interval_seconds is None
        else interval_seconds
    )
    if interval <= 0:
        logger.info("Scheduled monitoring is disabled.")
        MONITORING_SCHEDULER_LEADER.set(0)
        return None

    # With DATABASE_URL, replicas share one schedule: only the process
    # holding the lock evaluates, and another takes over if it goes away.
    leader = LeaderLock(DATABASE_URL or None, "monitoring-scheduler")

    def scheduled_evaluation() -> None:
        try:
            leading = leader.try_acquire()
        except Exception:
            MONITORING_SCHEDULER_LEADER.set(0)
            raise
        MONITORING_SCHEDULER_LEADER.set(1 if leading else 0)
        if leading:
            evaluate_monitoring(scheduled=True)

    def run() -> None:
        try:
            run_scheduled_monitoring(stop_event, interval, scheduled_evaluation)
        finally:
            leader.release()
            MONITORING_SCHEDULER_LEADER.set(0)

    worker = threading.Thread(
        target=run,
        name="ml-sentinel-monitoring",
        daemon=True,
    )
    worker.start()
    return worker


def run_scheduled_monitoring(
    stop_event: threading.Event,
    interval_seconds: float,
    evaluate,
) -> None:
    """Evaluate every interval until stopped; failures do not end the loop."""

    while not stop_event.wait(interval_seconds):
        try:
            evaluate()
        except Exception:
            logger.exception("Scheduled monitoring evaluation failed.")


def _evaluate_monitoring(*, scheduled: bool = False) -> DriftMonitoringResponse:
    model, model_version, model_created_at_ms = current_model()
    _, candidate_version = current_candidate()
    if candidate_version == model_version:
        candidate_version = None
    shadow_canary = build_shadow_canary(model_version, candidate_version)
    update_shadow_canary_metrics(shadow_canary)
    update_canary_traffic(candidate_version, shadow_canary)
    production_data, quality = load_recent_predictions(
        MONITORING_DB_PATH,
        model_version,
        limit=MAX_PRODUCTION_OBSERVATIONS,
    )
    average_latency_ms, p95_latency_ms = load_recent_latency(
        MONITORING_DB_PATH,
        model_version,
        limit=MAX_PRODUCTION_OBSERVATIONS,
    )
    quality_observation_count = quality.correct + quality.incorrect
    current_model_age_days = model_age_days(model_created_at_ms)

    if len(production_data) < MIN_PRODUCTION_OBSERVATIONS:
        update_monitoring_metrics(
            observation_count=len(production_data),
            quality_observation_count=quality_observation_count,
            drift_detected=False,
            drifted_feature_count=0,
            drift_share=0.0,
            evaluated=False,
            model_quality=quality.accuracy,
            feature_drift=None,
            prediction_drift=None,
            average_latency_ms=average_latency_ms,
            p95_latency_ms=p95_latency_ms,
            model_health_score=None,
            model_age_days=current_model_age_days,
        )
        return DriftMonitoringResponse(
            monitoring_status="insufficient_data",
            observation_count=len(production_data),
            quality_observation_count=quality_observation_count,
            drift_detected=False,
            drifted_feature_count=0,
            total_feature_count=len(FEATURE_COLUMNS),
            drift_share=0.0,
            drift_share_threshold=DRIFT_SHARE_THRESHOLD,
            feature_drift_threshold=FEATURE_DRIFT_THRESHOLD,
            model_quality=quality.accuracy,
            model_health_score=None,
            model_age_days=current_model_age_days,
            average_latency_ms=average_latency_ms,
            p95_latency_ms=p95_latency_ms,
            policy_action=None,
            policy_reason=None,
            features={},
            prediction_drift={
                "drift_detected": False,
                "drift_score": None,
                "drift_threshold": 0.1,
            },
            shadow_canary=shadow_canary,
        )

    reference_data = pd.read_csv(REFERENCE_DATA_PATH)
    # Prediction drift compares this model with its own reference
    # predictions, so requests other versions served are left out.
    served_by_production = production_data["model_version"] == model_version
    production_predictions = (
        production_data.loc[served_by_production, "prediction"]
        if served_by_production.any()
        else None
    )
    production_features = production_data[FEATURE_COLUMNS]
    reference_predictions = pd.Series(
        model.predict(reference_data[FEATURE_COLUMNS]),
        dtype=int,
    )
    snapshot = collect_monitoring_snapshot(
        reference_data,
        production_features,
        quality,
        latency_ms=p95_latency_ms,
        reference_predictions=reference_predictions,
        production_predictions=production_predictions,
        model_age_days=current_model_age_days,
    )
    # Route the decision through the controller so it is audited. The
    # executor is dry-run unless ALLOWED_REAL_ACTIONS is set.
    record = True
    if scheduled:
        planned_action, planned_reason = evaluate_policy_with_reason(
            snapshot.signals
        )
        record = _should_audit_scheduled_decision(
            (planned_action.value, planned_reason, model_version)
        )
    decision = ReliabilityController(
        executor=ACTION_EXECUTOR,
        audit_log_path=str(DECISION_LOG_PATH),
    ).evaluate_and_act(
        snapshot.signals,
        record=record,
        trigger="scheduled" if scheduled else "request",
    )
    action, policy_reason = decision.action, decision.policy_reason
    update_monitoring_metrics(
        observation_count=len(production_data),
        quality_observation_count=quality_observation_count,
        drift_detected=snapshot.signals.drift_detected,
        drifted_feature_count=snapshot.drifted_feature_count,
        drift_share=snapshot.drift_share,
        evaluated=True,
        model_quality=snapshot.signals.model_quality,
        feature_drift=snapshot.feature_drift,
        prediction_drift=snapshot.prediction_drift,
        average_latency_ms=average_latency_ms,
        p95_latency_ms=p95_latency_ms,
        model_health_score=snapshot.model_health_score,
        model_age_days=current_model_age_days,
    )

    return DriftMonitoringResponse(
        monitoring_status="evaluated",
        observation_count=len(production_data),
        quality_observation_count=quality_observation_count,
        drift_detected=snapshot.signals.drift_detected,
        drifted_feature_count=snapshot.drifted_feature_count,
        total_feature_count=snapshot.total_feature_count,
        drift_share=snapshot.drift_share,
        drift_share_threshold=snapshot.drift_share_threshold,
        feature_drift_threshold=snapshot.feature_drift_threshold,
        model_quality=snapshot.signals.model_quality,
        model_health_score=snapshot.model_health_score,
        model_age_days=current_model_age_days,
        average_latency_ms=average_latency_ms,
        p95_latency_ms=p95_latency_ms,
        policy_action=action.value,
        policy_reason=policy_reason,
        features={
            name: FeatureDriftResponse(**details)
            for name, details in snapshot.feature_drift.items()
        },
        prediction_drift=snapshot.prediction_drift,
        shadow_canary=shadow_canary,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    model, model_version, _ = current_model()
    candidate_model, candidate_version = current_candidate()
    if candidate_version == model_version:
        candidate_model, candidate_version = None, None
    start_time = time.perf_counter()

    try:
        features = pd.DataFrame(
            [
                {
                    "temperature": request.temperature,
                    "pressure": request.pressure,
                    "vibration": request.vibration,
                    "load": request.load,
                }
            ]
        )

        served_by = "production"
        served_version = model_version
        if route_to_candidate(candidate_version):
            try:
                prediction = int(candidate_model.predict(features)[0])
                served_by, served_version = "candidate", candidate_version
            except Exception:
                logger.warning(
                    "Candidate prediction failed; production served the "
                    "request.",
                    exc_info=True,
                )
                CANARY_FALLBACK_COUNT.inc()
                start_time = time.perf_counter()
        if served_by == "production":
            prediction = int(model.predict(features)[0])
        if CHAOS_PREDICTION_DELAY_MS:
            time.sleep(CHAOS_PREDICTION_DELAY_MS / 1000)
        latency_seconds = time.perf_counter() - start_time

        # The other model is scored after latency is measured and never
        # changes the response.
        if served_by == "candidate":
            other_version = model_version
            other_prediction = shadow_predict(model, features)
        else:
            other_version = candidate_version
            other_prediction = (
                None
                if candidate_model is None
                else shadow_predict(candidate_model, features)
            )
        record_prediction(
            MONITORING_DB_PATH,
            features.iloc[0].to_dict(),
            prediction,
            request.actual_target,
            served_version,
            latency_ms=latency_seconds * 1000,
            shadow_prediction=other_prediction,
            shadow_model_version=(
                None if other_prediction is None else other_version
            ),
        )
        if request.actual_target is not None:
            result = (
                "correct"
                if prediction == request.actual_target
                else "incorrect"
            )

            QUALITY_COUNT.labels(
                model_name=MODEL_NAME,
                model_version=served_version,
                result=result,
            ).inc()

        PREDICTION_COUNT.labels(
            model_name=MODEL_NAME,
            model_version=served_version,
            prediction=str(prediction),
        ).inc()

        PREDICTION_LATENCY.labels(
            model_name=MODEL_NAME,
            model_version=served_version,
        ).observe(latency_seconds)

        return PredictionResponse(
            prediction=prediction,
            model_name=MODEL_NAME,
            model_version=served_version,
            latency_ms=latency_seconds * 1000,
            served_by=served_by,
        )

    except Exception:
        PREDICTION_ERRORS.labels(
            model_name=MODEL_NAME,
            model_version=model_version,
        ).inc()

        raise
