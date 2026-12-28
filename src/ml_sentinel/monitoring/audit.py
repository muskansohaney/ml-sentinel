"""Audit events for reliability decisions.

Events go to a JSON Lines file by default, or to the ``decision_events``
table when the location is a ``postgresql://`` URL. List recent events
from either with::

    python -m ml_sentinel.monitoring.audit --limit 20
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from ml_sentinel.control.actions import ActionResult
from ml_sentinel.policy.engine import PolicyAction, ReliabilitySignals
from ml_sentinel.storage import append_event, recent_events

DEFAULT_AUDIT_LOG_PATH = Path("logs/decisions.jsonl")


def record_decision(
    signals: ReliabilitySignals,
    action: PolicyAction,
    result: ActionResult,
    log_path: str | Path = "logs/decisions.jsonl",
    *,
    policy_reason: str | None = None,
    trigger: str | None = None,
) -> None:
    """Record a reliability decision as an audit event.

    ``log_path`` is a JSON Lines file or a Postgres URL.

    ``trigger`` names what started the evaluation, such as ``"scheduled"``
    or ``"request"``; it is ``None`` for direct controller calls.
    """

    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "action": action.value,
        "policy_reason": policy_reason,
        "trigger": trigger,
        "status": result.status,
        "message": result.message,
        # Which safeguard suppressed a real action, if any.
        "guard": (result.details or {}).get("guard"),
        # The approval request a real action waited for or used, if any.
        "approval_id": (result.details or {}).get("approval_id"),
        "signals": {
            "drift_detected": signals.drift_detected,
            "prediction_drift_detected": signals.prediction_drift_detected,
            "prediction_drift_score": signals.prediction_drift_score,
            "prediction_drift_threshold": signals.prediction_drift_threshold,
            "drifted_feature_count": signals.drifted_feature_count,
            "total_feature_count": signals.total_feature_count,
            "feature_drift_share": signals.feature_drift_share,
            "feature_drift_threshold": signals.feature_drift_threshold,
            "drift_share_threshold": signals.drift_share_threshold,
            "feature_drift": signals.feature_drift,
            "latency_ms": signals.latency_ms,
            "latency_threshold_ms": signals.latency_threshold_ms,
            "model_quality": signals.model_quality,
            "quality_threshold": signals.quality_threshold,
            "quality_correct_count": signals.quality_correct_count,
            "quality_incorrect_count": signals.quality_incorrect_count,
            "model_health_score": signals.model_health_score,
            "model_age_days": signals.model_age_days,
            "max_model_age_days": signals.max_model_age_days,
        },
    }

    append_event(log_path, event)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Print recent reliability decisions as JSON lines.",
    )
    parser.add_argument(
        "--path",
        default=os.getenv("DATABASE_URL", "").strip()
        or os.getenv("DECISION_LOG_PATH", "").strip()
        or str(DEFAULT_AUDIT_LOG_PATH),
        help=(
            "Audit log file or postgresql:// URL (default: DATABASE_URL, "
            f"then DECISION_LOG_PATH, then {DEFAULT_AUDIT_LOG_PATH})."
        ),
    )
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args(argv)
    for event in recent_events(args.path, args.limit):
        print(json.dumps(event))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
