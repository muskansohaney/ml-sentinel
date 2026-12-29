from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ml_sentinel.control.actions import ActionExecutor, ActionResult
from ml_sentinel.control.guardrails import GuardedExecutor
from ml_sentinel.monitoring.audit import record_decision
from ml_sentinel.monitoring.metrics import (
    DRIFT_DETECTED,
    DRIFTED_FEATURE_COUNT,
    MODEL_AGE_DAYS,
    MODEL_HEALTH_SCORE,
    MODEL_LATENCY_MS,
    MODEL_QUALITY,
    RELIABILITY_ACTION,
)
from ml_sentinel.monitoring.service import MonitoringSnapshot
from ml_sentinel.policy.engine import (
    ReliabilitySignals,
    PolicyAction,
    evaluate_policy_with_reason,
)


DEFAULT_AUDIT_LOG_PATH: str | Path = "logs/decisions.jsonl"

# Results of an action that ran or was attempted. These are always audited,
# even when the caller asks to skip recording an unchanged decision.
EXECUTED_STATUSES = frozenset({"COMPLETED", "STARTED", "BLOCKED", "FAILED"})


@dataclass(frozen=True)
class ControlDecision:
    """Policy decision and resulting control action."""

    action: PolicyAction
    result: ActionResult
    policy_reason: str


class ReliabilityController:
    """Connect reliability signals, policy, and control actions."""

    def __init__(
        self,
        executor: ActionExecutor | GuardedExecutor | None = None,
        audit_log_path: str | Path | None = None,
    ) -> None:
        self.executor = executor or ActionExecutor()
        if (
            isinstance(self.executor, ActionExecutor)
            and not self.executor.dry_run
        ):
            # Real actions must pass the safeguards in GuardedExecutor.
            raise ValueError(
                "A real (non-dry-run) ActionExecutor must be wrapped in "
                "GuardedExecutor before the controller can use it."
            )
        # Resolve the default when constructed so tests can redirect it.
        self.audit_log_path = (
            DEFAULT_AUDIT_LOG_PATH if audit_log_path is None else audit_log_path
        )

    def evaluate_and_act(
        self,
        signals: ReliabilitySignals,
        *,
        record: bool = True,
        trigger: str | None = None,
    ) -> ControlDecision:
        """Evaluate reliability signals, publish metrics, execute, and audit.

        Set ``record`` to False to skip the audit event for this decision;
        an action that ran or failed is recorded anyway.
        ``trigger`` is recorded in the audit event to show what started it.
        """

        # Publish current reliability signals.
        DRIFT_DETECTED.set(
            1 if signals.drift_detected else 0
        )

        DRIFTED_FEATURE_COUNT.set(
            signals.drifted_feature_count
        )

        if signals.model_quality is not None:
            MODEL_QUALITY.set(
                signals.model_quality
            )

        if signals.latency_ms is not None:
            MODEL_LATENCY_MS.set(
                signals.latency_ms
            )

        MODEL_HEALTH_SCORE.set(
            float("nan")
            if signals.model_health_score is None
            else signals.model_health_score
        )

        MODEL_AGE_DAYS.set(
            float("nan")
            if signals.model_age_days is None
            else signals.model_age_days
        )

        action, policy_reason = evaluate_policy_with_reason(signals)

        # Reset action gauges so only the latest action is active.
        for policy_action in PolicyAction:
            RELIABILITY_ACTION.labels(
                action=policy_action.value,
            ).set(0)

        RELIABILITY_ACTION.labels(
            action=action.value,
        ).set(1)

        result = self.executor.execute(action)

        if record or result.status in EXECUTED_STATUSES:
            record_decision(
                signals,
                action,
                result,
                self.audit_log_path,
                policy_reason=policy_reason,
                trigger=trigger,
            )

        return ControlDecision(
            action=action,
            result=result,
            policy_reason=policy_reason,
        )

    def monitor_and_act(
        self,
        snapshot: MonitoringSnapshot,
    ) -> ControlDecision:
        """Execute the control loop using a monitoring snapshot."""

        return self.evaluate_and_act(snapshot.signals)
