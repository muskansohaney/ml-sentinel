"""Safeguards that must pass before a real model-changing action runs.

Dry-run executors never change a model, so their results pass through
unchanged. For a real executor, RETRAIN and ROLLBACK run only when the kill
switch is off, the action is explicitly allowed, its cooldown has passed,
and the daily cap has room. Otherwise the action is suppressed and the
reason is returned for the audit log.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from ml_sentinel.control.actions import ActionExecutor, ActionResult
from ml_sentinel.policy.engine import PolicyAction


# Actions that change which model serves. BLOCK_DEPLOYMENT only answers
# locally and KEEP does nothing, so neither is guarded.
MODEL_CHANGING_ACTIONS = frozenset({PolicyAction.RETRAIN, PolicyAction.ROLLBACK})

DEFAULT_KILL_SWITCH_PATH = Path("logs/actions.disabled")
DEFAULT_STATE_PATH = Path("logs/action_state.json")
DAY = timedelta(days=1)


@dataclass(frozen=True)
class GuardPolicy:
    """Limits on real model-changing actions.

    No action is allowed unless listed in ``allowed_actions``.
    """

    allowed_actions: frozenset[PolicyAction] = frozenset()
    cooldowns: dict[PolicyAction, timedelta] = field(
        default_factory=lambda: {
            PolicyAction.RETRAIN: timedelta(hours=24),
            PolicyAction.ROLLBACK: timedelta(hours=1),
        }
    )
    max_actions_per_day: int = 3
    kill_switch_path: Path = DEFAULT_KILL_SWITCH_PATH
    state_path: Path = DEFAULT_STATE_PATH

    def __post_init__(self) -> None:
        unsupported = set(self.allowed_actions) - MODEL_CHANGING_ACTIONS
        if unsupported:
            names = sorted(action.value for action in unsupported)
            raise ValueError(f"Only RETRAIN and ROLLBACK can be allowed: {names}")
        if self.max_actions_per_day < 1:
            raise ValueError("max_actions_per_day must be at least one.")


class GuardedExecutor:
    """Run an executor's real actions only when every safeguard passes."""

    def __init__(
        self,
        executor: ActionExecutor,
        policy: GuardPolicy | None = None,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.executor = executor
        self.policy = policy or GuardPolicy()
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._lock = threading.Lock()

    @property
    def dry_run(self) -> bool:
        return self.executor.dry_run

    def execute(self, action: PolicyAction) -> ActionResult:
        if self.executor.dry_run or action not in MODEL_CHANGING_ACTIONS:
            return self.executor.execute(action)

        with self._lock:
            now = self._clock()
            history = self._load_history(now)
            refusal = self._check(action, now, history)
            if refusal is not None:
                return refusal

            # Record the attempt before running it, so a failing or crashing
            # action still counts toward the cooldown and the daily cap.
            history.append({"action": action.value, "timestamp": now.isoformat()})
            self._save_history(history)

        return self.executor.execute(action)

    def _check(
        self,
        action: PolicyAction,
        now: datetime,
        history: list[dict[str, str]],
    ) -> ActionResult | None:
        if Path(self.policy.kill_switch_path).exists():
            return _suppressed(
                action,
                "kill_switch",
                "Real actions are disabled by the kill switch at "
                f"{self.policy.kill_switch_path}.",
            )

        if action not in self.policy.allowed_actions:
            return _suppressed(
                action,
                "not_allowed",
                f"{action.value} is not in the allowed real actions.",
            )

        cooldown = self.policy.cooldowns.get(action)
        last_run = max(
            (
                datetime.fromisoformat(entry["timestamp"])
                for entry in history
                if entry["action"] == action.value
            ),
            default=None,
        )
        if cooldown is not None and last_run is not None:
            next_allowed = last_run + cooldown
            if now < next_allowed:
                return _suppressed(
                    action,
                    "cooldown",
                    f"{action.value} last ran at {last_run.isoformat()}; "
                    f"the next run is allowed at {next_allowed.isoformat()}.",
                    next_allowed_at=next_allowed.isoformat(),
                )

        recent = [
            entry
            for entry in history
            if now - datetime.fromisoformat(entry["timestamp"]) < DAY
        ]
        if len(recent) >= self.policy.max_actions_per_day:
            return _suppressed(
                action,
                "daily_limit",
                f"{len(recent)} real actions ran in the last 24 hours; "
                f"the limit is {self.policy.max_actions_per_day}.",
            )

        return None

    def _load_history(self, now: datetime) -> list[dict[str, str]]:
        path = Path(self.policy.state_path)
        if not path.exists():
            return []
        history = json.loads(path.read_text(encoding="utf-8")).get("executions", [])
        # Keep the last day for the cap and the latest run of each action
        # for its cooldown; older entries are no longer needed.
        latest = {entry["action"]: entry for entry in history}
        return [
            entry
            for entry in history
            if now - datetime.fromisoformat(entry["timestamp"]) < DAY
            or latest[entry["action"]] is entry
        ]

    def _save_history(self, history: list[dict[str, str]]) -> None:
        path = Path(self.policy.state_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps({"executions": history}, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)


def _suppressed(
    action: PolicyAction,
    guard: str,
    message: str,
    **details: str,
) -> ActionResult:
    return ActionResult(
        action=action,
        status="SUPPRESSED",
        message=f"{action.value} suppressed: {message}",
        details={"guard": guard, **details},
    )
