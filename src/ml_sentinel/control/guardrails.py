"""Safeguards that must pass before a real model-changing action runs.

Dry-run executors never change a model, so their results pass through
unchanged. For a real executor, RETRAIN and ROLLBACK run only when the kill
switch is off, the action is explicitly allowed, its cooldown has passed,
the daily cap has room, and a person has approved the request. Otherwise
the action is suppressed and the reason is returned for the audit log.
BLOCK_DEPLOYMENT is guarded the same way when the executor has a deployment
platform, because it then changes the cluster.

State lives in files under ``logs/`` by default. With a ``database_url``,
safeguard history, approvals, and the kill switch live in Postgres, so
every API replica enforces the same cooldowns, cap, and approvals. Turn
the shared kill switch on or off with::

    python -m ml_sentinel.control.guardrails kill-switch on --by <name>
    python -m ml_sentinel.control.guardrails kill-switch off --by <name>
    python -m ml_sentinel.control.guardrails kill-switch status
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from ml_sentinel.control.actions import ActionExecutor, ActionResult
import ml_sentinel.control.approvals as approvals_module
from ml_sentinel.control.approvals import (
    DEFAULT_APPROVAL_TTL,
    REJECTED,
    ApprovalStore,
)
from ml_sentinel.policy.engine import PolicyAction
from ml_sentinel.storage import is_postgres, locked_document, read_document


# Actions that change which model serves. KEEP does nothing, and
# BLOCK_DEPLOYMENT only answers locally unless the executor has a
# deployment platform; see GuardedExecutor.guarded_actions.
MODEL_CHANGING_ACTIONS = frozenset({PolicyAction.RETRAIN, PolicyAction.ROLLBACK})
ALLOWABLE_ACTIONS = MODEL_CHANGING_ACTIONS | {PolicyAction.BLOCK_DEPLOYMENT}

DEFAULT_KILL_SWITCH_PATH = Path("logs/actions.disabled")
DEFAULT_STATE_PATH = Path("logs/action_state.json")
DAY = timedelta(days=1)
# Rows of the state_documents table on Postgres.
STATE_DOCUMENT = "action_state"
KILL_SWITCH_DOCUMENT = "kill_switch"


@dataclass(frozen=True)
class GuardPolicy:
    """Limits on real model-changing actions.

    No action is allowed unless listed in ``allowed_actions``. Paths left
    as ``None`` use the module defaults under ``logs/``, read when the
    policy is created so tests can redirect them. A ``database_url`` keeps
    history, approvals, and the kill switch in Postgres instead; the kill
    switch file is still honored as well.
    """

    allowed_actions: frozenset[PolicyAction] = frozenset()
    cooldowns: dict[PolicyAction, timedelta] = field(
        default_factory=lambda: {
            PolicyAction.RETRAIN: timedelta(hours=24),
            PolicyAction.ROLLBACK: timedelta(hours=1),
            PolicyAction.BLOCK_DEPLOYMENT: timedelta(hours=1),
        }
    )
    max_actions_per_day: int = 3
    kill_switch_path: Path | None = None
    state_path: Path | None = None
    # Each real action waits for a person to approve its request.
    require_approval: bool = True
    approvals_path: Path | None = None
    approval_ttl: timedelta = DEFAULT_APPROVAL_TTL
    database_url: str | None = None

    def __post_init__(self) -> None:
        if self.database_url is not None and not is_postgres(self.database_url):
            raise ValueError("database_url must be a postgresql:// URL.")
        defaults = {
            "kill_switch_path": DEFAULT_KILL_SWITCH_PATH,
            "state_path": DEFAULT_STATE_PATH,
            "approvals_path": approvals_module.DEFAULT_APPROVALS_PATH,
        }
        for name, default in defaults.items():
            if getattr(self, name) is None:
                object.__setattr__(self, name, default)
        unsupported = set(self.allowed_actions) - ALLOWABLE_ACTIONS
        if unsupported:
            names = sorted(action.value for action in unsupported)
            raise ValueError(
                f"Only RETRAIN, ROLLBACK and BLOCK_DEPLOYMENT can be allowed: {names}"
            )
        if self.max_actions_per_day < 1:
            raise ValueError("max_actions_per_day must be at least one.")

    @property
    def state_location(self) -> str | Path:
        return self.database_url or self.state_path

    @property
    def approvals_location(self) -> str | Path:
        return self.database_url or self.approvals_path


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
        self.approvals = ApprovalStore(
            self.policy.approvals_location,
            ttl=self.policy.approval_ttl,
            clock=self._clock,
        )

    @property
    def dry_run(self) -> bool:
        return self.executor.dry_run

    @property
    def guarded_actions(self) -> frozenset[PolicyAction]:
        if getattr(self.executor, "deployment_platform", None) is not None:
            return ALLOWABLE_ACTIONS
        return MODEL_CHANGING_ACTIONS

    def execute(self, action: PolicyAction) -> ActionResult:
        if self.executor.dry_run or action not in self.guarded_actions:
            return self.executor.execute(action)

        # The thread lock orders this process; the document lock orders
        # every process and replica sharing the state.
        with self._lock, locked_document(
            self.policy.state_location, STATE_DOCUMENT
        ) as state:
            now = self._clock()
            history = _recent_history(state.get("executions", []), now)
            refusal = self._check(action, now, history)
            if refusal is not None:
                return refusal

            approval_id = None
            if self.policy.require_approval:
                approval = self.approvals.take_approved(action.value)
                if approval is None:
                    return self._approval_refusal(action)
                approval_id = approval["id"]

            # Record the attempt before running it, so a failing or crashing
            # action still counts toward the cooldown and the daily cap.
            history.append({"action": action.value, "timestamp": now.isoformat()})
            state["executions"] = history

        result = self.executor.execute(action)
        if approval_id is None:
            return result
        return dataclasses.replace(
            result,
            details={**(result.details or {}), "approval_id": approval_id},
        )

    def _approval_refusal(self, action: PolicyAction) -> ActionResult:
        request = self.approvals.request(action.value)
        if request["status"] == REJECTED:
            return _suppressed(
                action,
                "rejected",
                f"request {request['id']} was rejected by "
                f"{request['decided_by']}; a new request can be made after "
                f"{request['expires_at']}.",
                approval_id=request["id"],
            )
        return _suppressed(
            action,
            "pending_approval",
            f"waiting for approval of request {request['id']}, which "
            f"expires at {request['expires_at']}. Approve it with: python -m "
            f"ml_sentinel.control.approvals approve {request['id']} --by <name>",
            approval_id=request["id"],
        )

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
        if self.policy.database_url:
            switch = kill_switch_status(self.policy.database_url)
            if switch.get("enabled"):
                return _suppressed(
                    action,
                    "kill_switch",
                    "Real actions are disabled by the shared kill switch, "
                    f"turned on by {switch.get('set_by')} at "
                    f"{switch.get('set_at')}.",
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


def _recent_history(
    history: list[dict[str, str]],
    now: datetime,
) -> list[dict[str, str]]:
    """Keep the last day for the cap and each action's latest run for its
    cooldown; older entries are no longer needed."""

    latest = {entry["action"]: entry for entry in history}
    return [
        entry
        for entry in history
        if now - datetime.fromisoformat(entry["timestamp"]) < DAY
        or latest[entry["action"]] is entry
    ]


def kill_switch_status(database_url: str) -> dict:
    """The shared kill switch: ``enabled``, ``set_by`` and ``set_at``."""

    return read_document(database_url, KILL_SWITCH_DOCUMENT)


def set_kill_switch(database_url: str, enabled: bool, set_by: str) -> dict:
    """Turn the shared kill switch on or off for every replica."""

    if not set_by.strip():
        raise ValueError("Turning the kill switch needs the name of who did it.")
    with locked_document(database_url, KILL_SWITCH_DOCUMENT) as switch:
        switch.update(
            enabled=enabled,
            set_by=set_by,
            set_at=datetime.now(timezone.utc).isoformat(),
        )
        return dict(switch)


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Turn the shared kill switch for real actions on or off.",
    )
    parser.add_argument(
        "--database-url",
        default=os.getenv("DATABASE_URL", "").strip(),
        help="Postgres URL (default: DATABASE_URL).",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    switch = commands.add_parser("kill-switch", help="Show or change it.")
    switch.add_argument("state", choices=("on", "off", "status"))
    switch.add_argument("--by", default="", help="Who changed it.")
    args = parser.parse_args(argv)

    if not is_postgres(args.database_url):
        print(
            "error: the shared kill switch needs DATABASE_URL. Without it, "
            f"create or remove the file {DEFAULT_KILL_SWITCH_PATH} instead."
        )
        return 1
    if args.state == "status":
        status = kill_switch_status(args.database_url)
    else:
        try:
            status = set_kill_switch(
                args.database_url, args.state == "on", args.by
            )
        except ValueError as error:
            print(f"error: {error}")
            return 1
    if not status:
        print("The shared kill switch is off; it has never been set.")
        return 0
    state = "on" if status["enabled"] else "off"
    print(
        f"The shared kill switch is {state}, set by {status['set_by']} "
        f"at {status['set_at']}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
