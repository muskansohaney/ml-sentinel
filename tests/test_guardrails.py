import json
from datetime import datetime, timedelta, timezone

import pytest

from ml_sentinel.control.actions import ActionExecutor, ActionResult
from ml_sentinel.control.controller import ReliabilityController
from ml_sentinel.control.guardrails import GuardedExecutor, GuardPolicy
from ml_sentinel.policy.engine import PolicyAction, ReliabilitySignals

START = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)


class FakeRealExecutor:
    """Stands in for a real executor; it only records what it was asked."""

    dry_run = False

    def __init__(self, status="COMPLETED"):
        self.status = status
        self.actions = []

    def execute(self, action):
        self.actions.append(action)
        return ActionResult(action=action, status=self.status, message="ran")


class Clock:
    def __init__(self):
        self.now = START

    def __call__(self):
        return self.now

    def advance(self, **kwargs):
        self.now += timedelta(**kwargs)


@pytest.fixture
def guard(tmp_path):
    clock = Clock()

    def build(executor=None, **policy):
        policy.setdefault("kill_switch_path", tmp_path / "actions.disabled")
        policy.setdefault("state_path", tmp_path / "action_state.json")
        executor = executor or FakeRealExecutor()
        guarded = GuardedExecutor(executor, GuardPolicy(**policy), clock=clock)
        return guarded, executor

    build.clock = clock
    build.tmp_path = tmp_path
    return build


ALLOW_BOTH = frozenset({PolicyAction.RETRAIN, PolicyAction.ROLLBACK})


def test_dry_run_executor_passes_through_without_state(guard):
    guarded, _ = guard(ActionExecutor(dry_run=True))

    result = guarded.execute(PolicyAction.ROLLBACK)

    assert result.status == "DRY_RUN"
    assert not (guard.tmp_path / "action_state.json").exists()


def test_non_model_changing_actions_are_not_guarded(guard):
    guarded, executor = guard()

    assert guarded.execute(PolicyAction.KEEP).status == "COMPLETED"
    assert guarded.execute(PolicyAction.BLOCK_DEPLOYMENT).status == "COMPLETED"
    assert executor.actions == [PolicyAction.KEEP, PolicyAction.BLOCK_DEPLOYMENT]


def test_real_actions_are_not_allowed_by_default(guard):
    guarded, executor = guard()

    for action in (PolicyAction.RETRAIN, PolicyAction.ROLLBACK):
        result = guarded.execute(action)
        assert result.status == "SUPPRESSED"
        assert result.details == {"guard": "not_allowed"}

    assert executor.actions == []


def test_kill_switch_overrides_allowed_actions(guard):
    guarded, executor = guard(allowed_actions=ALLOW_BOTH)
    kill_switch = guard.tmp_path / "actions.disabled"
    kill_switch.touch()

    result = guarded.execute(PolicyAction.ROLLBACK)

    assert result.status == "SUPPRESSED"
    assert result.details == {"guard": "kill_switch"}
    assert executor.actions == []

    kill_switch.unlink()
    assert guarded.execute(PolicyAction.ROLLBACK).status == "COMPLETED"


def test_cooldown_limits_repeated_actions(guard):
    guarded, executor = guard(allowed_actions=ALLOW_BOTH)

    assert guarded.execute(PolicyAction.RETRAIN).status == "COMPLETED"
    guard.clock.advance(hours=1)
    result = guarded.execute(PolicyAction.RETRAIN)

    assert result.status == "SUPPRESSED"
    assert result.details == {
        "guard": "cooldown",
        "next_allowed_at": (START + timedelta(hours=24)).isoformat(),
    }
    # Each action has its own cooldown.
    assert guarded.execute(PolicyAction.ROLLBACK).status == "COMPLETED"

    guard.clock.advance(hours=23)
    assert guarded.execute(PolicyAction.RETRAIN).status == "COMPLETED"
    assert executor.actions == [
        PolicyAction.RETRAIN,
        PolicyAction.ROLLBACK,
        PolicyAction.RETRAIN,
    ]


def test_daily_limit_caps_real_actions(guard):
    guarded, executor = guard(
        allowed_actions=ALLOW_BOTH,
        cooldowns={},
        max_actions_per_day=2,
    )

    assert guarded.execute(PolicyAction.ROLLBACK).status == "COMPLETED"
    guard.clock.advance(hours=1)
    assert guarded.execute(PolicyAction.ROLLBACK).status == "COMPLETED"
    guard.clock.advance(hours=1)
    result = guarded.execute(PolicyAction.RETRAIN)

    assert result.status == "SUPPRESSED"
    assert result.details == {"guard": "daily_limit"}

    guard.clock.advance(hours=22)  # the first rollback leaves the window
    assert guarded.execute(PolicyAction.RETRAIN).status == "COMPLETED"
    assert len(executor.actions) == 3


def test_failed_attempts_count_toward_limits(guard):
    guarded, executor = guard(
        FakeRealExecutor(status="FAILED"),
        allowed_actions=ALLOW_BOTH,
    )

    assert guarded.execute(PolicyAction.ROLLBACK).status == "FAILED"
    guard.clock.advance(minutes=5)
    result = guarded.execute(PolicyAction.ROLLBACK)

    assert result.details["guard"] == "cooldown"
    assert executor.actions == [PolicyAction.ROLLBACK]


def test_history_survives_a_restart_and_drops_old_entries(guard):
    guarded, _ = guard(allowed_actions=ALLOW_BOTH, cooldowns={})
    guarded.execute(PolicyAction.RETRAIN)
    guard.clock.advance(hours=1)
    guarded.execute(PolicyAction.RETRAIN)

    restarted, executor = guard(allowed_actions=ALLOW_BOTH)
    guard.clock.advance(hours=2)
    result = restarted.execute(PolicyAction.RETRAIN)

    assert result.details["guard"] == "cooldown"
    assert executor.actions == []

    guard.clock.advance(days=3)
    restarted.execute(PolicyAction.ROLLBACK)
    state = json.loads((guard.tmp_path / "action_state.json").read_text())
    # Only the latest retrain is kept once it is older than a day.
    assert [entry["action"] for entry in state["executions"]] == [
        "RETRAIN",
        "ROLLBACK",
    ]
    assert state["executions"][0]["timestamp"] == (
        START + timedelta(hours=1)
    ).isoformat()


def test_guard_policy_rejects_invalid_settings():
    with pytest.raises(ValueError, match="Only RETRAIN and ROLLBACK"):
        GuardPolicy(allowed_actions=frozenset({PolicyAction.BLOCK_DEPLOYMENT}))
    with pytest.raises(ValueError, match="at least one"):
        GuardPolicy(max_actions_per_day=0)


def test_controller_refuses_an_unguarded_real_executor():
    with pytest.raises(ValueError, match="GuardedExecutor"):
        ReliabilityController(executor=ActionExecutor(dry_run=False))


def test_controller_audits_a_suppressed_action(guard, isolated_audit_log):
    guarded, executor = guard()
    controller = ReliabilityController(executor=guarded)

    decision = controller.evaluate_and_act(
        ReliabilitySignals(model_quality=0.95, latency_ms=900.0)
    )

    assert decision.action == PolicyAction.ROLLBACK
    assert decision.result.status == "SUPPRESSED"
    assert executor.actions == []
    event = json.loads(isolated_audit_log.read_text().splitlines()[-1])
    assert event["status"] == "SUPPRESSED"
    assert event["guard"] == "not_allowed"
