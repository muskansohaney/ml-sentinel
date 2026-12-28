import json
from datetime import datetime, timedelta, timezone

import pytest

from ml_sentinel.control.actions import ActionExecutor, ActionResult
from ml_sentinel.control.controller import ReliabilityController
from ml_sentinel.control.guardrails import GuardedExecutor, GuardPolicy
from ml_sentinel.policy.engine import PolicyAction, ReliabilitySignals

# The approvals command line uses the real clock, so start from now.
START = datetime.now(timezone.utc).replace(microsecond=0)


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


@pytest.fixture(params=["files", "postgres"])
def guard(request, tmp_path):
    """Build guarded executors on files, then on a shared Postgres."""

    clock = Clock()
    database_url = (
        request.getfixturevalue("postgres_url")
        if request.param == "postgres"
        else None
    )

    def build(executor=None, **policy):
        policy.setdefault("kill_switch_path", tmp_path / "actions.disabled")
        policy.setdefault("state_path", tmp_path / "action_state.json")
        policy.setdefault("approvals_path", tmp_path / "approvals.json")
        policy.setdefault("database_url", database_url)
        # Approval has its own tests; the others check one safeguard each.
        policy.setdefault("require_approval", False)
        executor = executor or FakeRealExecutor()
        guarded = GuardedExecutor(executor, GuardPolicy(**policy), clock=clock)
        return guarded, executor

    build.clock = clock
    build.tmp_path = tmp_path
    build.database_url = database_url
    # Where approval requests live, for the approvals command line.
    build.approvals_location = database_url or str(tmp_path / "approvals.json")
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
    from ml_sentinel.control.guardrails import STATE_DOCUMENT
    from ml_sentinel.storage import read_document

    state = read_document(
        guard.database_url or guard.tmp_path / "action_state.json",
        STATE_DOCUMENT,
    )
    # Only the latest retrain is kept once it is older than a day.
    assert [entry["action"] for entry in state["executions"]] == [
        "RETRAIN",
        "ROLLBACK",
    ]
    assert state["executions"][0]["timestamp"] == (
        START + timedelta(hours=1)
    ).isoformat()


def test_guard_policy_rejects_invalid_settings():
    with pytest.raises(ValueError, match="Only RETRAIN, ROLLBACK and BLOCK_DEPLOYMENT"):
        GuardPolicy(allowed_actions=frozenset({PolicyAction.KEEP}))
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


def approvals_cli(guard, *args):
    """Run the approvals command line on the store the guard uses."""

    from ml_sentinel.control.approvals import main

    return main(["--path", guard.approvals_location, *args])


def test_real_action_waits_for_approval_and_uses_it_once(guard, capsys):
    guarded, executor = guard(allowed_actions=ALLOW_BOTH, require_approval=True)

    first = guarded.execute(PolicyAction.ROLLBACK)
    guard.clock.advance(minutes=1)
    second = guarded.execute(PolicyAction.ROLLBACK)

    assert first.status == "SUPPRESSED"
    assert first.details["guard"] == "pending_approval"
    # Repeated decisions reuse the open request instead of adding more.
    assert second.details["approval_id"] == first.details["approval_id"]
    assert executor.actions == []

    request_id = first.details["approval_id"]
    assert approvals_cli(guard, "approve", request_id, "--by", "ops") == 0
    assert "Nothing runs now" in capsys.readouterr().out
    assert executor.actions == []  # approving alone runs nothing

    ran = guarded.execute(PolicyAction.ROLLBACK)
    assert ran.status == "COMPLETED"
    assert ran.details == {"approval_id": request_id}
    assert executor.actions == [PolicyAction.ROLLBACK]

    # The approval is used up; the next rollback needs a new request.
    guard.clock.advance(hours=2)
    again = guarded.execute(PolicyAction.ROLLBACK)
    assert again.details["guard"] == "pending_approval"
    assert again.details["approval_id"] != request_id


def test_rejected_request_holds_until_it_expires(guard):
    guarded, executor = guard(allowed_actions=ALLOW_BOTH, require_approval=True)
    request_id = guarded.execute(PolicyAction.RETRAIN).details["approval_id"]
    assert approvals_cli(guard, "reject", request_id, "--by", "ops") == 0

    guard.clock.advance(hours=1)
    rejected = guarded.execute(PolicyAction.RETRAIN)
    assert rejected.details == {"guard": "rejected", "approval_id": request_id}

    guard.clock.advance(hours=24)
    renewed = guarded.execute(PolicyAction.RETRAIN)
    assert renewed.details["guard"] == "pending_approval"
    assert renewed.details["approval_id"] != request_id
    assert executor.actions == []


def test_approval_expires_unused(guard):
    guarded, executor = guard(allowed_actions=ALLOW_BOTH, require_approval=True)
    request_id = guarded.execute(PolicyAction.ROLLBACK).details["approval_id"]
    approvals_cli(guard, "approve", request_id, "--by", "ops")

    guard.clock.advance(hours=25)
    result = guarded.execute(PolicyAction.ROLLBACK)

    assert result.details["guard"] == "pending_approval"
    assert executor.actions == []
    statuses = {
        record["id"]: record["status"] for record in guarded.approvals.list()
    }
    assert statuses[request_id] == "expired"


def test_approval_for_one_action_does_not_run_another(guard):
    guarded, executor = guard(allowed_actions=ALLOW_BOTH, require_approval=True)
    request_id = guarded.execute(PolicyAction.RETRAIN).details["approval_id"]
    approvals_cli(guard, "approve", request_id, "--by", "ops")

    result = guarded.execute(PolicyAction.ROLLBACK)

    assert result.details["guard"] == "pending_approval"
    assert executor.actions == []


def test_other_safeguards_apply_before_asking_for_approval(guard):
    guarded, _ = guard(require_approval=True)  # nothing allowed

    result = guarded.execute(PolicyAction.ROLLBACK)

    assert result.details == {"guard": "not_allowed"}
    assert not (guard.tmp_path / "approvals.json").exists()


def test_approval_command_rejects_bad_decisions(guard, capsys):
    guarded, _ = guard(allowed_actions=ALLOW_BOTH, require_approval=True)
    request_id = guarded.execute(PolicyAction.ROLLBACK).details["approval_id"]

    assert approvals_cli(guard, "approve", "missing", "--by", "ops") == 1
    assert approvals_cli(guard, "approve", request_id, "--by", " ") == 1
    assert approvals_cli(guard, "approve", request_id, "--by", "ops") == 0
    assert approvals_cli(guard, "reject", request_id, "--by", "ops") == 1
    assert "not pending" in capsys.readouterr().out

    assert approvals_cli(guard, "list") == 0
    listing = capsys.readouterr().out
    assert request_id in listing and "approved by ops" in listing


def test_audit_records_the_approval_request(guard, isolated_audit_log):
    guarded, _ = guard(allowed_actions=ALLOW_BOTH, require_approval=True)
    controller = ReliabilityController(executor=guarded)

    controller.evaluate_and_act(
        ReliabilitySignals(model_quality=0.95, latency_ms=900.0)
    )

    event = json.loads(isolated_audit_log.read_text().splitlines()[-1])
    assert event["guard"] == "pending_approval"
    assert event["approval_id"] is not None


def test_default_paths_are_redirected_away_from_logs(tmp_path):
    from ml_sentinel.control.approvals import ApprovalStore

    policy = GuardPolicy()

    assert policy.kill_switch_path == tmp_path / "actions.disabled"
    assert policy.state_path == tmp_path / "action_state.json"
    assert policy.approvals_path == tmp_path / "approvals.json"
    assert ApprovalStore().path == tmp_path / "approvals.json"


def test_pending_counts_read_without_writing(tmp_path):
    from ml_sentinel.control.approvals import ApprovalStore

    clock = Clock()
    store = ApprovalStore(tmp_path / "approvals.json", clock=clock)
    assert store.pending_counts() == {}
    assert not (tmp_path / "approvals.json").exists()

    store.request("ROLLBACK")
    store.request("RETRAIN")
    store.approve(store.request("RETRAIN")["id"], "operator")
    before = (tmp_path / "approvals.json").read_text()
    assert store.pending_counts() == {"ROLLBACK": 1}

    clock.advance(hours=25)
    assert store.pending_counts() == {}
    assert (tmp_path / "approvals.json").read_text() == before
