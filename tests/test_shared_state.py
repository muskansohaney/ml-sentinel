"""State shared by API replicas through Postgres.

Each test builds separate executors and stores on one database, as two
replicas would, and checks they enforce the same safeguards.
"""

import multiprocessing
from datetime import datetime, timezone

import pytest

from ml_sentinel.control.actions import ActionResult
from ml_sentinel.control.approvals import ApprovalStore
from ml_sentinel.control.guardrails import (
    GuardedExecutor,
    GuardPolicy,
    kill_switch_status,
    main as guardrails_main,
    set_kill_switch,
)
from ml_sentinel.monitoring.audit import main as audit_main
from ml_sentinel.policy.engine import PolicyAction
from ml_sentinel.storage import append_event, recent_events


ROLLBACK_ONLY = frozenset({PolicyAction.ROLLBACK})


class RecordingExecutor:
    dry_run = False

    def __init__(self):
        self.actions = []

    def execute(self, action):
        self.actions.append(action)
        return ActionResult(action=action, status="COMPLETED", message="ran")


def replica(database_url, tmp_path, **policy):
    """One API replica's guarded executor on the shared database."""

    executor = RecordingExecutor()
    policy.setdefault("allowed_actions", ROLLBACK_ONLY)
    policy.setdefault("require_approval", False)
    guarded = GuardedExecutor(
        executor,
        GuardPolicy(
            database_url=database_url,
            # Files that must stay unused: each replica has its own disk.
            kill_switch_path=tmp_path / "actions.disabled",
            state_path=tmp_path / "unused-state.json",
            approvals_path=tmp_path / "unused-approvals.json",
            **policy,
        ),
    )
    return guarded, executor


def test_replicas_share_the_cooldown(postgres_url, tmp_path):
    first, first_actions = replica(postgres_url, tmp_path / "a")
    second, second_actions = replica(postgres_url, tmp_path / "b")

    assert first.execute(PolicyAction.ROLLBACK).status == "COMPLETED"
    result = second.execute(PolicyAction.ROLLBACK)

    assert result.details["guard"] == "cooldown"
    assert (first_actions.actions, second_actions.actions) == (
        [PolicyAction.ROLLBACK],
        [],
    )
    assert not (tmp_path / "a" / "unused-state.json").exists()


def test_replicas_share_the_daily_cap(postgres_url, tmp_path):
    replicas = [
        replica(postgres_url, tmp_path / name, cooldowns={}, max_actions_per_day=2)
        for name in "abc"
    ]

    statuses = [guarded.execute(PolicyAction.ROLLBACK) for guarded, _ in replicas]

    assert [result.status for result in statuses] == [
        "COMPLETED",
        "COMPLETED",
        "SUPPRESSED",
    ]
    assert statuses[2].details["guard"] == "daily_limit"


def test_an_approval_from_one_replica_runs_once_on_another(postgres_url, tmp_path):
    first, _ = replica(postgres_url, tmp_path / "a", require_approval=True)
    second, second_actions = replica(postgres_url, tmp_path / "b", require_approval=True)

    waiting = first.execute(PolicyAction.ROLLBACK)
    request_id = waiting.details["approval_id"]
    # A person approves through any replica's API or the command line.
    ApprovalStore(postgres_url).approve(request_id, "ops")

    assert second.execute(PolicyAction.ROLLBACK).details["approval_id"] == request_id
    assert first.execute(PolicyAction.ROLLBACK).details["guard"] == "cooldown"
    assert second_actions.actions == [PolicyAction.ROLLBACK]
    assert not (tmp_path / "a" / "unused-approvals.json").exists()


def _race_for_one_approval(database_url, tmp_path, start):
    start.wait()
    guarded, _ = replica(database_url, tmp_path, require_approval=True)
    result = guarded.execute(PolicyAction.ROLLBACK)
    return result.status, (result.details or {}).get("guard")


def test_replicas_racing_for_one_approval_run_it_once(postgres_url, tmp_path):
    request = ApprovalStore(postgres_url).request("ROLLBACK")
    ApprovalStore(postgres_url).approve(request["id"], "ops")

    context = multiprocessing.get_context("spawn")
    with context.Manager() as manager:
        start = manager.Barrier(6)
        with context.Pool(6) as pool:
            results = pool.starmap(
                _race_for_one_approval,
                [(postgres_url, tmp_path / str(n), start) for n in range(6)],
            )

    assert sorted(results) == sorted(
        [("COMPLETED", None)] + [("SUPPRESSED", "cooldown")] * 5
    )


def test_shared_kill_switch_stops_every_replica(postgres_url, tmp_path):
    first, _ = replica(postgres_url, tmp_path / "a", cooldowns={})
    second, _ = replica(postgres_url, tmp_path / "b", cooldowns={})
    assert kill_switch_status(postgres_url) == {}

    set_kill_switch(postgres_url, True, "ops")
    for guarded in (first, second):
        result = guarded.execute(PolicyAction.ROLLBACK)
        assert result.details["guard"] == "kill_switch"
        assert "turned on by ops" in result.message

    set_kill_switch(postgres_url, False, "ops")
    assert second.execute(PolicyAction.ROLLBACK).status == "COMPLETED"
    with pytest.raises(ValueError, match="name"):
        set_kill_switch(postgres_url, True, " ")


def test_kill_switch_file_still_stops_its_own_replica(postgres_url, tmp_path):
    guarded, _ = replica(postgres_url, tmp_path)
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "actions.disabled").touch()

    assert guarded.execute(PolicyAction.ROLLBACK).details["guard"] == "kill_switch"


def test_kill_switch_command(postgres_url, monkeypatch, capsys):
    monkeypatch.setenv("DATABASE_URL", postgres_url)

    assert guardrails_main(["kill-switch", "status"]) == 0
    assert "never been set" in capsys.readouterr().out
    assert guardrails_main(["kill-switch", "on", "--by", "ops"]) == 0
    assert "is on, set by ops" in capsys.readouterr().out
    assert guardrails_main(["kill-switch", "on"]) == 1
    assert guardrails_main(["kill-switch", "off", "--by", "ops"]) == 0
    assert "is off, set by ops" in capsys.readouterr().out


def test_kill_switch_command_needs_a_database(monkeypatch, capsys):
    monkeypatch.delenv("DATABASE_URL", raising=False)

    assert guardrails_main(["kill-switch", "status"]) == 1
    assert "actions.disabled" in capsys.readouterr().out


def test_guard_policy_rejects_a_non_postgres_database_url():
    with pytest.raises(ValueError, match="postgresql://"):
        GuardPolicy(database_url="sqlite:///state.db")


def test_approvals_command_defaults_to_the_shared_database(
    postgres_url, monkeypatch, capsys
):
    from ml_sentinel.control.approvals import main as approvals_main

    request = ApprovalStore(postgres_url).request("ROLLBACK")
    monkeypatch.setenv("DATABASE_URL", postgres_url)

    assert approvals_main(["approve", request["id"], "--by", "ops"]) == 0
    assert ApprovalStore(postgres_url).take_approved("ROLLBACK")["id"] == request["id"]


@pytest.mark.parametrize("backend", ["files", "postgres"])
def test_audit_events_are_appended_and_listed(backend, tmp_path, request):
    location = (
        tmp_path / "decisions.jsonl"
        if backend == "files"
        else request.getfixturevalue("postgres_url")
    )
    assert recent_events(location) == []

    for index in range(5):
        append_event(location, {"index": index, "action": "KEEP"})

    assert [event["index"] for event in recent_events(location, limit=3)] == [2, 3, 4]
    with pytest.raises(ValueError):
        recent_events(location, limit=0)


def test_audit_command_lists_events_from_the_shared_database(
    postgres_url, monkeypatch, capsys
):
    monkeypatch.setenv("DATABASE_URL", postgres_url)
    append_event(postgres_url, {"action": "ROLLBACK", "status": "COMPLETED"})

    assert audit_main(["--limit", "5"]) == 0
    assert '"action": "ROLLBACK"' in capsys.readouterr().out


def test_controller_audits_to_postgres(postgres_url):
    from ml_sentinel.control.actions import ActionExecutor
    from ml_sentinel.control.controller import ReliabilityController
    from ml_sentinel.policy.engine import ReliabilitySignals

    ReliabilityController(
        executor=ActionExecutor(dry_run=True), audit_log_path=postgres_url
    ).evaluate_and_act(ReliabilitySignals(latency_ms=5000.0), trigger="scheduled")

    (event,) = recent_events(postgres_url)
    assert (event["action"], event["status"], event["trigger"]) == (
        "ROLLBACK",
        "DRY_RUN",
        "scheduled",
    )
    datetime.fromisoformat(event["timestamp"]).astimezone(timezone.utc)


def test_one_leader_at_a_time(postgres_url):
    from ml_sentinel.storage import LeaderLock

    first = LeaderLock(postgres_url, "job")
    second = LeaderLock(postgres_url, "job")
    other_job = LeaderLock(postgres_url, "other-job")
    try:
        assert first.try_acquire() is True
        assert second.try_acquire() is False
        assert first.try_acquire() is True  # still held
        assert other_job.try_acquire() is True

        first.release()
        assert second.try_acquire() is True
        assert first.try_acquire() is False
    finally:
        for lock in (first, second, other_job):
            lock.release()


def test_leadership_moves_when_the_leader_loses_its_connection(postgres_url):
    import psycopg

    from ml_sentinel.storage import LeaderLock

    leader = LeaderLock(postgres_url, "job")
    standby = LeaderLock(postgres_url, "job")
    try:
        assert leader.try_acquire() is True
        pid = leader._connection.info.backend_pid
        with psycopg.connect(postgres_url, autocommit=True) as admin:
            admin.execute("SELECT pg_terminate_backend(%s)", (pid,))

        assert standby.try_acquire() is True
        # The old leader notices on its next attempt and does not lead.
        with pytest.raises(psycopg.OperationalError):
            leader.try_acquire()
        assert leader.held is False
        assert leader.try_acquire() is False
    finally:
        leader.release()
        standby.release()


def test_without_postgres_every_process_leads(tmp_path):
    from ml_sentinel.storage import LeaderLock

    assert LeaderLock(None, "job").try_acquire() is True
    assert LeaderLock(tmp_path / "state.sqlite3", "job").try_acquire() is True

