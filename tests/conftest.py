import pytest

import ml_sentinel.control.approvals as approvals_module
import ml_sentinel.control.controller as controller_module
import ml_sentinel.control.guardrails as guardrails_module


@pytest.fixture(autouse=True)
def isolated_audit_log(tmp_path, monkeypatch):
    """Keep controller audit events from tests out of the real logs/ folder."""

    path = tmp_path / "decisions.jsonl"
    monkeypatch.setattr(controller_module, "DEFAULT_AUDIT_LOG_PATH", path)
    return path


@pytest.fixture(autouse=True)
def isolated_action_state(tmp_path, monkeypatch):
    """Keep safeguard state, kill switch, and approvals out of logs/."""

    monkeypatch.setattr(
        guardrails_module, "DEFAULT_KILL_SWITCH_PATH", tmp_path / "actions.disabled"
    )
    monkeypatch.setattr(
        guardrails_module, "DEFAULT_STATE_PATH", tmp_path / "action_state.json"
    )
    monkeypatch.setattr(
        approvals_module, "DEFAULT_APPROVALS_PATH", tmp_path / "approvals.json"
    )
