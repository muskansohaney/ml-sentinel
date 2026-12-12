import pytest

import ml_sentinel.control.controller as controller_module


@pytest.fixture(autouse=True)
def isolated_audit_log(tmp_path, monkeypatch):
    """Keep controller audit events from tests out of the real logs/ folder."""

    path = tmp_path / "decisions.jsonl"
    monkeypatch.setattr(controller_module, "DEFAULT_AUDIT_LOG_PATH", path)
    return path
