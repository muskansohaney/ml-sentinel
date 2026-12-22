import importlib

import ml_sentinel.config.settings as settings


def test_paths_default_to_the_project_folders(monkeypatch):
    for name in ("REFERENCE_DATA_PATH", "MONITORING_DB_PATH", "DECISION_LOG_PATH"):
        monkeypatch.delenv(name, raising=False)

    module = importlib.reload(settings)

    assert module.REFERENCE_DATA_PATH == (
        module.PROJECT_ROOT / "data" / "reference" / "reference.csv"
    )
    assert module.MONITORING_DB_PATH == module.PROJECT_ROOT / "logs" / "monitoring.sqlite3"
    assert module.DECISION_LOG_PATH == module.PROJECT_ROOT / "logs" / "decisions.jsonl"


def test_paths_can_be_set_by_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("REFERENCE_DATA_PATH", str(tmp_path / "reference.csv"))
    monkeypatch.setenv("MONITORING_DB_PATH", str(tmp_path / "monitoring.sqlite3"))
    monkeypatch.setenv("DECISION_LOG_PATH", str(tmp_path / "decisions.jsonl"))
    try:
        module = importlib.reload(settings)

        assert module.REFERENCE_DATA_PATH == tmp_path / "reference.csv"
        assert module.MONITORING_DB_PATH == tmp_path / "monitoring.sqlite3"
        assert module.DECISION_LOG_PATH == tmp_path / "decisions.jsonl"
    finally:
        monkeypatch.undo()
        importlib.reload(settings)
