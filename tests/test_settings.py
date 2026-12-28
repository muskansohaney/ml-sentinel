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


def test_database_url_defaults_to_local_files(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)

    assert importlib.reload(settings).DATABASE_URL == ""


def test_database_url_accepts_postgres_and_rejects_other_schemes(monkeypatch):
    import pytest

    try:
        monkeypatch.setenv("DATABASE_URL", " postgresql://user:secret@db:5432/state ")
        assert importlib.reload(settings).DATABASE_URL == (
            "postgresql://user:secret@db:5432/state"
        )

        monkeypatch.setenv("DATABASE_URL", "sqlite:///logs/state.db")
        with pytest.raises(ValueError, match="postgresql://"):
            importlib.reload(settings)
    finally:
        monkeypatch.undo()
        importlib.reload(settings)

