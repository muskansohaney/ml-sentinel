from pathlib import Path

import pytest

import ml_sentinel.control.approvals as approvals_module
import ml_sentinel.control.controller as controller_module
import ml_sentinel.control.guardrails as guardrails_module


REPO_ROOT = Path(__file__).resolve().parents[1]
# The real registry keeps its model files in mlruns/, and training writes
# models/model.joblib by default. Tests must use temporary folders instead.
PROTECTED_DIRS = ("mlruns", "models")


def _files_under(folders):
    return {
        path
        for folder in folders
        if (REPO_ROOT / folder).exists()
        for path in (REPO_ROOT / folder).rglob("*")
        if path.is_file()
    }


@pytest.fixture(autouse=True, scope="module")
def no_files_written_to_the_repository(request):
    """Fail a test module that adds files to mlruns/ or models/."""

    before = _files_under(PROTECTED_DIRS)
    yield
    added = sorted(_files_under(PROTECTED_DIRS) - before)
    if added:
        shown = "\n".join(str(path.relative_to(REPO_ROOT)) for path in added[:5])
        pytest.fail(
            f"{request.module.__name__} wrote {len(added)} files into the "
            f"repository; point MLflow artifacts and model output at tmp_path:\n{shown}"
        )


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


@pytest.fixture
def postgres_url():
    """A Postgres URL whose tables live in a fresh schema for this test.

    Set ``TEST_DATABASE_URL`` to run Postgres tests; they are skipped
    without it, unless ``REQUIRE_POSTGRES_TESTS=1`` (as in CI) makes a
    missing database a failure.
    """

    import os
    import uuid
    from urllib.parse import quote

    base_url = os.getenv("TEST_DATABASE_URL", "")
    if not base_url:
        if os.getenv("REQUIRE_POSTGRES_TESTS") == "1":
            pytest.fail("TEST_DATABASE_URL is required for Postgres tests.")
        pytest.skip("Set TEST_DATABASE_URL to run Postgres tests.")

    import psycopg

    schema = f"test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(base_url, autocommit=True) as connection:
        connection.execute(f'CREATE SCHEMA "{schema}"')
    separator = "&" if "?" in base_url else "?"
    url = f"{base_url}{separator}options={quote(f'-csearch_path={schema}')}"
    try:
        yield url
    finally:
        from ml_sentinel.storage import close_pools

        close_pools()
        with psycopg.connect(base_url, autocommit=True) as connection:
            connection.execute(f'DROP SCHEMA "{schema}" CASCADE')


@pytest.fixture(params=["sqlite", "postgres"])
def store(request, tmp_path):
    """A state database location: a SQLite file, then a Postgres schema."""

    if request.param == "sqlite":
        return tmp_path / "state.sqlite3"
    return request.getfixturevalue("postgres_url")
