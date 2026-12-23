"""Human approval requests for real model-changing actions.

The guard asks for approval by creating a request; a person approves or
rejects it with this module's command line, or through the API's
``/approvals`` endpoints when ``APPROVAL_TOKEN`` is set. Approving runs nothing: the
action runs at the next decision that asks for it, and each approval is
used once. Requests expire, so a stale approval cannot run later.

    python -m ml_sentinel.control.approvals list
    python -m ml_sentinel.control.approvals approve <id> --by <name>
    python -m ml_sentinel.control.approvals reject <id> --by <name>
"""

from __future__ import annotations

import argparse
import json
import os
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

try:  # Serialize the API and the command line on POSIX systems.
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None

DEFAULT_APPROVALS_PATH = Path("logs/approvals.json")
DEFAULT_APPROVAL_TTL = timedelta(hours=24)

PENDING = "pending"
APPROVED = "approved"
REJECTED = "rejected"
USED = "used"
EXPIRED = "expired"
OPEN_STATUSES = (PENDING, APPROVED, REJECTED)


class ApprovalError(ValueError):
    """An approval request cannot be changed as asked."""


class ApprovalNotFound(ApprovalError):
    """No request has the given id."""


class ApprovalStore:
    """Approval requests kept in a JSON file."""

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        ttl: timedelta = DEFAULT_APPROVAL_TTL,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.path = Path(DEFAULT_APPROVALS_PATH if path is None else path)
        self.ttl = ttl
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def request(self, action: str) -> dict[str, Any]:
        """Return the open request for ``action``, creating one if needed.

        A pending or rejected request that has not expired is returned as
        is, so repeated decisions do not pile up requests and a rejection
        holds until it expires.
        """

        with self._records() as records:
            now = self._clock()
            for record in reversed(records):
                if record["action"] == action and record["status"] in (
                    PENDING,
                    REJECTED,
                ):
                    return dict(record)
            record = {
                "id": uuid.uuid4().hex[:8],
                "action": action,
                "status": PENDING,
                "requested_at": now.isoformat(),
                "expires_at": (now + self.ttl).isoformat(),
                "decided_at": None,
                "decided_by": None,
                "used_at": None,
            }
            records.append(record)
            return dict(record)

    def take_approved(self, action: str) -> dict[str, Any] | None:
        """Mark the oldest unexpired approval for ``action`` used and return it."""

        with self._records() as records:
            for record in records:
                if record["action"] == action and record["status"] == APPROVED:
                    record["status"] = USED
                    record["used_at"] = self._clock().isoformat()
                    return dict(record)
        return None

    def approve(self, request_id: str, decided_by: str) -> dict[str, Any]:
        return self._decide(request_id, APPROVED, decided_by)

    def reject(self, request_id: str, decided_by: str) -> dict[str, Any]:
        return self._decide(request_id, REJECTED, decided_by)

    def pending_counts(self) -> dict[str, int]:
        """Count unexpired pending requests per action, without writing.

        Safe to call often, for example on every metrics scrape: it never
        creates the file and reads it only after an atomic replace.
        """

        if not self.path.exists():
            return {}
        records = json.loads(self.path.read_text(encoding="utf-8"))["requests"]
        now = self._clock()
        counts: dict[str, int] = {}
        for record in records:
            if record["status"] == PENDING and now < datetime.fromisoformat(
                record["expires_at"]
            ):
                counts[record["action"]] = counts.get(record["action"], 0) + 1
        return counts

    def list(self) -> list[dict[str, Any]]:
        with self._records() as records:
            return [dict(record) for record in records]

    def _decide(
        self,
        request_id: str,
        status: str,
        decided_by: str,
    ) -> dict[str, Any]:
        if not decided_by.strip():
            raise ApprovalError("A decision needs the name of who made it.")
        with self._records() as records:
            for record in records:
                if record["id"] != request_id:
                    continue
                if record["status"] != PENDING:
                    raise ApprovalError(
                        f"Request {request_id} is {record['status']}, "
                        "not pending."
                    )
                record["status"] = status
                record["decided_at"] = self._clock().isoformat()
                record["decided_by"] = decided_by
                return dict(record)
        raise ApprovalNotFound(f"No approval request has the id {request_id}.")

    @contextmanager
    def _records(self) -> Iterator[list[dict[str, Any]]]:
        """Load, expire, and save records under an exclusive file lock."""

        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        with open(lock_path, "w", encoding="utf-8") as lock:
            if fcntl is not None:
                fcntl.flock(lock, fcntl.LOCK_EX)
            records: list[dict[str, Any]] = []
            if self.path.exists():
                records = json.loads(self.path.read_text(encoding="utf-8"))[
                    "requests"
                ]
            now = self._clock()
            for record in records:
                if record["status"] in OPEN_STATUSES and now >= datetime.fromisoformat(
                    record["expires_at"]
                ):
                    record["status"] = EXPIRED
            yield records
            temporary = self.path.with_suffix(self.path.suffix + ".tmp")
            temporary.write_text(
                json.dumps({"requests": records}, indent=2) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, self.path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="List, approve, or reject real model-changing actions.",
    )
    parser.add_argument(
        "--path",
        default=str(DEFAULT_APPROVALS_PATH),
        help="Approval requests file (default: %(default)s).",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="Show approval requests.")
    for name in ("approve", "reject"):
        command = commands.add_parser(name, help=f"{name.title()} a request.")
        command.add_argument("request_id")
        command.add_argument("--by", required=True, help="Who decided.")
    args = parser.parse_args(argv)

    store = ApprovalStore(args.path)
    if args.command == "list":
        records = store.list()
        if not records:
            print("No approval requests.")
        for record in records:
            decided = (
                f" by {record['decided_by']}" if record["decided_by"] else ""
            )
            print(
                f"{record['id']}  {record['action']:<8}  "
                f"{record['status']}{decided}  "
                f"requested {record['requested_at']}  "
                f"expires {record['expires_at']}"
            )
        return 0

    try:
        if args.command == "approve":
            record = store.approve(args.request_id, args.by)
        else:
            record = store.reject(args.request_id, args.by)
    except ApprovalError as error:
        print(f"error: {error}")
        return 1
    print(
        f"{record['action']} request {record['id']} {record['status']} "
        f"by {record['decided_by']}. Nothing runs now; an approved action "
        "runs at the next decision that asks for it."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
