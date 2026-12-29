"""Act on the API's Kubernetes Deployment: block new rollouts or undo one.

Blocking pauses the Deployment, so a changed image or setting is recorded
but not rolled out until a person runs ``kubectl rollout resume``. Rolling
back restores the pod template of the previous revision, as
``kubectl rollout undo`` does. The adapter talks to the Kubernetes API
directly and needs only ``get`` and ``patch`` on the Deployment and
``list`` on ReplicaSets in its namespace.

``KubernetesRetrainLauncher`` starts retraining as a Job built from the
Deployment's own pod template, so it runs outside the API pods with the
same image, settings, and data. It needs ``create`` and ``list`` on Jobs.
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import requests

SERVICE_ACCOUNT_DIR = Path("/var/run/secrets/kubernetes.io/serviceaccount")
REVISION_ANNOTATION = "deployment.kubernetes.io/revision"
BLOCKED_REASON_ANNOTATION = "ml-sentinel.io/blocked-reason"
BLOCKED_AT_ANNOTATION = "ml-sentinel.io/blocked-at"
REQUEST_TIMEOUT_SECONDS = 10
RETRAIN_JOB_NAME = "ml-sentinel-retrain"
RETRAIN_COMMAND = ("python", "-m", "ml_sentinel.models.retrain_candidate")
# Container fields that only make sense for the API server.
SERVER_ONLY_FIELDS = (
    "ports",
    "startupProbe",
    "readinessProbe",
    "livenessProbe",
    "lifecycle",
)


class KubernetesError(RuntimeError):
    """The Kubernetes API refused a request or the Deployment cannot change."""


@dataclass(frozen=True)
class KubernetesConnection:
    """Where the Kubernetes API is and how to authenticate to it."""

    server: str
    token: str
    # CA bundle for the API server's certificate; True uses the system store.
    verify: str | bool = True

    @classmethod
    def in_cluster(
        cls,
        service_account_dir: Path = SERVICE_ACCOUNT_DIR,
    ) -> "KubernetesConnection":
        """Use the pod's service account, as mounted by Kubernetes."""

        host = os.getenv("KUBERNETES_SERVICE_HOST")
        port = os.getenv("KUBERNETES_SERVICE_PORT", "443")
        token_path = service_account_dir / "token"
        if not host or not token_path.exists():
            raise KubernetesError(
                "Not running in a Kubernetes pod with a service account token."
            )
        if ":" in host:  # IPv6 address
            host = f"[{host}]"
        return cls(
            server=f"https://{host}:{port}",
            token=token_path.read_text(encoding="utf-8").strip(),
            verify=str(service_account_dir / "ca.crt"),
        )


def default_namespace(service_account_dir: Path = SERVICE_ACCOUNT_DIR) -> str:
    """The pod's own namespace, or ``ml-sentinel`` outside a pod."""

    path = service_account_dir / "namespace"
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    return "ml-sentinel"


class KubernetesDeploymentAdapter:
    """Block or roll back one Deployment through the Kubernetes API."""

    def __init__(
        self,
        connection: KubernetesConnection,
        *,
        namespace: str = "ml-sentinel",
        deployment: str = "ml-sentinel-api",
        session: Any = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.connection = connection
        self.namespace = namespace
        self.deployment = deployment
        self._session = session or requests.Session()
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    @property
    def target(self) -> str:
        return f"{self.namespace}/{self.deployment}"

    def status(self) -> dict[str, Any]:
        """Whether the Deployment is paused, its revision, and its images."""

        return _summary(self._get_deployment())

    def block(self, reason: str) -> dict[str, Any]:
        """Pause the Deployment so no new rollout starts."""

        before = self._get_deployment()
        already_paused = bool(before["spec"].get("paused"))
        patch = {
            "metadata": {
                "annotations": {
                    BLOCKED_REASON_ANNOTATION: reason,
                    BLOCKED_AT_ANNOTATION: self._clock().isoformat(),
                }
            },
            "spec": {"paused": True},
        }
        after = self._patch_deployment(
            patch, "application/strategic-merge-patch+json"
        )
        return {**_summary(after), "already_paused": already_paused}

    def rollback(self) -> dict[str, Any]:
        """Restore the pod template of the previous revision."""

        deployment = self._get_deployment()
        if deployment["spec"].get("paused"):
            raise KubernetesError(
                f"{self.target} is paused; resume it before rolling back."
            )

        current = _revision(deployment["metadata"])
        revisions = {
            _revision(replica_set["metadata"]): replica_set
            for replica_set in self._owned_replica_sets(deployment)
        }
        older = [revision for revision in revisions if revision < current]
        if not older:
            raise KubernetesError(
                f"{self.target} has no revision before {current} to roll back to."
            )
        previous = max(older)

        template = copy.deepcopy(revisions[previous]["spec"]["template"])
        template.get("metadata", {}).get("labels", {}).pop(
            "pod-template-hash", None
        )
        after = self._patch_deployment(
            [{"op": "replace", "path": "/spec/template", "value": template}],
            "application/json-patch+json",
        )
        return {
            **_summary(after),
            "from_revision": current,
            "to_revision": previous,
        }

    def _owned_replica_sets(self, deployment: dict) -> list[dict]:
        labels = deployment["spec"]["selector"].get("matchLabels", {})
        selector = ",".join(f"{key}={value}" for key, value in sorted(labels.items()))
        listing = self._request(
            "GET",
            f"/apis/apps/v1/namespaces/{self.namespace}/replicasets",
            params={"labelSelector": selector},
        )
        uid = deployment["metadata"]["uid"]
        return [
            item
            for item in listing.get("items", [])
            if any(
                owner.get("uid") == uid
                for owner in item["metadata"].get("ownerReferences", [])
            )
            and REVISION_ANNOTATION in item["metadata"].get("annotations", {})
        ]

    def _deployment_path(self) -> str:
        return (
            f"/apis/apps/v1/namespaces/{self.namespace}/deployments/{self.deployment}"
        )

    def _get_deployment(self) -> dict:
        return self._request("GET", self._deployment_path())

    def _patch_deployment(self, body: Any, content_type: str) -> dict:
        return self._request(
            "PATCH",
            self._deployment_path(),
            json=body,
            headers={"Content-Type": content_type},
        )

    def _request(self, method: str, path: str, **kwargs: Any) -> dict:
        headers = {
            "Authorization": f"Bearer {self.connection.token}",
            "Accept": "application/json",
            **kwargs.pop("headers", {}),
        }
        try:
            response = self._session.request(
                method,
                self.connection.server.rstrip("/") + path,
                headers=headers,
                verify=self.connection.verify,
                timeout=REQUEST_TIMEOUT_SECONDS,
                **kwargs,
            )
        except requests.RequestException as exc:
            raise KubernetesError(f"Kubernetes API unreachable: {exc}") from exc
        if response.status_code >= 400:
            try:
                message = response.json().get("message", response.text)
            except ValueError:
                message = response.text
            raise KubernetesError(
                f"Kubernetes API returned {response.status_code} for "
                f"{method} {path}: {message}"
            )
        return response.json()


def _revision(metadata: dict) -> int:
    return int(metadata.get("annotations", {}).get(REVISION_ANNOTATION, 0))


def _summary(deployment: dict) -> dict[str, Any]:
    metadata = deployment["metadata"]
    containers = deployment["spec"]["template"]["spec"].get("containers", [])
    return {
        "namespace": metadata.get("namespace"),
        "deployment": metadata["name"],
        "paused": bool(deployment["spec"].get("paused")),
        "revision": _revision(metadata),
        "images": [container.get("image") for container in containers],
        "blocked_reason": metadata.get("annotations", {}).get(
            BLOCKED_REASON_ANNOTATION
        ),
    }


class KubernetesRetrainLauncher:
    """Start retraining as a Kubernetes Job, at most one at a time."""

    def __init__(
        self,
        adapter: KubernetesDeploymentAdapter,
        *,
        deadline_seconds: int = 1800,
        keep_finished_seconds: int = 86400,
    ) -> None:
        self.adapter = adapter
        self.deadline_seconds = deadline_seconds
        self.keep_finished_seconds = keep_finished_seconds

    @property
    def _jobs_path(self) -> str:
        return f"/apis/batch/v1/namespaces/{self.adapter.namespace}/jobs"

    def running_jobs(self) -> list[str]:
        """Names of retraining Jobs that have not finished."""

        listing = self.adapter._request(
            "GET",
            self._jobs_path,
            params={"labelSelector": f"app.kubernetes.io/name={RETRAIN_JOB_NAME}"},
        )
        return [
            item["metadata"]["name"]
            for item in listing.get("items", [])
            if not _job_finished(item)
        ]

    def start(self, reason: str) -> dict[str, Any]:
        """Create a retraining Job unless one is still running."""

        running = self.running_jobs()
        if running:
            raise KubernetesError(
                f"Retraining Job {running[0]} is still running; not starting another."
            )
        job = retrain_job(
            self.adapter._get_deployment(),
            reason,
            deadline_seconds=self.deadline_seconds,
            keep_finished_seconds=self.keep_finished_seconds,
        )
        created = self.adapter._request("POST", self._jobs_path, json=job)
        return {
            "namespace": created["metadata"].get("namespace", self.adapter.namespace),
            "job": created["metadata"]["name"],
            "image": created["spec"]["template"]["spec"]["containers"][0]["image"],
        }


def retrain_job(
    deployment: dict,
    reason: str,
    *,
    deadline_seconds: int = 1800,
    keep_finished_seconds: int = 86400,
) -> dict[str, Any]:
    """A Job that runs retraining with the Deployment's image and settings.

    The pod keeps the API's environment, volumes, security settings, and
    resources, but gets its own labels, so the API Services never send it
    traffic, and no Kubernetes API token.
    """

    pod_spec = copy.deepcopy(deployment["spec"]["template"]["spec"])
    container = pod_spec["containers"][0]
    for field in SERVER_ONLY_FIELDS:
        container.pop(field, None)
    container["command"] = [*RETRAIN_COMMAND, "--reason", reason]
    container.pop("args", None)
    pod_spec["containers"] = [container]
    pod_spec.pop("serviceAccountName", None)
    pod_spec.pop("serviceAccount", None)
    pod_spec.pop("terminationGracePeriodSeconds", None)
    pod_spec["automountServiceAccountToken"] = False
    pod_spec["restartPolicy"] = "Never"

    labels = {
        "app.kubernetes.io/name": RETRAIN_JOB_NAME,
        "app.kubernetes.io/part-of": "ml-sentinel",
    }
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"generateName": f"{RETRAIN_JOB_NAME}-", "labels": labels},
        "spec": {
            # A failed run is not retried: the next approved RETRAIN decides.
            "backoffLimit": 0,
            "activeDeadlineSeconds": deadline_seconds,
            "ttlSecondsAfterFinished": keep_finished_seconds,
            "template": {"metadata": {"labels": labels}, "spec": pod_spec},
        },
    }


def _job_finished(job: dict) -> bool:
    return any(
        condition.get("type") in ("Complete", "Failed")
        and condition.get("status") == "True"
        for condition in job.get("status", {}).get("conditions", [])
    )
