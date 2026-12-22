import copy
from datetime import datetime, timezone

import pytest
import requests

from ml_sentinel.control.actions import ActionExecutor
from ml_sentinel.control.guardrails import GuardedExecutor, GuardPolicy
from ml_sentinel.control.kubernetes import (
    BLOCKED_AT_ANNOTATION,
    BLOCKED_REASON_ANNOTATION,
    REVISION_ANNOTATION,
    KubernetesConnection,
    KubernetesDeploymentAdapter,
    KubernetesError,
    default_namespace,
)
from ml_sentinel.policy.engine import PolicyAction

SERVER = "https://cluster.test:6443"
DEPLOYMENT_PATH = "/apis/apps/v1/namespaces/ml-sentinel/deployments/ml-sentinel-api"
REPLICA_SETS_PATH = "/apis/apps/v1/namespaces/ml-sentinel/replicasets"
NOW = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)


def pod_template(image, template_hash):
    return {
        "metadata": {
            "labels": {
                "app.kubernetes.io/name": "ml-sentinel-api",
                "pod-template-hash": template_hash,
            }
        },
        "spec": {"containers": [{"name": "api", "image": image}]},
    }


def without_hash(template):
    template = copy.deepcopy(template)
    template["metadata"]["labels"].pop("pod-template-hash", None)
    return template


class FakeResponse:
    def __init__(self, status_code, body):
        self.status_code = status_code
        self._body = body
        self.text = str(body)

    def json(self):
        return self._body


class FakeKubernetesApi:
    """Enough of the apps/v1 API for one Deployment and its ReplicaSets."""

    def __init__(self, images=("ml-sentinel:1", "ml-sentinel:2")):
        self.calls = []
        self.fail_with = None
        self.replica_sets = []
        for revision, image in enumerate(images, start=1):
            self.replica_sets.append(
                {
                    "metadata": {
                        "name": f"ml-sentinel-api-{revision}",
                        "annotations": {REVISION_ANNOTATION: str(revision)},
                        "ownerReferences": [{"uid": "deployment-uid"}],
                    },
                    "spec": {"template": pod_template(image, f"hash{revision}")},
                }
            )
        # A ReplicaSet with the same labels that belongs to someone else.
        self.replica_sets.append(
            {
                "metadata": {
                    "name": "unrelated",
                    "annotations": {REVISION_ANNOTATION: "1"},
                    "ownerReferences": [{"uid": "other-uid"}],
                },
                "spec": {"template": pod_template("other:1", "other")},
            }
        )
        latest = self.replica_sets[len(images) - 1]
        self.deployment = {
            "metadata": {
                "name": "ml-sentinel-api",
                "namespace": "ml-sentinel",
                "uid": "deployment-uid",
                "annotations": {REVISION_ANNOTATION: str(len(images))},
            },
            "spec": {
                "selector": {"matchLabels": {"app.kubernetes.io/name": "ml-sentinel-api"}},
                "template": without_hash(latest["spec"]["template"]),
            },
        }

    def request(self, method, url, *, headers, verify, timeout, json=None, params=None):
        self.calls.append(
            {
                "method": method,
                "url": url,
                "headers": headers,
                "verify": verify,
                "timeout": timeout,
                "json": json,
                "params": params,
            }
        )
        if self.fail_with is not None:
            if isinstance(self.fail_with, Exception):
                raise self.fail_with
            return FakeResponse(self.fail_with, {"message": "forbidden by RBAC"})

        path = url.removeprefix(SERVER)
        if path == DEPLOYMENT_PATH and method == "GET":
            return FakeResponse(200, copy.deepcopy(self.deployment))
        if path == DEPLOYMENT_PATH and method == "PATCH":
            self._patch(headers["Content-Type"], json)
            return FakeResponse(200, copy.deepcopy(self.deployment))
        if path == REPLICA_SETS_PATH and method == "GET":
            return FakeResponse(200, {"items": copy.deepcopy(self.replica_sets)})
        return FakeResponse(404, {"message": f"no route {method} {path}"})

    def _patch(self, content_type, body):
        if content_type == "application/strategic-merge-patch+json":
            self.deployment["metadata"]["annotations"].update(
                body["metadata"]["annotations"]
            )
            self.deployment["spec"].update(body["spec"])
            return
        assert content_type == "application/json-patch+json"
        (operation,) = body
        assert operation["op"] == "replace"
        assert operation["path"] == "/spec/template"
        self.deployment["spec"]["template"] = operation["value"]
        # The deployment controller reuses the ReplicaSet with this template
        # and gives it the next revision number.
        next_revision = 1 + max(
            int(rs["metadata"]["annotations"][REVISION_ANNOTATION])
            for rs in self.replica_sets
        )
        for replica_set in self.replica_sets:
            if without_hash(replica_set["spec"]["template"]) == operation["value"]:
                replica_set["metadata"]["annotations"][REVISION_ANNOTATION] = str(
                    next_revision
                )
        self.deployment["metadata"]["annotations"][REVISION_ANNOTATION] = str(
            next_revision
        )


@pytest.fixture
def api():
    return FakeKubernetesApi()


@pytest.fixture
def adapter(api):
    return KubernetesDeploymentAdapter(
        KubernetesConnection(server=SERVER, token="secret-token", verify="/ca.crt"),
        session=api,
        clock=lambda: NOW,
    )


def test_block_pauses_and_annotates_the_deployment(api, adapter):
    state = adapter.block("quality below threshold")

    assert api.deployment["spec"]["paused"] is True
    annotations = api.deployment["metadata"]["annotations"]
    assert annotations[BLOCKED_REASON_ANNOTATION] == "quality below threshold"
    assert annotations[BLOCKED_AT_ANNOTATION] == NOW.isoformat()
    assert state == {
        "namespace": "ml-sentinel",
        "deployment": "ml-sentinel-api",
        "paused": True,
        "revision": 2,
        "images": ["ml-sentinel:2"],
        "blocked_reason": "quality below threshold",
        "already_paused": False,
    }
    patch = api.calls[-1]
    assert patch["headers"]["Content-Type"] == "application/strategic-merge-patch+json"
    assert patch["headers"]["Authorization"] == "Bearer secret-token"
    assert patch["verify"] == "/ca.crt"
    assert patch["timeout"] > 0

    assert adapter.block("again")["already_paused"] is True


def test_rollback_restores_the_previous_template(api, adapter):
    state = adapter.rollback()

    template = api.deployment["spec"]["template"]
    assert template["spec"]["containers"][0]["image"] == "ml-sentinel:1"
    assert "pod-template-hash" not in template["metadata"]["labels"]
    assert state["from_revision"] == 2
    assert state["to_revision"] == 1
    assert state["images"] == ["ml-sentinel:1"]
    listing = next(call for call in api.calls if call["url"].endswith("replicasets"))
    assert listing["params"] == {"labelSelector": "app.kubernetes.io/name=ml-sentinel-api"}
    assert api.calls[-1]["headers"]["Content-Type"] == "application/json-patch+json"


def test_rolling_back_twice_returns_to_the_newer_image(api, adapter):
    adapter.rollback()
    state = adapter.rollback()

    # Revision 1 became revision 3, so the one before it is image 2.
    assert state["from_revision"] == 3
    assert state["to_revision"] == 2
    assert state["images"] == ["ml-sentinel:2"]


def test_rollback_refuses_a_paused_deployment(api, adapter):
    adapter.block("blocked")
    patches_before = sum(call["method"] == "PATCH" for call in api.calls)

    with pytest.raises(KubernetesError, match="paused; resume it"):
        adapter.rollback()
    assert sum(call["method"] == "PATCH" for call in api.calls) == patches_before


def test_rollback_needs_an_earlier_revision_of_its_own():
    api = FakeKubernetesApi(images=("ml-sentinel:1",))
    adapter = KubernetesDeploymentAdapter(
        KubernetesConnection(server=SERVER, token="t"), session=api
    )

    # The unrelated ReplicaSet also has revision 1 but another owner.
    with pytest.raises(KubernetesError, match="no revision before 1"):
        adapter.rollback()
    assert all(call["method"] == "GET" for call in api.calls)


def test_api_errors_are_reported(api, adapter):
    api.fail_with = 403
    with pytest.raises(KubernetesError, match="403 .*forbidden by RBAC"):
        adapter.status()

    api.fail_with = requests.ConnectionError("connection refused")
    with pytest.raises(KubernetesError, match="unreachable"):
        adapter.block("x")


def test_in_cluster_connection_uses_the_service_account(tmp_path, monkeypatch):
    (tmp_path / "token").write_text("pod-token\n")
    (tmp_path / "namespace").write_text("team-a\n")
    monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "10.96.0.1")
    monkeypatch.setenv("KUBERNETES_SERVICE_PORT", "443")

    connection = KubernetesConnection.in_cluster(tmp_path)

    assert connection.server == "https://10.96.0.1:443"
    assert connection.token == "pod-token"
    assert connection.verify == str(tmp_path / "ca.crt")
    assert default_namespace(tmp_path) == "team-a"

    monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "fd00::1")
    assert KubernetesConnection.in_cluster(tmp_path).server == "https://[fd00::1]:443"


def test_in_cluster_connection_fails_outside_a_pod(tmp_path, monkeypatch):
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)

    with pytest.raises(KubernetesError, match="Not running in a Kubernetes pod"):
        KubernetesConnection.in_cluster(tmp_path)
    assert default_namespace(tmp_path) == "ml-sentinel"


def test_real_block_pauses_the_platform_deployment(api, adapter):
    executor = ActionExecutor(dry_run=False, deployment_platform=adapter)

    result = executor.execute(PolicyAction.BLOCK_DEPLOYMENT)

    assert result.status == "BLOCKED"
    assert result.details["scope"] == "kubernetes"
    assert result.details["paused"] is True
    assert "ml-sentinel/ml-sentinel-api" in result.message
    assert api.deployment["spec"]["paused"] is True


def test_failed_block_is_reported(api, adapter):
    api.fail_with = 403
    executor = ActionExecutor(dry_run=False, deployment_platform=adapter)

    result = executor.execute(PolicyAction.BLOCK_DEPLOYMENT)

    assert result.status == "FAILED"
    assert "403" in result.message


def test_dry_run_never_contacts_the_cluster(api, adapter):
    executor = ActionExecutor(
        dry_run=True, deployment_platform=adapter, rollback_target="deployment"
    )

    assert executor.execute(PolicyAction.BLOCK_DEPLOYMENT).status == "DRY_RUN"
    assert executor.execute(PolicyAction.ROLLBACK).status == "DRY_RUN"
    assert api.calls == []


def test_rollback_target_deployment_undoes_the_rollout(api, adapter, monkeypatch):
    import ml_sentinel.control.actions as actions

    def no_registry(*_args, **_kwargs):
        raise AssertionError("the registry must not be touched")

    monkeypatch.setattr(actions, "promote_model", no_registry)
    executor = ActionExecutor(
        dry_run=False, deployment_platform=adapter, rollback_target="deployment"
    )

    result = executor.execute(PolicyAction.ROLLBACK)

    assert result.status == "COMPLETED"
    assert result.details["to_revision"] == 1
    assert "from revision 2 to revision 1" in result.message


def test_executor_rejects_invalid_rollback_settings(adapter):
    with pytest.raises(ValueError, match="rollback_target"):
        ActionExecutor(rollback_target="cluster")
    with pytest.raises(ValueError, match="needs a deployment_platform"):
        ActionExecutor(rollback_target="deployment")


def guarded(tmp_path, adapter, **policy):
    return GuardedExecutor(
        ActionExecutor(dry_run=False, deployment_platform=adapter),
        GuardPolicy(
            kill_switch_path=tmp_path / "actions.disabled",
            state_path=tmp_path / "state.json",
            approvals_path=tmp_path / "approvals.json",
            **policy,
        ),
    )


def test_cluster_block_is_guarded_and_needs_approval(tmp_path, api, adapter):
    guard = guarded(tmp_path, adapter)
    result = guard.execute(PolicyAction.BLOCK_DEPLOYMENT)
    assert result.status == "SUPPRESSED"
    assert result.details["guard"] == "not_allowed"

    guard = guarded(
        tmp_path, adapter, allowed_actions=frozenset({PolicyAction.BLOCK_DEPLOYMENT})
    )
    result = guard.execute(PolicyAction.BLOCK_DEPLOYMENT)
    assert result.details["guard"] == "pending_approval"
    assert api.calls == []

    guard.approvals.approve(result.details["approval_id"], decided_by="operator")
    result = guard.execute(PolicyAction.BLOCK_DEPLOYMENT)
    assert result.status == "BLOCKED"
    assert result.details["approval_id"]
    assert api.deployment["spec"]["paused"] is True


def test_local_block_stays_unguarded(tmp_path):
    guard = GuardedExecutor(
        ActionExecutor(dry_run=False),
        GuardPolicy(
            kill_switch_path=tmp_path / "actions.disabled",
            state_path=tmp_path / "state.json",
            approvals_path=tmp_path / "approvals.json",
        ),
    )

    result = guard.execute(PolicyAction.BLOCK_DEPLOYMENT)

    assert result.status == "BLOCKED"
    assert result.details == {"scope": "local_control_plane"}
