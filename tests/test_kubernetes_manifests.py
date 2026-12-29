"""Keep the Kubernetes manifests consistent with the code and the image."""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
KUBE_DIR = ROOT / "deploy" / "kubernetes"


def load_documents(path):
    return [doc for doc in yaml.safe_load_all(path.read_text()) if doc]


def kustomization_resources(folder):
    """Every resource a kustomization lists, following nested folders."""

    kustomization = yaml.safe_load((folder / "kustomization.yaml").read_text())
    documents = []
    for entry in kustomization["resources"]:
        target = (folder / entry).resolve()
        assert target.exists(), f"{folder.name}: missing resource {entry}"
        if target.is_dir():
            documents.extend(kustomization_resources(target))
        else:
            documents.extend(load_documents(target))
    return documents


def find(documents, kind, name):
    matches = [
        doc
        for doc in documents
        if doc["kind"] == kind and doc["metadata"]["name"] == name
    ]
    assert len(matches) == 1, f"expected one {kind}/{name}"
    return matches[0]


def api_container(documents):
    deployment = find(documents, "Deployment", "ml-sentinel-api")
    (container,) = deployment["spec"]["template"]["spec"]["containers"]
    return deployment, container


def dockerfile_value(pattern):
    match = re.search(pattern, (ROOT / "Dockerfile").read_text(), re.MULTILINE)
    assert match, pattern
    return match.group(1)


def env_names_read_by_code():
    names = set()
    for path in (ROOT / "src").rglob("*.py"):
        names.update(re.findall(r'os\.getenv\(\s*"([A-Z_]+)"', path.read_text()))
        names.update(re.findall(r'_path_setting\(\s*"([A-Z_]+)"', path.read_text()))
    return names


def test_overlays_list_existing_files_with_no_duplicates():
    for overlay in ("base", "local"):
        documents = kustomization_resources(KUBE_DIR / overlay)
        keys = [(doc["kind"], doc["metadata"]["name"]) for doc in documents]
        assert len(keys) == len(set(keys)), overlay


def test_api_runs_one_replica_and_stops_before_replacing():
    deployment, _ = api_container(kustomization_resources(KUBE_DIR / "base"))

    # SQLite on a ReadWriteOnce volume and one monitoring schedule per process.
    assert deployment["spec"]["replicas"] == 1
    assert deployment["spec"]["strategy"]["type"] == "Recreate"


def test_api_matches_the_container_image():
    deployment, container = api_container(kustomization_resources(KUBE_DIR / "base"))
    pod_security = deployment["spec"]["template"]["spec"]["securityContext"]

    port = int(dockerfile_value(r"^EXPOSE (\d+)"))
    assert container["ports"][0]["containerPort"] == port
    assert f'"--port", "{port}"' in (ROOT / "Dockerfile").read_text()

    uid = int(dockerfile_value(r"--uid (\d+)"))
    assert pod_security["runAsUser"] == uid
    assert pod_security["fsGroup"] == uid

    # The image's WORKDIR is /app, and the code writes its state to logs/.
    assert dockerfile_value(r"^WORKDIR (\S+)") == "/app"
    mounts = {mount["name"]: mount["mountPath"] for mount in container["volumeMounts"]}
    assert mounts["state"] == "/app/logs"


def test_api_probes_use_the_health_endpoint():
    _, container = api_container(kustomization_resources(KUBE_DIR / "base"))
    app_source = (ROOT / "src" / "ml_sentinel" / "serving" / "app.py").read_text()
    assert '@app.get("/health")' in app_source

    for probe in ("startupProbe", "readinessProbe", "livenessProbe"):
        assert container[probe]["httpGet"]["path"] == "/health", probe
        assert container[probe]["httpGet"]["port"] == "http", probe


def test_every_configured_setting_is_read_by_the_code():
    documents = kustomization_resources(KUBE_DIR / "base")
    _, container = api_container(documents)
    config = find(documents, "ConfigMap", "ml-sentinel-config")

    configured = set(config["data"]) | {item["name"] for item in container["env"]}
    configured.discard("HOME")  # Read by MLflow and Python, not this project.
    unread = configured - env_names_read_by_code()
    assert not unread, f"settings nothing reads: {sorted(unread)}"


def test_reference_data_path_points_into_its_mount():
    _, container = api_container(kustomization_resources(KUBE_DIR / "base"))
    env = {item["name"]: item["value"] for item in container["env"] if "value" in item}
    mounts = {mount["name"]: mount["mountPath"] for mount in container["volumeMounts"]}

    assert Path(env["REFERENCE_DATA_PATH"]).parent == Path(mounts["reference"])


def test_local_mlflow_matches_the_pinned_version():
    documents = kustomization_resources(KUBE_DIR / "local")
    deployment = find(documents, "Deployment", "mlflow")
    (container,) = deployment["spec"]["template"]["spec"]["containers"]
    config = find(documents, "ConfigMap", "ml-sentinel-config")
    service = find(documents, "Service", "mlflow")

    pinned = re.search(
        r"^mlflow==(\S+)$", (ROOT / "requirements.txt").read_text(), re.MULTILINE
    ).group(1)
    assert container["image"].endswith(f":v{pinned}")

    port = service["spec"]["ports"][0]["port"]
    assert config["data"]["MLFLOW_TRACKING_URI"] == f"http://mlflow:{port}"
    assert any(arg == f"--port={port}" for arg in container["command"])
    assert "--serve-artifacts" in container["command"]


ADAPTER_DIR = KUBE_DIR / "components" / "deployment-adapter"


def test_api_gets_no_service_account_token_by_default():
    deployment, _ = api_container(kustomization_resources(KUBE_DIR / "base"))

    assert deployment["spec"]["template"]["spec"]["automountServiceAccountToken"] is False


def test_adapter_component_grants_only_what_the_adapter_calls():
    import inspect

    import ml_sentinel.control.kubernetes as kubernetes

    component = yaml.safe_load((ADAPTER_DIR / "kustomization.yaml").read_text())
    assert component["kind"] == "Component"
    documents = [
        doc
        for entry in component["resources"]
        for doc in load_documents(ADAPTER_DIR / entry)
    ]
    role = find(documents, "Role", "ml-sentinel-deployment-adapter")
    binding = find(documents, "RoleBinding", "ml-sentinel-deployment-adapter")
    find(documents, "ServiceAccount", "ml-sentinel-api")

    rules = {
        (rule["resources"][0], tuple(rule.get("resourceNames", []))): set(rule["verbs"])
        for rule in role["rules"]
    }
    default_deployment = (
        inspect.signature(kubernetes.KubernetesDeploymentAdapter)
        .parameters["deployment"]
        .default
    )
    assert rules == {
        ("deployments", (default_deployment,)): {"get", "patch"},
        ("replicasets", ()): {"list"},
    }
    assert all(rule["apiGroups"] == ["apps"] for rule in role["rules"])
    assert binding["subjects"] == [
        {"kind": "ServiceAccount", "name": "ml-sentinel-api", "namespace": "ml-sentinel"}
    ]

    (patch_entry,) = component["patches"]
    patch = yaml.safe_load((ADAPTER_DIR / patch_entry["path"]).read_text())
    pod_spec = patch["spec"]["template"]["spec"]
    assert patch["metadata"]["name"] == default_deployment
    assert pod_spec == {
        "serviceAccountName": "ml-sentinel-api",
        "automountServiceAccountToken": True,
    }



def test_retrain_component_grants_only_job_create_and_list():
    retrain_dir = KUBE_DIR / "components" / "retrain-job"
    component = yaml.safe_load((retrain_dir / "kustomization.yaml").read_text())
    assert component["kind"] == "Component"
    # The service account comes from the deployment-adapter component.
    assert "patches" not in component
    documents = [
        doc
        for entry in component["resources"]
        for doc in load_documents(retrain_dir / entry)
    ]
    role = find(documents, "Role", "ml-sentinel-retrain-launcher")
    binding = find(documents, "RoleBinding", "ml-sentinel-retrain-launcher")

    assert role["rules"] == [
        {"apiGroups": ["batch"], "resources": ["jobs"], "verbs": ["create", "list"]}
    ]
    assert binding["subjects"] == [
        {"kind": "ServiceAccount", "name": "ml-sentinel-api", "namespace": "ml-sentinel"}
    ]
    assert binding["roleRef"]["name"] == role["metadata"]["name"]

def test_images_match_ci_publishing_and_local_builds():
    import subprocess

    _, container = api_container(kustomization_resources(KUBE_DIR / "base"))
    repository, _, tag = container["image"].rpartition(":")
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())
    steps = workflow["jobs"]["docker-build"]["steps"]
    meta = next(step for step in steps if step.get("id") == "meta")

    # CI publishes to ghcr.io/<owner>/<repo>; the base pulls that image.
    assert meta["with"]["images"] == "ghcr.io/${{ github.repository }}"
    remote = subprocess.run(
        ["git", "remote", "get-url", "origin"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if remote:
        slug = re.sub(r"(\.git)?$", "", re.split(r"github\.com[:/]", remote)[-1])
        assert repository == f"ghcr.io/{slug.lower()}"
    assert tag == "latest"

    # The local overlay swaps in the image built and loaded into kind.
    local = yaml.safe_load((KUBE_DIR / "local" / "kustomization.yaml").read_text())
    assert local["images"] == [
        {"name": repository, "newName": "ml-sentinel", "newTag": "local"}
    ]


MONITORING_DIR = KUBE_DIR / "local" / "monitoring"


def test_cluster_monitoring_uses_the_project_alerts_and_dashboard():
    copies = {
        "ml-sentinel-alerts.yml": "monitoring/prometheus/rules/ml-sentinel-alerts.yml",
        "alertmanager.yml": "monitoring/alertmanager/alertmanager.yml",
        "ml-sentinel-reliability.json": (
            "monitoring/grafana/dashboards/ml-sentinel-reliability.json"
        ),
        "grafana-datasource.yml": (
            "monitoring/grafana/provisioning/datasources/prometheus.yml"
        ),
        "grafana-dashboards.yml": (
            "monitoring/grafana/provisioning/dashboards/dashboards.yml"
        ),
    }
    for copy, source in copies.items():
        assert (MONITORING_DIR / "files" / copy).read_bytes() == (
            ROOT / source
        ).read_bytes(), f"copy {source} to {MONITORING_DIR / 'files' / copy}"

    # Same scrape settings as Docker Compose, pointed at every API pod
    # through the headless Service.
    compose_config = yaml.safe_load(
        (ROOT / "monitoring" / "prometheus" / "prometheus.yml").read_text()
    )
    cluster_config = yaml.safe_load(
        (MONITORING_DIR / "files" / "prometheus.yml").read_text()
    )
    (compose_job,) = compose_config["scrape_configs"]
    (cluster_job,) = cluster_config["scrape_configs"]
    base = kustomization_resources(KUBE_DIR / "base")
    service = find(base, "Service", "ml-sentinel-api")
    pods = find(base, "Service", "ml-sentinel-api-pods")
    assert pods["spec"]["clusterIP"] == "None"
    assert pods["spec"]["selector"] == service["spec"]["selector"]
    assert pods["spec"]["ports"] == service["spec"]["ports"]
    (discovery,) = cluster_job["dns_sd_configs"]
    assert discovery["names"] == ["ml-sentinel-api-pods"]
    assert (discovery["type"], discovery["port"]) == (
        "A",
        pods["spec"]["ports"][0]["port"],
    )
    compose_job.pop("static_configs")
    cluster_job.pop("dns_sd_configs")
    assert cluster_config == compose_config


def test_cluster_monitoring_matches_compose_versions_and_wiring():
    documents = kustomization_resources(MONITORING_DIR)
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]
    datasource = yaml.safe_load(
        (MONITORING_DIR / "files" / "grafana-datasource.yml").read_text()
    )
    prometheus_service = find(documents, "Service", "prometheus")

    for name in ("prometheus", "alertmanager", "grafana"):
        deployment = find(documents, "Deployment", name)
        pod = deployment["spec"]["template"]["spec"]
        (container,) = pod["containers"]
        assert container["image"] == compose[name]["image"]
        assert not container["image"].endswith(":latest")
        assert pod["automountServiceAccountToken"] is False
        assert container["securityContext"]["readOnlyRootFilesystem"] is True

    # On a read-only filesystem, Grafana's startup plugin updates fail and
    # unregister the bundled Prometheus datasource (seen on kind).
    grafana = find(documents, "Deployment", "grafana")
    (container,) = grafana["spec"]["template"]["spec"]["containers"]
    env = {item["name"]: item["value"] for item in container["env"]}
    assert env["GF_PLUGINS_PREINSTALL_DISABLED"] == "true"

    (source,) = datasource["datasources"]
    port = prometheus_service["spec"]["ports"][0]["port"]
    assert source["url"] == f"http://prometheus:{port}"


def test_prometheus_sends_alerts_to_alertmanager():
    documents = kustomization_resources(MONITORING_DIR)
    service = find(documents, "Service", "alertmanager")
    port = service["spec"]["ports"][0]["port"]
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]
    assert f"{port}:{port}" in compose["alertmanager"]["ports"]

    for path in (
        ROOT / "monitoring" / "prometheus" / "prometheus.yml",
        MONITORING_DIR / "files" / "prometheus.yml",
    ):
        config = yaml.safe_load(path.read_text())
        (manager,) = config["alerting"]["alertmanagers"]
        assert manager["static_configs"] == [{"targets": [f"alertmanager:{port}"]}]


def test_approval_token_comes_from_an_optional_secret():
    _, container = api_container(kustomization_resources(KUBE_DIR / "base"))
    (item,) = [item for item in container["env"] if item["name"] == "APPROVAL_TOKEN"]

    # Never a literal value in the manifests, and no Secret means disabled.
    assert "value" not in item
    reference = item["valueFrom"]["secretKeyRef"]
    assert reference == {"name": "ml-sentinel-approval", "key": "token", "optional": True}


SHARED_STATE_DIR = KUBE_DIR / "components" / "shared-state"


def test_local_overlay_runs_replicas_on_shared_postgres():
    local = yaml.safe_load((KUBE_DIR / "local" / "kustomization.yaml").read_text())
    assert "../components/shared-state" in local["components"]

    component = yaml.safe_load((SHARED_STATE_DIR / "kustomization.yaml").read_text())
    assert component["kind"] == "Component"
    patches = yaml.dump(component["patches"])
    # The files volume is gone; only Postgres holds state.
    assert "$patch: delete" in patches and "ml-sentinel-state" in patches
    assert "maxUnavailable: 0" in patches and "RollingUpdate" in patches

    (replicas,) = load_documents(SHARED_STATE_DIR / "api-replicas.yaml")
    assert replicas["spec"]["replicas"] >= 2
    spec = replicas["spec"]["template"]["spec"]
    (state,) = spec["volumes"]
    assert state == {"name": "state", "persistentVolumeClaim": None, "emptyDir": {}}
    (container,) = spec["containers"]
    names = [variable["name"] for variable in container["env"]]
    # Kubernetes only substitutes variables defined earlier in the list.
    assert names.index("POSTGRES_PASSWORD") < names.index("DATABASE_URL")
    env = {variable["name"]: variable for variable in container["env"]}
    assert env["POSTGRES_PASSWORD"]["valueFrom"]["secretKeyRef"] == {
        "name": "ml-sentinel-postgres",
        "key": "password",
    }
    url = env["DATABASE_URL"]["value"]

    postgres = load_documents(SHARED_STATE_DIR / "postgres.yaml")
    service = find(postgres, "Service", "ml-sentinel-postgres")
    deployment = find(postgres, "Deployment", "ml-sentinel-postgres")
    (database,) = deployment["spec"]["template"]["spec"]["containers"]
    database_env = {variable["name"]: variable for variable in database["env"]}
    user = database_env["POSTGRES_USER"]["value"]
    name = database_env["POSTGRES_DB"]["value"]
    port = service["spec"]["ports"][0]["port"]
    assert url == (
        f"postgresql://{user}:$(POSTGRES_PASSWORD)@ml-sentinel-postgres:{port}/{name}"
    )
    assert database_env["POSTGRES_PASSWORD"]["valueFrom"] == env["POSTGRES_PASSWORD"][
        "valueFrom"
    ]


def test_cluster_postgres_matches_the_ci_version_and_runs_locked_down():
    ci = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())
    ci_image = ci["jobs"]["tests"]["services"]["postgres"]["image"]

    deployment = find(
        load_documents(SHARED_STATE_DIR / "postgres.yaml"),
        "Deployment",
        "ml-sentinel-postgres",
    )
    pod = deployment["spec"]["template"]["spec"]
    (container,) = pod["containers"]
    assert container["image"] == ci_image
    assert deployment["spec"]["strategy"]["type"] == "Recreate"
    assert pod["automountServiceAccountToken"] is False
    assert pod["securityContext"]["runAsNonRoot"] is True
    assert container["securityContext"]["readOnlyRootFilesystem"] is True
    assert container["securityContext"]["allowPrivilegeEscalation"] is False
    assert "limits" in container["resources"]
