# ML Sentinel

> An autonomous reliability layer for production machine learning systems.

ML Sentinel is an experimental MLOps platform designed to observe, evaluate, and automatically respond to problems in production ML systems.

The goal is not simply to deploy models.

The goal is to build a system that can answer:

- Is this model healthy?
- Is the production data changing?
- Is model performance degrading?
- Should a new model version be promoted?
- Should a deployment be blocked?
- Should the system retrain?
- Should we roll back?

## Vision

ML systems are different from traditional software systems.

A service can be:

- running
- responsive
- within CPU/memory limits
- returning HTTP 200

and still be producing bad predictions.

ML Sentinel aims to detect these failures and turn observations into automated decisions.

## Core Loop

```text
Observe
   ↓
Detect
   ↓
Diagnose
   ↓
Decide
   ↓
Act
   ↓
Verify
   ↺
```

## Capabilities

Everything below runs locally without AWS. Actions that change models, such as retraining, promotion, and rollback, are implemented but run in dry-run mode by default; the API only records them unless [real actions are enabled](#real-actions-from-the-api). Real actions must pass the safeguards in [Safeguards for Real Actions](#safeguards-for-real-actions).

### Model Lifecycle
- Experiment tracking and model versioning with MLflow
- Cross-validated model evaluation and optional candidate benchmarks
- Validation and canary-checked promotion through the `production` alias
- Rollback to the previous registered version, skipping canary demo versions and rejected retrained versions
- Retraining as a Kubernetes Job that offers the new model as the `candidate`, never as production
- Serving that follows the `production` alias without a restart

### ML Observability
- Aggregate and per-feature data drift detection
- Prediction drift detection
- Model quality from labeled predictions
- Average and P95 latency monitoring
- Model age from the registry
- Scheduled background evaluation of monitoring signals
- Prometheus metrics, a Grafana dashboard, and local alert rules

### Reliability
- A prioritized policy engine with stable reason codes (see [Reliability Policy](#reliability-policy))
- Canary evaluation of candidate models, including shadow scoring on live requests
- Optional canary traffic split, where the candidate serves a configured share of predictions and pauses automatically when blocked
- Model health scoring
- Suspected training-serving skew detection
- Audit events for every controller decision, including live monitoring

### Automation
- Retraining followed by validation and promotion when approved
- Deployment blocking, local to ML Sentinel or by pausing the Kubernetes Deployment
- A [Kubernetes adapter](#kubernetes-adapter) that pauses the API Deployment or rolls it back to its previous revision
- Rollback when latency exceeds its threshold
- Safeguards for real actions: a kill switch, an opt-in allowlist, per-action cooldowns, a daily cap, and per-request human approval

### Chaos Testing

The local chaos runner intentionally introduces these failures:

- Data drift
- Concept drift
- Training-serving skew
- Bad model versions
- Latency spikes
- Stale models
- Canary failures

The objective is to test whether the platform can detect and respond to these situations.

The chaos runner sends synthetic drift, spike, shift, and corruption scenarios through monitoring and the dry-run control loop. Actions follow configured policy thresholds; for example, corruption limited to one feature can remain below the aggregate drift threshold. It can also supply a latency signal to exercise rollback policy.

A concept-drift scenario keeps the baseline feature distribution but inverts the feature-target relationship, so feature drift detection does not flag it. When a fitted model is passed to the chaos runner, it scores the scenario labels on rows with complete features and supplies the resulting quality signal, which triggers retraining when accuracy falls below the policy threshold.

A training-serving skew scenario reports temperature in Fahrenheit while the target still follows the Celsius value. One skewed feature stays below the aggregate drift threshold, so without a model the policy keeps the current model. With a model, the policy sees degraded quality alongside drift in fewer features than the aggregate drift threshold and blocks deployment with the reason `suspected_training_serving_skew` instead of retraining, because retraining on skewed inputs would hide a pipeline fault. Degraded quality with no feature drift (concept drift) or with drift in most features still triggers retraining. This is a heuristic: a genuine change in a single feature can produce the same pattern.

A bad-model canary scenario trains a deliberately broken candidate on inverted labels, scores it and the production model on the same labeled synthetic traffic, and passes both accuracies to canary evaluation, which blocks the candidate. A healthy retrained candidate can differ from the production model by about one accuracy point on the same traffic, so a small canary tolerance avoids blocking it. These checks do not register or promote any model.

A stale-model scenario sends healthy traffic through the control loop with a supplied model age. The policy retrains with the reason `model_age_above_threshold` when the model is older than the configured maximum age (30 days by default) and no higher-priority latency, quality, or drift rule applies. The local API reads the production model version's MLflow registration time when it loads the model, reports `model_age_days` from `GET /monitoring/drift`, and supplies it to the policy. A rollback to an older version therefore reports that version's age. Reading model age does not modify the registry. These tests do not alter live traffic or invoke real deployment actions.

To inject a latency fault into a running API, set `CHAOS_PREDICTION_DELAY_MS` (0 by default, at most 10000). Every prediction then waits that long inside the measured latency, as a slow release would, and the API logs a warning at startup. It is meant for chaos tests only; on Kubernetes, setting it in the Deployment creates a new revision that a [rollback](#kubernetes-adapter) removes.

### Not Yet Built
- Promotion or MLflow alias rollback from the API, by design: a person promotes a candidate, and the API only pauses or rolls back its Deployment
- Fewer skew false positives: when labeled quality sits near its 0.6 threshold, sampling noise in one feature matches the suspected-skew pattern. On kind, normal traffic at quality 0.56 with one noisy feature asked to block the deployment; the request waited for approval and was rejected
- A narrower rejection: rejecting a request holds every request for that action for 24 hours, so a genuine problem in that window is suppressed until the rejection expires
- Cloud deployment: the [Terraform](#cloud-infrastructure) creates only S3 storage and an IAM policy, it is tested on an AWS emulator and has never been applied to AWS, and nothing runs the app in AWS

## Architecture

```text
                 ML SENTINEL

                    Data
                     │
                     ▼
              ┌──────────────┐
              │ Feature Layer│
              └──────┬───────┘
                     │
                     ▼
              ┌──────────────┐
              │ Model Gateway│
              └──────┬───────┘
                     │
              ┌──────┴──────┐
              │             │
              ▼             ▼
           Model v1      Model v2
              │             │
              └──────┬──────┘
                     ▼
              ┌──────────────┐
              │Observability │
              └──────┬───────┘
                     │
                     ▼
              ┌──────────────┐
              │Policy Engine │
              └──────┬───────┘
                     │
          ┌──────────┼──────────┐
          ▼          ▼          ▼
       Retrain    Promote    Rollback
```

## Technology

The project is designed to run locally using free/open-source tools.

Technologies in use:

- Python
- scikit-learn, with optional XGBoost and LightGBM benchmarks
- SHAP
- MLflow
- FastAPI
- Evidently
- SQLite for local prediction observations, or optional Postgres (psycopg) shared by API processes
- DVC for local data versioning
- Prometheus
- Grafana
- Docker
- Kubernetes manifests with Kustomize
- GitHub Actions
- pytest

Additional technologies will only be introduced when they solve a clearly defined engineering problem.

## Model Evaluation

Training now runs stratified five-fold cross-validation on the training split and logs each metric's mean and standard deviation to MLflow. The existing holdout validation metrics remain separate and unchanged.

Holdout metrics include balanced accuracy, the mean of each class's recall. A model that predicts one class for everything scores 0.5 on it, however imbalanced the data.

### Promotion Validation

Automatic retraining scores the candidate and the current production model on the same rows: the 20% validation split the new training run held out, which the candidate has not seen. The candidate is promoted only when its balanced accuracy is at least the current model's. Metrics that each version logged at training time are not compared, because each was measured on that version's own validation data. Production version 4 showed why: it predicted class 1 for every request, and its logged F1 of 0.95 on mostly class-1 data beat a retrained model's 0.45, so the old check blocked a fix that the shared-data check accepts (balanced accuracy 0.585 against 0.500). Comparing logged metrics is still available by calling `validate_and_promote` without evaluation data. This in-process path promotes a passing candidate; the API never uses it. An approved `RETRAIN` from the API runs the [retraining Job](#retraining-job) instead, which only offers a candidate.

An optional benchmark compares the logistic-regression baseline with CPU-only XGBoost and LightGBM candidates using the same folds. Logistic regression remains the default; benchmarking does not register or promote the candidates.

LightGBM is included in `requirements-dev.txt` and imported only when its benchmark candidate is built, so baseline training does not require it.

An optional logistic-regression tuning helper searches regularization strength and class weighting using stratified cross-validation. It returns a best estimator for evaluation without changing the default training workflow.

SHAP explanations are available for the fitted logistic-regression pipeline. Attributions are additive on the model's log-odds scale and do not alter predictions or model registry state.

Drift monitoring uses Evidently data-drift reports. Evidently compares each feature with a statistical test or a distance score. For distance scores, used with larger reference datasets, a score of 0.1 or greater is reported as drifted. Statistical tests, used with reference datasets of up to 1,000 rows, return p-values; ML Sentinel reports one minus the p-value as the drift score, and a feature is drifted when its p-value is at most 0.05 (a score of at least 0.95). Higher scores always indicate more drift. The dataset is considered drifted when at least 50% of monitored features are drifted. Monitoring snapshots include both the aggregate drift status and per-feature scores and thresholds.

## Local Data Versioning

DVC tracks the reference dataset and generated production datasets using local cache storage. Dataset contents remain local and ignored by Git; DVC metadata files are versioned. No DVC remote is configured, so data is not uploaded or shared. Install `requirements-dev.txt`, then use `dvc status` and `dvc checkout` to inspect or restore tracked data.

## Project Philosophy

This project follows one principle:

> Don't add infrastructure because it is popular.  
> Add it because the system needs it.

The platform will evolve incrementally, with architectural decisions documented throughout development.

## Status

🚧 Under active development.

The local reliability loop runs end to end: the API serves the production model, optionally sends a share of predictions to a candidate, records predictions, evaluates drift, quality, latency, and model age on a schedule, and audits the policy decision. Every chaos scenario listed above has a synthetic test.

The API also runs on Kubernetes, as two replicas that [share state in Postgres](#shared-state-in-postgres). The [manifests](#kubernetes-deployment) and the [Kubernetes adapter](#kubernetes-adapter) were tested on a local kind cluster with in-cluster MLflow and Postgres servers. With [real actions enabled](#real-actions-from-the-api), the API paused and rolled back its own Deployment, and started a [retraining Job](#retraining-job), each only after a person approved it.

By default, every action is dry-run: decisions are audited, but nothing is retrained, rolled back, or blocked. Real actions are opt-in and pass the [safeguards](#safeguards-for-real-actions), approval included. The API never trains in its own pods and never moves the MLflow `production` alias; retraining offers a candidate that a person promotes.

See [Not Yet Built](#not-yet-built) for the remaining gaps.

## Local CI and Container Image

The GitHub Actions workflow runs the test suite, [checks the Terraform](#cloud-infrastructure) on an AWS emulator, and builds the container image on pushes to `main`, pull requests targeting `main`, and manual dispatches. Pushes to `main` also publish the image to the GitHub Container Registry as `ghcr.io/muskansohaney/ml-sentinel`, tagged `latest` and `sha-<short commit>`; pull requests and manual runs only build it. To run the same checks locally:

```bash
python -m pip install -r requirements-dev.txt
pytest -q
docker build --tag ml-sentinel:local .
```

The test suite includes a local MLflow acceptance path that trains and registers a model in a temporary SQLite store, serves predictions, and evaluates monitoring. It does not access AWS or promote a model outside its isolated test registry. Test registries keep their model files and training output in temporary folders; a check fails any test module that adds files to `mlruns/` or `models/`, where the real registry's artifacts and the default model output live.

`pytest.ini` filters a few known warnings from third-party libraries, so a clean run reports no warnings. A warning that appears points at new project code or a dependency change and is worth checking.

`requirements.txt` contains runtime dependencies; `requirements-dev.txt` adds test dependencies. The serving container expects a reachable MLflow tracking store with a model assigned to the `production` alias. Configure `MLFLOW_TRACKING_URI` for that store when running the image. The API checks the `production` alias at most once every `MODEL_REFRESH_INTERVAL_SECONDS` (60 by default) when requests arrive and reloads the model if the alias has moved; if the registry is unavailable it keeps serving the current version. The API never changes the alias; building the image does not provision or modify a model registry.

## Kubernetes Deployment

`deploy/kubernetes` holds Kustomize manifests for running the API on a cluster:

- `base`: the `ml-sentinel` namespace, the API Deployment (image `ghcr.io/muskansohaney/ml-sentinel:latest`, published by CI) and Service on port 8000, a headless `ml-sentinel-api-pods` Service that lists every API pod, a ConfigMap of runtime settings, and a 1 Gi volume mounted at `/app/logs` for observations, the audit log, and safeguard state.
- `components/shared-state`: runs the API as two replicas that [share state in Postgres](#shared-state-in-postgres). It adds a Postgres 18.7 server (the version CI tests against) with a 1 Gi volume, sets `DATABASE_URL` from the `ml-sentinel-postgres` Secret, replaces the API's state volume with per-pod scratch space, and switches to rolling updates that start a new pod before stopping an old one.
- `components/deployment-adapter` and `components/retrain-job`: opt-in permissions for [real actions](#real-actions-from-the-api); see the [Kubernetes adapter](#kubernetes-adapter) and the [retraining Job](#retraining-job).
- `local`: `base` with the `shared-state` component, plus an in-cluster MLflow server (`ghcr.io/mlflow/mlflow`, the version pinned in `requirements.txt`) that stores the registry and serves model artifacts, Prometheus, Alertmanager, and Grafana with the project's alert rules and dashboard, and a single-node [kind](https://kind.sigs.k8s.io/) cluster file. It swaps the API image for `ml-sentinel:local`, built and loaded into kind as shown below.

With `base` alone, the API runs as one replica with the `Recreate` strategy: state is in files on a `ReadWriteOnce` volume, and the process runs its own monitoring schedule. With `shared-state`, as in `local`, two replicas share Postgres and one of them runs the schedule. The API runs as the image's non-root user (uid 10001) with a read-only root filesystem, and its startup, readiness, and liveness probes call `GET /health`. Before a pod stops, it keeps serving for 5 seconds while the Service stops routing to it, so replacing a pod does not refuse requests. Prometheus scrape annotations point at `/metrics`. Postgres also runs as non-root with a read-only root filesystem.

The reference data is DVC-tracked and not in the image, so the API reads it from a ConfigMap you create. The API exits at startup until the registry has a model under the `production` alias, so the pod restarts until one is registered.

```bash
kind create cluster --config deploy/kubernetes/local/kind-cluster.yaml
docker build --tag ml-sentinel:local .
kind load docker-image ml-sentinel:local --name ml-sentinel
kubectl apply -k deploy/kubernetes/local
# The database password; the API and Postgres pods wait for it.
kubectl -n ml-sentinel create secret generic ml-sentinel-postgres \
  --from-literal=password="$(openssl rand -hex 24)"
kubectl -n ml-sentinel create configmap ml-sentinel-reference \
  --from-file=reference.csv=data/reference/reference.csv
kubectl -n ml-sentinel port-forward svc/mlflow 5000:5000
# In another shell: train and register into the cluster's registry, then
# assign the production alias (for example in the MLflow UI).
MLFLOW_TRACKING_URI=http://localhost:5000 python -m ml_sentinel.models.train \
  --data data/reference/reference.csv --output models/cluster-model.joblib
kubectl -n ml-sentinel port-forward svc/ml-sentinel-api 8000:8000
# Dashboard and alerts:
kubectl -n ml-sentinel port-forward svc/grafana 3000:3000
kubectl -n ml-sentinel port-forward svc/prometheus 9090:9090
kubectl -n ml-sentinel port-forward svc/alertmanager 9093:9093
```

In the cluster, Prometheus scrapes every API pod, found through the headless `ml-sentinel-api-pods` Service, and evaluates the same [alert rules](#local-monitoring-dashboard) as Docker Compose; Grafana provisions the **ML Sentinel Reliability** dashboard. Grafana starts with its default `admin`/`admin` login and asks for a new password; both Services are reachable only through port-forwarding. Prometheus keeps 2 days of history in the pod, which is lost when the pod is replaced. Both run as non-root with read-only root filesystems. Grafana uses the plugins bundled in its pinned image (`GF_PLUGINS_PREINSTALL_DISABLED`): on a read-only filesystem, its startup plugin updates fail and leave the Prometheus datasource unregistered. Kustomize cannot read files outside its folder, so `deploy/kubernetes/local/monitoring/files` holds copies of the rules, Alertmanager config, dashboard, and Grafana provisioning from `monitoring/`; a test fails if they differ, so copy changes across.

Keep the local port at 5000 when forwarding MLflow: the server accepts only the hosts in its `--allowed-hosts` list and answers `403 Invalid Host header` to others, such as `localhost:15000`.

These steps were run on a kind cluster (Kubernetes 1.37) with the `deployment-adapter` component and `ALLOWED_REAL_ACTIONS=BLOCK_DEPLOYMENT,ROLLBACK`. The API served predictions and evaluated monitoring in the pod; the service account could get and patch only its own Deployment and list ReplicaSets. A rollback waited for approval, then moved the Deployment from revision 2 to revision 1, restarting the pod with the audit log and cooldown intact. A block, after approval, paused the Deployment and held back a later template change until `kubectl rollout resume`.

Real traffic also triggered both actions on kind, with no signals supplied by hand. Traffic came from a pod in the cluster running the project's data generator. A release that set `CHAOS_PREDICTION_DELAY_MS=800` pushed P95 latency to about 800 ms; within a minute the scheduled evaluation asked to roll back, `MLHighPredictionLatency` and `MLActionAwaitingApproval` reached Alertmanager, and after approval through `/approvals` the next evaluation rolled the Deployment back, latency returned to about 2 ms, and a repeated request was held by the cooldown. Training-serving skew traffic then lowered quality to 0.46 with only `temperature` drifting; after approval, the next evaluation paused the Deployment, and a later slow release stayed at zero replicas while the paused revision kept serving.

Plan for about 6 GB of free disk for the kind node and the API, MLflow, Postgres, Prometheus, and Grafana images. The MLflow server uses about 1.6 GiB of memory, so its limit is 2 Gi; each API replica peaked at about 300 MiB in the cluster, under its 1 Gi limit, and Postgres at about 120 MiB of its 512 Mi. Grafana peaked at about 270 MiB and Prometheus at about 45 MiB, under their 512 Mi limits; Alertmanager used about 20 MiB of its 128 Mi.

The API reads `REFERENCE_DATA_PATH`, `MONITORING_DB_PATH`, and `DECISION_LOG_PATH` from the environment when set; the defaults are the project's `data/reference/reference.csv`, `logs/monitoring.sqlite3`, and `logs/decisions.jsonl`. `tests/test_kubernetes_manifests.py` checks that the manifests agree with the Dockerfile, the `/health` endpoint, the pinned MLflow version, and the settings the code reads. For other clusters, use `base`, pin the image to a published commit with `kustomize edit set image ghcr.io/muskansohaney/ml-sentinel:sha-<commit>` in your overlay rather than relying on `latest`, and point `MLFLOW_TRACKING_URI` at your MLflow server. Applying the manifests does not change any registry alias.

### Kubernetes Adapter

`KubernetesDeploymentAdapter` in `ml_sentinel.control.kubernetes` acts on the API's Deployment through the Kubernetes API, using `requests` and no Kubernetes client library:

- **Block:** pauses the Deployment and annotates it with `ml-sentinel.io/blocked-reason` and `ml-sentinel.io/blocked-at`. A changed image or setting is recorded but does not roll out until a person runs `kubectl -n ml-sentinel rollout resume deployment/ml-sentinel-api`. ML Sentinel never resumes it.
- **Roll back:** restores the pod template of the Deployment's previous revision, as `kubectl rollout undo` does. It refuses a paused Deployment or one with no earlier revision.

Give the adapter to an `ActionExecutor` as `deployment_platform`. A real `BLOCK_DEPLOYMENT` then pauses the Deployment instead of only answering locally, and goes through every safeguard, including approval. `rollback_target` chooses what a real `ROLLBACK` reverts: `"model"` (the default) moves the MLflow `production` alias back as before, and `"deployment"` rolls back the Deployment instead and leaves the registry alone. Failures return `FAILED` with the API's message, and results carry `scope: kubernetes` with the Deployment's revision, images, and paused state.

```python
from ml_sentinel.control.actions import ActionExecutor
from ml_sentinel.control.guardrails import GuardedExecutor, GuardPolicy
from ml_sentinel.control.kubernetes import (
    KubernetesConnection,
    KubernetesDeploymentAdapter,
    default_namespace,
)
from ml_sentinel.policy.engine import PolicyAction

adapter = KubernetesDeploymentAdapter(
    KubernetesConnection.in_cluster(), namespace=default_namespace()
)
executor = GuardedExecutor(
    ActionExecutor(dry_run=False, deployment_platform=adapter),
    GuardPolicy(allowed_actions=frozenset({PolicyAction.BLOCK_DEPLOYMENT})),
)
```

By default the API pod gets no service account token. The opt-in `deploy/kubernetes/components/deployment-adapter` component adds a ServiceAccount and a Role limited to `get` and `patch` on the `ml-sentinel-api` Deployment and `list` on ReplicaSets; add it to an overlay with `components: [../components/deployment-adapter]`. The `retrain-job` component, added on top of it, lets the API start [retraining Jobs](#retraining-job). Outside a pod, build a `KubernetesConnection` with the API server URL, a token, and a CA bundle. The tests run the adapter against a fake Kubernetes API, so no cluster is contacted.

## Cloud Infrastructure

`infra/terraform` is an optional, never-applied AWS scaffold; local development does not need it, and no AWS account is required to work on this project. Each environment (`dev`, `staging`, `prod`) is its own Terraform root and creates two private S3 buckets, for MLflow artifacts and for data, and an IAM policy scoped to them that is not attached to anything. See [infra/terraform/README.md](infra/terraform/README.md).

The scaffold is tested without AWS. `infra/terraform/scripts/check-with-moto.sh` applies each environment to [Moto](https://github.com/getmoto/moto), an open-source AWS emulator running locally, with fake credentials. It checks that every bucket blocks public access, uses AES256 encryption, and denies requests without TLS, and that the IAM policy is attached to nothing. It then plans again and destroys everything. It works in a temporary copy, so no state files reach the repository:

```bash
docker run -d --rm --name ml-sentinel-moto -p 127.0.0.1:15000:5000 motoserver/moto:5.2.7
MOTO_ENDPOINT=http://127.0.0.1:15000 infra/terraform/scripts/check-with-moto.sh   # or: ... dev
docker stop ml-sentinel-moto
```

It needs Terraform, the AWS CLI, and Python 3. CI runs it on every push, after `terraform fmt -check` and `terraform validate`. A run of all three environments takes under 3 minutes. The check fails when a setting is wrong: with public ACLs allowed on one bucket, it stopped with `public access not fully blocked`.

Moto ignores tags that the AWS provider sends with `CreateBucket`, so the second plan always wants to add bucket tags, and the bucket policy that depends on those buckets shows as unknown until apply. The check allows exactly those two changes and fails on any other. Real AWS stores the tags, so they are not checked here.

Applying to real AWS creates billable resources and needs explicit approval and your own credentials; it has not been done.

## Drift Monitoring API

`GET /monitoring/drift` compares the latest 1,000 locally stored prediction observations with the configured reference data after at least 30 observations have been collected. Successful predictions are recorded in the ignored `logs/monitoring.sqlite3` database, or in Postgres when `DATABASE_URL` is set (see [Shared State in Postgres](#shared-state-in-postgres)); labeled predictions from the current model version provide model-quality metrics. Each SQLite read or write opens its own connection and closes it when done. When evaluation is available, the response includes aggregate and per-feature drift, quality, average and P95 latency, the model health score, model age, a policy action, and a stable reason code. The Prometheus `/metrics` endpoint exports observation counts, drift share, evaluation status, latency, health, and model age.

The API also runs the same evaluation in the background every `MONITORING_INTERVAL_SECONDS` (60 by default), so metrics, alerts, and the audit log stay current without requests; set it to `0` to disable the schedule. A failed scheduled evaluation is logged and retried at the next interval, and scheduled and requested evaluations never run at the same time. Without `DATABASE_URL`, each API process runs its own schedule; with it, one process runs the schedule for all of them (see [Shared State in Postgres](#shared-state-in-postgres)). `ml_sentinel_monitoring_scheduler_leader` is 1 on the process that runs it.

To limit audit log growth, a scheduled evaluation is recorded only when its action, reason code, or model version differs from the last scheduled decision recorded, or when `MONITORING_AUDIT_HEARTBEAT_SECONDS` (3600 by default) has passed since then. A steady system therefore adds about 24 scheduled audit events per day instead of one per evaluation; set the heartbeat to `0` to record every scheduled evaluation. Metrics are still updated on every evaluation, and decisions requested through `/monitoring/drift` are always recorded. An action that ran or failed (`COMPLETED`, `BLOCKED`, or `FAILED`) is always recorded too, even when its decision is unchanged.

By default, reporting does not execute promotion or rollback. Each evaluated report sends its policy decision through the controller with a dry-run executor, which appends an audit event with status `DRY_RUN` to `logs/decisions.jsonl`; reports with insufficient data record no decision. See [Real Actions from the API](#real-actions-from-the-api) to let the API pause or roll back its Kubernetes Deployment.

### Shared State in Postgres

Set `DATABASE_URL` to a `postgresql://` URL to keep the API's state in Postgres instead of files under `logs/`, so several API processes or replicas share it. It is empty by default, and any other scheme stops the API at startup. With it set:

| State | Without `DATABASE_URL` | With `DATABASE_URL` |
|---|---|---|
| Recent predictions | `logs/monitoring.sqlite3` | `prediction_observations` table |
| Audit log | `logs/decisions.jsonl` | `decision_events` table |
| Approval requests | `logs/approvals.json` | `approvals` row of `state_documents` |
| Safeguard history (cooldowns, daily cap) | `logs/action_state.json` | `action_state` row of `state_documents` |
| Kill switch | `logs/actions.disabled` | The file, or the shared `kill_switch` row |

Tables are created on first use; replicas starting together take a Postgres advisory lock so only one creates each. Approval requests and safeguard history are the same JSON documents as the files, changed under a Postgres advisory lock instead of a file lock, so their rules are unchanged. A real action's checks, its approval, and its record in the history happen while every replica waits, so an approved action runs once however many replicas reach it: in a test, six processes racing for one approval ran it once, and the other five were held by the cooldown. Each process keeps a pool of up to 4 connections per database: on a local Postgres, a write took about 10 ms when it opened its own connection and about 1 ms from the pool, with 8 processes writing at once. The newest 1,000 rows are kept, as with SQLite.

The commands for approvals, the kill switch, and the audit log use `DATABASE_URL` when it is set, so they work from any replica:

```bash
python -m ml_sentinel.control.approvals list
python -m ml_sentinel.control.guardrails kill-switch on --by <name>
python -m ml_sentinel.control.guardrails kill-switch off --by <name>
python -m ml_sentinel.control.guardrails kill-switch status
python -m ml_sentinel.monitoring.audit --limit 20
```

The shared kill switch records who turned it on or off and when; a replica's own `logs/actions.disabled` file still stops that replica. Without `DATABASE_URL`, the kill switch command explains to use the file instead, and the audit command reads `DECISION_LOG_PATH` (`logs/decisions.jsonl` by default).

With `DATABASE_URL`, processes also share two things that were per process:

- **One monitoring schedule.** At each interval, a process tries to take a Postgres session lock on a connection of its own, without waiting. The holder runs the scheduled evaluation, and the others skip it, so policy decisions, real actions, and the audit log come from one place. If the holder stops or loses its connection, Postgres releases the lock and another process takes over at its next interval. `ml_sentinel_monitoring_scheduler_leader` is 1 on the holder and 0 elsewhere. A requested `GET /monitoring/drift` still evaluates on whichever process receives it; its actions go through the same shared safeguards.
- **The canary block.** When the comparison blocks a candidate, the block is stored in Postgres, and every process stops routing traffic to it. Each process re-reads it at most every 5 seconds, not on every prediction. If it cannot be read, the traffic split pauses and production serves every request until it can.

Checked with two API processes sharing one Postgres and a deliberately broken candidate given half the traffic. Process A held the schedule, and traffic went only to B. A judged the 80 predictions B had served, blocked the candidate, and B then sent all of its next 40 requests to production. After A was killed with `SIGKILL`, B took over the schedule within 3 seconds (one interval) and kept the block. Only the process holding the schedule wrote scheduled decisions to the audit log.

Monitoring gauges, such as drift, quality, and the canary comparison, are updated by the process that evaluates, so on other processes they keep their last or initial values. The dashboard therefore reads each gauge from the pod that evaluated most recently (the one with the newest `ml_sentinel_monitoring_last_evaluation_timestamp_seconds`) and sums counters across pods, so each panel shows one series with one process or several; a test keeps new panels to this rule. Alert rules already require a recent evaluation on the same pod, so a pod that has not evaluated cannot fire them; `MLCanaryFallback` sums fallbacks across pods, because the pod that served a failed candidate request may not be the one evaluating.

The `local` overlay runs two replicas this way. On kind, with the `deployment-adapter` component, `ALLOWED_REAL_ACTIONS=ROLLBACK`, and continuous labeled traffic through the API Service:

- Exactly one pod reported `ml_sentinel_monitoring_scheduler_leader` 1, Prometheus scraped both pods, and both counted the same recent predictions, whichever pod had served them.
- A release with `CHAOS_PREDICTION_DELAY_MS=800` raised P95 latency to 802 ms, and the leader asked to roll back. Both pods listed the same pending request; it was approved through the load-balanced Service, and 16 seconds later the leader rolled the Deployment back to the fast revision. The audit log in Postgres recorded the rollback as completed once, the approval as used, and the next request as held by the cooldown.
- After the leader pod was deleted, the other pod took over the schedule within 8 seconds, and the replacement pod joined as a standby. Every dashboard query returned one series: quality showed the leader's 0.608, where the standby's own gauge still read 0.
- With the 5-second pause before a pod stops, no request failed while two pods were deleted and the Deployment was restarted; without it, 5 of about 4,100 requests failed while pods were replaced.

The Postgres tests run when `TEST_DATABASE_URL` is set and are skipped otherwise; each test uses its own schema and drops it afterwards. CI runs them against a throwaway Postgres 18.7 service and fails rather than skipping when it is missing. To run them locally:

```bash
docker run -d --rm --name ml-sentinel-test-postgres \
  -e POSTGRES_USER=sentinel -e POSTGRES_PASSWORD=sentinel-test -e POSTGRES_DB=sentinel \
  -p 127.0.0.1:55432:5432 --tmpfs /var/lib/postgresql postgres:18.7-alpine
TEST_DATABASE_URL=postgresql://sentinel:sentinel-test@127.0.0.1:55432/sentinel pytest -q
docker stop ml-sentinel-test-postgres
```

## Shadow Canary

When the MLflow registry assigns the `candidate` alias to a model version, the API loads that model alongside production and follows the alias on the same refresh check as `production`. Each `/predict` request is also scored by the candidate after the production prediction and its latency are measured. Unless the canary traffic split below is enabled, responses always come from production, and a candidate failure is logged without affecting the request. Shadow predictions are stored with the request in `logs/monitoring.sqlite3`.

`/monitoring/drift` includes a `shadow_canary` section comparing production and candidate accuracy on the same recent labeled requests. With fewer than 30 such requests the decision is `INSUFFICIENT_DATA`; otherwise canary evaluation returns `PROMOTE` or `BLOCK`, allowing the candidate to trail production by up to `SHADOW_CANARY_THRESHOLD` (0.02 by default, about the difference between healthy retrained models). The section is `null` when no candidate is assigned. Each evaluation also exports the comparison to Prometheus as `ml_sentinel_shadow_canary_active`, `ml_sentinel_shadow_canary_labeled_count`, `ml_sentinel_shadow_canary_accuracy` (labeled by `model`), and `ml_sentinel_shadow_canary_blocked` (1 for `BLOCK`, 0 for `PROMOTE`, empty otherwise). The shadow canary only reports: it does not promote the candidate, change any alias, or affect the reliability policy or audit log.

### Canary Traffic Split

Set `CANARY_TRAFFIC_PERCENT` (0 to 100; 0 by default) to let the candidate serve that share of `/predict` responses, chosen at random per request. Requests the candidate serves report `"served_by": "candidate"` and the candidate's `model_version`; production then scores them in the shadow, so the canary comparison covers every labeled request either model served. With the default of 0 the candidate stays in shadow mode.

The split has two safeguards. When the canary comparison decides `BLOCK`, the candidate stops serving traffic and production serves every request; it resumes only after a later comparison no longer blocks that version, or a different version is assigned the `candidate` alias. If the candidate fails on a request, production serves that request and `ml_sentinel_canary_fallback_total` increases.

Production's quality, latency, and prediction drift only count requests production served, so candidate results never feed the reliability policy; feature drift still uses all recent requests, because both models see the same inputs. `/health` reports `candidate_version`, `canary_traffic_percent`, and `canary_traffic_active`, and Prometheus exports `ml_sentinel_canary_traffic_percent` and `ml_sentinel_canary_traffic_active`. The Grafana dashboard shows the split's status and the traffic each model version serves, and the `MLCanaryFallback` alert fires when the candidate fails on live requests; a pause is covered by `MLShadowCandidateBlocked`. The split never changes a registry alias; promoting the candidate remains a manual decision.

### Canary Demo

`ml_sentinel.chaos.canary_demo` fills the shadow canary and traffic split with data, so the dashboard's canary panels can be seen working. It needs a registry with a `production` model and a running API:

```bash
export PYTHONPATH=src
# Train a candidate on inverted labels and assign it the candidate alias.
python -m ml_sentinel.chaos.canary_demo register --kind bad
# Send labeled normal traffic to the API and print the canary decision.
python -m ml_sentinel.chaos.canary_demo traffic --url http://localhost:8000 --requests 200
# Remove the candidate alias again.
python -m ml_sentinel.chaos.canary_demo clear
```

`--kind healthy` trains the candidate the same way as production instead, so the comparison returns `PROMOTE`. Commands use `MLFLOW_TRACKING_URI` (`sqlite:///mlflow.db` by default), and `register --data` chooses the training file (`data/reference/reference.csv` by default). The API picks up the alias within `MODEL_REFRESH_INTERVAL_SECONDS`; start it with `CANARY_TRAFFIC_PERCENT` above 0 to see the split as well as shadow scoring. `traffic` takes `--delay` (seconds between requests) to spread requests over time for the dashboard, and `--seed` for repeatable traffic.

The demo only changes the `candidate` alias. It refuses to run without a `production` model, checks that the `production` alias is unchanged afterwards, and never replaces or clears a `candidate` alias it did not assign. Each version it registers keeps the `ml_sentinel.canary_demo` tag after `clear`, and model rollback skips tagged versions, so a deliberately broken demo model can never become a rollback target.

On a copy of the local registry, with production on version 7 and `CANARY_TRAFFIC_PERCENT=25`:

| Candidate | Requests it served | Accuracy, production vs. candidate | Decision | Split afterwards |
|---|---|---|---|---|
| `bad` (version 8) | 29 of 120 | 0.642 vs. 0.358 | `BLOCK` | Paused |
| `healthy` (version 9) | 25 of 120 | 0.642 vs. 0.633 | `PROMOTE` | Active |

## Reliability Policy

The policy engine evaluates rules in priority order and returns the first match. Every decision includes a stable reason code, which appears in `/monitoring/drift` responses and controller audit events. A rule whose signal is unavailable, such as latency or quality without observations, is skipped. Thresholds shown are defaults and can be configured per evaluation.

| Priority | Condition | Action | Reason code |
|---|---|---|---|
| 1 | P95 latency above 500 ms | `ROLLBACK` | `latency_above_threshold` |
| 2 | Quality below 0.60 while at least one feature, but fewer than 50% of features, drifted | `BLOCK_DEPLOYMENT` | `suspected_training_serving_skew` |
| 3 | Quality below 0.60 otherwise | `RETRAIN` | `model_quality_below_threshold` |
| 4 | Prediction drift and at least 50% of features drifted | `RETRAIN` | `feature_and_prediction_drift_detected` |
| 5 | Prediction drift with fewer than 50% of features drifted | `RETRAIN` | `prediction_drift_detected` |
| 6 | Aggregate feature drift without prediction drift | `RETRAIN` | `feature_drift_detected` |
| 7 | Model registered more than 30 days ago | `RETRAIN` | `model_age_above_threshold` |
| 8 | No rule matched | `KEEP` | `no_reliability_threshold_breached` |

Actions run through a dry-run executor by default: they are recorded but do not retrain, roll back, or block anything.

### Safeguards for Real Actions

`ReliabilityController` refuses a real (non-dry-run) `ActionExecutor` unless it is wrapped in `GuardedExecutor` from `ml_sentinel.control.guardrails`. Before a real `RETRAIN` or `ROLLBACK`, and before a real `BLOCK_DEPLOYMENT` when the executor has a [deployment platform](#kubernetes-adapter), the guard checks, in order:

1. **Kill switch:** if `logs/actions.disabled` exists, or the [shared kill switch](#shared-state-in-postgres) is on, no real action runs. It is checked on every decision, so either stops actions without a restart.
2. **Allowlist:** the action must be listed in `GuardPolicy.allowed_actions`, which is empty by default.
3. **Cooldown:** a retrain runs at most once per 24 hours, and a rollback or a cluster block at most once per hour.
4. **Daily cap:** at most 3 real actions run in any 24 hours.
5. **Approval:** a person must approve the request (on by default; `GuardPolicy.require_approval`).

A refused action returns the status `SUPPRESSED`, and its audit event names the safeguard in `guard` (`kill_switch`, `not_allowed`, `cooldown`, `daily_limit`, `pending_approval`, or `rejected`); `guard` is `null` otherwise. An attempt counts toward the cooldown and the cap when it starts, so a failing action cannot retry in a loop. Execution history is kept in `logs/action_state.json`, or in Postgres with `DATABASE_URL`, and survives restarts. Dry-run results, `KEEP`, and a local-only `BLOCK_DEPLOYMENT` (no deployment platform) pass through unchanged. The API uses a dry-run executor unless `ALLOWED_REAL_ACTIONS` is set, so by default the safeguards do not change its behavior.

#### Real Actions from the API

The API builds its executor once at startup from `ALLOWED_REAL_ACTIONS`, a comma-separated list that is empty by default. Empty keeps every action dry-run, exactly as before. It accepts `BLOCK_DEPLOYMENT`, `ROLLBACK`, and `RETRAIN`; anything else stops the API at startup.

When it names actions, the API wraps a real `ActionExecutor` in `GuardedExecutor` with those actions allowed, so every safeguard applies, approval included. Each acts through the [Kubernetes adapter](#kubernetes-adapter): `BLOCK_DEPLOYMENT` pauses the API's own Deployment, `ROLLBACK` restores its previous revision, and `RETRAIN` starts a [retraining Job](#retraining-job), which needs the `retrain-job` component as well. A `RETRAIN` that is not allowed is suppressed with `not_allowed`. The API never moves the MLflow `production` alias. Real actions need the pod's service account, so the API exits at startup outside a pod or without the `deployment-adapter` component.

To enable rollbacks on a cluster, add the component to your overlay and set the setting, either in the overlay or on a running cluster (a later `kubectl apply -k` resets a value set this way):

```bash
kubectl -n ml-sentinel patch configmap ml-sentinel-config \
  --patch '{"data": {"ALLOWED_REAL_ACTIONS": "ROLLBACK"}}'
kubectl -n ml-sentinel rollout restart deployment/ml-sentinel-api
```

Approve requests through the API after creating the `ml-sentinel-approval` Secret, which the Deployment reads as `APPROVAL_TOKEN` (without it, the endpoints stay disabled):

```bash
kubectl -n ml-sentinel create secret generic ml-sentinel-approval \
  --from-literal=token="$(openssl rand -hex 24)"
kubectl -n ml-sentinel rollout restart deployment/ml-sentinel-api
```

Or from inside the pod, where `logs/` is the API's volume:

```bash
kubectl -n ml-sentinel exec deploy/ml-sentinel-api -- \
  python -m ml_sentinel.control.approvals approve <id> --by <name>
```

A rollback restores the previous pod template, so the pod restarts, and settings set in the template's `env` revert with it; ConfigMap values do not. Rolling back to a revision from before the component was added also removes the service account, so later real actions fail until it is restored. Safeguard state, approvals, and the audit log live on the volume, so cooldowns survive the restart. A paused Deployment cannot be rolled back until a person resumes it; the attempt is recorded as `FAILED`.

#### Retraining Job

An approved `RETRAIN` starts a Kubernetes Job and is audited with the status `STARTED`; the API pods never train. The Job copies the API's pod template, so it runs the same image with the same settings, reference data, and database, but it gets its own labels (the API Services never send it traffic), no probes or ports, and no Kubernetes API token. It is not retried if it fails (`backoffLimit: 0`), it is stopped after 30 minutes, and Kubernetes deletes it a day after it finishes. While one is still running, another is not started; the attempt is recorded as `FAILED`. The 24-hour retrain cooldown applies as for any real action.

The Job runs `python -m ml_sentinel.models.retrain_candidate`, which you can also run by hand against any registry:

1. It takes the 1,000 most recent predictions that received a label, and needs at least 150 of them (`--min-labeled`), with both classes present. These reflect the data the API serves now.
2. It holds out 20% of those recent rows, trains on the reference data plus the rest, and scores the new model and the `production` model on the held-out recent rows, which neither was trained on. With 150 labeled rows that is 30, the minimum the shadow canary also needs. Scoring on reference rows instead would judge a model retrained after drift mostly on the old distribution.
3. A model that scores at least as well gets the `candidate` alias and the tag `ml_sentinel.retrain_job=accepted`. The [shadow canary](#drift-monitoring-api) then compares it with production on live traffic, and a person decides whether to promote it.
4. A model that scores worse gets no alias and the tag `ml_sentinel.retrain_job=rejected`, and model rollback skips it.

It never changes the `production` alias, and checks at the end that it did not change. It refuses to run without a production model, with too few labeled predictions, or when the `candidate` alias points to a version that retraining did not register, such as a [canary demo](#canary-demo) model or one a person assigned. It prints one JSON line with the decision and both scores, and exits with code 1 when it refuses.

To enable it on a cluster, add both components to your overlay and allow the action:

```yaml
components:
  - ../components/deployment-adapter
  - ../components/retrain-job
```

```bash
kubectl -n ml-sentinel patch configmap ml-sentinel-config \
  --patch '{"data": {"ALLOWED_REAL_ACTIONS": "RETRAIN"}}'
kubectl -n ml-sentinel rollout restart deployment/ml-sentinel-api
kubectl -n ml-sentinel get jobs -l app.kubernetes.io/name=ml-sentinel-retrain
kubectl -n ml-sentinel logs job/<name> | tail -1
```

The `retrain-job` component grants `create` and `list` on Jobs in the namespace. Creating Jobs lets the API run any pod there, which is why it is a separate component; the Jobs the API itself creates have no Kubernetes API access.

On kind, with both API replicas sharing Postgres and `ALLOWED_REAL_ACTIONS=RETRAIN`, 600 labeled drifted requests made the scheduled check ask for retraining. Before approval, no Job existed. After approval through `/approvals`, the next check started the Job 8 seconds later, and it finished in 10 seconds. It trained on 5,600 rows, scored 0.5995 against production's 0.6006, and rejected its model: version 2 got the `rejected` tag and no alias, and `production` stayed at version 1. The policy kept asking for retraining, and the cooldown held it: no second Job started.

That run used the earlier rule, which scored both models on a held-out 20% of all training data, mostly reference rows. Repeating it locally with the same reference data and 600 drifted rows, the new rule scored the retrained model 0.6043 against production's 0.5943 on 120 held-out recent rows and made it the candidate, where the earlier rule gave 0.5988 against 0.6006 on 1,120 rows and rejected it. The margin is small and 120 rows is a modest sample, which is why a candidate still passes the shadow canary on live traffic and a person's decision before promotion.

#### Approving a Real Action

When an action passes the first four checks, the guard creates an approval request in `logs/approvals.json` (in Postgres with `DATABASE_URL`) and suppresses the action with `pending_approval`; the audit event's `approval_id` names the request. Review and decide with:

```bash
python -m ml_sentinel.control.approvals list
python -m ml_sentinel.control.approvals approve <id> --by <name>
python -m ml_sentinel.control.approvals reject <id> --by <name>
```

Or decide through the API. The `/approvals` endpoints are disabled unless `APPROVAL_TOKEN` is set to a secret of at least 16 characters, and every request must send it as a bearer token:

```bash
export APPROVAL_TOKEN="$(openssl rand -hex 24)"   # set before starting the API
curl -H "Authorization: Bearer $APPROVAL_TOKEN" http://localhost:8000/approvals
curl -X POST -H "Authorization: Bearer $APPROVAL_TOKEN" -H 'Content-Type: application/json' \
  -d '{"by": "<name>"}' http://localhost:8000/approvals/<id>/approve
```

`/approvals/<id>/reject` works the same way. Without the token configured the endpoints answer `403`, and with a missing or wrong token `401`; deciding an unknown request answers `404` and one that is no longer pending `409`. The token proves only that the caller holds it: `by` is recorded as sent, so give the token only to people allowed to approve real actions. The API and the command line share the same requests file, and the API logs each decision.

The API exports `ml_sentinel_pending_approvals` per action, and the `MLActionAwaitingApproval` alert fires after a request has waited a minute, so the people who approve hear about it through [Alertmanager](#alert-notifications).

Approving runs nothing by itself: the action runs at the next decision that asks for it, uses the approval once, and records its `approval_id` in the audit event. Repeated decisions reuse the open request instead of creating new ones. Requests expire 24 hours after they are made, approved or not, so a stale approval cannot run later. A rejection holds until the request expires; after that, a new request can be made. An approval for one action never runs another.

## Local Monitoring Dashboard

In one terminal, run the API locally on port 8000:

```bash
PYTHONPATH=src uvicorn ml_sentinel.serving.app:app --host 0.0.0.0 --port 8000
```

In a second terminal, start the provisioned Prometheus, Alertmanager, and Grafana services and request a monitoring update:

```bash
docker compose up -d prometheus alertmanager grafana
curl http://localhost:8000/monitoring/drift
```

Open Grafana at `http://localhost:3000` and select the **ML Sentinel Reliability** dashboard. Compose pins Prometheus 3.15.0, Alertmanager 0.35.1, and Grafana 13.2.2, the same versions the Kubernetes manifests use. Prometheus scrapes the local API at `http://host.docker.internal:8000/metrics`; dashboard monitoring values update after each scheduled evaluation and whenever `/monitoring/drift` is requested. The dashboard includes per-feature drift scores/status and prediction-distribution drift scores/status, the served model's age, the shadow canary's accuracy comparison and decision, the canary traffic split's status (off, serving the candidate, or paused because the candidate is blocked) and configured share, predictions served per model version, and canary fallbacks. Prometheus evaluates the local alerts below. Each alert requires a monitoring evaluation within the listed number of seconds, so alerts clear if monitoring stops. Alerts never trigger model actions; Prometheus sends them to [Alertmanager](#alert-notifications), which shows them without notifying anyone until you add a channel.

| Alert | Fires when | For | Evaluated within |
|---|---|---|---|
| `MLDataDriftDetected` | Aggregate feature drift is detected | 1m | 300 s |
| `MLPredictionDriftDetected` | Prediction drift is detected | 1m | 300 s |
| `MLHighPredictionLatency` | P95 latency is above 500 ms | 1m | 300 s |
| `MLModelHealthDegraded` | The model health score is below 0.6 | 5m | 300 s |
| `MLModelQualityBelowThreshold` | Labeled-prediction quality is below 0.6 | 5m | 600 s |
| `MLModelStale` | The served model is older than 30 days | 5m | 600 s |
| `MLShadowCandidateBlocked` | The shadow canary would block the candidate | 5m | 600 s |
| `MLCanaryFallback` | A request routed to the candidate failed and production served it, within the last 5 minutes | 1m | 600 s |
| `MLActionAwaitingApproval` | A real action is waiting for a person to [approve or reject](#approving-a-real-action) it | 1m | 600 s |

### Alert Notifications

Prometheus sends firing and resolved alerts to Alertmanager (`http://localhost:9093` with Compose, `svc/alertmanager` in the cluster), which groups them by alert and action. `monitoring/alertmanager/alertmanager.yml` routes everything to a receiver with no channels, so alerts appear in the Alertmanager UI and nothing leaves the machine. To notify a channel, add a Slack or webhook receiver as the comments in that file show, keep its URL in a file outside version control (`api_url_file` or `url_file`), and point the route at it. In the cluster, edit the copy in `deploy/kubernetes/local/monitoring/files` too, and mount the URL from a Secret under `/etc/alertmanager/secrets`.

Each prediction stores its local request latency. `/monitoring/drift` reports average and P95 latency and uses P95 as the serving-latency signal; the existing 500 ms policy threshold may recommend rollback locally, though the control executor remains dry-run unless `ALLOWED_REAL_ACTIONS` includes `ROLLBACK`.

Evaluated monitoring snapshots include a model health score from 0 to 1. The score combines labeled quality (40%), feature drift (20%), prediction drift (15%), and P95 latency (25%). Insufficient observations return no health score; the score is also exported as a Prometheus gauge and does not execute policy actions.

Controller audit events record the health score used for each reliability decision, including `null` when it is unavailable. They include a policy reason code that explains which threshold or signal selected the action. A `trigger` field records what started the evaluation: `scheduled` for background evaluations, `request` for `/monitoring/drift` requests, and `null` for direct controller calls such as chaos runs. Events also preserve whether prediction drift was detected separately from feature drift, plus its score and threshold. Feature-drift entries include the aggregate drift share and thresholds, as well as each feature's score and detection status. Quality entries include the correct and incorrect labeled prediction counts with the observed value and policy threshold; latency entries include both the observed value and its threshold. Model age and its configured maximum are recorded when supplied.

Without a deployment platform, a real `BLOCK_DEPLOYMENT` returns a local `BLOCKED` result and contacts no external system. With the [Kubernetes adapter](#kubernetes-adapter), it pauses the API Deployment.
