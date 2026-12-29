"""Keep alert rules and dashboard thresholds aligned with policy defaults."""

import json
import re
from pathlib import Path

import pytest
import yaml

from ml_sentinel.drift.detector import (
    DRIFT_SHARE_THRESHOLD,
    PREDICTION_DRIFT_THRESHOLD,
)
from ml_sentinel.policy.engine import ReliabilitySignals

MONITORING_DIR = Path(__file__).resolve().parents[1] / "monitoring"
ALERT_RULES_PATH = MONITORING_DIR / "prometheus" / "rules" / "ml-sentinel-alerts.yml"
DASHBOARD_PATH = (
    MONITORING_DIR / "grafana" / "dashboards" / "ml-sentinel-reliability.json"
)

POLICY_DEFAULTS = ReliabilitySignals()


def alert_threshold(alert_name, metric, operator):
    groups = yaml.safe_load(ALERT_RULES_PATH.read_text())["groups"]
    rules = {
        rule["alert"]: rule["expr"]
        for group in groups
        for rule in group["rules"]
    }
    match = re.search(
        rf"\b{re.escape(metric)}\s*{re.escape(operator)}\s*([0-9.]+)",
        rules[alert_name],
    )
    assert match, f"{alert_name} has no '{metric} {operator} N' condition"
    return float(match.group(1))


# Gauge panels show the pod that evaluated most recently, so with several
# replicas they read the one running the schedule.
FRESHEST_POD = (
    "on(instance) (ml_sentinel_monitoring_last_evaluation_timestamp_seconds"
    " == scalar(max(ml_sentinel_monitoring_last_evaluation_timestamp_seconds)))"
)


def plots(expression, metric):
    """Whether a dashboard query plots ``metric`` from the freshest pod."""

    return expression.startswith("max") and f"(({metric}) and {FRESHEST_POD})" in (
        expression
    )


def dashboard_threshold(metric):
    panels = json.loads(DASHBOARD_PATH.read_text())["panels"]
    matching = [
        panel
        for panel in panels
        if any(plots(target.get("expr", ""), metric) for target in panel.get("targets", []))
    ]
    assert len(matching) == 1, f"expected one panel plotting {metric}"
    steps = matching[0]["fieldConfig"]["defaults"]["thresholds"]["steps"]
    values = [step["value"] for step in steps if step["value"] is not None]
    assert len(values) == 1, f"expected one threshold step for {metric}"
    return float(values[0])


@pytest.mark.parametrize(
    ("alert_name", "metric", "operator", "policy_value"),
    [
        (
            "MLHighPredictionLatency",
            "ml_sentinel_monitoring_p95_latency_ms",
            ">",
            POLICY_DEFAULTS.latency_threshold_ms,
        ),
        (
            "MLModelQualityBelowThreshold",
            "ml_sentinel_model_quality",
            "<",
            POLICY_DEFAULTS.quality_threshold,
        ),
        (
            "MLModelStale",
            "ml_sentinel_model_age_days",
            ">",
            POLICY_DEFAULTS.max_model_age_days,
        ),
    ],
)
def test_alert_thresholds_match_policy_defaults(
    alert_name,
    metric,
    operator,
    policy_value,
):
    assert alert_threshold(alert_name, metric, operator) == policy_value


@pytest.mark.parametrize(
    ("metric", "policy_value"),
    [
        (
            "ml_sentinel_monitoring_drift_share",
            POLICY_DEFAULTS.drift_share_threshold,
        ),
        ("ml_sentinel_model_quality", POLICY_DEFAULTS.quality_threshold),
        ("ml_sentinel_prediction_drift_score", PREDICTION_DRIFT_THRESHOLD),
        ("ml_sentinel_model_age_days", POLICY_DEFAULTS.max_model_age_days),
    ],
)
def test_dashboard_thresholds_match_policy_defaults(metric, policy_value):
    assert dashboard_threshold(metric) == policy_value


def test_latency_dashboard_threshold_matches_policy_default():
    # The latency panel plots average and P95 latency together.
    panels = json.loads(DASHBOARD_PATH.read_text())["panels"]
    panel = next(
        panel
        for panel in panels
        if any(
            plots(target.get("expr", ""), "ml_sentinel_monitoring_p95_latency_ms")
            for target in panel.get("targets", [])
        )
    )
    steps = panel["fieldConfig"]["defaults"]["thresholds"]["steps"]
    values = [step["value"] for step in steps if step["value"] is not None]

    assert values == [POLICY_DEFAULTS.latency_threshold_ms]


def test_drift_share_policy_default_matches_detector():
    assert POLICY_DEFAULTS.drift_share_threshold == DRIFT_SHARE_THRESHOLD


def readme_alert_table():
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    return re.findall(
        r"^\| `(ML[A-Za-z]+)` \| [^|]+ \| (\w+) \| (\d+) s \|$",
        readme,
        flags=re.MULTILINE,
    )


def test_readme_alert_table_matches_alert_rules():
    groups = yaml.safe_load(ALERT_RULES_PATH.read_text())["groups"]
    rules = []
    for group in groups:
        for rule in group["rules"]:
            freshness = re.search(
                r"ml_sentinel_monitoring_last_evaluation_timestamp_seconds"
                r"\)?\s*<\s*(\d+)",
                rule["expr"],
            )
            assert freshness, f"{rule['alert']} has no freshness condition"
            rules.append((rule["alert"], rule["for"], freshness.group(1)))

    assert readme_alert_table() == rules


def test_dashboard_shows_canary_traffic_metrics():
    expressions = " ".join(
        target.get("expr", "")
        for panel in json.loads(DASHBOARD_PATH.read_text())["panels"]
        for target in panel.get("targets", [])
    )

    for metric in (
        "ml_sentinel_canary_traffic_active",
        "ml_sentinel_canary_traffic_percent",
        "ml_sentinel_canary_fallback_total",
        "ml_sentinel_predictions_total",
    ):
        assert metric in expressions, f"{metric} is not on the dashboard"


def test_dashboard_panels_have_unique_ids_and_do_not_overlap():
    panels = json.loads(DASHBOARD_PATH.read_text())["panels"]
    ids = [panel["id"] for panel in panels]
    assert len(ids) == len(set(ids))

    cells = set()
    for panel in panels:
        grid = panel["gridPos"]
        for x in range(grid["x"], grid["x"] + grid["w"]):
            for y in range(grid["y"], grid["y"] + grid["h"]):
                assert (x, y) not in cells, f"panel {panel['id']} overlaps"
                cells.add((x, y))


def test_dashboard_reads_gauges_from_the_freshest_pod_and_sums_counters():
    """With several API replicas, gauges come from the pod that evaluated
    most recently and counters are summed, so each panel shows one series."""

    for panel in json.loads(DASHBOARD_PATH.read_text())["panels"]:
        for target in panel.get("targets", []):
            expression = target.get("expr", "")
            if "_total" in expression:
                assert expression.startswith("sum"), panel["title"]
            else:
                assert expression.startswith("max") and FRESHEST_POD in expression, (
                    panel["title"]
                )
