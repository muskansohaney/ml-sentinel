from prometheus_client import Counter, Gauge, Histogram


PREDICTION_COUNT = Counter(
    "ml_sentinel_predictions_total",
    "Total number of predictions served.",
    ["model_name", "model_version", "prediction"],
)


PREDICTION_LATENCY = Histogram(
    "ml_sentinel_prediction_latency_seconds",
    "Prediction request latency in seconds.",
    ["model_name", "model_version"],
)


PREDICTION_ERRORS = Counter(
    "ml_sentinel_prediction_errors_total",
    "Total number of prediction errors.",
    ["model_name", "model_version"],
)


QUALITY_COUNT = Counter(
    "ml_sentinel_prediction_quality_total",
    "Total number of correct and incorrect predictions.",
    ["model_name", "model_version", "result"],
)


# ------------------------------------------------------------------
# Reliability metrics
# ------------------------------------------------------------------

DRIFT_DETECTED = Gauge(
    "ml_sentinel_drift_detected",
    "Whether production data drift is currently detected.",
)


DRIFTED_FEATURE_COUNT = Gauge(
    "ml_sentinel_drifted_feature_count",
    "Number of production features currently detected as drifted.",
)

FEATURE_DRIFT_SCORE = Gauge(
    "ml_sentinel_feature_drift_score",
    "Evidently drift score for a production feature.",
    ["feature"],
)

FEATURE_DRIFT_DETECTED = Gauge(
    "ml_sentinel_feature_drift_detected",
    "Whether a production feature is currently detected as drifted.",
    ["feature"],
)

PREDICTION_DRIFT_SCORE = Gauge(
    "ml_sentinel_prediction_drift_score",
    "Evidently drift score for the prediction distribution.",
)

PREDICTION_DRIFT_DETECTED = Gauge(
    "ml_sentinel_prediction_drift_detected",
    "Whether the production prediction distribution is drifted.",
)

MONITORING_OBSERVATION_COUNT = Gauge(
    "ml_sentinel_monitoring_observation_count",
    "Recent production observations considered by drift monitoring.",
)

MONITORING_QUALITY_OBSERVATION_COUNT = Gauge(
    "ml_sentinel_monitoring_quality_observation_count",
    "Recent labeled predictions for the currently served model.",
)

MONITORING_DRIFT_SHARE = Gauge(
    "ml_sentinel_monitoring_drift_share",
    "Share of monitored production features detected as drifted.",
)

MONITORING_SCHEDULER_LEADER = Gauge(
    "ml_sentinel_monitoring_scheduler_leader",
    "1 when this process runs the scheduled monitoring evaluation.",
)

MONITORING_EVALUATED = Gauge(
    "ml_sentinel_monitoring_evaluated",
    "Whether enough production observations were available for evaluation.",
)

MONITORING_EVALUATION_TIMESTAMP = Gauge(
    "ml_sentinel_monitoring_last_evaluation_timestamp_seconds",
    "Unix timestamp of the most recent drift monitoring request.",
)

MONITORING_AVERAGE_LATENCY_MS = Gauge(
    "ml_sentinel_monitoring_average_latency_ms",
    "Average latency of recent predictions for the current model.",
)

MONITORING_P95_LATENCY_MS = Gauge(
    "ml_sentinel_monitoring_p95_latency_ms",
    "P95 latency of recent predictions for the current model.",
)

MODEL_HEALTH_SCORE = Gauge(
    "ml_sentinel_model_health_score",
    "Derived 0-1 local model health score.",
)


MODEL_AGE_DAYS = Gauge(
    "ml_sentinel_model_age_days",
    "Days since the served model version was registered.",
)


SHADOW_CANARY_ACTIVE = Gauge(
    "ml_sentinel_shadow_canary_active",
    "Whether a candidate model is being shadow scored.",
)

SHADOW_CANARY_LABELED_COUNT = Gauge(
    "ml_sentinel_shadow_canary_labeled_count",
    "Recent labeled requests scored by both production and candidate.",
)

SHADOW_CANARY_ACCURACY = Gauge(
    "ml_sentinel_shadow_canary_accuracy",
    "Accuracy on the shadow canary's shared labeled requests.",
    ["model"],
)

SHADOW_CANARY_BLOCKED = Gauge(
    "ml_sentinel_shadow_canary_blocked",
    "1 when the shadow canary would block the candidate, 0 when it would "
    "promote it, and NaN without a decision.",
)

CANARY_TRAFFIC_PERCENT = Gauge(
    "ml_sentinel_canary_traffic_percent",
    "Configured percentage of predictions the candidate model serves.",
)

CANARY_TRAFFIC_ACTIVE = Gauge(
    "ml_sentinel_canary_traffic_active",
    "1 when the candidate model is currently serving a share of predictions.",
)

CANARY_FALLBACK_COUNT = Counter(
    "ml_sentinel_canary_fallback_total",
    "Predictions routed to the candidate that production served after the "
    "candidate failed.",
)


MODEL_QUALITY = Gauge(
    "ml_sentinel_model_quality",
    "Current observed model quality.",
)


MODEL_LATENCY_MS = Gauge(
    "ml_sentinel_model_latency_ms",
    "Current observed model latency in milliseconds.",
)


RELIABILITY_ACTION = Gauge(
    "ml_sentinel_reliability_action",
    "Last reliability policy action taken.",
    ["action"],
)


PENDING_APPROVALS = Gauge(
    "ml_sentinel_pending_approvals",
    "Real actions waiting for a person to approve or reject them.",
    ["action"],
)
