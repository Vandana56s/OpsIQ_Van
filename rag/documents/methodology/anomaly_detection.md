# OpsIQ Anomaly Detection Methodology

## Objective

Anomaly detection identifies unusual changes in
historical business metrics.

Monitored metrics include total orders, GMV,
cancellation rate and average order value.

## Statistical Detection

The primary detection method compares daily metrics
against historical observations from the same weekday.

The baseline uses up to eight previous weeks.

At least four historical observations are required.

## Z-Score

Z-score measures the difference between an observed
value and its historical mean relative to the
historical standard deviation.

Z = (Actual - Historical Mean) / Historical Standard Deviation

A zero historical standard deviation prevents
standard z-score calculation.

## Severity Levels

Absolute z-scores of at least 3 are medium severity.

Absolute z-scores of at least 4 are high severity.

Absolute z-scores of at least 5 are critical severity.

## Cancellation Rate Reliability

Daily cancellation rates require at least 50 orders
for statistical anomaly scoring.

Small denominators can produce misleading rate changes.

## Isolation Forest

Isolation Forest provides a secondary multivariate
anomaly detection method.

The model uses historical standardized business
metric deviations.

Statistical detection remains the primary method,
while Isolation Forest provides corroborating evidence.

## Interpretation

An anomaly identifies unusual behavior.

An anomaly does not independently establish a business
problem, its cause or the required corrective action.
