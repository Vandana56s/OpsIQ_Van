# OpsIQ Demand Forecasting Methodology

## Forecasting Objective

The forecasting engine predicts daily order demand
using historical Olist transaction data.

The prediction target is total daily orders.

## Historical Training Window

The selected modeling window begins on February 1, 2017
and ends on August 21, 2018.

The window contains 567 daily observations.

The forecast horizon is between one and 30 days.

## Feature Engineering

The model uses historical demand lags, rolling means,
rolling standard deviations, calendar variables,
cyclical date features and Brazilian holiday indicators.

Historical features are shifted to prevent future
target information from entering the feature matrix.

## Baseline Models

Baseline forecasting methods include naive forecasting,
seasonal naive forecasting and moving averages.

Baseline models provide reference performance against
which more complex machine learning models are evaluated.

## Machine Learning Models

Candidate models include Ridge Regression,
Random Forest and XGBoost.

Hyperparameters are evaluated using expanding-window
time-series validation.

## Selected Hybrid Model

The selected hybrid model combines a two-week seasonal
average forecast with an XGBoost forecast.

Each component receives a weight of 0.5.

## Recursive Forecasting

Future demand predictions are generated sequentially.

Predicted demand is used to construct lagged features
when actual future observations are unavailable.

## Evaluation

The forecasting engine uses MAE, RMSE, MAPE,
WAPE and forecast bias.

The selected hybrid performed worse than seasonal
naive forecasting on the final retrospective holdout.

The hybrid model should not be described as consistently
superior to the seasonal naive baseline.

## Forecast Limitations

Forecasts are estimates rather than confirmed actuals.

Recursive forecasting can accumulate prediction errors.

The historical demonstration does not provide
current demand forecasts for a live business.

Prediction intervals require further calibration.
