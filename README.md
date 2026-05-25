# Demand Forecasting

This project analyzes Walmart retail sales data and builds forecasting models to predict future demand using historical trends and engineered features.

## Project Objective

The objective is to understand how machine learning models learn from time-based retail data. The project starts with trend analysis and moving averages, then builds forecasting features, trains baseline and time-series models, evaluates prediction quality, and visualizes actual sales against predicted sales.

## Repo Structure

```text
demand-forecasting/
├── data/
├── notebooks/
├── src/
├── images/
├── app.py
├── requirements.txt
└── README.md
```

## Dataset Info

Dataset: Walmart Store Sales Forecasting dataset from Kaggle.

Main local file used by the app:

```text
data/sales.csv
```

The source dataset uses these columns:

```text
Date
Weekly_Sales
IsHoliday
```

The script renames the first two into simpler project names:

```text
Date -> Order Date
Weekly_Sales -> Sales
```

CSV files are ignored by Git so the repository stays lightweight.

## Current Progress

- [x] Data preprocessing
- [x] Trend analysis
- [x] Moving averages
- [x] Feature engineering
- [x] Baseline forecasting model
- [x] MAE, RMSE, and MAPE evaluation
- [x] Actual vs predicted visualization
- [x] Prophet forecasting model
- [x] Model comparison

## Feature Engineering

The model cannot understand dates directly the way humans do, so the script converts time into numeric features:

- `month`: captures seasonal monthly behavior
- `quarter`: captures broader seasonal periods
- `day_of_week`: captures weekly timing
- `is_weekend`: marks weekend dates
- `IsHoliday`: captures holiday impact
- `lag_1`: previous sales value
- `lag_4`: sales from four periods earlier
- `rolling_avg_4`: recent smoothed demand
- `rolling_avg_7`: longer smoothed demand

These features help answer the core question:

```text
How do ML models understand time?
```

## Forecasting Models Used

- Linear Regression
- Prophet

Linear Regression is the baseline model. It learns from engineered features such as lag values, rolling averages, month, and holiday flags.

Prophet is a time-series forecasting model. It is designed to model trend, seasonality, and holiday-aware demand changes.

## Time-Series Splitting

Forecasting should respect time. The project trains on older dates and tests on newer dates.

Random train/test splitting is avoided because it can leak future information into the training data.

## Performance Metrics

| Model | MAE | RMSE | MAPE |
| --- | ---: | ---: | ---: |
| Linear Regression | 1,595,544.62 | 1,960,724.85 | 3.46% |
| Prophet | 1,065,071.74 | 1,403,210.14 | 2.26% |

Metric meaning:

- `MAE`: average prediction error
- `RMSE`: penalizes large errors more heavily
- `MAPE`: percentage error, easier to interpret across business scales

In simple terms, these metrics answer:

```text
Is my model actually good?
```

## Visualizations

Trend graph:

![Trend Graph](images/trend_graph.png)

Moving average graph:

![Moving Average Graph](images/moving_average_graph.png)

Prediction graph:

![Prediction Graph](images/prediction_graph.png)

## Key Learnings

- Holiday periods create major sales changes.
- Rolling averages smooth noisy retail demand.
- Lag features help models use recent sales history.
- Forecasting must train on the past and test on the future.
- Prophet captures seasonality better than the baseline regression model in this run.

## Future Improvements

- Add XGBoost or LightGBM forecasting.
- Add advanced features such as rolling standard deviation and holiday proximity.
- Add feature importance analysis.
- Add hyperparameter tuning.
- Forecast at store or department level.
- Add an architecture diagram for the full ML pipeline.

## How To Run

Install requirements:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the project:

```powershell
.venv\Scripts\python.exe app.py
```
