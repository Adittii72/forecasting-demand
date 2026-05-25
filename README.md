# Demand Forecasting

This project builds a beginner-friendly demand forecasting workflow using the Walmart Store Sales dataset.

## Project Objective

The goal is to understand how machine learning models can use past sales patterns to predict future sales. The project starts with basic time-series plotting, then adds feature engineering, trains a simple model, evaluates the result, and plots actual sales against predicted sales.

## Dataset Info

Dataset: Walmart Store Sales Forecasting dataset from Kaggle.

Main file used by the app:

```text
data/sales.csv
```

The dataset contains store, department, date, weekly sales, and holiday information. In the script, the columns are renamed so the workflow can use simple names:

```text
Date -> Order Date
Weekly_Sales -> Sales
```

## Features Created

The raw data starts with dates and sales. The script then creates features that help a machine learning model understand time:

- `month`: captures seasonal monthly patterns
- `day_of_week`: helps represent weekly timing
- `is_weekend`: marks weekend dates
- `lag_1`: previous period sales
- `lag_7`: sales from 7 periods earlier
- `rolling_avg_7`: smoothed 7-period average

These features help the model see trend, seasonality, and recent sales behavior.

## Model

The model used is a simple `RandomForestRegressor` from scikit-learn.

The data is split by time:

- Older dates are used for training
- Latest dates are used for testing

This matches real forecasting, where we train on the past and test on the future.

## Evaluation

The script prints:

- `MAE`: average prediction error
- `RMSE`: larger errors get penalized more

In simple terms, both metrics answer:

```text
How wrong is my model?
```

## Graphs

Daily sales trend:

![Daily Sales Trend](outputs/daily_sales_trend.png)

Sales vs moving average:

![Sales Moving Average](outputs/sales_moving_average.png)

Actual vs predicted sales:

![Actual vs Predicted Sales](outputs/actual_vs_predicted.png)

## Findings

- Sales have visible spikes and dips over time.
- Moving averages make the trend easier to understand.
- Lag and rolling-average features help convert time-series data into machine-learning-ready rows.
- The model can follow some overall movement, but it may miss sudden unusual spikes.

## Future Improvements

- Add holiday information as a stronger model feature.
- Forecast at store or department level instead of only total sales.
- Try Prophet or other time-series models.
- Tune model parameters.
- Add more plots and notebook-based analysis.

## How To Run

Install requirements:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the project:

```powershell
.venv\Scripts\python.exe app.py
```
