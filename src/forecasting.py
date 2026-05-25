from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from prophet import Prophet
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    root_mean_squared_error,
)


DATA_PATH = Path("data/sales.csv")
IMAGE_DIR = Path("images")
TEST_RATIO = 0.2


def load_sales_data(path=DATA_PATH):
    df = pd.read_csv(path)

    if "Order Date" not in df.columns and "Date" in df.columns:
        df = df.rename(columns={"Date": "Order Date"})

    if "Sales" not in df.columns and "Weekly_Sales" in df.columns:
        df = df.rename(columns={"Weekly_Sales": "Sales"})

    df["Order Date"] = pd.to_datetime(df["Order Date"])
    df = df.sort_values("Order Date")

    grouped_columns = {"Sales": "sum"}
    if "IsHoliday" in df.columns:
        grouped_columns["IsHoliday"] = "max"

    daily_sales = (
        df.groupby("Order Date")
        .agg(grouped_columns)
        .reset_index()
    )

    if "IsHoliday" not in daily_sales.columns:
        daily_sales["IsHoliday"] = False

    daily_sales["IsHoliday"] = daily_sales["IsHoliday"].astype(int)
    return df, daily_sales


def add_forecasting_features(daily_sales):
    featured = daily_sales.copy()

    featured["day_of_week"] = featured["Order Date"].dt.dayofweek
    featured["month"] = featured["Order Date"].dt.month
    featured["quarter"] = featured["Order Date"].dt.quarter
    featured["is_weekend"] = featured["day_of_week"].isin([5, 6]).astype(int)

    featured["lag_1"] = featured["Sales"].shift(1)
    featured["lag_4"] = featured["Sales"].shift(4)
    featured["rolling_avg_4"] = featured["Sales"].rolling(window=4).mean()
    featured["rolling_avg_7"] = featured["Sales"].rolling(window=7).mean()

    return featured.dropna().reset_index(drop=True)


def split_time_series(model_data):
    test_size = max(12, int(len(model_data) * TEST_RATIO))
    train_data = model_data.iloc[:-test_size].copy()
    test_data = model_data.iloc[-test_size:].copy()
    return train_data, test_data


def evaluate_predictions(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": root_mean_squared_error(actual, predicted),
        "MAPE": mean_absolute_percentage_error(actual, predicted) * 100,
    }


def train_linear_regression(train_data, test_data, feature_columns):
    model = LinearRegression()
    model.fit(train_data[feature_columns], train_data["Sales"])

    predictions = model.predict(test_data[feature_columns])
    metrics = evaluate_predictions(test_data["Sales"], predictions)
    return predictions, metrics


def train_prophet(train_data, test_data):
    prophet_train = train_data.rename(
        columns={"Order Date": "ds", "Sales": "y"}
    )[["ds", "y", "IsHoliday"]]

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
    )
    model.add_regressor("IsHoliday")
    model.fit(prophet_train)

    future = test_data.rename(columns={"Order Date": "ds"})[
        ["ds", "IsHoliday"]
    ]
    forecast = model.predict(future)

    predictions = forecast["yhat"].to_numpy()
    metrics = evaluate_predictions(test_data["Sales"], predictions)
    return predictions, metrics


def plot_sales_trend(daily_sales):
    plt.figure(figsize=(12, 6))
    plt.plot(daily_sales["Order Date"], daily_sales["Sales"])
    plt.title("Sales Trend")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(IMAGE_DIR / "trend_graph.png", dpi=150)
    plt.show()


def plot_moving_average(daily_sales):
    plot_data = daily_sales.copy()
    plot_data["rolling_avg_7"] = plot_data["Sales"].rolling(window=7).mean()

    plt.figure(figsize=(12, 6))
    plt.plot(
        plot_data["Order Date"],
        plot_data["Sales"],
        label="Original Sales",
    )
    plt.plot(
        plot_data["Order Date"],
        plot_data["rolling_avg_7"],
        label="7 Period Moving Average",
    )
    plt.title("Sales vs Moving Average")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(IMAGE_DIR / "moving_average_graph.png", dpi=150)
    plt.show()


def plot_predictions(test_data):
    plt.figure(figsize=(12, 6))
    plt.plot(
        test_data["Order Date"],
        test_data["Sales"],
        label="Actual Sales",
    )
    plt.plot(
        test_data["Order Date"],
        test_data["Linear Regression Prediction"],
        label="Linear Regression",
    )
    plt.plot(
        test_data["Order Date"],
        test_data["Prophet Prediction"],
        label="Prophet",
    )
    plt.title("Actual vs Predicted Sales")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(IMAGE_DIR / "prediction_graph.png", dpi=150)
    plt.show()


def print_metrics(metrics_by_model):
    print("\nModel performance:")
    print("Model\t\t\tMAE\t\tRMSE\t\tMAPE")
    for model_name, metrics in metrics_by_model.items():
        print(
            f"{model_name:24}"
            f"{metrics['MAE']:,.2f}\t"
            f"{metrics['RMSE']:,.2f}\t"
            f"{metrics['MAPE']:.2f}%"
        )


def main():
    IMAGE_DIR.mkdir(exist_ok=True)

    raw_data, daily_sales = load_sales_data()
    model_data = add_forecasting_features(daily_sales)
    train_data, test_data = split_time_series(model_data)

    feature_columns = [
        "month",
        "quarter",
        "day_of_week",
        "is_weekend",
        "IsHoliday",
        "lag_1",
        "lag_4",
        "rolling_avg_4",
        "rolling_avg_7",
    ]

    print("\nRaw data:")
    print(raw_data.head())

    print("\nSales grouped by date:")
    print(daily_sales.head())

    print("\nFeature engineered data:")
    print(
        model_data[
            [
                "Order Date",
                "Sales",
                "month",
                "IsHoliday",
                "lag_1",
                "lag_4",
                "rolling_avg_4",
                "rolling_avg_7",
            ]
        ].head()
    )

    plot_sales_trend(daily_sales)
    plot_moving_average(daily_sales)

    linear_predictions, linear_metrics = train_linear_regression(
        train_data,
        test_data,
        feature_columns,
    )
    prophet_predictions, prophet_metrics = train_prophet(train_data, test_data)

    test_data["Linear Regression Prediction"] = linear_predictions
    test_data["Prophet Prediction"] = prophet_predictions

    metrics_by_model = {
        "Linear Regression": linear_metrics,
        "Prophet": prophet_metrics,
    }

    print_metrics(metrics_by_model)

    print("\nActual vs predicted sample:")
    print(
        test_data[
            [
                "Order Date",
                "Sales",
                "Linear Regression Prediction",
                "Prophet Prediction",
            ]
        ].head()
    )

    plot_predictions(test_data)
