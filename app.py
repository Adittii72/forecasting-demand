import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


DATA_PATH = "data/sales.csv"
OUTPUT_DIR = "outputs"

# Load dataset
df = pd.read_csv(DATA_PATH)

# Support the Walmart Store Sales Kaggle CSV column names too.
if "Order Date" not in df.columns and "Date" in df.columns:
    df = df.rename(columns={"Date": "Order Date"})

if "Sales" not in df.columns and "Weekly_Sales" in df.columns:
    df = df.rename(columns={"Weekly_Sales": "Sales"})

# Show first 5 rows
print("\nRaw data:")
print(df.head())

# Convert Order Date to datetime
df["Order Date"] = pd.to_datetime(df["Order Date"])

# Sort values by date
df = df.sort_values("Order Date")

# Group sales by date
daily_sales = df.groupby("Order Date")["Sales"].sum().reset_index()

# Print processed data
print("\nDaily sales:")
print(daily_sales.head())

# Plot sales trend
plt.figure(figsize=(12, 6))

plt.plot(
    daily_sales["Order Date"],
    daily_sales["Sales"],
)

plt.title("Daily Sales Trend")
plt.xlabel("Date")
plt.ylabel("Sales")

plt.grid(True)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/daily_sales_trend.png", dpi=150)
plt.show()

# Create 7-day moving average
daily_sales["7_day_avg"] = (
    daily_sales["Sales"]
    .rolling(window=7)
    .mean()
)

# Plot original sales
plt.figure(figsize=(12, 6))

plt.plot(
    daily_sales["Order Date"],
    daily_sales["Sales"],
    label="Original Sales",
)

# Plot moving average
plt.plot(
    daily_sales["Order Date"],
    daily_sales["7_day_avg"],
    label="7 Day Average",
)

plt.title("Sales vs Moving Average")

plt.xlabel("Date")
plt.ylabel("Sales")

plt.legend()

plt.grid(True)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/sales_moving_average.png", dpi=150)
plt.show()

# Create forecasting features
daily_sales["day_of_week"] = daily_sales["Order Date"].dt.dayofweek
daily_sales["month"] = daily_sales["Order Date"].dt.month
daily_sales["is_weekend"] = daily_sales["day_of_week"].isin([5, 6]).astype(int)
daily_sales["lag_1"] = daily_sales["Sales"].shift(1)
daily_sales["lag_7"] = daily_sales["Sales"].shift(7)
daily_sales["rolling_avg_7"] = daily_sales["Sales"].rolling(window=7).mean()

# Drop rows where lag/rolling values are not available yet
model_data = daily_sales.dropna().reset_index(drop=True)

print("\nFeature engineered data:")
print(
    model_data[
        [
            "Order Date",
            "Sales",
            "month",
            "day_of_week",
            "is_weekend",
            "lag_1",
            "lag_7",
            "rolling_avg_7",
        ]
    ].head()
)

# Train/test split for time series: older dates train, latest dates test
feature_columns = [
    "month",
    "day_of_week",
    "is_weekend",
    "lag_1",
    "lag_7",
    "rolling_avg_7",
]

test_size = max(12, int(len(model_data) * 0.2))
train_data = model_data.iloc[:-test_size]
test_data = model_data.iloc[-test_size:]

X_train = train_data[feature_columns]
y_train = train_data["Sales"]

X_test = test_data[feature_columns]
y_test = test_data["Sales"]

# Train a simple machine learning forecasting model
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
)

model.fit(X_train, y_train)

# Predict sales for the test period
test_data = test_data.copy()
test_data["Predicted Sales"] = model.predict(X_test)

# Evaluate model performance
mae = mean_absolute_error(y_test, test_data["Predicted Sales"])
rmse = root_mean_squared_error(y_test, test_data["Predicted Sales"])

print("\nModel performance:")
print(f"MAE: {mae:,.2f}")
print(f"RMSE: {rmse:,.2f}")

print("\nActual vs predicted sample:")
print(test_data[["Order Date", "Sales", "Predicted Sales"]].head())

# Plot actual vs predicted sales
plt.figure(figsize=(12, 6))

plt.plot(
    test_data["Order Date"],
    test_data["Sales"],
    label="Actual Sales",
)

plt.plot(
    test_data["Order Date"],
    test_data["Predicted Sales"],
    label="Predicted Sales",
)

plt.title("Actual vs Predicted Sales")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/actual_vs_predicted.png", dpi=150)
plt.show()
