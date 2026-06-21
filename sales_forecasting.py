import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

# Load dataset
df = pd.read_csv("train.csv")

print("Original Shape:", df.shape)

# Remove missing values
df.dropna(inplace=True)

# Convert Date
df['Date'] = pd.to_datetime(df['Date'])

# Sort dates
df = df.sort_values('Date')

# Create time index
df['Day_Number'] = range(len(df))

# Features and Target
X = df[['Day_Number']]
y = df['Weekly_Sales']

# Train Model
model = LinearRegression()
model.fit(X, y)

# Predictions
y_pred = model.predict(X)

# Metrics
r2 = r2_score(y, y_pred)
mae = mean_absolute_error(y, y_pred)

# Future Forecast
future_days = pd.DataFrame({
    'Day_Number': range(len(df), len(df)+30)
})

future_sales = model.predict(future_days)

# Visualization
plt.figure(figsize=(12,6))

plt.plot(df['Day_Number'], y,
         label='Actual Sales')

plt.plot(df['Day_Number'], y_pred,
         label='Predicted Sales')

plt.plot(
    future_days['Day_Number'],
    future_sales,
    label='Future Forecast'
)

plt.legend()
plt.title("Sales Forecasting")
plt.xlabel("Time")
plt.ylabel("Sales")

plt.savefig("sales_forecast.png")
plt.show()

# Report
report = f"""
PREDICTIVE ANALYTICS REPORT

Total Records: {len(df)}

Model Used:
Linear Regression

R2 Score:
{r2:.4f}

Mean Absolute Error:
{mae:.2f}

Forecast Generated:
30 Future Days
"""

with open(
    "forecast_report.txt",
    "w"
) as f:
    f.write(report)

print(report)