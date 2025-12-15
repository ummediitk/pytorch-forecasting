# ===============================
# 1. IMPORT LIBRARIES
# ===============================
import torch
import pandas as pd
import matplotlib.pyplot as plt
from torch import nn
from openpyxl.workbook import Workbook

torch.manual_seed(42)

# ===============================
# 2. CREATE SYNTHETIC DEMAND DATA
# ===============================
months = 24
time = torch.arange(months, dtype=torch.float32)

# Demand = base + trend + noise
demand = 100 + 1.5 * time + torch.randn(months) * 5

# View raw demand
df_raw = pd.DataFrame({
    "Month": range(1, months + 1),
    "Demand": demand.numpy()
})

print("\nRAW DEMAND DATA")
print(df_raw.head())

# ===============================
# 3. CREATE SLIDING WINDOW DATASET
# ===============================
def create_dataset(series, window):
    X, y = [], []
    for i in range(len(series) - window):
        X.append(series[i:i+window])
        y.append(series[i+window])
    return torch.stack(X), torch.stack(y)

WINDOW = 4
X, y = create_dataset(demand, WINDOW)

print("\nDATA SHAPES")
print("X shape:", X.shape)
print("y shape:", y.shape)

# ===============================
# 4. TRAIN–TEST SPLIT
# ===============================
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# ===============================
# 5. BUILD PYTORCH MODEL
# ===============================
model = nn.Sequential(
    nn.Linear(WINDOW, 1)
)

loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

# ===============================
# 6. TRAIN MODEL
# ===============================
for epoch in range(1000):
    pred = model(X_train).squeeze()
    loss = loss_fn(pred, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 200 == 0:
        print(f"Epoch {epoch} | Loss: {loss.item():.2f}")

# ===============================
# 7. FORECAST
# ===============================
model.eval()
with torch.no_grad():
    forecast = model(X_test).squeeze()

# ===============================
# 8. CREATE RESULTS TABLE
# ===============================
df_results = pd.DataFrame({
    "Month": range(split + WINDOW + 1, months + 1),
    "Actual_Demand": y_test.numpy(),
    "Forecast": forecast.numpy()
})

# Errors & KPIs
df_results["Error"] = df_results["Forecast"] - df_results["Actual_Demand"]
df_results["APE_%"] = (df_results["Error"].abs() / df_results["Actual_Demand"]) * 100

MAPE = df_results["APE_%"].mean()
Bias = df_results["Error"].mean()

print("\nKPIs")
print(f"MAPE: {MAPE:.2f}%")
print(f"Bias: {Bias:.2f}")

# ===============================
# 9. SCENARIO PLANNING
# ===============================
df_results["Forecast_+10%"] = df_results["Forecast"] * 1.10
df_results["Forecast_-15%"] = df_results["Forecast"] * 0.85

# ===============================
# 10. EXPORT RESULTS TO EXCEL
# ===============================
with pd.ExcelWriter("forecast_results.xlsx") as writer:
    df_results.to_excel(writer, sheet_name="Forecast", index=False)

    kpi_df = pd.DataFrame({
        "Metric": ["MAPE (%)", "Bias"],
        "Value": [MAPE, Bias]
    })
    kpi_df.to_excel(writer, sheet_name="KPIs", index=False)

print("\nExcel file saved: forecast_results.xlsx")

# ===============================
# 11. PLOT & SAVE CHARTS
# ===============================
plt.figure()
plt.plot(df_results["Month"], df_results["Actual_Demand"], label="Actual")
plt.plot(df_results["Month"], df_results["Forecast"], label="Forecast")
plt.plot(df_results["Month"], df_results["Forecast_+10%"], linestyle="--", label="+10%")
plt.plot(df_results["Month"], df_results["Forecast_-15%"], linestyle="--", label="-15%")

plt.xlabel("Month")
plt.ylabel("Demand")
plt.title("Demand Forecast with Scenarios")
plt.legend()
plt.grid(True)

plt.savefig("forecast_chart.png", dpi=300, bbox_inches="tight")
plt.show()

print("Chart saved: forecast_chart.png")
