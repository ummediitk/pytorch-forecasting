import torch
import numpy as np
import pandas as pd

# Fix randomness
torch.manual_seed(42)

# Generate synthetic monthly demand (trend + noise)
months = 60
time = torch.arange(months, dtype=torch.float32)

demand = 50 + 0.8 * time + torch.randn(months) * 5

##View raw data clearly
df_raw = pd.DataFrame({
    "Month": range(1, months + 1),
    "Demand": demand.numpy()
})
print("\nRAW DEMAND DATA")
print(df_raw)

##Convert time series → supervised learning: See how sliding window creates input & output
def create_dataset(series, window):
    X, y = [], []
    for i in range(len(series) - window):
        X.append(series[i:i+window])
        y.append(series[i+window])
    return torch.stack(X), torch.stack(y)

WINDOW = 6  # last 6 months
X, y = create_dataset(demand, WINDOW)

##Train–test split (realistic) 

split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

##- View inputs (X) and outputs (y)
df_X = pd.DataFrame(X.numpy(), columns=[f"t-{i}" for i in range(WINDOW, 0, -1)])
df_y = pd.DataFrame(y.numpy(), columns=["Target"])

print("\nMODEL INPUT (X)")
print(df_X.head())

print("\nMODEL OUTPUT (y)")
print(df_y.head())

##Always check shapes (PyTorch rule #1)
print("\nSHAPES")
print("X shape:", X.shape)  # [samples, window]
print("y shape:", y.shape)  # [samples]


##Build a simple forecasting model
##Watch what the model predicts (before training)
from torch import nn

model = nn.Sequential(
    nn.Linear(WINDOW, 1)
)

with torch.no_grad():
    initial_pred = model(X).squeeze()

df_pred_before = pd.DataFrame({
    "Actual": y.numpy(),
    "Prediction_before_training": initial_pred.numpy()
})

print("\nPREDICTIONS BEFORE TRAINING")
print(df_pred_before.head())

##Training loop (clean & reusable)
loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

for epoch in range(1000):
    pred = model(X_train).squeeze()
    loss = loss_fn(pred, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 200 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.2f}")

##Generate forecasts
model.eval()
with torch.no_grad():
    final_pred = model(X).squeeze()

df_results = pd.DataFrame({
    "Actual": y.numpy(),
    "Forecast": final_pred.numpy(),
    "Error": final_pred.numpy() - y.numpy()
})

print("\nFINAL RESULTS")
print(df_results.head())


##Business KPIs: MAPE & Bias
mape = torch.mean(torch.abs((y_test - final_pred) / y_test)) * 100
print(f"MAPE: {mape:.2f}%")
print("\nROW LEVEL KPIs")
print(df_results.head())
print("\nOVERALL KPIs")
print("MAPE:", df_results["APE_%"].mean())

bias = torch.mean(final_pred - y_test)
print(f"Bias: {bias:.2f}")
print("Bias:", df_results["Error"].mean())

##Scenario 1: +10% demand surge
scenario_up = X_test * 1.10
forecast_up = model(scenario_up).squeeze()

##Scenario 2: –15% demand drop
scenario_down = X_test * 0.85
forecast_down = model(scenario_down).squeeze()

df_results["Forecast_+10%"] = df_results["Forecast"] * 1.10
df_results["Forecast_-15%"] = df_results["Forecast"] * 0.85

print("\nSCENARIO PLANNING")
print(df_results[["Actual", "Forecast", "Forecast_+10%", "Forecast_-15%"]].head())