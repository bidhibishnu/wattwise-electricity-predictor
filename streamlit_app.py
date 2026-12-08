import streamlit as st
import pandas as pd
import numpy as np
import zipfile
import requests
from io import BytesIO

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="WattWise | Electricity Predictor", page_icon="⚡", layout="wide")

st.markdown("""
<style>
.stApp {background: linear-gradient(145deg,#091321,#10223a); color:#eef5ff}
[data-testid="stMetric"] {background:#14243a;padding:18px;border-radius:14px;border:1px solid #29415e}
div.stButton>button {background:#53d6d0;color:#071321;border:0;font-weight:800;border-radius:10px}
</style>
""", unsafe_allow_html=True)

st.title("⚡ WattWise")
st.subheader("Household Electricity Consumption Prediction")
st.caption("Enter the latest household measurements and forecast the next hour's Global Active Power.")

URL = "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip"
FEATURES = [
    "Global_active_power", "Global_reactive_power", "Voltage",
    "Global_intensity", "Sub_metering_1", "Sub_metering_2",
    "Sub_metering_3", "target_hour", "target_dayofweek",
    "target_month", "target_is_weekend", "power_lag_1",
    "power_lag_2", "power_lag_24"
]

@st.cache_resource(show_spinner="Downloading UCI data and training the models. This can take a few minutes on first launch...")
def load_and_train():
    response = requests.get(URL, timeout=180)
    response.raise_for_status()
    with zipfile.ZipFile(BytesIO(response.content)) as archive:
        fname = next(n for n in archive.namelist() if n.endswith("household_power_consumption.txt"))
        raw = pd.read_csv(archive.open(fname), sep=";", na_values=["?"], low_memory=False)

    raw["Datetime"] = pd.to_datetime(raw["Date"] + " " + raw["Time"], dayfirst=True, errors="coerce")
    raw = raw.drop(columns=["Date", "Time"]).set_index("Datetime").sort_index()
    cols = [
        "Global_active_power", "Global_reactive_power", "Voltage",
        "Global_intensity", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"
    ]
    raw[cols] = raw[cols].apply(pd.to_numeric, errors="coerce")
    raw[cols] = raw[cols].interpolate(method="time", limit=60, limit_direction="both")
    hourly = raw[cols].resample("h").mean().dropna().copy()

    data = hourly.copy()
    data["target"] = data["Global_active_power"].shift(-1)
    target_time = data.index + pd.Timedelta(hours=1)
    data["target_hour"] = target_time.hour
    data["target_dayofweek"] = target_time.dayofweek
    data["target_month"] = target_time.month
    data["target_is_weekend"] = (target_time.dayofweek >= 5).astype(int)
    data["power_lag_1"] = data["Global_active_power"]
    data["power_lag_2"] = data["Global_active_power"].shift(1)
    data["power_lag_24"] = data["Global_active_power"].shift(23)
    data = data.dropna()

    X, y = data[FEATURES], data["target"]
    split = int(len(data) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=12, min_samples_leaf=5, random_state=42),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, max_depth=16, min_samples_leaf=3,
            random_state=42, n_jobs=-1
        )
    }
    scores = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        scores.append({
            "Model": name,
            "MAE": mean_absolute_error(y_test, pred),
            "MSE": mean_squared_error(y_test, pred),
            "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
            "R²": r2_score(y_test, pred)
        })
    return models, pd.DataFrame(scores), hourly

try:
    models, scores, hourly = load_and_train()
except Exception as exc:
    st.error("Could not load the UCI dataset or train the models. Check the app logs and internet connection.")
    st.exception(exc)
    st.stop()

best_name = scores.sort_values("RMSE").iloc[0]["Model"]
with st.sidebar:
    st.header("Prediction settings")
    model_name = st.selectbox("Choose model", list(models.keys()), index=list(models.keys()).index(best_name))
    st.caption("The selected model is trained on the UCI household dataset. Inputs should use the units shown.")

st.success(f"Models trained successfully · Best test RMSE: {best_name}")

st.markdown("### Enter current household measurements")
st.info("Enter measurements for the current hour (time t). The model predicts Global Active Power for the next hour (t+1). Use realistic values and the units shown.")

latest = hourly.iloc[-1]
c1, c2, c3 = st.columns(3)
with c1:
    active = st.number_input("Global active power (kW)", min_value=0.0, max_value=30.0, value=float(latest["Global_active_power"]), step=0.01)
    reactive = st.number_input("Global reactive power (kW)", min_value=0.0, max_value=10.0, value=float(latest["Global_reactive_power"]), step=0.01)
    voltage = st.number_input("Voltage (V)", min_value=0.0, max_value=300.0, value=float(latest["Voltage"]), step=0.1)
    intensity = st.number_input("Global intensity (A)", min_value=0.0, max_value=100.0, value=float(latest["Global_intensity"]), step=0.1)
with c2:
    sub1 = st.number_input("Sub-metering 1 (Wh)", min_value=0.0, max_value=1000.0, value=float(latest["Sub_metering_1"]), step=0.1)
    sub2 = st.number_input("Sub-metering 2 (Wh)", min_value=0.0, max_value=1000.0, value=float(latest["Sub_metering_2"]), step=0.1)
    sub3 = st.number_input("Sub-metering 3 (Wh)", min_value=0.0, max_value=1000.0, value=float(latest["Sub_metering_3"]), step=0.1)
with c3:
    target_hour = st.selectbox("Next hour (0–23)", list(range(24)), index=(pd.Timestamp.now().hour + 1) % 24)
    target_day = st.selectbox("Day of week", list(range(7)), index=pd.Timestamp.now().dayofweek, format_func=lambda x: ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"][x])
    target_month = st.selectbox("Month", list(range(1,13)), index=pd.Timestamp.now().month-1)
    is_weekend = 1 if target_day >= 5 else 0

st.markdown("### Recent historical power values")
l1, l2, l24 = st.columns(3)
with l1:
    lag1 = st.number_input("Power at current hour (kW)", min_value=0.0, max_value=30.0, value=float(active), step=0.01)
with l2:
    lag2 = st.number_input("Power one hour earlier (kW)", min_value=0.0, max_value=30.0, value=float(hourly["Global_active_power"].iloc[-2]), step=0.01)
with l24:
    lag24 = st.number_input("Power 24 hours earlier (kW)", min_value=0.0, max_value=30.0, value=float(hourly["Global_active_power"].iloc[-24]), step=0.01)

input_row = pd.DataFrame([{
    "Global_active_power": active,
    "Global_reactive_power": reactive,
    "Voltage": voltage,
    "Global_intensity": intensity,
    "Sub_metering_1": sub1,
    "Sub_metering_2": sub2,
    "Sub_metering_3": sub3,
    "target_hour": target_hour,
    "target_dayofweek": target_day,
    "target_month": target_month,
    "target_is_weekend": is_weekend,
    "power_lag_1": lag1,
    "power_lag_2": lag2,
    "power_lag_24": lag24
}], columns=FEATURES)

if st.button("⚡ Predict next-hour consumption", use_container_width=True):
    prediction = float(models[model_name].predict(input_row)[0])
    st.markdown("---")
    st.markdown("### Prediction result")
    a, b, c = st.columns(3)
    a.metric("Predicted active power", f"{prediction:.3f} kW")
    b.metric("Selected model", model_name)
    c.metric("Forecast horizon", "Next 1 hour")
    if prediction < 0:
        st.warning("The model returned a negative value. Treat this as a model limitation and do not interpret negative household consumption as physical usage.")
    else:
        st.success(f"Estimated next-hour Global Active Power: {prediction:.3f} kW")
    st.caption("This is a machine-learning estimate, not a utility meter reading. Prediction quality depends on the input values and the training dataset.")

st.markdown("---")
st.markdown("### Model evaluation on chronological test data")
st.dataframe(scores.sort_values("RMSE").style.format({
    "MAE":"{:.4f}", "MSE":"{:.4f}", "RMSE":"{:.4f}", "R²":"{:.4f}"
}), use_container_width=True)
st.caption("Training uses the first 80% of time-ordered hourly observations; evaluation uses the final 20%.")
st.markdown("[Dataset: UCI Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)")


import plotly.express as px
import plotly.graph_objects as go

st.divider()
st.title("📊 Exploratory Data Analysis")

# GRAPH 1: Hourly consumption
st.subheader("1. Hourly Electricity Consumption")

hourly_data = hourly.groupby(
    hourly.index.hour
)["Global_active_power"].mean().reset_index()

hourly_data.columns = ["Hour", "Consumption"]

fig1 = px.bar(
    hourly_data,
    x="Hour",
    y="Consumption",
    title="Average Electricity Consumption by Hour"
)

st.plotly_chart(fig1, use_container_width=True)


# GRAPH 2: Monthly consumption
st.subheader("2. Monthly Electricity Consumption")

monthly_data = hourly.groupby(
    hourly.index.month
)["Global_active_power"].mean().reset_index()

monthly_data.columns = ["Month", "Consumption"]

monthly_data["Month"] = monthly_data["Month"].apply(
    lambda x: pd.Timestamp(2000, x, 1).strftime("%B")
)

fig2 = px.bar(
    monthly_data,
    x="Month",
    y="Consumption",
    title="Average Monthly Electricity Consumption"
)

st.plotly_chart(fig2, use_container_width=True)


# GRAPH 3: Daily consumption
st.subheader("3. Daily Electricity Consumption")

daily_data = hourly["Global_active_power"].resample("D").mean().dropna()

fig3 = px.line(
    x=daily_data.index,
    y=daily_data.values,
    title="Daily Average Electricity Consumption",
    labels={"x": "Date", "y": "Active Power (kW)"}
)

st.plotly_chart(fig3, use_container_width=True)


# GRAPH 4: Correlation heatmap
st.subheader("4. Correlation Heatmap")

correlation = hourly.corr(numeric_only=True)

fig4 = px.imshow(
    correlation,
    text_auto=".2f",
    color_continuous_scale="RdBu_r",
    title="Correlation Between Electrical Variables"
)

st.plotly_chart(fig4, use_container_width=True)


# GRAPH 5: Model comparison
st.subheader("5. Machine Learning Model Comparison")

metric = st.selectbox(
    "Select evaluation metric",
    ["MAE", "MSE", "RMSE", "R²"]
)

fig5 = px.bar(
    scores,
    x="Model",
    y=metric,
    color="Model",
    title=f"Model Comparison Based on {metric}"
)

st.plotly_chart(fig5, use_container_width=True)


# GRAPH 6: Actual vs Predicted
st.subheader("6. Actual vs Predicted Consumption")

selected_model = st.selectbox(
    "Select prediction model",
    list(predictions.keys())
)

result = predictions[selected_model].head(500)

fig6 = go.Figure()

fig6.add_trace(go.Scatter(
    x=result["Timestamp"],
    y=result["Actual"],
    mode="lines",
    name="Actual Consumption"
))

fig6.add_trace(go.Scatter(
    x=result["Timestamp"],
    y=result["Predicted"],
    mode="lines",
    name="Predicted Consumption"
))

fig6.update_layout(
    title=f"Actual vs Predicted - {selected_model}",
    xaxis_title="Date",
    yaxis_title="Active Power (kW)"
)

st.plotly_chart(fig6, use_container_width=True)
