
import streamlit as st
import pandas as pd
import numpy as np
import zipfile
import requests
import plotly.express as px
import plotly.graph_objects as go

from io import BytesIO

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="WattWise | Electricity Predictor",
    page_icon="⚡",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: linear-gradient(145deg,#091321,#10223a);
    color: #eef5ff;
}

[data-testid="stMetric"] {
    background: #14243a;
    padding: 18px;
    border-radius: 14px;
    border: 1px solid #29415e;
}

div.stButton>button {
    background: #53d6d0;
    color: #071321;
    border: 0;
    font-weight: 800;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)


st.title("⚡ WattWise")
st.subheader("Household Electricity Consumption Prediction")

st.caption(
    "Enter household measurements and forecast "
    "the next hour's Global Active Power."
)


# ==========================================
# 2. DATASET CONFIGURATION
# ==========================================

URL = (
    "https://archive.ics.uci.edu/static/public/235/"
    "individual+household+electric+power+consumption.zip"
)

FEATURES = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
    "target_hour",
    "target_dayofweek",
    "target_month",
    "target_is_weekend",
    "power_lag_1",
    "power_lag_2",
    "power_lag_24"
]

COLS = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3"
]


# ==========================================
# 3. DATASET DOWNLOAD AND PREPROCESSING
# ==========================================

@st.cache_resource(
    show_spinner=(
        "Downloading dataset and training machine "
        "learning models. Please wait..."
    )
)
def load_and_train():

    response = requests.get(URL, timeout=180)
    response.raise_for_status()

    with zipfile.ZipFile(BytesIO(response.content)) as archive:

        fname = next(
            n for n in archive.namelist()
            if n.endswith("household_power_consumption.txt")
        )

        raw = pd.read_csv(
            archive.open(fname),
            sep=";",
            na_values=["?"],
            low_memory=False
        )

    # Convert date and time

    raw["Datetime"] = pd.to_datetime(
        raw["Date"] + " " + raw["Time"],
        dayfirst=True,
        errors="coerce"
    )

    raw = raw.drop(
        columns=["Date", "Time"]
    )

    raw = raw.dropna(subset=["Datetime"])

    raw = raw.set_index("Datetime").sort_index()

    # Convert columns to numeric

    raw[COLS] = raw[COLS].apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Missing value handling

    raw[COLS] = raw[COLS].interpolate(
        method="time",
        limit=60,
        limit_direction="both"
    )

    # Resample minute readings into hourly readings

    hourly = (
        raw[COLS]
        .resample("h")
        .mean()
        .dropna()
        .copy()
    )

    # ======================================
    # 4. FEATURE ENGINEERING
    # ======================================

    data = hourly.copy()

    # Next hour target

    data["target"] = (
        data["Global_active_power"].shift(-1)
    )

    target_time = (
        data.index + pd.Timedelta(hours=1)
    )

    data["target_hour"] = target_time.hour

    data["target_dayofweek"] = (
        target_time.dayofweek
    )

    data["target_month"] = target_time.month

    data["target_is_weekend"] = (
        target_time.dayofweek >= 5
    ).astype(int)

    # Lag features

    data["power_lag_1"] = (
        data["Global_active_power"]
    )

    data["power_lag_2"] = (
        data["Global_active_power"].shift(1)
    )

    data["power_lag_24"] = (
        data["Global_active_power"].shift(23)
    )

    data = data.dropna()

    # ======================================
    # 5. TRAIN TEST SPLIT
    # ======================================

    X = data[FEATURES]
    y = data["target"]

    split = int(len(data) * 0.8)

    X_train = X.iloc[:split]
    X_test = X.iloc[split:]

    y_train = y.iloc[:split]
    y_test = y.iloc[split:]

    # ======================================
    # 6. MACHINE LEARNING MODELS
    # ======================================

    models = {

        "Linear Regression":
            LinearRegression(),

        "Decision Tree":
            DecisionTreeRegressor(
                max_depth=12,
                min_samples_leaf=5,
                random_state=42
            ),

        "Random Forest":
            RandomForestRegressor(
                n_estimators=100,
                max_depth=16,
                min_samples_leaf=3,
                random_state=42,
                n_jobs=-1
            )
    }

    # ======================================
    # 7. MODEL TRAINING AND EVALUATION
    # ======================================

    scores = []

    # IMPORTANT: Store predictions for Graph 6

    predictions = {}

    for name, model in models.items():

        model.fit(X_train, y_train)

        pred = model.predict(X_test)

        # Save actual and predicted values

        predictions[name] = pd.DataFrame({

            "Timestamp": y_test.index,

            "Actual": y_test.values,

            "Predicted": pred

        })

        mse = mean_squared_error(y_test, pred)

        scores.append({

            "Model": name,

            "MAE": mean_absolute_error(
                y_test, pred
            ),

            "MSE": mse,

            "RMSE": np.sqrt(mse),

            "R²": r2_score(y_test, pred)

        })

    scores = pd.DataFrame(scores)

    return models, scores, hourly, predictions


# ==========================================
# 8. LOAD DATA AND TRAIN MODELS
# ==========================================

try:

    models, scores, hourly, predictions = load_and_train()

except Exception as exc:

    st.error(
        "Could not load the UCI dataset or train "
        "the models. Check the internet connection "
        "and application logs."
    )

    st.exception(exc)

    st.stop()


best_name = (
    scores.sort_values("RMSE").iloc[0]["Model"]
)


# ==========================================
# 9. SIDEBAR
# ==========================================

with st.sidebar:

    st.header("Prediction Settings")

    model_name = st.selectbox(
        "Choose Machine Learning Model",
        list(models.keys()),
        index=list(models.keys()).index(best_name)
    )

    st.caption(
        "Select the model to predict next-hour "
        "electricity consumption."
    )


st.success(
    f"Models trained successfully. "
    f"Best test RMSE: {best_name}"
)


# ==========================================
# 10. USER INPUT SECTION
# ==========================================

st.markdown("### Enter Current Household Measurements")

st.info(
    "Enter measurements for the current hour (t). "
    "The model predicts Global Active Power "
    "for the next hour (t+1)."
)

latest = hourly.iloc[-1]

c1, c2, c3 = st.columns(3)

with c1:

    active = st.number_input(
        "Global active power (kW)",
        min_value=0.0,
        max_value=30.0,
        value=float(latest["Global_active_power"]),
        step=0.01
    )

    reactive = st.number_input(
        "Global reactive power (kW)",
        min_value=0.0,
        max_value=10.0,
        value=float(latest["Global_reactive_power"]),
        step=0.01
    )

    voltage = st.number_input(
        "Voltage (V)",
        min_value=0.0,
        max_value=300.0,
        value=float(latest["Voltage"]),
        step=0.1
    )

    intensity = st.number_input(
        "Global intensity (A)",
        min_value=0.0,
        max_value=100.0,
        value=float(latest["Global_intensity"]),
        step=0.1
    )


with c2:

    sub1 = st.number_input(
        "Sub-metering 1 (Wh)",
        min_value=0.0,
        max_value=1000.0,
        value=float(latest["Sub_metering_1"]),
        step=0.1
    )

    sub2 = st.number_input(
        "Sub-metering 2 (Wh)",
        min_value=0.0,
        max_value=1000.0,
        value=float(latest["Sub_metering_2"]),
        step=0.1
    )

    sub3 = st.number_input(
        "Sub-metering 3 (Wh)",
        min_value=0.0,
        max_value=1000.0,
        value=float(latest["Sub_metering_3"]),
        step=0.1
    )


with c3:

    target_hour = st.selectbox(
        "Next hour (0-23)",
        list(range(24)),
        index=(pd.Timestamp.now().hour + 1) % 24
    )

    target_day = st.selectbox(
        "Day of week",
        list(range(7)),
        index=pd.Timestamp.now().dayofweek,
        format_func=lambda x: [
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday"
        ][x]
    )

    target_month = st.selectbox(
        "Month",
        list(range(1, 13)),
        index=pd.Timestamp.now().month - 1
    )

    is_weekend = int(target_day >= 5)


# ==========================================
# 11. HISTORICAL POWER VALUES
# ==========================================

st.markdown("### Recent Historical Power Values")

l1, l2, l24 = st.columns(3)

with l1:

    lag1 = st.number_input(
        "Power at current hour (kW)",
        min_value=0.0,
        max_value=30.0,
        value=float(active),
        step=0.01
    )

with l2:

    lag2 = st.number_input(
        "Power one hour earlier (kW)",
        min_value=0.0,
        max_value=30.0,
        value=float(hourly["Global_active_power"].iloc[-2]),
        step=0.01
    )

with l24:

    lag24 = st.number_input(
        "Power 24 hours earlier (kW)",
        min_value=0.0,
        max_value=30.0,
        value=float(hourly["Global_active_power"].iloc[-24]),
        step=0.01
    )


# ==========================================
# 12. PREPARE USER INPUT
# ==========================================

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


# ==========================================
# 13. PREDICTION
# ==========================================

if st.button(
    "⚡ Predict Next-Hour Consumption",
    use_container_width=True
):

    prediction = float(
        models[model_name].predict(input_row)[0]
    )

    st.markdown("---")

    st.markdown("### Prediction Result")

    a, b, c = st.columns(3)

    a.metric(
        "Predicted Active Power",
        f"{prediction:.3f} kW"
    )

    b.metric(
        "Selected Model",
        model_name
    )

    c.metric(
        "Forecast Horizon",
        "Next 1 Hour"
    )

    if prediction < 0:

        st.warning(
            "The model returned a negative value. "
            "Do not interpret negative consumption "
            "as physical household usage."
        )

    else:

        st.success(
            f"Estimated next-hour Global Active Power: "
            f"{prediction:.3f} kW"
        )

    st.caption(
        "This is a machine-learning estimate, "
        "not a utility meter reading."
    )


# ==========================================
# 14. MODEL EVALUATION TABLE
# ==========================================

st.markdown("---")

st.markdown(
    "### Model Evaluation on Chronological Test Data"
)

st.dataframe(

    scores.sort_values("RMSE").style.format({

        "MAE": "{:.4f}",

        "MSE": "{:.4f}",

        "RMSE": "{:.4f}",

        "R²": "{:.4f}"

    }),

    use_container_width=True

)

st.caption(
    "Training uses the first 80% of time-ordered "
    "hourly observations. Evaluation uses the final 20%."
)


# ==========================================
# 15. EXPLORATORY DATA ANALYSIS
# ==========================================

st.divider()

st.title("📊 Exploratory Data Analysis")


# ==========================================
# GRAPH 1: HOURLY CONSUMPTION
# ==========================================

st.subheader(
    "1. Hourly Electricity Consumption"
)

hourly_data = hourly.groupby(
    hourly.index.hour
)["Global_active_power"].mean().reset_index()

hourly_data.columns = [
    "Hour",
    "Consumption"
]

fig1 = px.bar(

    hourly_data,

    x="Hour",

    y="Consumption",

    title="Average Electricity Consumption by Hour",

    color_discrete_sequence=["#53d6d0"]

)

fig1.update_layout(
    xaxis_title="Hour of Day",
    yaxis_title="Average Active Power (kW)"
)

st.plotly_chart(
    fig1,
    use_container_width=True
)


# ==========================================
# GRAPH 2: MONTHLY CONSUMPTION
# ==========================================

st.subheader(
    "2. Monthly Electricity Consumption"
)

monthly_data = hourly.groupby(
    hourly.index.month
)["Global_active_power"].mean().reset_index()

monthly_data.columns = [
    "Month",
    "Consumption"
]

month_names = {
    i: pd.Timestamp(2000, i, 1).strftime("%B")
    for i in range(1, 13)
}

monthly_data["Month"] = monthly_data["Month"].map(
    month_names
)

fig2 = px.bar(

    monthly_data,

    x="Month",

    y="Consumption",

    title="Average Monthly Electricity Consumption",

    category_orders={
        "Month": list(month_names.values())
    },

    color_discrete_sequence=["#6da8ff"]

)

fig2.update_layout(
    xaxis_title="Month",
    yaxis_title="Average Active Power (kW)"
)

st.plotly_chart(
    fig2,
    use_container_width=True
)


# ==========================================
# GRAPH 3: DAILY CONSUMPTION
# ==========================================

st.subheader(
    "3. Daily Electricity Consumption"
)

daily_data = (
    hourly["Global_active_power"]
    .resample("D")
    .mean()
    .dropna()
)

fig3 = px.line(

    x=daily_data.index,

    y=daily_data.values,

    title="Daily Average Electricity Consumption",

    labels={
        "x": "Date",
        "y": "Active Power (kW)"
    },

    color_discrete_sequence=["#b8e986"]

)

fig3.update_layout(
    xaxis_title="Date",
    yaxis_title="Average Active Power (kW)"
)

st.plotly_chart(
    fig3,
    use_container_width=True
)


# ==========================================
# GRAPH 4: CORRELATION HEATMAP
# ==========================================

st.subheader(
    "4. Correlation Heatmap"
)

correlation = hourly.corr(
    numeric_only=True
)

fig4 = px.imshow(

    correlation,

    text_auto=".2f",

    aspect="auto",

    color_continuous_scale="RdBu_r",

    zmin=-1,

    zmax=1,

    title="Correlation Between Electrical Variables"

)

st.plotly_chart(
    fig4,
    use_container_width=True
)


# ==========================================
# GRAPH 5: MODEL COMPARISON
# ==========================================

st.subheader(
    "5. Machine Learning Model Comparison"
)

metric = st.selectbox(

    "Select Evaluation Metric",

    ["MAE", "MSE", "RMSE", "R²"]

)

fig5 = px.bar(

    scores,

    x="Model",

    y=metric,

    color="Model",

    title=f"Model Comparison Based on {metric}",

    color_discrete_sequence=[
        "#53d6d0",
        "#6da8ff",
        "#b8e986"
    ]

)

fig5.update_layout(
    xaxis_title="Machine Learning Model",
    yaxis_title=metric
)

st.plotly_chart(
    fig5,
    use_container_width=True
)


# ==========================================
# GRAPH 6: ACTUAL VS PREDICTED
# ==========================================

st.subheader(
    "6. Actual vs Predicted Consumption"
)

selected_model = st.selectbox(

    "Select Prediction Model",

    list(predictions.keys())

)

result = (
    predictions[selected_model]
    .head(500)
    .copy()
)

fig6 = go.Figure()

fig6.add_trace(

    go.Scatter(

        x=result["Timestamp"],

        y=result["Actual"],

        mode="lines",

        name="Actual Consumption",

        line=dict(
            color="#53d6d0",
            width=2
        )

    )

)

fig6.add_trace(

    go.Scatter(

        x=result["Timestamp"],

        y=result["Predicted"],

        mode="lines",

        name="Predicted Consumption",

        line=dict(
            color="#ffbd75",
            width=2
        )

    )

)

fig6.update_layout(

    title=f"Actual vs Predicted - {selected_model}",

    xaxis_title="Date",

    yaxis_title="Active Power (kW)",

    hovermode="x unified"

)

st.plotly_chart(
    fig6,
    use_container_width=True
)


# ==========================================
# 16. DOWNLOAD RESULTS
# ==========================================

st.divider()

st.header("Download Project Results")

st.download_button(

    "Download Model Evaluation CSV",

    scores.to_csv(index=False),

    "model_evaluation_results.csv",

    "text/csv"

)

download_predictions = predictions[selected_model].copy()

download_predictions["Timestamp"] = (
    download_predictions["Timestamp"].astype(str)
)

st.download_button(

    "Download Actual vs Predicted CSV",

    download_predictions.to_csv(index=False),

    "actual_vs_predicted.csv",

    "text/csv"

)


# ==========================================
# 17. DATASET INFORMATION
# ==========================================

st.divider()

st.caption(
    "Dataset: UCI Individual Household Electric "
    "Power Consumption."
)

st.markdown(
    "[Open UCI Dataset](https://archive.ics.uci.edu/"
    "dataset/235/individual+household+electric+power+consumption)"
)

st.success(
    "WattWise Electricity Consumption Prediction "
    "Application Completed."
)
