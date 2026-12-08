
import streamlit as st
import pandas as pd
import numpy as np
import zipfile
import requests
from io import BytesIO

import plotly.express as px
import plotly.graph_objects as go

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="WattWise - Electricity Predictor",
    page_icon="⚡",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #0e1b2e;
    color: white;
}
h1, h2, h3 {
    color: #ffffff;
}
div[data-testid="stMetric"] {
    background-color: #172b45;
    padding: 15px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

st.title("⚡ WattWise - Household Electricity Predictor")
st.write(
    "Analyze household electricity consumption and predict "
    "the next hour's Global Active Power."
)


# --------------------------------------------------
# 2. DATASET AND FEATURE CONFIGURATION
# --------------------------------------------------

DATA_URL = (
    "https://archive.ics.uci.edu/static/public/235/"
    "individual+household+electric+power+consumption.zip"
)

BASE_FEATURES = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3"
]

FEATURES = BASE_FEATURES + [
    "hour",
    "day",
    "month",
    "dayofweek",
    "lag_1",
    "lag_2",
    "rolling_3"
]

TARGET = "target"


# --------------------------------------------------
# 3. DOWNLOAD AND PREPARE DATA
# --------------------------------------------------

@st.cache_resource(show_spinner="Downloading dataset and training models...")
def load_and_train():

    response = requests.get(DATA_URL, timeout=120)
    response.raise_for_status()

    with zipfile.ZipFile(BytesIO(response.content)) as archive:

        filename = next(
            name for name in archive.namelist()
            if name.endswith("household_power_consumption.txt")
        )

        with archive.open(filename) as file:
            df = pd.read_csv(
                file,
                sep=";",
                na_values=["?"],
                low_memory=False
            )

    # Convert date and time into one timestamp
    df["Timestamp"] = pd.to_datetime(
        df["Date"] + " " + df["Time"],
        dayfirst=True,
        errors="coerce"
    )

    df.drop(columns=["Date", "Time"], inplace=True)

    # Convert columns to numeric values
    for col in BASE_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.dropna(subset=["Timestamp"], inplace=True)

    df = df.sort_values("Timestamp")
    df.set_index("Timestamp", inplace=True)

    # Fill missing readings
    df[BASE_FEATURES] = df[BASE_FEATURES].interpolate(
        method="time"
    )

    df[BASE_FEATURES] = df[BASE_FEATURES].ffill().bfill()

    # Convert minute readings into hourly averages
    hourly = df[BASE_FEATURES].resample("h").mean()
    hourly = hourly.dropna()

    # Calendar features
    hourly["hour"] = hourly.index.hour
    hourly["day"] = hourly.index.day
    hourly["month"] = hourly.index.month
    hourly["dayofweek"] = hourly.index.dayofweek

    # Previous-hour consumption features
    hourly["lag_1"] = hourly["Global_active_power"].shift(1)
    hourly["lag_2"] = hourly["Global_active_power"].shift(2)

    hourly["rolling_3"] = (
        hourly["Global_active_power"]
        .shift(1)
        .rolling(window=3)
        .mean()
    )

    # Target: next hour's Global Active Power
    hourly[TARGET] = hourly["Global_active_power"].shift(-1)

    # Remove rows with missing lag or target values
    model_data = hourly.dropna(subset=FEATURES + [TARGET]).copy()

    if len(model_data) < 100:
        raise ValueError("Not enough valid hourly data to train the models.")

    X = model_data[FEATURES]
    y = model_data[TARGET]

    # Chronological train-test split (no random shuffling)
    split_index = int(len(model_data) * 0.8)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    # --------------------------------------------------
    # 4. TRAIN MACHINE LEARNING MODELS
    # --------------------------------------------------

    model_objects = {
        "Linear Regression": LinearRegression(),

        "Decision Tree": DecisionTreeRegressor(
            max_depth=12,
            min_samples_leaf=5,
            random_state=42
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=16,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1
        )
    }

    models = {}
    scores = []

    # IMPORTANT: Create predictions dictionary before the loop
    predictions = {}

    for name, model in model_objects.items():

        model.fit(X_train, y_train)

        pred = model.predict(X_test)

        models[name] = model

        # Save actual and predicted values for the graph
        predictions[name] = pd.DataFrame({
            "Timestamp": y_test.index,
            "Actual": y_test.values,
            "Predicted": pred
        })

        mae = mean_absolute_error(y_test, pred)
        mse = mean_squared_error(y_test, pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, pred)

        scores.append({
            "Model": name,
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse,
            "R2 Score": r2
        })

    results = pd.DataFrame(scores)

    # IMPORTANT: Return predictions as the fourth value
    return models, results, hourly, predictions


# --------------------------------------------------
# 5. LOAD MODELS AND DATA
# --------------------------------------------------

try:
    models, results, hourly, predictions = load_and_train()

except Exception as error:
    st.error("The dataset could not be loaded or the models could not be trained.")
    st.exception(error)
    st.stop()


# --------------------------------------------------
# 6. SIDEBAR
# --------------------------------------------------

st.sidebar.title("⚙️ WattWise Settings")

selected_model = st.sidebar.selectbox(
    "Choose Machine Learning Model",
    list(models.keys())
)

st.sidebar.info(
    "The models predict next-hour Global Active Power "
    "using the readings and historical values you enter."
)


# --------------------------------------------------
# 7. MANUAL INPUT FORM
# --------------------------------------------------

st.header("🔢 Enter Electricity Consumption Values")

st.write(
    "Enter the current-hour readings and previous-hour "
    "consumption values to predict the next hour."
)

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        active_power = st.number_input(
            "Global Active Power (kW)",
            min_value=0.0,
            value=1.0,
            step=0.1
        )

        reactive_power = st.number_input(
            "Global Reactive Power (kW)",
            min_value=0.0,
            value=0.2,
            step=0.1
        )

        voltage = st.number_input(
            "Voltage (V)",
            min_value=0.0,
            value=240.0,
            step=1.0
        )

        intensity = st.number_input(
            "Global Intensity (A)",
            min_value=0.0,
            value=5.0,
            step=0.5
        )

    with col2:
        sub_metering_1 = st.number_input(
            "Sub Metering 1",
            min_value=0.0,
            value=0.0,
            step=0.5
        )

        sub_metering_2 = st.number_input(
            "Sub Metering 2",
            min_value=0.0,
            value=0.0,
            step=0.5
        )

        sub_metering_3 = st.number_input(
            "Sub Metering 3",
            min_value=0.0,
            value=0.0,
            step=0.5
        )

    st.subheader("Previous Hour Consumption")

    col3, col4 = st.columns(2)

    with col3:
        lag_1 = st.number_input(
            "Previous Hour Active Power (kW)",
            min_value=0.0,
            value=1.0,
            step=0.1
        )

    with col4:
        lag_2 = st.number_input(
            "Active Power Two Hours Ago (kW)",
            min_value=0.0,
            value=1.0,
            step=0.1
        )

    rolling_3 = st.number_input(
        "Average Active Power of Previous 3 Hours (kW)",
        min_value=0.0,
        value=1.0,
        step=0.1
    )

    st.subheader("Date and Time")

    col5, col6 = st.columns(2)

    with col5:
        selected_date = st.date_input("Select Date")

    with col6:
        selected_hour = st.slider(
            "Select Hour",
            min_value=0,
            max_value=23,
            value=12
        )

    predict_button = st.form_submit_button(
        "⚡ Predict Electricity Consumption"
    )


# --------------------------------------------------
# 8. MAKE PREDICTION
# --------------------------------------------------

if predict_button:

    input_data = pd.DataFrame([{
        "Global_active_power": active_power,
        "Global_reactive_power": reactive_power,
        "Voltage": voltage,
        "Global_intensity": intensity,
        "Sub_metering_1": sub_metering_1,
        "Sub_metering_2": sub_metering_2,
        "Sub_metering_3": sub_metering_3,
        "hour": selected_hour,
        "day": selected_date.day,
        "month": selected_date.month,
        "dayofweek": selected_date.weekday(),
        "lag_1": lag_1,
        "lag_2": lag_2,
        "rolling_3": rolling_3
    }], columns=FEATURES)

    prediction = models[selected_model].predict(input_data)[0]

    st.success("Prediction completed successfully!")

    st.metric(
        label="Predicted Next-Hour Global Active Power",
        value=f"{prediction:.3f} kW"
    )

    st.caption(
        "This is a model estimate based on the values entered. "
        "It is not a measured future reading."
    )


# --------------------------------------------------
# 9. MODEL EVALUATION
# --------------------------------------------------

st.header("📊 Model Evaluation")

st.dataframe(
    results.style.format({
        "MAE": "{:.4f}",
        "MSE": "{:.4f}",
        "RMSE": "{:.4f}",
        "R2 Score": "{:.4f}"
    }),
    use_container_width=True
)

best_model = results.loc[results["RMSE"].idxmin()]

st.info(
    f"Lowest RMSE in this test split: **{best_model['Model']}** "
    f"({best_model['RMSE']:.4f})"
)


# --------------------------------------------------
# 10. GRAPH 1 - HOURLY CONSUMPTION
# --------------------------------------------------

st.header("📈 1. Hourly Electricity Consumption")

hourly_avg = (
    hourly.groupby("hour")["Global_active_power"]
    .mean()
    .reset_index()
)

fig1 = px.line(
    hourly_avg,
    x="hour",
    y="Global_active_power",
    markers=True,
    title="Average Electricity Consumption by Hour"
)

fig1.update_layout(
    xaxis_title="Hour of Day",
    yaxis_title="Global Active Power (kW)"
)

st.plotly_chart(fig1, use_container_width=True)


# --------------------------------------------------
# 11. GRAPH 2 - MONTHLY CONSUMPTION
# --------------------------------------------------

st.header("📅 2. Monthly Electricity Consumption")

monthly_avg = (
    hourly.groupby("month")["Global_active_power"]
    .mean()
    .reset_index()
)

fig2 = px.bar(
    monthly_avg,
    x="month",
    y="Global_active_power",
    title="Average Electricity Consumption by Month",
    labels={
        "month": "Month",
        "Global_active_power": "Average Active Power (kW)"
    }
)

st.plotly_chart(fig2, use_container_width=True)


# --------------------------------------------------
# 12. GRAPH 3 - DAILY CONSUMPTION
# --------------------------------------------------

st.header("📉 3. Daily Electricity Consumption")

daily_avg = (
    hourly["Global_active_power"]
    .resample("D")
    .mean()
    .dropna()
    .reset_index()
)

daily_avg.columns = ["Date", "Global_active_power"]

fig3 = px.line(
    daily_avg,
    x="Date",
    y="Global_active_power",
    title="Daily Average Electricity Consumption"
)

fig3.update_layout(
    xaxis_title="Date",
    yaxis_title="Average Active Power (kW)"
)

st.plotly_chart(fig3, use_container_width=True)


# --------------------------------------------------
# 13. GRAPH 4 - CORRELATION HEATMAP
# --------------------------------------------------

st.header("🔥 4. Feature Correlation Heatmap")

correlation_data = hourly[BASE_FEATURES].corr()

fig4 = px.imshow(
    correlation_data,
    text_auto=".2f",
    aspect="auto",
    title="Correlation Between Electricity Features",
    color_continuous_scale="RdBu_r",
    zmin=-1,
    zmax=1
)

st.plotly_chart(fig4, use_container_width=True)


# --------------------------------------------------
# 14. GRAPH 5 - MODEL COMPARISON
# --------------------------------------------------

st.header("📊 5. Machine Learning Model Comparison")

metric_choice = st.selectbox(
    "Select evaluation metric",
    ["MAE", "MSE", "RMSE", "R2 Score"]
)

fig5 = px.bar(
    results,
    x="Model",
    y=metric_choice,
    color="Model",
    title=f"Model Comparison - {metric_choice}",
    text_auto=".4f"
)

st.plotly_chart(fig5, use_container_width=True)


# --------------------------------------------------
# 15. GRAPH 6 - ACTUAL VS PREDICTED
# --------------------------------------------------

st.header("📈 6. Actual vs Predicted Consumption")

# Safety check: ensure predictions exist and contain model results
if not predictions:

    st.warning(
        "No prediction results are available. "
        "Please check the model training section."
    )

else:

    comparison_model = st.selectbox(
        "Select model for Actual vs Predicted graph",
        list(predictions.keys()),
        key="comparison_model"
    )

    comparison_df = predictions[comparison_model].head(500)

    fig6 = go.Figure()

    fig6.add_trace(go.Scatter(
        x=comparison_df["Timestamp"],
        y=comparison_df["Actual"],
        mode="lines",
        name="Actual Consumption"
    ))

    fig6.add_trace(go.Scatter(
        x=comparison_df["Timestamp"],
        y=comparison_df["Predicted"],
        mode="lines",
        name="Predicted Consumption"
    ))

    fig6.update_layout(
        title=f"Actual vs Predicted - {comparison_model}",
        xaxis_title="Timestamp",
        yaxis_title="Global Active Power (kW)",
        height=500,
        hovermode="x unified"
    )

    st.plotly_chart(fig6, use_container_width=True)


# --------------------------------------------------
# 16. DOWNLOAD MODEL RESULTS
# --------------------------------------------------

st.header("⬇️ Download Results")

results_csv = results.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Model Evaluation CSV",
    data=results_csv,
    file_name="wattwise_model_evaluation.csv",
    mime="text/csv"
)

if predictions:

    download_model = st.selectbox(
        "Choose model for prediction results download",
        list(predictions.keys()),
        key="download_model"
    )

    prediction_csv = predictions[download_model].to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Actual vs Predicted CSV",
        data=prediction_csv,
        file_name="wattwise_actual_vs_predicted.csv",
        mime="text/csv"
    )


# --------------------------------------------------
# 17. FOOTER
# --------------------------------------------------

st.markdown("---")

st.markdown(
    "⚡ **WattWise** | Household Electricity Consumption "
    "Analysis and Prediction"
)

st.caption(
    "Educational machine learning project using the UCI "
    "Individual Household Electric Power Consumption dataset."
)
