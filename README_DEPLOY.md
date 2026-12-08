# WattWise — Interactive Electricity Consumption Predictor

## What it does
- Downloads the UCI Individual Household Electric Power Consumption dataset.
- Cleans and aggregates minute readings to hourly means.
- Trains Linear Regression, Decision Tree, and Random Forest models.
- Lets a user enter current electrical measurements and predict next-hour Global Active Power.
- Displays chronological holdout metrics.

## Run locally
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```
The app downloads the UCI dataset and trains the models on first launch. An internet connection is required. Subsequent reruns use Streamlit's resource cache while the app process remains active.

## Deploy on Streamlit Community Cloud
1. Create a GitHub account and sign in.
2. Create a new public GitHub repository (for example `wattwise-electricity-predictor`).
3. Upload `streamlit_app.py` and `requirements.txt` to the repository root.
4. Open https://share.streamlit.io/ and sign in with GitHub.
5. Choose **Create app**, select the repository, branch `main`, and entrypoint `streamlit_app.py`.
6. Click **Deploy**. Wait for the app to install dependencies, download the dataset, and train the models.
7. Share the resulting `https://....streamlit.app` URL.

## Input units and meaning
- Global active power: kW
- Global reactive power: kW
- Voltage: V
- Global intensity: A
- Sub-metering 1/2/3: Wh
- Lag values: previous hourly Global active power in kW
- Calendar fields: target hour, target weekday (Monday=0), and target month

The forecast is one hour ahead. The app asks for current-hour measurements and predicts next-hour Global Active Power. This is a student demonstration, not a certified energy management or billing system.
