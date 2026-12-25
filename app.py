"""Streamlit dashboard for the Wildfire Risk Prediction System.

The model estimates whether NASA FIRMS recorded a detection for a supported
0.5-degree grid cell on a selected day. It is an educational estimate, not a
calibrated real-wildfire probability or an emergency warning.

Run from the project root:
    streamlit run app.py
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parent
DATASET_FILE = PROJECT_DIR / "data" / "processed" / "fire_weather_dataset_2023_2025.csv"
GRID_FILE = PROJECT_DIR / "data" / "processed" / "selected_grid_cells.csv"
MODEL_FILE = PROJECT_DIR / "models" / "wildfire_risk_model.joblib"
METRICS_FILE = PROJECT_DIR / "models" / "model_evaluation_2025.txt"
IMPORTANCE_FILE = PROJECT_DIR / "models" / "feature_importance.csv"

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
TIMEZONE = "America/Los_Angeles"
FORECAST_DAYS = 8  # current day plus next seven calendar days
HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "precipitation",
]
FEATURE_COLUMNS = [
    "grid_lat",
    "grid_lon",
    "temperature_2m_mean",
    "temperature_2m_max",
    "relative_humidity_2m_mean",
    "wind_speed_10m_mean",
    "wind_speed_10m_max",
    "precipitation_sum",
    "month",
    "day_of_year",
]

st.set_page_config(
    page_title="Wildfire Risk Prediction System",
    page_icon="🔥",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    if not DATASET_FILE.exists():
        raise FileNotFoundError(
            "Training dataset not found. Expected: "
            "data/processed/fire_weather_dataset_2023_2025.csv"
        )
    data = pd.read_csv(DATASET_FILE)
    required = {
        "grid_id",
        "grid_lat",
        "grid_lon",
        "date",
        "temperature_2m_mean",
        "temperature_2m_max",
        "relative_humidity_2m_mean",
        "wind_speed_10m_mean",
        "wind_speed_10m_max",
        "precipitation_sum",
        "fire_detections",
        "frp_sum",
        "frp_max",
        "fire_detected",
        "month",
        "day_of_year",
    }
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Training dataset is missing columns: {sorted(missing)}")
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    if data["date"].isna().any():
        raise ValueError("Some dates in the training dataset could not be parsed.")
    data["fire_detected"] = pd.to_numeric(data["fire_detected"], errors="coerce")
    if data["fire_detected"].isna().any():
        raise ValueError("The fire_detected target contains missing/non-numeric values.")
    return data


@st.cache_data(show_spinner=False)
def load_locations() -> pd.DataFrame:
    if not GRID_FILE.exists():
        raise FileNotFoundError(
            "Selected locations file not found. Expected: "
            "data/processed/selected_grid_cells.csv"
        )
    cells = pd.read_csv(GRID_FILE)
    required = {"grid_id", "grid_lat", "grid_lon"}
    missing = required.difference(cells.columns)
    if missing:
        raise ValueError(f"Selected locations file is missing columns: {sorted(missing)}")
    cells = cells.drop_duplicates("grid_id").reset_index(drop=True)
    if cells.empty:
        raise ValueError("No supported grid locations were found.")
    return cells


@st.cache_resource(show_spinner="Loading the trained model (first load may take a little time)...")
def load_model_bundle() -> dict[str, Any]:
    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            "Trained model not found. Run python train_model.py first."
        )
    bundle = joblib.load(MODEL_FILE)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError("The saved model file does not contain the expected model bundle.")
    if bundle.get("feature_columns") != FEATURE_COLUMNS:
        raise ValueError(
            "Saved model feature columns do not match app.py. Check train_model.py."
        )
    return bundle


def get_allowed_dates() -> tuple[date, date]:
    today_california = datetime.now(ZoneInfo(TIMEZONE)).date()
    return today_california + timedelta(days=1), today_california + timedelta(days=7)


def fetch_daily_weather(latitude: float, longitude: float, selected_date: date) -> dict[str, float]:
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": ",".join(HOURLY_VARIABLES),
        "forecast_days": FORECAST_DAYS,
        "timezone": TIMEZONE,
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",
    }

    try:
        response = requests.get(FORECAST_URL, params=params, timeout=60)
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not retrieve the weather forecast: {exc}") from exc
    except ValueError as exc:
        raise RuntimeError("Open-Meteo returned an invalid JSON response.") from exc

    if payload.get("error"):
        raise RuntimeError(payload.get("reason", "Open-Meteo reported an API error."))

    hourly = payload.get("hourly") or {}
    times = hourly.get("time") or []
    if not times:
        raise RuntimeError("The forecast response did not contain hourly timestamps.")

    hourly_data: dict[str, Any] = {"time": times}
    for variable in HOURLY_VARIABLES:
        values = hourly.get(variable)
        if values is None or len(values) != len(times):
            raise RuntimeError(f"Forecast response is missing a complete '{variable}' series.")
        hourly_data[variable] = pd.to_numeric(pd.Series(values), errors="coerce")

    hourly_df = pd.DataFrame(hourly_data)
    parsed_times = pd.to_datetime(hourly_df["time"], errors="coerce")
    selected_day = hourly_df.loc[parsed_times.dt.date == selected_date].copy()

    if selected_day.empty:
        raise RuntimeError(
            f"No forecast records were returned for {selected_date}. Select a nearer date."
        )
    if len(selected_day) < 20:
        raise RuntimeError(
            f"Only {len(selected_day)} hourly readings were returned. "
            "At least 20 are needed to form a daily weather summary."
        )
    if selected_day[HOURLY_VARIABLES].isna().any().any():
        raise RuntimeError("The forecast contains missing hourly weather values for this date.")

    return {
        "temperature_2m_mean": float(selected_day["temperature_2m"].mean()),
        "temperature_2m_max": float(selected_day["temperature_2m"].max()),
        "relative_humidity_2m_mean": float(selected_day["relative_humidity_2m"].mean()),
        "wind_speed_10m_mean": float(selected_day["wind_speed_10m"].mean()),
        "wind_speed_10m_max": float(selected_day["wind_speed_10m"].max()),
        "precipitation_sum": float(selected_day["precipitation"].sum()),
    }


def make_prediction(
    bundle: dict[str, Any], cell: pd.Series, selected_date: date, weather: dict[str, float]
) -> dict[str, Any]:
    input_values: dict[str, float | int] = {
        "grid_lat": float(cell["grid_lat"]),
        "grid_lon": float(cell["grid_lon"]),
        **weather,
        "month": selected_date.month,
        "day_of_year": selected_date.timetuple().tm_yday,
    }
    input_df = pd.DataFrame([input_values], columns=FEATURE_COLUMNS)
    model = bundle["model"]
    predicted_class = int(model.predict(input_df)[0])
    probabilities = model.predict_proba(input_df)[0]
    classes = list(model.classes_)
    if 1 not in classes:
        raise RuntimeError("The trained model does not contain class 1 (FIRMS detection).")
    detection_score = float(probabilities[classes.index(1)])
    return {
        "predicted_class": predicted_class,
        "detection_score": detection_score,
        "weather": weather,
        "grid_id": str(cell["grid_id"]),
        "latitude": float(cell["grid_lat"]),
        "longitude": float(cell["grid_lon"]),
        "date": selected_date.isoformat(),
        "selection_key": f"{cell['grid_id']}|{selected_date.isoformat()}",
    }


def show_prediction_tab(cells: pd.DataFrame) -> None:
    st.subheader("Future FIRMS Detection Estimate")
    st.write(
        "Choose one of the 80 grid cells used for model training and a date in the "
        "next seven days. The app will fetch the weather forecast and estimate the "
        "chance of a NASA FIRMS detection label for that grid-cell/day."
    )

    first_date, last_date = get_allowed_dates()
    labels = [
        f"{row.grid_id}  |  {row.grid_lat:.2f}, {row.grid_lon:.2f}"
        for row in cells.itertuples(index=False)
    ]

    left, right = st.columns([1.35, 1])
    with left:
        selected_index = st.selectbox(
            "Select a supported location",
            options=list(range(len(cells))),
            format_func=lambda index: labels[index],
        )
    with right:
        selected_date = st.date_input(
            "Select future date (California local date)",
            value=first_date,
            min_value=first_date,
            max_value=last_date,
            format="YYYY-MM-DD",
        )

    st.caption(f"Available forecast dates: {first_date.isoformat()} to {last_date.isoformat()}")
    selected_cell = cells.iloc[int(selected_index)]
    current_selection_key = f"{selected_cell['grid_id']}|{selected_date.isoformat()}"

    if st.button("Predict FIRMS Detection", type="primary", width="stretch"):
        try:
            with st.spinner("Getting weather forecast and running the model..."):
                weather = fetch_daily_weather(
                    float(selected_cell["grid_lat"]),
                    float(selected_cell["grid_lon"]),
                    selected_date,
                )
                bundle = load_model_bundle()
                result = make_prediction(bundle, selected_cell, selected_date, weather)
                st.session_state["last_prediction"] = result
        except Exception as exc:  # show actionable errors to the user
            st.error(f"Prediction could not be completed: {exc}")
            st.session_state.pop("last_prediction", None)

    result = st.session_state.get("last_prediction")
    if result and result.get("selection_key") != current_selection_key:
        result = None
    if result:
        st.divider()
        st.subheader("Prediction Result")
        st.caption(
            f"{result['date']}  •  {result['grid_id']}  •  "
            f"{result['latitude']:.2f}, {result['longitude']:.2f}"
        )

        metric_left, metric_right = st.columns(2)
        if result["predicted_class"] == 1:
            metric_left.warning("Model prediction: FIRMS detection (1)")
        else:
            metric_left.info("Model prediction: No FIRMS detection (0)")
        metric_right.metric(
            "Model-estimated FIRMS-detection score",
            f"{result['detection_score'] * 100:.1f}%",
        )

        st.markdown("**Forecast weather for the selected day**")
        weather = result["weather"]
        weather_metrics = [
            ("Mean temperature", f"{weather['temperature_2m_mean']:.1f} °C"),
            ("Maximum temperature", f"{weather['temperature_2m_max']:.1f} °C"),
            ("Mean humidity", f"{weather['relative_humidity_2m_mean']:.1f} %"),
            ("Mean wind speed", f"{weather['wind_speed_10m_mean']:.1f} km/h"),
            ("Maximum wind speed", f"{weather['wind_speed_10m_max']:.1f} km/h"),
            ("Precipitation total", f"{weather['precipitation_sum']:.1f} mm"),
        ]
        for start in range(0, len(weather_metrics), 3):
            weather_cols = st.columns(3)
            for column, (label, value) in zip(weather_cols, weather_metrics[start : start + 3]):
                column.metric(label, value)

        st.info(
            "Interpretation: this score is the model's estimate for the NASA FIRMS "
            "detection label, not a calibrated probability of a real wildfire. "
            "A 0 label means no FIRMS detection was recorded in the training data; "
            "it does not prove that no fire occurred. This is an educational prototype, "
            "not an emergency warning system."
        )


def show_historical_tab(data: pd.DataFrame) -> None:
    st.subheader("Historical Fire and Weather Analysis")
    total_rows = len(data)
    total_cells = data["grid_id"].nunique()
    detection_cell_days = int(data["fire_detected"].sum())
    no_detection_days = total_rows - detection_cell_days

    a, b, c, d = st.columns(4)
    a.metric("Grid-cell/day records", f"{total_rows:,}")
    b.metric("Selected grid cells", f"{total_cells:,}")
    c.metric("FIRMS detection cell-days", f"{detection_cell_days:,}")
    d.metric("No-detection cell-days", f"{no_detection_days:,}")

    chart_data = data.copy()
    chart_data["year"] = chart_data["date"].dt.year
    chart_data["month_label"] = chart_data["date"].dt.month

    st.markdown("#### FIRMS detection cell-days by year")
    yearly = (
        chart_data.groupby("year", as_index=False)["fire_detected"]
        .sum()
        .rename(columns={"fire_detected": "Detection cell-days"})
        .set_index("year")
    )
    st.bar_chart(
        yearly,
        y="Detection cell-days",
        x_label="Year",
        y_label="Grid-cell/day records with a FIRMS detection",
        alt="FIRMS detection cell-days in each year across the 80 selected grid cells.",
    )

    st.markdown("#### FIRMS detection cell-days by calendar month")
    monthly = (
        chart_data.groupby("month_label", as_index=False)["fire_detected"]
        .sum()
        .rename(columns={"fire_detected": "Detection cell-days"})
        .set_index("month_label")
    )
    monthly.index.name = "Month"
    st.bar_chart(
        monthly,
        y="Detection cell-days",
        x_label="Calendar month",
        y_label="Grid-cell/day records with a FIRMS detection",
        alt="FIRMS detection cell-days by calendar month across the 80 selected grid cells.",
    )

    st.markdown("#### Average weather conditions by month")
    weather_by_month = (
        chart_data.groupby("month_label")[
            ["temperature_2m_mean", "relative_humidity_2m_mean", "wind_speed_10m_mean"]
        ]
        .mean()
        .rename(
            columns={
                "temperature_2m_mean": "Mean temperature (°C)",
                "relative_humidity_2m_mean": "Mean relative humidity (%)",
                "wind_speed_10m_mean": "Mean wind speed (km/h)",
            }
        )
    )
    weather_by_month.index.name = "Month"
    st.line_chart(
        weather_by_month,
        x_label="Calendar month",
        alt="Mean temperature, relative humidity and wind speed by calendar month.",
    )

    st.caption(
        "Charts count grid-cell/day records within the 80 selected cells. They are not "
        "counts of unique real-world wildfire incidents."
    )


def show_model_tab() -> None:
    st.subheader("Model Performance — Cross-validation and Holdout Tests")
    if METRICS_FILE.exists():
        report = METRICS_FILE.read_text(encoding="utf-8")
        st.code(report, language="text")
    else:
        st.warning("Model evaluation report not found. Run python train_model.py first.")

    if IMPORTANCE_FILE.exists():
        importance = pd.read_csv(IMPORTANCE_FILE)
        if {"feature", "importance"}.issubset(importance.columns):
            st.markdown("#### Feature importance (highest to lowest)")
            readable_names = {
                "grid_lat": "Grid latitude",
                "grid_lon": "Grid longitude",
                "temperature_2m_mean": "Mean temperature",
                "temperature_2m_max": "Maximum temperature",
                "relative_humidity_2m_mean": "Mean relative humidity",
                "wind_speed_10m_mean": "Mean wind speed",
                "wind_speed_10m_max": "Maximum wind speed",
                "precipitation_sum": "Total precipitation",
                "month": "Month",
                "day_of_year": "Day of year",
            }
            plot_data = importance.copy()
            plot_data["feature"] = plot_data["feature"].map(readable_names).fillna(plot_data["feature"])
            plot_data = plot_data.sort_values("importance", ascending=True)
            plot_data = plot_data.rename(
                columns={"feature": "Feature", "importance": "Importance"}
            )

            # Matplotlib barh explicitly places feature names on the Y-axis
            # and importance scores on the X-axis. Sorting ascending puts the
            # most important feature at the top of the horizontal chart.
            fig, ax = plt.subplots(figsize=(10, max(5, 0.55 * len(plot_data))))
            ax.barh(plot_data["Feature"], plot_data["Importance"])
            ax.set_xlabel("Importance score")
            ax.set_ylabel("Feature")
            ax.set_title("Random Forest feature importance")
            ax.grid(axis="x", linestyle="--", alpha=0.35)
            ax.set_axisbelow(True)
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)
    else:
        st.warning("Feature importance file not found.")

    st.info(
        "Model selection uses a stratified split and 5-fold cross-validation on "
        "2023–2024. The final saved Pipeline is refitted on all 2023–2024 data and "
        "evaluated on the separate chronological 2025 holdout. Results apply only "
        "to the selected grid cells and study-area bounding box."
    )


def main() -> None:
    st.title("🔥 Wildfire Risk Prediction System")
    st.caption("NASA FIRMS historical detections + Open-Meteo weather forecasts + Random Forest")
    st.warning(
        "Educational prototype only. The model estimates a NASA FIRMS detection label; "
        "it is not a calibrated real-wildfire probability and must not be used for "
        "emergency or safety decisions."
    )

    try:
        data = load_dataset()
        cells = load_locations()
    except Exception as exc:
        st.error(f"Dashboard data could not be loaded: {exc}")
        st.write(
            "Check that the processed dataset and selected grid files exist under "
            "the project's data/processed folder."
        )
        st.stop()

    tab_prediction, tab_history, tab_model = st.tabs(
        ["Future Prediction", "Historical EDA", "Model Performance"]
    )
    with tab_prediction:
        show_prediction_tab(cells)
    with tab_history:
        show_historical_tab(data)
    with tab_model:
        show_model_tab()

    st.divider()
    st.caption(
        "Study area: California-region rectangular bounding box, not an exact state polygon. "
        "Predictions are supported only for the 80 locations included in model training."
    )


if __name__ == "__main__":
    main()
