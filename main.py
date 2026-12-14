"""
Solar Energy Prediction System for the Gaza Strip.

Description:
    Collects hourly weather forecasts for the five governorates of the
    Gaza Strip, scores solar conditions, trains a model to predict solar
    radiation, and recommends the best hours for charging solar systems.

Data Source: Open-Meteo API (https://open-meteo.com)

Usage:
    python main.py              # live data from Open-Meteo
    python main.py --demo       # synthetic data (no internet needed)
    python main.py --days 3 --top-hours 5
"""

import argparse
import os
from typing import Dict, Tuple

import matplotlib

matplotlib.use("Agg")  # save figures without needing a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------

GAZA_AREAS: Dict[str, Tuple[float, float]] = {
    "North Gaza - Jabalia": (31.53, 34.47),
    "Gaza City": (31.50, 34.45),
    "Middle Area - Deir Al-Balah": (31.42, 34.35),
    "Khan Younis": (31.34, 34.30),
    "Rafah": (31.28, 34.25),
}

API_URL = "https://api.open-meteo.com/v1/forecast"
FORECAST_DAYS = 7
REFERENCE_RADIATION = 1000.0  # W/m2, clear-sky peak used for scoring
OUTPUT_WEATHER_FILE = "gaza_strip_weather.csv"
OUTPUT_PREDICTION_FILE = "solar_prediction_results.csv"
OUTPUT_PLOT_FILE = "solar_forecast.png"

FEATURES = [
    "hour_sin", "hour_cos", "temperature_2m",
    "cloud_cover", "precipitation", "latitude", "longitude",
]
TARGET = "shortwave_radiation"


# ----------------------------------------------------------------------
# 1. Data Collection
# ----------------------------------------------------------------------

def fetch_weather_data(latitude: float, longitude: float, days: int = FORECAST_DAYS) -> dict:
    """Fetch hourly forecast data from the Open-Meteo API."""
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": "temperature_2m,precipitation,cloud_cover,shortwave_radiation",
        "forecast_days": days,
        "timezone": "auto",  # hours in local time
    }
    response = requests.get(API_URL, params=params, timeout=30)
    response.raise_for_status()
    return response.json()


def generate_demo_data(latitude: float, longitude: float, days: int, seed: int) -> dict:
    """Create synthetic hourly data shaped like the API response (for testing)."""
    rng = np.random.default_rng(seed)
    times = pd.date_range("2026-12-14", periods=days * 24, freq="h")
    hours = times.hour.values

    cloud = np.clip(rng.normal(40, 30, len(times)), 0, 100)
    temperature = 16 + 6 * np.sin((hours - 9) / 24 * 2 * np.pi) + rng.normal(0, 1, len(times))
    precipitation = np.where(cloud > 85, rng.uniform(0, 2, len(times)), 0.0)
    daylight = np.clip(np.sin(np.pi * (hours - 6) / 11), 0, None)
    radiation = daylight * 650 * (1 - 0.75 * cloud / 100) + rng.normal(0, 10, len(times))

    return {"hourly": {
        "time": times.strftime("%Y-%m-%dT%H:%M").tolist(),
        "temperature_2m": temperature.round(1).tolist(),
        "precipitation": precipitation.round(2).tolist(),
        "cloud_cover": cloud.round(0).tolist(),
        "shortwave_radiation": np.clip(radiation, 0, None).round(1).tolist(),
    }}


def collect_gaza_weather_data(days: int = FORECAST_DAYS, demo: bool = False) -> pd.DataFrame:
    """Collect weather data for every Gaza Strip area into one DataFrame."""
    frames = []
    for i, (area, (lat, lon)) in enumerate(GAZA_AREAS.items()):
        data = generate_demo_data(lat, lon, days, seed=i) if demo else fetch_weather_data(lat, lon, days)
        df = pd.DataFrame(data["hourly"])
        df["area"] = area
        df["latitude"] = lat
        df["longitude"] = lon
        frames.append(df)
        print(f"Data collected for: {area}")
    return pd.concat(frames, ignore_index=True)


# ----------------------------------------------------------------------
# 2. Preprocessing and Feature Engineering
# ----------------------------------------------------------------------

def classify_solar(score: float) -> str:
    if score >= 75:
        return "Excellent"
    if score >= 50:
        return "Good"
    if score >= 25:
        return "Moderate"
    return "Poor"


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean data and add time features and a 0-100 solar score."""
    df = df.copy()
    df["time"] = pd.to_datetime(df["time"])
    df["hour"] = df["time"].dt.hour
    df["date"] = df["time"].dt.date

    numeric = ["temperature_2m", "precipitation", "cloud_cover", TARGET]
    df[numeric] = df[numeric].interpolate(limit_direction="both").fillna(0)

    # Cyclic encoding so hour 23 and hour 0 are close to each other.
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    # Solar score: 70% radiation (vs. clear-sky reference), 30% clear sky.
    df["solar_score"] = (
        df[TARGET] / REFERENCE_RADIATION * 70
        + (100 - df["cloud_cover"]) / 100 * 30
    ).clip(0, 100)
    # Night hours have no solar value regardless of cloud cover.
    df.loc[df[TARGET] <= 0, "solar_score"] = 0.0
    df["solar_quality"] = df["solar_score"].apply(classify_solar)
    return df


# ----------------------------------------------------------------------
# 3. Machine Learning Model
# ----------------------------------------------------------------------

def train_solar_model(df: pd.DataFrame):
    """
    Train a Random Forest to predict solar radiation.

    Uses a chronological split (first 80% of the timeline for training,
    last 20% for testing) so the test set is truly "future" data.
    """
    cutoff = df["time"].quantile(0.8)
    train, test = df[df["time"] <= cutoff], df[df["time"] > cutoff]

    model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(train[FEATURES], train[TARGET])

    predictions = np.clip(model.predict(test[FEATURES]), 0, None)
    metrics = {
        "MAE (W/m2)": mean_absolute_error(test[TARGET], predictions),
        "R2": r2_score(test[TARGET], predictions),
    }
    return model, metrics


# ----------------------------------------------------------------------
# 4. Recommendations
# ----------------------------------------------------------------------

def recommend_charging_hours(df: pd.DataFrame, model, top_hours: int = 4) -> pd.DataFrame:
    """For each area and day, pick the hours with the highest predicted radiation."""
    df = df.copy()
    df["predicted_radiation"] = np.clip(model.predict(df[FEATURES]), 0, None).round(1)

    best = (
        df[df["predicted_radiation"] > 0]
        .sort_values("predicted_radiation", ascending=False)
        .groupby(["area", "date"], sort=False)
        .head(top_hours)
        .sort_values(["area", "date", "hour"])
    )
    cols = ["area", "date", "hour", "predicted_radiation",
            "cloud_cover", "temperature_2m", "solar_score", "solar_quality"]
    return best[cols].reset_index(drop=True)


def plot_forecast(df: pd.DataFrame, model, path: str) -> None:
    """Plot average predicted radiation by hour of day for each area."""
    df = df.copy()
    df["predicted_radiation"] = np.clip(model.predict(df[FEATURES]), 0, None)
    hourly = df.groupby(["area", "hour"])["predicted_radiation"].mean().unstack(0)

    ax = hourly.plot(figsize=(10, 5), marker="o")
    ax.set_title("Average Predicted Solar Radiation by Hour - Gaza Strip")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Radiation (W/m2)")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Solar energy prediction for the Gaza Strip")
    parser.add_argument("--days", type=int, default=FORECAST_DAYS, help="forecast days (1-16)")
    parser.add_argument("--top-hours", type=int, default=4, help="best hours per day to recommend")
    parser.add_argument("--demo", action="store_true", help="use synthetic data (no internet)")
    parser.add_argument("--out-dir", default=".", help="folder for output files")
    # parse_known_args ignores extra arguments injected by Jupyter/Colab (e.g. -f kernel.json)
    args, _ = parser.parse_known_args()

    os.makedirs(args.out_dir, exist_ok=True)

    raw = collect_gaza_weather_data(args.days, demo=args.demo)
    df = preprocess_data(raw)
    df.to_csv(os.path.join(args.out_dir, OUTPUT_WEATHER_FILE), index=False)

    model, metrics = train_solar_model(df)
    print("\nModel performance on held-out (latest) data:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.3f}")

    results = recommend_charging_hours(df, model, args.top_hours)
    results.to_csv(os.path.join(args.out_dir, OUTPUT_PREDICTION_FILE), index=False)
    plot_forecast(df, model, os.path.join(args.out_dir, OUTPUT_PLOT_FILE))

    first_day = results["date"].min()
    print(f"\nBest charging hours on {first_day}:")
    for area, group in results[results["date"] == first_day].groupby("area"):
        hours = ", ".join(f"{h:02d}:00" for h in group["hour"])
        print(f"  {area}: {hours}")

    print(f"\nSaved files to '{args.out_dir}': "
          f"{OUTPUT_WEATHER_FILE}, {OUTPUT_PREDICTION_FILE}, {OUTPUT_PLOT_FILE}")


if __name__ == "__main__":
    main()
