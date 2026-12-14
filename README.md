# Solar Energy Prediction System for the Gaza Strip

Collects hourly weather forecasts (Open-Meteo API) for five areas of the Gaza Strip,
scores solar conditions, trains a Random Forest to predict solar radiation,
and recommends the best hours each day for charging solar systems.

## Setup
    pip install -r requirements.txt

## Run
    python main.py                 # live data (needs internet)
    python main.py --demo          # synthetic data, for testing
    python main.py --days 3 --top-hours 5 --out-dir results

## Outputs
- `gaza_strip_weather.csv`: processed weather data and solar scores
- `solar_prediction_results.csv`: best charging hours per area and day
- `solar_forecast.png`: average predicted radiation by hour

## How it works
1. Fetch temperature, precipitation, cloud cover and shortwave radiation per area.
2. Build features (cyclic hour encoding) and a 0-100 solar score (Excellent / Good / Moderate / Poor).
3. Train a Random Forest on the first 80% of the timeline, test on the latest 20%.
4. Pick the top N hours per area and day by predicted radiation.
