"""Central settings. Change cities/dates here."""
from pathlib import Path

ROOT = Path(__file__).parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
MODELS = ROOT / "models"

CITIES = {  # name: (lat, lon)
    "Mumbai": (19.08, 72.88),
    "Pune": (18.52, 73.86),
    "Solapur": (17.66, 75.91),
    "Mangaluru": (12.91, 74.86),
    "Kochi": (9.93, 76.27),
}
START, END = "2010-01-01", "2025-12-31"

VARS = ["precipitation_sum", "temperature_2m_mean", "temperature_2m_max",
        "relative_humidity_2m_mean", "pressure_msl_mean",
        "wind_speed_10m_max", "cloud_cover_mean"]
TARGETS = ["precipitation_sum", "temperature_2m_mean", "relative_humidity_2m_mean",
           "pressure_msl_mean", "wind_speed_10m_max", "cloud_cover_mean"]
HORIZONS = [1, 3]                      # days ahead
TRAIN_END, VAL_END = "2021-12-31", "2023-12-31"   # test = after VAL_END

HEAVY_RAIN_MM = 64.5                   # IMD "heavy rainfall" per day
SAT_BBOX = (8.0, 68.0, 22.0, 80.0)     # lat_min, lon_min, lat_max, lon_max (west coast)
