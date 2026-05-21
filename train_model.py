import logging
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from pathlib import Path

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_PATH  = Path("data.csv")
MODEL_PATH = Path("model.pkl")

# ── Load ──────────────────────────────────────────────────────────────────────
log.info("Loading dataset from %s", DATA_PATH)
df = pd.read_csv(DATA_PATH)
log.info("Raw shape: %s", df.shape)

# ── Clean ─────────────────────────────────────────────────────────────────────
df = df.dropna()
log.info("Shape after dropping nulls: %s", df.shape)

# ── Feature Engineering ───────────────────────────────────────────────────────
log.info("Engineering features …")

df["rooms_per_household"] = (
    df["total_rooms"] / df["households"]
)

df["bedrooms_per_room"] = (
    df["total_bedrooms"] / df["total_rooms"]
)

df["population_per_household"] = (
    df["population"] / df["households"]
)

df["income_per_room"] = (
    df["median_income"] / df["total_rooms"].clip(lower=1)
)

# ── Encode ocean_proximity ───────────────────────────────────────────────────
log.info("Encoding ocean_proximity …")

df = pd.get_dummies(
    df,
    columns=["ocean_proximity"],
    prefix="ocean"
)

ocean_cols = [
    c for c in df.columns
    if c.startswith("ocean_")
]

# ── Define Features & Target ──────────────────────────────────────────────────
BASE_FEATURES = [
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
    "rooms_per_household",
    "bedrooms_per_room",
    "population_per_household",
    "income_per_room",
]

FEATURE_COLS = BASE_FEATURES + ocean_cols

TARGET = "median_house_value"

X = df[FEATURE_COLS]
y = df[TARGET]

log.info("Feature count: %d", len(FEATURE_COLS))

# ── Train / Test Split ────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)

log.info(
    "Train size: %d  |  Test size: %d",
    len(X_train),
    len(X_test),
)

# ── Model ─────────────────────────────────────────────────────────────────────
log.info("Training RandomForestRegressor …")

model = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    min_samples_leaf=4,
    random_state=42,
    n_jobs=-1,
)

model.fit(X_train, y_train)

# ── Feature Importance ────────────────────────────────────────────────────────
importance = pd.Series(
    model.feature_importances_,
    index=FEATURE_COLS,
)

log.info(
    "Top-5 features:\n%s",
    importance.nlargest(5).to_string()
)

# ── Save ──────────────────────────────────────────────────────────────────────
payload = {
    "model": model,
    "feature_cols": FEATURE_COLS,
    "ocean_cols": ocean_cols,
}

joblib.dump(payload, MODEL_PATH)

log.info("Model saved to %s", MODEL_PATH)