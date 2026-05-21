import streamlit as st
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="California House Price Predictor",
    page_icon="🏠",
    layout="wide",
)

# ── Load Model & Data (cached) ────────────────────────────────────────────────
@st.cache_resource
def load_model():
    payload = joblib.load("model.pkl")
    return payload["model"], payload["feature_cols"], payload["ocean_cols"], payload.get("metrics", {})

@st.cache_data
def load_data():
    return pd.read_csv("data.csv")

model, FEATURE_COLS, ocean_cols, metrics = load_model()
df = load_data()

# ── Derive all possible ocean categories from feature_cols ────────────────────
# e.g. "ocean_NEAR BAY" → "NEAR BAY"
ALL_OCEAN_CATS = sorted([c.replace("ocean_", "", 1) for c in ocean_cols])

# ── Header ────────────────────────────────────────────────────────────────────
st.title("🏠 California House Price Predictor")
st.caption("Powered by a Random Forest trained on the California Housing dataset")

# Show training metrics in the header row
if metrics:
    c1, c2, c3 = st.columns(3)
    c1.metric("Test MAE",  f"${metrics.get('test_mae', 0):,.0f}")
    c2.metric("Test R²",   f"{metrics.get('test_r2',  0):.4f}")
    c3.metric("CV MAE",    f"${metrics.get('cv_mae',  0):,.0f}")

st.divider()

# ── Sidebar — User Inputs ─────────────────────────────────────────────────────
st.sidebar.header("🔧 House Details")

with st.sidebar:
    st.subheader("Location")
    longitude = st.number_input("Longitude", value=-122.23, min_value=-180.0, max_value=180.0, step=0.01)
    latitude  = st.number_input("Latitude",  value=37.88,  min_value=-90.0,  max_value=90.0,  step=0.01)

    st.subheader("Property")
    housing_median_age = st.slider("Housing Median Age (years)", 1, 100, 20)
    total_rooms        = st.number_input("Total Rooms",    min_value=1,   value=1000, step=10)
    total_bedrooms     = st.number_input("Total Bedrooms", min_value=1,   value=200,  step=5)
    ocean_proximity    = st.selectbox("Ocean Proximity", ALL_OCEAN_CATS)

    st.subheader("Neighbourhood")
    population  = st.number_input("Population",  min_value=1,   value=500,  step=10)
    households  = st.number_input("Households",  min_value=1,   value=300,  step=5)
    median_income = st.number_input("Median Income (×$10k)", min_value=0.5, max_value=15.0, value=3.5, step=0.1)

    predict_btn = st.button("🔮 Predict House Price", use_container_width=True, type="primary")

# ── Input Validation ──────────────────────────────────────────────────────────
errors = []
if total_bedrooms > total_rooms:
    errors.append("Total bedrooms cannot exceed total rooms.")
if households > population:
    errors.append("Households cannot exceed population.")
if not (-124.5 <= longitude <= -114.0):
    errors.append("Longitude seems outside California (~-124.5 to -114.0).")
if not (32.5 <= latitude <= 42.0):
    errors.append("Latitude seems outside California (~32.5 to 42.0).")

# ── Prediction ────────────────────────────────────────────────────────────────
if predict_btn:
    if errors:
        for e in errors:
            st.error(f"⚠️ {e}")
    else:
        # Derived features
        rooms_per_hh      = total_rooms    / households
        bedrooms_per_room = total_bedrooms / total_rooms
        pop_per_hh        = population     / households
        income_per_room   = median_income  / max(total_rooms, 1)

        # Build base row
        row = {
            "longitude":               longitude,
            "latitude":                latitude,
            "housing_median_age":      housing_median_age,
            "total_rooms":             total_rooms,
            "total_bedrooms":          total_bedrooms,
            "population":              population,
            "households":              households,
            "median_income":           median_income,
            "rooms_per_household":     rooms_per_hh,
            "bedrooms_per_room":       bedrooms_per_room,
            "population_per_household": pop_per_hh,
            "income_per_room":         income_per_room,
        }
        # One-hot ocean_proximity
        for cat in ALL_OCEAN_CATS:
            row[f"ocean_{cat}"] = 1 if cat == ocean_proximity else 0

        X_input = pd.DataFrame([row])[FEATURE_COLS]
        prediction = model.predict(X_input)[0]

        # Prediction interval via individual trees
        tree_preds = np.array([t.predict(X_input)[0] for t in model.estimators_])
        low  = np.percentile(tree_preds, 10)
        high = np.percentile(tree_preds, 90)

        st.success(f"### 🏡 Estimated Price: **${prediction:,.0f}**")
        st.info(f"80% prediction interval: **${low:,.0f}** – **${high:,.0f}**")

        # Derived feature summary
        with st.expander("📊 Derived feature values used"):
            summary = pd.DataFrame({
                "Feature": ["Rooms / Household", "Bedrooms / Room", "Population / Household", "Income / Room"],
                "Value":   [f"{rooms_per_hh:.2f}", f"{bedrooms_per_room:.2f}", f"{pop_per_hh:.2f}", f"{income_per_room:.4f}"],
            })
            st.table(summary)

st.divider()

# ── Tabs — Visualisations ─────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📋 Dataset", "📈 Price Distribution", "🔥 Correlation", "🌊 Ocean Proximity"])

with tab1:
    st.subheader("Dataset Preview")
    st.dataframe(df.head(100), use_container_width=True)
    st.caption(f"Full dataset: {len(df):,} rows × {df.shape[1]} columns")

with tab2:
    st.subheader("House Price Distribution")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(df["median_house_value"].dropna(), bins=60, color="#4C72B0", edgecolor="white", linewidth=0.4)
    ax.axvline(df["median_house_value"].median(), color="tomato", linestyle="--", label=f"Median: ${df['median_house_value'].median():,.0f}")
    ax.set_xlabel("Median House Value ($)")
    ax.set_ylabel("Count")
    ax.legend()
    ax.set_title("Distribution of House Prices")
    st.pyplot(fig)
    plt.close(fig)

with tab3:
    st.subheader("Correlation Heatmap")
    numeric_df = df.select_dtypes(include="number")
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        numeric_df.corr(),
        annot=True, fmt=".2f",
        cmap="coolwarm", center=0,
        linewidths=0.5, ax=ax,
    )
    ax.set_title("Feature Correlations")
    st.pyplot(fig)
    plt.close(fig)

with tab4:
    st.subheader("Median House Value by Ocean Proximity")
    ocean_stats = (
        df.groupby("ocean_proximity")["median_house_value"]
        .median()
        .sort_values(ascending=False)
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(ocean_stats["ocean_proximity"], ocean_stats["median_house_value"], color="#4C72B0")
    ax.bar_label(bars, fmt="$%.0f", padding=4)
    ax.set_xlabel("Median House Value ($)")
    ax.set_title("Median Price by Ocean Proximity")
    ax.invert_yaxis()
    st.pyplot(fig)
    plt.close(fig)
    
    # ── Footer ───────────────────────────────────────────────────────────────────
st.divider()

st.markdown(
    """
    <div style='text-align: center; padding: 15px;'>
        <h3 style='color:#00BFFF;'>
            🏠 Yugveer's House Prediction Model
        </h3>
    </div>
    """,
    unsafe_allow_html=True
)