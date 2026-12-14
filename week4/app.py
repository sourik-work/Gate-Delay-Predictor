import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="SKY130 Gate Delay Predictor", layout="centered")

st.title("SKY130 Standard-Cell Gate Delay Predictor")
st.caption("Typical Corner (tt_025C_1v80) • ML Regression vs. 2D Bilinear NLDM Table Interpolation")

DATA_URL = "https://raw.githubusercontent.com/sourik-work/Gate-Delay-Predictor/main/week2/sky130_gate_delay.csv"

@st.cache_resource
def load_and_train():
    raw_df = pd.read_csv(DATA_URL)
    df = (
        raw_df.groupby(["cell_type", "drive_strength", "rise_fall", "slew", "load"], as_index=False)["delay"]
        .mean()
    )

    features = ["cell_type", "drive_strength", "rise_fall", "slew", "load"]
    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["cell_type", "rise_fall"]),
        ("num", StandardScaler(), ["drive_strength", "slew", "load"]),
    ])

    models = {
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, random_state=42),
        "Linear Regression": LinearRegression(),
    }

    trained_models = {}
    for name, reg in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", reg)])
        pipe.fit(df[features], df["delay"])
        trained_models[name] = pipe

    # Build 2D bilinear interpolators from the 7x7 lookup tables
    interpolators = {}
    for keys, group in df.groupby(["cell_type", "drive_strength", "rise_fall"]):
        slews = np.sort(group["slew"].unique())
        loads = np.sort(group["load"].unique())
        grid = (
            group.pivot(index="slew", columns="load", values="delay")
            .loc[slews, loads]
            .values
        )
        interpolators[keys] = RegularGridInterpolator(
            (slews, loads), grid, method="linear", bounds_error=False, fill_value=None
        )

    return df, trained_models, interpolators

df, trained_models, interpolators = load_and_train()

# --- User Inputs ---
st.subheader("1. Configure Gate & Operating Point")
col1, col2, col3 = st.columns(3)

cell_types = sorted(df["cell_type"].unique().tolist())
with col1:
    cell_type = st.selectbox("Cell Type", cell_types, index=cell_types.index("inv") if "inv" in cell_types else 0)

available_drives = sorted(df[df["cell_type"] == cell_type]["drive_strength"].unique().tolist())
with col2:
    drive_strength = st.selectbox("Drive Strength", available_drives)

with col3:
    rise_fall = st.radio("Transition", ["rise", "fall"], horizontal=True)

subset = df[
    (df["cell_type"] == cell_type)
    & (df["drive_strength"] == drive_strength)
    & (df["rise_fall"] == rise_fall)
]
slew_min, slew_max = float(subset["slew"].min()), float(subset["slew"].max())
load_min, load_max = float(subset["load"].min()), float(subset["load"].max())

col4, col5 = st.columns(2)
with col4:
    slew = st.slider(
        "Input Slew (ns)",
        min_value=slew_min,
        max_value=slew_max,
        value=round((slew_min + slew_max) / 2, 4),
        step=round((slew_max - slew_min) / 100, 5),
        format="%.4f",
    )
with col5:
    load = st.slider(
        "Output Load (pF)",
        min_value=load_min,
        max_value=load_max,
        value=round((load_min + load_max) / 2, 4),
        step=round((load_max - load_min) / 100, 5),
        format="%.4f",
    )

# --- Predictions ---
query_df = pd.DataFrame([{
    "cell_type": cell_type,
    "drive_strength": drive_strength,
    "rise_fall": rise_fall,
    "slew": slew,
    "load": load,
}])

rf_ns = float(trained_models["Random Forest"].predict(query_df)[0])
gb_ns = float(trained_models["Gradient Boosting"].predict(query_df)[0])
lr_ns = float(trained_models["Linear Regression"].predict(query_df)[0])
interp_ns = float(interpolators[(cell_type, drive_strength, rise_fall)]([[slew, load]])[0])

st.subheader("2. Predicted Propagation Delay")
m1, m2, m3 = st.columns(3)
m1.metric("Random Forest (ML)", f"{rf_ns * 1000:.2f} ps", f"{rf_ns:.4f} ns")
m2.metric("Bilinear Table Baseline", f"{interp_ns * 1000:.2f} ps", f"{interp_ns:.4f} ns")
diff_ps = (rf_ns - interp_ns) * 1000
m3.metric("ML vs. Table Delta", f"{diff_ps:+.2f} ps")

with st.expander("Compare All Models at This Operating Point"):
    comp_table = pd.DataFrame([
        {"Method": "2D Bilinear Interpolation (Reference)", "Delay (ns)": round(interp_ns, 5), "Delay (ps)": round(interp_ns * 1000, 2)},
        {"Method": "Random Forest Regressor", "Delay (ns)": round(rf_ns, 5), "Delay (ps)": round(rf_ns * 1000, 2)},
        {"Method": "Gradient Boosting Regressor", "Delay (ns)": round(gb_ns, 5), "Delay (ps)": round(gb_ns * 1000, 2)},
        {"Method": "Linear Regression", "Delay (ns)": round(lr_ns, 5), "Delay (ps)": round(lr_ns * 1000, 2)},
    ])
    st.dataframe(comp_table, use_container_width=True, hide_index=True)

# --- Delay vs Load Curve ---
st.subheader(f"3. Delay vs. Load Curve ({cell_type}_{drive_strength}, {rise_fall}, slew = {slew:.3f} ns)")
load_sweep = np.linspace(load_min, load_max, 50)
sweep_df = pd.DataFrame({
    "cell_type": [cell_type] * 50,
    "drive_strength": [drive_strength] * 50,
    "rise_fall": [rise_fall] * 50,
    "slew": [slew] * 50,
    "load": load_sweep,
})

rf_curve = trained_models["Random Forest"].predict(sweep_df) * 1000
interp_curve = interpolators[(cell_type, drive_strength, rise_fall)](np.column_stack([[slew] * 50, load_sweep])) * 1000

fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(load_sweep, interp_curve, "k--", lw=1.8, label="Bilinear Table Interpolation")
ax.plot(load_sweep, rf_curve, color="#1f77b4", lw=2, label="Random Forest Prediction")
ax.scatter([load], [rf_ns * 1000], color="#d62728", zorder=5, s=60, label="Selected Operating Point")
ax.set_xlabel("Output Load Capacitance (pF)")
ax.set_ylabel("Propagation Delay (ps)")
ax.grid(True, alpha=0.3)
ax.legend()
st.pyplot(fig)
