import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from scipy.interpolate import RegularGridInterpolator
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression

st.set_page_config(
    page_title="SKY130 Gate Delay Predictor",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Single-Block Custom CSS (Light EDA Datasheet System) ---
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

        html, body, [class*="css"], .stApp {
            font-family: 'IBM Plex Sans', sans-serif;
            font-size: 13.5px;
            color: #14181F;
            font-variant-numeric: tabular-nums;
        }
        [data-testid="stDecoration"],
        .stAppDeployButton,
        [data-testid="stStatusWidget"] {
            display: none !important;
        }
        .block-container {
            padding: 16px 24px 24px 24px;
            max-width: 1440px;
        }
        section[data-testid="stSidebar"] {
            background-color: #F4F5F7;
            border-right: 1px solid #C9CED6;
        }
        section[data-testid="stSidebar"] .block-container {
            padding: 16px 16px 24px 16px;
        }
        .eda-header {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            border-bottom: 1px solid #C9CED6;
            padding-bottom: 8px;
            margin-bottom: 16px;
        }
        .eda-title {
            font-size: 16px;
            font-weight: 600;
            color: #14181F;
            margin: 0;
        }
        .eda-meta {
            font-size: 13px;
            color: #555F6D;
        }
        .eda-meta code {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 12.5px;
            color: #14181F;
            background: transparent;
            padding: 0;
        }
        .eda-section-label {
            font-size: 13px;
            font-weight: 600;
            color: #14181F;
            margin: 0 0 8px 0;
        }
        .timing-report {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 13px;
            line-height: 1.55;
            background-color: #F4F5F7;
            border: 1px solid #C9CED6;
            border-radius: 2px;
            padding: 12px 16px;
            color: #14181F;
            white-space: pre;
            overflow-x: auto;
            margin: 0;
        }
        .range-warn {
            background-color: #FFFAEB;
            border: 1px solid #B54708;
            border-radius: 2px;
            color: #93370D;
            padding: 8px 12px;
            font-size: 13px;
            margin-bottom: 12px;
        }
        .range-note {
            font-size: 12px;
            color: #555F6D;
            margin-top: -8px;
            margin-bottom: 8px;
        }
        .stButton > button,
        .stDownloadButton > button,
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        [data-testid="stDataFrame"] {
            border-radius: 2px !important;
            box-shadow: none !important;
        }
        .stDownloadButton > button {
            border: 1px solid #C9CED6;
            background-color: #F4F5F7;
            color: #14181F;
            font-size: 13px;
            padding: 4px 12px;
            height: 32px;
        }
        .stDownloadButton > button:hover {
            border-color: #0B4F8A;
            color: #0B4F8A;
            background-color: #FFFFFF;
        }
        button[data-baseweb="tab"] {
            font-size: 13.5px;
            padding: 8px 12px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

DATA_URL = "https://raw.githubusercontent.com/sourik-work/Gate-Delay-Predictor/main/week2/sky130_gate_delay.csv"


@st.cache_resource
def load_and_train():
    raw_df = pd.read_csv(DATA_URL)
    df = (
        raw_df.groupby(
            ["cell_type", "drive_strength", "rise_fall", "slew", "load"],
            as_index=False,
        )["delay"]
        .mean()
    )

    features = ["cell_type", "drive_strength", "rise_fall", "slew", "load"]
    preprocessor = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["cell_type", "rise_fall"]),
            ("num", StandardScaler(), ["drive_strength", "slew", "load"]),
        ]
    )

    models = {
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.1, random_state=42
        ),
        "Linear Regression": LinearRegression(),
    }

    trained_models = {}
    for name, reg in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", reg)])
        pipe.fit(df[features], df["delay"])
        trained_models[name] = pipe

    interpolators = {}
    grids = {}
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
        grids[keys] = (slews, loads, grid)

    return df, trained_models, interpolators, grids


df, trained_models, interpolators, grids = load_and_train()


# --- State Synchronization Callbacks (Slider <-> Numeric Input) ---
def sync_slew_from_slider():
    val = float(st.session_state["slew_slider"])
    st.session_state["slew_val"] = val
    st.session_state["slew_num"] = val


def sync_slew_from_num(lo: float, hi: float):
    val = float(st.session_state["slew_num"])
    st.session_state["slew_val"] = val
    st.session_state["slew_slider"] = min(max(val, lo), hi)


def sync_load_from_slider():
    val = float(st.session_state["load_slider"])
    st.session_state["load_val"] = val
    st.session_state["load_num"] = val


def sync_load_from_num(lo: float, hi: float):
    val = float(st.session_state["load_num"])
    st.session_state["load_val"] = val
    st.session_state["load_slider"] = min(max(val, lo), hi)


# --- Left Sidebar Controls ---
with st.sidebar:
    st.markdown('<div class="eda-section-label">Cell</div>', unsafe_allow_html=True)

    cell_types = sorted(df["cell_type"].unique().tolist())
    cell_type = st.selectbox(
        "Cell type",
        cell_types,
        index=cell_types.index("inv") if "inv" in cell_types else 0,
    )

    available_
