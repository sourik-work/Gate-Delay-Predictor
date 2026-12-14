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
        header[data-testid="stHeader"],
        [data-testid="stDecoration"],
        .stAppDeployButton,
        [data-testid="stStatusWidget"] {
            display: none !important;
        }
        .block-container {
            padding: 14px 24px 20px 24px;
            max-width: 1440px;
        }
        section[data-testid="stSidebar"] {
            background-color: #F4F5F7;
            border-right: 1px solid #C9CED6;
        }
        section[data-testid="stSidebar"] .block-container {
            padding: 16px 16px 20px 16px;
        }
        .eda-header {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            border-bottom: 1px solid #C9CED6;
            padding-bottom: 10px;
            margin-bottom: 16px;
        }
        .eda-title {
            font-size: 17px;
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
        .sb-section {
            font-size: 12.5px;
            font-weight: 600;
            color: #555F6D;
            margin: 0 0 8px 0;
        }
        .sb-footer {
            font-size: 12px;
            color: #555F6D;
            margin-top: 12px;
        }
        .range-note {
            font-size: 12px;
            color: #555F6D;
            margin-top: -6px;
            margin-bottom: 10px;
        }
        .eda-panel-gray {
            background-color: #F4F5F7;
            border: 1px solid #C9CED6;
            border-radius: 2px;
            padding: 12px 16px;
            min-height: 196px;
        }
        .eda-panel-white {
            background-color: #FFFFFF;
            border: 1px solid #C9CED6;
            border-radius: 2px;
            padding: 12px 16px;
            min-height: 196px;
        }
        .panel-title {
            font-size: 12.5px;
            font-weight: 600;
            color: #555F6D;
            margin-bottom: 10px;
        }
        .timing-grid {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 12.5px;
            line-height: 1.62;
            color: #14181F;
        }
        .tr-row {
            display: grid;
            grid-template-columns: 112px 1fr;
            gap: 8px;
        }
        .tr-k {
            color: #555F6D;
        }
        .tr-v {
            color: #14181F;
        }
        table.eda-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 13px;
            color: #14181F;
            font-variant-numeric: tabular-nums;
        }
        table.eda-table th {
            background-color: #F4F5F7;
            color: #14181F;
            font-weight: 600;
            text-align: left;
            padding: 6px 10px;
            border: 1px solid #C9CED6;
        }
        table.eda-table td {
            padding: 6px 10px;
            border: 1px solid #C9CED6;
            background-color: #FFFFFF;
        }
        table.eda-table th.num,
        table.eda-table td.num {
            text-align: right;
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
        [data-testid="stVerticalBlockBorderWrapper"] {
            border: 1px solid #C9CED6 !important;
            border-radius: 2px !important;
            background-color: #FFFFFF !important;
            box-shadow: none !important;
        }
        .stButton > button,
        .stDownloadButton > button,
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div {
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
            padding: 6px 12px;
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
    st.markdown('<div class="sb-section">Cell</div>', unsafe_allow_html=True)

    cell_types = sorted(df["cell_type"].unique().tolist())
    cell_type = st.selectbox(
        "Cell type",
        cell_types,
        index=cell_types.index("inv") if "inv" in cell_types else 0,
    )

    available_drives = sorted(
        df[df["cell_type"] == cell_type]["drive_strength"].unique().tolist()
    )
    drive_strength = st.selectbox("Drive strength", available_drives)

    rise_fall = st.radio(
        "Timing arc",
        ["rise", "fall"],
        format_func=lambda x: "cell_rise" if x == "rise" else "cell_fall",
        horizontal=True,
    )

    st.divider()
    st.markdown('<div class="sb-section">Operating point</div>', unsafe_allow_html=True)

    subset = df[
        (df["cell_type"] == cell_type)
        & (df["drive_strength"] == drive_strength)
        & (df["rise_fall"] == rise_fall)
    ]
    slew_min, slew_max = float(subset["slew"].min()), float(subset["slew"].max())
    load_min, load_max = float(subset["load"].min()), float(subset["load"].max())

    active_key = (cell_type, drive_strength, rise_fall)
    if st.session_state.get("active_key") != active_key:
        st.session_state["active_key"] = active_key
        default_slew = round((slew_min + slew_max) / 3.0, 4)
        default_load = round((load_min + load_max) / 3.0, 4)
        st.session_state["slew_val"] = default_slew
        st.session_state["slew_slider"] = default_slew
        st.session_state["slew_num"] = default_slew
        st.session_state["load_val"] = default_load
        st.session_state["load_slider"] = default_load
        st.session_state["load_num"] = default_load

    slew_step = max(round((slew_max - slew_min) / 100.0, 5), 0.0001)
    load_step = max(round((load_max - load_min) / 100.0, 5), 0.0001)

    c_s1, c_s2 = st.columns([1.45, 1.0], vertical_alignment="bottom")
    with c_s1:
        st.slider(
            "Input slew (ns)",
            min_value=slew_min,
            max_value=slew_max,
            step=slew_step,
            key="slew_slider",
            on_change=sync_slew_from_slider,
        )
    with c_s2:
        st.number_input(
            "Input slew value (ns)",
            min_value=0.0,
            step=0.005,
            format="%.4f",
            key="slew_num",
            label_visibility="collapsed",
            on_change=sync_slew_from_num,
            args=(slew_min, slew_max),
        )
    st.markdown(
        f'<div class="range-note">Range: {slew_min:.4f} – {slew_max:.4f} ns</div>',
        unsafe_allow_html=True,
    )

    c_l1, c_l2 = st.columns([1.45, 1.0], vertical_alignment="bottom")
    with c_l1:
        st.slider(
            "Output load (pF)",
            min_value=load_min,
            max_value=load_max,
            step=load_step,
            key="load_slider",
            on_change=sync_load_from_slider,
        )
    with c_l2:
        st.number_input(
            "Output load value (pF)",
            min_value=0.0,
            step=0.001,
            format="%.4f",
            key="load_num",
            label_visibility="collapsed",
            on_change=sync_load_from_num,
            args=(load_min, load_max),
        )
    st.markdown(
        f'<div class="range-note">Range: {load_min:.4f} – {load_max:.4f} pF</div>',
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown('<div class="sb-section">Model</div>', unsafe_allow_html=True)
    primary_model = st.selectbox(
        "Primary model",
        ["Random Forest", "Gradient Boosting", "Linear Regression"],
    )

    st.markdown(
        '<div class="sb-footer">PDK: sky130_fd_sc_hd | Corner: tt_025C_1v80</div>',
        unsafe_allow_html=True,
    )

slew = float(st.session_state["slew_val"])
load = float(st.session_state["load_val"])

# --- Slim Header ---
st.markdown(
    """
    <div class="eda-header">
        <div class="eda-title">SKY130 Gate Delay Predictor</div>
        <div class="eda-meta">
            Library: <code>sky130_fd_sc_hd</code> &nbsp;|&nbsp; PVT: <code>tt_025C_1v80</code> (1.80 V, 25 °C)
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Out-of-Range Warning ---
range_warnings = []
if slew < slew_min or slew > slew_max:
    range_warnings.append(
        f"Input slew ({slew:.4f} ns) is outside [{slew_min:.4f}, {slew_max:.4f}] ns."
    )
if load < load_min or load > load_max:
    range_warnings.append(
        f"Output load ({load:.4f} pF) is outside [{load_min:.4f}, {load_max:.4f}] pF."
    )
if range_warnings:
    st.markdown(
        '<div class="range-warn">Out-of-range operating point (extrapolating): '
        + " ".join(range_warnings)
        + "</div>",
        unsafe_allow_html=True,
    )

# --- Predictions ---
query_df = pd.DataFrame(
    [
        {
            "cell_type": cell_type,
            "drive_strength": drive_strength,
            "rise_fall": rise_fall,
            "slew": slew,
            "load": load,
        }
    ]
)

preds_ns = {name: float(m.predict(query_df)[0]) for name, m in trained_models.items()}
interp_ns = float(
    interpolators[(cell_type, drive_strength, rise_fall)]([[slew, load]])[0]
)

primary_ps = preds_ns[primary_model] * 1000.0
interp_ps = interp_ns * 1000.0
diff_ps = primary_ps - interp_ps
diff_pct = (diff_ps / interp_ps * 100.0) if interp_ps != 0 else 0.0

cell_name = f"sky130_fd_sc_hd__{cell_type}_{drive_strength}"
arc_name = f"cell_{rise_fall}"

# --- Row 1: Monospace Timing Report + Datasheet Comparison Table ---
col_rep, col_tbl = st.columns([1.0, 1.05], gap="medium")

with col_rep:
    report_rows = [
        ("Cell:", cell_name),
        ("Arc:", arc_name),
        ("Input slew:", f"{slew:.4f} ns"),
        ("Output load:", f"{load:.4f} pF"),
        ("Table delay:", f"{interp_ps:.2f} ps ({interp_ns:.5f} ns)"),
        ("Model delay:", f"{primary_ps:.2f} ps ({preds_ns[primary_model]:.5f} ns) [{primary_model}]"),
        ("Difference:", f"{diff_ps:+.2f} ps ({diff_pct:+.2f}%)"),
    ]
    rows_html = "".join(
        f'<div class="tr-row"><span class="tr-k">{k}</span><span class="tr-v">{v}</span></div>'
        for k, v in report_rows
    )
    st.markdown(
        f"""
        <div class="eda-panel-gray">
            <div class="panel-title">Timing report ({slew:.4f} ns, {load:.4f} pF)</div>
            <div class="timing-grid">{rows_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_tbl:
    table_rows_html = (
        f"<tr>"
        f"<td>Bilinear Table</td>"
        f'<td class="num">{interp_ps:.2f}</td>'
        f'<td class="num">&mdash;</td>'
        f'<td class="num">&mdash;</td>'
        f"</tr>"
    )
    for name in ["Random Forest", "Gradient Boosting", "Linear Regression"]:
        m_ps = preds_ns[name] * 1000.0
        d_ps = m_ps - interp_ps
        d_pct = (d_ps / interp_ps * 100.0) if interp_ps != 0 else 0.0
        table_rows_html += (
            f"<tr>"
            f"<td>{name}</td>"
            f'<td class="num">{m_ps:.2f}</td>'
            f'<td class="num">{d_ps:+.2f}</td>'
            f'<td class="num">{d_pct:+.2f}%</td>'
            f"</tr>"
        )
    st.markdown(
        f"""
        <div class="eda-panel-white">
            <div class="panel-title">Model comparison</div>
            <table class="eda-table">
                <thead>
                    <tr>
                        <th>Model</th>
                        <th class="num">Delay (ps)</th>
                        <th class="num">Diff (ps)</th>
                        <th class="num">Diff (%)</th>
                    </tr>
                </thead>
                <tbody>{table_rows_html}</tbody>
            </table>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown('<div style="height: 12px;"></div>', unsafe_allow_html=True)

# --- Prepare Unsmoothed Dense Load Sweep + CSV Export ---
slews_grid, loads_grid, delay_grid = grids[(cell_type, drive_strength, rise_fall)]
sweep_min = min(load_min, load)
sweep_max = max(load_max, load)
load_sweep = np.sort(
    np.unique(np.concatenate([np.linspace(sweep_min, sweep_max, 250), loads_grid, [load]]))
)

sweep_df = pd.DataFrame(
    {
        "cell_type": [cell_type] * len(load_sweep),
        "drive_strength": [drive_strength] * len(load_sweep),
        "rise_fall": [rise_fall] * len(load_sweep),
        "slew": [slew] * len(load_sweep),
        "load": load_sweep,
    }
)

interp_curve = (
    interpolators[(cell_type, drive_strength, rise_fall)](
        np.column_stack([[slew] * len(load_sweep), load_sweep])
    )
    * 1000.0
)
bp_delays = (
    interpolators[(cell_type, drive_strength, rise_fall)](
        np.column_stack([[slew] * len(loads_grid), loads_grid])
    )
    * 1000.0
)
rf_curve = trained_models["Random Forest"].predict(sweep_df) * 1000.0
gb_curve = trained_models["Gradient Boosting"].predict(sweep_df) * 1000.0
lr_curve = trained_models["Linear Regression"].predict(sweep_df) * 1000.0

export_df = pd.DataFrame(
    {
        "cell": cell_name,
        "arc": arc_name,
        "input_slew_ns": slew,
        "output_load_pf": load_sweep,
        "table_delay_ps": np.round(interp_curve, 4),
        "random_forest_ps": np.round(rf_curve, 4),
        "gradient_boosting_ps": np.round(gb_curve, 4),
        "linear_regression_ps": np.round(lr_curve, 4),
    }
)

# --- Row 2: Main Charts (Tabs + Export CSV) ---
tab_sweep, tab_surface = st.tabs(["Delay vs. Load", "NLDM Surface"])

with tab_sweep:
    h_left, h_right = st.columns([4.5, 1.0], vertical_alignment="center")
    with h_left:
        st.caption(f"Unsmoothed load sweep at input slew = {slew:.4f} ns.")
    with h_right:
        st.download_button(
            label="Export sweep CSV",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{cell_name}_{arc_name}_slew_{slew:.4f}ns.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with st.container(border=True):
        fig_sweep = go.Figure()

        fig_sweep.add_trace(
            go.Scatter(
                x=load_sweep,
                y=interp_curve,
                mode="lines",
                name="Table reference (bilinear)",
                line=dict(color="#14181F", width=1.8),
                hovertemplate="%{y:.2f} ps",
            )
        )
        fig_sweep.add_trace(
            go.Scatter(
                x=loads_grid,
                y=bp_delays,
                mode="markers",
                name="Library load breakpoints",
                marker=dict(color="#14181F", symbol="square", size=6),
                hovertemplate="Breakpoint: %{y:.2f} ps",
            )
        )
        fig_sweep.add_trace(
            go.Scatter(
                x=load_sweep,
                y=rf_curve,
                mode="lines",
                name="Random Forest",
                line=dict(color="#0B4F8A", width=1.6, dash="solid"),
                hovertemplate="%{y:.2f} ps",
            )
        )
        fig_sweep.add_trace(
            go.Scatter(
                x=load_sweep,
                y=gb_curve,
                mode="lines",
                name="Gradient Boosting",
                line=dict(color="#D55E00", width=1.5, dash="dash"),
                hovertemplate="%{y:.2f} ps",
            )
        )
        fig_sweep.add_trace(
            go.Scatter(
                x=load_sweep,
                y=lr_curve,
                mode="lines",
                name="Linear Regression",
                line=dict(color="#009E73", width=1.4, dash="dot"),
                hovertemplate="%{y:.2f} ps",
            )
        )

        # Operating point marker & vertical dashed reference line
        fig_sweep.add_vline(
            x=load,
            line_width=1,
            line_dash="dot",
            line_color="#555F6D",
        )
        fig_sweep.add_trace(
            go.Scatter(
                x=[load],
                y=[primary_ps],
                mode="markers",
                name=f"Selected load ({load:.4f} pF)",
                marker=dict(color="#555F6D", size=6, symbol="circle"),
                hovertemplate=f"{primary_model}: %{{y:.2f}} ps",
            )
        )
        fig_sweep.add_annotation(
            x=load,
            y=primary_ps,
            text=f"Selected load:<br>{load:.4f} pF | {primary_ps:.2f} ps",
            showarrow=False,
            xanchor="left",
            yanchor="top",
            xshift=8,
            yshift=-6,
            font=dict(family="IBM Plex Sans, sans-serif", size=11.5, color="#555F6D"),
            bgcolor="rgba(255,255,255,0.85)",
        )

        fig_sweep.update_layout(
            title=dict(
                text=f"Propagation Delay vs. Output Load (Input Slew = {slew:.4f} ns)",
                font=dict(family="IBM Plex Sans, sans-serif", size=13.5, color="#14181F"),
                x=0.0,
                xanchor="left",
                y=0.97,
            ),
            font=dict(family="IBM Plex Sans, sans-serif", size=12, color="#14181F"),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            hovermode="x unified",
            height=355,
            margin=dict(l=54, r=16, t=46, b=44),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.01,
                xanchor="right",
                x=1.0,
                font=dict(size=11.5),
            ),
            xaxis=dict(
                title="Output Load (pF)",
                showgrid=True,
                gridcolor="#E5E7EB",
                gridwidth=1,
                showline=True,
                linewidth=1,
                linecolor="#14181F",
                mirror=True,
                showspikes=True,
                spikemode="across",
                spikethickness=1,
                spikecolor="#555F6D",
                spikedash="solid",
            ),
            yaxis=dict(
                title="Propagation Delay (ps)",
                showgrid=True,
                gridcolor="#E5E7EB",
                gridwidth=1,
                showline=True,
                linewidth=1,
                linecolor="#14181F",
                mirror=True,
            ),
        )
        st.plotly_chart(fig_sweep, use_container_width=True)

with tab_surface:
    st.caption(
        f"7×7 NLDM lookup table for {cell_name} ({arc_name}) with characterized grid points and active operating point."
    )

    with st.container(border=True):
        load_mesh, slew_mesh = np.meshgrid(loads_grid, slews_grid)

        fig_heat = go.Figure()
        fig_heat.add_trace(
            go.Heatmap(
                x=loads_grid,
                y=slews_grid,
                z=delay_grid * 1000.0,
                colorscale="Blues",
                colorbar=dict(
                    title="Delay (ps)",
                    thickness=14,
                    outlinewidth=1,
                    outlinecolor="#C9CED6",
                ),
                hovertemplate="Load: %{x:.4f} pF<br>Slew: %{y:.4f} ns<br>Table delay: %{z:.2f} ps<extra></extra>",
            )
        )
        fig_heat.add_trace(
            go.Scatter(
                x=load_mesh.ravel(),
                y=slew_mesh.ravel(),
                mode="markers",
                name="Table grid points",
                marker=dict(color="#14181F", size=4, symbol="circle"),
                hoverinfo="skip",
            )
        )
        op_color = "#B42318" if range_warnings else "#D55E00"
        fig_heat.add_trace(
            go.Scatter(
                x=[load],
                y=[slew],
                mode="markers",
                name="Operating point",
                marker=dict(
                    color=op_color,
                    size=11,
                    symbol="x",
                    line=dict(color="#FFFFFF", width=1),
                ),
                hovertemplate="Operating point<br>Load: %{x:.4f} pF<br>Slew: %{y:.4f} ns<extra></extra>",
            )
        )

        fig_heat.update_layout(
            font=dict(family="IBM Plex Sans, sans-serif", size=12, color="#14181F"),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            height=380,
            margin=dict(l=54, r=16, t=36, b=44),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            xaxis=dict(
                title="Output Load — index_2 (pF)",
                showline=True,
                linewidth=1,
                linecolor="#14181F",
                mirror=True,
            ),
            yaxis=dict(
                title="Input Slew — index_1 (ns)",
                showline=True,
                linewidth=1,
                linecolor="#14181F",
                mirror=True,
            ),
        )
        st.plotly_chart(fig_heat, use_container_width=True)
