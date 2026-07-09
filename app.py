import os
import io
import math
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px


# -------------------------------------------------
# Page Config
# -------------------------------------------------
st.set_page_config(
    page_title="INEOS Equipment Carbon Calculator",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)


# -------------------------------------------------
# Styling
# -------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background: #f6faf7;
        color: #102A1E;
    }

    h1, h2, h3 {
        color: #0f5132 !important;
        font-weight: 800 !important;
    }

    [data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #d8e6dc;
    }

    .metric-card {
        background: #ffffff;
        border: 1px solid #d8e6dc;
        border-left: 6px solid #0f5132;
        border-radius: 12px;
        padding: 18px;
        box-shadow: 0 4px 10px rgba(0,0,0,0.04);
    }

    .small-muted {
        color: #66736b;
        font-size: 0.9rem;
    }

    .formula-box {
        background: #ffffff;
        border: 1px solid #d8e6dc;
        border-radius: 10px;
        padding: 14px;
        margin-bottom: 12px;
    }

    div.stButton > button {
        background-color: #0f5132;
        color: white;
        border-radius: 8px;
        border: none;
        font-weight: 700;
    }

    div.stDownloadButton > button {
        background-color: #0f5132;
        color: white;
        border-radius: 8px;
        border: none;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# -------------------------------------------------
# Constants / Paths
# -------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

DEFAULT_INEOS_FILE = os.path.join(
    DATA_DIR,
    "INEOS_Daily_CO2_Dataset_2010_2024_updated.xlsx"
)

DEFAULT_EQUIPMENT_FILE = os.path.join(
    DATA_DIR,
    "equipment_degradation.csv"
)


# -------------------------------------------------
# Utility Functions
# -------------------------------------------------
def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def safe_numeric(series, default=0.0):
    return pd.to_numeric(series, errors="coerce").fillna(default)


def read_uploaded_or_default(uploaded_file, default_path, file_type="excel"):
    if uploaded_file is not None:
        if file_type == "excel":
            return pd.read_excel(uploaded_file)
        return pd.read_csv(uploaded_file)

    if os.path.exists(default_path):
        if file_type == "excel":
            return pd.read_excel(default_path)
        return pd.read_csv(default_path)

    return None


def detect_required_columns(df: pd.DataFrame):
    required = [
        "Date",
        "Production_Index",
        "Natural_Gas_GJ",
        "KWh_MWh",
        "Steam_tonnes",
        "CO2_Emissions_tCO2e",
        "Total_GHG_tCO2e",
        "boiler",
        "furance",
        "reformer",
        "other_Equpiments",
        "boiler_energy KWh",
        "reforemer_energy KWh",
        "furnace_energy KWh",
        "other_equipment_KWh_KWh",
        "Operating_Hours",
    ]

    existing = set(df.columns)
    missing = [c for c in required if c not in existing]

    return missing


def status_from_degradation(value):
    if pd.isna(value):
        return "Unknown"

    if value < 0:
        return "Improving / efficiency gain"

    if value <= 3:
        return "Low degradation"

    if value <= 8:
        return "Moderate degradation"

    return "High degradation risk"


def risk_color(status):
    if "High" in status:
        return "#b42318"
    if "Moderate" in status:
        return "#b54708"
    if "Low" in status:
        return "#0f5132"
    return "#475467"


def load_formula_reference(reference_df: pd.DataFrame, equipment_name: str, field: str):
    if reference_df is None or reference_df.empty:
        return "Not available"

    if "Equipment" not in reference_df.columns:
        return "Not available"

    ref = reference_df.copy()
    ref["Equipment_clean"] = ref["Equipment"].astype(str).str.strip().str.lower()

    row = ref[ref["Equipment_clean"] == equipment_name.lower()]

    if row.empty:
        return "Not available"

    return str(row.iloc[0].get(field, "Not available"))


# -------------------------------------------------
# Core Calculation
# -------------------------------------------------
def calculate_equipment_degradation(raw_df: pd.DataFrame, reference_df: pd.DataFrame, baseline_days: int = 30):
    df = clean_columns(raw_df)

    # Handle date
    df["timestamp"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    # Numeric columns
    numeric_cols = [
        "Production_Index",
        "Natural_Gas_GJ",
        "KWh_MWh",
        "Steam_tonnes",
        "CO2_Emissions_tCO2e",
        "Total_GHG_tCO2e",
        "boiler",
        "furance",
        "reformer",
        "other_Equpiments",
        "boiler_energy KWh",
        "reforemer_energy KWh",
        "furnace_energy KWh",
        "other_equipment_KWh_KWh",
        "Operating_Hours",
    ]

    for col in numeric_cols:
        df[col] = safe_numeric(df[col])

    # Safe denominators
    df["Operating_Hours_safe"] = df["Operating_Hours"].replace(0, np.nan)
    df["boiler_energy_safe"] = df["boiler_energy KWh"].replace(0, np.nan)
    df["furnace_energy_safe"] = df["furnace_energy KWh"].replace(0, np.nan)
    df["reformer_energy_safe"] = df["reforemer_energy KWh"].replace(0, np.nan)

    # -------------------------------------------------
    # Proxy metrics from available INEOS columns
    # -------------------------------------------------

    # Boiler formula:
    # k = -(1 / eta0) * deta/dt
    # eta proxy = steam output / boiler energy input
    df["boiler_efficiency_proxy"] = df["Steam_tonnes"] / df["boiler_energy_safe"]

    # Furnace formula:
    # k = -(1 / U0) * dU/dt
    # U proxy = furnace energy / operating hours
    df["furnace_heat_flux_proxy"] = df["furnace_energy KWh"] / df["Operating_Hours_safe"]

    # Reformer formula:
    # k = -ln(A(t) / A0) / t
    # A proxy = production index / reformer energy input
    df["reformer_activity_proxy"] = df["Production_Index"] / df["reformer_energy_safe"]

    proxy_cols = [
        "boiler_efficiency_proxy",
        "furnace_heat_flux_proxy",
        "reformer_activity_proxy",
    ]

    for col in proxy_cols:
        df[col] = (
            df[col]
            .replace([np.inf, -np.inf], np.nan)
            .interpolate()
            .ffill()
            .bfill()
        )

    baseline_window = max(1, min(baseline_days, len(df)))

    boiler_eta0 = float(df["boiler_efficiency_proxy"].head(baseline_window).mean())
    furnace_u0 = float(df["furnace_heat_flux_proxy"].head(baseline_window).mean())
    reformer_a0 = float(df["reformer_activity_proxy"].head(baseline_window).mean())

    dt = df["timestamp"].diff().dt.days.fillna(1)
    dt = dt.replace(0, 1)

    # -------------------------------------------------
    # Degradation formulas
    # -------------------------------------------------

    df["boiler_k_per_day"] = -(
        df["boiler_efficiency_proxy"].diff().fillna(0) / dt
    ) / boiler_eta0

    df["furnace_k_per_day"] = -(
        df["furnace_heat_flux_proxy"].diff().fillna(0) / dt
    ) / furnace_u0

    t_days = (df["timestamp"] - df["timestamp"].min()).dt.days
    t_days_safe = t_days.replace(0, np.nan)

    df["reformer_k_per_day"] = -np.log(
        df["reformer_activity_proxy"] / reformer_a0
    ) / t_days_safe

    df["reformer_k_per_day"] = (
        df["reformer_k_per_day"]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
    )

    # Annualized degradation percentage
    df["boiler_degradation_pct_year"] = df["boiler_k_per_day"] * 365 * 100
    df["furnace_degradation_pct_year"] = df["furnace_k_per_day"] * 365 * 100
    df["reformer_degradation_pct_year"] = df["reformer_k_per_day"] * 365 * 100

    # Equipment emission intensity
    df["boiler_emission_intensity"] = df["boiler"] / df["boiler_energy_safe"]
    df["furnace_emission_intensity"] = df["furance"] / df["furnace_energy_safe"]
    df["reformer_emission_intensity"] = df["reformer"] / df["reformer_energy_safe"]

    # Totals
    df["equipment_total_emissions_tCO2e"] = (
        df["boiler"]
        + df["furance"]
        + df["reformer"]
        + df["other_Equpiments"]
    )

    df["equipment_total_energy_kwh"] = (
        df["boiler_energy KWh"]
        + df["furnace_energy KWh"]
        + df["reforemer_energy KWh"]
        + df["other_equipment_KWh_KWh"]
    )

    recent = df.tail(min(365, len(df)))

    summary_rows = []

    equipment_config = [
        {
            "Equipment": "Boiler",
            "Emission Column": "boiler",
            "Energy Column": "boiler_energy KWh",
            "Proxy Column": "boiler_efficiency_proxy",
            "Degradation Column": "boiler_degradation_pct_year",
            "Proxy Used": "Steam_tonnes / boiler_energy KWh",
            "Baseline Proxy": boiler_eta0,
            "Current Proxy": float(df["boiler_efficiency_proxy"].iloc[-1]),
        },
        {
            "Equipment": "Furnace",
            "Emission Column": "furance",
            "Energy Column": "furnace_energy KWh",
            "Proxy Column": "furnace_heat_flux_proxy",
            "Degradation Column": "furnace_degradation_pct_year",
            "Proxy Used": "furnace_energy KWh / Operating_Hours",
            "Baseline Proxy": furnace_u0,
            "Current Proxy": float(df["furnace_heat_flux_proxy"].iloc[-1]),
        },
        {
            "Equipment": "Reformer",
            "Emission Column": "reformer",
            "Energy Column": "reforemer_energy KWh",
            "Proxy Column": "reformer_activity_proxy",
            "Degradation Column": "reformer_degradation_pct_year",
            "Proxy Used": "Production_Index / reforemer_energy KWh",
            "Baseline Proxy": reformer_a0,
            "Current Proxy": float(df["reformer_activity_proxy"].iloc[-1]),
        },
    ]

    for item in equipment_config:
        equipment = item["Equipment"]
        degradation_col = item["Degradation Column"]
        emission_col = item["Emission Column"]
        energy_col = item["Energy Column"]

        avg_degradation = float(recent[degradation_col].mean())
        latest_degradation = float(df[degradation_col].iloc[-1])
        status = status_from_degradation(avg_degradation)

        summary_rows.append({
            "Equipment": equipment,
            "Proxy Used": item["Proxy Used"],
            "Baseline Proxy": round(item["Baseline Proxy"], 6),
            "Current Proxy": round(item["Current Proxy"], 6),
            "Latest Degradation % / Year": round(latest_degradation, 3),
            "Avg Degradation % / Year": round(avg_degradation, 3),
            "Latest Emissions tCO2e": round(float(df[emission_col].iloc[-1]), 3),
            "Total Emissions tCO2e": round(float(df[emission_col].sum()), 3),
            "Latest Energy kWh": round(float(df[energy_col].iloc[-1]), 3),
            "Total Energy kWh": round(float(df[energy_col].sum()), 3),
            "Status": status,
            "Formula": load_formula_reference(reference_df, equipment, "Degradation rate formula"),
            "Key Factors": load_formula_reference(reference_df, equipment, "Key factors to track"),
            "Common Failure Modes": load_formula_reference(reference_df, equipment, "Common failure modes"),
            "Monitoring Data": load_formula_reference(reference_df, equipment, "Monitoring data"),
        })

    summary_df = pd.DataFrame(summary_rows)

    return df, summary_df


# -------------------------------------------------
# Report Generator
# -------------------------------------------------
def generate_markdown_report(summary_df: pd.DataFrame, df: pd.DataFrame) -> str:
    latest_date = df["timestamp"].max().strftime("%Y-%m-%d")
    start_date = df["timestamp"].min().strftime("%Y-%m-%d")

    total_co2 = df["CO2_Emissions_tCO2e"].sum()
    total_ghg = df["Total_GHG_tCO2e"].sum()
    total_equipment = df["equipment_total_emissions_tCO2e"].sum()

    report = f"""
# INEOS Equipment Degradation & Carbon Report

## Reporting Period
- Start Date: {start_date}
- End Date: {latest_date}
- Records Analysed: {len(df)}

## Carbon Summary
- Total CO2 Emissions: {total_co2:,.2f} tCO2e
- Total GHG Emissions: {total_ghg:,.2f} tCO2e
- Equipment-attributed Emissions: {total_equipment:,.2f} tCO2e

## Equipment Degradation Summary
"""

    for _, row in summary_df.iterrows():
        report += f"""

### {row['Equipment']}
- Status: {row['Status']}
- Proxy Used: {row['Proxy Used']}
- Formula: {row['Formula']}
- Baseline Proxy: {row['Baseline Proxy']}
- Current Proxy: {row['Current Proxy']}
- Latest Degradation % / Year: {row['Latest Degradation % / Year']}
- Average Degradation % / Year: {row['Avg Degradation % / Year']}
- Total Emissions: {row['Total Emissions tCO2e']} tCO2e
- Total Energy: {row['Total Energy kWh']} kWh
- Key Factors: {row['Key Factors']}
- Common Failure Modes: {row['Common Failure Modes']}
- Monitoring Data: {row['Monitoring Data']}
"""

    report += """

## Methodology
The dashboard applies equipment-specific degradation formulas from the uploaded equipment degradation reference sheet.

Because the available INEOS dataset does not contain all direct sensor readings such as catalyst conversion, tube metal temperature, pressure drop, or stack O2/CO, engineering proxy variables are used:

- Boiler efficiency proxy = Steam tonnes / Boiler energy kWh
- Furnace heat-transfer proxy = Furnace energy kWh / Operating hours
- Reformer activity proxy = Production index / Reformer energy kWh

Baseline values are calculated using the first 30 days of available data.
"""

    return report


# -------------------------------------------------
# Sidebar Inputs
# -------------------------------------------------
st.sidebar.title("🏭 INEOS Calculator")
st.sidebar.caption("Equipment degradation + carbon impact")

st.sidebar.markdown("---")
st.sidebar.markdown("### Upload Data")

uploaded_ineos = st.sidebar.file_uploader(
    "Upload INEOS Excel dataset",
    type=["xlsx", "xls"]
)

uploaded_reference = st.sidebar.file_uploader(
    "Upload equipment degradation CSV",
    type=["csv"]
)

baseline_days = st.sidebar.slider(
    "Baseline window days",
    min_value=7,
    max_value=90,
    value=30,
    step=1
)

st.sidebar.markdown("---")
st.sidebar.info(
    "Use the INEOS Excel sheet and equipment degradation CSV to calculate equipment-wise carbon degradation."
)


# -------------------------------------------------
# Load Data
# -------------------------------------------------
ineos_df = read_uploaded_or_default(
    uploaded_ineos,
    DEFAULT_INEOS_FILE,
    file_type="excel"
)

reference_df = read_uploaded_or_default(
    uploaded_reference,
    DEFAULT_EQUIPMENT_FILE,
    file_type="csv"
)


# -------------------------------------------------
# Main UI
# -------------------------------------------------
st.title("🏭 INEOS Equipment Carbon Footprint Calculator")
st.write(
    "Upload the INEOS daily CO₂ dataset and equipment degradation formula sheet to calculate "
    "boiler, furnace, and reformer degradation trends using equipment-wise energy and emissions data."
)

if ineos_df is None:
    st.warning(
        "Please upload the INEOS Excel file, or place it in `data/INEOS_Daily_CO2_Dataset_2010_2024_updated.xlsx`."
    )
    st.stop()

if reference_df is None:
    st.warning(
        "Please upload `equipment_degradation.csv`, or place it inside the `data/` folder."
    )
    st.stop()

ineos_df = clean_columns(ineos_df)
reference_df = clean_columns(reference_df)

missing_cols = detect_required_columns(ineos_df)

if missing_cols:
    st.error("The INEOS dataset is missing required columns:")
    st.code("\n".join(missing_cols))
    st.stop()

try:
    result_df, summary_df = calculate_equipment_degradation(
        ineos_df,
        reference_df,
        baseline_days=baseline_days
    )
except Exception as e:
    st.error(f"Could not calculate equipment degradation: {str(e)}")
    st.stop()


# -------------------------------------------------
# KPI Cards
# -------------------------------------------------
total_co2 = result_df["CO2_Emissions_tCO2e"].sum()
total_ghg = result_df["Total_GHG_tCO2e"].sum()
equipment_total = result_df["equipment_total_emissions_tCO2e"].sum()
records = len(result_df)

kpi1, kpi2, kpi3, kpi4 = st.columns(4)

with kpi1:
    st.metric("Records Analysed", f"{records:,}")

with kpi2:
    st.metric("Total CO₂", f"{total_co2:,.0f} tCO₂e")

with kpi3:
    st.metric("Total GHG", f"{total_ghg:,.0f} tCO₂e")

with kpi4:
    st.metric("Equipment Emissions", f"{equipment_total:,.0f} tCO₂e")


st.markdown("---")


# -------------------------------------------------
# Tabs
# -------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Summary",
    "📈 Trends",
    "🧮 Formula Mapping",
    "📄 Report",
    "🧾 Data"
])


# -------------------------------------------------
# Summary Tab
# -------------------------------------------------
with tab1:
    st.subheader("Equipment Degradation Summary")

    st.dataframe(
        summary_df,
        use_container_width=True
    )

    st.write("")

    cols = st.columns(3)

    for idx, row in summary_df.iterrows():
        color = risk_color(row["Status"])

        with cols[idx]:
            st.markdown(
                f"""
                <div class="metric-card" style="border-left-color:{color};">
                    <h3>{row['Equipment']}</h3>
                    <p><b>Status:</b> {row['Status']}</p>
                    <p><b>Avg Degradation:</b> {row['Avg Degradation % / Year']}% / year</p>
                    <p><b>Latest Emissions:</b> {row['Latest Emissions tCO2e']} tCO₂e</p>
                    <p><b>Total Emissions:</b> {row['Total Emissions tCO2e']} tCO₂e</p>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown("### Equipment Emissions Split")

    split_df = pd.DataFrame({
        "Equipment": ["Boiler", "Furnace", "Reformer", "Other Equipment"],
        "Emissions": [
            result_df["boiler"].sum(),
            result_df["furance"].sum(),
            result_df["reformer"].sum(),
            result_df["other_Equpiments"].sum()
        ]
    })

    fig_pie = px.pie(
        split_df,
        names="Equipment",
        values="Emissions",
        hole=0.45,
        title="Equipment-wise Total Emissions Share"
    )

    st.plotly_chart(fig_pie, use_container_width=True)


# -------------------------------------------------
# Trends Tab
# -------------------------------------------------
with tab2:
    st.subheader("Equipment Degradation Trends")

    selected_equipment = st.selectbox(
        "Select equipment",
        ["Boiler", "Furnace", "Reformer"]
    )

    if selected_equipment == "Boiler":
        rate_col = "boiler_degradation_pct_year"
        proxy_col = "boiler_efficiency_proxy"
        emission_col = "boiler"
        energy_col = "boiler_energy KWh"
    elif selected_equipment == "Furnace":
        rate_col = "furnace_degradation_pct_year"
        proxy_col = "furnace_heat_flux_proxy"
        emission_col = "furance"
        energy_col = "furnace_energy KWh"
    else:
        rate_col = "reformer_degradation_pct_year"
        proxy_col = "reformer_activity_proxy"
        emission_col = "reformer"
        energy_col = "reforemer_energy KWh"

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=result_df["timestamp"],
        y=result_df[rate_col],
        mode="lines",
        name="Annualized degradation %",
        line=dict(width=2)
    ))

    fig.update_layout(
        title=f"{selected_equipment} Degradation Trend",
        xaxis_title="Date",
        yaxis_title="Degradation % / Year",
        height=420,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)"
    )

    st.plotly_chart(fig, use_container_width=True)

    fig2 = go.Figure()

    fig2.add_trace(go.Scatter(
        x=result_df["timestamp"],
        y=result_df[proxy_col],
        mode="lines",
        name="Proxy value",
        line=dict(width=2)
    ))

    fig2.update_layout(
        title=f"{selected_equipment} Proxy Signal",
        xaxis_title="Date",
        yaxis_title="Proxy value",
        height=380,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)"
    )

    st.plotly_chart(fig2, use_container_width=True)

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            "Latest Degradation",
            f"{result_df[rate_col].iloc[-1]:.2f}% / year"
        )

    with c2:
        st.metric(
            "Latest Equipment Emissions",
            f"{result_df[emission_col].iloc[-1]:.2f} tCO₂e"
        )

    with c3:
        st.metric(
            "Latest Energy",
            f"{result_df[energy_col].iloc[-1]:.2f} kWh"
        )


# -------------------------------------------------
# Formula Mapping Tab
# -------------------------------------------------
with tab3:
    st.subheader("Formula Mapping")

    for _, row in summary_df.iterrows():
        st.markdown(
            f"""
            <div class="formula-box">
                <h3>{row['Equipment']}</h3>
                <p><b>Formula:</b> <code>{row['Formula']}</code></p>
                <p><b>Proxy Used:</b> {row['Proxy Used']}</p>
                <p><b>Key Factors:</b> {row['Key Factors']}</p>
                <p><b>Common Failure Modes:</b> {row['Common Failure Modes']}</p>
                <p><b>Monitoring Data:</b> {row['Monitoring Data']}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("### Equipment Degradation Reference Sheet")
    st.dataframe(reference_df, use_container_width=True)


# -------------------------------------------------
# Report Tab
# -------------------------------------------------
with tab4:
    st.subheader("Download Report")

    report_md = generate_markdown_report(summary_df, result_df)

    st.markdown(report_md)

    st.download_button(
        label="📥 Download Degradation Report",
        data=report_md,
        file_name="ineos_equipment_degradation_report.md",
        mime="text/markdown"
    )

    csv_summary = summary_df.to_csv(index=False)

    st.download_button(
        label="📥 Download Summary CSV",
        data=csv_summary,
        file_name="equipment_degradation_summary.csv",
        mime="text/csv"
    )


# -------------------------------------------------
# Data Tab
# -------------------------------------------------
with tab5:
    st.subheader("Processed Dataset")

    st.dataframe(result_df, use_container_width=True)

    processed_csv = result_df.to_csv(index=False)

    st.download_button(
        label="📥 Download Full Processed Dataset",
        data=processed_csv,
        file_name="ineos_equipment_degradation_full_results.csv",
        mime="text/csv"
    )