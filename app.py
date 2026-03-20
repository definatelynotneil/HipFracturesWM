"""
Hip Fractures in the West Midlands — Exploratory Dashboard
==========================================================
Data sources:
  - FINGERTIPS (OHID/UKHSA): https://fingertips.phe.org.uk/api
  - OpenPrescribing (NHS BSA): https://openprescribing.net/api/1.0/

Run with:  streamlit run app.py
"""

import warnings
warnings.filterwarnings("ignore")  # suppress NumPy 2.0 compat warnings from older packages

import os
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

# Persistent disk cache directory — survives Streamlit restarts and API outages
_CACHE_DIR = Path(__file__).parent / "cache"
_CACHE_DIR.mkdir(exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Hip Fractures — West Midlands",
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
FINGERTIPS_BASE = "https://fingertips.phe.org.uk/api"

# FINGERTIPS area type IDs (post-2022 NHS structure)
AREA_ICB = 221        # Integrated Care Board
AREA_REGION = 220     # NHS England Region
AREA_COUNTY_UA = 202  # County & Unitary Authority (for housing/social indicators)
AREA_DISTRICT = 101   # District & UA

HIP_FRACTURE_ID = 22401

# Indicators dict: display name -> {id, description, higher_is_worse}
# IDs verified against FINGERTIPS profiles; if an ID returns no data the app
# shows a warning and moves on gracefully.
RISK_INDICATORS: dict[str, dict] = {
    "Physically inactive adults (%)": {
        "id": 93014,
        "desc": "Adults doing <30 min moderate activity/week",
        "higher_is_worse": True,
    },
    "Overweight or obese adults (%)": {
        "id": 93088,
        "desc": "% adults with BMI ≥25",
        "higher_is_worse": True,
    },
    "Diabetes prevalence — QOF (%)": {
        "id": 241,
        "desc": "QOF diabetes prevalence (17+)",
        "higher_is_worse": True,
    },
    "Smoking prevalence (%)": {
        "id": 92443,
        "desc": "Current smokers 18+ (Annual Population Survey)",
        "higher_is_worse": True,
    },
    "Deprivation — IMD average score": {
        "id": 93553,
        "desc": "Index of Multiple Deprivation average score",
        "higher_is_worse": True,
    },
    "Falls: emergency admissions 65+ (per 100k)": {
        "id": 22402,
        "desc": "Emergency admissions due to falls in people aged 65+",
        "higher_is_worse": True,
    },
    "Alcohol-related hospital admissions (per 100k)": {
        "id": 1245,
        "desc": "Alcohol-related admissions (broad measure)",
        "higher_is_worse": True,
    },
    "Healthy life expectancy at 65 (years)": {
        "id": 90362,
        "desc": "Healthy life expectancy at age 65",
        "higher_is_worse": False,
    },
    "Loneliness — feeling lonely often/always (%)": {
        "id": 93758,
        "desc": "Adults reporting feeling lonely often/always",
        "higher_is_worse": True,
    },
    "65+ living alone — single-person households (%)": {
        "id": 93451,
        "desc": "Older people living alone (census-derived)",
        "higher_is_worse": False,  # not straightforwardly bad, but relevant context
    },
}

# Housing / deprivation indicators (some only available at LA level)
HOUSING_INDICATORS: dict[str, dict] = {
    "Deprivation — IMD average score": {"id": 93553, "area_type": AREA_ICB},
    "Fuel poverty (% households)": {"id": 90360, "area_type": AREA_COUNTY_UA},
    "Homes with damp/disrepair — poor housing (% households)": {"id": 93264, "area_type": AREA_COUNTY_UA},
    "Overcrowded households (%)": {"id": 93262, "area_type": AREA_COUNTY_UA},
    "Older people: social isolation indicator": {"id": 93758, "area_type": AREA_ICB},
}

# OpenPrescribing BNF codes (section level = 6 chars)
OP_BISPHOSPHONATE = "060602"   # BNF 6.6.2 — Bisphosphonates
OP_ANTIMUSCARINIC = "070402"   # BNF 7.4.2 — Urinary antispasmodics
OP_TCA            = "040301"   # BNF 4.3.1 — Tricyclic antidepressants
OP_ANTIPSYCHOTIC  = "040201"   # BNF 4.2.1 — Antipsychotics
OP_ANTIHISTAMINE  = "030401"   # BNF 3.4.1 — Antihistamines (1st gen)

# West Midlands name fragments used for fuzzy-matching area names
WM_KEYWORDS = [
    "West Midlands", "Birmingham", "Solihull", "Black Country",
    "Coventry", "Warwickshire", "Herefordshire", "Worcestershire",
    "Shropshire", "Staffordshire", "Stoke",
]
WM_PATTERN = "|".join(WM_KEYWORDS)

WM_COLOUR    = "#E8501A"
OTHER_COLOUR = "#6baed6"
COLOUR_MAP   = {"West Midlands": WM_COLOUR, "Other England": OTHER_COLOUR}

# ─────────────────────────────────────────────────────────────────────────────
# DATA FETCHING  (all results cached for 1 hour)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(ttl=3600, show_spinner=False)
def _fingertips_csv(indicator_id: int, area_type_id: int) -> pd.DataFrame:
    """Fetch indicator data from FINGERTIPS with persistent disk-cache fallback.

    On success the response is written to cache/fingertips_{id}_{area}.csv so
    that subsequent runs (or runs when the API is unreachable) can use the
    cached copy instead of failing entirely.
    """
    cache_file = _CACHE_DIR / f"fingertips_{indicator_id}_{area_type_id}.csv"
    url = (
        f"{FINGERTIPS_BASE}/all_data/csv/by_indicator_id"
        f"?indicator_ids={indicator_id}"
        f"&child_area_type_id={area_type_id}"
    )
    try:
        r = requests.get(url, timeout=45)
        r.raise_for_status()
        df = pd.read_csv(StringIO(r.text))
        df.columns = [c.strip() for c in df.columns]
        # Persist to disk so future runs can fall back to this copy
        df.to_csv(cache_file, index=False)
        return df
    except Exception:
        if cache_file.exists():
            try:
                df = pd.read_csv(cache_file)
                df.columns = [c.strip() for c in df.columns]
                st.toast(
                    f"FINGERTIPS API unreachable — using cached data for indicator {indicator_id}.",
                    icon="⚠️",
                )
                return df
            except Exception:
                pass
        return pd.DataFrame()


def _latest_values(
    df: pd.DataFrame,
    sex: str = "Persons",
    category_filter: bool = True,
) -> pd.DataFrame:
    """Filter a raw FINGERTIPS dataframe to the most recent value per area."""
    if df.empty:
        return df
    if "Sex" in df.columns:
        df = df[df["Sex"].str.strip() == sex]
    if category_filter and "Category" in df.columns:
        # Cast to str to handle mixed-type columns before calling .str.strip()
        df = df[df["Category"].isna() | (df["Category"].astype(str).str.strip().isin(["", "nan"]))]
    df = df.copy()
    df["Value"] = pd.to_numeric(df.get("Value", pd.Series(dtype=float)), errors="coerce")
    df = df[df["Value"].notna()]
    sort_col = "Time period Sortable" if "Time period Sortable" in df.columns else "Time period"
    if sort_col in df.columns:
        df = df.sort_values(sort_col, ascending=False)
    df = df.drop_duplicates(subset=["Area Code"])
    return df.reset_index(drop=True)


@st.cache_data(ttl=3600, show_spinner=False)
def get_latest_icb(indicator_id: int, sex: str = "Persons") -> pd.DataFrame:
    raw = _fingertips_csv(indicator_id, AREA_ICB)
    return _latest_values(raw, sex)


@st.cache_data(ttl=3600, show_spinner=False)
def get_all_periods_icb(indicator_id: int, sex: str = "Persons") -> pd.DataFrame:
    raw = _fingertips_csv(indicator_id, AREA_ICB)
    if raw.empty:
        return raw
    if "Sex" in raw.columns:
        raw = raw[raw["Sex"].str.strip() == sex]
    if "Category" in raw.columns:
        raw = raw[raw["Category"].isna() | (raw["Category"].astype(str).str.strip().isin(["", "nan"]))]
    raw = raw.copy()
    raw["Value"] = pd.to_numeric(raw.get("Value", pd.Series(dtype=float)), errors="coerce")
    return raw[raw["Value"].notna()].reset_index(drop=True)


@st.cache_data(ttl=3600, show_spinner=False)
def get_latest_area(indicator_id: int, area_type_id: int, sex: str = "Persons") -> pd.DataFrame:
    raw = _fingertips_csv(indicator_id, area_type_id)
    return _latest_values(raw, sex)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_op_sicbl(bnf_code: str) -> pd.DataFrame:
    """Fetch monthly prescribing data by Sub-ICB Location from OpenPrescribing."""
    url = f"https://openprescribing.net/api/1.0/spending_by_sicbl/?code={bnf_code}&format=json"
    try:
        r = requests.get(url, timeout=45)
        r.raise_for_status()
        df = pd.DataFrame(r.json())
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
        return df
    except Exception:
        return pd.DataFrame()


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def tag_wm(df: pd.DataFrame, name_col: str = "Area Name") -> pd.DataFrame:
    """Add 'Is WM' (bool) and 'Region' (str) columns.

    Uses OR logic: an area is WM if its parent region name contains 'West Midlands'
    OR its own name matches known WM ICB keywords.  Both checks run so that the
    area-name fallback always catches WM ICBs even when the parent region is labelled
    'NHS Midlands' rather than 'NHS West Midlands'.
    """
    df = df.copy()
    is_wm = pd.Series(False, index=df.index)
    if "Parent Name" in df.columns:
        is_wm = is_wm | df["Parent Name"].str.contains("West Midlands", case=False, na=False)
    if name_col in df.columns:
        is_wm = is_wm | df[name_col].str.contains(WM_PATTERN, case=False, na=False)
    df["Is WM"] = is_wm
    df["Region"] = df["Is WM"].map({True: "West Midlands", False: "Other England"})
    return df


def short_name(name: str) -> str:
    return (
        name.replace("NHS ", "")
            .replace(" Integrated Care Board", "")
            .replace(" ICB", "")
            .strip()
    )


def correlation_summary(r: float, n: int) -> str:
    strength = "strong" if abs(r) > 0.5 else "moderate" if abs(r) > 0.3 else "weak"
    direction = "positive" if r > 0 else "negative"
    return f"Pearson r = **{r:.2f}** ({strength} {direction} association across {n} ICBs)"


def add_ols_trendline(fig, x_vals, y_vals, color: str = "#444444") -> None:
    """Add a linear OLS trendline using numpy (avoids statsmodels/scipy dependency)."""
    x = np.asarray(x_vals, dtype=float)
    y = np.asarray(y_vals, dtype=float)
    mask = ~(np.isnan(x) | np.isnan(y))
    if mask.sum() < 3:
        return
    m, b = np.polyfit(x[mask], y[mask], 1)
    x_line = np.linspace(x[mask].min(), x[mask].max(), 100)
    import plotly.graph_objects as go
    fig.add_trace(
        go.Scatter(
            x=x_line,
            y=m * x_line + b,
            mode="lines",
            line=dict(color=color, width=2),
            showlegend=False,
            hoverinfo="skip",
        )
    )


# ─────────────────────────────────────────────────────────────────────────────
# HEADER & SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
st.title("🦴 Hip Fractures in the West Midlands")
st.markdown(
    "Exploratory dashboard comparing **emergency hip fracture admissions in people aged 65+** "
    "across NHS Integrated Care Boards in England, with the **West Midlands highlighted in orange**. "
    "Data from [FINGERTIPS](https://fingertips.phe.org.uk) (OHID/UKHSA) "
    "and [OpenPrescribing](https://openprescribing.net) (NHS BSA)."
)

with st.sidebar:
    st.header("Settings")
    sex_filter = st.selectbox("Sex breakdown", ["Persons", "Female", "Male"])
    st.markdown("---")
    st.markdown(
        "**West Midlands ICBs:**  \n"
        "Birmingham & Solihull · Black Country · "
        "Coventry & Warwickshire · Herefordshire & Worcestershire · "
        "Shropshire, Telford & Wrekin · Staffordshire & Stoke-on-Trent"
    )
    st.markdown("---")
    st.caption(
        "All data from public APIs. Most recent year(s) shown per indicator. "
        "If an indicator is unavailable at ICB level a warning is shown."
    )

# ─────────────────────────────────────────────────────────────────────────────
# LOAD CORE DATASET
# ─────────────────────────────────────────────────────────────────────────────
with st.spinner("Loading hip fracture data from FINGERTIPS…"):
    hip = get_latest_icb(HIP_FRACTURE_ID, sex_filter)

if hip.empty:
    st.error(
        "Could not load hip fracture data from FINGERTIPS.  \n"
        "Check your internet connection and refresh the page."
    )
    st.stop()

hip = tag_wm(hip)
hip["Rank"] = hip["Value"].rank(ascending=False, method="min").astype(int)
n_total      = len(hip)
england_avg  = hip["Value"].mean()
wm_df        = hip[hip["Is WM"]]
non_wm_df    = hip[~hip["Is WM"]]

# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────
tab_ov, tab_rf, tab_rx, tab_housing, tab_data = st.tabs([
    "📊 Overview",
    "🔍 Risk Factors",
    "💊 Prescribing",
    "🏠 Housing & Care",
    "📋 Data",
])

# ═════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ═════════════════════════════════════════════════════════════════════════════
with tab_ov:
    st.subheader("Emergency hip fracture admissions (65+) — rate per 100,000")

    # ── Headline metrics ──────────────────────────────────────────────────────
    wm_avg   = wm_df["Value"].mean()
    excess   = (wm_avg / england_avg - 1) * 100
    top_wm   = wm_df.loc[wm_df["Value"].idxmax()] if not wm_df.empty else None
    n_above  = (wm_df["Value"] > england_avg).sum()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "West Midlands average",
        f"{wm_avg:.1f} /100k",
        delta=f"{excess:+.1f}% vs national",
        delta_color="inverse",
        help="Mean rate across all West Midlands ICBs",
    )
    c2.metric("England average", f"{england_avg:.1f} /100k")
    c3.metric("WM ICBs above national average", f"{n_above} / {len(wm_df)}")
    if top_wm is not None:
        c4.metric(
            "Highest WM ICB rate",
            f"{top_wm['Value']:.1f} /100k",
            delta=short_name(str(top_wm.get("Area Name", ""))),
            delta_color="off",
        )

    st.markdown("---")

    # ── Bar chart ─────────────────────────────────────────────────────────────
    n_show = st.slider(
        "Show top N ICBs", 10, n_total, 10, step=10, key="bar_n"
    )
    period_label = hip["Time period"].iloc[0] if "Time period" in hip.columns else "latest"
    plot_df = hip.nlargest(n_show, "Value").copy()

    fig = px.bar(
        plot_df,
        x="Value",
        y="Area Name",
        color="Region",
        color_discrete_map=COLOUR_MAP,
        orientation="h",
        hover_data={"Value": ":.1f", "Rank": True, "Time period": True},
        labels={"Value": "Rate per 100,000 (65+)", "Area Name": "ICB"},
        title=f"Top {n_show} ICBs — hip fracture admission rates ({period_label})",
    )
    fig.add_vline(
        x=england_avg,
        line_dash="dash",
        line_color="black",
        annotation_text=f"England avg {england_avg:.1f}",
        annotation_position="top right",
    )
    fig.update_layout(
        height=max(420, n_show * 32),
        yaxis_categoryorder="total ascending",
        legend_title_text="",
        margin=dict(l=260),
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Source: FINGERTIPS (OHID/UKHSA) — indicator 22401: Emergency hospital admissions "
        f"for hip fracture in people aged 65 and over. ICB level, {sex_filter}, {period_label}."
    )

    # ── Trend over time ───────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("Trend over time — West Midlands ICBs vs England average")

    with st.spinner("Loading trend data…"):
        trend_raw = get_all_periods_icb(HIP_FRACTURE_ID, sex_filter)

    if not trend_raw.empty and "Time period" in trend_raw.columns:
        trend_raw = tag_wm(trend_raw)

        eng_trend = (
            trend_raw.groupby("Time period")["Value"]
            .mean()
            .reset_index()
            .assign(**{"Area Name": "England average", "Is WM": False, "Region": "England avg"})
        )

        wm_trend = trend_raw[trend_raw["Is WM"]].copy()
        combined = pd.concat([wm_trend, eng_trend], ignore_index=True)

        wm_names_set = set(wm_trend["Area Name"].unique())
        c_map = {n: WM_COLOUR for n in wm_names_set}
        c_map["England average"] = "black"

        fig2 = px.line(
            combined,
            x="Time period",
            y="Value",
            color="Area Name",
            color_discrete_map=c_map,
            labels={"Value": "Rate per 100,000 (65+)", "Time period": "Year"},
            title="Hip fracture admission rates over time",
        )
        fig2.for_each_trace(
            lambda t: t.update(line=dict(dash="dash", width=2.5, color="black"))
            if t.name == "England average" else None
        )
        fig2.update_layout(height=430, legend_title_text="")
        st.plotly_chart(fig2, use_container_width=True)
        st.caption(
            "Source: FINGERTIPS (OHID/UKHSA) — indicator 22401. "
            f"ICB level, {sex_filter}. England average is mean across all ICBs per year."
        )

        # Distribution box plot
        st.markdown("---")
        st.subheader("Distribution of rates — West Midlands vs rest of England")

        if "Time period" in trend_raw.columns:
            available_years = sorted(trend_raw["Time period"].dropna().unique(), reverse=True)
            year_sel = st.selectbox("Select year", available_years[:5], key="yr_box")
            year_df = trend_raw[trend_raw["Time period"] == year_sel].copy()
        else:
            year_df = hip.copy()

        fig3 = px.box(
            year_df,
            x="Region",
            y="Value",
            color="Region",
            color_discrete_map=COLOUR_MAP,
            points="all",
            hover_name="Area Name",
            labels={"Value": "Rate per 100,000 (65+)"},
            title=f"Rate distribution — WM vs other ICBs ({year_sel if 'Time period' in trend_raw.columns else 'latest'})",
        )
        fig3.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig3, use_container_width=True)
        st.caption(
            "Source: FINGERTIPS (OHID/UKHSA) — indicator 22401. "
            f"ICB level, {sex_filter}. Each point represents one ICB."
        )
    else:
        st.info("Trend data not available.")


# ═════════════════════════════════════════════════════════════════════════════
# TAB 2 — RISK FACTORS
# ═════════════════════════════════════════════════════════════════════════════
with tab_rf:
    st.subheader("Risk factor explorer")
    st.markdown(
        "Select a risk factor to see how it correlates with hip fracture rates across all ICBs. "
        "West Midlands ICBs are highlighted in orange. "
        "OLS trendline shows the overall association."
    )

    selected_rf = st.selectbox("Risk factor", list(RISK_INDICATORS.keys()), key="rf_sel")
    rf_info = RISK_INDICATORS[selected_rf]

    with st.spinner(f"Loading {selected_rf}…"):
        rf_df = get_latest_icb(rf_info["id"], sex_filter)

    if rf_df.empty:
        st.warning(
            f"No data returned for **{selected_rf}** (FINGERTIPS indicator {rf_info['id']}). "
            "This indicator may not be available at ICB level, or the ID may have changed. "
            "Try a different indicator."
        )
    else:
        rf_df = tag_wm(rf_df)
        rf_period = rf_df["Time period"].iloc[0] if "Time period" in rf_df.columns else "latest"

        merged = (
            hip[["Area Code", "Area Name", "Value", "Is WM", "Region"]]
            .rename(columns={"Value": "Hip fracture rate"})
            .merge(
                rf_df[["Area Code", "Value"]].rename(columns={"Value": selected_rf}),
                on="Area Code",
                how="inner",
            )
        )

        if len(merged) < 5:
            st.warning("Too few matching ICBs to plot meaningfully.")
        else:
            fig_rf = px.scatter(
                merged,
                x=selected_rf,
                y="Hip fracture rate",
                color="Region",
                color_discrete_map=COLOUR_MAP,
                hover_name="Area Name",
                hover_data={"Region": False},
                labels={
                    selected_rf: f"{selected_rf}  [{rf_period}]",
                    "Hip fracture rate": "Hip fracture rate /100k (65+)",
                },
                title=f"Hip fracture rate vs {selected_rf}",
            )
            add_ols_trendline(fig_rf, merged[selected_rf], merged["Hip fracture rate"])
            fig_rf.update_traces(
                selector={"mode": "markers"}, marker=dict(size=10, opacity=0.78)
            )
            fig_rf.update_layout(height=500, legend_title_text="")
            st.plotly_chart(fig_rf, use_container_width=True)
            st.caption(
                f"Source: FINGERTIPS (OHID/UKHSA) — hip fracture indicator 22401; "
                f"{selected_rf} indicator {rf_info['id']}. ICB level, {sex_filter}, most recent year."
            )

            r_val = merged[["Hip fracture rate", selected_rf]].corr().iloc[0, 1]
            st.info(correlation_summary(r_val, len(merged)))

            # WM detail table
            st.markdown("**West Midlands ICBs:**")
            wm_detail = (
                merged[merged["Is WM"]]
                .sort_values("Hip fracture rate", ascending=False)
                .reset_index(drop=True)[["Area Name", "Hip fracture rate", selected_rf]]
            )
            wm_detail["Area Name"] = wm_detail["Area Name"].apply(short_name)
            st.dataframe(
                wm_detail.style.format({"Hip fracture rate": "{:.1f}", selected_rf: "{:.1f}"}),
                use_container_width=True,
            )

    # ── Multi-factor heatmap ──────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("Risk factor profile — all West Midlands ICBs (standardised)")
    st.markdown(
        "Z-scores relative to the national ICB average. **Red = worse than average.** "
        "Loaded on demand — click to expand."
    )

    if st.button("Load heatmap", key="heatmap_btn"):
        factor_series: dict[str, pd.Series] = {
            "Hip fracture rate": hip.set_index("Area Name")["Value"]
        }
        prog = st.progress(0, text="Loading indicators…")
        indicator_items = [
            (k, v) for k, v in RISK_INDICATORS.items()
        ]
        for i, (fname, finfo) in enumerate(indicator_items):
            fdf = get_latest_icb(finfo["id"], sex_filter)
            if not fdf.empty and "Area Name" in fdf.columns and "Value" in fdf.columns:
                factor_series[fname] = fdf.set_index("Area Name")["Value"]
            prog.progress(
                (i + 1) / len(indicator_items),
                text=f"Loaded: {fname}",
            )
        prog.empty()

        combined_df = pd.DataFrame(factor_series)
        wm_names = hip[hip["Is WM"]]["Area Name"].tolist()
        wm_heat = combined_df[combined_df.index.isin(wm_names)].dropna(how="all", axis=0)

        if len(wm_heat) >= 2:
            z = (wm_heat - combined_df.mean()) / combined_df.std()
            z = z.dropna(how="all", axis=1)
            z.index = z.index.map(short_name)
            z.columns = [c.replace(" — ", "\n").replace("(%)", "").replace("(per 100k)", "") for c in z.columns]

            fig_heat = px.imshow(
                z.T,
                color_continuous_scale="RdYlGn_r",
                aspect="auto",
                text_auto=".1f",
                labels={"x": "ICB", "y": "Indicator", "color": "Z-score"},
                title="Standardised risk factor profile — West Midlands ICBs",
            )
            fig_heat.update_layout(
                height=420,
                coloraxis_colorbar_title="Z-score",
                xaxis_tickangle=-30,
            )
            st.plotly_chart(fig_heat, use_container_width=True)
            st.caption(
                "Positive Z-score = above national ICB average. "
                "For most indicators here, higher = worse (red). "
                "Healthy life expectancy is inverted (lower = worse)."
            )
        else:
            st.warning("Not enough data to build the heatmap.")


# ═════════════════════════════════════════════════════════════════════════════
# TAB 3 — PRESCRIBING
# ═════════════════════════════════════════════════════════════════════════════
with tab_rx:
    st.subheader("Prescribing patterns relevant to hip fracture risk")
    st.markdown("""
**Bisphosphonates** (BNF 6.6.2) are first-line treatment for osteoporosis and reduce fracture risk.
Low prescribing rates may indicate under-treatment of osteoporosis in older people.

**Anticholinergic / high-risk drugs** are associated with increased falls risk, sedation, and cognitive
impairment in older people — all risk factors for hip fracture.

Data are at **Sub-ICB Location** (SICBL) level from OpenPrescribing (NHS BSA).
""")

    rx_tab_bis, rx_tab_anti = st.tabs(["Bisphosphonates", "Anticholinergic/Falls-risk drugs"])

    # ── Bisphosphonates ───────────────────────────────────────────────────────
    with rx_tab_bis:
        with st.spinner("Loading bisphosphonate data from OpenPrescribing…"):
            bis = fetch_op_sicbl(OP_BISPHOSPHONATE)

        if bis.empty:
            st.warning(
                "Could not load bisphosphonate data. "
                "The OpenPrescribing API may be temporarily unavailable."
            )
        else:
            bis["Is WM"] = bis["row_name"].str.contains(WM_PATTERN, case=False, na=False)
            bis["Region"] = bis["Is WM"].map({True: "West Midlands", False: "Other England"})

            latest_bis = bis[bis["date"] == bis["date"].max()].copy() if "date" in bis.columns else bis.copy()
            date_label = bis["date"].max().strftime("%b %Y") if "date" in bis.columns else "latest"

            if "items" not in latest_bis.columns:
                st.warning("Unexpected data format from OpenPrescribing.")
            else:
                metric_opts = {
                    "Items prescribed": "items",
                    "Actual cost (£)": "actual_cost",
                    "Cost per 1,000 patients (£)": "cost_per_1000",
                }
                rx_metric_name = st.selectbox("Metric", list(metric_opts.keys()), key="bis_metric")
                rx_metric = metric_opts[rx_metric_name]

                if rx_metric not in latest_bis.columns:
                    rx_metric = "items"
                    rx_metric_name = "Items prescribed"

                latest_bis = latest_bis.sort_values(rx_metric, ascending=False)
                top_n_bis = st.slider("Top N SICBLs", 20, len(latest_bis), min(60, len(latest_bis)), key="bis_n")
                plot_bis = latest_bis.head(top_n_bis)

                fig_bis = px.bar(
                    plot_bis,
                    x=rx_metric,
                    y="row_name",
                    color="Region",
                    color_discrete_map=COLOUR_MAP,
                    orientation="h",
                    labels={rx_metric: rx_metric_name, "row_name": "Sub-ICB Location"},
                    title=f"Bisphosphonate prescribing ({rx_metric_name}) — {date_label}",
                )
                fig_bis.update_layout(
                    height=max(400, top_n_bis * 18),
                    yaxis_categoryorder="total ascending",
                    legend_title_text="",
                    margin=dict(l=300),
                )
                st.plotly_chart(fig_bis, use_container_width=True)
                st.caption(
                    f"Source: OpenPrescribing.net (NHS BSA) — BNF section 6.6.2 (bisphosphonates). "
                    f"Sub-ICB Location level, {date_label}."
                )

                # Trend for WM
                wm_bis = bis[bis["Is WM"]].copy()
                if not wm_bis.empty and "date" in wm_bis.columns and rx_metric in wm_bis.columns:
                    st.markdown("**Bisphosphonate prescribing trend — West Midlands SICBLs**")
                    fig_bis_t = px.line(
                        wm_bis,
                        x="date",
                        y=rx_metric,
                        color="row_name",
                        labels={rx_metric: rx_metric_name, "date": "Date", "row_name": "Sub-ICB Location"},
                        title="Bisphosphonate prescribing over time — West Midlands",
                    )
                    fig_bis_t.update_layout(height=380, legend_title_text="")
                    st.plotly_chart(fig_bis_t, use_container_width=True)
                    st.caption(
                        "Source: OpenPrescribing.net (NHS BSA) — BNF section 6.6.2. "
                        "Sub-ICB Location level."
                    )

    # ── Anticholinergics / high-falls-risk drugs ──────────────────────────────
    with rx_tab_anti:
        st.markdown(
            "The following drug classes carry significant anticholinergic burden or are associated "
            "with falls risk in older people (STOPP/START criteria, Beers Criteria)."
        )

        anti_options = {
            "Urinary antispasmodics — antimuscarinics (BNF 7.4.2)": OP_ANTIMUSCARINIC,
            "Tricyclic antidepressants (BNF 4.3.1)": OP_TCA,
            "Antipsychotics (BNF 4.2.1)": OP_ANTIPSYCHOTIC,
            "Antihistamines — sedating, 1st gen (BNF 3.4.1)": OP_ANTIHISTAMINE,
        }

        selected_anti = st.selectbox("Drug class", list(anti_options.keys()), key="anti_sel")
        bnf_anti = anti_options[selected_anti]

        with st.spinner(f"Loading {selected_anti}…"):
            anti_df = fetch_op_sicbl(bnf_anti)

        if anti_df.empty:
            st.warning("No data returned. The OpenPrescribing API may be temporarily unavailable.")
        else:
            anti_df["Is WM"] = anti_df["row_name"].str.contains(WM_PATTERN, case=False, na=False)
            anti_df["Region"] = anti_df["Is WM"].map({True: "West Midlands", False: "Other England"})

            lat_anti = anti_df[anti_df["date"] == anti_df["date"].max()].copy() if "date" in anti_df.columns else anti_df.copy()
            date_anti = anti_df["date"].max().strftime("%b %Y") if "date" in anti_df.columns else "latest"

            if "items" in lat_anti.columns:
                lat_anti = lat_anti.sort_values("items", ascending=False)
                top_n_anti = st.slider("Top N SICBLs", 20, len(lat_anti), min(60, len(lat_anti)), key="anti_n")
                plot_anti = lat_anti.head(top_n_anti)

                fig_anti = px.bar(
                    plot_anti,
                    x="items",
                    y="row_name",
                    color="Region",
                    color_discrete_map=COLOUR_MAP,
                    orientation="h",
                    labels={"items": "Items prescribed", "row_name": "Sub-ICB Location"},
                    title=f"{selected_anti} — {date_anti}",
                )
                fig_anti.update_layout(
                    height=max(400, top_n_anti * 18),
                    yaxis_categoryorder="total ascending",
                    legend_title_text="",
                    margin=dict(l=300),
                )
                st.plotly_chart(fig_anti, use_container_width=True)
                st.caption(
                    f"Source: OpenPrescribing.net (NHS BSA) — {selected_anti}. "
                    f"Sub-ICB Location level, {date_anti}."
                )

                # Trend
                wm_anti = anti_df[anti_df["Is WM"]].copy()
                if not wm_anti.empty and "date" in wm_anti.columns:
                    fig_anti_t = px.line(
                        wm_anti,
                        x="date",
                        y="items",
                        color="row_name",
                        labels={"items": "Items", "date": "Date", "row_name": "Sub-ICB Location"},
                        title=f"{selected_anti} — West Midlands trend",
                    )
                    fig_anti_t.update_layout(height=360, legend_title_text="")
                    st.plotly_chart(fig_anti_t, use_container_width=True)
                    st.caption(
                        f"Source: OpenPrescribing.net (NHS BSA) — {selected_anti}. "
                        "Sub-ICB Location level."
                    )

        st.markdown("---")
        st.markdown("""
**Further investigation pointers:**

| Drug class | BNF | Risk mechanism |
|---|---|---|
| Benzodiazepines & Z-drugs | 4.1.1 / 4.1.2 | Sedation, postural hypotension, falls |
| Opioid analgesics | 4.7.2 | Sedation, confusion, falls |
| Loop diuretics | 2.2.2 | Volume depletion, postural hypotension |
| Alpha-blockers (BPH) | 7.4.1 | Postural hypotension |
| Systemic corticosteroids | 6.3.2 | Bone density loss (osteoporosis) |

Explore these on [OpenPrescribing.net](https://openprescribing.net) →
""")


# ═════════════════════════════════════════════════════════════════════════════
# TAB 4 — HOUSING & CARE
# ═════════════════════════════════════════════════════════════════════════════
with tab_housing:
    st.subheader("Housing, deprivation & care context")
    st.markdown(
        "Housing quality, deprivation, and living arrangements all affect hip fracture risk. "
        "Some indicators are only available at local authority (county/UA) level — these are "
        "shown against LA-level data rather than ICBs."
    )

    h_col1, h_col2 = st.columns([1, 1])

    with h_col1:
        st.markdown("#### Deprivation vs hip fracture rate (ICB level)")
        with st.spinner("Loading deprivation data…"):
            dep_df = get_latest_icb(93553, sex_filter)

        if dep_df.empty:
            st.warning("Deprivation data not available at ICB level from FINGERTIPS.")
        else:
            dep_df = tag_wm(dep_df)
            dep_merged = (
                hip[["Area Code", "Area Name", "Value", "Is WM", "Region"]]
                .rename(columns={"Value": "Hip fracture rate"})
                .merge(
                    dep_df[["Area Code", "Value"]].rename(columns={"Value": "IMD score"}),
                    on="Area Code",
                    how="inner",
                )
            )
            if len(dep_merged) >= 5:
                fig_dep = px.scatter(
                    dep_merged,
                    x="IMD score",
                    y="Hip fracture rate",
                    color="Region",
                    color_discrete_map=COLOUR_MAP,
                    hover_name="Area Name",
                    labels={"Hip fracture rate": "Hip fracture rate /100k (65+)"},
                    title="Hip fracture rate vs Deprivation (IMD)",
                )
                add_ols_trendline(fig_dep, dep_merged["IMD score"], dep_merged["Hip fracture rate"])
                fig_dep.update_traces(selector={"mode": "markers"}, marker=dict(size=10, opacity=0.78))
                fig_dep.update_layout(height=380, legend_title_text="")
                st.plotly_chart(fig_dep, use_container_width=True)
                st.caption(
                    "Source: FINGERTIPS (OHID/UKHSA) — hip fracture indicator 22401; "
                    "deprivation indicator 93553 (IMD average score). ICB level, most recent year."
                )
                r_dep = dep_merged[["Hip fracture rate", "IMD score"]].corr().iloc[0, 1]
                st.info(correlation_summary(r_dep, len(dep_merged)))
            else:
                st.warning("Too few matching areas.")

    with h_col2:
        st.markdown("#### Housing & social indicators (LA level)")
        st.info(
            "The indicators below are often published at local authority level only. "
            "They are shown here for context; direct ICB mapping is not always possible."
        )

        la_options = {
            "Fuel poverty (% households)": {"id": 90360, "area_type": AREA_COUNTY_UA},
            "Adults with depression (% — social isolation proxy)": {"id": 848, "area_type": AREA_COUNTY_UA},
            "Healthy life expectancy at 65": {"id": 90362, "area_type": AREA_COUNTY_UA},
        }
        la_sel = st.selectbox("Indicator", list(la_options.keys()), key="la_sel")
        la_info = la_options[la_sel]

        with st.spinner(f"Loading {la_sel}…"):
            la_df = get_latest_area(la_info["id"], la_info["area_type"], sex_filter)

        if la_df.empty:
            st.warning(f"No data for '{la_sel}' (indicator {la_info['id']}). Try FINGERTIPS directly.")
        else:
            la_df = tag_wm(la_df)
            la_df_sorted = la_df.sort_values("Value", ascending=False).head(40)
            fig_la = px.bar(
                la_df_sorted,
                x="Value",
                y="Area Name",
                color="Region",
                color_discrete_map=COLOUR_MAP,
                orientation="h",
                labels={"Value": la_sel, "Area Name": "Area"},
                title=f"{la_sel} — top 40 areas",
            )
            fig_la.update_layout(
                height=600,
                yaxis_categoryorder="total ascending",
                legend_title_text="",
                margin=dict(l=220),
            )
            st.plotly_chart(fig_la, use_container_width=True)
            st.caption(
                f"Source: FINGERTIPS (OHID/UKHSA) — indicator {la_info['id']} ({la_sel}). "
                "County & Unitary Authority level, most recent year."
            )

    # ── Care homes ────────────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("Residential & nursing home context")
    st.markdown("""
Care home quality and availability is directly relevant to hip fracture risk in older people.
The CQC publishes open data on registered providers:

**CQC API** — explore West Midlands care homes:
```
https://api.cqc.org.uk/public/v1/providers?region=West+Midlands&careHomeYN=Y
```

**Key signals to investigate from CQC data:**

| Signal | Why it matters |
|---|---|
| % beds in homes rated Good/Outstanding | Poor-quality homes may have inadequate fall prevention |
| Nurse-staffed (nursing home) vs residential beds per 1,000 aged 75+ | Availability shapes whether frail people receive adequate clinical support |
| CQC inspection history & enforcement actions | Indicator of sustained quality problems |
| Bed vacancy rates | High vacancies may reflect access barriers, pushing frail people into home care without support |

**FINGERTIPS indicators for care placements:**
- [Permanent admissions to residential/nursing care](https://fingertips.phe.org.uk) (indicator 92313 — older people)
- [Delayed transfers of care from hospital](https://fingertips.phe.org.uk)
""")

    # ── Multigenerational / single-person households ───────────────────────────
    st.markdown("---")
    st.subheader("Living arrangements")
    st.markdown("""
Living alone is both a risk factor for falls (no one to call for help) and delays in treatment
after a fall. Multigenerational households can be protective.

Census 2021 (ONS) data on household composition is available at local authority level:
- [ONS Nomis — Household composition by age](https://www.nomisweb.co.uk)
- [ONS Census 2021 — TS003 Household composition](https://www.ons.gov.uk/census)

FINGERTIPS indicator **93451** ("Older people living alone") may provide a proxy at some geographies.
""")
    with st.spinner("Checking for older people living alone indicator…"):
        alone_df = get_latest_icb(93451, sex_filter)
    if not alone_df.empty:
        alone_df = tag_wm(alone_df)
        fig_alone = px.bar(
            alone_df.sort_values("Value", ascending=False).head(40),
            x="Value",
            y="Area Name",
            color="Region",
            color_discrete_map=COLOUR_MAP,
            orientation="h",
            labels={"Value": "Older people living alone (%)", "Area Name": "ICB"},
            title="Older people living alone — top 40 ICBs",
        )
        fig_alone.update_layout(
            height=600,
            yaxis_categoryorder="total ascending",
            legend_title_text="",
            margin=dict(l=260),
        )
        st.plotly_chart(fig_alone, use_container_width=True)
        st.caption(
            "Source: FINGERTIPS (OHID/UKHSA) — indicator 93451 (older people living alone). "
            f"ICB level, {sex_filter}, most recent year."
        )
    else:
        st.info(
            "Indicator 93451 not available at ICB level. "
            "Use ONS Census 2021 (TS003) for LA-level household composition data."
        )


# ═════════════════════════════════════════════════════════════════════════════
# TAB 5 — DATA TABLE
# ═════════════════════════════════════════════════════════════════════════════
with tab_data:
    st.subheader("Hip fracture admission rates — full ICB table")
    st.markdown(
        "All rates are per 100,000 people aged 65+. "
        "West Midlands ICBs highlighted in orange. "
        "Download the full table as CSV below."
    )

    cols = ["Rank", "Area Name"]
    if "Parent Name" in hip.columns:
        cols.append("Parent Name")
    cols += ["Value", "Time period", "Region"]
    for ci_col in ["Lower CI 95.0 limit", "Upper CI 95.0 limit"]:
        if ci_col in hip.columns:
            cols.append(ci_col)

    display = hip[cols].copy().rename(columns={"Value": "Rate /100k"})

    styled = display.style.apply(
        lambda row: [
            "background-color: #fde8dc" if row.get("Region") == "West Midlands" else ""
            for _ in row
        ],
        axis=1,
    ).format({"Rate /100k": "{:.1f}"})

    st.dataframe(styled, use_container_width=True, height=620)

    st.download_button(
        "⬇ Download CSV",
        data=display.to_csv(index=False),
        file_name="hip_fractures_icb.csv",
        mime="text/csv",
    )

    st.markdown("---")
    st.caption(
        "**Source:** FINGERTIPS (Office for Health Improvements and Disparities / UKHSA). "
        "Indicator 22401: Emergency hospital admissions for hip fracture in people aged 65 and over. "
        f"Sex filter: {sex_filter}. "
        "West Midlands ICBs identified by parent NHS region name.  \n"
        "**Prescribing data source:** OpenPrescribing.net, NHS Business Services Authority. "
        "SICBL = Sub-Integrated Care Board Location (successor to CCG)."
    )
