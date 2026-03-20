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
import re
from io import StringIO, BytesIO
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
AREA_ICB = 221           # Integrated Care Board
AREA_REGION = 220        # NHS England Region
AREA_COUNTY_UA = 202     # County & Unitary Authority (pre-Apr 2023)
AREA_COUNTY_UA_2021 = 302 # Counties & UAs (2020/21–2022/23) — some indicators only here
AREA_COUNTY_UA_NEW = 502 # Counties & UAs (from Apr 2023) — newer indicators use this
AREA_DISTRICT = 101      # District & UA

HIP_FRACTURE_ID = 22401

# Indicators dict: display name -> {id, description, higher_is_worse}
# IDs verified against FINGERTIPS profiles; if an ID returns no data the app
# shows a warning and moves on gracefully.
RISK_INDICATORS: dict[str, dict] = {
    "Physically inactive adults (%)": {
        "id": 93015,
        "alt_ids": [93014],  # 93015 = Active Lives Survey; 93014 = older version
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
        "id": 93765,
        "desc": "Admission episodes for alcohol-related conditions (broad measure, per 100k)",
        "higher_is_worse": True,
    },
    "Healthy life expectancy at 65 (years)": {
        "id": 93505,
        "desc": "Healthy life expectancy at age 65 (PHOF A01a)",
        "higher_is_worse": False,
    },
}

# Housing / deprivation indicators (some only available at LA level)
HOUSING_INDICATORS: dict[str, dict] = {
    "Deprivation — IMD average score": {"id": 93553, "area_type": AREA_ICB},
    "Fuel poverty (% households)": {"id": 90360, "area_type": AREA_COUNTY_UA},
    "Homes with damp/disrepair — poor housing (% households)": {"id": 93264, "area_type": AREA_COUNTY_UA},
    "Overcrowded households (%)": {"id": 93262, "area_type": AREA_COUNTY_UA},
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
    # Metropolitan district LAs not captured by the above
    "Dudley", "Sandwell", "Walsall", "Wolverhampton", "Telford",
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
        df_sex = df[df["Sex"].str.strip() == sex]
        if len(df_sex) < 5 and sex == "Persons":
            # Indicator only has Male/Female rows (e.g. HLE at 65) — average them per area
            df_mf = df[df["Sex"].str.strip().isin(["Male", "Female"])].copy()
            if not df_mf.empty:
                df_mf["Value"] = pd.to_numeric(df_mf.get("Value", pd.Series(dtype=float)), errors="coerce")
                df_mf = df_mf[df_mf["Value"].notna()]
                sort_col_mf = "Time period Sortable" if "Time period Sortable" in df_mf.columns else "Time period"
                if sort_col_mf in df_mf.columns:
                    df_mf = df_mf.sort_values(sort_col_mf, ascending=False)
                df_mf = df_mf.drop_duplicates(subset=["Area Code", "Sex"])
                agg = {"Value": "mean"}
                for col in ["Area Name", "Parent Name", "Parent Code", "Area Type",
                            "Time period", "Time period Sortable"]:
                    if col in df_mf.columns:
                        agg[col] = "first"
                df = df_mf.groupby("Area Code", as_index=False).agg(agg)
                df["Sex"] = "Male+Female avg"
                if "Area Name" in df.columns:
                    df["Area Name"] = df["Area Name"].apply(short_name)
                return df.reset_index(drop=True)
        df = df_sex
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
    if "Area Name" in df.columns:
        df["Area Name"] = df["Area Name"].apply(short_name)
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


def get_latest_best_geo(
    indicator_id: int,
    sex: str = "Persons",
    extra_ids=None,
):
    """Return (df, geo_label) at the finest geography that yields ≥5 areas.

    Tries ICB → County/UA → District/UA for each indicator_id in turn.
    extra_ids is a list of fallback FINGERTIPS indicator IDs to try if the
    primary id returns nothing at any level.
    """
    ids_to_try = [indicator_id] + (extra_ids or [])
    for ind_id in ids_to_try:
        for area_type, label in [
            (AREA_ICB,            "ICB"),
            (AREA_COUNTY_UA,      "County/UA"),
            (AREA_COUNTY_UA_NEW,  "County/UA"),
            (AREA_COUNTY_UA_2021, "County/UA"),
            (AREA_DISTRICT,       "District/UA"),
        ]:
            df = get_latest_area(ind_id, area_type, sex)
            if len(df) >= 5:
                return df, label
    return pd.DataFrame(), "not available"


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_op_sicbl(bnf_code: str) -> tuple[pd.DataFrame, str]:
    """Fetch prescribing data from OpenPrescribing with disk cache and fallback.

    Tries spending_by_sicbl (post-2022) then spending_by_ccg (legacy).
    Returns (dataframe, source_description).
    """
    cache_file = _CACHE_DIR / f"op_{bnf_code}.csv"

    endpoints = [
        ("https://openprescribing.net/api/1.0/spending_by_sicbl/", "SICBL"),
        ("https://openprescribing.net/api/1.0/spending_by_ccg/", "CCG (legacy)"),
    ]

    _OP_HEADERS = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0 Safari/537.36"
        ),
        "Accept": "application/json",
        "Referer": "https://openprescribing.net/",
    }

    last_error = ""
    for url, label in endpoints:
        try:
            r = requests.get(
                url,
                params={"code": bnf_code, "format": "json"},
                timeout=45,
                headers=_OP_HEADERS,
            )
            r.raise_for_status()
            data = r.json()
            if not data:
                continue
            df = pd.DataFrame(data)
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"])
            df.to_csv(cache_file, index=False)
            return df, label
        except requests.exceptions.SSLError as e:
            # Only bypass SSL verification when the error is specifically SSL-related
            last_error = str(e)
            try:
                r = requests.get(
                    url,
                    params={"code": bnf_code, "format": "json"},
                    timeout=45,
                    headers=_OP_HEADERS,
                    verify=False,
                )
                r.raise_for_status()
                data = r.json()
                if not data:
                    continue
                df = pd.DataFrame(data)
                if "date" in df.columns:
                    df["date"] = pd.to_datetime(df["date"])
                df.to_csv(cache_file, index=False)
                return df, label
            except Exception as e2:
                last_error = str(e2)
        except Exception as e:
            last_error = str(e)

    # Fall back to disk cache — handles both CSV and JSON-saved-as-csv files
    if cache_file.exists():
        try:
            raw = cache_file.read_text(encoding="utf-8").strip()
            if raw.startswith("[") or raw.startswith("{"):
                import json
                data = json.loads(raw)
                df = pd.DataFrame(data if isinstance(data, list) else [data])
            else:
                df = pd.read_csv(cache_file)
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"])
            return df, "disk cache"
        except Exception:
            pass

    return pd.DataFrame(), f"unavailable — {last_error[:120]}"


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_cqc_carehomes() -> pd.DataFrame:
    """Download the CQC Care Directory CSV from the CQC website.

    The CQC public API now returns 403; this function instead fetches the
    weekly-updated CSV published at cqc.org.uk/about-us/transparency/using-cqc-data.
    The processed result is disk-cached so subsequent loads are instant.
    """
    cache_file = _CACHE_DIR / "cqc_carehomes.csv"
    if cache_file.exists():
        try:
            return pd.read_csv(cache_file, low_memory=False)
        except Exception:
            pass

    _HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

    # Scrape the transparency page to find the current ratings ODS URL
    ods_url = None
    try:
        page_r = requests.get(
            "https://www.cqc.org.uk/about-us/transparency/using-cqc-data",
            timeout=30, headers=_HEADERS,
        )
        page_r.raise_for_status()
        urls = re.findall(
            r'https://www\.cqc\.org\.uk/sites/default/files/[^"\'<> ]+Latest_ratings\.ods',
            page_r.text,
        )
        if urls:
            ods_url = urls[0]
    except Exception:
        pass

    if not ods_url:
        return pd.DataFrame()

    # Download the ratings ODS (~25 MB) — stream to handle SSL quirks
    try:
        import zipfile as _zipfile
        from xml.etree import ElementTree as _ET

        ods_r = requests.get(ods_url, timeout=180, headers=_HEADERS, verify=False, stream=True)
        ods_r.raise_for_status()
        ods_bytes = b"".join(ods_r.iter_content(65536))

        z = _zipfile.ZipFile(BytesIO(ods_bytes))
        with z.open("content.xml") as f:
            tree = _ET.parse(f)

        root = tree.getroot()
        _ns = {
            "table": "urn:oasis:names:tc:opendocument:xmlns:table:1.0",
            "text":  "urn:oasis:names:tc:opendocument:xmlns:text:1.0",
        }

        def _row_vals(row):
            out = []
            for c in row.findall("table:table-cell", _ns):
                p = c.find(".//text:p", _ns)
                val = p.text if p is not None else ""
                out.append(val)
                repeat = c.get("{urn:oasis:names:tc:opendocument:xmlns:table:1.0}number-columns-repeated")
                if repeat and int(repeat) > 1:
                    out.extend([val] * (int(repeat) - 1))
            return out

        sheets = root.findall(".//table:table", _ns)
        # Sheet 1 = Locations (sheet 0 = README)
        loc_sheet = next((s for s in sheets if "ocation" in (s.get("{urn:oasis:names:tc:opendocument:xmlns:table:1.0}name") or "")), sheets[1])
        sheet_rows = loc_sheet.findall("table:table-row", _ns)

        header = _row_vals(sheet_rows[0])
        def _col(name):
            try: return header.index(name)
            except ValueError: return None

        i_name = _col("Location Name")
        i_care = _col("Care Home?")
        i_la   = _col("Location Local Authority")
        i_reg  = _col("Location Region")
        i_dom  = _col("Domain")
        i_rat  = _col("Latest Rating")

        if None in (i_name, i_la, i_reg, i_dom, i_rat):
            return pd.DataFrame()

        records = []
        for row in sheet_rows[1:]:
            vals = _row_vals(row)
            if len(vals) <= max(v for v in [i_name, i_care, i_la, i_reg, i_dom, i_rat] if v is not None):
                continue
            if (i_care is None or vals[i_care] == "Y") and vals[i_dom] == "Overall":
                records.append({
                    "name":           vals[i_name],
                    "localAuthority": vals[i_la],
                    "region":         vals[i_reg],
                    "rating":         vals[i_rat] or "Not yet inspected",
                    "numberOfBeds":   None,
                })

        if not records:
            return pd.DataFrame()

        df = pd.DataFrame(records)
        df.to_csv(cache_file, index=False)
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
    """Return a concise display name: strip [codes], 'NHS ' prefix,
    shorten 'Integrated Care Board' → 'ICB'."""
    if not isinstance(name, str):
        return str(name)
    name = re.sub(r"\s*\[.*?\]", "", name)                              # strip [area code]
    name = name.replace("NHS ", "")                                     # strip NHS prefix
    name = re.sub(r"\s+Integrated Care Board", " ICB", name, flags=re.IGNORECASE)
    name = re.sub(r"\s+", " ", name)                                    # collapse double spaces
    return name.strip()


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
    fig.add_vline(x=england_avg, line_dash="dash", line_color="black")
    fig.add_annotation(
        x=england_avg, y=1.01,
        xref="x", yref="paper",
        text=f"England avg: {england_avg:.1f}",
        showarrow=False,
        xanchor="left", yanchor="bottom",
        font=dict(color="black", size=12),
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
        "Select a risk factor to see how it correlates with hip fracture rates. "
        "Where data is available at **ICB level**, a scatter plot against hip fracture rates is shown. "
        "Where ICB data is absent, the indicator is shown at **local authority (County/UA) level** "
        "with West Midlands areas in orange."
    )

    selected_rf = st.selectbox("Risk factor", list(RISK_INDICATORS.keys()), key="rf_sel")
    rf_info = RISK_INDICATORS[selected_rf]

    with st.spinner(f"Loading {selected_rf}…"):
        rf_df, geo_level = get_latest_best_geo(
            rf_info["id"],
            sex_filter,
            extra_ids=rf_info.get("alt_ids"),
        )
        # Remap geo_level to a cleaner label used later in the scatter/bar logic
        if geo_level == "ICB":
            rf_df_for_scatter = True   # same geo as hip fractures → scatter possible
        else:
            rf_df_for_scatter = False

    if rf_df.empty:
        st.warning(
            f"No data found for **{selected_rf}** (FINGERTIPS indicator {rf_info['id']}) "
            "at ICB, County/UA, or District level."
        )
    else:
        rf_df     = tag_wm(rf_df)
        rf_period = rf_df["Time period"].iloc[0] if "Time period" in rf_df.columns else "latest"

        if rf_df_for_scatter:
            # ── Scatter: risk factor vs hip fracture rate (same geography) ──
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
                st.warning("Too few matching ICBs to plot.")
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
                    title=f"Hip fracture rate vs {selected_rf} — ICB level",
                )
                add_ols_trendline(fig_rf, merged[selected_rf], merged["Hip fracture rate"])
                fig_rf.update_traces(selector={"mode": "markers"}, marker=dict(size=10, opacity=0.78))
                fig_rf.update_layout(height=500, legend_title_text="")
                st.plotly_chart(fig_rf, use_container_width=True)
                st.caption(
                    f"Source: FINGERTIPS (OHID/UKHSA) — hip fracture indicator 22401; "
                    f"{selected_rf} indicator {rf_info['id']}. ICB level, {sex_filter}, {rf_period}."
                )
                r_val = merged[["Hip fracture rate", selected_rf]].corr().iloc[0, 1]
                st.info(correlation_summary(r_val, len(merged)))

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

        else:
            # ── Bar chart: indicator at LA level (hip fracture rates not available at same geo) ──
            st.info(
                f"**{selected_rf}** is not available at ICB level — showing at "
                f"**{geo_level}** level. West Midlands areas in orange.  \n"
                "A direct scatter against hip fracture rates is not possible across different geographies."
            )
            rf_sorted = rf_df.sort_values("Value", ascending=False)
            n_la = st.slider(
                "Show top N areas", 20, len(rf_sorted), min(50, len(rf_sorted)),
                step=10, key="rf_la_n"
            )
            fig_rf_la = px.bar(
                rf_sorted.head(n_la),
                x="Value",
                y="Area Name",
                color="Region",
                color_discrete_map=COLOUR_MAP,
                orientation="h",
                labels={"Value": selected_rf, "Area Name": geo_level},
                title=f"{selected_rf} — top {n_la} {geo_level}s ({rf_period})",
            )
            fig_rf_la.update_layout(
                height=max(420, n_la * 28),
                yaxis_categoryorder="total ascending",
                legend_title_text="",
                margin=dict(l=220),
            )
            st.plotly_chart(fig_rf_la, use_container_width=True)
            st.caption(
                f"Source: FINGERTIPS (OHID/UKHSA) — indicator {rf_info['id']} ({selected_rf}). "
                f"{geo_level} level, {sex_filter}, {rf_period}."
            )

            # WM summary table
            wm_la = rf_df[rf_df["Is WM"]].sort_values("Value", ascending=False).reset_index(drop=True)
            if not wm_la.empty:
                st.markdown(f"**West Midlands areas ({geo_level}):**")
                st.dataframe(
                    wm_la[["Area Name", "Value"]].rename(columns={"Value": selected_rf})
                    .style.format({selected_rf: "{:.1f}"}),
                    use_container_width=True,
                )

    # ── Multi-factor heatmap ──────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("Risk factor profile — all West Midlands ICBs (standardised)")
    st.markdown(
        "Z-scores relative to the national ICB average. **Red = worse than average.**"
    )

    with st.spinner("Loading risk factor profile…"):
        factor_series: dict[str, pd.Series] = {
            "Hip fracture rate": hip.set_index("Area Name")["Value"]
        }
        prog = st.progress(0, text="Loading indicators…")
        indicator_items = list(RISK_INDICATORS.items())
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
            bis, bis_source = fetch_op_sicbl(OP_BISPHOSPHONATE)

        if bis.empty:
            st.warning(
                f"Could not load bisphosphonate data ({bis_source}). "
                "The OpenPrescribing API may be temporarily unavailable or the BNF code "
                "may not match current data. Try refreshing — data is disk-cached once loaded."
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
            anti_df, anti_source = fetch_op_sicbl(bnf_anti)

        if anti_df.empty:
            st.warning(
                f"No data returned for {selected_anti} ({anti_source}). "
                "Try refreshing — data is disk-cached once loaded successfully."
            )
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
        "Housing quality, deprivation, living arrangements and care home provision all affect "
        "hip fracture risk. Data are shown at the finest available geography; where only "
        "local authority (County/UA) data exist, West Midlands LAs are highlighted in orange."
    )

    # ── Section 1: Deprivation (ICB) ─────────────────────────────────────────
    st.markdown("### Deprivation")
    h_col1, h_col2 = st.columns(2)

    with h_col1:
        st.markdown("#### IMD score vs hip fracture rate (ICB level)")
        with st.spinner("Loading deprivation data…"):
            dep_df = get_latest_icb(93553, sex_filter)
        if dep_df.empty:
            st.warning("Deprivation (IMD) data not available at ICB level.")
        else:
            dep_df = tag_wm(dep_df)
            dep_merged = (
                hip[["Area Code", "Area Name", "Value", "Is WM", "Region"]]
                .rename(columns={"Value": "Hip fracture rate"})
                .merge(
                    dep_df[["Area Code", "Value"]].rename(columns={"Value": "IMD score"}),
                    on="Area Code", how="inner",
                )
            )
            if len(dep_merged) >= 5:
                fig_dep = px.scatter(
                    dep_merged, x="IMD score", y="Hip fracture rate",
                    color="Region", color_discrete_map=COLOUR_MAP,
                    hover_name="Area Name",
                    labels={"Hip fracture rate": "Hip fracture rate /100k (65+)"},
                    title="Hip fracture rate vs Deprivation (IMD)",
                )
                add_ols_trendline(fig_dep, dep_merged["IMD score"], dep_merged["Hip fracture rate"])
                fig_dep.update_traces(selector={"mode": "markers"}, marker=dict(size=10, opacity=0.78))
                fig_dep.update_layout(height=400, legend_title_text="")
                st.plotly_chart(fig_dep, use_container_width=True)
                st.caption(
                    "Source: FINGERTIPS (OHID/UKHSA) — indicator 93553 (IMD) & 22401 (hip fractures). ICB level."
                )
                r_dep = dep_merged[["Hip fracture rate", "IMD score"]].corr().iloc[0, 1]
                st.info(correlation_summary(r_dep, len(dep_merged)))

    with h_col2:
        st.markdown("#### Fuel poverty")
        with st.spinner("Loading fuel poverty data…"):
            fuel_df, fuel_geo = get_latest_best_geo(90360, sex_filter)
        if fuel_df.empty:
            st.warning("Fuel poverty data not available.")
        else:
            fuel_df = tag_wm(fuel_df)
            fuel_sorted = fuel_df.sort_values("Value", ascending=False).head(40)
            fig_fuel = px.bar(
                fuel_sorted, x="Value", y="Area Name",
                color="Region", color_discrete_map=COLOUR_MAP, orientation="h",
                labels={"Value": "Fuel poverty (%)", "Area Name": "Area"},
                title=f"Fuel poverty — top 40 {fuel_geo}s",
            )
            fig_fuel.update_layout(
                height=max(420, len(fuel_sorted) * 28),
                yaxis_categoryorder="total ascending",
                legend_title_text="", margin=dict(l=200),
            )
            st.plotly_chart(fig_fuel, use_container_width=True)
            st.caption(f"Source: FINGERTIPS (OHID/UKHSA) — indicator 90360 (fuel poverty). {fuel_geo} level.")

    # ── Section 2: Housing quality ────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### Housing quality & overcrowding")

    hq_options = {
        "Adults with depression (% — social isolation proxy)": 848,
        "Healthy life expectancy at 65 (years)": 93505,
        "Permanent admissions to residential/nursing care (per 100k 65+)": 92313,
    }
    hq_sel = st.selectbox("Indicator", list(hq_options.keys()), key="hq_sel")
    hq_id = hq_options[hq_sel]

    with st.spinner(f"Loading {hq_sel}…"):
        hq_df, hq_geo = get_latest_best_geo(hq_id, sex_filter)

    if hq_df.empty:
        st.warning(f"No data available for '{hq_sel}' (indicator {hq_id}).")
    else:
        hq_df = tag_wm(hq_df)
        hq_sorted = hq_df.sort_values("Value", ascending=False).head(50)
        hq_period = hq_df["Time period"].iloc[0] if "Time period" in hq_df.columns else "latest"
        fig_hq = px.bar(
            hq_sorted, x="Value", y="Area Name",
            color="Region", color_discrete_map=COLOUR_MAP, orientation="h",
            labels={"Value": hq_sel, "Area Name": hq_geo},
            title=f"{hq_sel} — top 50 {hq_geo}s ({hq_period})",
        )
        fig_hq.update_layout(
            height=max(420, len(hq_sorted) * 28),
            yaxis_categoryorder="total ascending",
            legend_title_text="", margin=dict(l=220),
        )
        st.plotly_chart(fig_hq, use_container_width=True)
        st.caption(
            f"Source: FINGERTIPS (OHID/UKHSA) — indicator {hq_id} ({hq_sel}). "
            f"{hq_geo} level, {sex_filter}, {hq_period}."
        )

    # ── Section 3: Living arrangements ───────────────────────────────────────
    st.markdown("---")
    st.markdown("### Living arrangements")
    st.markdown(
        "Living alone is a risk factor for falls (no one to call for help) "
        "and delays treatment after a fall."
    )

    alone_col1, alone_col2 = st.columns(2)

    with alone_col1:
        st.markdown("#### Older people living alone — FINGERTIPS")
        with st.spinner("Loading older people living alone…"):
            alone_df = get_latest_icb(93451, sex_filter)
            alone_geo = "ICB"
            if len(alone_df) < 5:
                alone_df = get_latest_area(93451, AREA_COUNTY_UA, sex_filter)
                alone_geo = "County / UA"

        if not alone_df.empty:
            alone_df = tag_wm(alone_df)
            alone_period = alone_df["Time period"].iloc[0] if "Time period" in alone_df.columns else "latest"
            fig_alone = px.bar(
                alone_df.sort_values("Value", ascending=False).head(40),
                x="Value", y="Area Name",
                color="Region", color_discrete_map=COLOUR_MAP, orientation="h",
                labels={"Value": "Older people living alone (%)", "Area Name": alone_geo},
                title=f"Older people living alone — top 40 {alone_geo}s",
            )
            fig_alone.update_layout(
                height=max(420, 40 * 28),
                yaxis_categoryorder="total ascending",
                legend_title_text="", margin=dict(l=230),
            )
            st.plotly_chart(fig_alone, use_container_width=True)
            st.caption(
                f"Source: FINGERTIPS (OHID/UKHSA) — indicator 93451. "
                f"{alone_geo} level, {sex_filter}, {alone_period}."
            )
        else:
            st.info("Indicator 93451 not available. Try ONS Census 2021 (TS003) via Nomis.")

    with alone_col2:
        st.markdown("#### ONS Census 2021 — single-person households (65+)")
        st.markdown(
            "Household composition by age from Census 2021 (TS003), "
            "lower-tier local authority level."
        )

        nomis_cache = _CACHE_DIR / "nomis_hhcomp_65plus.csv"

        @st.cache_data(ttl=86400, show_spinner=False)
        def fetch_nomis_hhcomp() -> pd.DataFrame:
            """Fetch Census 2021 TS003 one-person households aged 66+ from Nomis.

            Tries NM_2072_1 (TS003) then NM_2084_1 (TS011) as fallback.
            Uses bulk-download format without a `select` filter so the
            response always has all columns even if variable codes differ.
            """
            # Candidate URLs: dataset NM_2072_1 is TS003 (Household composition)
            # Variable c2021_hhcomp_15=1 selects "One-person household" total;
            # if that yields nothing try c2021_hhcomp_12=7 (Aged 66+)
            candidates = [
                (
                    "https://www.nomisweb.co.uk/api/v01/dataset/NM_2072_1.data.csv"
                    "?geography=TYPE464&c2021_hhcomp_15=1&measures=20100",
                    "TS003/NM_2072_1 (one-person households, all ages)",
                ),
                (
                    "https://www.nomisweb.co.uk/api/v01/dataset/NM_2072_1.data.csv"
                    "?geography=TYPE464&measures=20100",
                    "TS003/NM_2072_1 (all household types)",
                ),
                (
                    "https://www.nomisweb.co.uk/api/v01/dataset/NM_2084_1.data.csv"
                    "?geography=TYPE464&measures=20100",
                    "NM_2084_1 (all categories)",
                ),
            ]
            for url, desc in candidates:
                try:
                    r = requests.get(url, timeout=45)
                    r.raise_for_status()
                    if not r.text.strip():
                        continue
                    df = pd.read_csv(StringIO(r.text))
                    if df.empty or len(df.columns) == 0:
                        continue
                    df.columns = [c.strip().upper() for c in df.columns]
                    return df
                except Exception:
                    continue
            return pd.DataFrame()

        with st.spinner("Fetching Census 2021 household composition from Nomis…"):
            # Use disk cache if available
            if nomis_cache.exists():
                nomis_raw = pd.read_csv(nomis_cache)
                nomis_raw.columns = [c.strip().upper() for c in nomis_raw.columns]
            else:
                nomis_raw = fetch_nomis_hhcomp()
                if not nomis_raw.empty:
                    nomis_raw.to_csv(nomis_cache, index=False)

        if nomis_raw.empty:
            st.info(
                "Census 2021 data could not be fetched automatically from Nomis. "
                "To add this data manually: download table TS003 from "
                "[ONS Nomis](https://www.nomisweb.co.uk) → save as "
                f"`{nomis_cache.name}` in the `cache/` folder, then refresh."
            )
        else:
            # Find geography name column — check standard API names first, then
            # the manual-download format which uses a plain "Area" or "Geography" column
            cols_upper = {c: c.upper() for c in nomis_raw.columns}
            name_col = next(
                (c for c in nomis_raw.columns if "GEOGRAPHY_NAME" in cols_upper[c]
                 or (cols_upper[c].startswith("GEO") and "NAME" in cols_upper[c])),
                next(
                    (c for c in nomis_raw.columns if cols_upper[c] in ("AREA", "GEOGRAPHY", "LA_NAME")),
                    next((c for c in nomis_raw.columns if "NAME" in cols_upper[c]), None),
                ),
            )
            # Find value column — standard API uses OBS_VALUE; manual downloads often use a year ("2021")
            val_col = next(
                (c for c in nomis_raw.columns if "OBS_VALUE" in cols_upper[c]),
                next(
                    (c for c in nomis_raw.columns if re.match(r"^\d{4}$", str(c))),
                    next((c for c in nomis_raw.columns if "VALUE" in cols_upper[c] or "OBS" in cols_upper[c]), None),
                ),
            )
            if name_col and val_col:
                nomis_df = nomis_raw[[name_col, val_col]].copy()
                nomis_df.columns = ["Area Name", "Value"]
                # Strip geography prefixes like "lacu2023:" added by some Nomis downloads
                nomis_df["Area Name"] = nomis_df["Area Name"].str.replace(
                    r"^[a-z]+\d+:", "", regex=True
                ).apply(short_name)
                # Parse comma-formatted numbers (e.g. "40,930")
                nomis_df["Value"] = (
                    nomis_df["Value"].astype(str).str.replace(",", "", regex=False)
                )
                nomis_df["Value"] = pd.to_numeric(nomis_df["Value"], errors="coerce")
                nomis_df = nomis_df[nomis_df["Value"].notna()]
                nomis_df = tag_wm(nomis_df)
                top_nomis = nomis_df.sort_values("Value", ascending=False).head(40)
                fig_nomis = px.bar(
                    top_nomis, x="Value", y="Area Name",
                    color="Region", color_discrete_map=COLOUR_MAP, orientation="h",
                    labels={"Value": "Count", "Area Name": "LA"},
                    title="Single-person households (Census 2021) — top 40 LAs",
                )
                fig_nomis.update_layout(
                    height=max(420, len(top_nomis) * 28),
                    yaxis_categoryorder="total ascending",
                    legend_title_text="", margin=dict(l=220),
                )
                st.plotly_chart(fig_nomis, use_container_width=True)
                st.caption(
                    "Source: ONS Census 2021 (TS003 via Nomis) — one-person households. "
                    "Lower-tier local authority level."
                )
            else:
                st.info(
                    "Census 2021 data downloaded but column layout was unexpected. "
                    f"Columns found: {', '.join(nomis_raw.columns[:8])}. "
                    "Please check the Nomis data format."
                )

    # ── Section 4: CQC care home data ────────────────────────────────────────
    st.markdown("---")
    st.markdown("### Care home provision & quality (CQC)")
    st.markdown(
        "Poor-quality care homes and low bed availability may increase hip fracture risk. "
        "Data from the CQC Care Directory (cqc.org.uk) — **first load downloads ~18 MB and caches to disk** "
        "(subsequent loads are instant)."
    )

    with st.spinner("Loading CQC care home data (first run downloads ~18 MB)…"):
        cqc_df = fetch_cqc_carehomes()

    if cqc_df.empty:
        st.warning(
            "Could not fetch CQC data. The CQC website may be temporarily unavailable. "
            "Try refreshing — data is disk-cached once loaded."
        )
    else:
        cqc_df = cqc_df.copy()
        cqc_df["Is WM"] = cqc_df["localAuthority"].str.contains(WM_PATTERN, case=False, na=False) | \
                          cqc_df["region"].str.contains("West Midlands", case=False, na=False)
        cqc_df["Area"] = cqc_df["Is WM"].map({True: "West Midlands", False: "Other England"})

        rating_order = ["Outstanding", "Good", "Requires improvement", "Inadequate", "Not yet inspected"]
        cqc_df["rating"] = cqc_df["rating"].fillna("Not yet inspected")

        cqc_col1, cqc_col2 = st.columns(2)

        with cqc_col1:
            st.markdown("#### Ratings distribution — WM vs England")
            rating_counts = (
                cqc_df.groupby(["Area", "rating"]).size()
                .reset_index(name="count")
            )
            totals = rating_counts.groupby("Area")["count"].transform("sum")
            rating_counts["pct"] = rating_counts["count"] / totals * 100
            rating_counts["rating"] = pd.Categorical(rating_counts["rating"], categories=rating_order, ordered=True)
            rating_counts = rating_counts.sort_values("rating")
            fig_ratings = px.bar(
                rating_counts,
                x="pct", y="Area", color="rating",
                orientation="h", barmode="stack",
                color_discrete_map={
                    "Outstanding":          "#1a7741",
                    "Good":                 "#78c15a",
                    "Requires improvement": "#f5a623",
                    "Inadequate":           "#d0021b",
                    "Not yet inspected":    "#aaaaaa",
                },
                labels={"pct": "% of care homes", "Area": "", "rating": "CQC rating"},
                title="CQC ratings — West Midlands vs England",
            )
            fig_ratings.update_layout(height=280, legend_title_text="")
            st.plotly_chart(fig_ratings, use_container_width=True)
            st.caption("Source: CQC Care Directory (cqc.org.uk). Care home locations, all England.")

        wm_cqc = cqc_df[cqc_df["Is WM"]].copy()
        with cqc_col2:
            st.markdown("#### % homes rated Good or Outstanding by LA (WM)")
            if not wm_cqc.empty:
                wm_cqc["good_outstanding"] = wm_cqc["rating"].isin(["Outstanding", "Good"])
                has_beds = "numberOfBeds" in wm_cqc.columns and wm_cqc["numberOfBeds"].notna().any()
                agg_dict = {"total": ("rating", "count"), "good_pct": ("good_outstanding", lambda x: x.mean() * 100)}
                if has_beds:
                    agg_dict["total_beds"] = ("numberOfBeds", "sum")
                la_summary = (
                    wm_cqc.groupby("localAuthority").agg(**agg_dict)
                    .reset_index().sort_values("good_pct", ascending=True)
                )
                fig_la_cqc = px.bar(
                    la_summary, x="good_pct", y="localAuthority",
                    orientation="h",
                    color_discrete_sequence=[WM_COLOUR],
                    hover_data={"total": True, "total_beds": True} if has_beds else {"total": True},
                    labels={"good_pct": "% rated Good/Outstanding", "localAuthority": "Local Authority",
                            "total": "No. of homes", "total_beds": "Total beds"},
                    title="Care home quality — West Midlands LAs",
                )
                fig_la_cqc.update_layout(
                    height=max(320, len(la_summary) * 30),
                    yaxis_categoryorder="total ascending",
                    margin=dict(l=180),
                )
                st.plotly_chart(fig_la_cqc, use_container_width=True)
                st.caption("Source: CQC Care Directory. West Midlands care homes only.")
            else:
                st.info("No West Midlands care homes identified — check area name matching.")

        st.markdown("**West Midlands care home summary by local authority:**")
        if not wm_cqc.empty:
            summary_agg = dict(
                Homes=("rating", "count"),
                Outstanding=("rating", lambda x: (x == "Outstanding").sum()),
                Good=("rating", lambda x: (x == "Good").sum()),
                Requires_improvement=("rating", lambda x: (x == "Requires improvement").sum()),
                Inadequate=("rating", lambda x: (x == "Inadequate").sum()),
            )
            if "numberOfBeds" in wm_cqc.columns and wm_cqc["numberOfBeds"].notna().any():
                summary_agg["Beds"] = ("numberOfBeds", "sum")
            wm_summary_tbl = (
                wm_cqc.groupby("localAuthority").agg(**summary_agg)
                .reset_index()
                .rename(columns={"localAuthority": "Local Authority", "Requires_improvement": "Requires improvement"})
                .sort_values("Homes", ascending=False)
            )
            st.dataframe(wm_summary_tbl, use_container_width=True)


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
