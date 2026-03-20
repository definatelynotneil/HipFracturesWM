# Hip Fractures in the West Midlands

An exploratory Streamlit dashboard investigating elevated rates of emergency hip fracture admissions in people aged 65+ across NHS Integrated Care Boards in England, with a focus on the West Midlands.

## Background

West Midlands ICBs consistently show some of the highest hip fracture admission rates in England. This dashboard pulls together publicly available data to explore potential contributing factors.

## Data Sources

| Source | Data | URL |
|---|---|---|
| FINGERTIPS (OHID/UKHSA) | Hip fracture rates, risk factors, deprivation | https://fingertips.phe.org.uk |
| OpenPrescribing (NHS BSA) | Bisphosphonate & anticholinergic prescribing | https://openprescribing.net |
| CQC (guidance only) | Care home quality | https://api.cqc.org.uk |
| ONS Census 2021 (guidance only) | Household composition | https://www.ons.gov.uk/census |

All data are fetched live from public APIs — no local data files are required.

## Dashboard Tabs

- **Overview** — Hip fracture rates ranked by ICB; trend over time; distribution WM vs rest of England
- **Risk Factors** — Scatter plots correlating risk factors (physical inactivity, obesity, diabetes, smoking, deprivation, etc.) with hip fracture rates; multi-factor Z-score heatmap for WM ICBs
- **Prescribing** — Bisphosphonate prescribing (potential under-treatment of osteoporosis); anticholinergic/falls-risk drug classes (urinary antimuscarinics, TCAs, antipsychotics, antihistamines)
- **Housing & Care** — Deprivation, fuel poverty, care home context, living arrangements
- **Data** — Full ICB table with CSV download

## Setup

### Requirements

- Python 3.9+
- Anaconda recommended (see note on NumPy compatibility below)

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run

```bash
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

## NumPy Compatibility Note

This project uses NumPy 2.x. If running on an Anaconda environment with older compiled packages, you may see warnings about `numexpr` and `bottleneck` — these are handled gracefully and do not affect functionality.

If you encounter `AttributeError: np.unicode_` from xarray, apply this one-line patch:

```python
# In anaconda3/lib/site-packages/xarray/core/dtypes.py, line ~43:
# Change: {np.bytes_, np.unicode_}
# To:     {np.bytes_, np.str_}
```

## West Midlands ICBs Covered

- NHS Birmingham and Solihull ICB
- NHS Black Country ICB
- NHS Coventry and Warwickshire ICB
- NHS Herefordshire and Worcestershire ICB
- NHS Shropshire, Telford and Wrekin ICB
- NHS Staffordshire and Stoke-on-Trent ICB
