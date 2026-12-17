"""
app.py — BevSight website (built with Streamlit, so it is all Python).

Run:  streamlit run app.py
Pages: Home · Cooler Risk · About the Model
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
import streamlit.components.v1 as components

import cooler_store

ROOT = Path(__file__).parent
DATA, MODELS = ROOT / "data", ROOT / "models"

NEW_COOLER_PRICE = 30_000      # Rs, approximate price of a new visi-cooler
REPLACE_SHARE = 0.60           # replace if repair money would pass 60% of a new one
DEFAULT_REPAIR_COST = 4_000    # Rs, typical single repair
SUMMER_FACTOR = 1.45           # April–June sales vs yearly average
# ---------------------------------------------------------------------------
# Brand: Burgundy & Champagne
# ---------------------------------------------------------------------------
BURGUNDY = "#51202B"
WINE = "#9B626C"
CHAMPAGNE = "#E8D8C5"
CREAM = "#F4EFEA"
CHARCOAL = "#302A2A"
GREY = "#81777A"
SAGE = "#788C79"
GOLD = "#C49A50"
RISK_COLORS = {"High": "#B95C5C", "Medium": "#C49A50", "Low": "#788C79"}
RISK_TINTS = {"High": "#F6E7E5", "Medium": "#F7EEDC", "Low": "#E9EEE8"}
# Deeper versions of the risk colours, only for map dots (light colours get lost on a street map)
MAP_COLORS = {"High": "#A3242B", "Medium": "#C2700E", "Low": "#4F7A52"}
ADVICE_COLORS = {"Replace": ("#B95C5C", "#F6E7E5"), "Service soon": ("#A07A35", "#F7EEDC"),
                 "OK": ("#5E7260", "#E9EEE8")}
BRAND_RED = BURGUNDY   # older name used by some charts

st.set_page_config(page_title="BevSight", page_icon="assets/icon.svg", layout="wide")
st.logo("assets/logo.svg", icon_image="assets/icon.svg", size="large")

# Charts: one calm Plotly style for the whole site
pio.templates["bevsight"] = go.layout.Template(layout=dict(
    font=dict(family="DM Sans, sans-serif", color=CHARCOAL, size=13),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    colorway=[BURGUNDY, WINE, GOLD, SAGE, CHAMPAGNE, "#B95C5C"],
    xaxis=dict(gridcolor="#EEE5DA", zerolinecolor="#E6DCD0", linecolor="#E6DCD0"),
    yaxis=dict(gridcolor="#EEE5DA", zerolinecolor="#E6DCD0", linecolor="#E6DCD0"),
    hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=CHAMPAGNE, font=dict(family="DM Sans", color=CHARCOAL)),
    legend=dict(font=dict(color=GREY)),
    title=dict(font=dict(family="Plus Jakarta Sans, DM Sans", size=15, color=CHARCOAL)),
))
pio.templates.default = "plotly_white+bevsight"


def chart(fig):
    """Show a Plotly chart with the BevSight style (not Streamlit's default colours)."""
    st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False})


# ---------------------------------------------------------------------------
# Small line icons (drawn in the same thin style as Lucide icons)
# ---------------------------------------------------------------------------
def icon(name, size=18, color="currentColor"):
    paths = {
        "activity": '<path d="M3 12h4l3-8 4 16 3-8h4"/>',
        "list": '<path d="M8 6h13M8 12h13M8 18h13"/><circle cx="3.5" cy="6" r="1"/><circle cx="3.5" cy="12" r="1"/><circle cx="3.5" cy="18" r="1"/>',
        "shield": '<path d="M12 3l8 3v6c0 4.5-3.4 8.2-8 9-4.6-.8-8-4.5-8-9V6z"/><path d="M8.5 12l2.5 2.5 4.5-5"/>',
        "alert": '<path d="M12 3l9.5 17h-19z"/><path d="M12 10v4M12 17.5v.01"/>',
        "gauge": '<path d="M4 17a8 8 0 1 1 16 0"/><path d="M12 17l4-5"/>',
        "check": '<circle cx="12" cy="12" r="9"/><path d="M8 12.5l2.5 2.5 5.5-5.5"/>',
        "wrench": '<path d="M14.5 6.5a4 4 0 0 0 5 5l-8.5 8.5a2.1 2.1 0 0 1-3-3z"/><path d="M14.5 6.5L17 4l3 3-2.5 2.5"/>',
        "rupee": '<path d="M7 4h10M7 9h10M7 4c6 0 6 10 0 10h-1l8 7"/>',
        "sun": '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
        "snow": '<path d="M12 2v20M4 7l16 10M20 7L4 17"/>',
        "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 7.5v.01"/>',
        "upload": '<path d="M12 15V4M7.5 8.5L12 4l4.5 4.5"/><path d="M4 15v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3"/>',
        "plus": '<circle cx="12" cy="12" r="9"/><path d="M12 8v8M8 12h8"/>',
        "refresh": '<path d="M20 11a8 8 0 0 0-14.5-4.5L4 8"/><path d="M4 4v4h4"/><path d="M4 13a8 8 0 0 0 14.5 4.5L20 16"/><path d="M20 20v-4h-4"/>',
        "map": '<path d="M9 4L3 6v14l6-2 6 2 6-2V4l-6 2z"/><path d="M9 4v14M15 6v14"/>',
    }
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
            f'fill="none" stroke="{color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" '
            f'style="vertical-align:-3px">{paths[name]}</svg>')


# ---------------------------------------------------------------------------
# Look and feel: one block of CSS for the whole site
# ---------------------------------------------------------------------------
st.markdown(f"""
<style>
:root {{
  --bv-burgundy: {BURGUNDY}; --bv-wine: {WINE}; --bv-champagne: {CHAMPAGNE}; --bv-cream: {CREAM};
  --bv-text: {CHARCOAL}; --bv-grey: {GREY}; --bv-border: #E6DCD0;
  --bv-shadow: 0 1px 2px rgba(81,32,43,.04), 0 4px 14px rgba(81,32,43,.05);
  --bv-shadow-hover: 0 2px 4px rgba(81,32,43,.06), 0 10px 26px rgba(81,32,43,.09);
}}
h1, h2, h3, h4, .bv-num {{ font-family: 'Plus Jakarta Sans', 'DM Sans', sans-serif !important;
                           letter-spacing: -0.015em; color: var(--bv-text); }}
.block-container {{ padding-top: 4.2rem; padding-bottom: 1.5rem; max-width: 1240px; }}
[data-testid="stAppDeployButton"] {{ display: none; }}

/* gentle fade-in for every page section */
@keyframes bvFade {{ from {{ opacity: 0; transform: translateY(6px); }} to {{ opacity: 1; transform: none; }} }}
.block-container [data-testid="stVerticalBlock"] > div {{ animation: bvFade .45s ease both; }}
.stPlotlyChart {{ animation: bvFade .6s ease both; }}

/* ---- top navigation ------------------------------------------------- */
header[data-testid="stHeader"] {{ background: rgba(255,255,255,.86); backdrop-filter: blur(8px);
                                  border-bottom: 1px solid var(--bv-border); }}
header[data-testid="stHeader"] a, header[data-testid="stHeader"] a span {{
  color: var(--bv-grey) !important; font-weight: 500; transition: color .2s ease, background .2s ease; }}
header[data-testid="stHeader"] a:hover, header[data-testid="stHeader"] a:hover span {{ color: var(--bv-burgundy) !important; }}
header[data-testid="stHeader"] a[aria-current="page"], header[data-testid="stHeader"] a[aria-current="page"] span {{
  color: var(--bv-burgundy) !important; font-weight: 700; }}
header[data-testid="stHeader"] a[aria-current="page"] {{ background: #F7F0E8 !important; }}

/* ---- burgundy sidebar: section menu ---------------------------------- */
[data-testid="stSidebar"] [role="radiogroup"] {{ gap: 4px; }}
[data-testid="stSidebar"] [role="radiogroup"] label {{
  padding: 10px 12px; border-radius: 10px; margin: 0; width: 100%;
  transition: background .2s ease, transform .2s ease; border-left: 3px solid transparent; }}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: rgba(232,216,197,.10); }}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
  background: rgba(232,216,197,.16); border-left-color: {CHAMPAGNE}; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child {{ display: none; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {{ background: rgba(232,216,197,.16); border-left-color: #E8D8C5; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p {{ font-weight: 700; color: #FFFFFF; }}
[data-testid="stSidebar"] [role="radiogroup"] label p {{ font-size: .95rem; font-weight: 500; color: #F4EFEA; }}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {{ font-weight: 700; }}
.bv-side-title {{ font-family: 'Plus Jakarta Sans', sans-serif; color: #F4EFEA; font-weight: 700;
                  font-size: 1.05rem; margin: 4px 0 2px 2px; }}
.bv-side-sub {{ color: rgba(244,239,234,.62); font-size: .8rem; margin: 0 0 12px 2px; letter-spacing: .04em;
                text-transform: uppercase; }}
.bv-side-info {{ background: rgba(232,216,197,.10); border: 1px solid rgba(232,216,197,.18);
                 border-radius: 12px; padding: 12px 14px; color: #F4EFEA; font-size: .86rem; line-height: 1.7; }}
.bv-side-info b {{ color: {CHAMPAGNE}; font-weight: 600; }}

/* ---- page header ------------------------------------------------------ */
.bv-head {{ margin: 0 0 18px 0; }}
.bv-kicker {{ display: inline-flex; align-items: center; gap: 6px; background: #F7F0E8; color: var(--bv-wine);
              border: 1px solid #EBDDCD; border-radius: 999px; padding: 3px 11px; font-size: .74rem;
              font-weight: 600; letter-spacing: .08em; text-transform: uppercase; }}
.bv-head h1 {{ font-size: 2rem; font-weight: 800; margin: 10px 0 4px 0; padding: 0; }}
.bv-head p {{ color: var(--bv-grey); margin: 0; font-size: 1.02rem; max-width: 820px; }}

/* ---- statistic cards ---------------------------------------------------- */
@property --bv-n {{ syntax: '<integer>'; initial-value: 0; inherits: false; }}
@keyframes bvCount {{ from {{ --bv-n: 0; }} to {{ --bv-n: var(--bv-to); }} }}
.bv-count {{ animation: bvCount 1s cubic-bezier(.2,.7,.2,1) forwards; counter-reset: bvn var(--bv-n); }}
.bv-count::after {{ content: counter(bvn); }}
.bv-stats {{ display: grid; gap: 16px; margin: 4px 0 16px 0; }}
.bv-stat {{ background: #fff; border: 1px solid var(--bv-border); border-radius: 14px; padding: 18px 20px;
            box-shadow: var(--bv-shadow); position: relative; overflow: hidden;
            transition: transform .2s ease, box-shadow .2s ease; animation: bvFade .5s ease both; }}
.bv-stat:hover {{ transform: translateY(-2px); box-shadow: var(--bv-shadow-hover); }}
.bv-stat::before {{ content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px; background: var(--bv-accent); }}
.bv-stat .lbl {{ display: flex; align-items: center; gap: 8px; color: var(--bv-grey); font-size: .88rem; font-weight: 500; }}
.bv-stat .ic {{ display: inline-flex; width: 30px; height: 30px; border-radius: 9px; align-items: center;
               justify-content: center; background: var(--bv-tint); color: var(--bv-accent); }}
.bv-stat .bv-num {{ font-size: 2rem; font-weight: 800; margin: 10px 0 2px 0; line-height: 1.1; }}
.bv-stat .sub {{ color: var(--bv-grey); font-size: .8rem; }}

/* ---- plain-language note ---------------------------------------------- */
.bv-say {{ display: flex; gap: 10px; align-items: flex-start; background: #FBF7F2; border: 1px solid #EFE4D6;
           border-left: 3px solid var(--bv-wine); border-radius: 12px; padding: 11px 14px; margin: 4px 0 18px 0;
           color: var(--bv-text); font-size: .95rem; animation: bvFade .5s ease both; }}
.bv-say svg {{ flex: none; margin-top: 2px; color: var(--bv-wine); }}

/* ---- section titles ---------------------------------------------------- */
.bv-section {{ font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 700; font-size: 1.08rem;
               color: var(--bv-text); margin: 14px 0 2px 0; display: flex; align-items: center; gap: 8px; }}
.bv-section svg {{ color: var(--bv-wine); }}
.bv-sub {{ color: var(--bv-grey); font-size: .86rem; margin-bottom: 8px; }}

/* ---- tables, inputs, buttons, expanders, alerts ------------------------ */
[data-testid="stDataFrame"] {{ border: 1px solid var(--bv-border); border-radius: 12px; overflow: hidden;
                               box-shadow: var(--bv-shadow); background: #fff; }}
.stButton button, .stDownloadButton button, .stFormSubmitButton button {{
  border-radius: 10px; font-weight: 600; transition: background .2s ease, color .2s ease, transform .15s ease, box-shadow .2s ease; }}
.stButton button:hover, .stDownloadButton button:hover {{ transform: translateY(-1px); box-shadow: var(--bv-shadow); }}
.stButton button[kind="primary"]:hover {{ background: #6A2B39 !important; border-color: #6A2B39 !important; }}
[data-testid="stExpander"] details {{ border-radius: 12px; border-color: var(--bv-border); background: #fff; }}
[data-testid="stAlert"] {{ border-radius: 12px; animation: bvFade .4s ease both; }}
[data-testid="stFileUploaderDropzone"] {{ border: 1.5px dashed #D9C4AC; background: #FBF7F2; border-radius: 14px;
                                         padding: 26px 20px; transition: border-color .2s ease, background .2s ease; }}
[data-testid="stFileUploaderDropzone"]:hover {{ border-color: var(--bv-wine); background: #F7F0E8; }}
[data-baseweb="tag"] {{ background: #F1E4E6 !important; }}
[data-baseweb="tag"] span {{ color: var(--bv-burgundy) !important; }}

/* ---- cooler profile card ------------------------------------------------- */
.bv-card {{ display: flex; justify-content: space-between; align-items: center; gap: 20px; background: #fff;
            border: 1px solid var(--bv-border); border-radius: 16px; padding: 20px 24px; box-shadow: var(--bv-shadow);
            margin: 8px 0 18px 0; animation: bvFade .45s ease both; }}
.bv-card .id {{ font-family: 'Plus Jakarta Sans', sans-serif; font-size: 1.4rem; font-weight: 800; color: var(--bv-text);
                display: flex; align-items: center; gap: 10px; }}
.bv-card .id .chip {{ display: inline-flex; width: 36px; height: 36px; border-radius: 10px; background: {BURGUNDY};
                      color: {CHAMPAGNE}; align-items: center; justify-content: center; }}
.bv-card .where {{ color: var(--bv-grey); margin-top: 4px; }}
.bv-card .facts {{ display: flex; gap: 26px; margin-top: 14px; flex-wrap: wrap; }}
.bv-card .fact b {{ display: block; font-size: 1.02rem; color: var(--bv-text); font-weight: 600; }}
.bv-card .fact span {{ font-size: .72rem; color: var(--bv-grey); text-transform: uppercase; letter-spacing: .06em; }}
.bv-badge {{ text-align: center; border-radius: 14px; padding: 14px 22px; min-width: 150px; }}
.bv-badge .pct {{ font-family: 'Plus Jakarta Sans', sans-serif; font-size: 2.1rem; font-weight: 800; line-height: 1.1; }}
.bv-badge .lbl {{ font-size: .74rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; }}
.bv-fix {{ display: flex; justify-content: space-between; align-items: center; background: #fff;
           border: 1px solid var(--bv-border); border-radius: 12px; padding: 11px 14px; margin-bottom: 8px;
           transition: transform .2s ease, box-shadow .2s ease; }}
.bv-fix:hover {{ transform: translateY(-1px); box-shadow: var(--bv-shadow); }}
.bv-fix .from {{ color: var(--bv-grey); }}
.bv-fix .to {{ font-weight: 700; }}
.bv-detail {{ background: #fff; border: 1px solid var(--bv-border); border-radius: 16px; padding: 20px 24px;
              box-shadow: var(--bv-shadow); margin: 6px 0 10px 0; animation: bvFade .35s ease both; }}
.bv-detail .top {{ display: flex; justify-content: space-between; align-items: center; gap: 20px; flex-wrap: wrap; }}
.bv-detail .id {{ font-family: 'Plus Jakarta Sans', sans-serif; font-size: 1.3rem; font-weight: 800; color: var(--bv-text);
                  display: flex; align-items: center; gap: 10px; }}
.bv-detail .id .chip {{ display: inline-flex; width: 34px; height: 34px; border-radius: 10px; background: {BURGUNDY};
                        color: {CHAMPAGNE}; align-items: center; justify-content: center; }}
.bv-detail .where {{ color: var(--bv-grey); margin-top: 3px; }}
.bv-groups {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 12px; margin-top: 16px; }}
.bv-group {{ background: {CREAM}; border-radius: 12px; padding: 12px 14px; }}
.bv-group h5 {{ margin: 0 0 8px 0; padding: 0; font-size: .78rem; color: {BURGUNDY}; text-transform: uppercase;
                letter-spacing: .08em; font-family: 'Plus Jakarta Sans', sans-serif; }}
.bv-group .row {{ display: flex; justify-content: space-between; gap: 8px; font-size: .9rem; padding: 3px 0; }}
.bv-group .row span {{ color: var(--bv-grey); }}
.bv-group .row b {{ color: var(--bv-text); font-weight: 600; text-align: right; }}
.bv-whybox {{ margin-top: 14px; padding-top: 14px; border-top: 1px solid var(--bv-border); }}
.bv-whybox .t {{ font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 700; font-size: .95rem;
                 color: var(--bv-text); margin-bottom: 8px; }}
.bv-whybox .chips {{ display: flex; flex-wrap: wrap; gap: 8px; }}
.bv-whybox .s {{ color: var(--bv-grey); font-size: .78rem; margin-top: 8px; }}
.bv-why {{ display: inline-flex; align-items: center; gap: 6px; border-radius: 999px; padding: 5px 12px;
           font-size: .86rem; font-weight: 600; }}
.bv-why.up {{ background: #F6E7E5; color: #9A3B3B; }}
.bv-why.down {{ background: #E9EEE8; color: #4F6B51; }}
.bv-why.none {{ background: #F3EEE8; color: var(--bv-grey); }}
.bv-maphint {{ color: var(--bv-grey); font-size: .84rem; display: block; line-height: 1.6;
               flex-wrap: wrap; margin: -4px 0 10px 0; }}
.js-plotly-plot .modebar {{ background: rgba(255,255,255,.92) !important; border-radius: 8px; padding: 2px; }}
.js-plotly-plot .modebar-btn path {{ fill: {BURGUNDY} !important; }}
.js-plotly-plot .modebar-group {{ background: transparent !important; }}
.bv-maphint b {{ color: var(--bv-text); }}
[class*="st-key-resetsort_"], .st-key-resetfilters {{ display: none !important; }}
.bv-pill {{ display: inline-block; border-radius: 999px; padding: 2px 10px; font-size: .78rem; font-weight: 600; }}

/* ---- home page ------------------------------------------------------------ */
.bv-hero {{ padding: 26px 0 10px 0; animation: bvFade .5s ease both; }}
.bv-hero .eyebrow {{ display: inline-flex; gap: 8px; align-items: center; background: #fff; border: 1px solid #EBDDCD;
                     color: var(--bv-wine); border-radius: 999px; padding: 5px 13px; font-size: .8rem; font-weight: 600; }}
.bv-hero h1 {{ font-size: 3.2rem; line-height: 1.08; font-weight: 800; margin: 18px 0 14px 0; padding: 0; color: var(--bv-text); }}
.bv-hero h1 em {{ font-style: normal; color: {BURGUNDY}; position: relative; }}
.bv-hero h1 em::after {{ content: ""; position: absolute; left: 0; right: 0; bottom: 4px; height: 10px;
                         background: {CHAMPAGNE}; z-index: -1; border-radius: 3px; }}
.bv-hero p {{ font-size: 1.15rem; color: var(--bv-grey); line-height: 1.6; max-width: 520px; margin: 0 0 6px 0; }}
.bv-visual {{ animation: bvFade .7s ease both; }}
.bv-feature {{ background: #fff; border: 1px solid var(--bv-border); border-radius: 16px; padding: 22px 22px 20px 22px;
               box-shadow: var(--bv-shadow); height: 100%; transition: transform .2s ease, box-shadow .2s ease;
               animation: bvFade .55s ease both; }}
.bv-feature:hover {{ transform: translateY(-3px); box-shadow: var(--bv-shadow-hover); }}
.bv-feature .ic {{ display: inline-flex; width: 42px; height: 42px; border-radius: 12px; align-items: center;
                   justify-content: center; background: #F7F0E8; color: {BURGUNDY}; }}
.bv-feature h4 {{ margin: 14px 0 6px 0; padding: 0; font-size: 1.12rem; }}
.bv-feature p {{ color: var(--bv-grey); font-size: .94rem; line-height: 1.55; margin: 0; }}
.bv-about {{ background: #fff; border: 1px solid var(--bv-border); border-radius: 18px; padding: 28px 30px;
             box-shadow: var(--bv-shadow); margin-top: 6px; }}
.bv-about h3 {{ margin: 0 0 6px 0; padding: 0; font-size: 1.3rem; }}
.bv-about p {{ color: #5B5254; line-height: 1.65; margin: 0 0 10px 0; }}
.bv-steps {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-top: 16px; }}
.bv-step {{ background: {CREAM}; border-radius: 12px; padding: 14px 16px; font-size: .9rem; color: #5B5254; }}
.bv-step b {{ display: block; color: {BURGUNDY}; font-family: 'Plus Jakarta Sans', sans-serif; margin-bottom: 4px; }}
.bv-step .n {{ display: inline-flex; width: 22px; height: 22px; border-radius: 50%; background: {BURGUNDY};
               color: {CHAMPAGNE}; font-size: .72rem; align-items: center; justify-content: center; margin-right: 6px; }}
.bv-note {{ color: var(--bv-grey); font-size: .82rem; display: flex; gap: 6px; align-items: center; margin-top: 14px; }}

/* ---- footer ---------------------------------------------------------------- */
.bv-footer {{ margin-top: 44px; padding: 16px 0 4px 0; border-top: 1px solid var(--bv-border);
              color: var(--bv-grey); font-size: .82rem; text-align: center; }}
.bv-footer b {{ color: {BURGUNDY}; }}
@media (max-width: 900px) {{ .bv-steps {{ grid-template-columns: 1fr 1fr; }} .bv-hero h1 {{ font-size: 2.4rem; }} }}
</style>
""", unsafe_allow_html=True)


def page_header(title, subtitle="", kicker="Cooler Risk", ic="activity"):
    st.markdown(f'<div class="bv-head"><span class="bv-kicker">{icon(ic, 13)} {kicker}</span>'
                f'<h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def say(text):
    """One plain sentence that tells the reader what a chart or table means."""
    st.markdown(f'<div class="bv-say">{icon("info", 17)}<div>{text}</div></div>', unsafe_allow_html=True)


def section(title, sub="", ic=None):
    st.markdown(f'<div class="bv-section">{icon(ic, 18) if ic else ""}{title}</div>'
                + (f'<div class="bv-sub">{sub}</div>' if sub else ""), unsafe_allow_html=True)


def stat_row(cards):
    """Statistic cards. Each card: (label, value, sub, accent colour, icon name).
    Whole numbers under 100,000 count up when the page opens."""
    html = []
    for label, value, sub, accent, ic in cards:
        tint = {"#B95C5C": "#F6E7E5", "#C49A50": "#F7EEDC", "#788C79": "#E9EEE8"}.get(accent, "#F5ECEE")
        if isinstance(value, (int, np.integer)) and 0 <= value < 100_000:
            num = f'<div class="bv-num"><span class="bv-count" style="--bv-to:{int(value)}"></span></div>'
        else:
            num = f'<div class="bv-num">{value}</div>'
        html.append(f'<div class="bv-stat" style="--bv-accent:{accent};--bv-tint:{tint}">'
                    f'<div class="lbl"><span class="ic">{icon(ic, 16)}</span>{label}</div>{num}'
                    f'<div class="sub">{sub}</div></div>')
    st.markdown(f'<div class="bv-stats" style="grid-template-columns:repeat({len(cards)},minmax(0,1fr))">'
                + "".join(html) + "</div>", unsafe_allow_html=True)


def pill(text, fg, bg):
    return f'<span class="bv-pill" style="color:{fg};background:{bg}">{text}</span>'


def styled(df):
    """Colour the Risk and Advice cells (soft tints, not alarming). Skipped for very big tables."""
    if len(df) > 3000:
        return df
    sty = df.style
    if "risk" in df.columns:
        sty = sty.map(lambda v: f"color:{RISK_COLORS.get(v, CHARCOAL)};background-color:{RISK_TINTS.get(v, '#fff')};"
                                "font-weight:600", subset=["risk"])
    if "advice" in df.columns:
        sty = sty.map(lambda v: (f"color:{ADVICE_COLORS[v][0]};background-color:{ADVICE_COLORS[v][1]};font-weight:600"
                                 if v in ADVICE_COLORS else ""), subset=["advice"])
    return sty


def footer():
    st.markdown('<div class="bv-footer"><b>BevSight</b> · '
                'Python + Machine Learning · Concept project with sample data</div>',
                unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Loading (cached so the site stays fast)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_models():
    return joblib.load(MODELS / "cooler_model.joblib")


@st.cache_data
def load_data():
    metrics = json.loads((MODELS / "metrics.json").read_text())
    return metrics


def risk_band(p):
    return "High" if p >= 0.5 else "Medium" if p >= 0.3 else "Low"


def inr(x):
    """Indian number format: 12,34,567"""
    x = int(round(x))
    s = str(abs(x))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        head = ",".join([head[max(i - 2, 0):i] for i in range(len(head), 0, -2)][::-1])
        s = head + "," + tail
    return ("-" if x < 0 else "") + "₹" + s


def sample_note():
    st.markdown(f'<div class="bv-note">{icon("info", 14)} Sample data generated for demonstration. With real '
                'cooler service records, the same pipeline would simply be retrained.</div>', unsafe_allow_html=True)


try:
    cooler_bundle = load_models()
    metrics = load_data()
    fleet_raw = cooler_store.load_coolers()    # main cooler list: original + uploaded coolers
except FileNotFoundError:
    st.error("Models not found. Run `python generate_data.py` and then `python train_models.py` first.")
    st.stop()

cooler_model, COOLER_FEATURES = cooler_bundle["pipeline"], cooler_bundle["features"]


# ---------------------------------------------------------------------------
# Predictions for today's fleet
# ---------------------------------------------------------------------------
@st.cache_data
def score_fleet(df):
    df = df.copy()
    df["breakdown_prob"] = cooler_model.predict_proba(df[COOLER_FEATURES])[:, 1]
    df["risk"] = df["breakdown_prob"].map(risk_band)
    avg_cost = np.where(df["repairs_last_12m"] > 0,
                        df["repair_cost_last_12m"] / df["repairs_last_12m"].clip(lower=1),
                        DEFAULT_REPAIR_COST)
    df["expected_next_repair"] = (avg_cost * np.where(df["age_years"] > 7, 1.5, 1.0)).round(-2)
    df["repair_money_total"] = df["repair_cost_last_12m"] + df["expected_next_repair"]
    limit = REPLACE_SHARE * NEW_COOLER_PRICE
    df["advice"] = np.select(
        [(df["breakdown_prob"] >= 0.5) & ((df["repair_money_total"] > limit) | (df["age_years"] >= 9)),
         df["breakdown_prob"] >= 0.3],
        ["Replace", "Service soon"], default="OK")
    df["summer_sales_at_risk"] = (df["shop_monthly_sales_rs"] * SUMMER_FACTOR * df["breakdown_prob"]).round(-2)
    return df


fleet = score_fleet(fleet_raw)


def predict_one(values: dict) -> float:
    return float(cooler_model.predict_proba(pd.DataFrame([values])[COOLER_FEATURES])[:, 1][0])


# ---------------------------------------------------------------------------
# "Why this risk?" — read the reasons straight from the model
# ---------------------------------------------------------------------------
# Logistic Regression adds up points: weight × (how far this cooler is from an average cooler).
# Those points are exactly what pushed this cooler's chance up or down, so they are the honest reasons.
def _reason_setup():
    clf = cooler_model.named_steps.get("model") if hasattr(cooler_model, "named_steps") else None
    if clf is None or not hasattr(clf, "coef_"):
        return None                       # e.g. a Random Forest: no simple points to read
    prep = cooler_model.named_steps["prep"]
    names = prep.get_feature_names_out()
    feature_of = [n.split("__", 1)[1] for n in names]
    feature_of = [f if f in COOLER_FEATURES else next(c for c in COOLER_FEATURES if f.startswith(c + "_"))
                  for f in feature_of]
    base_x = np.asarray(prep.transform(pd.read_csv(cooler_store.BASE_LIST)[COOLER_FEATURES])).mean(axis=0)
    base_x[[n.startswith("num__") for n in names]] = 0.0   # scaled numbers: 0 = the training average
    return prep, clf.coef_[0], base_x, feature_of


REASON_SETUP = _reason_setup()


def _reason_text(f, v, up):
    if f == "age_years":
        return f"{v:.1f} years old" if up else f"only {v:.1f} years old"
    if f == "repairs_last_12m":
        return f"{int(v)} repairs in 12 months" if up else ("no repairs this year" if v == 0 else f"only {int(v)} repair this year")
    if f == "avg_internal_temp_c":
        return f"warm inside: {v:.1f} °C (ideal ~4 °C)" if up else f"cooling well: {v:.1f} °C"
    if f == "complaints_last_90d":
        return f"{int(v)} shopkeeper complaints in 90 days" if up else "no shopkeeper complaints"
    if f == "days_since_service":
        return f"not serviced for {int(v)} days" if up else f"serviced {int(v)} days ago"
    if f == "daily_door_openings":
        return f"busy shop: {int(v)} door openings a day" if up else f"quiet shop: {int(v)} door openings a day"
    if f == "area_power_cuts_per_week":
        return f"{v:.1f} power cuts a week in the area" if up else f"few power cuts ({v:.1f} a week)"
    if f == "model_type":
        return f"{v} model breaks more often" if up else f"{v} is a reliable model"
    return f


def risk_reasons(row, n_up=4, n_down=2, min_points=0.15):
    """Top reasons pushing this cooler's chance up, and the ones keeping it down."""
    if REASON_SETUP is None:
        return [], []
    prep, coef, base_x, feature_of = REASON_SETUP
    try:
        x = np.asarray(prep.transform(pd.DataFrame([{f: row[f] for f in COOLER_FEATURES}])))[0]
    except Exception:
        return [], []
    points = {}
    for f, c, xi, bi in zip(feature_of, coef, x, base_x):
        points[f] = points.get(f, 0.0) + c * (xi - bi)
    ranked = sorted(points.items(), key=lambda kv: kv[1], reverse=True)
    up = [_reason_text(f, row[f], True) for f, p in ranked if p >= min_points][:n_up]
    down = [_reason_text(f, row[f], False) for f, p in reversed(ranked) if p <= -min_points][:n_down]
    return up, down


def reasons_html(row):
    up, down = risk_reasons(row)
    if not up and not down:
        return ""
    chips = "".join(f'<span class="bv-why up">{icon("alert", 13)}{t}</span>' for t in up)
    chips += "".join(f'<span class="bv-why down">{icon("check", 13)}{t}</span>' for t in down)
    if not up:
        chips = f'<span class="bv-why none">No strong warning signs</span>' + chips
    return (f'<div class="bv-whybox"><div class="t">Why this risk?</div><div class="chips">{chips}</div>'
            f'<div class="s">Read from the model: what raises this cooler\'s chance, and what keeps it down.</div></div>')


# ---------------------------------------------------------------------------
# Checking an uploaded cooler list
# ---------------------------------------------------------------------------
# cooler models the model learned (from the original list, so an unknown model in an upload is still spotted)
MODEL_TYPES = sorted(pd.read_csv(cooler_store.BASE_LIST, usecols=["model_type"])["model_type"].unique())
UPLOAD_REQUIRED = {
    "age_years": "Age of the cooler in years (e.g. 4.5)",
    "repairs_last_12m": "Number of repairs in the last 12 months",
    "avg_internal_temp_c": "Average temperature inside the cooler, °C",
    "complaints_last_90d": "Shopkeeper complaints in the last 90 days",
    "days_since_service": "Days since the last service",
    "area_power_cuts_per_week": "Power cuts per week in that area",
    "daily_door_openings": "How many times the door is opened per day (how busy the shop is)",
    "model_type": " / ".join(MODEL_TYPES),
}
UPLOAD_OPTIONAL = {
    "cooler_id": "Cooler number; made automatically if missing",
    "area": "Area / locality",
    "shop_type": "Kind of shop",
    "repair_cost_last_12m": f"₹ spent on repairs in 12 months; if missing = repairs × {inr(DEFAULT_REPAIR_COST)}",
    "shop_monthly_sales_rs": "Shop's cold-drink sales per month in ₹ (used for summer sales at risk)",
}
MAX_UPLOAD_ROWS = 20_000


def check_upload(raw: pd.DataFrame):
    """Clean an uploaded list. Returns (clean_df, error_message_or_None, list_of_warnings)."""
    df = raw.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_").replace("-", "_") for c in df.columns]
    df = df.dropna(how="all")
    if df.empty:
        return None, "The file has no rows.", []

    missing = [c for c in UPLOAD_REQUIRED if c not in df.columns]
    if missing:
        return None, ("These required columns are missing: **" + ", ".join(missing) + "**. "
                      "Download the template to see the exact column names."), []

    notes = []
    if len(df) > MAX_UPLOAD_ROWS:
        notes.append(f"Only the first {MAX_UPLOAD_ROWS:,} rows were used.")
        df = df.head(MAX_UPLOAD_ROWS)

    numeric = [c for c in UPLOAD_REQUIRED if c != "model_type"]
    for c in numeric + ["repair_cost_last_12m", "shop_monthly_sales_rs"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # model type: match "single door 300 l" etc. without caring about capital letters
    lookup = {m.lower(): m for m in MODEL_TYPES}
    df["model_type"] = df["model_type"].astype(str).str.strip()
    df["model_type"] = df["model_type"].str.lower().map(lookup).fillna(df["model_type"])
    unknown = sorted(set(df["model_type"]) - set(MODEL_TYPES) - {"nan", ""})
    if unknown:
        notes.append("Unknown cooler model(s) " + ", ".join(f"'{u}'" for u in unknown[:5])
                     + " — predicted using the other columns only.")

    bad = df[numeric].isna().any(axis=1) | (df[numeric] < 0).any(axis=1) | df["model_type"].isin(["nan", ""])
    if bad.any():
        rows = (np.flatnonzero(bad.to_numpy()) + 2)[:10]  # +2: header line + 1-based
        notes.append(f"Skipped {int(bad.sum())} row(s) with empty, negative or non-number values "
                     f"(file lines {', '.join(map(str, rows))}{' …' if bad.sum() > 10 else ''}).")
        df = df[~bad]
    if df.empty:
        return None, "No usable rows left after skipping rows with missing or wrong values.", notes

    df = df.reset_index(drop=True)
    if "cooler_id" not in df.columns:
        df["cooler_id"] = [f"ROW-{i + 1}" for i in range(len(df))]
    df["cooler_id"] = df["cooler_id"].astype(str)
    for c in ("area", "shop_type"):
        df[c] = df[c].fillna("—").astype(str) if c in df.columns else "—"
    if "repair_cost_last_12m" not in df.columns:
        df["repair_cost_last_12m"] = df["repairs_last_12m"] * DEFAULT_REPAIR_COST
    df["repair_cost_last_12m"] = df["repair_cost_last_12m"].fillna(df["repairs_last_12m"] * DEFAULT_REPAIR_COST)
    if "shop_monthly_sales_rs" not in df.columns:
        df["shop_monthly_sales_rs"] = np.nan
    return df, None, notes


def flash(kind, msg):
    """Keep a message to show after the page reloads."""
    st.session_state["flash"] = (kind, msg)


def show_flash():
    if "flash" in st.session_state:
        kind, msg = st.session_state.pop("flash")
        getattr(st, kind)(msg, icon=":material/check_circle:" if kind == "success" else ":material/info:")
        if kind == "success":
            st.toast("Saved", icon=":material/check_circle:")


# ---------------------------------------------------------------------------
# Shared pieces for the cooler pages
# ---------------------------------------------------------------------------
def risk_cards(df):
    n = len(df)
    cards = []
    for band, ic, sub in (("High", "alert", "50% or more chance"), ("Medium", "gauge", "30–50% chance"),
                          ("Low", "check", "under 30% chance")):
        k = int((df["risk"] == band).sum())
        cards.append((f"{band} risk", k, f"{sub} · {k / n:.0%} of coolers" if n else sub, RISK_COLORS[band], ic))
    stat_row(cards)


# Google-Maps-style touchpad gestures for every map on the page:
#   two-finger swipe -> move the map · pinch (browser sends ctrl + wheel) -> zoom · mouse wheel -> zoom
MAP_GESTURES = """
<script>
(function () {
  const doc = window.parent.document, win = window.parent;
  if (win.__bvMapGestures) return;            // install only once per browser tab
  win.__bvMapGestures = true;
  function onWheel(e) {
    const gd = e.currentTarget, m = gd._fullLayout && gd._fullLayout.map && gd._fullLayout.map._subplot
                                   && gd._fullLayout.map._subplot.map;
    if (!m) return;
    e.preventDefault(); e.stopPropagation();
    const r = m.getCanvas().getBoundingClientRect();
    const pt = [e.clientX - r.left, e.clientY - r.top];
    let dy = e.deltaY, dx = e.deltaX;
    if (e.deltaMode === 1) { dy *= 30; dx *= 30; }           // scrolling by lines (Firefox mouse)
    // A mouse wheel moves in big whole steps and only up/down; a touchpad sends small, smooth amounts.
    const mouseWheel = e.deltaMode === 1 || (dx === 0 && Number.isInteger(dy) && Math.abs(dy) >= 50);
    if (e.ctrlKey || mouseWheel) {                            // pinch or mouse wheel -> zoom
      const z = Math.max(1, Math.min(19, m.getZoom() - dy * (e.ctrlKey ? 0.012 : 0.004)));
      m.zoomTo(z, {duration: 0, around: m.unproject(pt)}, {originalEvent: e});   // tell plotly: user moved it
    } else {                                                  // two-finger swipe -> move
      m.panBy([dx, dy], {duration: 0}, {originalEvent: e});
    }
  }
  function attach() {
    doc.querySelectorAll('.js-plotly-plot').forEach(gd => {
      if (gd.__bvWheel || !(gd._fullLayout && gd._fullLayout.map)) return;
      gd.__bvWheel = true;
      gd.addEventListener('wheel', onWheel, {passive: false, capture: true});
    });
  }
  attach();
  new win.MutationObserver(attach).observe(doc.body, {childList: true, subtree: true});
})();
</script>
"""


def cooler_map(df, height=520, key="main"):
    """Every cooler as a dot: colour = risk, bigger = more likely to break."""
    map_df = df.dropna(subset=["lat", "lng"])
    if map_df.empty:
        st.markdown(f'<div class="bv-say">{icon("map", 17)}<div>No coolers with a known area to show on the map. '
                    'Change the filters above to see coolers here.</div></div>', unsafe_allow_html=True)
        return
    map_df = map_df.assign(chance=(map_df["breakdown_prob"] * 100).round(0))
    c2, _ = st.columns([1.6, 2.9], vertical_alignment="center")
    areas_here = sorted(map_df["area"].astype(str).unique())
    if st.session_state.get(f"mapfocus_{key}") not in ["Whole city"] + areas_here:
        st.session_state[f"mapfocus_{key}"] = "Whole city"
    with c2:
        focus = st.selectbox("Go to area", ["Whole city"] + areas_here, key=f"mapfocus_{key}",
                             label_visibility="collapsed")

    new_maps = hasattr(go, "Scattermap")
    Trace = go.Scattermap if new_maps else go.Scattermapbox
    fig = go.Figure()
    # Low first, High last, so the risky coolers are drawn on top and never hidden
    for band in ["Low", "Medium", "High"]:
        part = map_df[map_df["risk"] == band]
        if part.empty:
            continue
        base = {"Low": 7, "Medium": 11, "High": 13}[band]
        size = base + part["chance"] / 100 * 7          # bigger dot = more likely to break
        # white ring under each dot so it stands out on any background
        fig.add_trace(Trace(lat=part["lat"], lon=part["lng"], mode="markers", hoverinfo="skip",
                            showlegend=False, marker=dict(size=size + 4, color="white",
                                                          opacity=0.95 if band != "Low" else 0.7)))
        fig.add_trace(Trace(
            lat=part["lat"], lon=part["lng"], mode="markers", name=f"{band} risk ({len(part):,})",
            marker=dict(size=size, color=MAP_COLORS[band], opacity=1.0 if band != "Low" else 0.75),
            customdata=np.stack([part["cooler_id"], part["area"].astype(str), part["chance"],
                                 part["age_years"]], axis=1),
            hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>"
                          "Chance of breakdown: <b>%{customdata[2]:.0f}%</b><br>"
                          "Age: %{customdata[3]:.1f} yrs<extra></extra>"))
    if focus != "Whole city":
        part = map_df[map_df["area"].astype(str) == focus]
        center, zoom = {"lat": float(part["lat"].mean()), "lon": float(part["lng"].mean())}, 13.6
    else:
        center, zoom = {"lat": float(map_df["lat"].mean()), "lon": float(map_df["lng"].mean())}, 11.2
    mp = dict(style="open-street-map", center=center, zoom=zoom,
              # keep the user's own moving and zooming when anything else on the page changes;
              # only picking another area recentres it
              uirevision=f"{key}-{focus}")
    fig.update_layout(**({"map": mp} if new_maps else {"mapbox": mp}),
                      height=height, margin=dict(l=0, r=0, t=0, b=0),
                      hoverlabel=dict(bgcolor="white", font=dict(family="DM Sans", color=CHARCOAL)),
                      legend=dict(title=None, bgcolor="rgba(255,255,255,.95)", bordercolor="#D9C4AC", borderwidth=1,
                                  traceorder="reversed", font=dict(size=12, color=CHARCOAL),
                                  x=0.01, y=0.99, xanchor="left", yanchor="top"),
                      dragmode="pan", uirevision=f"{key}-{focus}")
    st.plotly_chart(fig, width="stretch", theme=None, key=f"map_{key}",
                    config={"displaylogo": False, "scrollZoom": False,   # touch / wheel handled by MAP_GESTURES below "displayModeBar": True,
                            "modeBarButtonsToRemove": ["toImage", "select2d", "lasso2d"]})
    st.markdown(f'<div class="bv-maphint">{icon("map", 14)} <b>Two-finger swipe</b> or <b>drag</b> to move · '
                '<b>pinch</b> or <b>mouse wheel</b> to zoom · <b>⌂</b> (top right) to go back to the start</div>',
                unsafe_allow_html=True)
    components.html(MAP_GESTURES, height=0)
    hidden = len(df) - len(map_df)
    if hidden:
        st.caption(f"{hidden:,} cooler(s) are not on the map because their area is unknown.")


COOLER_COLUMNS = {
    "cooler_id": "Cooler",
    "area": "Area",
    "shop_type": "Shop",
    "model_type": "Model",
    "age_years": st.column_config.NumberColumn("Age (yrs)", format="%.1f"),
    "repairs_last_12m": "Repairs (12 m)",
    "avg_internal_temp_c": st.column_config.NumberColumn("Inside °C", format="%.1f"),
    "complaints_last_90d": "Complaints (90 d)",
    "days_since_service": "Days since service",
    "area_power_cuts_per_week": st.column_config.NumberColumn("Power cuts / week", format="%.1f"),
    "daily_door_openings": "Door openings / day",
    "repair_cost_last_12m": st.column_config.NumberColumn("Repair cost (12 m)", format="₹%d"),
    "shop_monthly_sales_rs": st.column_config.NumberColumn("Shop sales / month", format="₹%d"),
    "summer_sales_at_risk": st.column_config.NumberColumn("Sales at risk", format="₹%d",
                                                          help="Shop's summer sales × breakdown chance"),
    "chance": st.column_config.ProgressColumn("Breakdown chance", format="%d%%", min_value=0, max_value=100),
    "risk": "Risk",
    "advice": "Advice",
}
# The short list: the answer first, the details on click
SHORT_COLUMNS = ["cooler_id", "area", "chance", "risk", "advice", "age_years", "summer_sales_at_risk"]


def _fmt(v, kind=""):
    if v is None or (isinstance(v, float) and np.isnan(v)) or str(v) in ("", "—", "nan"):
        return "—"
    if kind == "inr":
        return inr(v)
    if kind == "1":
        return f"{float(v):.1f}"
    if kind == "int":
        return f"{int(round(float(v))):,}"
    return str(v)


def open_in_check(cid):
    """Button callback: jump to 'Check one cooler' with this cooler selected."""
    st.session_state["cooler_section_v2"] = S_CHECK
    st.session_state["check_pick"] = cid


def cooler_details(row, can_check=True, key=""):
    """Card with every detail of one cooler, grouped so it is easy to read."""
    g = lambda c: row.get(c, np.nan)
    band = g("risk") if g("risk") in RISK_COLORS else "Low"
    groups = {
        "Cooler": [("Model", _fmt(g("model_type"))), ("Shop type", _fmt(g("shop_type"))),
                   ("Age", f'{_fmt(g("age_years"), "1")} yrs')],
        "Health": [("Inside temp", f'{_fmt(g("avg_internal_temp_c"), "1")} °C'),
                   ("Repairs (12 m)", _fmt(g("repairs_last_12m"), "int")),
                   ("Complaints (90 d)", _fmt(g("complaints_last_90d"), "int")),
                   ("Days since service", _fmt(g("days_since_service"), "int"))],
        "Usage": [("Door openings / day", _fmt(g("daily_door_openings"), "int")),
                  ("Power cuts / week", _fmt(g("area_power_cuts_per_week"), "1"))],
        "Money": [("Repair cost (12 m)", _fmt(g("repair_cost_last_12m"), "inr")),
                  ("Shop sales / month", _fmt(g("shop_monthly_sales_rs"), "inr")),
                  ("Sales at risk", _fmt(g("summer_sales_at_risk"), "inr"))],
    }
    body = "".join(f'<div class="bv-group"><h5>{t}</h5>'
                   + "".join(f'<div class="row"><span>{k}</span><b>{v}</b></div>' for k, v in items)
                   + "</div>" for t, items in groups.items())
    advice = g("advice")
    adv = (pill(advice, *ADVICE_COLORS[advice]) if advice in ADVICE_COLORS
           else pill(_fmt(advice), SAGE, RISK_TINTS["Low"]))
    st.markdown(
        f'<div class="bv-detail"><div class="top"><div>'
        f'<div class="id"><span class="chip">{icon("snow", 17)}</span>{g("cooler_id")}</div>'
        f'<div class="where">{_fmt(g("shop_type"))} · {_fmt(g("area"))} · Advice: {adv}</div></div>'
        f'<div class="bv-badge" style="background:{RISK_TINTS[band]};color:{RISK_COLORS[band]}">'
        f'<div class="pct">{float(g("breakdown_prob")):.0%}</div><div class="lbl">{band} risk</div></div>'
        f'</div>{reasons_html(row)}<div class="bv-groups">{body}</div></div>', unsafe_allow_html=True)
    if can_check:
        st.button("Check this cooler", icon=":material/tune:", key=f"check_btn_{key}",
                  on_click=open_in_check, args=(g("cooler_id"),))


def table_key(key):
    """Streamlit has no 'unsort' for a table, so a reset gives the table a fresh key (= draws it new)."""
    return f"tbl_{key}_{st.session_state.get(f'ver_{key}', 0)}"


def _bump(key):
    st.session_state[f"ver_{key}"] = st.session_state.get(f"ver_{key}", 0) + 1


def reset_sort_button(key):
    """Hidden button; the table's column menu (⋮) has a 'Reset sorting' item that presses it."""
    st.button("Reset sorting", key=f"resetsort_{key}", on_click=_bump, args=(key,))


# Adds "Reset sorting" (and "Reset filters" on the main list) to every table's own column menu (⋮),
# right under "Sort ascending / Sort descending". The items press the hidden buttons above.
TABLE_MENU = """
<script>
(function () {
  const doc = window.parent.document, win = window.parent;
  if (win.__bvTableMenu) return;
  win.__bvTableMenu = true;
  let lastTable = null;
  doc.addEventListener('pointerdown', e => {
    const t = e.target.closest && e.target.closest('[class*="st-key-tbl_"]');
    if (t) lastTable = t;
  }, true);
  const keyOf = el => {
    const c = [...el.classList].find(c => c.startsWith('st-key-tbl_'));
    return c ? c.slice('st-key-tbl_'.length).replace(/_\d+$/, '') : null;
  };
  function closeMenu() {
    doc.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true}));
    doc.body.dispatchEvent(new MouseEvent('mousedown', {bubbles: true}));
  }
  function addItem(menu, after, label, iconName, buttonClass) {
    const btn = doc.querySelector('.' + buttonClass + ' button');
    if (!btn) return after;
    const item = after.cloneNode(true);
    item.classList.add('bv-menu-extra');
    item.childNodes.forEach(n => { if (n.nodeType === 3) n.textContent = label; });
    const ic = item.querySelector('[data-testid="stIconMaterial"]');
    if (ic) ic.textContent = iconName;
    item.addEventListener('click', ev => { ev.stopPropagation(); closeMenu(); btn.click(); });
    after.after(item);
    return item;
  }
  function patch() {
    doc.querySelectorAll('[role="menu"][aria-label="Dataframe column menu"]').forEach(menu => {
      if (menu.querySelector('.bv-menu-extra') || !lastTable) return;
      const items = [...menu.querySelectorAll('[role="menuitem"]')];
      const desc = items.find(i => /Sort descending/.test(i.textContent));
      const key = keyOf(lastTable);
      if (!desc || !key) return;
      let at = addItem(menu, desc, 'Reset sorting', 'swap_vert', 'st-key-resetsort_' + key);
      if (key === 'coolers') addItem(menu, at, 'Reset filters', 'filter_alt_off', 'st-key-resetfilters');
    });
  }
  new win.MutationObserver(patch).observe(doc.body, {childList: true, subtree: true});
})();
</script>
"""


def cooler_table(df, cols, key, column_config=None, height=None, can_check=True, all_toggle=True,
                 card_here=True):
    """Short table; tick a row to see that cooler's full details below it.
    With card_here=False the picked row is returned, so the card can be drawn somewhere wider."""
    show_all = all_toggle and st.toggle("Show all columns", key=f"all_{key}")
    reset_sort_button(key)
    cols = [c for c in (COOLER_COLUMNS if show_all else cols) if c in df.columns]
    data = df[cols].reset_index(drop=True)
    event = st.dataframe(styled(data), hide_index=True, width="stretch",
                         height=height or min(440, 38 + 35 * len(data)),
                         column_config=column_config or COOLER_COLUMNS,
                         on_select="rerun", selection_mode="single-row", key=table_key(key))
    rows = event.selection.rows if event is not None else []
    picked = df.iloc[rows[0]] if rows and rows[0] < len(df) else None
    if picked is None:
        st.caption(":material/check_box: Tick the box at the left of a row to see all the details of that cooler.")
    elif card_here:
        cooler_details(picked, can_check=can_check, key=key)
    return picked


# ===========================================================================
# HOME
# ===========================================================================
COOLER_ART = f"""
<svg viewBox="0 0 420 380" xmlns="http://www.w3.org/2000/svg" width="100%" role="img" aria-label="Shop cooler">
  <defs>
    <linearGradient id="glass" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#FFFFFF" stop-opacity=".95"/><stop offset="1" stop-color="{CHAMPAGNE}" stop-opacity=".55"/>
    </linearGradient>
  </defs>
  <circle cx="225" cy="190" r="168" fill="{CHAMPAGNE}" opacity=".55"/>
  <circle cx="330" cy="70" r="34" fill="#fff" opacity=".7"/>
  <circle cx="92" cy="300" r="22" fill="{WINE}" opacity=".18"/>
  <rect x="140" y="40" width="170" height="300" rx="22" fill="{BURGUNDY}"/>
  <rect x="156" y="72" width="138" height="232" rx="12" fill="url(#glass)"/>
  <rect x="156" y="52" width="138" height="12" rx="6" fill="{CHAMPAGNE}" opacity=".9"/>
  <line x1="160" y1="148" x2="290" y2="148" stroke="{WINE}" stroke-width="3" opacity=".5"/>
  <line x1="160" y1="226" x2="290" y2="226" stroke="{WINE}" stroke-width="3" opacity=".5"/>
  <g fill="{BURGUNDY}" opacity=".85">
    <rect x="172" y="96" width="16" height="46" rx="6"/><rect x="196" y="100" width="16" height="42" rx="6"/>
    <rect x="220" y="96" width="16" height="46" rx="6"/><rect x="244" y="100" width="16" height="42" rx="6"/>
    <rect x="268" y="96" width="14" height="46" rx="6"/>
  </g>
  <g fill="{WINE}" opacity=".75">
    <rect x="172" y="176" width="22" height="44" rx="8"/><rect x="202" y="176" width="22" height="44" rx="8"/>
    <rect x="232" y="176" width="22" height="44" rx="8"/><rect x="262" y="176" width="20" height="44" rx="8"/>
  </g>
  <g fill="{GOLD}" opacity=".8">
    <rect x="172" y="252" width="18" height="46" rx="6"/><rect x="198" y="256" width="18" height="42" rx="6"/>
    <rect x="224" y="252" width="18" height="46" rx="6"/><rect x="250" y="256" width="18" height="42" rx="6"/>
  </g>
  <rect x="286" y="160" width="6" height="56" rx="3" fill="{CHAMPAGNE}"/>
  <rect x="160" y="340" width="20" height="10" rx="3" fill="{BURGUNDY}"/><rect x="270" y="340" width="20" height="10" rx="3" fill="{BURGUNDY}"/>
  <g transform="translate(318,250)">
    <rect x="0" y="0" width="92" height="58" rx="14" fill="#fff" stroke="#E6DCD0"/>
    <text x="14" y="23" font-family="DM Sans, sans-serif" font-size="11" fill="{GREY}">Breakdown risk</text>
    <text x="14" y="45" font-family="Plus Jakarta Sans, sans-serif" font-size="18" font-weight="800" fill="{SAGE}">Low</text>
    <circle cx="74" cy="38" r="6" fill="{SAGE}"/>
  </g>
  <g transform="translate(40,96)">
    <rect x="0" y="0" width="104" height="58" rx="14" fill="#fff" stroke="#E6DCD0"/>
    <text x="14" y="23" font-family="DM Sans, sans-serif" font-size="11" fill="{GREY}">Inside temp</text>
    <text x="14" y="45" font-family="Plus Jakarta Sans, sans-serif" font-size="18" font-weight="800" fill="{BURGUNDY}">4.2 °C</text>
  </g>
</svg>
"""


def page_home():
    left, right = st.columns([1.15, 1], gap="large", vertical_alignment="center")
    with left:
        st.markdown(f"""
<div class="bv-hero">
  <span class="eyebrow">{icon("snow", 14)} Predictive cooler maintenance</span>
  <h1>Fix the cooler <em>before</em> it breaks.</h1>
  <p>Predict cooler breakdowns, prioritize maintenance and protect business sales with intelligent insights.</p>
</div>""", unsafe_allow_html=True)
        b1, b2, _ = st.columns([1.5, 1.2, 0.6])
        if b1.button("Explore Dashboard", type="primary", icon=":material/arrow_forward:", width="stretch"):
            st.switch_page(page_cooler_obj)
        if b2.button("About the model", width="stretch"):
            st.switch_page(page_about_obj)
    with right:
        st.markdown(f'<div class="bv-visual">{COOLER_ART}</div>', unsafe_allow_html=True)

    st.write("")
    f1, f2, f3 = st.columns(3, gap="medium")
    features = [
        (f1, "activity", "Predict", "A Machine Learning model gives every cooler a chance of breaking down in the "
                                    "next 30 days, from its age, repairs, temperature, complaints and service history."),
        (f2, "list", "Prioritize", "Coolers are ranked by breakdown risk and by the shop sales they put at risk, "
                                  "so technicians visit the most important ones first."),
        (f3, "shield", "Prevent", "Service, repair or replace a cooler before it fails, and plan visits in March "
                                 "before the April–June summer rush."),
    ]
    for col, ic, title, text in features:
        col.markdown(f'<div class="bv-feature"><span class="ic">{icon(ic, 21)}</span><h4>{title}</h4><p>{text}</p></div>',
                     unsafe_allow_html=True)

    st.write("")
    st.markdown(f"""
<div class="bv-about">
  <h3>About the project</h3>
  <p>A beverage bottler makes and bottles soft drinks and delivers them to thousands of shops. It also places its
  own branded <b>visi-coolers</b> in those shops, so the drinks are sold cold. A cooler that stops cooling means warm
  drinks, lost sales and an unhappy shopkeeper, and today coolers are usually repaired only <b>after</b> they break.</p>
  <p><b>BevSight</b> learns from past coolers which ones are likely to break, and turns that into a clear plan:
  who to fix first, whether to repair or replace, and how much sales are at risk.</p>
  <div class="bv-steps">
    <div class="bv-step"><b><span class="n">1</span>Data</b>2,000 past coolers, and whether each one broke down.</div>
    <div class="bv-step"><b><span class="n">2</span>Train</b>A simple model and a Random Forest are compared; the better one is kept.</div>
    <div class="bv-step"><b><span class="n">3</span>Test</b>Accuracy is measured on coolers the model has never seen.</div>
    <div class="bv-step"><b><span class="n">4</span>Act</b>Risk list and map, repair or replace, summer service plan.</div>
  </div>
  <div class="bv-note">{icon("info", 14)} Sample data generated for demonstration. With real cooler service records,
  the same pipeline would simply be retrained.</div>
</div>""", unsafe_allow_html=True)


# ===========================================================================
# COOLER RISK: its own sidebar with sections
# ===========================================================================
S_COOLERS, S_REPAIR, S_SUMMER, S_CHECK, S_UPLOAD = (
    ":material/table_rows: Coolers", ":material/build: Repair or replace", ":material/wb_sunny: Summer service plan",
    ":material/tune: Check one cooler", ":material/upload_file: Upload & update list")
SECTIONS = [S_COOLERS, S_REPAIR, S_SUMMER, S_CHECK, S_UPLOAD]


COOLER_FILTER_DEFAULTS = {"flt_risk": ["High", "Medium"], "flt_area": [], "flt_find": ""}


def reset_cooler_filters():
    for k, v in COOLER_FILTER_DEFAULTS.items():
        st.session_state[k] = v
    _bump("coolers")                      # also undo sorting / ticked row in the list


def page_cooler():
    st.sidebar.markdown('<div class="bv-side-title">Cooler Risk</div>'
                        '<div class="bv-side-sub">Maintenance dashboard</div>', unsafe_allow_html=True)
    section_ = st.sidebar.radio("Sections", SECTIONS, key="cooler_section_v2", label_visibility="collapsed")
    st.sidebar.write("")
    st.sidebar.markdown(f'<div class="bv-side-info"><b>Model</b><br>{cooler_bundle["name"]}<br>'
                        f'<b>Coolers in the list</b><br>{len(fleet):,}<br><b>Alert threshold</b><br>30% chance</div>',
                        unsafe_allow_html=True)
    show_flash()
    components.html(TABLE_MENU, height=0)      # Reset items in every table's ⋮ column menu

    # ---- Coolers: cards, list and map on one screen ----------------------
    if section_ == S_COOLERS:
        page_header("Coolers in shops",
                    f"The <b>{cooler_bundle['name']}</b> model predicts the chance that each cooler breaks down "
                    "in the <b>next 30 days</b>.", ic="activity")
        risk_cards(fleet)

        for k, v in COOLER_FILTER_DEFAULTS.items():      # first visit: start values
            st.session_state.setdefault(k, v)
        f1, f2, f3 = st.columns([2, 3, 2], vertical_alignment="bottom")
        bands = f1.multiselect("Risk", ["High", "Medium", "Low"], key="flt_risk")
        areas = f2.multiselect("Area", sorted(fleet["area"].astype(str).unique()), placeholder="All areas",
                               key="flt_area")
        find = f3.text_input("Find a cooler", placeholder="Cooler ID, e.g. CL-20068", icon=":material/search:",
                             key="flt_find")
        view = fleet.copy()
        if bands:
            view = view[view["risk"].isin(bands)]
        if areas:
            view = view[view["area"].isin(areas)]
        if find.strip():
            view = view[view["cooler_id"].str.contains(find.strip(), case=False, regex=False)]
        view = view.sort_values("breakdown_prob", ascending=False)
        view = view.assign(chance=(view["breakdown_prob"] * 100).round(0))

        st.caption(f"Showing {len(view):,} of {len(fleet):,} coolers, most likely to break first. "
                   "Column menu ⋮ → Reset sorting / Reset filters to undo.")
        st.button("Reset filters", key="resetfilters", on_click=reset_cooler_filters)   # hidden, used by the menu
        if view.empty:
            say("No coolers match these filters. Remove a filter with its ✕, or open the ⋮ menu on a column "
                "of any table and choose <b>Reset filters</b>.")
        else:
            cooler_table(view, SHORT_COLUMNS, key="coolers")

        by_area = (view.groupby("area")
                   .agg(coolers=("cooler_id", "count"),
                        high_risk=("risk", lambda x: (x == "High").sum()),
                        avg_chance=("breakdown_prob", "mean"))
                   .sort_values("avg_chance", ascending=False).reset_index())
        by_area["avg_chance"] = (by_area["avg_chance"] * 100).round(0)
        # the area ticked in "Risk by area" (read before the map, so the map can jump there too)
        sel = st.session_state.get(table_key("areas"))
        rows = (sel.get("selection", {}).get("rows", []) if isinstance(sel, dict)
                else (sel.selection.rows if sel is not None else []))
        picked_area = str(by_area.iloc[rows[0]]["area"]) if rows and rows[0] < len(by_area) else None
        if picked_area != st.session_state.get("_last_picked_area"):
            st.session_state["_last_picked_area"] = picked_area
            st.session_state["mapfocus_main"] = picked_area or "Whole city"

        section("Map", "The same coolers as the list · colour = risk · bigger dot = more likely to break", "map")
        cooler_map(view, height=560)
        section("Risk by area", "Tick an area to see every cooler in it · average chance of the coolers shown",
                "activity")
        if len(view):
            st.caption(":material/check_box: Tick the box at the left of an area to list all its coolers below.")
            reset_sort_button("areas")
            st.dataframe(by_area, hide_index=True, width="stretch", height=min(400, 38 + 35 * len(by_area)),
                         on_select="rerun", selection_mode="single-row", key=table_key("areas"),
                         column_config={"area": "Area", "coolers": "Coolers", "high_risk": "High risk",
                                        "avg_chance": st.column_config.ProgressColumn(
                                            "Avg chance", format="%d%%", min_value=0, max_value=100)})
        if picked_area:
            in_area = fleet[fleet["area"].astype(str) == picked_area].sort_values("breakdown_prob", ascending=False)
            in_area = in_area.assign(chance=(in_area["breakdown_prob"] * 100).round(0))
            counts = in_area["risk"].value_counts()
            section(f"All coolers in {picked_area}",
                    f"{len(in_area):,} coolers · {counts.get('High', 0)} High · {counts.get('Medium', 0)} Medium · "
                    f"{counts.get('Low', 0)} Low · every risk level, most likely to break first", "list")
            cooler_table(in_area, SHORT_COLUMNS, key=f"area_{picked_area}")
        if len(view.dropna(subset=["lat", "lng"])):
            worst = view.groupby("area")["breakdown_prob"].mean().sort_values(ascending=False)
            say(f"<b>{worst.index[0]}</b> has the highest average breakdown chance ({worst.iloc[0]:.0%}). "
                "Plan technician visits there first.")

    # ---- Repair or replace ------------------------------------------------
    elif section_ == S_REPAIR:
        limit = REPLACE_SHARE * NEW_COOLER_PRICE
        page_header("Repair or replace",
                    "Is it cheaper to keep repairing a cooler, or to buy a new one?", ic="wrench")
        n_rep = int((fleet["advice"] == "Replace").sum())
        n_srv = int((fleet["advice"] == "Service soon").sum())
        stat_row([("Replace", n_rep, "likely to break and costly to repair", RISK_COLORS["High"], "refresh"),
                  ("Service soon", n_srv, "30% or more chance of breaking", RISK_COLORS["Medium"], "wrench"),
                  ("Replacement budget", inr(n_rep * NEW_COOLER_PRICE), f"{n_rep} × {inr(NEW_COOLER_PRICE)} per cooler",
                   BURGUNDY, "rupee")])
        say(f"{pill('Replace', *ADVICE_COLORS['Replace'])} when a cooler is likely to break (50%+) <b>and</b> repair "
            f"money (last 12 months + expected next repair) is more than <b>{inr(limit)}</b>, which is 60% of a new "
            f"cooler, or when it is 9+ years old. {pill('Service soon', *ADVICE_COLORS['Service soon'])} when the "
            "chance is 30% or more.")
        rr = fleet[fleet["advice"] != "OK"].sort_values(["advice", "breakdown_prob"], ascending=[True, False])
        rr = rr.assign(chance=(rr["breakdown_prob"] * 100).round(0))
        st.caption(f"{len(rr):,} coolers need action · Replace first, then Service soon, each sorted by breakdown chance.")
        cooler_table(
            rr, ["cooler_id", "area", "age_years", "chance", "repair_money_total", "advice"], key="repair",
            height=min(480, 38 + 35 * len(rr)), all_toggle=False,
            column_config={**COOLER_COLUMNS,
                           "repair_money_total": st.column_config.NumberColumn(
                               "Total repair money", format="₹%d",
                               help="Repair cost in the last 12 months + expected next repair")})

    # ---- Summer service plan ----------------------------------------------
    elif section_ == S_SUMMER:
        page_header("Summer service plan",
                    "Which coolers to service in March, before the April–June rush.", ic="sun")
        top_n = st.slider("Service capacity: how many coolers can technicians service before summer?",
                          10, 150, 50, 10)
        plan = fleet.sort_values("summer_sales_at_risk", ascending=False).head(top_n)
        stat_row([("Coolers in the plan", len(plan), f"top {top_n} by sales at risk", BURGUNDY, "list"),
                  ("Summer sales protected", inr(plan["summer_sales_at_risk"].sum()), "per month, if these are serviced",
                   SAGE, "shield"),
                  ("Areas covered", int(plan["area"].nunique()), "technician routes to plan", GOLD, "map")])
        say("Sales jump in summer (about 1.45× the yearly average). "
            "<b>Priority = shop's summer sales × breakdown chance</b> = sales at risk. "
            "Busy shops with coolers likely to break come first.")
        left, right = st.columns([2, 3], gap="medium")
        area_sum = plan.groupby("area")["summer_sales_at_risk"].sum().sort_values().reset_index()
        box_h = max(320, 34 * len(area_sum) + 60)
        with left:
            section("Sales at risk by area", "Per month, for the coolers in the plan", "rupee")
            fig = px.bar(area_sum, x="summer_sales_at_risk", y="area", orientation="h",
                         labels={"summer_sales_at_risk": "Sales at risk per month (₹)", "area": ""},
                         color="summer_sales_at_risk", color_continuous_scale=[CHAMPAGNE, WINE, BURGUNDY],
                         height=box_h)
            fig.update_traces(marker_line_width=0, hovertemplate="%{y}: ₹%{x:,.0f}<extra></extra>")
            fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), coloraxis_showscale=False, bargap=0.35)
            chart(fig)
        with right:
            section("Prioritized cooler list", "Highest sales at risk first", "list")
            plan = plan.assign(chance=(plan["breakdown_prob"] * 100).round(0),
                               action=np.where(plan["advice"] == "Replace", "Replace before April",
                                               "Full service + cooling check"))
            picked = cooler_table(plan, ["cooler_id", "area", "chance", "summer_sales_at_risk", "action"],
                                  key="summer", height=box_h, all_toggle=False, card_here=False,
                                  column_config={**COOLER_COLUMNS, "action": "Action"})
        if picked is not None:   # full width, below the chart and the list
            cooler_details(picked, key="summer")

    # ---- Check one cooler (what-if) ----------------------------------------
    elif section_ == S_CHECK:
        page_header("Check one cooler",
                    "Pick a cooler, then move the sliders. The model predicts again <b>live</b>, "
                    "which shows what really drives breakdowns.", ic="gauge")
        ranked = fleet.sort_values("breakdown_prob", ascending=False).reset_index(drop=True)
        ids = ranked["cooler_id"].tolist()
        prob_of = dict(zip(ranked["cooler_id"], ranked["breakdown_prob"]))
        # start on a realistic "high but fixable" cooler (about 70%) rather than an extreme one
        start = int((ranked["breakdown_prob"] - 0.70).abs().idxmin())
        if st.session_state.get("check_pick") not in prob_of:   # first visit, or the cooler is gone
            st.session_state["check_pick"] = ids[start]
        cid = st.selectbox("Cooler (sorted by risk)", ids, key="check_pick",
                           format_func=lambda i: f"{i}  ·  {prob_of[i]:.0%}")
        base = fleet.set_index("cooler_id").loc[cid]

        band = base["risk"]
        facts = [("Model", base["model_type"]), ("Age", f"{base['age_years']:.1f} yrs"),
                 ("Repairs (12 m)", int(base["repairs_last_12m"])),
                 ("Inside temp", f"{base['avg_internal_temp_c']:.1f} °C"),
                 ("Last service", f"{int(base['days_since_service'])} days ago"),
                 ("Shop sales / month", inr(base["shop_monthly_sales_rs"])),
                 ("Advice", base["advice"])]
        st.markdown(
            f'<div class="bv-card"><div>'
            f'<div class="id"><span class="chip">{icon("snow", 18)}</span>{cid}</div>'
            f'<div class="where">{base["shop_type"]} · {base["area"]}, Ludhiana</div>'
            f'<div class="facts">'
            + "".join(f'<div class="fact"><span>{k}</span><b>{v}</b></div>' for k, v in facts)
            + f'</div>{reasons_html(base)}</div>'
            f'<div class="bv-badge" style="background:{RISK_TINTS[band]};color:{RISK_COLORS[band]}">'
            f'<div class="pct">{base["breakdown_prob"]:.0%}</div><div class="lbl">{band} risk today</div></div>'
            f'</div>', unsafe_allow_html=True)

        left, right = st.columns([3, 2], gap="large")
        with left:
            section("Change the inputs", "The chance on the right updates as you move a slider", "gauge")
            a = st.slider("Age (years)", 0.0, 15.0, min(15.0, float(base["age_years"])), 0.1)
            rep = st.slider("Repairs in last 12 months", 0, 10, min(10, int(base["repairs_last_12m"])))
            temp = st.slider("Average inside temperature (°C) — ideal is about 4 °C",
                             2.0, 15.0, min(15.0, max(2.0, float(base["avg_internal_temp_c"]))), 0.1)
            comp = st.slider("Shopkeeper complaints in last 90 days", 0, 10,
                             min(10, int(base["complaints_last_90d"])))
            dss = st.slider("Days since last service", 0, 500, min(500, int(base["days_since_service"])))
            pc = st.slider("Power cuts per week in the area", 0.0, 10.0,
                           min(10.0, float(base["area_power_cuts_per_week"])), 0.5)
            doors = st.slider("Door openings per day (how busy the shop is)", 10, 500,
                              min(500, max(10, int(base["daily_door_openings"]))))
            mtypes = sorted(set(MODEL_TYPES) | {base["model_type"]})
            mt = st.selectbox("Cooler model", mtypes, index=mtypes.index(base["model_type"]))
        values = {"age_years": a, "repairs_last_12m": rep, "avg_internal_temp_c": temp,
                  "complaints_last_90d": comp, "days_since_service": dss,
                  "area_power_cuts_per_week": pc, "daily_door_openings": doors, "model_type": mt}
        p = predict_one(values)
        with right:
            new_band = risk_band(p)
            gauge = go.Figure(go.Indicator(
                mode="gauge+number", value=p * 100,
                number={"suffix": "%", "valueformat": ".0f",
                        "font": {"family": "Plus Jakarta Sans", "size": 34, "color": RISK_COLORS[new_band]}},
                title={"text": "Chance of breakdown in 30 days", "font": {"size": 14, "color": GREY}},
                gauge={"axis": {"range": [0, 100], "tickcolor": "#D9C4AC", "tickfont": {"color": GREY}},
                       "bar": {"color": RISK_COLORS[new_band], "thickness": 0.28},
                       "bgcolor": "#fff", "borderwidth": 0,
                       "steps": [{"range": [0, 30], "color": "#E9EEE8"},
                                 {"range": [30, 50], "color": "#F7EEDC"},
                                 {"range": [50, 100], "color": "#F6E7E5"}],
                       "threshold": {"line": {"color": BURGUNDY, "width": 3}, "thickness": 0.8,
                                     "value": float(base["breakdown_prob"]) * 100}}))
            gauge.update_layout(height=260, margin=dict(l=30, r=30, t=50, b=10),
                                transition={"duration": 500, "easing": "cubic-in-out"})
            chart(gauge)
            st.markdown(f'<div style="text-align:center;margin:-6px 0 14px 0">Risk now: '
                        f'{pill(new_band, RISK_COLORS[new_band], RISK_TINTS[new_band])} · '
                        f'<span style="color:{GREY}">line = today ({base["breakdown_prob"]:.0%})</span></div>',
                        unsafe_allow_html=True)
            section("What would help?", "Chance now → after the action", "shield")
            fixes = {
                "Service it today": {**values, "days_since_service": 0},
                "Repair cooling (back to 4.5 °C, no complaints)":
                    {**values, "avg_internal_temp_c": min(values["avg_internal_temp_c"], 4.5),
                     "complaints_last_90d": 0},
                "Replace with a new cooler":
                    {**values, "age_years": 0.1, "repairs_last_12m": 0, "avg_internal_temp_c": 4.0,
                     "complaints_last_90d": 0, "days_since_service": 0},
            }
            for label, v in fixes.items():
                after = predict_one(v)
                b2 = risk_band(after)
                st.markdown(f'<div class="bv-fix"><span>{label}</span><span><span class="from">{p:.0%}</span> → '
                            f'<span class="to" style="color:{RISK_COLORS[b2]}">{after:.0%}</span></span></div>',
                            unsafe_allow_html=True)

    # ---- Upload & update the main list -------------------------------------
    else:
        page_header("Upload & update the cooler list",
                    "Upload the latest cooler data as a CSV file (from Excel: <i>File → Save As → CSV</i>).",
                    ic="upload")
        r1, r2, r3 = st.columns(3, gap="medium")
        for col, ic, title, text in ((r1, "plus", "New cooler ID", "is <b>added</b> to the main list"),
                                     (r2, "refresh", "ID already in the list", "gets its details <b>updated</b>"),
                                     (r3, "shield", "Coolers not in the file", "<b>stay as they are</b> (nothing is deleted)")):
            col.markdown(f'<div class="bv-feature" style="padding:16px 18px"><span class="ic" style="width:34px;height:34px">'
                         f'{icon(ic, 17)}</span><h4 style="font-size:1rem;margin:10px 0 2px 0">{title}</h4>'
                         f'<p>{text}</p></div>', unsafe_allow_html=True)
        st.write("")

        c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
        with c1:
            with st.expander("Which columns does the file need?", expanded=False, icon=":material/view_column:"):
                st.dataframe(
                    pd.DataFrame(
                        [(c, "Required", d) for c, d in UPLOAD_REQUIRED.items()]
                        + [(c, "Optional", d) for c, d in UPLOAD_OPTIONAL.items()],
                        columns=["Column", "Needed?", "What it means"]),
                    hide_index=True, width="stretch")
                st.caption("Column names are not case-sensitive, and spaces work too "
                           "(for example `Age Years` is read as `age_years`). "
                           "**cooler_id** is needed to save coolers to the main list.")
        template = fleet_raw.head(10)[list(UPLOAD_OPTIONAL)[:3] + list(UPLOAD_REQUIRED)
                                      + list(UPLOAD_OPTIONAL)[3:]]
        c2.download_button("Download template", template.to_csv(index=False), icon=":material/download:",
                           file_name="cooler_list_template.csv", mime="text/csv", width="stretch")

        cup_key = f"cooler_upload_{st.session_state.get('cooler_round', 0)}"
        up = st.file_uploader("Drag and drop your CSV file here, or browse", type=["csv"], key=cup_key)
        if up is not None:
            try:
                raw = pd.read_csv(up)
            except Exception as e:  # empty file, not a CSV, wrong encoding …
                raw, problem = None, f"Could not read this file as a CSV ({e})."
            else:
                problem = None
            if raw is not None:
                clean, problem, notes = check_upload(raw)
            if problem:
                st.error(problem, icon=":material/error:")
            else:
                section("File check", f"{up.name}", "check")
                stat_row([("Rows in the file", int(len(raw.dropna(how="all"))), "before checking", BURGUNDY, "list"),
                          ("Coolers checked", int(len(clean)), "ready for prediction", SAGE, "check"),
                          ("Warnings", len(notes), "see the notes below" if notes else "no problems found",
                           GOLD if notes else SAGE, "alert")])
                for n in notes:
                    st.warning(n, icon=":material/warning:")
                res = score_fleet(cooler_store.place_on_map(clean))

                section("Predicted risk", "For every cooler in the file", "activity")
                risk_cards(res)
                res = res.sort_values("breakdown_prob", ascending=False)
                res = res.assign(chance=(res["breakdown_prob"] * 100).round(0))
                cooler_table(res, SHORT_COLUMNS, key="upload", height=min(420, 38 + 35 * len(res)),
                             can_check=False)
                st.download_button("Download results (CSV)",
                                   res.drop(columns=["breakdown_prob", "chance"]).to_csv(index=False),
                                   icon=":material/download:",
                                   file_name="cooler_risk_results.csv", mime="text/csv")

                section("Map of the uploaded coolers", "Placed by their area · colour = risk", "map")
                cooler_map(res, height=420, key="upload")

                section("Save to the main cooler list", "", "upload")
                has_ids = "cooler_id" in [str(c).strip().lower().replace(" ", "_").replace("-", "_")
                                          for c in raw.columns]
                if not has_ids:
                    st.info("This file has no **cooler_id** column, so the coolers can be checked but "
                            "not saved. Add a cooler_id column to save them to the main list.", icon=":material/info:")
                else:
                    pv = cooler_store.preview_save(clean)
                    stat_row([("New coolers to add", pv["new"], "new cooler IDs", SAGE, "plus"),
                              ("Existing coolers to update", pv["update"], "IDs already in the list", GOLD, "refresh")])
                    if pv["repeated_in_file"]:
                        st.caption(f"{pv['repeated_in_file']} cooler ID(s) appear more than once in the file; "
                                   "the last row for each is used.")
                    if st.button("Save to the main list", type="primary", icon=":material/save:",
                                 key=f"save_{cup_key}"):
                        r = cooler_store.save_upload(clean, up.name)
                        msg = (f"Saved: **{r['added']:,}** new cooler(s) added, **{r['updated']:,}** updated. "
                               f"The main list now has **{r['total']:,}** coolers.")
                        if r["not_on_map"]:
                            msg += f" {r['not_on_map']} new cooler(s) have an unknown area and are not on the map."
                        flash("success", msg)
                        st.session_state["cooler_round"] = st.session_state.get("cooler_round", 0) + 1
                        st.rerun()

        st.write("")
        with st.expander("Reset the cooler list to the original sample", icon=":material/restart_alt:"):
            st.markdown("Removes **all coolers added or updated through uploads** and goes back to the "
                        f"original {len(pd.read_csv(cooler_store.BASE_LIST)):,} coolers. A backup of the current "
                        "list is saved first, so you can bring it back below.")
            sure = st.checkbox("Yes, reset the cooler list", key="cooler_reset_sure")
            if st.button("Reset", disabled=not sure, key="cooler_reset_btn"):
                cooler_store.reset_coolers()
                st.session_state.pop("cooler_reset_sure", None)   # untick, so it can't be reset again by accident
                flash("success", "The cooler list is back to the original sample. A backup was saved first.")
                st.rerun()

        backups = cooler_store.list_backups()
        with st.expander(f"Restore an earlier version of the list ({len(backups)} backup"
                         f"{'' if len(backups) == 1 else 's'})", icon=":material/history:"):
            if not backups:
                st.markdown("No backups yet. A backup is saved automatically every time you **Save** an upload "
                            "or **Reset** the list.")
            else:
                st.markdown("A backup is saved automatically before every **Save**, **Reset** and **Restore**. "
                            f"The newest {cooler_store.KEEP_BACKUPS} are kept.")
                pick = st.selectbox("Backup", range(len(backups)), key="restore_pick",
                                    format_func=lambda i: f"{backups[i]['when']}  ·  {backups[i]['coolers']:,} coolers"
                                                          f"  ·  {backups[i]['reason']}")
                if st.button("Restore this version", icon=":material/history:", key="restore_btn"):
                    cooler_store.restore_backup(backups[pick]["path"])
                    st.session_state.pop("restore_pick", None)
                    flash("success", f"Restored the list from {backups[pick]['when']} "
                                     f"({backups[pick]['coolers']:,} coolers). The list before that was backed up too.")
                    st.rerun()

    sample_note()


# ===========================================================================
# ABOUT THE MODEL
# ===========================================================================
def page_about():
    page_header("About the model",
                "A <b>simple baseline</b> (Logistic Regression) and a <b>Random Forest</b> were trained and tested "
                "on coolers they had <b>never seen</b>. The better one is used by the site.",
                kicker="Machine Learning", ic="activity")
    cm = metrics["cooler"]
    best = cm["results"][cm["best"]]
    stat_row([("Recall", f"{best['recall']:.0%}", "of real breakdowns caught", BURGUNDY, "shield"),
              ("Accuracy", f"{best['accuracy']:.0%}", "of all coolers predicted right", SAGE, "check"),
              ("ROC-AUC", f"{best['roc_auc']:.2f}", "ranking quality (1.0 = perfect)", GOLD, "activity"),
              ("Coolers used", f"{cm['n_train'] + cm['n_test']:,}", f"{cm['n_train']:,} train · {cm['n_test']:,} test",
               WINE, "list")])
    say(f"In the history, <b>{cm['breakdown_rate']:.0%}</b> of coolers broke down within 30 days. A cooler is flagged "
        f"when its chance is <b>{cm['threshold']:.0%} or more</b>: missing a breakdown costs more than one extra "
        "check-up, so the model accepts some false alarms to catch more breakdowns.")

    section("Model comparison", f"Both tested on the same {cm['n_test']:,} unseen coolers", "list")
    rows = []
    for name, m in cm["results"].items():
        rows.append({"Model": name + ("  ✓ chosen" if name == cm["best"] else ""),
                     "Accuracy": m["accuracy"] * 100, "Precision": m["precision"] * 100,
                     "Recall": m["recall"] * 100, "F1": m["f1"] * 100, "ROC-AUC": m["roc_auc"]})

    def pct(t):
        return st.column_config.ProgressColumn(t, format="%.1f%%", min_value=0, max_value=100)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"Accuracy": pct("Accuracy"), "Precision": pct("Precision"), "Recall": pct("Recall"),
                                "F1": pct("F1"), "ROC-AUC": st.column_config.NumberColumn("ROC-AUC", format="%.3f")})

    left, right = st.columns(2, gap="medium")
    with left:
        section("Confusion matrix", f"{cm['best']} on the test set", "check")
        (tn, fp), (fn, tp_) = best["confusion_matrix"]
        fig = go.Figure(go.Heatmap(
            z=[[tn, fp], [fn, tp_]], x=["Predicted: OK", "Predicted: will break"], y=["Actually OK", "Actually broke"],
            colorscale=[[0, "#FBF7F2"], [0.5, CHAMPAGNE], [1, WINE]], showscale=False, xgap=4, ygap=4,
            text=[[f"<b>{tn}</b><br>correct", f"<b>{fp}</b><br>false alarm"],
                  [f"<b>{fn}</b><br>missed", f"<b>{tp_}</b><br>caught"]],
            texttemplate="%{text}", textfont={"size": 15, "color": CHARCOAL}, hoverinfo="skip"))
        fig.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0), yaxis=dict(autorange="reversed"))
        chart(fig)
    with right:
        section("What matters most", "Drop in ROC-AUC when a column is shuffled", "activity")
        imp = pd.DataFrame(cm["importance"]).sort_values("importance")
        fig = px.bar(imp, x="importance", y="feature", orientation="h", height=340,
                     labels={"importance": "Drop in AUC when shuffled", "feature": ""},
                     color="importance", color_continuous_scale=[CHAMPAGNE, WINE, BURGUNDY])
        fig.update_traces(marker_line_width=0, hovertemplate="%{y}: %{x:.3f}<extra></extra>")
        fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), coloraxis_showscale=False, bargap=0.35)
        chart(fig)

    with st.expander("What do these numbers mean?", icon=":material/help:"):
        st.markdown(
            "- **Accuracy** — share of all coolers predicted correctly.\n"
            "- **Precision** — of the coolers we flagged, how many really broke (few false alarms).\n"
            "- **Recall** — of the coolers that really broke, how many we caught. "
            "**Most important here:** a missed breakdown costs more than an extra check-up.\n"
            "- **F1** — balance of precision and recall.\n"
            "- **ROC-AUC** — how well the model ranks risky coolers above safe ones "
            "(0.5 = guessing, 1.0 = perfect).\n"
            "- **What matters most** — permutation importance: shuffle one column and measure "
            "how much worse the model gets.")
    sample_note()


# ===========================================================================
# Top menu
# ===========================================================================
page_home_obj = st.Page(page_home, title="Home", icon=":material/home:", default=True, url_path="home")
page_cooler_obj = st.Page(page_cooler, title="Cooler Risk", icon=":material/ac_unit:", url_path="cooler-risk")
page_about_obj = st.Page(page_about, title="About the Model", icon=":material/insights:", url_path="about")
nav = st.navigation([page_home_obj, page_cooler_obj, page_about_obj], position="top")
nav.run()
footer()
