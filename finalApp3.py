"""Fair Price Estimator for Unstiched Pakistani Eastern Wear
Fabric estimation, multi-brand price comparison and market-entry pricing.

Running with:  streamlit run app.py
Expects:   models/classification_model.pkl, clustering_model.pkl,
           regression_model.pkl, metadata.pkl
"""

from __future__ import annotations

import html as _html
import json
import math
from collections import Counter
from dataclasses import dataclass, field, replace

#Importing the libs
import joblib
import numpy as np
import pandas as pd
import streamlit as st


# 0. CONSTANTS

AVAILABLE_BRANDS = [
    "Alkaram Studio",
    "Limelight",
    "Ideas by Gul Ahmed",
    "Asim Jofa",
    "Nishat Linen",
    "Maria B",
]

# Categories below are exactly the ones the saved models were trained on (see metadata.pkl).
FABRIC_TYPES = [
    "Lawn", "Jacquard", "Cambric", "Khaddar", "Karandi", "Silk", "Viscose",
    "Organza", "Cotton", "Chiffon", "Velvet", "Net", "Linen", "Blended",
    "Wash & Wear", "Boski", "Dobby", "Latha", "Slub", "Zari", "Other",
]
SEASONS = ["Spring", "Summer", "Winter", "Fall", "All Season"]
EMB_LEVEL_LABEL = {0: "None", 1: "Light", 2: "Heavy"}   # emb_level is coded 0 / 1 / 2 in the training data
MAX_EMB_TECHNIQUES = 4                                   # emb_technique_count is 0-4 in the training data

# Brand reference lengths (metres) taken from the dataset benchmarks.
# None = brand has no benchmark for that gender in the dataset.
BRAND_STANDARD_LENGTHS = [
    # brand, gender, shirt, trouser, dupatta
    ("Alkaram Studio", "Women", 3.00, 2.40, 2.50),
    ("Alkaram Studio", "Men", 4.50, 4.50, 0.00),
    ("Asim Jofa", "Women", 2.19, 2.73, 1.98),
    ("Ideas by Gul Ahmed", "Women", 2.48, 2.04, 2.47),
    ("Ideas by Gul Ahmed", "Men", 3.25, 3.25, 0.00),
    ("Limelight", "Women", 2.17, 1.94, 2.50),
    ("Nishat Linen", "Women", 3.00, 2.48, 2.50),
    ("Maria B", "Women", None, None, None),
]

MIN_ACTIVE_LEN = 0.25   # smallest sensible length for a piece that is included
MAX_LEN = 10.0          # upper sanity bound per piece (metres)
PRICE_IS_LOG = True     # regression model predicts log(price)

# Pricing rules applied on top of the ML model
MEN_HAS_PRINTED = False      # men's unstitched: no printed range
MEN_HAS_EMBROIDERY = False   # men's unstitched: no embroidered range
COMBO_MIN_UPLIFT = 1.05      # printed + embroidered must cost >= 5% above the
                             # higher of "printed only" / "embroidered only"



# 0b. MARKET CALIBRATION (live prices checked on the brand sites, 5 Dec 2026)

MARKET_SNAPSHOT_DATE = "5 Dec 2026"

FABRIC_TIER = {
    "Lawn": "basic", "Cambric": "basic", "Cotton": "basic", "Wash & Wear": "basic",
    "Blended": "basic", "Viscose": "basic", "Other": "basic",
    "Khaddar": "winter", "Karandi": "winter", "Linen": "winter", "Jacquard": "winter",
    "Silk": "dressy", "Organza": "dressy", "Chiffon": "dressy", "Net": "dressy",
    "Velvet": "velvet",
    "Dobby": "basic", "Latha": "basic", "Slub": "basic",      # light everyday weaves
    "Boski": "dressy", "Zari": "dressy",                       # lustrous / metallic-weave fabrics
}
MARKET_ANCHORS = {
    "Alkaram Studio":     {"basic": dict(P=4800, PE=6000, E=7500),  "winter": dict(P=5000, PE=6500, E=9000),
                           "dressy": dict(P=6500, PE=9000, E=12000), "velvet": dict(P=9000, PE=17500, E=17000)},
    "Maria B":            {"basic": dict(P=9000, PE=12000, E=14000), "winter": dict(P=11000, PE=12000, E=11800),
                           "dressy": dict(P=12000, PE=15500, E=14500), "velvet": dict(P=18000, PE=17500, E=16500)},
    "Asim Jofa":          {"basic": dict(P=3800, PE=8300, E=11000),  "winter": dict(P=4500, PE=8300, E=11000),
                           "dressy": dict(P=6000, PE=9000, E=9450),  "velvet": dict(P=12000, PE=20000, E=20600)},
    "Ideas by Gul Ahmed": {"basic": dict(P=4990, PE=6500, E=8000),  "winter": dict(P=5500, PE=7000, E=9000),
                           "dressy": dict(P=6500, PE=9000, E=11500), "velvet": dict(P=9000, PE=15500, E=16000)},
    "Nishat Linen":       {"basic": dict(P=5290, PE=6000, E=8490),  "winter": dict(P=5800, PE=6990, E=9500),
                           "dressy": dict(P=7500, PE=8500, E=11000), "velvet": dict(P=9000, PE=14500, E=15000)},
    "Limelight":          {"basic": dict(P=3990, PE=5500, E=6990),  "winter": dict(P=4990, PE=6500, E=8490),
                           "dressy": dict(P=6000, PE=8000, E=10500), "velvet": dict(P=9000, PE=19000, E=19900)},
}
PIECE_FACTOR = {1: 0.40, 2: 0.75, 3: 1.00}
LUXURY_UPLIFT = 1.40
DYED_FACTOR = 0.80
CALIBRATION_STRENGTH = 0.25
CALIBRATION_BAND = (0.75, 1.30)

OBSERVED_PRICES = [
    ("Alkaram Studio", "Velvet", 3, 0, 1, 0, 15490, "Velvet embroidered V10"),
    ("Alkaram Studio", "Velvet", 3, 0, 1, 0, 18990, "Velvet embroidered V3"),
    ("Alkaram Studio", "Khaddar", 2, 1, 0, 0, 3290, "Khaddar printed 2pc (reg.)"),
    ("Alkaram Studio", "Viscose", 3, 1, 0, 0, 6990, "Viscose printed suit (reg.)"),
    ("Alkaram Studio", "Blended", 3, 1, 0, 0, 4790, "Dobby crepe printed suit (reg.)"),
    ("Maria B", "Linen", 3, 0, 1, 0, 11290, "Twill linen embroidered"),
    ("Maria B", "Linen", 3, 0, 1, 0, 12290, "Twill linen embroidered"),
    ("Maria B", "Velvet", 3, 0, 1, 0, 15990, "Velvet embroidered"),
    ("Maria B", "Velvet", 3, 0, 1, 0, 17290, "Velvet embroidered"),
    ("Maria B", "Silk", 3, 0, 1, 0, 14990, "Raw silk embroidered"),
    ("Maria B", "Silk", 3, 0, 1, 0, 18990, "Raw silk embroidered"),
    ("Maria B", "Net", 3, 0, 1, 0, 12990, "Poly net embroidered"),
    ("Maria B", "Linen", 3, 0, 1, 1, 25990, "Linen embroidered (luxury)"),
    ("Asim Jofa", "Cambric", 3, 1, 0, 0, 3949, "Digital printed cambric"),
    ("Asim Jofa", "Lawn", 3, 1, 0, 0, 3690, "Printed lawn"),
    ("Asim Jofa", "Cambric", 3, 1, 1, 0, 8299, "Printed embroidered cambric (reg.)"),
    ("Asim Jofa", "Chiffon", 3, 0, 1, 0, 9395, "Embroidered chiffon"),
    ("Asim Jofa", "Velvet", 3, 0, 1, 0, 20624, "Embroidered velvet"),
    ("Ideas by Gul Ahmed", "Cotton", 3, 1, 0, 0, 4990, "Printed cotton 3pc suit"),
    ("Nishat Linen", "Khaddar", 3, 1, 0, 0, 5290, "Printed suit"),
    ("Nishat Linen", "Khaddar", 3, 1, 0, 0, 7490, "Digital printed suit"),
    ("Nishat Linen", "Khaddar", 3, 1, 1, 0, 5990, "Printed embroidered suit"),
    ("Nishat Linen", "Khaddar", 3, 1, 1, 0, 7990, "Digital printed embroidered suit"),
    ("Nishat Linen", "Khaddar", 3, 0, 1, 0, 8490, "Embroidered suit"),
    ("Limelight", "Velvet", 2, 0, 1, 0, 13999, "Premium velvet embroidered 2pc"),
]

SUB_SHIRT_DUPATTA = "Shirt + Dupatta"
SUB_SHIRT_TROUSER = "Shirt + Trouser"


# 1. PAGE CONFIG & THEME

st.set_page_config(
    page_title="Fair Price Estimator for Unstiched Pakistani Eastern Wear",
    page_icon="👗✨",
    layout="centered",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,500;0,600;0,700;1,500&family=Jost:wght@400;500;600&family=Nunito:wght@400;500;600;700&display=swap');

    :root {
        --cream: #FBF5EC;  --latte: #EFE2D0;  --sand: #E3CFB6;  --caramel: #B9794A;
        --mocha: #8A5A3B;  --cocoa: #6B4430;  --espresso: #3E2619; --ink: #4A2F20; --muted: #7C5F4C;
        --blush: #F1DDCB;  --sub: 'Playfair Display', serif; --good: #4F6B3A;  --bad: #9A3F2E;
    }

    .stApp {
        background: linear-gradient(135deg, #FDF8F5 0%, #F5C6D6 52%, #E8D3C7 100%);
        background-attachment: fixed;
        font-family: 'Nunito', sans-serif; color: var(--ink);
    }
    .block-container {
        background: rgba(253, 248, 241, 0.88);
        backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
        border: 1px solid rgba(185, 121, 74, 0.25);
        border-radius: 26px;
        padding: 2.6rem 2.6rem 3rem 2.6rem !important;
        margin-top: 2.2rem; margin-bottom: 2.2rem;
        box-shadow: 0 18px 44px rgba(62, 38, 25, 0.16);
        max-width: 900px;
    }
    
    
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #EBD2C8 0%, #D8B4A6 100%);
        border-right: 1px solid rgba(253, 248, 241, 0.35);
    }
    section[data-testid="stSidebar"] * { color: #3E2619 !important; font-family: 'Nunito', sans-serif; }
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] h3 * {
        font-family: 'Playfair Display', serif !important; font-size: 1.3rem !important; color: #3E2619 !important;
    }
    section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
        background-color: rgba(253, 248, 241, 0.38) !important; border: 1px solid rgba(185, 121, 74, 0.35) !important;
    }
    section[data-testid="stSidebar"] div[data-baseweb="select"] div,
    section[data-testid="stSidebar"] div[data-baseweb="select"] input {
        color: #3E2619 !important; -webkit-text-fill-color: #3E2619 !important; background: transparent !important;
    }

    p, li, label, span { font-family: 'Nunito', sans-serif; }

    /* Headings (Main Title, Subheaders, and Streamlit inner heading spans) */
    h1, h1 *,
    h2, h2 *,
    h3, h3 *,
    [data-testid="stTitle"], [data-testid="stTitle"] *,
    [data-testid="stHeading"], [data-testid="stHeading"] *,
    [data-testid="stHeadingWithActionElements"], [data-testid="stHeadingWithActionElements"] * {
        font-family: 'Playfair Display', serif !important;
        color: var(--espresso) !important;
        font-weight: 700 !important;
    }
    h1 { text-align: center; font-size: 2.6rem !important; margin-bottom: 0.1rem !important; letter-spacing: 0.01em; }
    h2, h3 { margin-top: 1.4rem !important; letter-spacing: 0.02em; }
    
    .project-credit {
        text-align: center; font-family: 'Playfair Display', serif !important; font-size: 0.95rem; letter-spacing: 0.14em;
        text-transform: uppercase; color: var(--mocha); margin: 0.2rem 0 0.9rem 0; font-weight: 600;
    }
    .subtitle-text {
        text-align: center; color: var(--muted); font-size: 1rem; font-family: 'Playfair Display', serif !important; letter-spacing: 0.03em;
        margin-bottom: 2rem; padding-bottom: 1.2rem; border-bottom: 1px solid rgba(185,121,74,0.3);
    }

    /* Inputs */
    div[data-baseweb="select"] div, div[data-baseweb="input"] input, input, select, textarea {
        color: #2B1A10 !important; -webkit-text-fill-color: #2B1A10 !important; background-color: #FFFBF6 !important;
    }
    div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {
        background-color: #FFFBF6 !important; border: 1.5px solid var(--sand) !important;
        border-radius: 12px !important; transition: all 0.2s ease;
    }
    div[data-baseweb="select"] > div:hover, div[data-baseweb="input"] > div:hover {
        border-color: var(--caramel) !important; box-shadow: 0 0 0 3px rgba(185, 121, 74, 0.18);
    }
    label[data-testid="stWidgetLabel"] p { font-weight: 700 !important; font-size: 0.88rem !important; color: var(--cocoa) !important; }
    div[data-testid="stRadio"] label p { font-weight: 600 !important; }

    /* Popup / dialog */
    div[data-testid="stDialog"] div[role="dialog"] {
        background: var(--cream) !important; border: 1px solid var(--sand); border-radius: 22px !important; color: var(--ink);
    }
    div[data-testid="stDialog"] h1, div[data-testid="stDialog"] h1 *,
    div[data-testid="stDialog"] h2, div[data-testid="stDialog"] h2 * {
        color: var(--espresso) !important; font-family: 'Playfair Display', serif !important;
    }

    /* Metrics & dataframes */
    div[data-testid="stMetric"] {
        background: #FFFBF6; border: 1px solid var(--sand); border-left: 4px solid var(--caramel);
        border-radius: 12px; padding: 0.8rem 1rem;
    }
    div[data-testid="stMetricValue"] { font-family: 'Playfair Display', serif; color: var(--espresso); font-weight: 700; }
    div[data-testid="stDataFrame"] { border: 1px solid var(--sand); border-radius: 12px; overflow: hidden; }
    div[data-testid="stExpander"] { border: 1px solid var(--sand) !important; border-radius: 14px !important; background: #FFFBF6; }
    div[data-testid="stAlert"] { border-radius: 14px; }

    /* Cards */
    .prediction-box {
        background: linear-gradient(145deg, #F7E6D2 0%, #EBCFB0 100%);
        border: 1.5px solid var(--caramel); border-radius: 20px; padding: 1.7rem;
        text-align: center; margin: 1.5rem 0 1rem 0; box-shadow: 0 8px 22px rgba(107, 68, 48, 0.16);
    }
    .prediction-title { font-family: 'Playfair Display', serif; font-size: 1.25rem; color: var(--cocoa); margin-bottom: 0.3rem; font-weight: 600; }
    .prediction-value { font-family: 'Playfair Display', serif; font-size: 2.5rem; color: var(--espresso); font-weight: 700; letter-spacing: -0.01em; }
    .prediction-note { font-size: 0.85rem; color: var(--muted); margin-top: 0.5rem; }

    .recommendation-banner {
        background: linear-gradient(120deg, #F3E1CC 0%, #E8CBAA 100%);
        border-left: 5px solid var(--mocha); border-radius: 12px; padding: 1.1rem 1.3rem; margin: 1rem 0 1.5rem 0;
        color: var(--espresso); font-weight: 600; box-shadow: 0 4px 12px rgba(107, 68, 48, 0.1);
    }
    .recommendation-banner small { display:block; font-weight:500; color: var(--muted); margin-top:0.3rem; }

    .metric-box {
        background: #F8EEDF; border-left: 4px solid var(--mocha); border-radius: 10px;
        padding: 1rem 1.25rem; margin: 0.75rem 0 1.5rem 0; color: var(--ink);
    }

    /* Brand comparison grid */
    .brand-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 1rem; margin: 0.6rem 0 1.3rem 0; }
    .brand-card {
        background: #FFFBF6; border: 1.5px solid var(--sand); border-radius: 18px;
        padding: 1.2rem 1.1rem 1.05rem 1.1rem; text-align: center; position: relative;
        box-shadow: 0 3px 10px rgba(107,68,48,0.08); transition: transform .2s ease, box-shadow .2s ease;
    }
    .brand-card:hover { transform: translateY(-3px); box-shadow: 0 10px 22px rgba(107,68,48,0.18); }
    .brand-card.best { background: linear-gradient(160deg, #F8E7D3, #EFD4B6); border: 2px solid var(--mocha); }
    .brand-badge {
        display:inline-block; background: var(--mocha); color:#FFF6EA; font-size:0.7rem; font-weight:700;
        padding:0.18rem 0.7rem; border-radius:999px; margin-bottom:0.5rem; letter-spacing:0.05em;
    }
    .brand-rank { font-size:0.74rem; color: var(--caramel); font-weight:700; margin-bottom:0.5rem; letter-spacing:0.05em; }
    .brand-name { font-family:'Playfair Display', serif; font-size:1.25rem; font-weight:700; color: var(--espresso); }
    .brand-price { font-family:'Playfair Display', serif; font-size:1.7rem; font-weight:700; color: var(--cocoa); margin:0.3rem 0 0.15rem 0; }
    .brand-sub { font-size:0.8rem; color: var(--muted); line-height: 1.45; }

    /* Fabric summary */
    .fabric-box {
        background:#F8EEDF; border-left:4px solid var(--caramel); border-radius:12px;
        padding:1rem 1.3rem; margin:0.6rem 0 1.2rem 0; color: var(--ink);
    }
    .fabric-row { display:flex; justify-content:space-between; padding:0.2rem 0; font-size:0.93rem; }
    .fabric-row.total { border-top:1px dashed var(--caramel); margin-top:0.4rem; padding-top:0.5rem; font-weight:700; }
    .fabric-ok { color: var(--good); font-weight:700; }
    .fabric-bad { color: var(--bad); font-weight:700; }

    /* Tier cards */
    .tier-grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap:1rem; margin:0.6rem 0 1.3rem 0; }
    .tier-card { background:#FFFBF6; border:1.5px solid var(--sand); border-radius:16px; padding:1.3rem; text-align:center; box-shadow: 0 3px 10px rgba(107,68,48,0.07); }
    .tier-card.mid { border:2px solid var(--mocha); background: linear-gradient(160deg, #FFF8EE, #F6E4CE); }
    .tier-name { font-family:'Playfair Display', serif; font-size:1.15rem; color: var(--cocoa); font-weight:700; }
    .tier-price { font-size:1.15rem; font-weight:700; color: var(--espresso); margin:0.6rem 0 0.35rem 0; }
    .tier-desc { font-size:0.83rem; color: var(--muted); }
    .tier-margin { font-size:0.82rem; margin-top:0.5rem; }

    /* Bars */
    .bar-row { display:flex; align-items:center; gap:0.7rem; margin:0.45rem 0; font-size:0.88rem; }
    .bar-label { width:150px; color: var(--cocoa); font-weight:700; flex-shrink:0; }
    .bar-track { flex:1; background:#EBDCC8; border-radius:999px; height:14px; overflow:hidden; }
    .bar-fill { height:100%; border-radius:999px; background:linear-gradient(90deg,#D9A877,#8A5A3B); }
    .bar-fill.you { background:linear-gradient(90deg,#C98A5B,#3E2619); }
    .bar-val { width:110px; text-align:right; color: var(--espresso); font-weight:700; flex-shrink:0; }

    /* Reference table */
    table.ref-table { width:100%; border-collapse:collapse; font-size:0.9rem; }
    table.ref-table th { background: var(--sand); color: var(--espresso); padding:0.6rem 0.65rem; text-align:left; font-family:'Playfair Display', serif; font-size:1rem; }
    table.ref-table td { padding:0.5rem 0.65rem; border-bottom:1px solid #EADBC7; color: var(--ink); }
    table.ref-table tr:nth-child(even) td { background:#F8EEDF; }

    .stButton > button {
        width: 100%;
        background: linear-gradient(90deg, #A8693F 0%, #6B4430 100%);
        color: #FFF6EA !important; border: none; border-radius: 14px;
        padding: 0.75rem 1.5rem; font-family: 'Nunito', sans-serif; font-weight: 700;
        font-size: 1rem; letter-spacing: 0.02em;
        box-shadow: 0 5px 14px rgba(107, 68, 48, 0.28); transition: all 0.25s ease; margin-top: 0.75rem;
    }
    .stButton > button:hover {
        background: linear-gradient(90deg, #6B4430 0%, #3E2619 100%);
        box-shadow: 0 8px 20px rgba(62, 38, 25, 0.38); transform: translateY(-1px); color: #FFF6EA !important;
    }

    @media (max-width: 640px) {
        .block-container { padding: 1.4rem 1rem 2rem 1rem !important; margin-top: 1rem; }
        .bar-label { width: 95px; } .bar-val { width: 85px; }
        h1 { font-size: 2rem !important; }
    }
    header[data-testid="stHeader"] { background: transparent !important; }
    footer {visibility: hidden;}
</style>
""",
    unsafe_allow_html=True,
)



# 2. SMALL HELPER FUNCTIONS

def esc(x) -> str:
    return _html.escape(str(x))


def render(markup: str) -> None:
    """Render HTML safely: strip per-line indentation so Markdown never
    mistakes indented HTML for a code block."""
    st.markdown("".join(l.strip() for l in markup.strip().splitlines()), unsafe_allow_html=True)


def pkr(x: float) -> str:
    return f"PKR {x:,.0f}"


def round_price(x: float, step: int = 50) -> float:
    return round(x / step) * step


def yes_no(x) -> str:
    return "Yes" if x == 1 else "No"


def clean_length(value, lo: float = 0.0, hi: float = MAX_LEN) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return lo
    if not math.isfinite(v):
        return lo
    return min(max(v, lo), hi)


def safe_leftover(available: float, required: float) -> tuple[float, float]:
    available, required = clean_length(available, hi=1e4), clean_length(required, hi=1e4)
    return max(0.0, available - required), max(0.0, required - available)



# 3. SPECIFICATIONS MODEL

@dataclass
class Spec:
    gender: int
    fabric: str
    season: str
    pieces: int
    sub_option: str
    lengths: dict
    is_printed: int
    is_dyed: int
    has_embroidery: int
    name_luxury: int
    available_m: float = field(default=0.0)
    emb_level: int = 0        # 0 none / 1 light / 2 heavy  (model feature emb_level)
    emb_techniques: int = 0   # 0-4                         (model feature emb_technique_count)
    gift_box: int = 0         # 0 / 1                       (model feature has_gift_box)

    @property
    def components(self) -> list[str]:
        return active_components(self.gender, self.pieces, self.sub_option)

    @property
    def total_length(self) -> float:
        return sum(self.lengths[c] for c in self.components)

    def signature(self) -> tuple:
        return (
            self.gender, self.fabric, self.season, self.pieces, self.sub_option,
            tuple(sorted(self.lengths.items())),
            self.is_printed, self.is_dyed, self.has_embroidery, self.name_luxury,
            self.emb_level, self.emb_techniques, self.gift_box,
        )


def active_components(gender: int, pieces: int, sub_option: str = "") -> list[str]:
    if pieces == 1:
        return ["shirt"]
    if pieces == 2:
        if gender == 1 or sub_option == SUB_SHIRT_TROUSER:
            return ["shirt", "trouser"]
        return ["shirt", "dupatta"]
    return ["shirt", "trouser"] if gender == 1 else ["shirt", "trouser", "dupatta"]


COMPONENT_LABEL = {"shirt": "Shirt", "trouser": "Trouser", "dupatta": "Dupatta"}
COMPONENT_DEFAULT = {"shirt": 3.0, "trouser": 2.5, "dupatta": 2.5}



# 4. REUSABLE INPUT FORM

def spec_form(prefix: str, with_stock: bool = True, force_season: str | None = None) -> Spec:
    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox(
            "Gender:", [0, 1], key=f"{prefix}_gender",
            format_func=lambda x: "Women" if x == 0 else "Men",
        )
        fabric = st.selectbox("Fabric Type:", FABRIC_TYPES, key=f"{prefix}_fabric")
        if force_season is None:
            season = st.selectbox("Season:", SEASONS, key=f"{prefix}_season")
        else:
            season = force_season

        piece_options = [1, 2, 3] if gender == 0 else [1, 2]
        pieces = st.selectbox(
            "Pieces Configuration:", piece_options, key=f"{prefix}_pieces_{gender}",
            format_func=lambda n: {1: "1-Piece (Shirt)", 2: "2-Piece", 3: "3-Piece (Shirt + Trouser + Dupatta)"}[n],
        )

        sub_option = ""
        if pieces == 2 and gender == 0:
            sub_option = st.radio(
                "2-Piece Combination:", [SUB_SHIRT_DUPATTA, SUB_SHIRT_TROUSER],
                key=f"{prefix}_sub", horizontal=True,
            )
        elif pieces == 2 and gender == 1:
            st.caption("Men's 2-piece = Shirt + Trouser.")

    components = active_components(gender, pieces, sub_option)

    with col2:
        lengths = {"shirt": 0.0, "trouser": 0.0, "dupatta": 0.0}
        for comp in components:
            raw = st.number_input(
                f"{COMPONENT_LABEL[comp]} Length (m):",
                min_value=MIN_ACTIVE_LEN, max_value=MAX_LEN,
                value=3.0 if (gender == 1 or comp == "shirt") else COMPONENT_DEFAULT[comp],
                step=0.25, format="%.2f", key=f"{prefix}_{comp}_{gender}",
                help=f"Between {MIN_ACTIVE_LEN} and {MAX_LEN} metres.",
            )
            lengths[comp] = clean_length(raw, MIN_ACTIVE_LEN, MAX_LEN)

        omitted = [COMPONENT_LABEL[c] for c in lengths if c not in components]
        if omitted:
            st.caption(f"Not included in this suit: {', '.join(omitted)}.")

        if gender == 1 and not MEN_HAS_PRINTED:
            is_printed = 0
        else:
            is_printed = st.selectbox("Is Printed?", [0, 1], key=f"{prefix}_printed", format_func=yes_no)
        is_dyed = st.selectbox("Is Dyed?", [0, 1], key=f"{prefix}_dyed", format_func=yes_no)
        emb_level, emb_tech = 0, 0
        if not (gender == 1 and not MEN_HAS_EMBROIDERY):
            emb_level = st.selectbox(
                "Embroidery Level:", [0, 1, 2], key=f"{prefix}_emb_level",
                format_func=lambda x: EMB_LEVEL_LABEL[x],
                help="Coded 0 = none, 1 = light, 2 = heavy in the training data.",
            )
            if emb_level > 0:
                emb_tech = st.selectbox(
                    "Embroidery Techniques Used:", list(range(MAX_EMB_TECHNIQUES + 1)), index=1,
                    key=f"{prefix}_emb_tech",
                    help="How many different embroidery techniques the suit uses (e.g. thread, sequins, zari).",
                )
        has_emb = 1 if emb_level > 0 else 0
        if gender == 1 and not (MEN_HAS_PRINTED and MEN_HAS_EMBROIDERY):
            st.caption("Men's unstitched range has no printed / embroidered options.")
        luxury = st.selectbox("Luxury Line?", [0, 1], key=f"{prefix}_lux", format_func=yes_no)
        gift_box = st.selectbox("Premium Gift Box?", [0, 1], key=f"{prefix}_gift", format_func=yes_no)

    available = 0.0
    if with_stock:
        available = clean_length(
            st.number_input(
                "Fabric you have / plan to buy (m) — optional, 0 to skip:",
                min_value=0.0, max_value=100.0, value=0.0, step=0.25, format="%.2f",
                key=f"{prefix}_stock",
                help="Used only to show leftover fabric or any shortfall.",
            ),
            hi=100.0,
        )

    spec = Spec(gender, fabric, season, pieces, sub_option, lengths,
                is_printed, is_dyed, has_emb, luxury, available,
                emb_level=emb_level, emb_techniques=emb_tech, gift_box=gift_box)

    if lengths["shirt"] and lengths["shirt"] < 1.0:
        st.warning("Shirt length under 1 m is unusually short — please double-check.")
    return spec


def render_fabric_summary(spec: Spec) -> None:
    rows = "".join(
        f'<div class="fabric-row"><span>{COMPONENT_LABEL[c]}</span><span>{spec.lengths[c]:.2f} m</span></div>'
        for c in spec.components
    )
    rows += f'<div class="fabric-row total"><span>Total fabric required</span><span>{spec.total_length:.2f} m</span></div>'
    if spec.available_m > 0:
        leftover, shortfall = safe_leftover(spec.available_m, spec.total_length)
        if shortfall > 0:
            rows += f'<div class="fabric-row"><span>Available</span><span>{spec.available_m:.2f} m</span></div>'
            rows += f'<div class="fabric-row"><span>Shortfall</span><span class="fabric-bad">{shortfall:.2f} m more needed</span></div>'
        else:
            rows += f'<div class="fabric-row"><span>Available</span><span>{spec.available_m:.2f} m</span></div>'
            rows += f'<div class="fabric-row"><span>Leftover fabric</span><span class="fabric-ok">{leftover:.2f} m</span></div>'
    render(f'<div class="fabric-box"><b>🧵 Fabric Summary ({" + ".join(COMPONENT_LABEL[c] for c in spec.components)})</b>{rows}</div>')



# 5. BRAND LENGTHS POPUP

def _lengths_table_html(gender_filter: str) -> str:
    def cell(v, na="—"):
        return na if v is None else f"{v:.2f}"

    body = ""
    for brand, gender, shirt, trouser, dupatta in BRAND_STANDARD_LENGTHS:
        if gender_filter != "All" and gender != gender_filter:
            continue
        if shirt is None:
            body += f"<tr><td>{esc(brand)}</td><td>{gender}</td><td colspan='4'><i>No benchmark in dataset</i></td></tr>"
            continue
        total = shirt + trouser + dupatta
        dup = "N/A" if dupatta == 0 else cell(dupatta)
        body += (f"<tr><td><b>{esc(brand)}</b></td><td>{gender}</td><td>{cell(shirt)}</td>"
                 f"<td>{cell(trouser)}</td><td>{dup}</td><td><b>{total:.2f}</b></td></tr>")
    if not body:
        body = "<tr><td colspan='6'>No brands match this filter.</td></tr>"
    return ('<table class="ref-table"><thead><tr><th>Brand</th><th>Gender</th><th>Shirt (m)</th>'
            f'<th>Trouser (m)</th><th>Dupatta (m)</th><th>Total (m)</th></tr></thead><tbody>{body}</tbody></table>')


def _lengths_content(key: str) -> None:
    choice = st.radio("Show:", ["All", "Women", "Men"], horizontal=True, key=f"{key}_filter")
    render(_lengths_table_html(choice))
    st.caption("Standard dataset length benchmarks in metres. Brands may vary slightly by design.")


_dialog = getattr(st, "dialog", None) or getattr(st, "experimental_dialog", None)

if _dialog:
    @_dialog("📏 Brand Standard Fabric Lengths", width="large")
    def _lengths_dialog(key: str) -> None:
        _lengths_content(key)
else:
    _lengths_dialog = None


def lengths_button(key: str) -> None:
    if st.button("📏 View Brand Standard Lengths", key=f"{key}_btn"):
        if _lengths_dialog:
            _lengths_dialog(key)
        else:
            st.session_state[f"{key}_open"] = not st.session_state.get(f"{key}_open", False)
    if not _lengths_dialog and st.session_state.get(f"{key}_open"):
        with st.container():
            _lengths_content(key)



# 6. MODELS & PREDICTION

@st.cache_resource
def load_models():
    try:
        clf = joblib.load("models/classification_model.pkl")
        clust = joblib.load("models/clustering_model.pkl")
        reg = joblib.load("models/regression_model.pkl")
        meta = joblib.load("models/metadata.pkl")
        return clf, clust, reg, meta, None
    except Exception as e:
        return None, None, None, None, str(e)


clf, clust, reg, meta, error = load_models()


def normalize_spec(spec: Spec) -> Spec:
    if spec.gender == 1:
        spec = replace(
            spec,
            is_printed=spec.is_printed if MEN_HAS_PRINTED else 0,
            has_embroidery=spec.has_embroidery if MEN_HAS_EMBROIDERY else 0,
            emb_level=spec.emb_level if MEN_HAS_EMBROIDERY else 0,
            emb_techniques=spec.emb_techniques if MEN_HAS_EMBROIDERY else 0,
        )
    return spec


def fabric_tier(spec: Spec) -> str:
    tier = FABRIC_TIER.get(spec.fabric, "basic")
    if spec.season == "Winter" and tier == "basic":
        tier = "winter"
    elif spec.season == "Summer" and tier == "winter":
        tier = "basic"
    return tier


def _standard_total(brand: str, spec: Spec) -> float | None:
    for b, g, shirt, trouser, dupatta in BRAND_STANDARD_LENGTHS:
        if b == brand and g == "Women" and shirt is not None:
            std = {"shirt": shirt, "trouser": trouser, "dupatta": dupatta}
            return sum(std[c] for c in spec.components) or None
    return None


def market_anchor(brand: str, spec: Spec) -> float | None:
    if spec.gender == 1 or brand not in MARKET_ANCHORS:
        return None
    if spec.is_printed and spec.has_embroidery:
        style, mult = "PE", 1.0
    elif spec.has_embroidery:
        style, mult = "E", 1.0
    elif spec.is_printed:
        style, mult = "P", 1.0
    else:
        style, mult = "P", DYED_FACTOR
    base = MARKET_ANCHORS[brand][fabric_tier(spec)][style] * mult
    base *= PIECE_FACTOR.get(spec.pieces, 1.0)
    if spec.name_luxury == 1:
        base *= LUXURY_UPLIFT
    std = _standard_total(brand, spec)
    if std:
        base *= min(max((spec.total_length / std) ** 0.5, 0.85), 1.20)
    return base


def calibrate(raw: float | None, anchor: float | None) -> float:
    if anchor is None:
        if raw is None:
            raise ValueError("no model and no market data for this selection")
        return raw
    if raw is None:
        return anchor
    blended = anchor * (raw / anchor) ** CALIBRATION_STRENGTH
    lo, hi = CALIBRATION_BAND
    return min(max(blended, anchor * lo), anchor * hi)


def raw_model_price(brand: str, spec: Spec) -> float | None:
    if reg is None or error:
        return None
    out, _ = run_model(reg, full_feature_row(brand, spec), "predict")
    raw = float(np.ravel(out)[0])
    price = math.exp(raw) if PRICE_IS_LOG else raw
    if not math.isfinite(price) or price <= 0:
        raise ValueError("model returned an invalid price")
    return price


def model_price(brand: str, spec: Spec) -> float:
    price = calibrate(raw_model_price(brand, spec), market_anchor(brand, spec))
    if not math.isfinite(price) or price <= 0:
        raise ValueError("invalid price")
    return price


def brand_price(brand: str, spec: Spec) -> tuple[float, bool]:
    price = model_price(brand, spec)
    if spec.is_printed == 1 and spec.has_embroidery == 1:
        printed_only = model_price(brand, replace(spec, has_embroidery=0))
        embroidered_only = model_price(brand, replace(spec, is_printed=0))
        floor = max(printed_only, embroidered_only) * COMBO_MIN_UPLIFT
        if price < floor:
            return floor, True
    return price, False


def predict_all_brands(spec: Spec) -> tuple[pd.DataFrame, list[str]]:
    spec = normalize_spec(spec)
    rows, errors = [], []
    total = max(spec.total_length, MIN_ACTIVE_LEN)
    for brand in AVAILABLE_BRANDS:
        try:
            price, adjusted = brand_price(brand, spec)
            rows.append({"Brand": brand, "Price": price, "PerMeter": price / total, "Adjusted": adjusted})
        except Exception as e:
            errors.append(f"{brand}: {e}")
    df = pd.DataFrame(rows, columns=["Brand", "Price", "PerMeter", "Adjusted"])
    return df.sort_values("Price").reset_index(drop=True), errors


def render_model_metric() -> None:
    if isinstance(meta, dict):
        for k, v in meta.items():
            if any(t in str(k).lower() for t in ("r2", "score", "accuracy")):
                try:
                    val = f"{v * 100:.2f}%" if isinstance(v, float) and v <= 1.0 else f"{float(v):.4f}"
                except (TypeError, ValueError):
                    continue
                render(f'<div class="metric-box"><b>Model Evaluation ({esc(str(k).replace("_", " ").title())}):</b> {val}</div>')
                return


# 6b. MODEL INPUT LAYER
#     All three saved models (regression, classification, clustering) are scikit-learn
#     Pipelines trained on the SAME 14 raw columns (see metadata.pkl):
#       brand_name, gender, fabric_type_grp, season_clean, pieces_known, shirt_length_m,
#       trouser_length_m, dupatta_length_m, is_printed, is_dyed, emb_technique_count,
#       emb_level, has_gift_box, name_luxury
#     In training, a component a suit does not include (e.g. the dupatta of a 2-piece)
#     was filled with the default length (2.5 m), never 0. Sending 0 would be ~87 standard
#     deviations away for the dupatta, so absent pieces use the training defaults below.

class ModelInputError(Exception):
    pass


GENDER_LABEL = {0: "Women", 1: "Men"}
FALLBACK_NUMERIC_DEFAULTS = {
    "pieces_known": 3.0, "shirt_length_m": 3.0, "trouser_length_m": 2.5, "dupatta_length_m": 2.5,
    "is_printed": 0.0, "is_dyed": 0.0, "emb_technique_count": 0.0, "emb_level": 1.0,
    "has_gift_box": 0.0, "name_luxury": 0.0,
}


def numeric_defaults() -> dict:
    d = dict(FALLBACK_NUMERIC_DEFAULTS)
    if isinstance(meta, dict) and isinstance(meta.get("numeric_defaults"), dict):
        d.update({str(k): float(v) for k, v in meta["numeric_defaults"].items()})
    return d


def full_feature_row(brand: str, spec: Spec) -> dict:
    """One input row in the exact schema the models were trained on."""
    nd = numeric_defaults()
    inc = set(spec.components)

    def length(comp: str) -> float:
        return spec.lengths[comp] if comp in inc else nd[f"{comp}_length_m"]

    return {
        "brand_name": brand,
        "gender": GENDER_LABEL[spec.gender],
        "fabric_type_grp": spec.fabric,
        "season_clean": spec.season,
        "pieces_known": float(spec.pieces),
        "shirt_length_m": length("shirt"),
        "trouser_length_m": length("trouser"),
        "dupatta_length_m": length("dupatta"),
        "is_printed": float(spec.is_printed),
        "is_dyed": float(spec.is_dyed),
        "emb_technique_count": float(spec.emb_techniques),
        "emb_level": float(spec.emb_level),
        "has_gift_box": float(spec.gift_box),
        "name_luxury": float(spec.name_luxury),
    }


def expected_columns(model) -> list[str] | None:
    cols = getattr(model, "feature_names_in_", None)
    if cols is None and hasattr(model, "steps") and model.steps:
        cols = getattr(model.steps[0][1], "feature_names_in_", None)
    return None if cols is None else [str(c) for c in cols]


def _find_with(obj, attr: str):
    """First nested estimator (inside pipelines / column transformers) that has `attr`."""
    if hasattr(obj, attr):
        return obj
    for _, sub_est in (getattr(obj, "steps", None) or []):
        r = _find_with(sub_est, attr)
        if r is not None:
            return r
    for t in (getattr(obj, "transformers_", None) or []):
        if not isinstance(t[1], str):
            r = _find_with(t[1], attr)
            if r is not None:
                return r
    return None


def category_map(model) -> dict:
    """{column: [categories seen in training]} read from the fitted one-hot encoder."""
    out: dict = {}

    def visit(est) -> None:
        if hasattr(est, "transformers_"):
            for _, trans, cols in est.transformers_:
                if isinstance(trans, str):
                    continue
                enc = _find_with(trans, "categories_")
                if enc is not None and not isinstance(cols, str):
                    for c, k in zip(list(cols), enc.categories_):
                        out[str(c)] = list(k)
        for _, s in (getattr(est, "steps", None) or []):
            visit(s)

    try:
        visit(model)
    except Exception:
        pass
    return out


def coerce_category(col: str, value, cats: list):
    """Training-time spelling of `value`, or None if the model never saw it."""
    if not cats:
        return value
    if value in cats:
        return value
    low = {str(c).strip().lower(): c for c in cats}
    return low.get(str(value).strip().lower())


def run_model(model, row: dict, method: str = "predict"):
    """Run predict / predict_proba / transform on a correctly built row.
    Returns (output, info); info lists anything that had to be guessed."""
    cols = expected_columns(model)
    if cols is None:
        raise ModelInputError(
            "This model stores no column names, so the app cannot build its input. "
            "Re-save it as a scikit-learn Pipeline fitted on a DataFrame."
        )
    cats, nd = category_map(model), numeric_defaults()
    data, defaulted, unknown = {}, [], []
    for c in cols:
        if c in row:
            v = row[c]
            if c in cats:
                cv = coerce_category(c, v, cats[c])
                if cv is None:
                    unknown.append(f"{c} = {v!r}")
                else:
                    v = cv
            data[c] = v
        else:
            data[c] = nd.get(c, 0.0)
            defaulted.append(c)
    out = getattr(model, method)(pd.DataFrame([data], columns=cols))
    return out, {"defaulted": defaulted, "unknown": unknown}


def show_input_notes(info: dict) -> None:
    if info.get("unknown"):
        st.warning("These values were not seen when the model was trained, so it treats them as 'unknown': "
                   + ", ".join(info["unknown"]))
    if info.get("defaulted"):
        st.warning("The model expects inputs this app does not collect; training defaults were used for: "
                   + ", ".join(info["defaulted"]))


def tier_ranges() -> dict | None:
    """PKR ranges behind the Low / Medium / High classes (terciles of log-price, from metadata)."""
    try:
        return {"low": math.exp(float(meta["q1"])), "high": math.exp(float(meta["q2"]))}
    except Exception:
        return None


def cluster_profiles() -> dict:
    """Readable description of every K-Means centre, derived from the saved pipeline."""
    try:
        pre = _find_with(clust, "get_feature_names_out")
        km = clust.steps[-1][1]
        scaler = _find_with(pre, "mean_")
        names = [str(n) for n in pre.get_feature_names_out()]
        num_names = [n[len("num__"):] for n in names if n.startswith("num__")]
        cat_cols = list(meta.get("categorical_cols", [])) if isinstance(meta, dict) else []
        profiles = {}
        for k, centre in enumerate(km.cluster_centers_):
            vals = dict(zip(num_names, centre[:len(num_names)] * scaler.scale_ + scaler.mean_))
            top = {}
            for g in cat_cols:
                pref = f"cat__{g}_"
                share = sorted(((n[len(pref):], centre[i]) for i, n in enumerate(names) if n.startswith(pref)),
                               key=lambda t: -t[1])
                top[g] = [(n, float(s)) for n, s in share[:2] if s >= 0.15]
            profiles[k] = {"num": {a: float(b) for a, b in vals.items()}, "top": top}
        return profiles
    except Exception:
        return {}


def cluster_title(num: dict) -> str:
    if num.get("emb_level", 0) >= 1.5:
        return "Heavily Embroidered / Premium"
    if num.get("shirt_length_m", 3) < 2.6:
        return "Short-Yardage Value Range"
    return "Core Everyday Range"


def cluster_description(p: dict) -> str:
    n = p["num"]
    parts = [f"average shirt {n.get('shirt_length_m', 0):.1f} m, trouser {n.get('trouser_length_m', 0):.1f} m",
             f"embroidery level {n.get('emb_level', 0):.1f} of 2 with {n.get('emb_technique_count', 0):.1f} techniques",
             f"{n.get('is_printed', 0) * 100:.0f}% printed"]
    for g, label in (("brand_name", "brands"), ("fabric_type_grp", "fabrics"), ("gender", "gender")):
        if p["top"].get(g):
            parts.append(f"{label}: " + ", ".join(f"{a} ({s * 100:.0f}%)" for a, s in p["top"][g]))
    return "; ".join(parts) + "."




# 7. HEADER & NAVIGATION


st.markdown('<h1 style="font-family: \'Playfair Display\', serif; text-align: center; color: #3E2619; font-size: 2.6rem; font-weight: 700;">Fair Price Estimator for Unstiched Pakistani Eastern Wear</h1>', unsafe_allow_html=True)

render('<p class="subtitle-text" style="text-align: center;">Advanced Fabric Estimation, Multi-Brand Comparison &amp; Market Entry Suite</p>')
render('<p class="subtitle-text" style="text-align: center;">A PROJECT BY ABM</p>')

st.sidebar.markdown("### Studio Menu")
app_mode = st.sidebar.selectbox(
    "Select Module",
    [
        "Multi-Brand Price Comparison",
        "Business / Market Entry Pricing",
        "Price Tier Classification",
        "Collection Clustering",
        "Model Performance & Overview",
        "Market Price Validation",
        "Model Diagnostics",
    ],
)
if error:
    st.warning(f"**Notice:** `{error}` (place model files in your `models/` directory).")



# MODULE 1: MULTI-BRAND PRICE COMPARISON

def module_comparison() -> None:
    st.subheader("Multi-Brand Competitive Price Comparison")
    st.markdown("See the estimated price of your exact suit at **every brand** side by side.")

    lengths_button("cmp_lengths")
    spec = spec_form("cmp")
    render_fabric_summary(spec)

    if st.button("Compare All Brands", key="cmp_run"):
        with st.spinner("Comparing brands…"):
            df, errs = predict_all_brands(spec)
        st.session_state["cmp_result"] = {"sig": spec.signature(), "df": df, "errs": errs}

    res = st.session_state.get("cmp_result")
    if not res:
        return
    if res["sig"] != spec.signature():
        st.info("Your selections changed — click **Compare All Brands** to refresh the prices.")
        return

    df, errs = res["df"], res["errs"]
    for e in errs:
        st.warning(f"Could not price {e}")
    if df.empty:
        st.error("No brand could be priced with these inputs.")
        return

    cheapest, priciest = df.iloc[0], df.iloc[-1]
    saving = priciest["Price"] - cheapest["Price"]
    saving_txt = (f"<small>Saves {pkr(saving)} ({saving / priciest['Price'] * 100:.0f}%) "
                  f"compared with {esc(priciest['Brand'])}.</small>") if len(df) > 1 and saving > 0 else ""
    render(f'<div class="recommendation-banner">Recommended: Purchase from <b>{esc(cheapest["Brand"])}</b> '
           f'for the best price — <b>{pkr(cheapest["Price"])}</b>.{saving_txt}</div>')

    st.markdown("### Brand Price Comparison")
    cards = ""
    for i, r in df.iterrows():
        best = i == 0
        diff = "Lowest price" if best else f"+{pkr(r['Price'] - cheapest['Price'])} (+{(r['Price'] / cheapest['Price'] - 1) * 100:.0f}%)"
        top = '<div class="brand-badge">⭐ BEST VALUE</div>' if best else f'<div class="brand-rank">#{i + 1}</div>'
        cards += (f'<div class="brand-card{" best" if best else ""}">{top}<div class="brand-name">{esc(r["Brand"])}</div>'
                  f'<div class="brand-price">{pkr(r["Price"])}</div>'
                  f'<div class="brand-sub">{pkr(r["PerMeter"])} per metre<br>{diff}</div></div>')
    render(f'<div class="brand-grid">{cards}</div>')
    if df["Adjusted"].any():
        st.caption(f"Printed + embroidered pieces are priced at least {int((COMBO_MIN_UPLIFT - 1) * 100)}% above "
                   "the printed-only or embroidered-only price for the same brand.")

    with st.expander("View as table"):
        table = pd.DataFrame({
            "Rank": range(1, len(df) + 1),
            "Brand": df["Brand"],
            "Estimated Price": df["Price"].map(pkr),
            "Price / Metre": df["PerMeter"].map(pkr),
            "vs Cheapest": [("—" if i == 0 else f"+{(p / cheapest['Price'] - 1) * 100:.0f}%") for i, p in enumerate(df["Price"])],
        })
        st.dataframe(table, hide_index=True)
    render_model_metric()



# MODULE 4: BUSINESS / MARKET ENTRY PRICING

def compute_tiers(prices: list[float]) -> dict:
    median = float(np.median(prices))
    tiers = {
        "budget": (0.80 * median, 0.92 * median),
        "mid": (0.92 * median, 1.08 * median),
        "premium": (1.08 * median, 1.30 * median),
    }
    return {k: (round_price(lo), round_price(hi)) for k, (lo, hi) in tiers.items()}


def module_business() -> None:
    st.subheader("Business & New Brand Market Entry Pricing")
    st.markdown(
        "Enter your planned garment and see how existing brands price the same spec, "
        "plus recommended **Budget, Mid-Tier and Premium** retail ranges for your new brand."
    )

    lengths_button("biz_lengths")
    spec = spec_form("biz", with_stock=False, force_season=None)
    cost = st.number_input(
        "Your production cost per suit (PKR) — optional, 0 to skip:",
        min_value=0.0, max_value=1_000_000.0, value=0.0, step=100.0, format="%.0f", key="biz_cost",
        help="Used to show your profit margin at each price tier.",
    )
    render_fabric_summary(spec)

    if st.button("Generate Market Pricing Strategy", key="biz_run"):
        with st.spinner("Benchmarking the market…"):
            df, errs = predict_all_brands(spec)
        st.session_state["biz_result"] = {"sig": spec.signature(), "df": df, "errs": errs}

    res = st.session_state.get("biz_result")
    if not res:
        return
    if res["sig"] != spec.signature():
        st.info("Your selections changed — click **Generate Market Pricing Strategy** to refresh.")
        return

    df, errs = res["df"], res["errs"]
    for e in errs:
        st.warning(f"Could not price {e}")
    if df.empty:
        st.error("No competitor could be priced with these inputs.")
        return

    prices = df["Price"].tolist()
    tiers = compute_tiers(prices)
    low, high = tiers["budget"][0], tiers["premium"][1]

    render(f'<div class="prediction-box"><div class="prediction-title">Recommended Market Entry Price Range</div>'
           f'<div class="prediction-value">{pkr(low)} — {pkr(high)}</div>'
           f'<div class="prediction-note">Competitors price this spec between {pkr(min(prices))} and {pkr(max(prices))} '
           f'(median {pkr(float(np.median(prices)))}).</div></div>')

    st.markdown("### Strategic Positioning Tiers")
    meta_tiers = [
        ("budget", "Budget / Mass-Market", "High volume, accessible pricing."),
        ("mid", "Mid-Tier Standard", "Balanced margin & market fit."),
        ("premium", "Premium / Designer", "High margin, luxury branding."),
    ]
    cards = ""
    for key, name, desc in meta_tiers:
        lo, hi = tiers[key]
        margin_html = ""
        if cost > 0:
            mid_price = (lo + hi) / 2
            margin = (mid_price - cost) / mid_price * 100
            cls = "fabric-ok" if margin >= 0 else "fabric-bad"
            label = f"Margin ≈ {margin:.0f}%" if margin >= 0 else "Below your cost"
            margin_html = f'<div class="tier-margin"><span class="{cls}">{label}</span></div>'
        cards += (f'<div class="tier-card{" mid" if key == "mid" else ""}"><div class="tier-name">{name}</div>'
                  f'<div class="tier-price">{pkr(lo)} – {pkr(hi)}</div><div class="tier-desc">{desc}</div>{margin_html}</div>')
    render(f'<div class="tier-grid">{cards}</div>')

    st.markdown("### Competitor Benchmark")
    bars = [(r["Brand"], r["Price"], False) for _, r in df.iterrows()]
    mid_avg = sum(tiers["mid"]) / 2
    bars.append(("Your Mid-Tier", mid_avg, True))
    peak = max(v for _, v, _ in bars) or 1.0
    bar_html = "".join(
        f'<div class="bar-row"><div class="bar-label">{esc(n)}</div>'
        f'<div class="bar-track"><div class="bar-fill{" you" if you else ""}" style="width:{max(v / peak * 100, 2):.1f}%"></div></div>'
        f'<div class="bar-val">{pkr(v)}</div></div>'
        for n, v, you in sorted(bars, key=lambda b: b[1])
    )
    render(bar_html)
    render_model_metric()



# MODULE 2: PRICE-TIER CLASSIFICATION

def _model_form(prefix: str):
    brand = st.selectbox("Brand:", AVAILABLE_BRANDS, key=f"{prefix}_brand")
    spec = normalize_spec(spec_form(prefix, with_stock=False))
    render_fabric_summary(spec)
    return brand, spec


def module_classification() -> None:
    st.subheader("Price-Tier Classification")
    tr = tier_ranges()
    note = (f" **Low** is under {pkr(tr['low'])}, **Medium** is {pkr(tr['low'])} – {pkr(tr['high'])}, "
            f"**High** is above {pkr(tr['high'])}.") if tr else ""
    st.markdown("The saved classifier sorts a suit into a **Low / Medium / High** price tier." + note)
    brand, spec = _model_form("clf")

    if st.button("Classify Price Tier", key="clf_run"):
        if clf is None or error:
            st.info("Classification model not active. Verify model path.")
            return
        try:
            row = full_feature_row(brand, spec)
            pred, info = run_model(clf, row, "predict")
            probs = None
            if hasattr(clf, "predict_proba"):
                p, _ = run_model(clf, row, "predict_proba")
                probs = sorted(zip(clf.classes_, p[0]), key=lambda t: -t[1])
            st.session_state["clf_result"] = {
                "sig": (brand, spec.signature()), "label": str(pred[0]),
                "probs": [(str(c), float(v)) for c, v in probs] if probs else None, "info": info,
            }
        except Exception as e:
            st.session_state["clf_result"] = None
            st.error(f"Classification Error: {e}")
            return

    res = st.session_state.get("clf_result")
    if not res:
        return
    if res["sig"] != (brand, spec.signature()):
        st.info("Your selections changed — click **Classify Price Tier** to refresh.")
        return
    st.success(f"**Predicted Price Tier:** {res['label']}")
    if res["probs"]:
        st.caption("Model confidence: " + " · ".join(f"{c}: {p * 100:.0f}%" for c, p in res["probs"]))
    if brand == "Maria B":
        st.caption("Note: Maria B's training rows mix many very cheap single-piece listings in with full suits, "
                   "so its tier predictions are less reliable than other brands'.")
    show_input_notes(res["info"])


# MODULE 3: COLLECTION CLUSTERING

def module_clustering() -> None:
    st.subheader("Collection Segment Clustering")
    st.markdown("Assigns your suit to one of the market segments the K-Means model found in the dataset.")
    brand, spec = _model_form("clu")

    if st.button("Assign Cluster", key="clu_run"):
        if clust is None or error:
            st.info("Clustering model awaiting valid `.pkl` connection.")
            return
        try:
            row = full_feature_row(brand, spec)
            label, info = run_model(clust, row, "predict")
            d, _ = run_model(clust, row, "transform")
            st.session_state["clu_result"] = {
                "sig": (brand, spec.signature()), "label": int(label[0]),
                "dists": [float(x) for x in np.ravel(d)], "info": info,
            }
        except Exception as e:
            st.session_state["clu_result"] = None
            st.error(f"Clustering Error: {e}")
            return

    res = st.session_state.get("clu_result")
    if not res:
        return
    if res["sig"] != (brand, spec.signature()):
        st.info("Your selections changed — click **Assign Cluster** to refresh.")
        return
    profiles = cluster_profiles()
    k = res["label"]
    title = f" — {cluster_title(profiles[k]['num'])}" if k in profiles else ""
    st.success(f"**Assigned Cluster Group:** {k}{title}")
    order = np.argsort(res["dists"])
    st.caption("Distance to cluster centres (smaller = closer): " + " · ".join(
        f"Cluster {int(i)}: {res['dists'][i]:.2f}" for i in order))
    if profiles:
        with st.expander("What do the clusters mean?"):
            for i, p in profiles.items():
                st.markdown(f"**Cluster {i} — {cluster_title(p['num'])}**{'  ← yours' if i == k else ''}  \n"
                            f"{cluster_description(p)}")
            st.caption("Descriptions are computed from the saved model's cluster centres.")
    show_input_notes(res["info"])



# MODULE 5: MODEL PERFORMANCE

def module_overview() -> None:
    st.subheader("Model Accuracy & Dataset Features")
    st.write(
        "All three saved models are pipelines trained on the same 14 columns: `brand_name`, `gender`, "
        "`fabric_type_grp`, `season_clean`, `pieces_known`, `shirt_length_m`, `trouser_length_m`, "
        "`dupatta_length_m`, `is_printed`, `is_dyed`, `emb_technique_count`, `emb_level`, `has_gift_box`, "
        "`name_luxury`."
    )
    if meta and not error:
        st.write("**Metadata & Evaluation Metrics:**")
        try:
            st.json(json.loads(json.dumps(meta, default=str)))
        except Exception:
            st.write(meta)
    else:
        st.info("Detailed metrics will display here once `metadata.pkl` is loaded.")



# MODULE 6: MARKET PRICE VALIDATION

def _spec_for(fabric: str, pieces: int, printed: int, emb: int, lux: int, brand: str) -> Spec:
    comps = active_components(0, pieces, SUB_SHIRT_TROUSER if pieces == 2 else "")
    std = {"shirt": 3.0, "trouser": 2.5, "dupatta": 2.5}
    for b, g, s, t, d in BRAND_STANDARD_LENGTHS:
        if b == brand and g == "Women" and s is not None:
            std = {"shirt": s, "trouser": t, "dupatta": d}
    lengths = {c: (std[c] if c in comps else 0.0) for c in ("shirt", "trouser", "dupatta")}
    # embroidery coding mirrors the training data: printed+embroidered is usually light, embroidery-only heavy
    emb_level = (1 if printed else 2) if emb else 0
    emb_tech = (1 if printed else 2) if emb else 0
    dyed = 0 if printed else 1   # an unprinted, solid-colour suit is a dyed fabric in the training data
    return Spec(0, fabric, "All Season", pieces, SUB_SHIRT_TROUSER if pieces == 2 else "",
                lengths, printed, dyed, emb, lux, emb_level=emb_level, emb_techniques=emb_tech)


def module_validation() -> None:
    st.subheader("Market Price Validation")
    st.markdown(
        f"Predictions compared with real shelf prices read from the brand websites on **{MARKET_SNAPSHOT_DATE}** "
        "(women's unstitched, non-sale prices). **Raw model** is what your regression model says on its own; "
        "**Calibrated** is what the app now shows."
    )
    rows = []
    for brand, fabric, pcs, pr, em, lux, obs, note in OBSERVED_PRICES:
        spec = _spec_for(fabric, pcs, pr, em, lux, brand)
        try:
            raw = raw_model_price(brand, spec)
        except Exception:
            raw = None
        cal = calibrate(raw, market_anchor(brand, spec))
        rows.append({
            "Brand": brand, "Item": note, "Observed": obs,
            "Raw model": raw, "Raw error %": None if raw is None else (raw / obs - 1) * 100,
            "Calibrated": cal, "Calibrated error %": (cal / obs - 1) * 100,
        })
    df = pd.DataFrame(rows)
    if df["Raw model"].notna().any():
        c1, c2 = st.columns(2)
        c1.metric("Raw model — mean abs. error", f"{df['Raw error %'].abs().mean():.0f}%")
        c2.metric("Calibrated — mean abs. error", f"{df['Calibrated error %'].abs().mean():.0f}%")
    else:
        st.info("Model files not loaded, so only the market-calibrated estimate is shown.")
        st.metric("Calibrated — mean abs. error", f"{df['Calibrated error %'].abs().mean():.0f}%")
    show = df.copy()
    for col in ("Observed", "Raw model", "Calibrated"):
        show[col] = show[col].map(lambda v: "—" if pd.isna(v) else pkr(v))
    for col in ("Raw error %", "Calibrated error %"):
        show[col] = show[col].map(lambda v: "—" if pd.isna(v) else f"{v:+.0f}%")
    st.dataframe(show, hide_index=True)
    st.caption("Men's range and Ready-to-Wear (stitched) prices are not calibrated yet; the app passes the raw model "
               "output through for men.")


# MODULE 7: MODEL DIAGNOSTICS

def _describe_model(name: str, m) -> None:
    with st.expander(name, expanded=False):
        if m is None:
            st.info("Not loaded.")
            return
        st.write(f"**Type:** `{type(m).__name__}`")
        if hasattr(m, "steps"):
            st.write("**Steps:** " + " → ".join(f"`{n}` ({type(s).__name__})" for n, s in m.steps))
        cols = expected_columns(m)
        if cols is None:
            st.error("No column names stored in this model.")
            return
        sample = full_feature_row("Limelight", _spec_for("Lawn", 3, 1, 0, 0, "Limelight"))
        missing = [c for c in cols if c not in sample]
        if missing:
            st.error("Columns the app cannot supply: " + ", ".join(missing))
        else:
            st.success(f"All {len(cols)} expected columns are supplied by the app.")
        st.code(", ".join(cols))
        cats = category_map(m)
        if cats:
            st.write("**Categories seen in training:**")
            st.json({k: [str(x) for x in v] for k, v in cats.items()})


def module_diagnostics() -> None:
    st.subheader("Model Diagnostics")
    st.markdown("Shows exactly what each saved model expects and checks that the app supplies it.")
    if error:
        st.error(error)
        return
    _describe_model("Regression model", reg)
    _describe_model("Classification model", clf)
    _describe_model("Clustering model", clust)

    if isinstance(meta, dict) and meta.get("feature_cols"):
        same = all(expected_columns(m) == list(meta["feature_cols"]) for m in (reg, clf, clust) if m is not None)
        (st.success if same else st.error)(
            "All three models use the column list stored in metadata.pkl." if same
            else "The models and metadata.pkl disagree about the input columns — they were not saved together.")

    st.markdown("### Prediction self-test")
    samples = []
    for brand in AVAILABLE_BRANDS:
        for fabric, pcs, pr, em, lux in [("Lawn", 1, 1, 0, 0), ("Lawn", 3, 1, 1, 0), ("Chiffon", 3, 0, 1, 0),
                                         ("Velvet", 3, 0, 1, 1), ("Khaddar", 2, 1, 0, 0)]:
            samples.append((brand, _spec_for(fabric, pcs, pr, em, lux, brand)))
    st.caption(f"{len(samples)} different women's suits are pushed through each model.")
    for name, model in (("Classification", clf), ("Clustering", clust)):
        if model is None:
            continue
        labels, problems = [], []
        try:
            for brand, sp in samples:
                out, info = run_model(model, full_feature_row(brand, sp), "predict")
                labels.append(str(out[0]))
                problems = info["defaulted"] + info["unknown"] or problems
        except Exception as e:
            st.error(f"{name}: {e}")
            continue
        counts = Counter(labels)
        st.write(f"**{name} outputs:** " + ", ".join(f"{k} × {v}" for k, v in sorted(counts.items())))
        if len(counts) == 1:
            st.error(f"{name} returned the SAME label for every sample — its inputs are not reaching it correctly.")
        if problems:
            st.warning(f"{name}: guessed or unseen values: {', '.join(problems)}")


# ============================================================
# 8. ROUTER
# ============================================================
{
    "Multi-Brand Price Comparison": module_comparison,
    "Business / Market Entry Pricing": module_business,
    "Price Tier Classification": module_classification,
    "Collection Clustering": module_clustering,
    "Model Performance & Overview": module_overview,
    "Market Price Validation": module_validation,
    "Model Diagnostics": module_diagnostics,
}[app_mode]()