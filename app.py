import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from prophet import Prophet
from datetime import datetime, timedelta
import base64
from pathlib import Path

# =========================================================
# STRAVUE — SMART INVENTORY WEB APP
# Navy × Yellow Interactive UI (Full Dark Mode)
# =========================================================

# --- Fallback Logo Loading ---
try:
    logo_path = Path(__file__).with_name("a.png")
    logo_data = base64.b64encode(logo_path.read_bytes()).decode("ascii")
    logo_src = f"data:image/png;base64,{logo_data}"
except FileNotFoundError:
    # Fallback kosong jika gambar tidak ditemukan agar aplikasi tidak error
    logo_src = ""

st.set_page_config(
    page_title="STRAVUE | Intelijen Keputusan Bisnis",
    page_icon=str(logo_path) if logo_src else "📦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- Markdown Renderer Override ---
_streamlit_markdown = st.markdown
def render_markdown(body="", *args, **kwargs):
    if isinstance(body, str):
        body = "\n".join(line.lstrip() for line in body.splitlines())
    return _streamlit_markdown(body, *args, **kwargs)
st.markdown = render_markdown

# =========================================================
# 1. CUSTOM CSS (MODIFIED FOR TRUE DARK MODE)
# =========================================================
st.markdown("""
<style>
/* ROOT VARIABLES - FULL DARK MODE */
:root {
    --navy: #0B1F3A;
    --navy-2: #122B4D;
    --navy-3: #1B3A61;
    --yellow: #F4C542;
    --yellow-dark: #DFAF24;
    --text-main: #F4F7FA;
    --muted: #94A3B8;
    --border: #1E406D;
    --bg: #081D36;
}

/* GLOBAL */
*, *::before, *::after { box-sizing: border-box; }
.stApp {
    background: radial-gradient(circle at top right, rgba(244,197,66,.08), transparent 28%), var(--bg) !important;
}
html, body {
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background: var(--bg) !important;
}
.block-container {
    max-width: 1200px !important; /* Membatasi lebar agar tidak melar di layar besar */
    margin: 0 auto !important;    /* Memaksa kontainer berada tepat di tengah */
    padding: 1.1rem clamp(0.75rem, 3vw, 2.5rem) 3rem;
    position: relative;
    z-index: 0;
}
/* Menghapus Background Putih sesuai permintaan */
.block-container::before {
    content: "";
    position: absolute;
    z-index: -1;
    top: 250px;
    right: 0;
    bottom: 0;
    left: 0;
    background: var(--navy); 
    border-radius: 22px 22px 0 0;
    border: 1px solid var(--border);
}

/* HIDE SIDEBAR & HEADER NATIVE */
#MainMenu, footer, header { visibility: hidden; }
[data-testid="collapsedControl"], [data-testid="stSidebar"] { display: none !important; }

/* TEXT & TYPOGRAPHY */
.stMarkdown p, .stText p, label, h1, h2, h3, h4, h5, h6, li {
    color: var(--text-main) !important;
}
hr { border-color: var(--border) !important; }

/* =====================================================
   HORIZONTAL NAVIGATION OVERRIDE (GRID LAYOUT)
===================================================== */
/* 1. Menjebol batasan lebar dari parent container Streamlit & Sticky Nav */
div[data-testid="stRadio"] {
    width: 100% !important;
    max-width: 100% !important;
    position: sticky !important;
    top: 0 !important;
    padding-top: 15px !important;
    padding-bottom: 15px !important;
    background-color: var(--bg) !important;
    z-index: 9990 !important;
}

div[data-testid="stRadio"] > div {
    width: 100% !important;
    max-width: 100% !important;
}

/* 2. Menggunakan CSS Grid untuk navbarnya */
div[role="radiogroup"] {
    background: var(--navy-2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 14px;
    padding: 6px !important;
    box-shadow: 0 8px 20px rgba(0,0,0,.20);
    
    /* Grid dengan 6 kolom seimbang (karena ada 6 menu) */
    display: grid !important;
    grid-template-columns: repeat(6, 1fr) !important;
    grid-auto-flow: row !important;
    gap: 6px !important;
    
    width: 100% !important;
    max-width: 100% !important;
}

/* 3. Menata tombol di dalam Grid */
div[role="radiogroup"] > label {
    display: flex !important;
    justify-content: center !important;
    align-items: center !important;
    padding: 11px 5px !important; /* Padding disesuaikan agar teks muat */
    border-radius: 10px !important;
    margin: 0 !important;
    min-height: 42px;
    width: auto !important;
    background: transparent !important;
    border: 1px solid transparent !important;
    
    /* Memaksa teks satu baris */
    white-space: nowrap !important; 
}

/* Menyembunyikan bulat-bulat radio aslinya */
div[role="radiogroup"] > label > div:first-child { 
    display: none !important; 
}

/* Efek Hover dan Aktif */
div[role="radiogroup"] > label:hover { 
    background: rgba(244,197,66,.10) !important;
    border-color: rgba(244,197,66,.45) !important;
}

div[role="radiogroup"] > label[data-checked="true"],
div[role="radiogroup"] > label[aria-checked="true"],
div[role="radiogroup"] > label:has(input:checked) {
    background: rgba(244,197,66,.20) !important;
    border-color: var(--yellow) !important;
    box-shadow: 0 5px 13px rgba(244,197,66,.18);
}

div[role="radiogroup"] > label[data-checked="true"] p,
div[role="radiogroup"] > label[aria-checked="true"] p,
div[role="radiogroup"] > label:has(input:checked) p {
    color: var(--yellow) !important;
    font-weight: 850 !important;
}

/* Mengatur ukuran teks navigasi */
div[role="radiogroup"] > label p {
    font-size: 0.95rem !important;
}

[data-testid="stPopover"] { display: none !important; }

/* METRICS (STREAMLIT NATIVE KPI CARDS) */
[data-testid="stMetric"] {
    background: var(--navy-2);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 18px 20px;
    min-height: 120px;
    border-top: 4px solid var(--yellow);
    box-shadow: 0 8px 24px rgba(0,0,0,.2);
    transition: transform .2s ease;
}
[data-testid="stMetric"]:hover { transform: translateY(-4px); }
[data-testid="stMetricLabel"] p { color: var(--muted) !important; font-size: 0.85rem !important; text-transform: uppercase; font-weight: 700; }
[data-testid="stMetricValue"] { color: var(--yellow) !important; font-size: 1.8rem !important; font-weight: 900 !important; }


/* INPUTS & CONTROLS */
[data-baseweb="select"] > div, [data-testid="stNumberInput"] > div > div > div, [data-testid="stTextInput"] > div > div {
    background: var(--navy-3) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text-main) !important;
}
[data-baseweb="select"] span, [data-testid="stNumberInput"] input, [data-testid="stTextInput"] input {
    color: var(--text-main) !important;
    -webkit-text-fill-color: var(--text-main) !important;
}
div[data-baseweb="popover"]:has([role="option"]),
div[data-baseweb="popover"]:has([role="option"]) [data-baseweb="menu"],
div[data-baseweb="popover"]:has([role="option"]) [role="listbox"] {
    background: rgba(255, 220, 92, 0.98) !important;
    background-color: rgba(255, 220, 92, 0.98) !important;
    border-color: rgba(244, 197, 66, 0.95) !important;
}
div[data-baseweb="popover"]:has([role="option"]) [role="listbox"] > *,
div[data-baseweb="popover"]:has([role="option"]) [data-baseweb="menu"] > * {
    background: rgba(255, 220, 92, 0.98) !important;
    background-color: rgba(255, 220, 92, 0.98) !important;
}
div[data-baseweb="popover"] [role="option"] {
    background: rgba(255, 220, 92, 0.98) !important;
    background-color: rgba(255, 220, 92, 0.98) !important;
    color: var(--navy) !important;
    -webkit-text-fill-color: var(--navy) !important;
}
div[data-baseweb="popover"] [role="option"]:hover,
div[data-baseweb="popover"] [role="option"][aria-selected="true"] {
    background: rgba(11, 31, 58, 0.82) !important;
    background-color: rgba(11, 31, 58, 0.82) !important;
    color: var(--yellow) !important;
    -webkit-text-fill-color: var(--yellow) !important;
}

/* ALERTS & CONTAINERS */
div[data-testid="stAlert"] {
    background: var(--navy-2) !important;
    border: 1px solid var(--border) !important;
    border-left: 5px solid var(--yellow) !important;
    color: var(--text-main) !important;
    border-radius: 12px;
}
[data-testid="stExpander"] {
    background: var(--navy-2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px;
}
[data-testid="stDataFrame"] { border: 1px solid var(--border); border-radius: 12px; }
[data-testid="stPlotlyChart"] { width: 100% !important; overflow: hidden !important; }
.js-plotly-plot { max-width: 100% !important; }

/* BUTTONS */
.stButton > button {
    background: var(--yellow) !important;
    color: var(--navy) !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 850 !important;
}
.stButton > button:hover { background: var(--yellow-dark) !important; transform: translateY(-2px); }

/* INTERACTIVE METHOD CARDS */
.method-card {
    background: linear-gradient(180deg, rgba(18,43,77,.9), rgba(11,31,58,.98));
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 18px 16px 16px;
    min-height: 180px;
    box-shadow: 0 10px 24px rgba(0,0,0,.20);
    transition: transform .2s ease, box-shadow .2s ease, border-color .2s ease;
    cursor: pointer;
}
div[data-testid="stHorizontalBlock"]:has(.method-card) {
    margin-bottom: 0 !important;
}
div[data-testid="stHorizontalBlock"]:has(.method-card) > div[data-testid="column"] {
    padding-bottom: 0 !important;
}
.pipeline-gap {
    height: 14px;
    width: 100%;
}
.pipeline-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 14px;
    width: 100%;
}
.pipeline-grid .pipeline-gap {
    display: none;
}
.method-card:hover {
    transform: translateY(-5px);
    box-shadow: 0 16px 28px rgba(244,197,66,.12);
    border-color: rgba(244,197,66,.75);
}
.method-step-number {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 36px;
    height: 36px;
    border-radius: 50%;
    background: var(--yellow);
    color: var(--navy);
    font-weight: 900;
    font-size: 1rem;
    margin-bottom: 14px;
}
.method-card h4 {
    margin: 0 0 8px !important;
    color: var(--text-main) !important;
    font-size: 1.02rem !important;
    line-height: 1.3 !important;
}
.method-card .meta {
    display: block;
    color: var(--yellow) !important;
    font-size: 0.8rem;
    font-weight: 700;
    margin-bottom: 10px;
}
.method-card p {
    color: var(--muted) !important;
    font-size: 0.88rem !important;
    line-height: 1.5 !important;
    margin: 0 !important;
}

/* =====================================================
   SLIDER (PERBAIKAN DESAIN)
===================================================== */
/* Slider input parameter */
[data-testid="stSlider"] [data-baseweb="slider"] > div { 
    background: transparent !important;
}

/* Track slider input */
[data-testid="stSlider"] [data-baseweb="slider"] [data-testid="stTickBar"] {
    background: var(--navy-3) !important;
}

/* Thumb slider input */
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
    background: var(--yellow) !important;
    border: 2px solid var(--navy) !important;
    box-shadow: 0 0 10px rgba(244,197,66,.4);
}

/* Warna teks angka pada slider */
[data-testid="stSlider"] div[data-testid="stTickBar"] > div,
[data-testid="stSlider"] [role="slider"] > div {
    color: var(--text-main) !important;
    font-weight: 600;
}
/* HERO / HEADER CUSTOM */
.top-header {
    background: transparent;
    padding: 20px 0 25px;
    display: flex;
    align-items: center;
    gap: 15px;
}
.logo-image {
    display: block;
    width: 86px;
    height: 86px;
    object-fit: contain;
    flex: 0 0 auto;
}
.brand { color: #FFFFFF !important; font-size: 2rem; font-weight: 900; margin: 0; letter-spacing: 1px; }
.brand-sub { color: var(--yellow) !important; font-size: 1rem; margin-top: 4px; font-weight: 600; }

/* =====================================================
   RESPONSIVE DESIGN (MOBILE & TABLET ADAPTATION)
===================================================== */
@media screen and (max-width: 850px) {
    .pipeline-grid {
        grid-template-columns: minmax(0, 1fr);
        gap: 14px;
    }

    /* Kartu pipeline ditumpuk dari kiri ke kanan lalu dari atas ke bawah */
    div[data-testid="stHorizontalBlock"]:has(.method-card) {
        flex-direction: column !important;
        gap: 0 !important;
    }
    div[data-testid="stHorizontalBlock"]:has(.method-card) > div[data-testid="column"] {
        width: 100% !important;
        flex: 1 1 100% !important;
        padding-bottom: 0 !important;
        border-bottom: 14px solid var(--bg) !important;
        box-sizing: border-box !important;
    }
    div[data-testid="stHorizontalBlock"]:has(.method-card) .method-card {
        display: block !important;
        margin-bottom: 0 !important;
    }
    div[data-testid="stHorizontalBlock"]:has(.method-card) .pipeline-gap {
        height: 0 !important;
    }

    /* Grafik dapat digeser agar label dan data tidak terpotong di layar kecil */
    [data-testid="stPlotlyChart"] {
        width: 100% !important;
        max-width: 100% !important;
        overflow-x: auto !important;
        overflow-y: hidden !important;
        -webkit-overflow-scrolling: touch;
        scrollbar-color: rgba(244,197,66,.85) var(--navy-3);
        scrollbar-width: thin;
    }
    [data-testid="stPlotlyChart"]::-webkit-scrollbar {
        height: 9px;
    }
    [data-testid="stPlotlyChart"]::-webkit-scrollbar-track {
        background: var(--navy-3);
        border-radius: 999px;
    }
    [data-testid="stPlotlyChart"]::-webkit-scrollbar-thumb {
        background: rgba(244,197,66,.85);
        border: 2px solid var(--navy-3);
        border-radius: 999px;
    }
    [data-testid="stPlotlyChart"] .js-plotly-plot,
    [data-testid="stPlotlyChart"] .plot-container,
    [data-testid="stPlotlyChart"] .svg-container {
        min-width: 760px !important;
        width: 760px !important;
        max-width: none !important;
    }

    /* Perbaikan Garis Pembatas (agar tidak nabrak) */
    .block-container::before {
        display: none;
    }

    /* Menempatkan logo di samping tulisan pada layar kecil */
    .top-header {
        flex-direction: row;
        text-align: left;
        gap: 10px;
        padding: 2cm 0 15px !important;
    }
    .top-header .logo-image {
        display: block !important;
        width: 72px !important;
        height: 72px !important;
        margin-right: 0 !important;
        margin-bottom: 0;
    }
    .brand { font-size: 1.8rem !important; }

    .block-container {
        padding: 0.75rem 1rem 2rem;
    }
    
    /* PERBAIKAN NAVBAR MOBILE (Memaksa Full Width) */
    div[data-testid="stRadio"] {
        display: none !important;
    }
    div[data-testid="stRadio"] > div {
        width: 100% !important;
        display: block !important;
    }
    div[role="radiogroup"] {
        display: flex !important;
        flex-direction: row !important;
        flex-wrap: nowrap !important;
        overflow-x: auto !important;
        overflow-y: hidden !important;
        justify-content: flex-start !important;
        flex-direction: row !important;
        gap: 6px !important;
        width: 100% !important; 
        max-width: 100% !important;
        padding: 8px !important;
        box-sizing: border-box !important;
        scrollbar-width: none;
    }

    [data-testid="stPopover"] {
        display: flex !important;
        justify-content: flex-end !important;
        margin: -54px 0 8px auto !important;
        position: sticky !important;
        top: 15px !important;
        z-index: 9990 !important;
    }

    div[data-baseweb="popover"] {
        display: block !important;
        background: var(--navy) !important;
    }

    div[data-baseweb="popover"] > div,
    div[data-baseweb="popover"] [role="dialog"],
    div[data-baseweb="popover"] [data-testid="stPopoverBody"] {
        background: var(--navy) !important;
    }

    [data-testid="stPopover"] > button {
        min-width: 44px !important;
        min-height: 40px !important;
        padding: 6px 10px !important;
        background: var(--navy-2) !important;
        border: 1px solid var(--yellow) !important;
        color: var(--yellow) !important;
        border-radius: 8px !important;
        font-size: 1.25rem !important;
    }

    [data-testid="stPopover"] div[data-testid="stRadio"] {
        display: block !important;
        width: 100% !important;
    }

    [data-testid="stPopover"] div[role="radiogroup"] {
        display: flex !important;
        flex-direction: column !important;
        flex-wrap: nowrap !important;
        overflow: visible !important;
        gap: 4px !important;
        padding: 0 !important;
        width: 100% !important;
        border: 0 !important;
        box-shadow: none !important;
    }

    [data-testid="stPopover"] div[role="radiogroup"] label {
        flex: 0 0 auto !important;
        width: 100% !important;
        min-height: 34px !important;
        padding: 7px 9px !important;
        white-space: nowrap !important;
    }

    [data-testid="stPopover"] .stButton {
        width: 100% !important;
    }

    [data-testid="stPopover"] .stButton > button {
        width: 100% !important;
        min-height: 36px !important;
        padding: 7px 9px !important;
        background: rgba(244,197,66,.12) !important;
        border: 1px solid rgba(244,197,66,.25) !important;
        border-radius: 7px !important;
        color: var(--yellow) !important;
        text-align: left !important;
        font-size: 0.78rem !important;
        font-weight: 600 !important;
    }

    [data-testid="stPopover"] .stButton > button:hover {
        background: rgba(244,197,66,.16) !important;
        color: var(--yellow) !important;
        transform: none !important;
    }


    div[data-baseweb="popover"] button {
        display: block !important;
        width: 100% !important;
        min-width: 100% !important;
        box-sizing: border-box !important;
        text-align: left !important;
    }

    div[data-baseweb="popover"] [data-testid="stVerticalBlock"] {
        width: 100% !important;
        max-width: 100% !important;
    }

    /* Kalender responsif: jangan warisi lebar penuh dari menu mobile */
    div[data-baseweb="popover"]:has([role="grid"]) {
        width: min(350px, calc(100vw - 24px)) !important;
        max-width: calc(100vw - 24px) !important;
        min-width: 0 !important;
        overflow: hidden !important;
    }
    div[data-baseweb="popover"]:has([role="grid"]) > div,
    div[data-baseweb="popover"]:has([role="grid"]) [role="dialog"],
    div[data-baseweb="popover"]:has([role="grid"]) [data-baseweb="calendar"],
    div[data-baseweb="popover"]:has([role="grid"]) [role="grid"] {
        width: 100% !important;
        max-width: 100% !important;
        min-width: 0 !important;
        box-sizing: border-box !important;
    }
    div[data-baseweb="popover"]:has([role="grid"]) [role="gridcell"] button {
        width: 32px !important;
        height: 32px !important;
        min-width: 32px !important;
        max-width: 32px !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        padding-left: 0 !important;
        padding-right: 0 !important;
        box-sizing: border-box !important;
    }
    div[data-baseweb="popover"]:has([role="grid"]) [data-baseweb="calendar"] button {
        width: auto !important;
        min-width: 32px !important;
        max-width: 100% !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        white-space: nowrap !important;
        box-sizing: border-box !important;
    }
    div[data-baseweb="popover"]:has([role="grid"]) [data-baseweb="calendar"] > div:first-child {
        display: flex !important;
        align-items: center !important;
        justify-content: space-between !important;
        gap: 4px !important;
        width: 100% !important;
        min-width: 0 !important;
        padding: 8px !important;
        box-sizing: border-box !important;
    }
    div[role="radiogroup"]::-webkit-scrollbar { display: none; }
    
    /* Menyesuaikan ukuran kotak menu agar lebih ringkas */
    div[role="radiogroup"] label {
        flex: 0 0 132px !important;
        width: 132px !important;
        min-height: 40px !important;
        padding: 5px !important;
        width: auto !important;
        white-space: nowrap !important;
    }
    div[role="radiogroup"] label p {
        font-size: 0.72rem !important;
        white-space: nowrap !important;
        line-height: 1.1 !important;
    }
}

@media screen and (max-width: 500px) {
    /* Khusus layar HP yang sangat sempit */

    div[role="radiogroup"] {
        display: flex !important;
        flex-direction: row !important;
        flex-wrap: nowrap !important;
        overflow-x: auto !important;
        overflow-y: hidden !important;
        justify-content: flex-start !important;
        gap: 5px !important;
        padding: 6px !important;
        scrollbar-width: none;
    }

    div[role="radiogroup"]::-webkit-scrollbar {
        display: none;
    }

    .block-container {
        padding-left: 0.75rem;
        padding-right: 0.75rem;
    }

    [data-testid="stPopover"] {
        margin-top: -48px !important;
        position: sticky !important;
        top: 15px !important;
        z-index: 9990 !important;
    }

    .brand { font-size: 1.5rem !important; }
    .brand-sub { font-size: 0.85rem !important; }

    .top-header .logo-image {
        width: 58px !important;
        height: 58px !important;
    }

    h1 { font-size: 1.45rem !important; line-height: 1.2 !important; }
    h2 { font-size: 1.25rem !important; line-height: 1.25 !important; }
    h3 { font-size: 1.05rem !important; line-height: 1.3 !important; }
    h4 { font-size: 0.95rem !important; }

    .stMarkdown p, .stText p, label, li {
        font-size: 0.78rem !important;
        line-height: 1.4 !important;
    }

    div[role="radiogroup"] > label {
        flex: 0 0 132px !important;
        min-height: 42px !important;
        padding: 5px 7px !important;
        white-space: nowrap !important;
    }

    div[role="radiogroup"] > label p {
        font-size: 0.7rem !important;
        line-height: 1.15 !important;
        white-space: nowrap !important;
    }

    [data-testid="stMetric"] {
        min-height: 88px;
        padding: 10px 12px;
    }

    [data-testid="stMetricLabel"] p {
        font-size: 0.68rem !important;
    }

    [data-testid="stMetricValue"] {
        font-size: 1.15rem !important;
    }
}

@media screen and (min-width: 851px) {
    [data-testid="stPopover"] {
        display: none !important;
    }
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# DATA INITIALIZATION (Logika tidak diubah)
# =========================================================
@st.cache_data
def load_data():
    df = pd.read_csv('stravue_cleaned_data.csv')
    df['tanggal'] = pd.to_datetime(df['tanggal'])
    return df

try:
    df = load_data()
except FileNotFoundError:
    st.error("File 'stravue_cleaned_data.csv' tidak ditemukan. Pastikan Anda telah menjalankan script pembersihan data di Colab.")
    st.stop()

@st.cache_data
def generate_inventory_status(df):
    recent_data = df[df['tanggal'] >= (df['tanggal'].max() - pd.Timedelta(days=30))]
    inv_df = recent_data.groupby(['kategori_produk', 'nama_item']).agg(
        avg_daily_demand=('jumlah_terjual', lambda x: x.sum() / 30),
        unit_cost=('hpp_satuan', 'mean'),
        unit_price=('harga_satuan', 'mean')
    ).reset_index()
    
    np.random.seed(42)
    inv_df['current_stock'] = (inv_df['avg_daily_demand'] * np.random.uniform(10, 40, len(inv_df))).astype(int)
    inv_df['days_of_supply'] = (inv_df['current_stock'] / inv_df['avg_daily_demand'].replace(0, 1)).astype(int)
    return inv_df

inventory_df = generate_inventory_status(df)

# =========================================================
# HEADER & NAVIGATION UI
# =========================================================
# Custom Top Header rendering
if logo_src:
    st.markdown(f"""
    <div class="top-header">
        <img class="logo-image" src="{logo_src}" alt="Logo STRAVUE">
        <div>
            <h1 class="brand">STRAVUE</h1>
            <div class="brand-sub">Sistem Intelijen Keputusan Bisnis</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
    <div class="top-header">
        <div>
            <h1 class="brand">📦 STRAVUE</h1>
            <div class="brand-sub">Sistem Intelijen Keputusan Bisnis</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

nav_options = [
    "Ringkasan Eksekutif",
    "Eksplorasi Bisnis",
    "Laboratorium Prediksi",
    "Simulasi Skenario",
    "Pusat Keputusan",
    "Metodologi Sistem"
]

if "selected_page" not in st.session_state:
    st.session_state.selected_page = nav_options[0]

def select_desktop_page():
    st.session_state.selected_page = st.session_state.nav_desktop

def select_mobile_page(page_name):
    st.session_state.selected_page = page_name

st.radio(
    "Navigasi",
    nav_options,
    index=nav_options.index(st.session_state.selected_page),
    horizontal=True,
    label_visibility="collapsed",
    key="nav_desktop",
    on_change=select_desktop_page,
)

with st.popover("☰"):
    for option in nav_options:
        st.button(
            option,
            key=f"mobile_nav_{option}",
            on_click=select_mobile_page,
            args=(option,),
        )

page = st.session_state.selected_page

st.markdown("<br>", unsafe_allow_html=True)

# Helper config untuk grafik Plotly (Dark Mode Adaption)
plotly_dark_layout = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#F4F7FA")
)


def format_rupiah_id(value):
    """Format angka ke format rupiah Indonesia, misal 20197000 -> 20.197.000"""
    if pd.isna(value):
        return "-"
    value = float(value)
    sign = "-" if value < 0 else ""
    return f"{sign}{abs(int(value)):,.0f}".replace(",", ".")

# =========================================================
# 1. RINGKASAN EKSEKUTIF
# =========================================================
if page == "Ringkasan Eksekutif":
    st.header(":material/dashboard: Ringkasan Eksekutif")
    st.markdown("Visibilitas tingkat tinggi terhadap kesehatan bisnis dan risiko operasional saat ini.")
    
    col_score, col_metrics = st.columns([1, 2])
    with col_score:
        st.markdown("### Skor Kesehatan Bisnis")
        fig_score = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = 78,
            title = {'text': "STATUS BAIK", 'font': {'color': '#F4C542'}},
            gauge = {
                'axis': {'range': [None, 100], 'tickcolor': "#1E406D"},
                'bar': {'color': "#F4C542"},
                'bgcolor': "#1B3A61",
                'steps': [
                    {'range': [0, 50], 'color': "#0B1F3A"},
                    {'range': [50, 75], 'color': "#122B4D"},
                    {'range': [75, 100], 'color': "#1E406D"}
                ]
            }
        ))
        fig_score.update_layout(**plotly_dark_layout, height=250, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(
            fig_score,
            use_container_width=True,
            config={"responsive": True, "displayModeBar": False},
        )

    with col_metrics:
        st.markdown("### Indikator Utama")
        m1, m2 = st.columns(2)
        m3, m4 = st.columns(2)
        m1.metric(":material/trending_up: Tren Penjualan", "Growth", "+12% Bulan ini")
        m2.metric(":material/warning: Risiko Stok Barang", "Sedang", "-3 Produk Kritis", delta_color="normal")
        m3.metric(":material/online_prediction: Prospek Permintaan", "Positif", "Tren Meningkat")
        m4.metric(":material/payments: Potensi Pendapatan", "Tinggi", "Berdasarkan Prediksi")

    st.divider()
    st.markdown("### :material/notifications_active: Apa yang perlu perhatian Anda?")
    
    critical_items = inventory_df[inventory_df['days_of_supply'] < 14]
    
    st.error(f":material/inventory_2: **Tekanan Stok (Inventory Pressure):** {len(critical_items)} produk berisiko kehabisan stok dalam 14 hari ke depan.")
    st.success(":material/monitoring: **Pertumbuhan:** Kategori 'Makanan Frozen' menunjukkan pertumbuhan terkuat pada periode terakhir.")
    st.info(":material/insights: **Peluang Bisnis:** Secara keseluruhan, permintaan diproyeksikan meningkat sebesar 12% bulan depan.")

# =========================================================
# 2. EKSPLORASI BISNIS
# =========================================================
elif page == "Eksplorasi Bisnis":
    st.header(":material/explore: Eksplorasi Bisnis")
    st.markdown("Analisis performa historis berdasarkan berbagai dimensi data.")
    
    col_filter1, col_filter2, col_filter3 = st.columns(3)
    with col_filter1:
        selected_category = st.selectbox("Kategori Produk", ["Semua"] + list(df['kategori_produk'].unique()))
    with col_filter2:
        selected_channel = st.selectbox("Jalur Penjualan", ["Semua"] + list(df['kanal_penjualan'].unique()))
    with col_filter3:
        date_range = st.date_input("Periode Analisis", [df['tanggal'].min(), df['tanggal'].max()])

    filtered_df = df.copy()
    if selected_category != "Semua":
        filtered_df = filtered_df[filtered_df['kategori_produk'] == selected_category]
    if selected_channel != "Semua":
        filtered_df = filtered_df[filtered_df['kanal_penjualan'] == selected_channel]
    
    st.subheader("Performa Pendapatan Harian")
    daily_revenue = filtered_df.groupby('tanggal')['total_penjualan'].sum().reset_index()
    fig_rev = px.line(daily_revenue, x='tanggal', y='total_penjualan', labels={'tanggal': 'Tanggal', 'total_penjualan': 'Pendapatan (Rp)'})
    fig_rev.update_traces(line_color='#F4C542', line_width=3)
    fig_rev.update_layout(
        **plotly_dark_layout,
        height=360,
        margin=dict(l=48, r=12, t=24, b=48),
        xaxis=dict(
            automargin=True,
            rangeslider=dict(
                visible=True,
                thickness=0.12,
                bgcolor="rgba(255,255,255,.12)",
                bordercolor="rgba(255,255,255,.48)",
                borderwidth=2,
            ),
        ),
        yaxis=dict(automargin=True),
    )
    st.plotly_chart(
        fig_rev,
        use_container_width=True,
        config={"responsive": True, "displayModeBar": False},
    )

    st.subheader("Peringkat Intelijen Produk")
    prod_perf = filtered_df.groupby('nama_item').agg(
        Pendapatan=('total_penjualan', 'sum'),
        Unit_Terjual=('jumlah_terjual', 'sum')
    ).reset_index().sort_values('Pendapatan', ascending=False).head(10)
    prod_perf['Pendapatan'] = prod_perf['Pendapatan'].apply(format_rupiah_id)
    
    # Memformat tabel dengan style pandas untuk dark mode compatibility
    st.dataframe(prod_perf, use_container_width=True, hide_index=True)

# =========================================================
# 3. LABORATORIUM PREDIKSI
# =========================================================
elif page == "Laboratorium Prediksi":
    st.header(":material/science: Laboratorium Prediksi")
    st.markdown("Hasilkan prediksi permintaan yang akurat dengan rentang waktu dan tingkat keyakinan (confidence intervals) yang dapat disesuaikan.")
    
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        target_level = st.selectbox("Target Prediksi", ["Total Bisnis", "Per Kategori", "Produk Spesifik"])
        target_name = "Semua"
        if target_level == "Per Kategori":
            target_name = st.selectbox("Pilih Kategori", df['kategori_produk'].unique())
        elif target_level == "Produk Spesifik":
            target_name = st.selectbox("Pilih Produk", df['nama_item'].unique())
            
    with col_f2:
        horizon = st.select_slider("Jangka Waktu Prediksi (Hari)", options=[7, 14, 30, 60, 90], value=30)
    
    prophet_df = df.copy()
    if target_level == "Per Kategori":
        prophet_df = prophet_df[prophet_df['kategori_produk'] == target_name]
    elif target_level == "Produk Spesifik":
        prophet_df = prophet_df[prophet_df['nama_item'] == target_name]
        
    daily_data = prophet_df.groupby('tanggal')['jumlah_terjual'].sum().reset_index()
    daily_data.rename(columns={'tanggal': 'ds', 'jumlah_terjual': 'y'}, inplace=True)
    
    if st.button("Hasilkan Prediksi", type="primary"):
        with st.spinner("AI sedang melatih model prediksi..."):
            m = Prophet(daily_seasonality=True, yearly_seasonality=True)
            m.fit(daily_data)
            future = m.make_future_dataframe(periods=horizon)
            forecast = m.predict(future)
            
            # --- INSIGHT CONTAINER FORECAST ---
            total_predicted = int(forecast['yhat'].tail(horizon).sum())
            avg_daily = int(forecast['yhat'].tail(horizon).mean())
            
            st.info(f"""
            💡 **Wawasan AI STRAVUE:**
            * Berdasarkan tren historis, sistem memproyeksikan total permintaan sebesar **{total_predicted:,} unit** untuk {horizon} hari ke depan pada target **{target_name}**.
            * Rata-rata permintaan harian diperkirakan sekitar **{avg_daily:,} unit/hari**.
            * Area berbayang kuning pada grafik menunjukkan rentang ketidakpastian; persiapkan stok setidaknya hingga batas atas (Upper Bound) untuk menghindari kehabisan stok (*stockout*) saat terjadi lonjakan mendadak.
            """)
            
            fig_fcst = go.Figure()
            fig_fcst.add_trace(go.Scatter(x=daily_data['ds'], y=daily_data['y'], mode='markers', name='Data Aktual', marker=dict(color='#94A3B8', size=5)))
            fig_fcst.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat'], mode='lines', name='Prediksi Permintaan', line=dict(color='#F4C542', width=2.5)))
            fig_fcst.add_trace(go.Scatter(x=forecast['ds'].tolist() + forecast['ds'].tolist()[::-1],
                                          y=forecast['yhat_upper'].tolist() + forecast['yhat_lower'].tolist()[::-1],
                                          fill='toself', fillcolor='rgba(244, 197, 66, 0.15)', line=dict(color='rgba(255,255,255,0)'),
                                          name='Rentang Ketidakpastian'))
            
            fig_fcst.update_layout(
                **plotly_dark_layout,
                height=340,
                title=dict(
                    text=f"Proyeksi Permintaan: {target_name} ({horizon} Hari)",
                    font=dict(size=14),
                ),
                margin=dict(l=42, r=10, t=42, b=74),
                xaxis_title="Tanggal",
                yaxis_title="Unit Terjual",
                xaxis=dict(
                    automargin=True,
                    rangeslider=dict(
                        visible=True,
                        thickness=0.12,
                        bgcolor="rgba(255,255,255,.12)",
                        bordercolor="rgba(255,255,255,.48)",
                        borderwidth=2,
                    ),
                ),
                yaxis=dict(automargin=True),
                legend=dict(
                    orientation="h",
                    yanchor="top",
                    y=-0.2,
                    xanchor="left",
                    x=0,
                    font=dict(size=10),
                ),
            )
            st.plotly_chart(
                fig_fcst,
                use_container_width=True,
                config={"responsive": True, "displayModeBar": False},
            )

# =========================================================
# 4. SIMULASI SKENARIO
# =========================================================
elif page == "Simulasi Skenario":
    st.header(":material/biotech: Simulasi Skenario (What-If Analysis)")
    st.markdown("Uji keputusan operasional dan hadapi potensi gangguan secara virtual sebelum benar-benar dieksekusi.")
    
    st.markdown("### Konfigurasi Parameter Simulasi")
    col_s1, col_s2, col_s3 = st.columns(3)
    with col_s1:
        sim_demand = st.slider("Lonjakan Permintaan (%)", -50, 100, 20)
    with col_s2:
        sim_inventory = st.slider("Penyesuaian Volume Stok (%)", -50, 50, -15)
    with col_s3:
        sim_leadtime = st.slider("Keterlambatan Pemasok (Hari)", 0, 14, 7)

    base_stockout = 8.5
    base_cost = 10000000
    base_rev_risk = 1500000

    calc_stockout = max(0.0, min(100.0, base_stockout + (sim_demand * 0.5) + (sim_leadtime * 1.2) - (sim_inventory * 0.4)))
    calc_cost = base_cost + (sim_inventory * 120000)
    calc_rev_risk = base_rev_risk + (calc_stockout * 180000)

    st.divider()
    st.markdown("### Dampak Operasional terhadap Bisnis")
    
    col_i1, col_i2, col_i3 = st.columns(3)
    # PERBAIKAN:
    # Hitung selisihnya terlebih dahulu
    diff_stockout = calc_stockout - base_stockout
    diff_cost = calc_cost - base_cost
    diff_rev_risk = calc_rev_risk - base_rev_risk

    # 1. Risiko naik itu BURUK (merah). Risiko turun itu BAIK (hijau). Streamlit terbalik, 
    # makanya kita pakai delta_color="inverse". TAPI kita pastikan nilainya punya tanda yang benar.
    col_i1.metric(
        "Risiko Kehabisan Stok", 
        f"{calc_stockout:.1f}%", 
        f"{diff_stockout:+.1f}% dari normal", 
        delta_color="inverse"
    )

    # 2. Biaya naik itu BURUK (merah). Biaya turun itu BAIK (hijau).
    # Streamlit hanya memunculkan panah ke bawah jika ada tanda minus.
    col_i2.metric(
        "Perubahan Biaya Pengadaan", 
        f"Rp {format_rupiah_id(calc_cost)}",
        f"Rp {format_rupiah_id(diff_cost)} (Selisih)",
        delta_color="inverse"
    )

    # 3. Potensi pendapatan terancam naik itu BURUK (merah).
    col_i3.metric(
        "Estimasi Pendapatan Terancam", 
        f"Rp {format_rupiah_id(calc_rev_risk)}",
        f"Rp {format_rupiah_id(diff_rev_risk)} dari normal",
        delta_color="inverse"
    )

    st.markdown("### Perbandingan Skenario (Normal vs Simulasi)")
    compare_df = pd.DataFrame({
        "Metrik Pengukuran": ["Permintaan Dasar", "Kapasitas Stok", "Risiko Kehabisan Stok", "Biaya Operasional"],
        "Kondisi Saat Ini": ["100%", "100%", f"{base_stockout}%", f"Rp {format_rupiah_id(base_cost)}"],
        "Hasil Simulasi": [f"{100 + sim_demand}%", f"{100 + sim_inventory}%", f"{calc_stockout:.1f}%", f"Rp {format_rupiah_id(calc_cost)}"]
    })
    st.dataframe(compare_df, use_container_width=True, hide_index=True)

    # --- INSIGHT CONTAINER SCENARIO ---
    st.markdown("### :material/auto_awesome: Analisis Skenario STRAVUE")
    if calc_stockout > 20:
        st.error(f"""
        ⚠️ **Risiko Kritis:** Skenario ini menghasilkan risiko kehabisan stok (*stockout*) yang sangat tinggi mencapai **{calc_stockout:.1f}%**. 
        Kondisi ini dipicu oleh {('kenaikan permintaan ' + str(sim_demand) + '%') if sim_demand > 0 else ''} 
        {('dan keterlambatan pemasok selama ' + str(sim_leadtime) + ' hari') if sim_leadtime > 0 else ''}.
        **Rekomendasi Tindakan:** Anda harus segera menambah volume persediaan (*inventory*) untuk menekan potensi hilangnya pendapatan sebesar **Rp {format_rupiah_id(calc_rev_risk)}**.
        """)
    elif calc_stockout < base_stockout:
        st.success(f"""
        ✅ **Skenario Aman Terkendali:** Penyesuaian yang Anda lakukan berhasil menurunkan risiko *stockout* menjadi **{calc_stockout:.1f}%**.
        Ini adalah posisi yang sangat ideal. Namun, pastikan lonjakan biaya pengadaan (menjadi Rp {calc_cost:,.0f}) 
        tidak mengganggu batas likuiditas atau arus kas (*cash flow*) bisnis Anda.
        """)
    else:
        st.warning(f"""
        ⚖️ **Risiko Moderat:** Skenario ini meningkatkan risiko *stockout* ke tingkat **{calc_stockout:.1f}%**. 
        Situasi ini masih dapat dikendalikan, namun sistem menyarankan pemantauan ketat terhadap waktu pengiriman barang dari pihak pemasok.
        """)

# =========================================================
# 5. PUSAT KEPUTUSAN
# =========================================================
elif page == "Pusat Keputusan":
    st.header(":material/gavel: Pusat Keputusan Operasional")
    st.markdown("Sintesis tindakan strategis yang diturunkan dari perpaduan model kecerdasan buatan dan parameter operasional lapangan.")
    
    st.info("""
    **TINDAKAN YANG DIREKOMENDASIKAN STRAVUE:**
    1. **LAKUKAN RESTOCK:** Pesan 320 unit secepatnya untuk kategori 'Makanan Frozen'.
    2. **PRIORITAS NEGOSIASI:** Hubungi pemasok 'Bakso Aci' hari ini untuk mempersingkat waktu tunggu pengiriman (*lead time*).
    3. **PEMANTAUAN KETAT:** Perhatikan gejolak permintaan (*volatility*) pada pola transaksi di akhir pekan.
    """)
    
    with st.expander(":material/psychology_alt: Mengapa sistem merekomendasikan hal ini? (Penjelasan AI)"):
        st.markdown("""
        * **Proyeksi permintaan (Forecast)** untuk periode 30 hari ke depan secara konsisten terdeteksi 24% lebih tinggi dibandingkan kapasitas stok barang saat ini.
        * **Ketahanan Stok Produk** andalan hanya cukup untuk bertahan selama 9 hari, angka ini telah jatuh di bawah ambang batas aman keamanan operasional (14 hari).
        * **Simulasi Risiko** mengidentifikasi bahwa probabilitas kehabisan barang telah menembus batas toleransi 15%, yang mana dipicu oleh rentetan keterlambatan pada rantai pasok akhir-akhir ini.
        """)
        
    st.divider()
    st.markdown("### Visualisasi Daya Tahan Persediaan")
    
    st.markdown("**Produk Kritis: Bakso Aci Frozen**")
    st.progress(0.4, text="Daya Tahan Stok Saat Ini: 12 Hari")
    st.progress(0.8, text="Kebutuhan Ideal Berdasarkan Prediksi: 24 Hari")
    st.error(":material/warning: PERINGATAN: Persediaan akan habis total (deplete) 12 hari sebelum jadwal pengisian ulang barang selesai.")

# =========================================================
# 6. METODOLOGI
# =========================================================
elif page == "Metodologi Sistem":
    st.header(":material/account_tree: Transparansi Aliran Data (Data Pipeline)")
    st.markdown("Alur arsitektur teknis yang menggerakkan mesin intelijen keputusan (Decision Engine) pada sistem STRAVUE.")

    method_steps = [
        {
            "title": "Data Transaksi Mentah",
            "meta": "10.657 baris data",
            "desc": "Semua transaksi UMKM dikumpulkan dari periode 2024–2025 sebagai sumber utama model bisnis.",
        },
        {
            "title": "Pembersihan & Pemrosesan",
            "meta": "Duplikasi & missing value",
            "desc": "Data dibersihkan dari duplikasi, lalu nilai kosong ditangani dengan metode forward-fill agar konsisten.",
        },
        {
            "title": "Agregasi Data Mendalam",
            "meta": "Per kategori & per produk",
            "desc": "Data dianalisis dalam beberapa level: keseluruhan, kategori, dan produk spesifik untuk konteks yang lebih tajam.",
        },
        {
            "title": "Model Prediksi AI",
            "meta": "Prophet forecasting",
            "desc": "Model memprediksi permintaan berdasarkan pola musiman harian dan tahunan dengan rentang ketidakpastian.",
        },
        {
            "title": "Mesin Simulasi Skenario",
            "meta": "What-if analysis",
            "desc": "Variabel eksternal seperti lonjakan permintaan, stok, dan keterlambatan pasokan dimasukkan untuk menguji dampak.",
        },
        {
            "title": "Decision Engine",
            "meta": "Rekomendasi operasional",
            "desc": "Sistem menghasilkan keputusan yang rasional dan bersifat actionable untuk membantu pengambilan tindakan cepat.",
        },
    ]

    pipeline_cards = []
    for idx, step in enumerate(method_steps):
        pipeline_cards.append(f"""
        <div class="method-card">
            <div class="method-step-number">{idx + 1}</div>
            <h4>{step['title']}</h4>
            <span class="meta">{step['meta']}</span>
            <p>{step['desc']}</p>
        </div>
        """)

    st.markdown(
        f'<div class="pipeline-grid">{"".join(pipeline_cards)}</div>',
        unsafe_allow_html=True,
    )

# =========================================================
# 7. FOOTER CREATORS
# =========================================================
def get_base64_image(image_name):
    try:
        img_path = Path(__file__).with_name(image_name)
        img_data = base64.b64encode(img_path.read_bytes()).decode("ascii")
        return f"data:image/png;base64,{img_data}"
    except FileNotFoundError:
        return ""

img_b = get_base64_image("b.jpg")
img_c = get_base64_image("c.jpeg")

# Fallback ke emoji jika gambar b.png atau c.png belum ada
html_b = f'<img class="footer-img" src="{img_b}">' if img_b else '<span style="font-size:1.5rem; margin-right:5px;">👩🏻‍💻</span>'
html_c = f'<img class="footer-img" src="{img_c}">' if img_c else '<span style="font-size:1.5rem; margin-right:5px;">👩🏻‍💻</span>'

st.markdown(f"""
<style>
.footer-container {{
    position: fixed;
    bottom: 0;
    left: 0;
    width: 100%;
    background: linear-gradient(90deg, var(--navy-3), var(--navy), var(--navy-3));
    border-top: 3px solid var(--yellow);
    padding: 10px;
    display: flex;
    justify-content: center;
    align-items: center;
    gap: 30px;
    z-index: 99999;
    box-shadow: 0 -4px 10px rgba(0,0,0,0.3);
}}
.footer-item {{
    display: flex;
    align-items: center;
    gap: 10px;
    color: var(--text-main);
    font-size: 0.95rem;
    font-weight: 600;
}}
.footer-item:hover {{
    transform: translateY(-2px);
}}
.footer-item span {{
    color: var(--text-main);
    transition: color 0.2s ease;
}}
.footer-item:hover span {{
    color: var(--yellow); /* Teks berubah kuning saat di-hover */
}}
.footer-img {{
    width: 34px;
    height: 34px;
    border-radius: 50%;
    object-fit: cover;
    border: 2px solid var(--yellow);
    box-shadow: 0 0 10px rgba(244, 197, 66, 0.4);
}}
/* Menambah padding bawah agar konten tidak tertutup footer */
.block-container {{
    padding-bottom: 90px !important;
}}
</style>
<div class="footer-container">
    <div class="footer-item">
        {html_b}
        <span>Rania Zamrizq</span>
    </div>
    <div class="footer-item">
        {html_c}
        <span>Sekar Novica Azkarani</span>
    </div>
</div>
""", unsafe_allow_html=True)
