import inspect
import os
import re

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from backend import bill as bill_backend
from backend import map as roof_map
from backend import predict as predict_backend
from backend import quote as quote_backend


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="SolarAI | Solar Planning",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded",
)

ss = st.session_state

BTN_FULL = (
    {"width": "stretch"}
    if "width" in inspect.signature(st.button).parameters
    else {"use_container_width": True}
)

PLOT_FULL = (
    {"width": "stretch"}
    if "width" in inspect.signature(st.plotly_chart).parameters
    else {"use_container_width": True}
)

DF_FULL = (
    {"width": "stretch"}
    if "width" in inspect.signature(st.dataframe).parameters
    else {"use_container_width": True}
)


# =========================================================
# DESIGN SYSTEM - ORIGINAL UI
# =========================================================

st.markdown(
    """
<style>

@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --forest: #123B32;
    --forest-light: #245344;
    --emerald: #15966A;
    --emerald-dark: #117C57;
    --amber: #F2B544;
    --amber-dark: #E0A02B;
    --bg: #F5F8F6;
    --surface: #FFFFFF;
    --soft: #EAF3EE;
    --line: #DFE9E3;
    --ink: #263B35;
    --muted: #5B6C64;
}

.stApp {
    background-color: var(--bg);
    color: var(--ink);
}

.stApp, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp p, .stApp li, .stApp label, .stApp button,
.stApp input, .stApp textarea {
    font-family: "Plus Jakarta Sans", "Segoe UI", sans-serif;
}

.block-container {
    max-width: 1280px;
    padding-top: 2.2rem;
    padding-bottom: 3rem;
}

#MainMenu, footer, .stDeployButton {
    visibility: hidden;
}

header[data-testid="stHeader"] {
    background-color: transparent;
}

h1 {
    color: var(--forest) !important;
    font-size: 2.2rem !important;
    font-weight: 800 !important;
    letter-spacing: -0.6px;
    line-height: 1.2 !important;
}

h2 {
    color: var(--forest) !important;
    font-size: 1.5rem !important;
    font-weight: 700 !important;
}

h3 {
    color: var(--forest) !important;
    font-size: 1.1rem !important;
    font-weight: 700 !important;
}

.stApp .stMarkdown p,
.stApp label {
    color: var(--muted);
}

.stApp [data-testid="stCaptionContainer"] {
    color: var(--muted);
}

.page-description {
    color: var(--muted);
    font-size: 1.02rem;
    line-height: 1.7;
    max-width: 46rem;
    margin-top: -6px;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: var(--surface);
    border: 1px solid var(--line);
    border-radius: 12px;
}

/* Workflow */

.stepper {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin: 18px 0 22px 0;
}

.step {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 8px 16px 8px 8px;
    border: 1px solid var(--line);
    border-radius: 999px;
    background: var(--surface);
    color: var(--muted);
    font-size: 0.88rem;
    font-weight: 600;
}

.step-marker {
    width: 26px;
    height: 26px;
    border-radius: 50%;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 0.78rem;
    font-weight: 700;
    background: var(--soft);
    color: var(--forest);
}

.step-done .step-marker {
    background: var(--emerald);
    color: #FFFFFF;
}

.step-active {
    border-color: var(--forest);
    color: var(--forest);
    box-shadow: 0 0 0 3px rgba(21, 150, 106, 0.14);
}

.step-active .step-marker {
    background: var(--forest);
    color: #FFFFFF;
}

/* Badges and placeholders */

.badge {
    display: inline-block;
    padding: 3px 11px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    background: var(--soft);
    color: var(--forest);
}

.badge-pending {
    background: #FDF1D6;
    color: #7A5410;
}

.placeholder {
    border: 1px dashed #AFC8B9;
    border-radius: 10px;
    background: #F8FAF8;
    padding: 2.6rem 1rem;
    text-align: center;
}

.placeholder-title {
    color: var(--forest);
    font-weight: 700;
    margin-bottom: 4px;
}

.placeholder-text {
    color: var(--muted);
    font-size: 0.92rem;
}

.step-number {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 30px;
    height: 30px;
    border-radius: 50%;
    background: var(--forest);
    color: #FFFFFF;
    font-size: 0.85rem;
    font-weight: 700;
    margin-bottom: 10px;
}

/* Home hero */

.st-key-hero {
    background-color: var(--forest);
    border-radius: 16px;
    padding: 2.2rem 2.4rem;
}

.st-key-hero .hero-title {
    color: #FFFFFF;
    font-size: 2.5rem;
    font-weight: 800;
    line-height: 1.15;
    letter-spacing: -0.8px;
    margin-bottom: 0.9rem;
}

.st-key-hero .hero-text {
    color: #C9DDD3;
    font-size: 1.05rem;
    line-height: 1.7;
    max-width: 34rem;
    margin-bottom: 1.4rem;
}

.st-key-hero .ready-title {
    color: #FFFFFF;
    font-weight: 700;
    margin-bottom: 0.4rem;
}

.st-key-hero ul {
    color: #C9DDD3;
    padding-left: 1.1rem;
    line-height: 1.9;
    margin: 0;
}

.st-key-hero .stButton > button {
    background-color: var(--amber);
    border-color: var(--amber);
}

.st-key-hero .stButton > button:hover {
    background-color: var(--amber-dark);
    border-color: var(--amber-dark);
}

.st-key-hero .stButton > button p {
    color: var(--forest) !important;
    font-weight: 700;
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background-color: var(--forest);
    border-right: 1px solid #214D41;
}

section[data-testid="stSidebar"] * {
    color: #F5F8F6 !important;
}

section[data-testid="stSidebar"] .brand {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 6px;
}

section[data-testid="stSidebar"] .brand-mark {
    width: 38px;
    height: 38px;
    border-radius: 10px;
    background: var(--amber);
    color: var(--forest) !important;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.3rem;
}

section[data-testid="stSidebar"] .brand-name {
    font-size: 1.25rem;
    font-weight: 800;
    line-height: 1.1;
}

section[data-testid="stSidebar"] .brand-tag {
    font-size: 0.78rem;
    opacity: 0.7;
}

section[data-testid="stSidebar"] .side-heading {
    font-size: 0.8rem;
    font-weight: 700;
    opacity: 0.65;
    margin: 4px 0 8px 0;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] {
    width: 100%;
    padding: 10px 14px;
    margin: 0 0 2px 0;
    border-radius: 8px;
    font-size: 0.95rem;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child {
    display: none;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:hover {
    background-color: var(--forest-light);
}

section[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {
    background-color: var(--forest-light);
    font-weight: 700;
}

section[data-testid="stSidebar"] .side-status {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 6px 2px;
    font-size: 0.88rem;
}

section[data-testid="stSidebar"] .side-status-value {
    margin-left: auto;
    font-size: 0.8rem;
    opacity: 0.65;
}

section[data-testid="stSidebar"] .dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: #4B7466;
}

section[data-testid="stSidebar"] .dot-on {
    background: #4FD6A2;
}

section[data-testid="stSidebar"] .stButton > button {
    background: transparent;
    border: 1px solid #3D6A5B;
}

section[data-testid="stSidebar"] .stButton > button:hover {
    background: var(--forest-light);
}

/* Metrics */

[data-testid="stMetric"] {
    background-color: #F1F7F3;
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 16px 18px;
}

[data-testid="stMetricLabel"] {
    color: var(--muted) !important;
    font-size: 0.85rem;
}

[data-testid="stMetricValue"] {
    color: var(--forest) !important;
    font-weight: 800;
    font-size: 1.6rem;
}

/* Buttons */

.stButton > button {
    border-radius: 8px;
    min-height: 44px;
    font-weight: 600;
    border: 1px solid #D5E2DA;
    transition: background-color 0.15s ease, border-color 0.15s ease;
}

.stButton > button[kind="primary"] {
    background-color: var(--emerald);
    border-color: var(--emerald);
    color: #FFFFFF;
}

.stButton > button[kind="primary"]:hover {
    background-color: var(--emerald-dark);
    border-color: var(--emerald-dark);
}

.stButton > button:focus-visible {
    outline: 3px solid rgba(21, 150, 106, 0.35);
    outline-offset: 2px;
}

/* Inputs */

div[data-baseweb="input"],
div[data-baseweb="base-input"],
div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    border-radius: 8px;
}

div[data-baseweb="input"],
div[data-baseweb="select"] > div {
    border: 1px solid #D5E2DA;
    min-height: 44px;
}

[data-testid="stFileUploader"] section {
    background-color: #F8FAF8;
    border: 1px dashed #AFC8B9;
    border-radius: 10px;
}

[data-testid="stAlert"] {
    border-radius: 10px;
}

hr {
    border-color: var(--line);
}

.stProgress > div > div > div {
    background-color: var(--emerald);
}

</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    """
<style>
/* Additions for the connected backend (same palette as above) */

[data-testid="stDataFrame"] {
    border: 1px solid var(--line);
    border-radius: 10px;
}

.note {
    color: var(--muted);
    font-size: 0.88rem;
    line-height: 1.6;
}

.reason {
    color: var(--ink);
    font-size: 0.95rem;
    line-height: 1.7;
    margin: 0 0 4px 0;
}
</style>
""",
    unsafe_allow_html=True,
)


# =========================================================
# CONSTANTS
# =========================================================

PAGES = [
    "Home",
    "Site Assessment",
    "Roof & Capacity",
    "Solar Prediction",
    "Cost Estimation",
]

WORKFLOW = [
    ("Site assessment", "Upload your bill or enter your location and electricity details."),
    ("Roof & capacity", "Draw your roof on the map and choose the panel type."),
    ("Solar prediction", "View expected generation, savings and the recommended system."),
    ("Cost estimation", "Get an itemised quotation and adjust it to your needs."),
]

PROPERTY_TO_INSTALLATION = {
    "House": "Residential",
    "Commercial": "Commercial",
    "Industrial": "Industrial",
}

PROPERTY_OPTIONS = ["House", "Commercial", "Industrial"]

GRID_OPTIONS = {
    "Reliable supply (few outages)": "reliable",
    "Frequent outages / load-shedding": "outages",
    "No grid connection": "none",
}

GRID_LABELS = {value: label for label, value in GRID_OPTIONS.items()}

SYSTEM_OPTIONS = {
    "On-Grid": "ongrid",
    "Hybrid with batteries": "hybrid",
    "Off-Grid with batteries": "isolated",
}

PANEL_TYPES = list(roof_map.PANEL_SPECS.keys())

PAKISTAN_CITIES = [
    "Karachi", "Lahore", "Islamabad", "Rawalpindi", "Faisalabad", "Multan",
    "Peshawar", "Quetta", "Hyderabad", "Gujranwala", "Sialkot", "Sargodha",
    "Bahawalpur", "Sukkur", "Larkana", "Abbottabad", "Mardan", "Gujrat",
    "Sahiwal", "Rahim Yar Khan", "Sheikhupura", "Jhelum", "Mirpur", "Kasur",
]

SESSION_DEFAULTS = {
    "page": "Home",
    "site_info": {},
    "customer_name": "",
    "home_name_error": False,
    "cost_requirements": {},
    "bill_result": None,
    "bill_sig": "",
    "bill_error": "",
    "bill_prefilled": False,
    "roof": {},
    "roof_draft": None,
    "map_version": 0,
    "design": {},
    "prediction_viewed": False,
    "quote_explanation": {},
}


# =========================================================
# SESSION STATE
# =========================================================

for _key, _value in SESSION_DEFAULTS.items():
    ss.setdefault(_key, _value)

ss.setdefault("page_navigation", ss["page"])
ss.setdefault("customer_name_input", ss["customer_name"])


# =========================================================
# HELPERS
# =========================================================

def navigate(target):
    """Update both the app's page value and the sidebar radio value."""
    ss["page"] = target
    ss["page_navigation"] = target


def sync_page_from_navigation():
    """Called by the sidebar radio before the app reruns."""
    ss["page"] = ss["page_navigation"]


def start_assessment():
    """Validate the customer name and navigate from the Home page."""
    customer_name = ss.get("customer_name_input", "").strip()

    if not customer_name:
        ss["home_name_error"] = True
        return

    ss["home_name_error"] = False
    ss["customer_name"] = customer_name
    navigate("Site Assessment")


def reset_data():
    for key, value in SESSION_DEFAULTS.items():
        if key == "page":
            continue
        ss[key] = type(value)() if isinstance(value, (dict, list)) else value

    ss["customer_name_input"] = ""
    ss["map_version"] = ss.get("map_version", 0) + 1

    for key in list(ss.keys()):
        if key.startswith(("f_", "r_", "p_", "c_", "roof_map_")):
            del ss[key]


def get_groq_key():
    """Groq key from Streamlit secrets, falling back to the environment."""
    try:
        key = st.secrets["GROQ_API_KEY"]
        if key:
            return str(key)
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY", "")


def fmt_rs(value):
    return f"Rs. {value:,.0f}"


def fmt_qty(value):
    return f"{value:,.0f}" if float(value).is_integer() else f"{value:,.2f}"


def guess_city(text):
    lowered = (text or "").lower()
    for city in PAKISTAN_CITIES:
        if re.search(rf"\b{re.escape(city.lower())}\b", lowered):
            return city
    return ""


def workflow_progress():
    return {
        1: bool(ss["site_info"]),
        2: bool(ss["roof"]),
        3: bool(ss.get("prediction_viewed", False)),
        4: bool(ss["cost_requirements"]),
    }


def stepper(current):
    done = workflow_progress()
    items = []

    for number, (label, _) in enumerate(WORKFLOW, start=1):
        classes = ["step"]

        if number == current:
            classes.append("step-active")

        if done[number]:
            classes.append("step-done")

        marker = "✓" if done[number] else str(number)

        items.append(
            f'<div class="{" ".join(classes)}">'
            f'<span class="step-marker">{marker}</span>{label}</div>'
        )

    st.markdown(
        f'<div class="stepper">{"".join(items)}</div>',
        unsafe_allow_html=True,
    )


def page_header(title, description, step):
    st.title(title)

    st.markdown(
        f'<p class="page-description">{description}</p>',
        unsafe_allow_html=True,
    )

    stepper(step)


def section_heading(title, description=None):
    st.subheader(title)

    if description:
        st.caption(description)


def badge(text, kind=""):
    css = "badge badge-pending" if kind == "pending" else "badge"
    return f'<span class="{css}">{text}</span>'


def placeholder(title, text):
    st.markdown(
        f'<div class="placeholder">'
        f'<div class="placeholder-title">{title}</div>'
        f'<div class="placeholder-text">{text}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def property_overview(site_info):
    with st.container(border=True):
        if site_info:
            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Customer",
                site_info.get("customer_name", "Not provided"),
            )

            col2.metric(
                "Location",
                site_info.get("city", "Not provided"),
            )

            col3.metric(
                "Monthly usage",
                f'{site_info.get("monthly_units", 0):,} units',
            )

            col4.metric(
                "Monthly bill",
                f'Rs. {site_info.get("monthly_bill", 0):,}',
            )

        else:
            st.info(
                "No property details yet. Complete the Site Assessment "
                "to see them here."
            )

            st.button(
                "Go to Site Assessment",
                on_click=navigate,
                args=("Site Assessment",),
                key="overview_go_site",
            )


def nav_row(back=None, forward=None, forward_disabled=False):
    st.write("")
    st.divider()

    col_back, _, col_next = st.columns([1, 1.4, 1])

    with col_back:
        if back:
            st.button(
                f"Back to {back}",
                on_click=navigate,
                args=(back,),
                key=f"back_{back}",
                **BTN_FULL,
            )

    with col_next:
        if forward:
            st.button(
                f"Continue to {forward}",
                on_click=navigate,
                args=(forward,),
                key=f"next_{forward}",
                disabled=forward_disabled,
                **BTN_FULL,
            )


def footer():
    st.write("")

    st.caption(
        "SolarAI provides preliminary planning information. Generation figures are "
        "modelled estimates and quotations come from the supplied price catalogue; "
        "neither is a final engineering design or a binding offer."
    )


def style_figure(figure, height):
    figure.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white",
        font_color="#263B35",
        title_font_color="#123B32",
        height=height,
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return figure


# =========================================================
# BACKEND ADAPTERS
# =========================================================

def run_bill_analysis(uploaded_file):
    """Call bill.analyze_bill and push the results into the form fields."""
    ss["bill_error"] = ""
    ss["bill_result"] = None

    try:
        with st.spinner("Reading your bill (OCR and AI extraction)..."):
            result = bill_backend.analyze_bill(
                uploaded_file,
                groq_api_key=get_groq_key() or None,
            )
    except bill_backend.BillAnalysisError as exc:
        ss["bill_error"] = str(exc)
        return
    except Exception as exc:  # keep the UI usable whatever happens in the backend
        ss["bill_error"] = f"The bill could not be processed ({exc})."
        return

    ss["bill_result"] = result
    ss["bill_prefilled"] = True

    # These widgets are created further down the page, so they can be set here.
    location = result.get("location", "")
    ss["f_address"] = location
    ss["f_city"] = result.get("city") or guess_city(location)

    amount = result.get("latest_bill_amount")
    units = (
        result.get("average_monthly_consumption")
        or result.get("latest_units")
        or 0
    )
    ss["f_bill"] = int(round(amount)) if amount else 0
    ss["f_units"] = int(round(units))

    # A new bill means a new location: force the roof map to restart.
    ss["map_version"] += 1
    ss["roof"] = {}
    ss["roof_draft"] = None


def clear_roof():
    ss["roof"] = {}
    ss["roof_draft"] = None
    ss["map_version"] += 1


def clear_bill():
    ss["bill_result"] = None
    ss["bill_sig"] = ""
    ss["bill_error"] = ""
    ss["bill_prefilled"] = False


@st.cache_data(ttl=86400, show_spinner=False)
def cached_geocode(query):
    """Cached geocoding. Exceptions (network problems) are not cached."""
    return roof_map.geocode_address(query, "")


def catalog_mtime():
    path = quote_backend.DEFAULT_CATALOG_PATH

    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(show_spinner=False)
def _cached_reference_panel(mtime, panel_brand="", panel_model=""):
    return quote_backend.get_reference_panel(
        panel_brand=panel_brand or None,
        panel_model=panel_model or None,
    )


@st.cache_data(show_spinner=False)
def _cached_quote(capacity_kw, num_panels, system_type, battery, mtime, panel_brand="", panel_model=""):
    return quote_backend.generate_quote(
        capacity_kw=capacity_kw,
        num_panels=int(num_panels),
        system_type=system_type,
        battery_required=bool(battery),
        panel_brand=panel_brand or None,
        panel_model=panel_model or None,
    )


def _parse_dimensions_from_text(text, power_w):
    """Extract (length_m, width_m) from rag_summary; fall back to standard sizes."""
    if text:
        # Matches e.g. "2382 x 1134 mm", "2.382m × 1.134m", "2382*1134", "2.38 x 1.13 m"
        pattern = re.compile(
            r"(\d+(?:\.\d+)?)\s*(mm|cm|m)?\s*[x×X*]\s*(\d+(?:\.\d+)?)\s*(mm|cm|m)?",
        )
        m = pattern.search(text)
        if m:
            a, u1, b, u2 = float(m.group(1)), (m.group(2) or "").lower(), float(m.group(3)), (m.group(4) or "").lower()
            unit = u2 or u1
            if unit == "mm" or (not unit and (a > 500 or b > 500)):
                a, b = a / 1000.0, b / 1000.0
            elif unit == "cm" or (not unit and (a > 20 or b > 20)):
                a, b = a / 100.0, b / 100.0
            length_m, width_m = max(a, b), min(a, b)
            if 0.5 <= length_m <= 3.5 and 0.4 <= width_m <= 2.5:
                return round(length_m, 3), round(width_m, 3)

    if power_w >= 620:
        return 2.382, 1.134
    elif power_w >= 540:
        return 2.278, 1.134
    return 2.094, 1.038


@st.cache_data(show_spinner=False)
def _cached_catalog_panels(mtime):
    """Load all solar panels from solar_catalog.xlsx (catalog_items sheet)."""
    path = quote_backend.DEFAULT_CATALOG_PATH
    if not path.exists():
        return []
    df = pd.read_excel(path, sheet_name="catalog_items")
    panels_df = df[df["category"].astype(str).str.strip().str.lower() == "panel"].copy()
    items = []
    for _, row in panels_df.iterrows():
        brand = str(row.get("brand", "") or "").strip()
        model = str(row.get("model", "") or "").strip()
        power_w = float(row.get("power_w") or 550.0)
        unit_price = float(row.get("unit_price") or 0.0)
        currency = str(row.get("currency", "PKR") or "PKR").strip()
        warranty_yrs = row.get("warranty_yrs")
        rag_summary = str(row.get("rag_summary", "") or "").strip()
        default_len, default_wid = _parse_dimensions_from_text(rag_summary, power_w)
        label = f"{brand} {model} ({power_w:.0f} W)".strip()
        items.append({
            "label": label,
            "brand": brand,
            "model": model,
            "power_w": power_w,
            "unit_price": unit_price,
            "currency": currency,
            "warranty_yrs": int(warranty_yrs) if pd.notna(warranty_yrs) else None,
            "rag_summary": rag_summary,
            "length_m": default_len,
            "width_m": default_wid,
            "area_sqm": round(default_len * default_wid, 3),
        })
    return items


def get_catalog_panels():
    """Return list of panel dicts from solar_catalog.xlsx, or empty list."""
    try:
        return _cached_catalog_panels(catalog_mtime())
    except Exception:
        return []


def reference_panel(panel_brand="", panel_model=""):
    """Return (panel_dict, error_message) for the chosen roof panel (or catalog default)."""
    if not panel_brand and not panel_model:
        roof_state = ss.get("roof") or {}
        panel_brand = roof_state.get("panel_brand", "")
        panel_model = roof_state.get("panel_model", "")
    try:
        return _cached_reference_panel(catalog_mtime(), panel_brand, panel_model), ""
    except FileNotFoundError:
        return None, (
            "The price catalogue (solar_catalog.xlsx) was not found. "
            "Place it in the backend folder next to quote.py."
        )
    except Exception as exc:
        return None, f"The price catalogue could not be read: {exc}"


def quote_for(capacity_kw, num_panels, system_type, battery, panel_brand="", panel_model=""):
    """Return (quote, error_message) using the panel chosen in Roof & Capacity."""
    if not panel_brand and not panel_model:
        roof_state = ss.get("roof") or {}
        panel_brand = roof_state.get("panel_brand", "")
        panel_model = roof_state.get("panel_model", "")
    try:
        return (
            _cached_quote(
                float(capacity_kw),
                int(num_panels),
                system_type,
                bool(battery),
                catalog_mtime(),
                panel_brand,
                panel_model,
            ),
            "",
        )
    except FileNotFoundError:
        return None, (
            "The price catalogue (solar_catalog.xlsx) was not found. "
            "Place it in the backend folder next to quote.py."
        )
    except quote_backend.QuotationError as exc:
        return None, str(exc)
    except Exception as exc:
        return None, f"The quotation could not be generated: {exc}"


def run_prediction(site_info, roof, capacity_kw, system_type, tariff=None):
    """Return (prediction, error_message)."""
    try:
        return (
            predict_backend.predict_generation(
                latitude=roof["latitude"],
                longitude=roof["longitude"],
                capacity_kw=capacity_kw,
                panel_type=roof["panel_type"],
                system_type=system_type,
                monthly_consumption=site_info.get("monthly_consumption") or None,
                monthly_units=site_info.get("monthly_units"),
                tariff_per_unit=tariff if tariff is not None else site_info.get("tariff"),
            ),
            "",
        )
    except Exception as exc:
        return None, f"The generation forecast could not be calculated: {exc}"


def consumption_series(site_info):
    """12 monthly consumption values (Jan..Dec) or None."""
    return predict_backend.consumption_by_calendar_month(
        site_info.get("monthly_consumption") or None,
        site_info.get("monthly_units"),
    )


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.markdown(
    '<div class="brand">'
    '<div class="brand-mark">☀</div>'
    "<div>"
    '<div class="brand-name">SolarAI</div>'
    '<div class="brand-tag">Solar planning workspace</div>'
    "</div></div>",
    unsafe_allow_html=True,
)

st.sidebar.write("")

page = st.sidebar.radio(
    "Navigation",
    PAGES,
    key="page_navigation",
    on_change=sync_page_from_navigation,
    label_visibility="collapsed",
)

st.sidebar.write("")

st.sidebar.markdown(
    '<div class="side-heading">Your progress</div>',
    unsafe_allow_html=True,
)

_done = workflow_progress()

_status_rows = [
    ("Site assessment", _done[1], "Saved" if _done[1] else "Not started"),
    ("Roof & capacity", _done[2], "Saved" if _done[2] else "Not started"),
    ("Solar prediction", _done[3], "Viewed" if _done[3] else "Not started"),
    ("Cost estimate", _done[4], "Saved" if _done[4] else "Not started"),
]

st.sidebar.markdown(
    "".join(
        f'<div class="side-status">'
        f'<span class="dot {"dot-on" if on else ""}"></span>{label}'
        f'<span class="side-status-value">{value}</span></div>'
        for label, on, value in _status_rows
    ),
    unsafe_allow_html=True,
)

st.sidebar.write("")

st.sidebar.button(
    "Clear saved data",
    on_click=reset_data,
    key="reset_data",
    **BTN_FULL,
)


# =========================================================
# HOME PAGE
# =========================================================

def page_home():

    with st.container(key="hero"):

        col1, col2 = st.columns([1.5, 1], gap="large")

        with col1:

            st.markdown(
                '<div class="hero-title">'
                "Plan your solar installation with confidence."
                "</div>"
                '<div class="hero-text">'
                "Upload your electricity bill, outline your roof on the map "
                "and get a generation forecast and itemised quotation — "
                "all in one place."
                "</div>",
                unsafe_allow_html=True,
            )

            st.markdown(
                '<div class="ready-title">Before you begin</div>',
                unsafe_allow_html=True,
            )

            st.text_input(
                "Customer Name",
                key="customer_name_input",
                placeholder="Enter your full name",
            )
            st.button(
                "Start site assessment",
                type="primary",
                key="hero_start",
                on_click=start_assessment,
            )

            if ss.get("home_name_error", False):
                st.error("Please enter your name before starting.")

        with col2:

            st.markdown(
                '<div class="ready-title">Have these ready</div>'
                "<ul>"
                "<li>A recent electricity bill (PDF or photo)</li>"
                "<li>Or your property address and average monthly usage</li>"
                "<li>A rough idea of your roof location</li>"
                "<li>Your preferred panel type (optional)</li>"
                "</ul>",
                unsafe_allow_html=True,
            )

    st.write("")

    section_heading(
        "How it works",
        "Four connected stages of solar planning.",
    )

    columns = st.columns(4)

    for number, (column, (label, description)) in enumerate(
        zip(columns, WORKFLOW),
        start=1,
    ):
        with column:
            with st.container(border=True):
                st.markdown(
                    f'<div class="step-number">{number}</div>',
                    unsafe_allow_html=True,
                )

                st.subheader(label)
                st.write(description)

    st.write("")

    section_heading("Why use SolarAI")

    col1, col2, col3 = st.columns(3, gap="large")

    with col1:
        st.markdown("**Bill-based planning**")
        st.write(
            "Your bill is read automatically to find your location, "
            "past 12 months of usage and latest amount."
        )

    with col2:
        st.markdown("**Solar production insights**")
        st.write(
            "Generation is forecast from solar-resource data for your "
            "exact location, panel type and system category."
        )

    with col3:
        st.markdown("**Catalogue-based quotation**")
        st.write(
            "Equipment and prices come from the supplier catalogue, "
            "and the quotation updates as you change the system."
        )


# =========================================================
# SITE ASSESSMENT
# =========================================================

def page_site():

    page_header(
        "Site Assessment",
        "Upload your latest electricity bill and we will fill in your details. "
        "No bill? Enter them yourself.",
        step=1,
    )

    saved_info = ss["site_info"]
    bill_result = ss.get("bill_result")

    # Seed the form fields (only used when the key does not exist yet).
    if saved_info:
        seed = {
            "f_city": saved_info.get("city", ""),
            "f_address": saved_info.get("address", ""),
            "f_property": saved_info.get("property_type", "House"),
            "f_bill": int(saved_info.get("monthly_bill", 0)),
            "f_units": int(saved_info.get("monthly_units", 0)),
            "f_grid": GRID_LABELS[saved_info.get("grid_reliability", "reliable")],
        }
    elif bill_result:
        amount = bill_result.get("latest_bill_amount") or 0
        units = (
            bill_result.get("average_monthly_consumption")
            or bill_result.get("latest_units")
            or 0
        )
        location = bill_result.get("location", "")
        seed = {
            "f_city": bill_result.get("city") or guess_city(location),
            "f_address": location,
            "f_property": "House",
            "f_bill": int(round(amount)),
            "f_units": int(round(units)),
            "f_grid": GRID_LABELS["reliable"],
        }
    else:
        seed = {
            "f_city": "",
            "f_address": "",
            "f_property": "House",
            "f_bill": 0,
            "f_units": 0,
            "f_grid": GRID_LABELS["reliable"],
        }

    for key, value in seed.items():
        ss.setdefault(key, value)

    # ---- Customer -------------------------------------------------------

    section_heading(
        "Customer details",
        "Your name was collected on the Home page.",
    )

    with st.container(border=True):
        st.markdown(f"**Customer:** {ss['customer_name']}")

    st.write("")

    # ---- Bill upload (first) ---------------------------------------------

    section_heading(
        "Step 1: Upload your electricity bill",
        "Recommended. We read the bill with OCR and AI and fill in your location, "
        "past 12 months of usage and latest bill amount.",
    )

    with st.container(border=True):

        bill_file = st.file_uploader(
            "Upload electricity bill",
            type=["pdf", "jpg", "jpeg", "png"],
            label_visibility="collapsed",
            key="bill_uploader",
        )

        if bill_file is not None:
            signature = f"{bill_file.name}:{bill_file.size}"

            if ss.get("bill_sig") != signature:
                ss["bill_sig"] = signature
                run_bill_analysis(bill_file)
                bill_result = ss.get("bill_result")

        if ss.get("bill_error"):
            st.error(ss["bill_error"])
            st.caption("You can continue by entering your details manually below.")

        if bill_result:
            analyzed_name = (
                bill_file.name if bill_file is not None
                else saved_info.get("bill_filename", "your bill")
            )

            st.success(f"Bill analysed: {analyzed_name}")

            col1, col2, col3, col4 = st.columns(4)

            amount = bill_result.get("latest_bill_amount")
            average = bill_result.get("average_monthly_consumption")
            annual = bill_result.get("annual_consumption")

            col1.metric("Latest bill", fmt_rs(amount) if amount else "Not found")
            col2.metric(
                "Average monthly usage",
                f"{average:,.0f} units" if average else "Not found",
            )
            col3.metric(
                "Annual usage",
                f"{annual:,.0f} units" if annual else "Not found",
            )
            col4.metric("Months found", str(bill_result.get("months_found", 0)))

            for message in bill_result.get("warnings", []):
                st.warning(message)

            history = bill_result.get("monthly_consumption") or {}

            if history:
                with st.expander("Past months of electricity usage"):
                    history_df = pd.DataFrame(
                        {
                            "Month": list(history.keys()),
                            "Units": list(history.values()),
                        }
                    )

                    chart = px.bar(
                        history_df,
                        x="Month",
                        y="Units",
                        title="Units consumed per month (from your bill)",
                        color_discrete_sequence=["#15966A"],
                    )
                    style_figure(chart, 320)
                    chart.update_xaxes(type="category")

                    st.plotly_chart(chart, **PLOT_FULL)

            st.caption(
                f"Read using: {bill_result.get('method', 'unknown')}. "
                "Please check the fields below."
            )

            st.button(
                "Remove bill and enter details manually",
                on_click=clear_bill,
                key="remove_bill",
            )

        elif bill_file is None and not ss.get("bill_error"):
            st.caption(
                "No bill? Skip this step and fill in the fields below."
            )

    st.write("")

    # ---- Details (auto-filled or manual) ---------------------------------

    source_note = (
        "Filled in from your bill. Correct anything that looks wrong."
        if bill_result
        else "Enter the location and electricity details manually."
    )

    section_heading("Step 2: Property and electricity details", source_note)

    with st.container(border=True):

        col1, col2 = st.columns(2)

        with col1:

            city = st.text_input(
                "City",
                placeholder="For example, Islamabad",
                key="f_city",
            )

            property_type = st.selectbox(
                "Property type",
                PROPERTY_OPTIONS,
                key="f_property",
            )

            monthly_bill = st.number_input(
                "Latest monthly electricity bill (Rs.)",
                min_value=0,
                step=500,
                key="f_bill",
            )

        with col2:

            address = st.text_input(
                "Property address",
                placeholder="House/plot, street, area or sector",
                key="f_address",
            )

            grid_label = st.selectbox(
                "Grid supply quality",
                list(GRID_OPTIONS.keys()),
                key="f_grid",
                help="Used to recommend On-Grid, Hybrid or Off-Grid.",
            )

            monthly_units = st.number_input(
                "Average monthly consumption (units)",
                min_value=0,
                step=50,
                key="f_units",
            )

        if monthly_bill > 0 and monthly_units > 0:

            st.info(
                f"Your average electricity rate is "
                f"Rs. {monthly_bill / monthly_units:,.2f} per unit."
            )

    st.write("")

    if st.button(
        "Save site assessment",
        type="primary",
        key="save_site",
        **BTN_FULL,
    ):

        problems = []

        if not ss["customer_name"].strip():
            problems.append("customer name")

        if not city.strip():
            problems.append("city")

        if not address.strip():
            problems.append("property address")

        if monthly_bill <= 0:
            problems.append("monthly bill")

        if monthly_units <= 0:
            problems.append("monthly consumption")

        if problems:

            st.error(
                "Please complete: " + ", ".join(problems) + "."
            )

        else:

            history = {}
            annual = monthly_units * 12
            tariff = monthly_bill / monthly_units
            bill_used = False

            if bill_result:
                bill_average = bill_result.get("average_monthly_consumption") or 0
                history = bill_result.get("monthly_consumption") or {}

                # Use the bill's month-by-month history only if the user
                # has not changed the average it produced.
                if (
                    history
                    and bill_average
                    and abs(monthly_units - bill_average) / bill_average <= 0.02
                ):
                    annual = bill_result.get("annual_consumption") or annual
                    bill_used = True
                else:
                    history = {}

                latest_units = bill_result.get("latest_units")
                latest_amount = bill_result.get("latest_bill_amount")

                if (
                    latest_units
                    and latest_amount
                    and abs(monthly_bill - latest_amount) < 1
                ):
                    tariff = latest_amount / latest_units

            previous_address = saved_info.get("address")

            ss["site_info"] = {
                "customer_name": ss["customer_name"].strip(),
                "city": city.strip(),
                "property_type": property_type,
                "address": address.strip(),
                "monthly_bill": int(monthly_bill),
                "monthly_units": int(monthly_units),
                "grid_reliability": GRID_OPTIONS[grid_label],
                "monthly_consumption": history,
                "annual_consumption": float(annual),
                "tariff": float(tariff),
                "bill_used": bill_used,
                "bill_filename": (
                    bill_file.name
                    if bill_file is not None
                    else saved_info.get("bill_filename", "")
                ),
            }

            if previous_address and previous_address != address.strip():
                ss["roof"] = {}
                ss["roof_draft"] = None
                ss["map_version"] += 1

            st.success("Site assessment saved successfully.")

    nav_row(
        back="Home",
        forward="Roof & Capacity",
        forward_disabled=not ss["site_info"],
    )


# =========================================================
# ROOF & CAPACITY
# =========================================================

def page_roof():

    page_header(
        "Roof & Capacity",
        "Find your property on the map, outline your roof and choose the "
        "panel type to see how much solar you can install.",
        step=2,
    )

    site_info = ss["site_info"]

    section_heading(
        "Property overview",
        "Details from your site assessment.",
    )

    property_overview(site_info)

    if not site_info:
        nav_row(back="Site Assessment")
        return

    saved_roof = ss["roof"]

    # ---- Panel type (from solar_catalog.xlsx RAG data) --------------------

    st.write("")

    section_heading(
        "Panel type & dimensions",
        "Loaded directly from solar_catalog.xlsx (catalog_items). Panel wattage and dimensions determine how many panels fit on your roof.",
    )

    catalog_panels = get_catalog_panels()
    if catalog_panels:
        panel_labels = [p["label"] for p in catalog_panels]
        panel_lookup = {p["label"]: p for p in catalog_panels}
    else:
        panel_labels = PANEL_TYPES
        panel_lookup = {
            name: {
                "label": name,
                "brand": name,
                "model": "",
                "power_w": float(roof_map.PANEL_SPECS[name]["wattage"]),
                "unit_price": 0.0,
                "currency": "PKR",
                "warranty_yrs": None,
                "rag_summary": "",
                "length_m": 2.278,
                "width_m": 1.134,
                "area_sqm": float(roof_map.PANEL_SPECS[name]["area_sqm"]),
            }
            for name in PANEL_TYPES
        }

    default_panel_label = saved_roof.get("panel_type", panel_labels[0])
    if default_panel_label not in panel_lookup:
        default_panel_label = panel_labels[0]
    ss.setdefault("r_panel", default_panel_label)
    ss.setdefault("r_usable", int(round(saved_roof.get("usable_factor", 0.80) * 100)))

    with st.container(border=True):

        col1, col2 = st.columns([1.3, 1.0])

        with col1:
            panel_type = st.selectbox(
                "Solar panel (from catalog)",
                panel_labels,
                key="r_panel",
            )
            selected_panel = panel_lookup[panel_type]

            d1, d2, d3 = st.columns(3)
            with d1:
                panel_wattage = st.number_input(
                    "Wattage (W)",
                    min_value=100.0,
                    max_value=1500.0,
                    value=float(selected_panel["power_w"]),
                    step=5.0,
                    key=f"r_watt_{panel_type}",
                )
            with d2:
                panel_length = st.number_input(
                    "Length (m)",
                    min_value=0.5,
                    max_value=3.5,
                    value=float(selected_panel["length_m"]),
                    step=0.01,
                    format="%.3f",
                    key=f"r_len_{panel_type}",
                )
            with d3:
                panel_width = st.number_input(
                    "Width (m)",
                    min_value=0.5,
                    max_value=2.5,
                    value=float(selected_panel["width_m"]),
                    step=0.01,
                    format="%.3f",
                    key=f"r_wid_{panel_type}",
                )

            panel_area_sqm = round(panel_length * panel_width, 3)
            spec = {
                "wattage": float(panel_wattage),
                "length_m": float(panel_length),
                "width_m": float(panel_width),
                "area_sqm": float(panel_area_sqm),
                "brand": selected_panel.get("brand", ""),
                "model": selected_panel.get("model", ""),
                "rag_summary": selected_panel.get("rag_summary", ""),
            }

        with col2:
            usable_pct = st.slider(
                "Usable share of roof area (%)",
                min_value=50,
                max_value=95,
                step=5,
                key="r_usable",
                help="Allows for walkways, tanks, stair covers, shade and edge setbacks.",
            )
            price_txt = (
                f"{selected_panel['currency']} {selected_panel['unit_price']:,.0f}/panel"
                if selected_panel.get("unit_price")
                else "—"
            )
            warranty_txt = (
                f"{selected_panel['warranty_yrs']} yrs"
                if selected_panel.get("warranty_yrs")
                else "—"
            )
            st.caption(
                f"**Module footprint:** {panel_length:.3f} m × {panel_width:.3f} m = {panel_area_sqm:.2f} m²  \n"
                f"**Catalog price:** {price_txt} · **Warranty:** {warranty_txt}"
            )
            if selected_panel.get("rag_summary"):
                st.info(f"**Catalog RAG info:** {selected_panel['rag_summary']}")

    # ---- Location ---------------------------------------------------------

    st.write("")

    section_heading(
        "Locate your property",
        "We search for the address from your site assessment. Change the text if the pin is in the wrong place.",
    )

    default_query = ", ".join(
        part for part in (site_info.get("address", ""), site_info.get("city", "")) if part
    )
    ss.setdefault("r_query", default_query)

    latitude = longitude = None
    zoom = 19
    geo_note = ""

    with st.container(border=True):

        query = st.text_input(
            "Location to show on the map",
            key="r_query",
        )

        geo = None
        geo_error = ""

        if query.strip():
            try:
                with st.spinner("Finding your location..."):
                    geo = cached_geocode(query.strip())
            except Exception as exc:
                geo_error = str(exc)

        if geo:
            latitude, longitude = geo["latitude"], geo["longitude"]
            geo_note = f"Matched: {geo['display_name']}"

            if geo.get("approximate"):
                zoom = 16
                st.warning(
                    "Only the area could be matched, not the exact address. "
                    "Zoom in and find your roof on the satellite view."
                )
        else:
            if geo_error:
                st.warning(f"Address search is unavailable right now ({geo_error}).")
            else:
                st.warning("That location could not be found. Try a nearby landmark, or enter coordinates.")

            col1, col2 = st.columns(2)

            ss.setdefault("r_lat", float(saved_roof.get("latitude", 30.3753)))
            ss.setdefault("r_lon", float(saved_roof.get("longitude", 69.3451)))

            latitude = col1.number_input(
                "Latitude",
                min_value=-90.0,
                max_value=90.0,
                format="%.6f",
                key="r_lat",
            )
            longitude = col2.number_input(
                "Longitude",
                min_value=-180.0,
                max_value=180.0,
                format="%.6f",
                key="r_lon",
            )

            zoom = 19 if saved_roof or (latitude, longitude) != (30.3753, 69.3451) else 6

        if geo_note:
            st.caption(geo_note)

    # ---- Roof outline -----------------------------------------------------

    st.write("")

    section_heading(
        "Outline your roof",
        "Use the polygon or rectangle tool at the top-left of the map, then click the first point to finish. "
        "Use the layers button to switch between satellite and street views.",
    )

    mode = st.radio(
        "How do you want to define the roof?",
        ["Draw on the map", "Enter roof area manually"],
        horizontal=True,
        key="r_mode",
    )

    polygon = None
    roof_area = 0.0

    if mode == "Draw on the map":

        with st.container(border=True):

            try:
                from streamlit_folium import st_folium
            except ImportError:
                st.error(
                    "The map component is not installed. Add `streamlit-folium` "
                    "to requirements.txt, or use the manual roof area option."
                )
                st_folium = None

            if st_folium is not None:

                # Build a fresh Folium map on every rerun (same pattern as the working
                # solar_pv_planner_app.py) so st_folium does not reload/reset the iframe
                # when a drawing is committed.
                input_map = roof_map.build_roof_map(
                    latitude,
                    longitude,
                    zoom=zoom,
                    polygon=saved_roof.get("polygon"),
                )

                folium_args = {
                    "key": f"roof_map_{ss['map_version']}",
                    "height": 520,
                }

                if "use_container_width" in inspect.signature(st_folium).parameters:
                    folium_args["use_container_width"] = True
                else:
                    folium_args["width"] = 1100

                map_state = st_folium(input_map, **folium_args) or {}
                drawings = map_state.get("all_drawings")
                last_drawing = map_state.get("last_active_drawing")

                poly_from_all = roof_map.drawings_to_polygon(drawings) if drawings else None
                poly_from_last = (
                    roof_map.drawings_to_polygon([last_drawing]) if last_drawing else None
                )

                if poly_from_all:
                    ss["roof_draft"] = poly_from_all
                elif poly_from_last:
                    ss["roof_draft"] = poly_from_last

                polygon = ss.get("roof_draft") or saved_roof.get("polygon")

                if not polygon:
                    st.caption("Draw your roof outline on the map to continue.")

            st.button(
                "Clear roof outline",
                key="clear_roof",
                on_click=clear_roof,
            )

        if polygon:
            roof_area = roof_map.polygon_area_sqm(polygon)

    else:

        with st.container(border=True):

            ss.setdefault("r_area", int(saved_roof.get("roof_area_sqm", 100)) or 100)

            roof_area = float(
                st.number_input(
                    "Roof area available (m²)",
                    min_value=0,
                    max_value=100000,
                    step=10,
                    key="r_area",
                )
            )

    # ---- Capacity result --------------------------------------------------

    st.write("")

    section_heading(
        "Available installation capacity",
        "Based on your roof outline, panel type and usable share.",
    )

    capacity = None

    if roof_area > 0:
        capacity = roof_map.calculate_capacity_from_area(
            roof_area,
            spec["wattage"],
            spec["area_sqm"],
            usable_pct / 100,
        )

    with st.container(border=True):

        if capacity:
            placed_panels = []
            if polygon:
                st.write("")
                ctrl1, ctrl2, ctrl3 = st.columns([1.2, 1.8, 1.0])
                with ctrl1:
                    panel_orient = st.radio(
                        "Panel orientation",
                        ["Portrait", "Landscape"],
                        horizontal=True,
                        key="r_orient",
                    )
                with ctrl2:
                    panel_angle = st.slider(
                        "Array rotation angle (°)",
                        min_value=0,
                        max_value=175,
                        step=5,
                        key="r_angle",
                        help="Rotate panels to align with your roof edge and fit more panels.",
                    )
                with ctrl3:
                    st.write("")
                    if st.button("Auto-optimize layout", key="r_auto_opt", **BTN_FULL):
                        best_o, best_a, _ = roof_map.find_best_panel_layout(
                            polygon,
                            panel_area=spec["area_sqm"],
                            step_deg=5,
                        )
                        ss["r_orient"] = best_o
                        ss["r_angle"] = int(best_a)
                        st.rerun()

                placed_panels = roof_map.place_panels_in_polygon(
                    polygon,
                    panel_area=spec["area_sqm"],
                    orientation=panel_orient,
                    rotation_deg=float(panel_angle),
                )
                placed_count = len(placed_panels)
                placed_kw = round(placed_count * spec["wattage"] / 1000.0, 2)
                capacity["maximum_panels"] = placed_count
                capacity["maximum_capacity_kw"] = placed_kw

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Selected Area", f"{capacity['roof_area_sqm']:,.1f} m²")
            col2.metric("Total Panels Placed", f"{capacity['maximum_panels']:,} Panels")
            col3.metric("System Capacity", f"{capacity['maximum_capacity_kw']:,.2f} kW")
            col4.metric("Selected Hardware", f"{panel_type} ({spec['wattage']:.0f} W)")

            if capacity["maximum_panels"] < 1:
                st.error("This area is too small for even one panel with the current orientation/angle. Try Auto-optimize layout.")
            elif polygon:
                st.write("")
                try:
                    from streamlit_folium import st_folium as _st_folium_layout
                    layout_map = roof_map.build_panel_layout_map(polygon, placed_panels)
                    layout_args = {
                        "key": f"layout_map_{ss['map_version']}_{ss.get('r_orient','P')}_{ss.get('r_angle',0)}_{len(placed_panels)}",
                        "height": 460,
                        "returned_objects": [],
                    }
                    if "use_container_width" in inspect.signature(_st_folium_layout).parameters:
                        layout_args["use_container_width"] = True
                    else:
                        layout_args["width"] = 1100
                    _st_folium_layout(layout_map, **layout_args)
                except Exception:
                    preview_img = roof_map.render_roof_panel_image(
                        polygon,
                        panel_area=spec["area_sqm"],
                        usable_area_factor=usable_pct / 100,
                        orientation=ss.get("r_orient", "Portrait"),
                        rotation_deg=float(ss.get("r_angle", 0)),
                    )
                    st.image(
                        preview_img,
                        caption=f"Estimated panel placement ({len(placed_panels)} panels)",
                        use_container_width=True,
                    )
        else:
            placeholder(
                "Your roof capacity will appear here",
                "Draw your roof on the map or enter the roof area to see "
                "how many panels fit.",
            )

    st.write("")

    if st.button(
        "Save roof and capacity",
        type="primary",
        key="save_roof",
        **BTN_FULL,
    ):

        if not capacity or capacity["maximum_panels"] < 1:
            st.error("Define a roof large enough for at least one panel first.")

        else:
            if polygon:
                latitude, longitude = roof_map.polygon_centroid(polygon)

            ss["roof"] = {
                **capacity,
                "latitude": float(latitude),
                "longitude": float(longitude),
                "polygon": [list(p) for p in polygon] if polygon else None,
                "panel_type": panel_type,
                "panel_brand": spec.get("brand", ""),
                "panel_model": spec.get("model", ""),
                "panel_wattage": spec["wattage"],
                "panel_length_m": spec.get("length_m", 2.278),
                "panel_width_m": spec.get("width_m", 1.134),
                "panel_area": spec["area_sqm"],
                "rag_summary": spec.get("rag_summary", ""),
                "usable_factor": usable_pct / 100,
                "source": "drawn on map" if polygon else "entered manually",
            }

            ss["design"] = {}
            ss["prediction_viewed"] = False

            st.success("Roof and capacity saved successfully.")

    nav_row(
        back="Site Assessment",
        forward="Solar Prediction",
        forward_disabled=not ss["roof"],
    )


# =========================================================
# SOLAR PREDICTION
# =========================================================

def page_prediction():

    page_header(
        "Solar Prediction",
        "Explore expected solar production, savings and the recommended system for your property.",
        step=3,
    )

    site_info = ss["site_info"]
    roof = ss["roof"]

    section_heading(
        "Property overview",
        "Property information used by the prediction system.",
    )

    property_overview(site_info)

    if not site_info:
        nav_row(back="Roof & Capacity")
        return

    if not roof:
        st.write("")
        st.info("Save your roof and capacity first so we know the location and available space.")
        st.button(
            "Go to Roof & Capacity",
            on_click=navigate,
            args=("Roof & Capacity",),
            key="pred_go_roof",
        )
        nav_row(back="Roof & Capacity")
        return

    roof_max = float(roof["maximum_capacity_kw"])
    annual_use = site_info.get("annual_consumption")

    # ---- Recommendation ---------------------------------------------------

    st.write("")

    recommendation = None

    if annual_use:
        try:
            recommendation = predict_backend.recommend_system(
                annual_consumption_kwh=annual_use,
                latitude=roof["latitude"],
                longitude=roof["longitude"],
                panel_type=roof["panel_type"],
                grid_reliability=site_info.get("grid_reliability", "reliable"),
                roof_max_capacity_kw=roof_max,
            )
        except Exception as exc:
            st.warning(f"A recommendation could not be calculated: {exc}")

    if recommendation:

        basis = (
            "your bill's usage history"
            if site_info.get("bill_used")
            else "the monthly usage you entered"
        )

        section_heading(
            "Recommended system",
            f"Sized from {basis} and your site's solar resource.",
        )

        with st.container(border=True):

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Minimum capacity",
                f"{recommendation['minimum_capacity_kw']:,.1f} kW",
                help="Capacity needed to cover about 100% of your yearly usage.",
            )
            col2.metric(
                "Recommended capacity",
                f"{recommendation['recommended_capacity_kw']:,.1f} kW",
            )
            col3.metric("Best system category", recommendation["system_label"])
            col4.metric(
                "Usage covered",
                f"{recommendation['expected_offset_pct']:,.0f}%",
            )

            for reason in recommendation["reasons"]:
                st.markdown(f'<p class="reason">• {reason}</p>', unsafe_allow_html=True)

        st.write("")

    # ---- Design choice ----------------------------------------------------

    section_heading(
        "Your system",
        "Start from the recommendation or choose your own capacity and category.",
    )

    saved_design = ss["design"]

    if saved_design.get("capacity_kw"):
        default_capacity = saved_design["capacity_kw"]
    elif recommendation:
        default_capacity = recommendation["recommended_capacity_kw"]
    else:
        default_capacity = roof_max

    default_capacity = float(min(max(default_capacity, 0.1), max(roof_max, 0.1)))

    if saved_design.get("system_type"):
        default_system = saved_design["system_type"]
    elif recommendation:
        default_system = recommendation["system_type"]
    else:
        default_system = "ongrid"

    ss.setdefault("p_capacity", default_capacity)
    ss.setdefault(
        "p_system",
        next(label for label, value in SYSTEM_OPTIONS.items() if value == default_system),
    )

    with st.container(border=True):

        col1, col2 = st.columns(2)

        with col1:
            capacity_kw = st.number_input(
                "System capacity (kW DC)",
                min_value=0.1,
                max_value=float(max(roof_max, 0.1)),
                step=0.5,
                key="p_capacity",
                help=f"Your roof fits up to {roof_max:,.2f} kW with {roof['panel_type']} panels.",
            )

        with col2:
            system_label = st.selectbox(
                "System category",
                list(SYSTEM_OPTIONS.keys()),
                key="p_system",
            )

    system_type = SYSTEM_OPTIONS[system_label]

    prediction, error = run_prediction(site_info, roof, capacity_kw, system_type)

    if error:
        st.error(error)
        nav_row(back="Roof & Capacity")
        return

    ss["design"] = {
        "capacity_kw": float(capacity_kw),
        "system_type": system_type,
    }
    ss["prediction_viewed"] = True

    # ---- Summary ----------------------------------------------------------

    st.write("")

    section_heading(
        "Solar performance summary",
        f"Forecast for {capacity_kw:,.1f} kW of {roof['panel_type']} panels, {system_label}.",
    )

    # Payback uses the real catalogue price of the equivalent system.
    payback_text = "—"
    payback_help = "Open Cost Estimation for a full itemised quotation."

    ref_panel, _panel_error = reference_panel()

    if ref_panel:
        panels = max(1, round(capacity_kw * 1000 / ref_panel["power_w"]))
        quote, _quote_error = quote_for(
            panels * ref_panel["power_w"] / 1000,
            panels,
            system_type,
            system_type != "ongrid",
        )

        if quote and prediction["annual_savings"] > 0:
            payback_text = f"{quote['total_cost'] / prediction['annual_savings']:,.1f} years"
            payback_help = "Catalogue total cost divided by estimated annual savings."

    with st.container(border=True):

        st.markdown(
            badge(
                "Estimated from limited data"
                if prediction["data_is_estimate"]
                else f"Data: {prediction['data_source']}",
                "pending" if prediction["data_is_estimate"] else "",
            ),
            unsafe_allow_html=True,
        )

        st.write("")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Annual generation",
            f"{prediction['annual_generation_kwh']:,.0f} kWh",
        )
        col2.metric(
            "Average monthly generation",
            f"{prediction['annual_generation_kwh'] / 12:,.0f} kWh",
        )
        col3.metric(
            "Annual savings",
            fmt_rs(prediction["annual_savings"]),
        )
        col4.metric("Payback period", payback_text, help=payback_help)

        if prediction["consumption_offset_pct"] is not None:
            st.caption(
                f"This system covers about {prediction['consumption_offset_pct']:,.0f}% "
                "of your yearly electricity usage."
            )

    # ---- Monthly chart ----------------------------------------------------

    st.write("")

    section_heading(
        "Monthly solar production",
        "Expected generation for each month"
        + (", compared with your usage." if consumption_series(site_info) else "."),
    )

    months = predict_backend.MONTHS
    generation = [prediction["monthly_generation"][m] for m in months]
    usage = consumption_series(site_info)

    with st.container(border=True):

        monthly_chart = go.Figure()

        monthly_chart.add_trace(
            go.Bar(
                x=[m[:3] for m in months],
                y=generation,
                name="Solar generation (kWh)",
                marker_color="#15966A",
                marker_line_width=0,
            )
        )

        if usage:
            monthly_chart.add_trace(
                go.Scatter(
                    x=[m[:3] for m in months],
                    y=usage,
                    name="Your usage (kWh)",
                    mode="lines+markers",
                    line=dict(color="#E0A02B", width=3),
                )
            )

        monthly_chart.update_layout(
            title="Monthly solar generation",
            yaxis_title="Energy (kWh)",
            legend=dict(orientation="h", y=-0.15),
        )

        style_figure(monthly_chart, 400)

        st.plotly_chart(monthly_chart, **PLOT_FULL)

    # ---- Daily chart ------------------------------------------------------

    st.write("")

    section_heading(
        "Daily generation profile",
        "Modelled output over a typical day (annual average).",
    )

    daily_data = pd.DataFrame(prediction["daily_profile"]).rename(
        columns={"hour": "Hour", "generation_kw": "Generation (kW)"}
    )

    with st.container(border=True):

        daily_chart = px.area(
            daily_data,
            x="Hour",
            y="Generation (kW)",
            title="Typical daily solar generation",
            labels={
                "Hour": "Hour of day",
                "Generation (kW)": "Generation (kW)",
            },
            color_discrete_sequence=["#15966A"],
        )

        style_figure(daily_chart, 350)

        st.plotly_chart(daily_chart, **PLOT_FULL)

    # ---- Savings ----------------------------------------------------------

    st.write("")

    section_heading("How savings are evaluated")

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.subheader("Electricity bill savings")

            st.write(
                f"Units used on site are valued at Rs. {prediction['tariff_used']:,.1f} each, "
                "and surplus power sent to the grid at "
                f"Rs. {prediction['export_rate_used']:,.1f} per unit."
                if system_type != "isolated"
                else f"All solar units you use are valued at Rs. {prediction['tariff_used']:,.1f} each."
            )

    with col2:

        with st.container(border=True):

            st.subheader("Investment recovery")

            st.write(
                "Payback is the catalogue price of the system divided by the "
                "estimated yearly savings. Open Cost Estimation to adjust the system."
            )

    with st.expander("Assumptions behind this forecast"):
        for assumption in prediction["assumptions"]:
            st.markdown(f"- {assumption}")

    nav_row(
        back="Roof & Capacity",
        forward="Cost Estimation",
        forward_disabled=not ss["design"],
    )


# =========================================================
# COST ESTIMATION
# =========================================================

def page_cost():

    page_header(
        "Cost Estimation",
        "Review the itemised quotation for your system. Change the number of panels "
        "or the system category and the quotation updates automatically.",
        step=4,
    )

    site_info = ss["site_info"]
    roof = ss["roof"]
    design = ss["design"]
    saved_cost = ss["cost_requirements"]

    section_heading(
        "Property overview",
        "Details used for the installation estimate.",
    )

    property_overview(site_info)

    if not (site_info and roof and design):
        st.write("")
        st.info("Complete the Solar Prediction step first so the quotation starts from your chosen system.")
        st.button(
            "Go to Solar Prediction",
            on_click=navigate,
            args=("Solar Prediction",),
            key="cost_go_prediction",
        )
        nav_row(back="Solar Prediction")
        return

    ref_panel, panel_error = reference_panel()

    if not ref_panel:
        st.write("")
        st.error(panel_error)
        nav_row(back="Solar Prediction")
        return

    panel_w = ref_panel["power_w"]

    # ---- Configuration ----------------------------------------------------

    st.write("")

    section_heading(
        "System configuration",
        "Start from your predicted system and adjust it to your needs.",
    )

    default_panels = saved_cost.get(
        "num_panels",
        max(1, round(design["capacity_kw"] * 1000 / panel_w)),
    )

    ss.setdefault("c_panels", int(default_panels))
    ss.setdefault(
        "c_system",
        next(
            label for label, value in SYSTEM_OPTIONS.items()
            if value == saved_cost.get("system_type", design["system_type"])
        ),
    )
    ss.setdefault(
        "c_install",
        saved_cost.get(
            "installation_type",
            PROPERTY_TO_INSTALLATION.get(site_info.get("property_type"), "Residential"),
        ),
    )

    with st.container(border=True):

        col1, col2 = st.columns(2)

        with col1:

            num_panels = st.number_input(
                "Number of panels",
                min_value=1,
                max_value=5000,
                step=1,
                key="c_panels",
                help=f"Catalogue panel: {ref_panel['brand']} {ref_panel['model']} ({panel_w:.0f} W).".strip(),
            )

            capacity_kw = num_panels * panel_w / 1000

            st.caption(
                f"{num_panels} × {panel_w:.0f} W = **{capacity_kw:,.2f} kW** DC "
                f"(your roof fits about {roof['maximum_capacity_kw']:,.2f} kW)."
            )

            if capacity_kw > roof["maximum_capacity_kw"] * 1.001:
                st.warning(
                    "This is more than the roof capacity estimated earlier. "
                    "Check that there is enough space."
                )

        with col2:

            system_label = st.selectbox(
                "System category",
                list(SYSTEM_OPTIONS.keys()),
                key="c_system",
            )

            system_type = SYSTEM_OPTIONS[system_label]

            battery_required = st.checkbox(
                "Include battery module",
                value=system_type != "ongrid",
                disabled=system_type != "hybrid",
                help="Off-Grid always includes batteries; On-Grid has none.",
            )

            st.selectbox(
                "Installation type",
                ["Residential", "Commercial", "Industrial"],
                key="c_install",
            )

    installation_type = ss["c_install"]

    # ---- Quotation --------------------------------------------------------

    st.write("")

    section_heading(
        "Itemised quotation",
        "Products and prices come from the supplier catalogue.",
    )

    quote, quote_error = quote_for(capacity_kw, num_panels, system_type, battery_required)

    if quote_error:
        st.error(quote_error)
        st.caption("Adjust the number of panels or the system category to continue.")
        nav_row(back="Solar Prediction")
        return

    currency = quote.get("currency", "PKR")

    rows = [
        {
            "Item": component["category"],
            "Product": " ".join(
                part for part in (component["brand"], component["model"]) if part
            ),
            "Qty": fmt_qty(component["quantity"]),
            "Unit": component["unit"],
            f"Unit price ({currency})": f"{component['unit_price']:,.0f}",
            f"Subtotal ({currency})": f"{component['subtotal']:,.0f}",
        }
        for component in quote["components"]
    ]

    quote_df = pd.DataFrame(rows)

    with st.container(border=True):

        st.dataframe(quote_df, hide_index=True, **DF_FULL)

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Subtotal", fmt_rs(quote["subtotal"]))
        col2.metric(f"Tax ({quote['tax_rate_pct']:g}%)", fmt_rs(quote["tax"]))
        col3.metric("Total estimate", fmt_rs(quote["total_cost"]))
        col4.metric("Quote valid for", f"{quote['quote_valid_days']} days")

        with st.expander("Notes and engineering checks"):
            for warning in quote["warnings"]:
                st.markdown(f"- {warning}")

    # ---- Savings & payback ------------------------------------------------

    st.write("")

    section_heading(
        "Savings and payback",
        "Forecast for exactly this configuration.",
    )

    prediction, prediction_error = run_prediction(
        site_info, roof, quote["actual_capacity_kw"], system_type
    )

    with st.container(border=True):

        if prediction_error:
            st.warning(prediction_error)
            payback = None
        else:
            payback = (
                quote["total_cost"] / prediction["annual_savings"]
                if prediction["annual_savings"] > 0
                else None
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Annual generation",
                f"{prediction['annual_generation_kwh']:,.0f} kWh",
            )
            col2.metric("Annual savings", fmt_rs(prediction["annual_savings"]))
            col3.metric(
                "Payback period",
                f"{payback:,.1f} years" if payback else "—",
            )

    # ---- AI explanation ---------------------------------------------------

    st.write("")

    section_heading(
        "AI explanation",
        "A plain-language summary of this quotation, written from the catalogue data.",
    )

    explanation_sig = f"{num_panels}|{system_type}|{battery_required}|{quote['total_cost']}"

    with st.container(border=True):

        if st.button("Explain this quotation", key="explain_quote"):
            with st.spinner("Writing the explanation..."):
                ss["quote_explanation"] = {
                    "sig": explanation_sig,
                    "text": quote_backend.generate_quote_explanation(
                        quote,
                        groq_api_key=get_groq_key() or None,
                    ),
                }

        explanation = ss.get("quote_explanation", {})

        if explanation.get("sig") == explanation_sig:
            st.markdown(explanation["text"])
        else:
            st.caption("Click the button to generate an explanation for the current configuration.")

    # ---- Save / download --------------------------------------------------

    st.write("")

    if st.button(
        "Save system requirements",
        type="primary",
        key="save_cost",
        **BTN_FULL,
    ):

        ss["cost_requirements"] = {
            "num_panels": int(num_panels),
            "capacity_kw": quote["actual_capacity_kw"],
            "system_type": system_type,
            "battery_required": bool(battery_required),
            "installation_type": installation_type,
            "total_cost": quote["total_cost"],
            "quote": quote,
        }

        st.success("System requirements saved successfully.")

    st.write("")

    section_heading(
        "Quotation summary",
        "Download the itemised quotation as a PDF file.",
    )

    saved = ss["cost_requirements"]

    if saved and saved.get("quote"):

        saved_quote = saved["quote"]

        customer = site_info.get("customer_name", ss["customer_name"])
        property_text = f"{site_info.get('address', '')}, {site_info.get('city', '')}"

        export_rows = [
            {
                "Customer": customer,
                "Property": property_text,
                "Item": component["category"],
                "Product": " ".join(
                    part for part in (component["brand"], component["model"]) if part
                ),
                "Quantity": component["quantity"],
                "Unit": component["unit"],
                "Unit price": component["unit_price"],
                "Subtotal": component["subtotal"],
            }
            for component in saved_quote["components"]
        ]

        for label, value in (
            ("Subtotal", saved_quote["subtotal"]),
            (f"Tax ({saved_quote['tax_rate_pct']:g}%)", saved_quote["tax"]),
            ("TOTAL", saved_quote["total_cost"]),
        ):
            export_rows.append(
                {
                    "Customer": customer,
                    "Property": property_text,
                    "Item": label,
                    "Subtotal": value,
                }
            )

        with st.container(border=True):

            st.write(f"**Prepared for:** {customer}")
            st.write(f"**Property:** {property_text}")
            st.write(
                f"**System:** {saved['num_panels']} panels, "
                f"{saved['capacity_kw']:,.2f} kW, "
                f"{next(l for l, v in SYSTEM_OPTIONS.items() if v == saved['system_type'])}"
            )
            st.write(f"**Total estimate:** {fmt_rs(saved['total_cost'])}")

            sys_label = next(l for l, v in SYSTEM_OPTIONS.items() if v == saved["system_type"])
            pdf_bytes = quote_backend.generate_quote_pdf(
                saved_quote,
                customer_name=customer,
                property_address=property_text,
                system_label=sys_label,
            )
            st.download_button(
                "Download quotation summary (PDF)",
                data=pdf_bytes,
                file_name="SolarAI_Quotation.pdf",
                mime="application/pdf",
                type="primary",
                **BTN_FULL,
            )

            if (
                saved.get("num_panels") != int(num_panels)
                or saved.get("system_type") != system_type
            ):
                st.caption("The saved quotation differs from the configuration above. Save again to update it.")

    else:

        st.info(
            "Save your system requirements first to generate the quotation summary."
        )

    nav_row(
        back="Solar Prediction",
    )


# =========================================================
# ROUTER
# =========================================================

PAGE_FUNCTIONS = {
    "Home": page_home,
    "Site Assessment": page_site,
    "Roof & Capacity": page_roof,
    "Solar Prediction": page_prediction,
    "Cost Estimation": page_cost,
}

PAGE_FUNCTIONS[page]()

footer()
