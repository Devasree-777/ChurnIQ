import html
import hashlib
import hmac
import os
import sqlite3
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.risk_classification import classify_churn_risk
from src.retention_recommendations import get_retention_recommendations
from src.shap_explanation import explain_customer


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="ChurnIQ | Customer Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent

DEMO_USERNAME = "admin"
DEMO_PASSWORD = "ChurnIQ@123"
AUTH_DB = BASE_DIR / "users.db"


# =====================================================
# LOGIN AND ACCOUNT FUNCTIONS
# =====================================================

def _password_hash(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        200_000,
    ).hex()


def init_auth_db() -> None:
    with sqlite3.connect(AUTH_DB) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                username TEXT PRIMARY KEY,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                role TEXT NOT NULL
            )
            """
        )

        row = conn.execute(
            "SELECT username FROM users WHERE username = ?",
            (DEMO_USERNAME,),
        ).fetchone()

        if row is None:
            salt = os.urandom(16)
            conn.execute(
                "INSERT INTO users VALUES (?, ?, ?, ?)",
                (
                    DEMO_USERNAME,
                    _password_hash(DEMO_PASSWORD, salt),
                    salt.hex(),
                    "Admin",
                ),
            )


def create_analyst_account(username: str, password: str):
    username = username.strip()

    if len(username) < 3 or len(password) < 8:
        return (
            False,
            "Use a username with at least 3 characters and a password with at least 8 characters.",
        )

    if username.lower() == DEMO_USERNAME:
        return False, "That username is reserved."

    salt = os.urandom(16)

    try:
        with sqlite3.connect(AUTH_DB) as conn:
            conn.execute(
                "INSERT INTO users VALUES (?, ?, ?, ?)",
                (
                    username,
                    _password_hash(password, salt),
                    salt.hex(),
                    "Analyst",
                ),
            )

        return True, "Account created. You can now sign in."

    except sqlite3.IntegrityError:
        return False, "That username is already registered."


def authenticate_user(username: str, password: str):
    with sqlite3.connect(AUTH_DB) as conn:
        row = conn.execute(
            """
            SELECT password_hash, salt, role
            FROM users
            WHERE username = ?
            """,
            (username.strip(),),
        ).fetchone()

    if row is None:
        return None

    stored_hash, salt_hex, role = row

    attempted = _password_hash(
        password,
        bytes.fromhex(salt_hex),
    )

    return role if hmac.compare_digest(attempted, stored_hash) else None


init_auth_db()


# =====================================================
# THEME AND CONFIGURATION
# =====================================================

PLUM = "#5145CD"
PURPLE = "#7668E8"
TEAL = "#0F8B83"
INK = "#243047"
LINE = "#E4E9F2"

STATUS_COLORS = {
    "Active": TEAL,
    "Churned": PLUM,
}

LOW_MAX = 0.40
HIGH_MIN = 0.70


# =====================================================
# DATASET FUNCTIONS
# =====================================================

DATA_FILES = {
    "Telecom": (
        "datasets/telecom_churn_cleaned.csv",
        "Churn",
    ),
    "E-commerce": (
        "datasets/ecommerce_churn_cleaned.csv",
        "ChurnStatus",
    ),
    "Banking": (
        "datasets/banking_churn_cleaned.csv",
        "Exited",
    ),
}

INDUSTRY_KEYS = {
    "Telecom": "telecom",
    "E-commerce": "ecommerce",
    "Banking": "banking",
}


def churn_boolean(series):
    if not pd.api.types.is_numeric_dtype(series):
        return series.astype(str).str.strip().str.lower().isin(
            ["yes", "1", "true", "exited"]
        )

    return (
        pd.to_numeric(series, errors="coerce")
        .fillna(0)
        .astype(int)
        .eq(1)
    )


@st.cache_data
def load_industry_data(industry):
    file_name, target = DATA_FILES[industry]
    file_path = BASE_DIR / file_name

    if not file_path.exists():
        return None, target

    data = pd.read_csv(file_path)

    if target not in data.columns:
        return None, target

    data["Status"] = np.where(
        churn_boolean(data[target]),
        "Churned",
        "Active",
    )

    return data, target


def get_dataset(industry):
    data, target = load_industry_data(industry)

    if data is None:
        st.warning(
            "Cleaned dataset not found. Check your datasets folder."
        )

    return data, target


def numeric_features(data, target):
    return [
        column
        for column in data.select_dtypes(include="number").columns
        if column != target
    ]


def categorical_features(data, target):
    return [
        column
        for column in data.columns
        if column not in (target, "Status")
        and (
            not pd.api.types.is_numeric_dtype(data[column])
            or data[column].nunique() <= 8
        )
    ]


# =====================================================
# UI HELPER FUNCTIONS
# =====================================================

def show_kpi(label, value, note):
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_header(title, description):
    st.markdown(
        f"""
        <h1>{title}</h1>
        <p class="subtle">{description}</p>
        """,
        unsafe_allow_html=True,
    )


def risk_style(risk_level):
    text = str(risk_level).lower()

    if "high" in text:
        return "high"

    if "medium" in text or "moderate" in text:
        return "medium"

    return "low"


def style_fig(fig, height=340):
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=50, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="DM Sans, sans-serif",
            color=INK,
        ),
        title_font=dict(
            family="Manrope, sans-serif",
            size=16,
        ),
        legend=dict(
            orientation="h",
            y=-0.18,
            title_text="",
        ),
    )

    fig.update_xaxes(
        gridcolor=LINE,
        zeroline=False,
    )

    fig.update_yaxes(
        gridcolor=LINE,
        zeroline=False,
    )

    return fig


def show_chart(fig, height=340):
    st.plotly_chart(
        style_fig(fig, height),
        use_container_width=True,
    )


def status_donut(active, churned):
    fig = px.pie(
        names=["Active", "Churned"],
        values=[active, churned],
        hole=0.62,
        color=["Active", "Churned"],
        color_discrete_map=STATUS_COLORS,
        title="Customer status",
    )

    fig.update_traces(
        textinfo="percent+label",
        textfont_size=13,
    )

    fig.update_layout(showlegend=False)

    return fig


def churn_rate_bar(data, column):
    rate = (
        data.groupby(data[column].astype(str))["Status"]
        .apply(lambda values: (values == "Churned").mean() * 100)
        .reset_index(name="Churn rate (%)")
    )

    rate.columns = [column, "Churn rate (%)"]

    fig = px.bar(
        rate,
        x=column,
        y="Churn rate (%)",
        text=rate["Churn rate (%)"].round(1).astype(str) + "%",
        title=f"Churn rate by {column}",
    )

    fig.update_traces(
        marker_color=PLUM,
        textposition="outside",
    )

    fig.update_yaxes(
        range=[
            0,
            max(rate["Churn rate (%)"].max() * 1.2, 5),
        ]
    )

    return fig


def status_box(data, feature):
    fig = px.box(
        data,
        x="Status",
        y=feature,
        color="Status",
        color_discrete_map=STATUS_COLORS,
        title=f"{feature} by customer status",
    )

    fig.update_layout(showlegend=False)

    return fig


def average_bar(data, feature):
    avg = (
        data.groupby("Status")[feature]
        .mean()
        .reset_index()
    )

    fig = px.bar(
        avg,
        x="Status",
        y=feature,
        color="Status",
        color_discrete_map=STATUS_COLORS,
        text=avg[feature].round(2),
        title=f"Average {feature}",
    )

    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False)

    return fig, avg


def churn_gauge(probability):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={
                "suffix": "%",
                "valueformat": ".1f",
                "font": {
                    "family": "Manrope, sans-serif",
                    "size": 44,
                    "color": PLUM,
                },
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickcolor": "#9A93A0",
                },
                "bar": {
                    "color": PLUM,
                    "thickness": 0.28,
                },
                "bgcolor": "white",
                "borderwidth": 0,
                "steps": [
                    {
                        "range": [0, LOW_MAX * 100],
                        "color": "#DCFCE7",
                    },
                    {
                        "range": [LOW_MAX * 100, HIGH_MIN * 100],
                        "color": "#FEF3C7",
                    },
                    {
                        "range": [HIGH_MIN * 100, 100],
                        "color": "#FEE2E2",
                    },
                ],
            },
        )
    )

    fig.update_layout(
        height=270,
        margin=dict(l=25, r=25, t=25, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="DM Sans, sans-serif",
            color=INK,
        ),
    )

    return fig


# =====================================================
# CHURNIQ PROFESSIONAL LIGHT DESIGN
# =====================================================

st.markdown(
    """
    <style>
    @import url(
        'https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap'
    );

    :root {
        --plum: #5145CD;
        --plum-btn: #5145CD;
        --purple: #7668E8;
        --teal: #0F8B83;
        --teal-soft: #DDF5F2;
        --sidebar: #17233B;
        --canvas: #F4F7FB;
        --card: #FFFFFF;
        --line: #E4E9F2;
        --ink: #243047;
        --muted: #64748B;
        --heading: #17233B;
    }

    .stApp {
        font-family: 'DM Sans', sans-serif;
        background: var(--canvas);
        color: var(--ink);
    }

    .block-container {
        max-width: 1500px;
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
    }

    [data-testid="stSidebar"] {
        background: var(--sidebar);
    }

    [data-testid="stSidebar"] * {
        color: #F8F3FA;
    }

    [data-testid="stSidebar"] hr {
        border-color: #34435F;
    }

    [data-testid="stSidebar"] div[data-baseweb="select"] > div {
        background: rgba(255, 255, 255, 0.08);
        border-color: #34435F;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label {
        padding: 0.42rem 0.65rem;
        border-radius: 8px;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: rgba(255, 255, 255, 0.07);
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: rgba(20, 184, 166, 0.20);
    }

    [data-testid="stSidebar"] .stButton > button {
        background: transparent;
        border: 1px solid #34435F;
    }

    [data-testid="stSidebar"] .stButton > button:hover {
        border-color: var(--teal);
        background: rgba(20, 184, 166, 0.10);
    }

    h1, h2, h3 {
        font-family: 'Manrope', sans-serif !important;
        color: var(--heading) !important;
    }

    h1 {
        font-size: 2rem !important;
        font-weight: 800 !important;
    }

    h2 {
        font-size: 1.4rem !important;
    }

    .subtle {
        color: var(--muted);
        font-size: 0.92rem;
    }

    .hero {
        background: linear-gradient(
            115deg,
            #17233B,
            #293B62 58%,
            #0F766E 145%
        );
        border-radius: 13px;
        padding: 1.7rem 1.9rem;
        margin-bottom: 1.3rem;
    }

    .hero h1 {
        color: white !important;
        margin: 0 0 0.3rem 0;
    }

    .hero p {
        color: #E8EEF8 !important;
        margin: 0;
    }

    .kpi-card {
        background: var(--card);
        border: 1px solid var(--line);
        border-top: 3px solid var(--teal);
        border-radius: 10px;
        padding: 1rem 1.1rem;
        min-height: 108px;
    }

    .kpi-label {
        font-size: 0.8rem;
        font-weight: 600;
        color: var(--muted);
    }

    .kpi-value {
        font-family: 'Manrope', sans-serif;
        font-size: 1.75rem;
        font-weight: 800;
        color: var(--plum);
        margin-top: 0.2rem;
    }

    .kpi-note {
        font-size: 0.78rem;
        color: #64748B;
    }

    div[data-testid="stForm"],
    div[data-testid="stMetric"] {
        background: var(--card);
        border: 1px solid var(--line);
        border-radius: 11px;
        padding: 1rem;
    }

    .risk-badge {
        display: inline-block;
        padding: 0.4rem 1.1rem;
        border-radius: 999px;
        font-weight: 800;
        font-size: 1rem;
    }

    .risk-low {
        background: #DCFCE7;
        color: #166534;
    }

    .risk-medium {
        background: #FEF3C7;
        color: #92400E;
    }

    .risk-high {
        background: #FEE2E2;
        color: #991B1B;
    }

    .result-label {
        color: var(--muted);
        font-size: 0.82rem;
        font-weight: 600;
        margin: 0.9rem 0 0.35rem 0;
    }

    .result-value {
        font-family: 'Manrope', sans-serif;
        font-size: 1.25rem;
        font-weight: 700;
        color: var(--heading);
    }

    .rec-card {
        background: var(--card);
        border: 1px solid var(--line);
        border-left: 5px solid var(--teal);
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.65rem;
    }

    .stButton > button,
    .stFormSubmitButton > button {
        background: var(--plum-btn);
        color: white !important;
        border: 1px solid var(--plum-btn);
        border-radius: 8px;
        font-weight: 700;
        min-height: 2.6rem;
    }

    .stButton > button:hover,
    .stFormSubmitButton > button:hover {
        background: #4035B5;
        border-color: #4035B5;
    }

    .stButton > button:focus-visible,
    .stFormSubmitButton > button:focus-visible {
        outline: 2px solid var(--teal);
        outline-offset: 2px;
    }

    .stTabs [aria-selected="true"] {
        color: var(--plum) !important;
    }

    .stTabs [data-baseweb="tab-highlight"] {
        background-color: var(--teal);
    }

    div[data-testid="stAlert"] {
        border-radius: 9px;
    }

    footer, #MainMenu {
        visibility: hidden;
    }
    /* FIX TEXT VISIBILITY */

.stApp p,
.stApp span,
.stApp label,
.stApp li,
.stApp .stMarkdown {
    color: #243047;
}

[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p {
    color: #243047 !important;
    font-weight: 600 !important;
    opacity: 1 !important;
}

.js-plotly-plot .gtitle,
.js-plotly-plot .xtick text,
.js-plotly-plot .ytick text,
.js-plotly-plot .xtitle,
.js-plotly-plot .ytitle,
.js-plotly-plot .legendtext {
    fill: #243047 !important;
    color: #243047 !important;
    opacity: 1 !important;
}

[data-testid="stCaptionContainer"] {
    color: #475569 !important;
    opacity: 1 !important;
}
    </style>
    """,
    unsafe_allow_html=True,
)
# =====================================================
# LOGIN PAGE
# =====================================================

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if not st.session_state.authenticated:

    st.markdown(
        """
        
        [data-testid="stSidebar"],
        [data-testid="collapsedControl"] {
            display: none;
        }

        .stApp {
            background: linear-gradient(
                135deg,
                #17233B 0%,
                #293B62 58%,
                #0F766E 135%
            );
        }

        div[data-testid="stForm"] {
            padding: 1.6rem;
            border: none;
            box-shadow: 0 20px 55px rgba(0, 0, 0, 0.20);
        }

        .login-brand {
            font-family: 'Manrope', sans-serif;
            font-size: 2.4rem;
            font-weight: 800;
           <style> color: white;
            text-align: center;
            margin-top: 6vh;
        }

        .login-brand span {
            color: #2DD4BF;
        }

        .login-tag {
            text-align: center;
            color: #E1EAF5;
            margin: 0.2rem 0 1.5rem 0;
        }

        .login-hint {
            text-align: center;
            color: #E1EAF5;
            font-size: 0.85rem;
            margin-top: 1rem;
        }

/* ===== ChurnIQ: Improve text visibility ===== */

/* Main application text */
.stApp,
.stApp p,
.stApp span,
.stApp li {
    color: #263247;
}

/* Main headings */
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4 {
    color: #172554 !important;
    font-weight: 700 !important;
}

/* Descriptions and captions */
.stCaption,
[data-testid="stCaptionContainer"] {
    color: #475569 !important;
}

/* Input labels */
.stApp label,
.stApp [data-testid="stWidgetLabel"] p {
    color: #1E293B !important;
    font-weight: 600 !important;
}

/* Metrics */
[data-testid="stMetricLabel"] {
    color: #334155 !important;
}

[data-testid="stMetricValue"] {
    color: #172554 !important;
    font-weight: 700 !important;
}

/* Plotly chart titles, axis labels and legends */
.js-plotly-plot .plotly .gtitle,
.js-plotly-plot .plotly .xtitle,
.js-plotly-plot .plotly .ytitle,
.js-plotly-plot .plotly .xtick text,
.js-plotly-plot .plotly .ytick text,
.js-plotly-plot .plotly .legend text,
.js-plotly-plot .plotly .infolayer text {
    fill: #263247 !important;
    color: #263247 !important;
}

/* Sidebar text */
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: #F8FAFC !important;
}

        </style>
        """,
        unsafe_allow_html=True,
    )

    _, centre, _ = st.columns([1, 1.1, 1])

    with centre:

        st.markdown(
            """
            <div class="login-brand">
                ◈ Churn<span>IQ</span>
            </div>

            <div class="login-tag">
                Find out who may leave, why, and what to do about it.
            </div>
            """,
            unsafe_allow_html=True,
        )

        login_tab, signup_tab = st.tabs(
            ["Sign in", "Create account"]
        )

        with login_tab:

            with st.form("login_form"):

                st.subheader("Welcome back")

                username = st.text_input(
                    "Username",
                    placeholder="Enter your username",
                    key="login_username",
                )

                password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Enter your password",
                    key="login_password",
                )

                login_button = st.form_submit_button(
                    "Sign in",
                    use_container_width=True,
                )

            if login_button:

                role = authenticate_user(username, password)

                if role:

                    st.session_state.authenticated = True
                    st.session_state.username = username.strip()
                    st.session_state.role = role

                    st.rerun()

                else:
                    st.error(
                        "Incorrect username or password. Please try again."
                    )

        with signup_tab:

            with st.form("signup_form"):

                st.subheader("Create your account")

                new_username = st.text_input(
                    "Username",
                    placeholder="Choose a username",
                    key="signup_username",
                )

                new_password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="At least 8 characters",
                    key="signup_password",
                )

                confirm_password = st.text_input(
                    "Confirm password",
                    type="password",
                    placeholder="Enter your password again",
                    key="signup_confirm_password",
                )

                signup_button = st.form_submit_button(
                    "Create account",
                    use_container_width=True,
                )

            if signup_button:

                if new_password != confirm_password:
                    st.error("The passwords do not match.")

                else:
                    success, message = create_analyst_account(
                        new_username,
                        new_password,
                    )

                    if success:
                        st.success(message)
                    else:
                        st.error(message)

        st.markdown(
            f"""
            <div class="login-hint">
                Demo administrator: {DEMO_USERNAME}
                &nbsp; | &nbsp;
                Password: {DEMO_PASSWORD}
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.stop()


# =====================================================
# LOAD MACHINE LEARNING MODELS
# =====================================================

@st.cache_resource
def load_models():

    return {
        "Telecom": joblib.load(
            BASE_DIR / "models/logistic_regression_telecom.pkl"
        ),

        "E-commerce": joblib.load(
            BASE_DIR / "models/logistic_regression_ecommerce.pkl"
        ),

        "Banking": joblib.load(
            BASE_DIR / "models/random_forest_banking.pkl"
        ),
    }


try:
    models = load_models()

except Exception as error:
    st.error(
        f"Unable to load trained models: {error}"
    )
    st.stop()


# =====================================================
# SIDEBAR NAVIGATION
# =====================================================

PAGES = {
    "Executive Summary": "📊",
    "Demographics": "👥",
    "Churn Analysis": "📉",
    "Revenue Analysis": "💰",
    "Churn Insights": "🔎",
    "Customer Prediction": "🎯",
}



with st.sidebar:

    # ==========================================
    # CHURNIQ BRAND
    # ==========================================

    st.markdown("## ◈ ChurnIQ")
    st.caption("Customer intelligence platform")

    st.divider()

    # ==========================================
    # WORKSPACE NAVIGATION
    # ==========================================

    st.markdown("**WORKSPACE**")

    page = st.radio(
        "Workspace",
        list(PAGES),
        format_func=lambda selected: (
            f"{PAGES[selected]}  {selected}"
        ),
        label_visibility="collapsed",
    )

    st.divider()

    # ==========================================
    # INDUSTRY MODEL SELECTION
    # ==========================================

    
    # INDUSTRY MODEL

    st.markdown("""
    <style>
    /* Main selectbox */
    .st-key-industry_selector [data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        border: 1px solid #D1D5DB !important;
        border-radius: 8px !important;
    }

    /* Selected industry text */
    .st-key-industry_selector [data-baseweb="select"] * {
        color: #111827 !important;
    }

    /* Dropdown menu background */
    div[data-baseweb="popover"] [data-baseweb="menu"] {
        background-color: #FFFFFF !important;
    }

    /* Dropdown options */
    div[data-baseweb="popover"] [role="option"] {
        background-color: #FFFFFF !important;
        color: #111827 !important;
    }

    /* Hover effect */
    div[data-baseweb="popover"] [role="option"]:hover {
        background-color: #F1F5F9 !important;
        color: #111827 !important;
    }

    /* Selected option */
    div[data-baseweb="popover"] [aria-selected="true"] {
        background-color: #EDEBFF !important;
        color: #111827 !important;
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown("**INDUSTRY MODEL**")

    industry = st.selectbox(
        "Choose business sector",
        ["Telecom", "E-commerce", "Banking"],
        key="industry_selector",
        label_visibility="collapsed",
    )

    st.caption(f"Selected model: {industry} Churn Prediction")


    st.divider()

    # ==========================================
    # USER ACCOUNT
    # ==========================================

    st.markdown("**ACCOUNT**")

    st.caption(
        f"Signed in as {st.session_state.get('username', 'User')}"
    )

    st.caption(
        f"Role: {st.session_state.get('role', 'Analyst')}"
    )

    if st.button(
        "Log out",
        use_container_width=True,
    ):

        st.session_state.authenticated = False
        st.session_state.pop("username", None)
        st.session_state.pop("role", None)

        st.rerun()


# =====================================================
# EXECUTIVE SUMMARY
# =====================================================

if page == "Executive Summary":

    st.markdown(
        f"""
        <div class="hero">
            <h1>Customer churn overview</h1>

            <p>
                Retention health of your {industry.lower()} customers:
                who stayed, who left, and where churn concentrates.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    data, target = get_dataset(industry)

    if data is not None:

        total = len(data)

        churned = int(
            (data["Status"] == "Churned").sum()
        )

        active = total - churned

        rate = (
            churned / total * 100
            if total
            else 0
        )

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            show_kpi(
                "Total customers",
                f"{total:,}",
                industry,
            )

        with c2:
            show_kpi(
                "Churned customers",
                f"{churned:,}",
                "Customers who left",
            )

        with c3:
            show_kpi(
                "Active customers",
                f"{active:,}",
                "Customers retained",
            )

        with c4:
            show_kpi(
                "Churn rate",
                f"{rate:.1f}%",
                "Share of customers lost",
            )

        st.write("")

        left, right = st.columns([1, 1.4])

        with left:
            show_chart(
                status_donut(active, churned),
                height=360,
            )

        with right:

            categories = categorical_features(
                data,
                target,
            )

            preferred = [
                column
                for column in [
                    "Contract",
                    "PreferredCategory",
                    "Geography",
                    "NumOfProducts",
                    "InternetService",
                ]
                if column in categories
            ]

            segment = (
                preferred[0]
                if preferred
                else (
                    categories[0]
                    if categories
                    else None
                )
            )

            if segment:
                show_chart(
                    churn_rate_bar(data, segment),
                    height=360,
                )

            else:
                st.info(
                    "No categorical field available for a segment chart."
                )

        st.subheader("Dataset preview")

        st.dataframe(
            data.drop(columns="Status").head(8),
            use_container_width=True,
            hide_index=True,
        )


# =====================================================
# DEMOGRAPHICS
# =====================================================

elif page == "Demographics":

    page_header(
        "Demographics",
        "See who your customers are and how churn differs between groups.",
    )

    data, target = get_dataset(industry)

    if data is not None:

        columns = [
            column
            for column in [
                "Gender",
                "gender",
                "SeniorCitizen",
                "Geography",
                "CityTier",
                "Age",
            ]
            if column in data.columns
        ]

        if columns:

            selected = st.selectbox(
                "Customer attribute",
                columns,
            )

            plot_data = data.copy()

            if plot_data[selected].nunique() <= 10:
                plot_data[selected] = (
                    plot_data[selected].astype(str)
                )

            fig = px.histogram(
                plot_data,
                x=selected,
                color="Status",
                barmode="group",
                color_discrete_map=STATUS_COLORS,
                title=f"Customers by {selected}",
            )

            left, right = st.columns(2)

            with left:
                show_chart(fig)

            with right:

                if data[selected].nunique() <= 10:
                    show_chart(
                        churn_rate_bar(data, selected)
                    )

                else:
                    show_chart(
                        status_box(data, selected)
                    )

        else:
            st.info(
                "No demographic fields found in this dataset."
            )


# =====================================================
# CHURN ANALYSIS
# =====================================================

elif page == "Churn Analysis":

    page_header(
        "Churn analysis",
        "Review how churn varies across customer groups and behaviours.",
    )

    data, target = get_dataset(industry)

    if data is not None:

        churned = int(
            (data["Status"] == "Churned").sum()
        )

        active = len(data) - churned

        top_left, top_right = st.columns([1, 1.4])

        with top_left:
            show_chart(
                status_donut(active, churned),
                height=340,
            )

        categories = categorical_features(
            data,
            target,
        )

        with top_right:

            if categories:

                category = st.selectbox(
                    "Compare churn rate by",
                    categories,
                )

                show_chart(
                    churn_rate_bar(data, category),
                    height=300,
                )

            else:
                st.info(
                    "No categorical field available."
                )

        numeric_columns = numeric_features(
            data,
            target,
        )

        if numeric_columns:

            st.subheader(
                "Behaviour of active vs churned customers"
            )

            feature = st.selectbox(
                "Numeric feature",
                numeric_columns,
            )

            left, right = st.columns(2)

            with left:

                fig, _ = average_bar(
                    data,
                    feature,
                )

                show_chart(fig)

            with right:
                show_chart(
                    status_box(data, feature)
                )


# =====================================================
# REVENUE ANALYSIS
# =====================================================

elif page == "Revenue Analysis":

    page_header(
        "Revenue analysis",
        "Explore the financial measures available for this industry.",
    )

    data, target = get_dataset(industry)

    if data is not None:

        financial_columns = [
            column
            for column in numeric_features(data, target)
            if any(
                word in column.lower()
                for word in [
                    "charge",
                    "spend",
                    "balance",
                    "salary",
                    "cashback",
                ]
            )
        ]

        if financial_columns:

            feature = st.selectbox(
                "Financial measure",
                financial_columns,
            )

            fig, avg = average_bar(
                data,
                feature,
            )

            values = avg.set_index("Status")[feature]

            c1, c2, c3 = st.columns(3)

            with c1:
                show_kpi(
                    "Average, active customers",
                    f"{values.get('Active', 0):,.2f}",
                    feature,
                )

            with c2:
                show_kpi(
                    "Average, churned customers",
                    f"{values.get('Churned', 0):,.2f}",
                    feature,
                )

            with c3:

                lost = data.loc[
                    data["Status"] == "Churned",
                    feature,
                ].sum()

                show_kpi(
                    "Total held by churned customers",
                    f"{lost:,.0f}",
                    f"Sum of {feature}",
                )

            st.write("")

            left, right = st.columns(2)

            with left:
                show_chart(fig)

            with right:

                dist = px.histogram(
                    data,
                    x=feature,
                    color="Status",
                    barmode="overlay",
                    opacity=0.7,
                    color_discrete_map=STATUS_COLORS,
                    title=f"Distribution of {feature}",
                )

                show_chart(dist)

        else:
            st.info(
                "No financial field found in this dataset."
            )


# =====================================================
# CHURN INSIGHTS
# =====================================================

elif page == "Churn Insights":

    page_header(
        "Churn insights",
        "Find which customer features move most with churn.",
    )

    data, target = get_dataset(industry)

    if data is not None:

        numeric_columns = numeric_features(
            data,
            target,
        )

        if numeric_columns:

            churn_flag = (
                data["Status"] == "Churned"
            ).astype(int)

            correlation = (
                data[numeric_columns]
                .corrwith(churn_flag)
                .dropna()
                .sort_values()
            )

            fig = px.bar(
                x=correlation.values,
                y=correlation.index,
                orientation="h",
                labels={
                    "x": "Correlation with churn",
                    "y": "",
                },
                title="Correlation of each feature with churn",
            )

            fig.update_traces(
                marker_color=[
                    PLUM if value > 0 else TEAL
                    for value in correlation.values
                ]
            )

            st.caption(
                "Purple bars rise with churn, teal bars fall with churn. "
                "Correlation shows association, not cause."
            )

            show_chart(
                fig,
                height=max(
                    340,
                    26 * len(correlation) + 90,
                ),
            )

            feature = st.selectbox(
                "Look closer at a feature",
                numeric_columns,
            )

            fig_avg, avg = average_bar(
                data,
                feature,
            )

            left, right = st.columns(2)

            with left:
                show_chart(fig_avg)

            with right:
                st.dataframe(
                    avg,
                    use_container_width=True,
                    hide_index=True,
                )

        st.info(
            "To check one customer's risk, open Customer Prediction."
        )
        # =====================================================
# CUSTOMER PREDICTION
# =====================================================

elif page == "Customer Prediction":

    page_header(
        f"{industry} customer analysis",
        "Enter customer details to predict churn risk.",
    )

    with st.form("customer_form"):

        customer = {}

        # TELECOM FORM

        if industry == "Telecom":

            st.subheader("Customer profile")

            col1, col2 = st.columns(2)

            with col1:

                customer["gender"] = st.selectbox(
                    "Gender",
                    ["Female", "Male", "Other / Non-binary"],
                )

                customer["SeniorCitizen"] = st.selectbox(
                    "Senior citizen",
                    [0, 1],
                )

                customer["Partner"] = st.selectbox(
                    "Partner",
                    ["Yes", "No"],
                )

                customer["Dependents"] = st.selectbox(
                    "Dependents",
                    ["Yes", "No"],
                )

                customer["tenure"] = st.number_input(
                    "Tenure (months)",
                    0,
                    100,
                    12,
                )

                customer["PhoneService"] = st.selectbox(
                    "Phone service",
                    ["Yes", "No"],
                )

                customer["MultipleLines"] = st.selectbox(
                    "Multiple lines",
                    ["Yes", "No", "No phone service"],
                )

            with col2:

                customer["InternetService"] = st.selectbox(
                    "Internet service",
                    ["DSL", "Fiber optic", "No"],
                )

                customer["OnlineSecurity"] = st.selectbox(
                    "Online security",
                    ["Yes", "No", "No internet service"],
                )

                customer["OnlineBackup"] = st.selectbox(
                    "Online backup",
                    ["Yes", "No", "No internet service"],
                )

                customer["DeviceProtection"] = st.selectbox(
                    "Device protection",
                    ["Yes", "No", "No internet service"],
                )

                customer["TechSupport"] = st.selectbox(
                    "Technical support",
                    ["Yes", "No", "No internet service"],
                )

                customer["StreamingTV"] = st.selectbox(
                    "Streaming TV",
                    ["Yes", "No", "No internet service"],
                )

                customer["StreamingMovies"] = st.selectbox(
                    "Streaming movies",
                    ["Yes", "No", "No internet service"],
                )

            st.divider()
            st.subheader("Contract and billing")

            col3, col4 = st.columns(2)

            with col3:

                customer["Contract"] = st.selectbox(
                    "Contract type",
                    [
                        "Month-to-month",
                        "One year",
                        "Two year",
                    ],
                )

                customer["PaperlessBilling"] = st.selectbox(
                    "Paperless billing",
                    ["Yes", "No"],
                )

            with col4:

                customer["PaymentMethod"] = st.selectbox(
                    "Payment method",
                    [
                        "Electronic check",
                        "Mailed check",
                        "Bank transfer (automatic)",
                        "Credit card (automatic)",
                    ],
                )

                customer["MonthlyCharges"] = st.number_input(
                    "Monthly charges",
                    min_value=0.0,
                    value=70.0,
                )

                customer["TotalCharges"] = st.number_input(
                    "Total charges",
                    min_value=0.0,
                    value=840.0,
                )

        # E-COMMERCE FORM

        elif industry == "E-commerce":

            st.subheader("Customer profile")

            col1, col2 = st.columns(2)

            with col1:

                customer["Age"] = st.number_input(
                    "Age",
                    18,
                    100,
                    30,
                )

                customer["Gender"] = st.selectbox(
                    "Gender",
                    ["Male", "Female", "Other / Non-binary"],
                )

                customer["CityTier"] = st.selectbox(
                    "City tier",
                    [1, 2, 3],
                )

                customer["TenureMonths"] = st.number_input(
                    "Tenure (months)",
                    0,
                    100,
                    12,
                )

                customer["PreferredCategory"] = st.selectbox(
                    "Preferred category",
                    [
                        "Fashion",
                        "Electronics",
                        "Grocery",
                        "Other",
                    ],
                )

                customer["SatisfactionScore"] = st.slider(
                    "Satisfaction score",
                    1,
                    5,
                    3,
                )

            with col2:

                customer["OrderCount"] = st.number_input(
                    "Order count",
                    0,
                    1000,
                    5,
                )

                customer["TotalSpend"] = st.number_input(
                    "Total spend",
                    min_value=0.0,
                    value=5000.0,
                )

                customer["DaysSinceLastOrder"] = st.number_input(
                    "Days since last order",
                    0,
                    1000,
                    30,
                )

                customer["Complain"] = st.selectbox(
                    "Complaint",
                    [0, 1],
                    format_func=lambda value: (
                        "Yes" if value else "No"
                    ),
                )

                customer["CashbackAmount"] = st.number_input(
                    "Cashback amount",
                    min_value=0.0,
                    value=100.0,
                )

        # BANKING FORM

        else:

            st.subheader("Customer profile")

            col1, col2 = st.columns(2)

            with col1:

                customer["CreditScore"] = st.number_input(
                    "Credit score",
                    300,
                    900,
                    650,
                )

                customer["Geography"] = st.selectbox(
                    "Geography",
                    ["France", "Germany", "Spain"],
                )

                customer["Gender"] = st.selectbox(
                    "Gender",
                    ["Female", "Male", "Other / Non-binary"],
                )

                customer["Age"] = st.number_input(
                    "Age",
                    18,
                    100,
                    35,
                )

                customer["Tenure"] = st.number_input(
                    "Tenure (years)",
                    0,
                    10,
                    5,
                )

            with col2:

                customer["Balance"] = st.number_input(
                    "Balance",
                    min_value=0.0,
                    value=50000.0,
                )

                customer["NumOfProducts"] = st.number_input(
                    "Number of products",
                    1,
                    4,
                    2,
                )

                customer["HasCrCard"] = st.selectbox(
                    "Has credit card",
                    [0, 1],
                    format_func=lambda value: (
                        "Yes" if value else "No"
                    ),
                )

                customer["IsActiveMember"] = st.selectbox(
                    "Active member",
                    [0, 1],
                    format_func=lambda value: (
                        "Yes" if value else "No"
                    ),
                )

                customer["EstimatedSalary"] = st.number_input(
                    "Estimated salary",
                    min_value=0.0,
                    value=50000.0,
                )

        st.divider()

        submitted = st.form_submit_button(
            "Run churn analysis",
            use_container_width=True,
        )

    # =================================================
    # PREDICTION
    # =================================================

    if submitted:

        input_data = pd.DataFrame([customer])
        model = models[industry]

        try:

            prediction = model.predict(input_data)[0]

            probabilities = model.predict_proba(input_data)[0]

            churn_index = list(model.classes_).index(1)

            churn_probability = float(
                probabilities[churn_index]
            )

            risk_level = classify_churn_risk(
                churn_probability
            )

            risk_class = risk_style(risk_level)

            prediction_text = (
                "Likely to leave"
                if prediction == 1
                else "Likely to stay"
            )

            st.markdown("---")

            page_header(
                "Churn assessment",
                "Review the prediction and the suggested retention actions.",
            )

            gauge_col, info_col = st.columns([1.3, 1])

            with gauge_col:

                st.plotly_chart(
                    churn_gauge(churn_probability),
                    use_container_width=True,
                )

            with info_col:

                st.markdown(
                    f"""
                    <div class="result-label">Risk level</div>

                    <span class="risk-badge risk-{risk_class}">
                        {html.escape(str(risk_level))}
                    </span>

                    <div class="result-label">
                        Model prediction
                    </div>

                    <div class="result-value">
                        {prediction_text}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.write("")

                if prediction == 1:

                    st.warning(
                        "This customer is more likely to churn. "
                        "See the retention actions below."
                    )

                else:

                    st.success(
                        "This customer is more likely to stay."
                    )

            tab_actions, tab_shap, tab_details = st.tabs(
                [
                    "Retention actions",
                    "Why this prediction (SHAP)",
                    "Customer details",
                ]
            )

            # RETENTION RECOMMENDATIONS

            with tab_actions:

                recommendations = get_retention_recommendations(
                    INDUSTRY_KEYS[industry],
                    customer,
                )

                if recommendations:

                    for recommendation in recommendations:

                        st.markdown(
                            f"""
                            <div class="rec-card">
                                💡 {html.escape(str(recommendation))}
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                else:

                    st.info(
                        "No specific recommendation was generated."
                    )

            # SHAP EXPLANATION

            with tab_shap:

                st.caption(
                    "SHAP shows which features pushed this prediction "
                    "up or down. It shows influence, not proof of cause."
                )

                try:

                    shap_figure = explain_customer(
                        model,
                        input_data,
                        industry,
                    )

                    st.pyplot(
                        shap_figure,
                        use_container_width=True,
                    )

                    plt.close(shap_figure)

                except Exception as shap_error:

                    st.warning(
                        "SHAP explanation could not be displayed: "
                        f"{shap_error}"
                    )

            # CUSTOMER DETAILS

            with tab_details:

                st.dataframe(
                    input_data,
                    use_container_width=True,
                    hide_index=True,
                )

        except Exception as error:

            st.error(
                f"Analysis could not be completed: {error}"
            )


# =====================================================
# FOOTER
# =====================================================

st.markdown(
    """
    <hr>

    <div style="
        text-align:center;
        color:#64748B;
        font-size:12px;
    ">
        ChurnIQ: customer intelligence platform
    </div>
    """,
    unsafe_allow_html=True,
)