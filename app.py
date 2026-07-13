"""
app.py
------
Smart Loan Approval Prediction System — main entrypoint.

Run with:
    streamlit run app.py

Handles global page config, theme injection, sidebar navigation, and the
Home page. The other four pages (EDA, Train Model, Predict Loan, Insights)
live in pages/ and are rendered via simple function imports for full
control over the look (rather than Streamlit's auto multipage sidebar).
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent / "utils"))
sys.path.append(str(Path(__file__).resolve().parent / "pages"))

from theme import inject_global_css, kpi_card, glass_card  # noqa: E402
from data_loader import load_clean_df, artifacts_exist  # noqa: E402

st.set_page_config(
    page_title="Smart Loan Approval | AI Underwriting Desk",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_global_css(st)

# ------------------------------------------------------------------ #
# Sidebar navigation
# ------------------------------------------------------------------ #
st.sidebar.markdown(
    """
    <div style="padding: 0.4rem 0 1.2rem 0;">
        <div style="font-family:'Fraunces',serif; font-size:1.5rem; color:#EDF1FA; font-weight:600;">
            🏛️ Loan Desk
        </div>
        <div style="font-family:'JetBrains Mono',monospace; font-size:0.7rem; color:#D4A943;
                    letter-spacing:0.12em; text-transform:uppercase; margin-top:0.2rem;">
            AI Underwriting System
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

PAGES = ["🏠 Home", "📊 EDA", "🤖 Train Model", "🔍 Predict Loan", "📈 Insights"]
selection = st.sidebar.radio("Navigate", PAGES, label_visibility="collapsed")

st.sidebar.markdown("---")
status_dot = "🟢" if artifacts_exist() else "🟡"
status_text = "Model trained & ready" if artifacts_exist() else "Model not trained yet"
st.sidebar.markdown(
    f"""
    <div style="font-size:0.82rem; color:#9AA6C4;">
        {status_dot} {status_text}
    </div>
    """,
    unsafe_allow_html=True,
)
st.sidebar.caption("Built with Streamlit · scikit-learn · Plotly")


# ------------------------------------------------------------------ #
# HOME PAGE
# ------------------------------------------------------------------ #
def render_home():
    df = load_clean_df()
    total = len(df)
    approval_rate = (df["Loan_Status"] == "Y").mean() * 100
    avg_income = df["ApplicantIncome"].mean()
    avg_loan = df["LoanAmount"].mean()

    st.markdown(
        """
        <div class="hero-wrap">
            <span class="hero-eyebrow">Smart Loan Approval &middot; AI Underwriting Desk</span>
            <div class="hero-title">Decide on a loan<br><em>in the time it takes to ask.</em></div>
            <div class="hero-sub">
                A complete machine learning system that reads an applicant's income, credit
                history, and loan request the way a senior underwriter would &mdash; then explains
                its verdict in plain language. Trained on Logistic Regression and Random Forest,
                compared head-to-head, and served through this dashboard.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<span class="section-eyebrow">Portfolio at a glance</span>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(kpi_card("Applications on file", f"{total:,}"), unsafe_allow_html=True)
    with c2:
        st.markdown(kpi_card("Historical approval rate", f"{approval_rate:.1f}%"), unsafe_allow_html=True)
    with c3:
        st.markdown(kpi_card("Avg. applicant income", f"${avg_income:,.0f}"), unsafe_allow_html=True)
    with c4:
        st.markdown(kpi_card("Avg. loan amount", f"${avg_loan*1000:,.0f}"), unsafe_allow_html=True)

    st.write("")
    st.write("")

    col_left, col_right = st.columns([1.3, 1])
    with col_left:
        st.markdown('<span class="section-eyebrow">How the desk works</span>', unsafe_allow_html=True)
        st.markdown(
            glass_card(
                """
                <div style="display:flex; flex-direction:column; gap:1rem;">
                    <div class="reason-item"><span class="reason-tag">STEP 01</span>
                        <span><b>Clean &amp; encode.</b> Missing incomes get the median, missing
                        categories get the mode, every text field becomes a number a model can read.</span>
                    </div>
                    <div class="reason-item"><span class="reason-tag">STEP 02</span>
                        <span><b>Explore.</b> Eight interactive charts surface what actually drives
                        approval &mdash; income, credit history, property area, and more.</span>
                    </div>
                    <div class="reason-item"><span class="reason-tag">STEP 03</span>
                        <span><b>Train &amp; compare.</b> Logistic Regression and Random Forest go
                        head-to-head on accuracy, precision, recall, F1, and ROC-AUC.</span>
                    </div>
                    <div class="reason-item"><span class="reason-tag">STEP 04</span>
                        <span><b>Predict &amp; explain.</b> A new applicant gets a verdict, a
                        confidence score, and a plain-language reason &mdash; not just a number.</span>
                    </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

    with col_right:
        st.markdown('<span class="section-eyebrow">Get started</span>', unsafe_allow_html=True)
        st.markdown(
            glass_card(
                """
                <p style="color:#9AA6C4; font-size:0.92rem; line-height:1.6;">
                    First time here? Train the models, then jump straight to a live prediction.
                </p>
                """
            ),
            unsafe_allow_html=True,
        )
        st.write("")
        if st.button("🤖 Go train the models", use_container_width=True):
            st.session_state["nav_override"] = "🤖 Train Model"
            st.rerun()
        if st.button("🔍 Try a live prediction", use_container_width=True):
            st.session_state["nav_override"] = "🔍 Predict Loan"
            st.rerun()


# ------------------------------------------------------------------ #
# Router
# ------------------------------------------------------------------ #
if "nav_override" in st.session_state:
    selection = st.session_state.pop("nav_override")

if selection == "🏠 Home":
    render_home()
elif selection == "📊 EDA":
    from eda import render as render_eda
    render_eda()
elif selection == "🤖 Train Model":
    from train import render as render_train
    render_train()
elif selection == "🔍 Predict Loan":
    from predict import render as render_predict
    render_predict()
elif selection == "📈 Insights":
    from insights import render as render_insights
    render_insights()
