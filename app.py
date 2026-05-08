"""
app.py
-------
Production-ready Streamlit web application for the
Machine Learning Loan Prediction project.

Run locally:
    streamlit run app.py
"""

import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Loan Prediction AI",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).parent
MODEL_PATH = APP_DIR / "model.pkl"
DATASET_PATH = APP_DIR / "dataset.csv"
BANNER_PATH = APP_DIR / "assets" / "banner.png"


# ---------------------------------------------------------------------------
# Custom CSS — modern AI dashboard styling
# ---------------------------------------------------------------------------
def inject_css(theme: str = "dark") -> None:
    if theme == "dark":
        bg_grad = "linear-gradient(135deg, #0f172a 0%, #1e293b 100%)"
        card_bg = "rgba(255, 255, 255, 0.06)"
        card_border = "rgba(255, 255, 255, 0.10)"
        text_color = "#e2e8f0"
        muted_color = "#94a3b8"
        accent = "#6366f1"
    else:
        bg_grad = "linear-gradient(135deg, #f8fafc 0%, #e2e8f0 100%)"
        card_bg = "rgba(255, 255, 255, 0.85)"
        card_border = "rgba(15, 23, 42, 0.08)"
        text_color = "#0f172a"
        muted_color = "#475569"
        accent = "#4f46e5"

    st.markdown(
        f"""
        <style>
        .stApp {{
            background: {bg_grad};
            color: {text_color};
        }}

        /* Hide default Streamlit chrome we don't need */
        #MainMenu {{visibility: hidden;}}
        footer {{visibility: hidden;}}

        /* Hero header */
        .hero {{
            background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #ec4899 100%);
            padding: 2.2rem 2rem;
            border-radius: 18px;
            color: white;
            margin-bottom: 1.5rem;
            box-shadow: 0 12px 30px rgba(99, 102, 241, 0.30);
        }}
        .hero h1 {{
            margin: 0;
            font-size: 2.4rem;
            font-weight: 800;
            letter-spacing: -0.02em;
        }}
        .hero p {{
            margin: 0.4rem 0 0 0;
            opacity: 0.92;
            font-size: 1.05rem;
        }}

        /* Card / container */
        .ai-card {{
            background: {card_bg};
            border: 1px solid {card_border};
            border-radius: 16px;
            padding: 1.5rem;
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            margin-bottom: 1rem;
        }}
        .ai-card h3 {{
            margin-top: 0;
            color: {text_color};
            font-weight: 700;
        }}

        /* Metric tiles */
        .metric-tile {{
            background: {card_bg};
            border: 1px solid {card_border};
            border-radius: 14px;
            padding: 1.1rem 1.2rem;
            text-align: left;
        }}
        .metric-tile .label {{
            color: {muted_color};
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }}
        .metric-tile .value {{
            color: {text_color};
            font-size: 1.85rem;
            font-weight: 700;
            margin-top: 0.2rem;
        }}

        /* Result banners */
        .result-success {{
            background: linear-gradient(135deg, #10b981 0%, #059669 100%);
            color: white;
            padding: 1.4rem 1.6rem;
            border-radius: 14px;
            font-size: 1.15rem;
            font-weight: 600;
            box-shadow: 0 10px 25px rgba(16, 185, 129, 0.30);
        }}
        .result-error {{
            background: linear-gradient(135deg, #ef4444 0%, #b91c1c 100%);
            color: white;
            padding: 1.4rem 1.6rem;
            border-radius: 14px;
            font-size: 1.15rem;
            font-weight: 600;
            box-shadow: 0 10px 25px rgba(239, 68, 68, 0.30);
        }}

        /* Buttons */
        .stButton > button {{
            background: linear-gradient(135deg, {accent} 0%, #8b5cf6 100%);
            color: white;
            border: none;
            border-radius: 10px;
            padding: 0.65rem 1.6rem;
            font-weight: 600;
            font-size: 1rem;
            transition: transform 0.15s ease, box-shadow 0.15s ease;
            box-shadow: 0 6px 18px rgba(99, 102, 241, 0.35);
        }}
        .stButton > button:hover {{
            transform: translateY(-1px);
            box-shadow: 0 10px 24px rgba(99, 102, 241, 0.45);
        }}

        /* Sidebar */
        section[data-testid="stSidebar"] {{
            background: {card_bg};
            border-right: 1px solid {card_border};
        }}

        /* Footer */
        .app-footer {{
            text-align: center;
            color: {muted_color};
            font-size: 0.85rem;
            padding: 1.5rem 0 0.5rem 0;
            border-top: 1px solid {card_border};
            margin-top: 2rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_artefact():
    """Load the pickled model + encoders. Returns None if not available."""
    if not MODEL_PATH.exists():
        return None
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data(show_spinner=False)
def load_dataset():
    if not DATASET_PATH.exists():
        return None
    return pd.read_csv(DATASET_PATH)


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
def predict_loan(artefact: dict, raw_input: dict):
    """Encode the raw form inputs and return (label, probability_of_approval)."""
    encoders = artefact["encoders"]
    feature_cols = artefact["feature_cols"]
    model = artefact["model"]

    encoded = {}
    for col, value in raw_input.items():
        if col in encoders:
            le = encoders[col]
            # Defensive: if a never-seen category arrives, fall back to mode (index 0)
            if str(value) in le.classes_:
                encoded[col] = int(le.transform([str(value)])[0])
            else:
                encoded[col] = 0
        else:
            encoded[col] = value

    row = pd.DataFrame([[encoded[c] for c in feature_cols]], columns=feature_cols)
    proba = float(model.predict_proba(row)[0][1])
    label = int(proba >= 0.5)
    return label, proba


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def render_hero(subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero">
            <h1>🏦 Loan Prediction AI</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_home(artefact, df):
    render_hero("A modern Machine Learning dashboard for instant loan approval decisions.")

    if BANNER_PATH.exists():
        st.image(str(BANNER_PATH), use_container_width=True)

    accuracy = artefact["accuracy"] if artefact else None
    n_samples = len(df) if df is not None else 0
    n_features = len(artefact["feature_cols"]) if artefact else 0

    c1, c2, c3, c4 = st.columns(4)
    metrics = [
        (c1, "Model Accuracy", f"{accuracy * 100:.2f}%" if accuracy else "—"),
        (c2, "Training Samples", f"{n_samples:,}"),
        (c3, "Features Used", str(n_features)),
        (c4, "Algorithm", "Random Forest"),
    ]
    for col, label, value in metrics:
        col.markdown(
            f'<div class="metric-tile"><div class="label">{label}</div>'
            f'<div class="value">{value}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("### ")
    left, right = st.columns([1.2, 1])
    with left:
        st.markdown(
            """
            <div class="ai-card">
                <h3>🚀 What this app does</h3>
                <p>This dashboard uses a Random Forest classifier trained on a realistic
                synthetic loan dataset to predict whether a loan application is likely
                to be <b>approved</b> or <b>rejected</b> in real time.</p>
                <ul>
                    <li>📋 Simple, guided prediction form</li>
                    <li>📊 Probability score with visual feedback</li>
                    <li>🧠 Per-application explanation</li>
                    <li>📈 Dataset insights &amp; visualisations</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            """
            <div class="ai-card">
                <h3>🧭 How to use it</h3>
                <ol>
                    <li>Open <b>Predict Loan</b> from the sidebar.</li>
                    <li>Fill in the applicant details.</li>
                    <li>Click <b>Predict</b> to get an instant decision.</li>
                    <li>Browse <b>Insights</b> to explore the training data.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )


def page_predict(artefact):
    render_hero("Fill in the applicant details to get an instant approval decision.")

    if artefact is None:
        st.error("⚠️ model.pkl not found. Run `python train_model.py` first.")
        return

    with st.form("loan_form", clear_on_submit=False):
        st.markdown("#### 👤 Applicant profile")
        c1, c2, c3 = st.columns(3)
        gender = c1.selectbox("Gender", ["Male", "Female"])
        married = c2.selectbox("Married", ["Yes", "No"])
        dependents = c3.selectbox("Dependents", ["0", "1", "2", "3+"])

        c4, c5 = st.columns(2)
        education = c4.selectbox("Education", ["Graduate", "Not Graduate"])
        self_employed = c5.selectbox("Self Employed", ["No", "Yes"])

        st.markdown("#### 💰 Financial details")
        c6, c7 = st.columns(2)
        applicant_income = c6.number_input(
            "Applicant Income (monthly, ₹)", min_value=0, value=5000, step=500
        )
        coapplicant_income = c7.number_input(
            "Coapplicant Income (monthly, ₹)", min_value=0, value=0, step=500
        )

        c8, c9 = st.columns(2)
        loan_amount = c8.number_input(
            "Loan Amount (in thousands)", min_value=10, value=140, step=10
        )
        loan_amount_term = c9.selectbox(
            "Loan Term (months)", [60, 120, 180, 240, 300, 360, 480], index=5
        )

        st.markdown("#### 🏠 Other details")
        c10, c11 = st.columns(2)
        credit_history = c10.selectbox(
            "Credit History",
            options=[1.0, 0.0],
            format_func=lambda x: "✅ Good (1)" if x == 1.0 else "❌ Poor (0)",
        )
        property_area = c11.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

        submitted = st.form_submit_button("🔮 Predict Loan Status")

    if submitted:
        raw_input = {
            "ApplicantIncome": applicant_income,
            "CoapplicantIncome": coapplicant_income,
            "LoanAmount": loan_amount,
            "Loan_Amount_Term": loan_amount_term,
            "Credit_History": credit_history,
            "Gender": gender,
            "Married": married,
            "Dependents": dependents,
            "Education": education,
            "Self_Employed": self_employed,
            "Property_Area": property_area,
        }

        try:
            label, proba = predict_loan(artefact, raw_input)
        except Exception as exc:  # pragma: no cover
            st.error(f"Prediction failed: {exc}")
            return

        st.markdown("### ")
        if label == 1:
            st.markdown(
                f'<div class="result-success">✅ <b>Loan Approved</b> &nbsp;·&nbsp; '
                f'Confidence: {proba * 100:.2f}%</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="result-error">❌ <b>Loan Rejected</b> &nbsp;·&nbsp; '
                f'Approval probability: {proba * 100:.2f}%</div>',
                unsafe_allow_html=True,
            )

        st.markdown("### ")
        col_a, col_b = st.columns([1, 1])
        with col_a:
            st.markdown('<div class="ai-card"><h3>📊 Probability Breakdown</h3>', unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(5, 3.2))
            ax.barh(
                ["Rejected", "Approved"],
                [1 - proba, proba],
                color=["#ef4444", "#10b981"],
            )
            ax.set_xlim(0, 1)
            ax.set_xlabel("Probability")
            for i, v in enumerate([1 - proba, proba]):
                ax.text(v + 0.01, i, f"{v * 100:.1f}%", va="center", fontweight="bold")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            fig.tight_layout()
            st.pyplot(fig)
            st.markdown("</div>", unsafe_allow_html=True)

        with col_b:
            reasons = explain_prediction(raw_input, label)
            bullets = "".join(f"<li>{r}</li>" for r in reasons)
            st.markdown(
                f"""
                <div class="ai-card">
                    <h3>🧠 Why this decision?</h3>
                    <ul>{bullets}</ul>
                    <p style="opacity:0.75;font-size:0.85rem;margin-top:0.8rem;">
                        These insights are heuristic explanations based on the
                        most influential features the model has learned.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def explain_prediction(inp: dict, label: int) -> list[str]:
    """Generate friendly, rule-based reasons for the decision."""
    reasons = []
    total_income = inp["ApplicantIncome"] + inp["CoapplicantIncome"]
    emi_proxy = inp["LoanAmount"] * 1000 / max(inp["Loan_Amount_Term"], 1)
    affordability = total_income / max(emi_proxy, 1)

    if inp["Credit_History"] == 1.0:
        reasons.append("✅ Good credit history strongly boosts approval odds.")
    else:
        reasons.append("❌ Poor credit history is a major rejection driver.")

    if affordability >= 1.5:
        reasons.append(
            f"✅ Healthy income-to-EMI ratio (~{affordability:.2f}× monthly EMI)."
        )
    elif affordability >= 1.0:
        reasons.append(
            f"⚠️ Borderline income-to-EMI ratio (~{affordability:.2f}×)."
        )
    else:
        reasons.append(
            f"❌ Income may be too low for the requested loan (~{affordability:.2f}× EMI)."
        )

    if inp["Education"] == "Graduate":
        reasons.append("🎓 Graduate education slightly improves approval likelihood.")
    if inp["Married"] == "Yes":
        reasons.append("💍 Married applicants typically show lower default risk.")
    if inp["Property_Area"] == "Semiurban":
        reasons.append("🏘️ Semiurban property area is the strongest geographic signal.")

    if label == 1:
        reasons.append("🎯 Overall, the model is confident in approving this loan.")
    else:
        reasons.append("🚫 Strengthening credit history or lowering loan size may help.")
    return reasons


def page_insights(df, artefact):
    render_hero("Explore the dataset and see what drives loan approvals.")

    if df is None:
        st.warning("dataset.csv not found. Run `python train_model.py` to generate it.")
        return

    c1, c2, c3 = st.columns(3)
    approved = (df["Loan_Status"] == "Y").sum()
    rejected = (df["Loan_Status"] == "N").sum()
    c1.markdown(
        f'<div class="metric-tile"><div class="label">Total Applications</div>'
        f'<div class="value">{len(df):,}</div></div>',
        unsafe_allow_html=True,
    )
    c2.markdown(
        f'<div class="metric-tile"><div class="label">Approved</div>'
        f'<div class="value">{approved:,}</div></div>',
        unsafe_allow_html=True,
    )
    c3.markdown(
        f'<div class="metric-tile"><div class="label">Rejected</div>'
        f'<div class="value">{rejected:,}</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown("### ")
    left, right = st.columns(2)

    with left:
        st.markdown('<div class="ai-card"><h3>📈 Approvals by Property Area</h3>', unsafe_allow_html=True)
        ct = pd.crosstab(df["Property_Area"], df["Loan_Status"])
        fig, ax = plt.subplots(figsize=(5, 3.4))
        ct.plot(kind="bar", stacked=False, ax=ax, color=["#ef4444", "#10b981"])
        ax.set_ylabel("Applications")
        ax.set_xlabel("")
        ax.legend(title="Status", labels=["Rejected", "Approved"])
        plt.xticks(rotation=0)
        fig.tight_layout()
        st.pyplot(fig)
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="ai-card"><h3>💵 Loan Amount distribution</h3>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5, 3.4))
        ax.hist(df["LoanAmount"].dropna(), bins=30, color="#6366f1", alpha=0.85)
        ax.set_xlabel("Loan Amount (thousands)")
        ax.set_ylabel("Frequency")
        fig.tight_layout()
        st.pyplot(fig)
        st.markdown("</div>", unsafe_allow_html=True)

    if artefact and "feature_importance" in artefact:
        st.markdown('<div class="ai-card"><h3>🌟 Feature Importance</h3>', unsafe_allow_html=True)
        fi = artefact["feature_importance"]
        names = list(fi.keys())
        values = list(fi.values())
        fig, ax = plt.subplots(figsize=(8, 3.6))
        ax.barh(names[::-1], values[::-1], color="#8b5cf6")
        ax.set_xlabel("Importance")
        for i, v in enumerate(values[::-1]):
            ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=9)
        fig.tight_layout()
        st.pyplot(fig)
        st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("🔎 Peek at the raw dataset"):
        st.dataframe(df.head(50), use_container_width=True)


def page_samples(artefact):
    render_hero("Try a few realistic sample applicants with one click.")

    if artefact is None:
        st.error("⚠️ model.pkl not found. Run `python train_model.py` first.")
        return

    samples = [
        {
            "title": "🟢 Strong applicant — Salaried Graduate",
            "data": dict(
                ApplicantIncome=8500, CoapplicantIncome=2500, LoanAmount=160,
                Loan_Amount_Term=360, Credit_History=1.0, Gender="Male",
                Married="Yes", Dependents="1", Education="Graduate",
                Self_Employed="No", Property_Area="Semiurban",
            ),
        },
        {
            "title": "🟡 Borderline — Self-employed",
            "data": dict(
                ApplicantIncome=4200, CoapplicantIncome=0, LoanAmount=180,
                Loan_Amount_Term=360, Credit_History=1.0, Gender="Female",
                Married="No", Dependents="0", Education="Graduate",
                Self_Employed="Yes", Property_Area="Urban",
            ),
        },
        {
            "title": "🔴 Weak applicant — Poor credit history",
            "data": dict(
                ApplicantIncome=2800, CoapplicantIncome=0, LoanAmount=220,
                Loan_Amount_Term=360, Credit_History=0.0, Gender="Male",
                Married="No", Dependents="2", Education="Not Graduate",
                Self_Employed="Yes", Property_Area="Rural",
            ),
        },
    ]

    cols = st.columns(3)
    for col, sample in zip(cols, samples):
        with col:
            st.markdown(f'<div class="ai-card"><h3>{sample["title"]}</h3>', unsafe_allow_html=True)
            for k, v in sample["data"].items():
                st.write(f"**{k}**: {v}")
            if st.button(f"Run {sample['title']}", key=sample["title"]):
                label, proba = predict_loan(artefact, sample["data"])
                if label == 1:
                    st.success(f"✅ Approved · {proba * 100:.1f}% confidence")
                else:
                    st.error(f"❌ Rejected · approval prob {proba * 100:.1f}%")
            st.markdown("</div>", unsafe_allow_html=True)


def page_about(artefact):
    render_hero("About this project.")
    accuracy = artefact["accuracy"] if artefact else None
    st.markdown(
        f"""
        <div class="ai-card">
            <h3>📌 Project Overview</h3>
            <p>This portfolio-grade application demonstrates an end-to-end Machine
            Learning workflow:</p>
            <ul>
                <li>📦 Synthetic dataset generation (1,200 rows)</li>
                <li>🧹 Preprocessing &amp; categorical encoding</li>
                <li>🌲 Random Forest classifier ({(accuracy * 100):.2f}% test accuracy)</li>
                <li>🎨 Modern Streamlit dashboard</li>
                <li>☁️ Ready for Streamlit Cloud, Hugging Face Spaces, or Render</li>
            </ul>
            <h3>🛠️ Tech Stack</h3>
            <p>Python · scikit-learn · pandas · numpy · matplotlib · Streamlit</p>
            <h3>👨‍💻 Author</h3>
            <p>Ravivarman data scientist.</p>
        </div>
        """ if accuracy is not None else """
        <div class="ai-card">
            <h3>⚠️ Model not yet trained</h3>
            <p>Run <code>python train_model.py</code> to generate the dataset and
            train the model.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
PAGES = {
    "🏠 Home": "home",
    "🔮 Predict Loan": "predict",
    "📊 Insights": "insights",
    "🧪 Sample Predictions": "samples",
    "ℹ️ About": "about",
}


def main() -> None:
    # Sidebar: navigation FIRST (most prominent), then theme
    with st.sidebar:
        st.markdown("## 🏦 Loan AI")
        st.caption("Machine Learning · Streamlit")
        st.markdown("---")

        st.markdown("### 📂 Navigation")
        page = st.selectbox(
            "Go to page",
            list(PAGES.keys()),
            index=0,
            key="nav_page",
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown("### 🎨 Theme")
        theme = st.radio(
            "Theme",
            ["Dark", "Light"],
            horizontal=True,
            index=0,
            key="nav_theme",
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.caption("Tip: train the model with `python train_model.py` first.")

    inject_css(theme.lower())

    artefact = load_artefact()
    df = load_dataset()

    route = PAGES[page]
    if route == "home":
        page_home(artefact, df)
    elif route == "predict":
        page_predict(artefact)
    elif route == "insights":
        page_insights(df, artefact)
    elif route == "samples":
        page_samples(artefact)
    elif route == "about":
        page_about(artefact)

    st.markdown(
        '<div class="app-footer">© 2026 Loan Prediction AI · '
        'Built with ❤️ using Streamlit &amp; scikit-learn</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
