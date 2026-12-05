"""
PRISM — Explainable FinTech & Credit Underwriting Intelligence
Pure Forward Scenario Engine (Live Multimodal XBRL + FinBERT + TreeSHAP + RBI Three-Gate Underwriting)
"""

from __future__ import annotations

import html
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from PRISM_Phase2.prism_engine import (
    compute_emi_and_foir,
    evaluate_risk_indicators,
    evaluate_three_gate_underwriting,
    generate_decision_insight,
)

warnings.filterwarnings("ignore", category=UserWarning)

# ==============================================================================
# 1. PATHS & PICKLE COMPATIBILITY CLASS
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
PRISM_DIR = BASE_DIR / "PRISM_Phase2"
MODELS_DIR = PRISM_DIR / "models"
RESULTS_DIR = PRISM_DIR / "results"


class PreFittedSoftVotingEnsemble:
    """Lightweight soft-voting wrapper matching the pickled PRISM ensemble artifact."""

    def __init__(self, estimators=None, weights=None):
        self.estimators = estimators or []
        self.weights = weights
        self.classes_ = np.array([0, 1, 2])

    def predict_proba(self, X):
        probs = np.array([est.predict_proba(X) for _, est in self.estimators])
        if self.weights is not None:
            w = np.asarray(self.weights, dtype=float)
            w = w / w.sum()
            return np.tensordot(w, probs, axes=(0, 0))
        return np.mean(probs, axis=0)

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


# Ensure joblib finds PreFittedSoftVotingEnsemble regardless of Streamlit runner module
setattr(sys.modules["__main__"], "PreFittedSoftVotingEnsemble", PreFittedSoftVotingEnsemble)


# ==============================================================================
# 2. CONFIGURATION, FEATURE SCHEMA & SCENARIO OPTIONS
# ==============================================================================
ENGINE_OPTIONS = {
    "PRISM Soft Ensemble (LGB + XGB + CatBoost)": "prism_ensemble",
    "LightGBM (Multimodal)": "lightgbm",
    "XGBoost (Multimodal)": "xgboost",
    "CatBoost (Multimodal)": "catboost",
    "Extra Trees (Multimodal)": "extratrees",
    "MLP Neural Network (Multimodal)": "mlp",
    "Logistic Regression (Linear Baseline)": "logreg",
}

HORIZON_OPTIONS = {
    "Next-Quarter Out-of-Sample Forecast (t -> t+1)": "nextqtr_",
    "Contemporaneous Quarter Classification (Quarter t)": "",
}

RAW_FEATURE_ORDER = [
    "revenue_growth",
    "gross_profit_growth",
    "operating_income_growth",
    "net_income_growth",
    "eps_growth",
    "gross_profit_margin",
    "operating_margin",
    "net_profit_margin",
    "cash_to_assets",
    "liabilities_to_assets",
    "operating_cashflow_ratio",
    "capex_ratio",
]

FEATURE_DISPLAY_NAMES = {
    "revenue_growth_scaled": "Revenue Growth (Scaled)",
    "gross_profit_growth_scaled": "Gross Profit Growth (Scaled)",
    "operating_income_growth_scaled": "Operating Income Growth (Scaled)",
    "net_income_growth_scaled": "Net Income Growth (Scaled)",
    "eps_growth_scaled": "Diluted EPS Growth (Scaled)",
    "gross_profit_margin_scaled": "Gross Margin (Scaled)",
    "operating_margin_scaled": "Operating Margin (Scaled)",
    "net_profit_margin_scaled": "Net Profit Margin (Scaled)",
    "cash_to_assets_scaled": "Cash to Assets (Scaled)",
    "liabilities_to_assets_scaled": "Debt to Assets (Scaled)",
    "operating_cashflow_ratio_scaled": "Operating Cash Flow Ratio (Scaled)",
    "capex_ratio_scaled": "CapEx Reinvestment Ratio (Scaled)",
    "fundamental_accounting_score": "Fundamental Accounting Score (0-6)",
    "finbert_sent_positive": "FinBERT Positive Probability",
    "finbert_sent_negative": "FinBERT Negative Probability",
    "finbert_sent_neutral": "FinBERT Neutral Probability",
    "tone_margin_divergence": "Cross-Modal: Tone x Margin",
    "tone_growth_alignment": "Cross-Modal: Tone x Growth",
    "risk_leverage_tone": "Cross-Modal: Negative Tone x Leverage",
}

SCENARIO_GROUPS = [
    {
        "num": "01",
        "title": "Growth Trajectory",
        "subtitle": "Define the expected direction and strength of the company's earnings growth.",
        "cols": 3,
        "fields": [
            {
                "key": "revenue_growth",
                "label": "Revenue Growth",
                "default_idx": 3,
                "options": [
                    ("Strong Contraction (-15%)", -0.15),
                    ("Moderate Contraction (-5%)", -0.05),
                    ("Flat / Stable (0%)", 0.00),
                    ("Moderate Growth (+5%)", 0.05),
                    ("High Expansion (+15%)", 0.15),
                ],
            },
            {
                "key": "gross_profit_growth",
                "label": "Gross Profit Growth",
                "default_idx": 3,
                "options": [
                    ("Severe Squeeze (-15%)", -0.15),
                    ("Mild Contraction (-5%)", -0.05),
                    ("Flat (0%)", 0.00),
                    ("Steady Expansion (+5%)", 0.05),
                    ("Rapid Expansion (+15%)", 0.15),
                ],
            },
            {
                "key": "operating_income_growth",
                "label": "Operating Income Growth",
                "default_idx": 3,
                "options": [
                    ("Sharp Collapse (-25%)", -0.25),
                    ("Mild Compression (-8%)", -0.08),
                    ("Flat (0%)", 0.00),
                    ("Healthy Growth (+8%)", 0.08),
                    ("Breakout Surge (+25%)", 0.25),
                ],
            },
            {
                "key": "net_income_growth",
                "label": "Net Income Growth",
                "default_idx": 3,
                "options": [
                    ("Major Decline (-25%)", -0.25),
                    ("Moderate Decline (-8%)", -0.08),
                    ("Flat (0%)", 0.00),
                    ("Solid Increase (+8%)", 0.08),
                    ("Aggressive Growth (+25%)", 0.25),
                ],
            },
            {
                "key": "eps_growth",
                "label": "Diluted EPS Growth",
                "default_idx": 3,
                "options": [
                    ("Heavy Contraction (-25%)", -0.25),
                    ("Slight Dip (-5%)", -0.05),
                    ("Flat (0%)", 0.00),
                    ("Moderate Boost (+5%)", 0.05),
                    ("Strong Outperformance (+25%)", 0.25),
                ],
            },
        ],
    },
    {
        "num": "02",
        "title": "Operating Margins",
        "subtitle": "Define the company's profitability and operating efficiency profile.",
        "cols": 3,
        "fields": [
            {
                "key": "gross_profit_margin",
                "label": "Gross Margin",
                "default_idx": 1,
                "options": [
                    ("Low Margin Profile (20%)", 0.20),
                    ("Standard / Moderate (40%)", 0.40),
                    ("Above Average (60%)", 0.60),
                    ("High Tech Margin (80%)", 0.80),
                ],
            },
            {
                "key": "operating_margin",
                "label": "Operating Margin",
                "default_idx": 2,
                "options": [
                    ("Operating Deficit (-10%)", -0.10),
                    ("Thin Margin (5%)", 0.05),
                    ("Healthy Margin (15%)", 0.15),
                    ("Elite Tier (30%)", 0.30),
                ],
            },
            {
                "key": "net_profit_margin",
                "label": "Net Profit Margin",
                "default_idx": 2,
                "options": [
                    ("Net Loss (-10%)", -0.10),
                    ("Slender Margin (4%)", 0.04),
                    ("Balanced Return (12%)", 0.12),
                    ("Highly Lucrative (25%)", 0.25),
                ],
            },
        ],
    },
    {
        "num": "03",
        "title": "Capital Structure & Cash Flow",
        "subtitle": "Define liquidity, leverage, cash generation, and reinvestment intensity.",
        "cols": 4,
        "fields": [
            {
                "key": "cash_to_assets",
                "label": "Cash to Assets",
                "default_idx": 1,
                "options": [
                    ("Critical Cash Strain (3%)", 0.03),
                    ("Adequate Reserves (12%)", 0.12),
                    ("Heavy Cash Buffer (30%)", 0.30),
                ],
            },
            {
                "key": "liabilities_to_assets",
                "label": "Debt to Assets",
                "default_idx": 1,
                "options": [
                    ("Conservatively Leveraged (30%)", 0.30),
                    ("Typical Industrial (55%)", 0.55),
                    ("Highly Leveraged (85%)", 0.85),
                ],
            },
            {
                "key": "operating_cashflow_ratio",
                "label": "Operating Cash Flow Ratio",
                "default_idx": 1,
                "options": [
                    ("Cash Bleed (-10%)", -0.10),
                    ("Stable Cash Flow (+15%)", 0.15),
                    ("High Cash Conversion (+30%)", 0.30),
                ],
            },
            {
                "key": "capex_ratio",
                "label": "CapEx Reinvestment Ratio",
                "default_idx": 1,
                "options": [
                    ("Asset-Light (2%)", 0.02),
                    ("Moderate Maintenance (7%)", 0.07),
                    ("Aggressive Expansion (18%)", 0.18),
                ],
            },
        ],
    },
]

DEFAULT_COMMENTARY = (
    "We delivered resilient revenue expansion and disciplined margin execution this quarter, "
    "supported by steady enterprise demand and lower input cost volatility. Operating cash flow "
    "conversion remained healthy, enabling continued selective CapEx investments while preserving "
    "balance sheet liquidity and prudent leverage ahead of next quarter's pipeline ramp."
)

CLASS_COLORS = {
    "Increase": "#2EA043",
    "Stable": "#D29922",
    "Decline": "#F85149",
}

TREND_BADGES = {
    "Increase": "▲ INCREASE",
    "Stable": "■ STABLE",
    "Decline": "▼ DECLINE",
}

DECISION_COLORS = {
    "Approve": "#2EA043",
    "Approve with Modified Terms": "#D29922",
    "Refer for Manual Review": "#388BFD",
    "Reject": "#F85149",
}

DECISION_BADGES = {
    "Approve": "✅ APPROVE",
    "Approve with Modified Terms": "⚠️ APPROVE WITH MODIFIED TERMS",
    "Refer for Manual Review": "🔍 REFER FOR MANUAL REVIEW",
    "Reject": "⛔ REJECT",
}


# ==============================================================================
# 3. CACHED ARTIFACT LOADERS
# ==============================================================================
@st.cache_resource(show_spinner="Loading PRISM pre-trained pipeline artifacts...")
def load_core_artifacts():
    scaler = joblib.load(MODELS_DIR / "scaler.pkl")
    pca = joblib.load(MODELS_DIR / "pca.pkl")
    feature_columns = joblib.load(MODELS_DIR / "feature_columns.pkl")
    label_encoder = joblib.load(MODELS_DIR / "label_encoder.pkl")
    return scaler, pca, feature_columns, label_encoder


@st.cache_resource(show_spinner="Loading PRISM predictive models...")
def load_model_artifact(filename: str):
    return joblib.load(MODELS_DIR / filename)


@st.cache_resource(show_spinner="Loading TreeSHAP explainer...")
def load_shap_explainer(filename: str):
    return joblib.load(MODELS_DIR / filename)


@st.cache_resource(show_spinner="Loading ProsusAI/finbert NLP engine...")
def load_finbert_model():
    try:
        tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert", local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            "ProsusAI/finbert", local_files_only=True
        )
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
        model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
    model.eval()
    return tokenizer, model


@st.cache_data
def load_benchmark_tables():
    comp_df = pd.read_csv(RESULTS_DIR / "model_comparison.csv")
    nextqtr_df = pd.read_csv(RESULTS_DIR / "next_quarter_forecasting_comparison.csv")
    return comp_df, nextqtr_df


# ==============================================================================
# 4. EXACT 69-FEATURE INFERENCE PIPELINE
# ==============================================================================
def extract_finbert_signals(text: str, tokenizer, model) -> tuple[np.ndarray, dict[str, float]]:
    """Extracts 768-D [CLS] embedding and calibrated softmax sentiment probabilities."""
    clean_text = text.strip() if text and text.strip() else "No executive commentary provided."
    encoded = tokenizer(
        clean_text,
        max_length=512,
        truncation=True,
        padding=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        outputs = model(**encoded, output_hidden_states=True)
        cls_embedding = outputs.hidden_states[-1][:, 0, :].cpu().numpy()
        probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()[0]

    id2label = getattr(model.config, "id2label", {0: "positive", 1: "negative", 2: "neutral"})
    sent_probs = {"positive": 0.0, "negative": 0.0, "neutral": 0.0}
    for idx, p in enumerate(probs):
        lbl = str(id2label.get(idx, "")).lower()
        if lbl in sent_probs:
            sent_probs[lbl] = float(p)
    return cls_embedding, sent_probs


def build_feature_vector(
    raw_inputs: dict[str, float],
    commentary_text: str,
    scaler,
    pca,
    feature_columns: dict,
    tokenizer,
    finbert_model,
) -> tuple[pd.DataFrame, dict[str, float], float]:
    """Constructs the exact 69-column DataFrame ordered by feature_columns['combined_features']."""
    raw_array = np.array([[raw_inputs[col] for col in RAW_FEATURE_ORDER]], dtype=float)
    raw_df = pd.DataFrame(raw_array, columns=RAW_FEATURE_ORDER)
    scaled_array = scaler.transform(raw_df)[0]

    scaled_map = {f"{col}_scaled": float(val) for col, val in zip(RAW_FEATURE_ORDER, scaled_array)}

    fundamental_accounting_score = int(
        (raw_inputs["net_profit_margin"] > 0)
        + (raw_inputs["operating_cashflow_ratio"] > 0)
        + (raw_inputs["operating_cashflow_ratio"] > raw_inputs["net_profit_margin"])
        + (raw_inputs["operating_income_growth"] > 0)
        + (raw_inputs["liabilities_to_assets"] < 0.55)
        + (raw_inputs["cash_to_assets"] > 0.10)
    )

    cls_embedding, sent_probs = extract_finbert_signals(commentary_text, tokenizer, finbert_model)
    pca_values = pca.transform(cls_embedding)[0]
    pca_map = {f"pca_{i}": float(pca_values[i]) for i in range(len(pca_values))}

    sent_map = {
        "finbert_sent_positive": sent_probs["positive"],
        "finbert_sent_negative": sent_probs["negative"],
        "finbert_sent_neutral": sent_probs["neutral"],
    }

    net_sent = sent_probs["positive"] - sent_probs["negative"]
    interaction_map = {
        "tone_margin_divergence": net_sent * scaled_map["operating_margin_scaled"],
        "tone_growth_alignment": net_sent * scaled_map["revenue_growth_scaled"],
        "risk_leverage_tone": sent_probs["negative"] * scaled_map["liabilities_to_assets_scaled"],
    }

    combined_row = {
        **scaled_map,
        "fundamental_accounting_score": fundamental_accounting_score,
        **pca_map,
        **sent_map,
        **interaction_map,
    }
    ordered_cols = feature_columns["combined_features"]
    X_input = pd.DataFrame([[combined_row[col] for col in ordered_cols]], columns=ordered_cols)
    return X_input, sent_probs, float(interaction_map["tone_margin_divergence"])


def decode_model_prediction(model, X_input: pd.DataFrame, label_encoder):
    """Runs predict and predict_proba and decodes class label + per-class probabilities."""
    pred_idx = int(model.predict(X_input)[0])
    proba = model.predict_proba(X_input)[0]
    classes = list(label_encoder.classes_)
    pred_label = str(label_encoder.inverse_transform([pred_idx])[0])
    conf = float(proba[pred_idx])
    prob_map = {cls: float(proba[i]) for i, cls in enumerate(classes)}
    return pred_idx, pred_label, conf, prob_map


def format_feature_name(col: str) -> str:
    if col in FEATURE_DISPLAY_NAMES:
        return FEATURE_DISPLAY_NAMES[col]
    if col.startswith("pca_"):
        return f"FinBERT Semantic PC {col.split('_')[1]}"
    return col


# ==============================================================================
# 5. STYLING & UI COMPONENTS
# ==============================================================================
def inject_custom_css():
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #0E1117;
            color: #E6EDF3;
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 3rem;
            max-width: 1400px;
        }
        /* Hero Header */
        .prism-header {
            background: linear-gradient(135deg, #0F172A 0%, #162235 55%, #064E3B 100%);
            border: 1px solid rgba(56, 189, 248, 0.4);
            box-shadow: 0 8px 30px rgba(0, 0, 0, 0.35), 0 0 24px rgba(16, 185, 129, 0.14);
            border-radius: 14px;
            padding: 1.6rem 2rem;
            margin-bottom: 1.5rem;
        }
        .prism-brand-row {
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.9rem;
            margin-bottom: 0.45rem;
        }
        .prism-wordmark {
            font-size: 2.75rem;
            font-weight: 900;
            letter-spacing: 0.08em;
            line-height: 1;
            background: linear-gradient(90deg, #34D399 0%, #38BDF8 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            text-shadow: 0 0 28px rgba(52, 211, 153, 0.25);
        }
        .prism-brand-divider {
            width: 2px;
            height: 2.1rem;
            background: rgba(148, 163, 184, 0.35);
            border-radius: 2px;
        }
        .prism-title {
            font-size: 1.75rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 0;
            line-height: 1.25;
        }
        .prism-sub {
            color: #CBD5E1;
            font-size: 1.08rem;
            line-height: 1.55;
            margin: 0;
        }
        /* Enlarge Form & Dropdown Labels & Inputs */
        div[data-testid="stWidgetLabel"] label,
        div[data-testid="stWidgetLabel"] p,
        div[data-testid="stCheckbox"] label p {
            font-size: 1.05rem !important;
            font-weight: 600 !important;
            color: #F1F5F9 !important;
        }
        div[data-baseweb="select"] > div {
            min-height: 46px !important;
            font-size: 1.05rem !important;
            background-color: #161B22 !important;
            border-color: #30363D !important;
        }
        div[data-baseweb="select"] span,
        div[data-baseweb="select"] div {
            font-size: 1.05rem !important;
        }
        div[data-testid="stNumberInput"] input,
        div[data-testid="stTextArea"] textarea {
            font-size: 1.05rem !important;
            color: #F8FAFC !important;
        }
        div[data-testid="stNumberInput"] input {
            min-height: 44px !important;
        }
        /* Section Card Headers */
        .section-card-head {
            background-color: #161B22;
            border: 1px solid #30363D;
            border-left: 4px solid #34D399;
            border-radius: 10px;
            padding: 1rem 1.25rem;
            margin-top: 1rem;
            margin-bottom: 0.7rem;
        }
        .section-num-pill {
            display: inline-block;
            background: rgba(56, 189, 248, 0.14);
            border: 1px solid rgba(56, 189, 248, 0.45);
            color: #38BDF8;
            font-weight: 800;
            font-size: 0.92rem;
            letter-spacing: 0.06em;
            padding: 0.15rem 0.6rem;
            border-radius: 999px;
            vertical-align: middle;
        }
        .section-name {
            color: #F8FAFC;
            font-weight: 700;
            font-size: 1.35rem;
            margin-left: 0.55rem;
            vertical-align: middle;
        }
        .section-desc {
            color: #CBD5E1;
            font-size: 1.0rem;
            margin-top: 0.35rem;
            line-height: 1.45;
        }
        /* KPI & Synthesis Cards */
        .kpi-card-inner {
            min-height: 270px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }
        .kpi-label {
            color: #94A3B8;
            font-size: 0.92rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            margin-bottom: 0.65rem;
        }
        .badge-pill {
            display: inline-block;
            padding: 0.32rem 0.85rem;
            border-radius: 999px;
            font-size: 1.0rem;
            font-weight: 700;
            letter-spacing: 0.02em;
        }
        .meta-chip {
            display: inline-block;
            background-color: #21262D;
            border: 1px solid #30363D;
            color: #E2E8F0;
            padding: 0.25rem 0.65rem;
            border-radius: 6px;
            font-size: 0.88rem;
            font-weight: 500;
            margin-right: 0.4rem;
            margin-top: 0.4rem;
        }
        .booster-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.55rem 0.8rem;
            background-color: #0D1117;
            border: 1px solid #21262D;
            border-radius: 8px;
            margin-bottom: 0.5rem;
            font-size: 1.05rem;
        }
        .score-pill {
            display: inline-block;
            background: rgba(52, 211, 153, 0.14);
            border: 1px solid rgba(52, 211, 153, 0.45);
            color: #34D399;
            padding: 0.38rem 0.85rem;
            border-radius: 999px;
            font-size: 1.0rem;
            font-weight: 700;
            margin-top: 0.45rem;
        }
        /* Underwriting KPI Tiles & Reason Codes */
        .uw-tile {
            background-color: #0D1117;
            border: 1px solid #30363D;
            border-radius: 10px;
            padding: 0.9rem 1.05rem;
        }
        .uw-tile-label {
            color: #94A3B8;
            font-size: 0.9rem;
            font-weight: 600;
            margin-bottom: 0.3rem;
        }
        .uw-tile-value {
            color: #F8FAFC;
            font-size: 1.35rem;
            font-weight: 800;
            line-height: 1.2;
        }
        .uw-tile-sub {
            color: #38BDF8;
            font-size: 0.86rem;
            font-weight: 600;
            margin-top: 0.25rem;
        }
        .rc-pill {
            background-color: #0D1117;
            border: 1px solid #30363D;
            border-left: 3px solid #38BDF8;
            border-radius: 8px;
            padding: 0.55rem 0.85rem;
            margin-bottom: 0.5rem;
            font-size: 1.02rem;
            color: #F1F5F9;
            line-height: 1.45;
        }
        .briefing-card {
            background: linear-gradient(180deg, #0D1117 0%, #111827 100%);
            border: 1px solid #30363D;
            border-left: 4px solid #10B981;
            border-radius: 10px;
            padding: 1.1rem 1.25rem;
        }
        .briefing-lead {
            color: #F1F5F9;
            font-size: 1.04rem;
            line-height: 1.6;
            margin-bottom: 0.9rem;
            padding-bottom: 0.85rem;
            border-bottom: 1px solid #21262D;
        }
        .briefing-row {
            display: flex;
            flex-direction: column;
            gap: 0.15rem;
            padding: 0.5rem 0.7rem;
            background-color: rgba(22, 27, 34, 0.75);
            border: 1px solid #21262D;
            border-radius: 8px;
            margin-bottom: 0.5rem;
        }
        .briefing-row-label {
            color: #38BDF8;
            font-size: 0.84rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }
        .briefing-row-val {
            color: #E2E8F0;
            font-size: 1.0rem;
            line-height: 1.45;
        }
        .gov-notice {
            background-color: rgba(56, 189, 248, 0.08);
            border: 1px solid rgba(56, 189, 248, 0.35);
            border-radius: 10px;
            padding: 1rem 1.15rem;
            font-size: 1.0rem;
            line-height: 1.55;
            color: #E2E8F0;
            margin-top: 1rem;
        }
        /* Primary CTA Button */
        div[data-testid="stButton"] > button[kind="primary"] {
            background: linear-gradient(90deg, #10B981, #059669) !important;
            border: 1px solid #34D399 !important;
            color: #FFFFFF !important;
            font-weight: 700 !important;
            min-height: 56px !important;
            padding: 0.75rem 1.5rem !important;
            border-radius: 8px !important;
            font-size: 1.2rem !important;
            box-shadow: 0 4px 16px rgba(16, 185, 129, 0.28) !important;
            transition: all 0.2s ease !important;
        }
        div[data-testid="stButton"] > button[kind="primary"]:hover {
            box-shadow: 0 0 24px rgba(16, 185, 129, 0.55) !important;
            transform: translateY(-1px);
        }
        /* Expander & Tabs Typography */
        div[data-testid="stExpander"] summary p {
            font-size: 1.08rem !important;
            font-weight: 700 !important;
            color: #F1F5F9 !important;
        }
        button[data-baseweb="tab"] p {
            font-size: 1.05rem !important;
            font-weight: 600 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_probability_bar(prob_map: dict[str, float]) -> go.Figure:
    ordered = ["Increase", "Stable", "Decline"]
    vals = [prob_map.get(c, 0.0) * 100.0 for c in ordered]
    colors = [CLASS_COLORS[c] for c in ordered]
    fig = go.Figure(
        go.Bar(
            x=vals,
            y=ordered,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:.2f}%" for v in vals],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(color="#F8FAFC", size=13),
            hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        height=145,
        margin=dict(l=0, r=58, t=8, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(range=[0, 118], showgrid=False, showticklabels=False, zeroline=False),
        yaxis=dict(
            autorange="reversed",
            tickfont=dict(color="#E2E8F0", size=13),
            showgrid=False,
        ),
    )
    return fig


def render_shap_bar_chart(
    shap_values_1d: np.ndarray,
    feature_names: list[str],
    feature_values: np.ndarray,
    pred_label: str,
    explainer_name: str,
) -> tuple[go.Figure, list[str]]:
    abs_idx = np.argsort(np.abs(shap_values_1d))[::-1][:10]
    top_names = [format_feature_name(feature_names[i]) for i in abs_idx]
    top_shap = [float(shap_values_1d[i]) for i in abs_idx]
    top_vals = [float(feature_values[i]) for i in abs_idx]

    bar_colors = ["#10B981" if v >= 0 else "#F85149" for v in top_shap]
    fig = go.Figure(
        go.Bar(
            x=top_shap[::-1],
            y=top_names[::-1],
            orientation="h",
            marker=dict(color=bar_colors[::-1]),
            text=[f"{v:+.3f}" for v in top_shap[::-1]],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(color="#F8FAFC", size=13),
            customdata=top_vals[::-1],
            hovertemplate=(
                "<b>%{y}</b><br>"
                "SHAP Contribution: %{x:+.4f}<br>"
                "Feature Value: %{customdata:.3f}<extra></extra>"
            ),
        )
    )
    max_abs = max(abs(min(top_shap)), abs(max(top_shap)), 0.05)
    fig.update_layout(
        title=dict(
            text=f"Top 10 Local TreeSHAP Drivers for '{pred_label}' ({explainer_name})",
            font=dict(color="#F8FAFC", size=18),
            x=0.0,
        ),
        height=440,
        margin=dict(l=12, r=65, t=52, b=30),
        paper_bgcolor="#161B22",
        plot_bgcolor="#161B22",
        xaxis=dict(
            title=dict(
                text="<b>SHAP Log-Odds Impact on Predicted Class</b>",
                font=dict(color="#CBD5E1", size=14),
            ),
            range=[-max_abs * 1.32, max_abs * 1.32],
            gridcolor="#21262D",
            zerolinecolor="#484F58",
            zerolinewidth=1.5,
            tickfont=dict(color="#CBD5E1", size=13),
        ),
        yaxis=dict(
            tickfont=dict(color="#F8FAFC", size=14),
            gridcolor="rgba(0,0,0,0)",
        ),
    )
    top_driver_strings = [f"{top_names[i]} ({top_shap[i]:+.3f})" for i in range(min(3, len(top_names)))]
    return fig, top_driver_strings


# ==============================================================================
# 6. MAIN STREAMLIT APPLICATION
# ==============================================================================
def main():
    st.set_page_config(
        page_title="PRISM | Credit & Earnings Intelligence",
        page_icon="🏦",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_custom_css()

    # Load static pipeline artifacts early
    scaler, pca, feature_columns, label_encoder = load_core_artifacts()

    # Header Banner
    st.markdown(
        """
        <div class="prism-header">
            <div class="prism-brand-row">
                <span class="prism-wordmark">PRISM</span>
                <span class="prism-brand-divider"></span>
                <h1 class="prism-title">Explainable FinTech &amp; Credit Intelligence</h1>
            </div>
            <p class="prism-sub">
                Multimodal XBRL forecasting, FinBERT narrative analytics, TreeSHAP explainability &amp; RBI-aligned credit underwriting.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------------------------
    # SECTION 1: TOP-LEVEL ENGINE & HORIZON SELECTORS
    # --------------------------------------------------------------------------
    col_eng, col_hor = st.columns(2, gap="medium")
    with col_eng:
        selected_engine_label = st.selectbox(
            "Forecasting Engine",
            options=list(ENGINE_OPTIONS.keys()),
            index=0,
            help="Select the pre-trained multimodal classifier used as the primary forecast engine.",
        )
    with col_hor:
        selected_horizon_label = st.selectbox(
            "Forecasting Horizon",
            options=list(HORIZON_OPTIONS.keys()),
            index=0,
            help="Next-Quarter (t -> t+1) predicts future trajectory; Quarter t classifies contemporaneous state.",
        )
        st.caption(
            "Horizon note: Quarter t evaluates current-period accounting classification, whereas t → t+1 forecasts future next-quarter trajectory."
        )

    engine_slug = ENGINE_OPTIONS[selected_engine_label]
    horizon_prefix = HORIZON_OPTIONS[selected_horizon_label]
    primary_model_file = f"{horizon_prefix}{engine_slug}_combined.pkl"

    # --------------------------------------------------------------------------
    # SECTION 2: CATEGORIZED FINANCIAL PERFORMANCE SCENARIO (12 DROPDOWNS)
    # --------------------------------------------------------------------------
    raw_inputs: dict[str, float] = {}
    for group in SCENARIO_GROUPS:
        st.markdown(
            f"""
            <div class="section-card-head">
                <span class="section-num-pill">{group['num']}</span>
                <span class="section-name">{group['title']}</span>
                <div class="section-desc">{group['subtitle']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.container(border=True):
            cols = st.columns(group["cols"], gap="medium")
            for idx, field in enumerate(group["fields"]):
                opt_labels = [o[0] for o in field["options"]]
                opt_map = dict(field["options"])
                with cols[idx % group["cols"]]:
                    chosen = st.selectbox(
                        field["label"],
                        options=opt_labels,
                        index=field["default_idx"],
                        key=f"inp_{field['key']}",
                    )
                    raw_inputs[field["key"]] = opt_map[chosen]

    # --------------------------------------------------------------------------
    # SECTION 3: EXECUTIVE COMMUNICATION INPUT
    # --------------------------------------------------------------------------
    st.markdown(
        """
        <div class="section-card-head">
            <span class="section-num-pill">04</span>
            <span class="section-name">Executive Communication Input (FinBERT NLP)</span>
            <div class="section-desc">
                Enter earnings call commentary or management guidance to extract 50-D PCA semantics and sentiment polarity.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    commentary_text = st.text_area(
        "Earnings Call / Management Guidance Commentary",
        value=DEFAULT_COMMENTARY,
        height=120,
        label_visibility="collapsed",
        placeholder="Paste executive earnings commentary or forward guidance here...",
    )

    # --------------------------------------------------------------------------
    # SECTION 4: OPTIONAL CREDIT & LOAN UNDERWRITING SIMULATOR (GATE 2 & GATE 3)
    # --------------------------------------------------------------------------
    with st.expander("💳 Credit & Loan Underwriting Simulator (RBI Gate 2 & Gate 3 Parameters)", expanded=True):
        u_col1, u_col2, u_col3, u_col4 = st.columns(4, gap="medium")
        with u_col1:
            bureau_score = st.number_input(
                "Bureau Score (300–900, set 0 for Thin-File)",
                min_value=0,
                max_value=900,
                value=760,
                step=10,
            )
        with u_col2:
            monthly_income = st.number_input(
                "Monthly Assessed Income (INR)",
                min_value=1000.0,
                value=250000.0,
                step=10000.0,
                format="%.0f",
            )
        with u_col3:
            existing_emi = st.number_input(
                "Existing Monthly EMI Obligations (INR)",
                min_value=0.0,
                value=40000.0,
                step=5000.0,
                format="%.0f",
            )
        with u_col4:
            proposed_loan = st.number_input(
                "Proposed Loan Amount (INR)",
                min_value=10000.0,
                value=1200000.0,
                step=50000.0,
                format="%.0f",
            )

        u_col5, u_col6, u_col7, u_col8 = st.columns(4, gap="medium")
        with u_col5:
            annual_rate = st.number_input(
                "Annual Interest Rate (%)",
                min_value=1.0,
                max_value=48.0,
                value=14.5,
                step=0.25,
                format="%.2f",
            )
        with u_col6:
            tenure_months = st.number_input(
                "Tenure (Months)",
                min_value=3,
                max_value=360,
                value=36,
                step=6,
            )
        with u_col7:
            policy_foir_pct = st.number_input(
                "Lender Policy FOIR Cap (%)",
                min_value=10.0,
                max_value=90.0,
                value=50.0,
                step=5.0,
                format="%.0f",
            )
        with u_col8:
            st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
            kyc_verified = st.checkbox("KYC & Bank Mandate Verified", value=True)

    # Primary Action Button
    st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)
    run_clicked = st.button("🚀 Run PRISM Intelligence Prediction", type="primary", width="stretch")

    if run_clicked:
        with st.spinner("Executing FinBERT encoding, 69-feature alignment, ensemble inference, and TreeSHAP..."):
            tokenizer, finbert_model = load_finbert_model()
            X_input, sent_probs, tone_margin_div = build_feature_vector(
                raw_inputs=raw_inputs,
                commentary_text=commentary_text,
                scaler=scaler,
                pca=pca,
                feature_columns=feature_columns,
                tokenizer=tokenizer,
                finbert_model=finbert_model,
            )

            # Primary selected model inference
            primary_model = load_model_artifact(primary_model_file)
            pred_idx, pred_label, pred_conf, prob_map = decode_model_prediction(
                primary_model, X_input, label_encoder
            )

            # 3-Booster consensus for the selected horizon
            lgb_model = load_model_artifact(f"{horizon_prefix}lightgbm_combined.pkl")
            xgb_model = load_model_artifact(f"{horizon_prefix}xgboost_combined.pkl")
            cb_model = load_model_artifact(f"{horizon_prefix}catboost_combined.pkl")

            _, lgb_pred, lgb_conf, _ = decode_model_prediction(lgb_model, X_input, label_encoder)
            _, xgb_pred, xgb_conf, _ = decode_model_prediction(xgb_model, X_input, label_encoder)
            _, cb_pred, cb_conf, _ = decode_model_prediction(cb_model, X_input, label_encoder)

            # Local SHAP attribution
            if engine_slug == "xgboost":
                shap_file = "shap_explainer_xgboost.pkl"
                explainer_name = "XGBoost TreeSHAP"
            else:
                shap_file = "shap_explainer_lightgbm.pkl"
                explainer_name = "LightGBM TreeSHAP"
            shap_explainer = load_shap_explainer(shap_file)
            shap_vals_raw = shap_explainer.shap_values(X_input)
            if isinstance(shap_vals_raw, list):
                shap_1d = np.asarray(shap_vals_raw[pred_idx])[0]
            else:
                shap_arr = np.asarray(shap_vals_raw)
                shap_1d = shap_arr[0, :, pred_idx] if shap_arr.ndim == 3 else shap_arr[0]

            shap_fig, top_drivers = render_shap_bar_chart(
                shap_values_1d=shap_1d,
                feature_names=list(X_input.columns),
                feature_values=X_input.iloc[0].values,
                pred_label=pred_label,
                explainer_name=explainer_name,
            )

            # Underwriting Gate 2 & Gate 3
            policy_foir_cap = float(policy_foir_pct) / 100.0
            foir_metrics = compute_emi_and_foir(
                monthly_income=float(monthly_income),
                existing_monthly_emi=float(existing_emi),
                proposed_loan_amount=float(proposed_loan),
                annual_interest_rate=float(annual_rate),
                tenure_months=int(tenure_months),
                policy_foir_cap=policy_foir_cap,
            )
            _ = evaluate_risk_indicators(raw_inputs)
            underwriting_result = evaluate_three_gate_underwriting(
                financial_row=raw_inputs,
                lgb_pred=lgb_pred,
                lgb_conf=lgb_conf,
                xgb_pred=xgb_pred,
                xgb_conf=xgb_conf,
                cb_pred=cb_pred,
                cb_conf=cb_conf,
                bureau_score=int(bureau_score),
                kyc_verified=bool(kyc_verified),
                foir_metrics=foir_metrics,
                policy_foir_cap=policy_foir_cap,
            )

            dom_sent_key = max(sent_probs, key=sent_probs.get)
            dom_sent_label = dom_sent_key.capitalize()
            dom_sent_conf = sent_probs[dom_sent_key]

            horizon_short = "Next-Quarter (t -> t+1)" if horizon_prefix else "Quarter t"
            briefing_text = generate_decision_insight(
                company_name="Forward Scenario",
                quarter_str=horizon_short,
                lgb_pred=lgb_pred,
                lgb_conf=lgb_conf,
                xgb_pred=xgb_pred,
                xgb_conf=xgb_conf,
                cb_pred=cb_pred,
                cb_conf=cb_conf,
                market_sentiment=dom_sent_label,
                top_drivers=top_drivers,
                underwriting_result=underwriting_result,
                foir_metrics=foir_metrics,
            )

        # ----------------------------------------------------------------------
        # RESULTS DASHBOARD: TOP KPI ROW (3 CARDS)
        # ----------------------------------------------------------------------
        st.markdown("### Intelligence & Signal Synthesis")
        k_col1, k_col2, k_col3 = st.columns(3, gap="medium")

        # Card 1: Primary Model Forecast
        with k_col1:
            p_color = CLASS_COLORS.get(pred_label, "#388BFD")
            trend_badge = TREND_BADGES.get(pred_label, pred_label.upper())
            with st.container(border=True):
                st.markdown(
                    f"""
                    <div class="kpi-label">Primary Model Forecast</div>
                    <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:0.6rem;">
                        <span class="badge-pill" style="background:{p_color}22; color:{p_color}; border:1px solid {p_color}; font-size:1.6rem; padding:0.35rem 0.95rem;">
                            {html.escape(trend_badge)}
                        </span>
                        <span style="font-size:2.4rem; font-weight:800; color:#F8FAFC; line-height:1;">{pred_conf*100:.2f}%</span>
                    </div>
                    <div style="margin-top:0.45rem;">
                        <span class="meta-chip">{html.escape(selected_engine_label)}</span>
                        <span class="meta-chip">{html.escape(horizon_short)}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.plotly_chart(render_probability_bar(prob_map), width="stretch", config={"displayModeBar": False})

        # Card 2: 3-Booster Consensus
        with k_col2:
            cons_label = underwriting_result["consensus_outlook"]
            cons_color = (
                "#2EA043"
                if "Positive" in cons_label or "Increase" in cons_label
                else "#F85149"
                if "Adverse" in cons_label or "Decline" in cons_label
                else "#D29922"
            )
            booster_items = [
                ("LightGBM", lgb_pred, lgb_conf),
                ("XGBoost", xgb_pred, xgb_conf),
                ("CatBoost", cb_pred, cb_conf),
            ]
            rows_html = ""
            for b_name, b_pred, b_conf in booster_items:
                b_col = CLASS_COLORS.get(b_pred, "#8B949E")
                rows_html += (
                    f'<div class="booster-row">'
                    f'<span style="color:#E2E8F0; font-weight:600;">{b_name}</span>'
                    f'<span style="color:{b_col}; font-weight:700;">{b_pred} ({b_conf*100:.2f}%)</span>'
                    f"</div>"
                )
            with st.container(border=True):
                st.markdown(
                    f"""
                    <div class="kpi-card-inner">
                        <div>
                            <div class="kpi-label">3-Booster Consensus ({html.escape(horizon_short)})</div>
                            <div style="margin-bottom:0.85rem;">
                                <span class="badge-pill" style="background:{cons_color}22; color:{cons_color}; border:1px solid {cons_color}; font-size:1.2rem;">
                                    {html.escape(cons_label)}
                                </span>
                            </div>
                            {rows_html}
                        </div>
                        <div>
                            <span class="score-pill">
                                Fundamental Accounting Score: {int(X_input['fundamental_accounting_score'].iloc[0])} / 6
                            </span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        # Card 3: FinBERT & Cross-Modal Signal
        with k_col3:
            s_color = (
                "#2EA043"
                if dom_sent_label == "Positive"
                else "#F85149"
                if dom_sent_label == "Negative"
                else "#D29922"
            )
            net_sent = sent_probs["positive"] - sent_probs["negative"]
            if net_sent > 0.15 and raw_inputs["operating_margin"] <= 0.05:
                div_status = "Bullish Rhetoric / Weak Margin Warning"
                div_color = "#D29922"
            elif net_sent < -0.15 and raw_inputs["operating_margin"] >= 0.15:
                div_status = "Cautious Tone / Resilient Margin"
                div_color = "#38BDF8"
            else:
                div_status = "Aligned (Narrative & Margin Consistent)"
                div_color = "#10B981"

            with st.container(border=True):
                st.markdown(
                    f"""
                    <div class="kpi-card-inner">
                        <div>
                            <div class="kpi-label">FinBERT &amp; Cross-Modal Signal</div>
                            <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:0.6rem; margin-bottom:0.75rem;">
                                <span class="badge-pill" style="background:{s_color}22; color:{s_color}; border:1px solid {s_color}; font-size:1.4rem; padding:0.32rem 0.9rem;">
                                    {dom_sent_label}
                                </span>
                                <span style="font-size:2.2rem; font-weight:800; color:#F8FAFC; line-height:1;">{dom_sent_conf*100:.2f}%</span>
                            </div>
                            <div class="booster-row">
                                <span style="color:#94A3B8;">Tone Breakdown</span>
                                <span style="color:#F8FAFC; font-weight:600;">
                                    +{sent_probs['positive']*100:.2f}% &bull; ~{sent_probs['neutral']*100:.2f}% &bull; -{sent_probs['negative']*100:.2f}%
                                </span>
                            </div>
                            <div class="booster-row">
                                <span style="color:#94A3B8;">Tone &times; Margin Index</span>
                                <span style="color:#F8FAFC; font-weight:700; font-size:1.1rem;">{tone_margin_div:+.3f}</span>
                            </div>
                        </div>
                        <div>
                            <span class="badge-pill" style="background:{div_color}1F; color:{div_color}; border:1px solid {div_color}; font-size:0.95rem;">
                                {html.escape(div_status)}
                            </span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        # ----------------------------------------------------------------------
        # INTERACTIVE SHAP FEATURE ATTRIBUTION CHART
        # ----------------------------------------------------------------------
        st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.plotly_chart(shap_fig, width="stretch")

        # ----------------------------------------------------------------------
        # RBI-ALIGNED THREE-GATE UNDERWRITING & DECISION BRIEFING CARD
        # ----------------------------------------------------------------------
        st.markdown("### 🛡️ RBI-Aligned Three-Gate Credit & Underwriting Assessment")
        dec = underwriting_result["decision"]
        dec_color = DECISION_COLORS.get(dec, "#388BFD")
        dec_badge = DECISION_BADGES.get(dec, dec.upper())

        with st.container(border=True):
            st.markdown(
                f"""
                <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:0.85rem; margin-bottom:1.1rem;">
                    <div>
                        <div class="kpi-label">Gate 3 Sanction Decision</div>
                        <span class="badge-pill" style="background:{dec_color}22; color:{dec_color}; border:1px solid {dec_color}; font-size:1.45rem; font-weight:800; padding:0.45rem 1.15rem;">
                            {html.escape(dec_badge)}
                        </span>
                    </div>
                    <div style="color:#CBD5E1; font-size:1.0rem; max-width:700px;">
                        <strong style="color:#F8FAFC;">Gate Triggered:</strong> {html.escape(underwriting_result['gate_triggered'])}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            m1, m2, m3, m4 = st.columns(4, gap="medium")
            tile_specs = [
                (m1, "Proposed Monthly EMI", f"INR {foir_metrics['proposed_emi']:,.0f}", f"Tenor: {int(tenure_months)} mos @ {annual_rate:.2f}%"),
                (m2, "Calculated FOIR % vs. Policy Cap", f"{foir_metrics['foir_percent']:.1f}%", f"Policy Cap: {foir_metrics['policy_foir_cap_percent']:.0f}%"),
                (m3, "Monthly Residual Surplus", f"INR {foir_metrics['residual_income']:,.0f}", "Net monthly cash buffer"),
                (m4, "Max Affordable Principal", f"INR {foir_metrics['max_affordable_principal']:,.0f}", "Max sanctionable under FOIR cap"),
            ]
            for col_obj, t_lbl, t_val, t_sub in tile_specs:
                with col_obj:
                    st.markdown(
                        f"""
                        <div class="uw-tile">
                            <div class="uw-tile-label">{html.escape(t_lbl)}</div>
                            <div class="uw-tile-value">{html.escape(t_val)}</div>
                            <div class="uw-tile-sub">{html.escape(t_sub)}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            st.divider()
            rc_col, brief_col = st.columns([1, 1], gap="large")
            with rc_col:
                st.markdown("#### Structured Audit Reason Codes (`RC-*`)")
                for rc in underwriting_result["reason_codes"]:
                    st.markdown(f'<div class="rc-pill">{html.escape(rc)}</div>', unsafe_allow_html=True)
            with brief_col:
                st.markdown("#### Executive Plain-English Briefing")
                drivers_pretty = ", ".join(top_drivers[:3])
                summary_narrative = (
                    f"Under the {horizon_short} scenario, PRISM recommends {dec} with a "
                    f"{underwriting_result['consensus_outlook']} 3-booster consensus and "
                    f"{dom_sent_label} executive commentary ({dom_sent_conf*100:.2f}% FinBERT confidence). "
                    f"Post-loan FOIR stands at {foir_metrics['foir_percent']:.1f}% against the "
                    f"{foir_metrics['policy_foir_cap_percent']:.0f}% policy cap."
                )
                st.markdown(
                    f"""
                    <div class="briefing-card">
                        <div class="briefing-lead">{html.escape(summary_narrative)}</div>
                        <div class="briefing-row">
                            <span class="briefing-row-label">Multimodal Consensus (Gate 1)</span>
                            <span class="briefing-row-val">
                                <strong>{html.escape(underwriting_result['consensus_outlook'])}</strong>
                                &nbsp;&mdash;&nbsp; LightGBM: {html.escape(lgb_pred)} ({lgb_conf*100:.2f}%) &bull;
                                XGBoost: {html.escape(xgb_pred)} ({xgb_conf*100:.2f}%) &bull;
                                CatBoost: {html.escape(cb_pred)} ({cb_conf*100:.2f}%)
                            </span>
                        </div>
                        <div class="briefing-row">
                            <span class="briefing-row-label">Top TreeSHAP Drivers</span>
                            <span class="briefing-row-val">{html.escape(drivers_pretty)}</span>
                        </div>
                        <div class="briefing-row" style="margin-bottom:0;">
                            <span class="briefing-row-label">Debt Service &amp; Affordability (Gate 2)</span>
                            <span class="briefing-row-val">
                                EMI: <strong>INR {foir_metrics['proposed_emi']:,.0f}/mo</strong> &bull;
                                FOIR: <strong>{foir_metrics['foir_percent']:.1f}%</strong> &bull;
                                Max Principal: <strong>INR {foir_metrics['max_affordable_principal']:,.0f}</strong>
                            </span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                with st.expander("View Raw Audit Briefing Transcript", expanded=False):
                    st.code(briefing_text, language="text")

            st.markdown(
                f'<div class="gov-notice">🛡️ <strong>RBI Digital Lending Governance &amp; KFS/APR Notice:</strong> {html.escape(underwriting_result["governance_note"])}</div>',
                unsafe_allow_html=True,
            )
    else:
        st.info(
            "Configure the scenario dropdowns, executive commentary, and underwriting parameters above, "
            "then click **🚀 Run PRISM Intelligence Prediction** to run live multimodal inference."
        )

    # --------------------------------------------------------------------------
    # ALL-MODELS COMPARISON & BENCHMARK EXPLORER
    # --------------------------------------------------------------------------
    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
    with st.expander("📊 Explore Offline Holdout Benchmark & All 7 Models", expanded=False):
        comp_df, nextqtr_df = load_benchmark_tables()
        tab1, tab2, tab3 = st.tabs(
            [
                "Next-Quarter (t -> t+1) Benchmark",
                "Quarter t Modality Ablation (21 Runs)",
                "Saved Evaluation Charts",
            ]
        )
        with tab1:
            st.caption("Chronological holdout evaluation across all 7 architectures for Next-Quarter (t -> t+1) forecasting.")
            st.dataframe(nextqtr_df, width="stretch", hide_index=True)
        with tab2:
            st.caption("Contemporaneous Quarter t comparison across Financial-only, Communication-only, and Combined modalities.")
            st.dataframe(comp_df, width="stretch", hide_index=True)
        with tab3:
            c1, c2 = st.columns(2, gap="medium")
            with c1:
                st.image(
                    str(RESULTS_DIR / "model_comparison_bar_chart.png"),
                    caption="All-Models Holdout Performance Comparison",
                    width="stretch",
                )
            with c2:
                st.image(
                    str(RESULTS_DIR / "shap_global_multiclass_bar.png"),
                    caption="Global Multiclass TreeSHAP Feature Importance",
                    width="stretch",
                )
            st.image(
                str(RESULTS_DIR / "confusion_matrices_2x3_grid.png"),
                caption="Holdout Confusion Matrices Across Core Architectures",
                width="stretch",
            )


if __name__ == "__main__":
    main()
