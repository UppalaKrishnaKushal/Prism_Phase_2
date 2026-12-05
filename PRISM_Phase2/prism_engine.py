"""
PRISM Phase 2: Portable RBI-Aligned Three-Gate Underwriting & Decision Insights Engine.
Designed for seamless import in both Google Colab and local Windows/VS Code Streamlit apps.
"""

import numpy as np
import pandas as pd


def compute_emi_and_foir(
    monthly_income: float,
    existing_monthly_emi: float,
    proposed_loan_amount: float,
    annual_interest_rate: float,
    tenure_months: int,
    policy_foir_cap: float = 0.50
) -> dict:
    """
    Computes reducing-balance monthly EMI, Fixed Obligation to Income Ratio (FOIR),
    residual surplus, and maximum affordable principal under lender policy.
    Note: Policy thresholds are lender-configurable illustrative parameters, not universal RBI mandates.
    """
    monthly_rate = (annual_interest_rate / 100.0) / 12.0
    if tenure_months <= 0:
        proposed_emi = 0.0
    elif monthly_rate == 0:
        proposed_emi = proposed_loan_amount / tenure_months
    else:
        factor = (1 + monthly_rate) ** tenure_months
        proposed_emi = proposed_loan_amount * monthly_rate * factor / (factor - 1)

    total_obligations = existing_monthly_emi + proposed_emi
    foir = (total_obligations / monthly_income) if monthly_income > 0 else 1.0
    residual_income = monthly_income - total_obligations

    max_total_emi = monthly_income * policy_foir_cap
    available_emi_headroom = max(0.0, max_total_emi - existing_monthly_emi)

    if available_emi_headroom <= 0 or tenure_months <= 0:
        max_affordable_principal = 0.0
    elif monthly_rate == 0:
        max_affordable_principal = available_emi_headroom * tenure_months
    else:
        factor = (1 + monthly_rate) ** tenure_months
        max_affordable_principal = available_emi_headroom * (factor - 1) / (monthly_rate * factor)

    return {
        "proposed_emi": round(float(proposed_emi), 2),
        "total_monthly_obligations": round(float(total_obligations), 2),
        "foir_ratio": round(float(foir), 4),
        "foir_percent": round(float(foir * 100.0), 2),
        "residual_income": round(float(residual_income), 2),
        "available_emi_headroom": round(float(available_emi_headroom), 2),
        "max_affordable_principal": round(float(max_affordable_principal), 2),
        "policy_foir_cap_percent": round(float(policy_foir_cap * 100.0), 1)
    }


def evaluate_risk_indicators(row: dict) -> list:
    """
    Gate 2A: Evaluates empirical corporate/MSME financial solvency and liquidity flags
    from unscaled XBRL accounting ratios.
    """
    flags = []

    op_margin = row.get("operating_margin", np.nan)
    if pd.notna(op_margin) and op_margin < 0.05:
        flags.append("RC-MARGIN: Margin Compression (Sub-5% Operating Margin)")

    cash_ratio = row.get("cash_to_assets", np.nan)
    if pd.notna(cash_ratio) and cash_ratio < 0.05:
        flags.append("RC-LIQUIDITY: Liquidity Strain (Cash < 5% of Total Assets)")

    rev_growth = row.get("revenue_growth", np.nan)
    net_growth = row.get("net_income_growth", np.nan)
    if pd.notna(rev_growth) and pd.notna(net_growth):
        if rev_growth >= 0 and net_growth < -0.05:
            flags.append("RC-COST: Cost Inflation Squeeze (Revenue Up, Net Income Contracting)")

    liab_ratio = row.get("liabilities_to_assets", np.nan)
    if pd.notna(liab_ratio) and liab_ratio > 0.85:
        flags.append("RC-LEVERAGE: High Leverage Exposure (Liabilities > 85% of Assets)")

    ocf_ratio = row.get("operating_cashflow_ratio", np.nan)
    if pd.notna(ocf_ratio) and ocf_ratio < 0:
        flags.append("RC-CASHFLOW: Operating Cash Flow Deficit (Negative OCF/Revenue)")

    return flags


def evaluate_three_gate_underwriting(
    financial_row: dict,
    lgb_pred: str,
    lgb_conf: float,
    xgb_pred: str,
    xgb_conf: float,
    cb_pred: str,
    cb_conf: float,
    bureau_score: int = None,
    kyc_verified: bool = True,
    foir_metrics: dict = None,
    policy_foir_cap: float = 0.50
) -> dict:
    """
    RBI Digital Lending Directions (2025)-Aligned Three-Gate Underwriting Engine:
      - Gate 1: Predictive Risk Signal (Multimodal ML Consensus & Bureau Band)
      - Gate 2: Affordability & Solvency Verification (XBRL Health + FOIR/DTI Capacity)
      - Gate 3: Reason-Coded Governance Decision (Approve / Modify Terms / Refer / Reject)
    """
    reason_codes = []

    # --- GATE 3 COMPLIANCE / KYC PRE-CHECK ---
    if not kyc_verified:
        return {
            "decision": "Reject",
            "gate_triggered": "Gate 3 (KYC / Compliance Failure)",
            "consensus_outlook": "Blocked",
            "reason_codes": ["RC-KYC-FAIL: Mandatory KYC / Identity / Bank-Account Verification Failed"],
            "risk_flags": [],
            "governance_note": "Application halted under RBI Digital Lending KYC & identity verification controls."
        }

    # --- GATE 1: PREDICTIVE RISK SIGNAL (3-MODEL CONSENSUS + OPTIONAL BUREAU BAND) ---
    preds = [lgb_pred, xgb_pred, cb_pred]
    if preds.count("Increase") >= 2:
        consensus = "Positive (Increase)"
    elif preds.count("Decline") >= 2:
        consensus = "Adverse (Decline)"
    elif len(set(preds)) == 1:
        consensus = f"Unanimous ({preds[0]})"
    else:
        consensus = "Divergent Signals"

    thin_file = bureau_score is None or bureau_score <= 0
    low_bureau = (bureau_score is not None and bureau_score > 0 and bureau_score < 650)

    if thin_file:
        reason_codes.append("RC-THIN-FILE: No/Thin Bureau Score — Alternate Cash-Flow Assessment Required")
    elif low_bureau:
        reason_codes.append(f"RC-BUREAU-LOW: Bureau Score ({bureau_score}/900) Below Preferred Band")
    else:
        reason_codes.append(f"RC-BUREAU-OK: Bureau Score ({bureau_score}/900) Within Acceptable Range")

    if "Adverse" in consensus:
        reason_codes.append("RC-ML-DECLINE: Multimodal Ensemble Forecasts Profitability Contraction")
    elif "Divergent" in consensus:
        reason_codes.append("RC-ML-DIVERGENT: Divergent Ensemble Trajectory Signals — Manual Review Recommended")
    else:
        reason_codes.append(f"RC-ML-SUPPORTIVE: Ensemble Outlook {consensus}")

    # --- GATE 2: AFFORDABILITY & SOLVENCY VERIFICATION ---
    solvency_flags = evaluate_risk_indicators(financial_row)
    reason_codes.extend(solvency_flags)

    foir_breach = False
    negative_surplus = False
    if foir_metrics is not None:
        if foir_metrics["residual_income"] <= 0:
            negative_surplus = True
            reason_codes.append(
                f"RC-SURPLUS-DEFICIT: Negative Residual Surplus (INR {foir_metrics['residual_income']:,.0f}/mo)"
            )
        elif foir_metrics["foir_ratio"] > policy_foir_cap:
            foir_breach = True
            reason_codes.append(
                f"RC-FOIR-CAP: FOIR ({foir_metrics['foir_percent']:.1f}%) Exceeds Lender Policy Cap ({policy_foir_cap*100:.0f}%)"
            )
        else:
            reason_codes.append(
                f"RC-FOIR-OK: FOIR ({foir_metrics['foir_percent']:.1f}%) Within Policy Cap ({policy_foir_cap*100:.0f}%)"
            )

    # --- GATE 3: FINAL REASON-CODED DECISION SYNTHESIS ---
    severe_solvency_count = len(solvency_flags)

    if negative_surplus or (low_bureau and "Adverse" in consensus and severe_solvency_count >= 2):
        decision = "Reject"
        gate_triggered = "Gate 2 / Gate 1 (Unaffordable Obligations & High Default Risk)"
    elif foir_breach:
        decision = "Approve with Modified Terms"
        gate_triggered = "Gate 2 (Affordability Sizing — Reduce Principal / Extend Tenor)"
    elif thin_file or "Divergent" in consensus or low_bureau or severe_solvency_count >= 2:
        decision = "Refer for Manual Review"
        gate_triggered = "Gate 1 / Gate 2 (Thin-File, Signal Divergence, or Solvency Review)"
    elif "Adverse" in consensus or severe_solvency_count == 1:
        decision = "Approve with Modified Terms"
        gate_triggered = "Gate 1 / Gate 2 (Risk-Based Pricing & Covenant Conditions)"
    else:
        decision = "Approve"
        gate_triggered = "All Gates Passed (Predictive Risk, Solvency & Affordability Verified)"

    governance_note = (
        "Governance & RBI Compliance Notice: Bureau score is a historical credit-behaviour input, "
        "not a standalone approval guarantee. Policy FOIR caps are lender-configurable, not universal RBI rules. "
        "CIC records update on a fortnightly cycle; borrowers retain full rights to dispute reporting inaccuracies "
        "and review the Key Facts Statement (KFS) & APR prior to execution."
    )

    return {
        "decision": decision,
        "gate_triggered": gate_triggered,
        "consensus_outlook": consensus,
        "reason_codes": reason_codes,
        "risk_flags": solvency_flags if solvency_flags else ["No Immediate XBRL Solvency Flags"],
        "governance_note": governance_note
    }


def generate_decision_insight(
    company_name: str,
    quarter_str: str,
    lgb_pred: str,
    lgb_conf: float,
    xgb_pred: str,
    xgb_conf: float,
    cb_pred: str,
    cb_conf: float,
    market_sentiment: str,
    top_drivers: list,
    underwriting_result: dict,
    foir_metrics: dict = None
) -> str:
    """
    Produces a structured executive & underwriting plain-English briefing combining
    multimodal ML consensus, Tree-SHAP drivers, FinBERT tone, and Three-Gate policy output.
    """
    driver_text = ", ".join(top_drivers[:3])
    reasons_text = "\n    - ".join(underwriting_result["reason_codes"])

    affordability_line = ""
    if foir_metrics is not None:
        affordability_line = (
            f"• Affordability & Debt Service (Gate 2): Proposed EMI = INR {foir_metrics['proposed_emi']:,.0f}/mo | "
            f"FOIR = {foir_metrics['foir_percent']:.1f}% (Cap: {foir_metrics['policy_foir_cap_percent']:.0f}%) | "
            f"Max Affordable Principal = INR {foir_metrics['max_affordable_principal']:,.0f}.\n"
        )

    briefing = (
        f"PRISM DECISION BRIEFING — {company_name} ({quarter_str})\n"
        f"{'-' * 72}\n"
        f"• Sanction / Risk Decision (Gate 3): [{underwriting_result['decision'].upper()}]\n"
        f"  Triggered By: {underwriting_result['gate_triggered']}\n"
        f"• Multimodal Model Consensus (Gate 1): {underwriting_result['consensus_outlook']}\n"
        f"  - LightGBM: '{lgb_pred}' ({lgb_conf*100:.1f}%) | "
        f"XGBoost: '{xgb_pred}' ({xgb_conf*100:.1f}%) | "
        f"CatBoost: '{cb_pred}' ({cb_conf*100:.1f}%)\n"
        f"• Executive Communication Tone: '{market_sentiment}' (ProsusAI/finbert)\n"
        f"• Top Global SHAP Attribution Drivers: {driver_text}\n"
        f"{affordability_line}"
        f"• Audit Reason Codes:\n    - {reasons_text}\n"
        f"• {underwriting_result['governance_note']}"
    )
    return briefing

def extract_profitability_path(
    ticker: str,
    df_source: pd.DataFrame,
    model,
    feature_cols: list,
    target_class_names: list
):
    """
    Queries chronological consecutive quarters for a given ticker,
    runs calibrated model inference across the historical progression,
    and returns a structured trajectory DataFrame and sequence string.
    """
    company_df = df_source[df_source["symbol"].str.upper() == ticker.upper()].copy()
    company_df = company_df.sort_values(by=["earnings_date", "year", "quarter"]).reset_index(drop=True)

    if len(company_df) == 0:
        return None, f"Ticker '{ticker}' not found in dataset."

    X_seq = company_df[feature_cols]
    preds = model.predict(X_seq)
    probs = model.predict_proba(X_seq)

    company_df["model_pred_idx"] = preds
    company_df["model_prediction"] = [target_class_names[int(i)] for i in preds]
    company_df["prediction_confidence"] = probs.max(axis=1)
    company_df["quarter_label"] = "Q" + company_df["quarter"].astype(str) + " " + company_df["year"].astype(str)

    path_steps = company_df["model_prediction"].tolist()
    path_str = " -> ".join(path_steps)

    return company_df, path_str
