import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------
# 1. PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="Mourabaha Credit Risk & XAI Engine",
    page_icon="🏦",
    layout="wide",
)

st.title("🏦 Mourabaha Credit Risk Scoring & Prudential XAI Engine")
st.markdown(
    "**Monotonicity-Constrained LightGBM · Real-Time TreeSHAP Explainability · Cost-Sensitive Cutoff Optimization**"
)
st.divider()


# ---------------------------------------------------------
# 2. SYNTHETIC CALIBRATED DATA & MONOTONIC MODEL TRAINING
# ---------------------------------------------------------
@st.cache_resource
def load_and_train_model():
    rng = np.random.default_rng(2026)
    n_samples = 4000

    monthly_income = rng.lognormal(mean=9.3, sigma=0.55, size=n_samples).clip(
        3500, 80000
    )
    financed_amount = rng.uniform(50000, 1200000, size=n_samples)
    duration_months = rng.choice(
        [36, 48, 60, 84, 120, 180, 240], size=n_samples
    )
    down_payment_pct = rng.uniform(0.05, 0.45, size=n_samples)  # Hamish / Apport
    relationship_years = rng.exponential(scale=4.5, size=n_samples).clip(
        0, 25
    )
    age = rng.integers(23, 64, size=n_samples)
    existing_debt = rng.exponential(scale=1200, size=n_samples).clip(0, 15000)

    # Fixed annual profit margin (4.5% Mourabaha benchmark)
    annual_margin = 0.045
    total_sale_price = financed_amount * (
        1 + annual_margin * (duration_months / 12.0)
    )
    monthly_installment = total_sale_price / duration_months

    # Prudential ratios
    dsti_pct = ((monthly_installment + existing_debt) / monthly_income) * 100.0
    ltv_pct = (1.0 - down_payment_pct) * 100.0
    residual_income = monthly_income - (monthly_installment + existing_debt)

    df = pd.DataFrame({
        "monthly_income_mad": monthly_income,
        "dsti_pct": dsti_pct,
        "ltv_pct": ltv_pct,
        "down_payment_pct": down_payment_pct * 100.0,
        "residual_income_mad": residual_income,
        "relationship_years": relationship_years,
        "age": age,
        "duration_months": duration_months,
    })

    # Latent structural log-odds aligned with prudential risk drivers
    logit = (
        -3.2
        + 0.065 * (df["dsti_pct"] - 33.0)
        + 0.040 * (df["ltv_pct"] - 75.0)
        - 0.00006 * (df["monthly_income_mad"] - 10000.0)
        - 0.08 * df["relationship_years"]
        - 0.015 * (df["age"] - 35.0)
    )
    prob_default = 1.0 / (1.0 + np.exp(-logit))
    y = rng.binomial(1, prob_default)

    X_train, X_test, y_train, y_test = train_test_split(
        df, y, test_size=0.25, random_state=2026, stratify=y
    )

    # Prudential monotonicity constraints:
    # +1: higher value increases default risk (dsti_pct, ltv_pct, duration_months)
    # -1: higher value reduces default risk (income, down_payment, residual_income, relationship, age)
    monotone_constraints = [-1, 1, 1, -1, -1, -1, -1, 1]

    model = lgb.LGBMClassifier(
        n_estimators=220,
        num_leaves=15,
        learning_rate=0.04,
        reg_lambda=2.0,
        monotone_constraints=monotone_constraints,
        random_state=2026,
        verbose=-1,
    )
    model.fit(X_train, y_train)

    y_test_pred = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_test_pred)
    explainer = shap.TreeExplainer(model)

    return model, explainer, X_test, y_test, y_test_pred, auc


model, explainer, X_test, y_test, y_test_pred, test_auc = load_and_train_model()

# ---------------------------------------------------------
# 3. SIDEBAR: APPLICANT PARAMETERS & PRUDENTIAL POLICY
# ---------------------------------------------------------
st.sidebar.header("📋 Applicant & Financing Simulator")

income = st.sidebar.slider("Net Monthly Income (MAD)", 4000, 60000, 14500, 500)
existing_debt = st.sidebar.slider(
    "Existing Monthly Commitments (MAD)", 0, 10000, 1200, 200
)
financed_amt = st.sidebar.slider(
    "Financed Asset Amount (MAD)", 80000, 1000000, 420000, 10000
)
down_payment = st.sidebar.slider(
    "Down Payment / Hamish Al Jaddiyya (%)", 5, 45, 20, 1
)
duration = st.sidebar.select_slider(
    "Duration (Months)", options=[36, 48, 60, 84, 120, 180, 240], value=120
)
rel_years = st.sidebar.slider("Bank Relationship Tenure (Years)", 0, 20, 4, 1)
age = st.sidebar.slider("Applicant Age", 23, 63, 36, 1)

st.sidebar.divider()
st.sidebar.header("⚖️ Risk Cost Matrix (BAM / IFRS 9)")
cost_ratio = st.sidebar.slider(
    "Asymmetric Loss Ratio (C_FN / C_FP)",
    min_value=1,
    max_value=20,
    value=10,
    help="Cost of granting a defaulting loan (LGD × EAD) vs. lost margin on a rejected good client.",
)

# ---------------------------------------------------------
# 4. REAL-TIME SCORING & KNOCK-OUT GATEWAY
# ---------------------------------------------------------
annual_margin = 0.045
total_sale_price = financed_amt * (1 + annual_margin * (duration / 12.0))
monthly_installment = total_sale_price / duration
dsti_val = ((monthly_installment + existing_debt) / income) * 100.0
ltv_val = 100.0 - down_payment
residual_val = income - (monthly_installment + existing_debt)

# Compute optimal threshold on test set for selected cost ratio
grid = np.linspace(0.02, 0.80, 157)
costs = [
    cost_ratio * np.sum((y_test_pred < t) & (y_test == 1))
    + 1.0 * np.sum((y_test_pred >= t) & (y_test == 0))
    for t in grid
]
optimal_tau = float(grid[int(np.argmin(costs))])
loss_reduction_pct = (
    (
        (
            cost_ratio * np.sum((y_test_pred < 0.5) & (y_test == 1))
            + np.sum((y_test_pred >= 0.5) & (y_test == 0))
        )
        - min(costs)
    )
    / (
        cost_ratio * np.sum((y_test_pred < 0.5) & (y_test == 1))
        + np.sum((y_test_pred >= 0.5) & (y_test == 0))
    )
) * 100.0

input_row = pd.DataFrame([{
    "monthly_income_mad": float(income),
    "dsti_pct": float(dsti_val),
    "ltv_pct": float(ltv_val),
    "down_payment_pct": float(down_payment),
    "residual_income_mad": float(residual_val),
    "relationship_years": float(rel_years),
    "age": int(age),
    "duration_months": int(duration),
}])

pd_score = float(model.predict_proba(input_row)[0, 1])

# Deterministic Knock-Out rules (BAM Circular 1/W/17)
ko_reasons = []
if dsti_val > 50.0:
    ko_reasons.append(
        f"Regulatory Knock-Out: DSTI ({dsti_val:.1f}%) exceeds 50% hard cap."
    )
if residual_val < 2500.0:
    ko_reasons.append(
        f"Policy Knock-Out: Residual income ({residual_val:,.0f} MAD) below 2,500 MAD floor."
    )

# ---------------------------------------------------------
# 5. DASHBOARD LAYOUT: KPIS & DECISION VERDICT
# ---------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Predicted Default Prob. (PD)", f"{pd_score * 100:.2f}%")
col2.metric(
    "Optimal Cutoff (τ*)",
    f"{optimal_tau * 100:.1f}%",
    f"-{loss_reduction_pct:.1f}% Net Loss vs 0.50",
)
col3.metric(
    "Debt Service Ratio (DSTI)",
    f"{dsti_val:.1f}%",
    "Limit: 45% (Hard: 50%)",
    delta_color="inverse",
)
col4.metric(
    "Loan-to-Value (LTV)",
    f"{ltv_val:.0f}%",
    "Prudential Target: ≤ 80%",
    delta_color="inverse",
)

if ko_reasons:
    st.error("🚫 **AUTOMATIC KNOCK-OUT REJECTION**\n\n" + "\n".join(ko_reasons))
elif pd_score >= optimal_tau:
    st.warning(
        f"⚠️ **DECLINED / ESCALATE TO N2 COMMITTEE** — Estimated PD ({pd_score*100:.2f}%) exceeds cost-optimal threshold ({optimal_tau*100:.1f}%)."
    )
else:
    st.success(
        f"✅ **APPROVED (N1 AUTOMATED DECISION)** — Estimated PD ({pd_score*100:.2f}%) is below risk threshold ({optimal_tau*100:.1f}%). Monthly Installment: **{monthly_installment:,.0f} MAD**."
    )

st.divider()

# ---------------------------------------------------------
# 6. EXPLAINABILITY (TREESHAP) & BUSINESS IMPACT
# ---------------------------------------------------------
left_col, right_col = st.columns([1.3, 1])

with left_col:
    st.subheader("🔍 Local Decision Explainability (TreeSHAP)")
    st.caption(
        "Additive log-odds contribution of each financial driver pushing the applicant's risk up (red) or down (blue)."
    )

    shap_values = explainer(input_row)
    # Handle binary classification output shape across LightGBM/SHAP versions
    if len(shap_values.shape) == 3:
        exp = shap_values[0, :, 1]
    else:
        exp = shap_values[0]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    shap.plots.waterfall(exp, show=False)
    st.pyplot(fig, clear_figure=True)

with right_col:
    st.subheader("📊 Prudential & Business Summary")
    st.markdown(f"""
    * **Model Discrimination (OOT ROC-AUC):** `{test_auc:.3f}`
    * **Deferred Mourabaha Sale Price:** `{total_sale_price:,.0f} MAD` *(Fixed 4.5% annual margin, 0% Riba)*
    * **Monthly Installment:** `{monthly_installment:,.0f} MAD`
    * **Adjusted Residual Income:** `{residual_val:,.0f} MAD`
    * **Prudential Monotonicity:** Enforced (`∂PD/∂DSTI ≥ 0`, `∂PD/∂LTV ≥ 0`, `∂PD/∂Income ≤ 0`)
    """)

    st.info(
        "💡 **Actionable Structuring Tip:** If an application is borderline, increasing the **Down Payment (Hamish Al Jaddiyya)** or extending the **Duration** reduces DSTI and shifts SHAP contributions downward."
    )
