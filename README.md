# 🏦 End-to-End Mourabaha Credit Risk Scoring & IFRS 9 Prudential Engine

**Keywords:** `Credit Risk Scoring` · `Islamic Finance (Mourabaha)` · `IFRS 9 ECL` · `LightGBM` · `Stacking Ensemble` · `TreeSHAP` · `Survival Analysis` · `Bayesian MCMC` · `MLOps` · `LangGraph RAG`

---

## 📌 Project Overview

Developed during my engineering internship at **Al Akhdar Bank** (Participatory Banking Subsidiary of *Crédit Agricole du Maroc*), this project designs an auditable, end-to-end credit risk and prudential steering system for **Mourabaha** (Sharia-compliant asset-backed) financing, compliant with **Bank Al-Maghrib (BAM)** circulars and **IFRS 9** standards.

### Initial Audit & Problem Resolution
* **Baseline Audit:** Replaced a weakly discriminating legacy logistic scorecard ($\text{AUC} = 0.6081$) and resolved severe overfitting in an unregularized LightGBM ($\text{Train AUC } 0.9055$ vs. $\text{Out-Of-Time AUC } 0.7999$).
* **Data Leakage Remediation:** Identified and fixed a post-origination target leakage in the financed amount feature ($\text{IV} = 1.5639 \rightarrow 0.2910$) by auditing and re-engineering the **Bronze → Silver** Lakehouse ingestion pipeline.

---

## 🏗️ System Architecture & Methodology

1. **Medallion Lakehouse & Data Governance (`MinIO S3`, `PySpark`, `Pydantic`):**
   * Immutable **Bronze** raw Parquet ingestion, **Silver** schema validation and PII pseudonymization (Moroccan Law 09-08), and **Gold** prudential feature store (`DSTI`, `LTV`, `Hamish Al Jaddiyya`, sector-specific resilience indices) with strict **75/25 Out-Of-Time (OOT)** temporal separation.
   * **Deterministic Knock-Out Gateway:** Pre-model regulatory filter enforcing BAM rules (Centrale des Risques, SCIP check incidents, debt-to-income cap $\text{DSR} > 50\%$, water-police authorization).

2. **Predictive PD Modeling & Economic Thresholding:**
   * **Monotonicity-Constrained LightGBM:** Enforces prudential economic constraints ($\partial \hat{y}/\partial x \le 0$ for protective factors such as income and collateral; $\ge 0$ for debt burden).
   * **Level-1 Stacking Super Learner:** Combines Optuna-tuned **XGBoost**, **LightGBM**, and **CatBoost** via $K=5$ Out-Of-Fold validation with an $L_2$-regularized logistic meta-learner.
   * **Cost-Sensitive Decision Optimization:** Minimizes asymmetric expected loss ($C_{FN}/C_{FP} = 10$), shifting the approval cutoff to $\tau^* = 0.39$ and reducing estimated net credit loss by **6.45%**.

3. **Explainability, IFRS 9 Lifetime ECL & Epistemic Uncertainty:**
   * **TreeSHAP (XAI):** Global risk driver attribution and automated local Waterfall explanations for Credit Committee decisions.
   * **Survival Analysis (`Kaplan-Meier`, `Cox PH`):** Estimates marginal default trajectories $PD_t$ to compute 12-month (Stage 1) and Lifetime (Stage 2) **Expected Credit Loss (ECL)**.
   * **Bayesian Logistic Regression (`PyMC`, `NUTS MCMC`):** Quantifies epistemic uncertainty ($\hat{R} < 1.01$) via **94% Highest Density Intervals (HDI)** to escalate borderline applications to manual N2 review.
   * **Macroeconomic Stress-Testing:** Non-linear probit shock simulation assessing NPL escalation and Basel III / BAM Circular 14/G/2013 solvency resilience ($12.80\%$ vs. $12.0\%$ regulatory floor).

4. **Industrial MLOps & Deterministic RAG Agent (`FastAPI`, `MLflow`, `LangGraph`, `Next.js`):**
   * **Low-Latency Inference:** Containerized `FastAPI` scoring + `TreeSHAP` microservice achieving **44.8 ms** mean latency (P95: 49.2 ms) with automated **PSI / KS** drift monitoring and disparate impact fairness audits ($\text{DI} > 0.94$).
   * **Deterministic StateGraph Agent (`LangGraph` + `ChromaDB`):** Strictly isolates deterministic Python financial arithmetic from LLM synthesis (`Llama 3.3`), achieving **150/150 (100%) arithmetic accuracy** on test benchmarks.

---

## 📊 Key Experimental Results

| Validation Protocol | Model | ROC-AUC | Key Operational Impact |
| :--- | :--- | :---: | :--- |
| **Protocol $P_A$ (OOT 75/25)** | Regularized Logistic ($L_2$) | `0.8124` | Interpretable WoE scorecard baseline |
| **Protocol $P_A$ (OOT 75/25)** | **Monotonic LightGBM** | **`0.9529`** | Gini = `0.9057`, PR-AUC = `0.7573` |
| **Protocol $P_B$ (Real Estate, $n=30,752$)** | Baseline Logistic | `0.6812` | Recall = `75.35%` |
| **Protocol $P_B$ (Real Estate, $n=30,752$)** | **Level-1 Stacking Champion** | **`0.7433`** | **-35.13% False Negatives** (`84.00%` Recall at $\tau=0.15$) |

---

## ⚠️ Data Confidentiality Note
*In compliance with banking secrecy laws and Moroccan Data Protection Law 09-08, no proprietary customer production data is included in this repository. All pipelines, models, and benchmarks are demonstrated on anonymized, calibrated proxy datasets.*

---

## 👤 Author

**Nouha Elidrissi** — Engineering Student in Applied Economics, Statistics & Big Data (INSEA)  
[GitHub](https://github.com/Nouha-ELIDRISSI)
