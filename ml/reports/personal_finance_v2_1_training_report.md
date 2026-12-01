# STS FINTECH – PERSONAL FINANCE CLASSIFIER V2.1
## MODEL TRAINING, CALIBRATION, AND EVALUATION AUDIT REPORT
**Milestone 2 – Step 7.4B-3 / Phase 4.2E**
**Execution Date:** 2026-11-23
**Repository:** `STS-Fintech-AI-Financial-Intelligence`
**Branch:** `feature/step-7-3b-1-v2-models`
**Candidate Bundle Path:** `ml/models/personal/v2_1/personal_finance_bundle_v2_1_candidate.joblib`
**Metadata Path:** `ml/models/personal/v2_1/personal_finance_metadata_v2_1.json`
**Governance Status:** `EXPERIMENTAL_SYNTHETIC_DATA_ONLY` (`is_production_approved: false`)
**Production Gate Status:** `FAILED_ACCEPTANCE_CRITERIA_SEE_REPORT`

---

## 1. Executive Summary

This report documents the end-to-end training, calibration, threshold selection, and out-of-sample evaluation of **Personal Finance Classifier V2.1 Candidate** using the accepted 85,000-row synthetic dataset (`ml/data/personal/v2_1/`). 

In strict adherence to financial engineering safety and ML governance standards:
- **Zero Production Deployment:** The model artifact is stored strictly in `ml/models/personal/v2_1/` as an experimental candidate. It has **NOT** been registered into `model_loader.py` or exposed via `/internal/v2/health` or `/internal/v2/personal/classify`.
- **Zero ExpenseTrack1 Alterations:** The Node.js repository `ExpenseTrack1` remains completely untouched on `feature/ai-microservice-client-step-7-4b-3`.
- **Zero Regressions:** All 68 existing unit/integration tests for enterprise V2 models and V1 personal classifier pass with zero errors, and all 14 new V2.1 model integrity tests pass (82/82 total tests passing).
- **Honest Gate Assessment:** The candidate model **FAILED** production acceptance criteria for general zero-shot classification on unbranded merchants (achieving 44.58% Top-1 accuracy and 29.21% coverage on strictly disjoint merchant families, against the >= 80% accuracy and >= 75% coverage gates). While Out-of-Time (known brand drift) performance is robust (83.74% Top-1 accuracy, 97.31% selective accuracy at 77.95% coverage), the general failure on out-of-vocabulary merchants mandates that this candidate remain **EXPERIMENTAL** and **BLOCKED** from production promotion.

---

## 2. Dataset Verification & SHA-256 Provenance

All 7 dataset files in `ml/data/personal/v2_1/` were cryptographically validated against `dataset_manifest_v2_1.json` before training:

| Dataset File | Partition | Rows | Verified SHA-256 Checksum | Invariant Status |
| :--- | :--- | :---: | :--- | :---: |
| `personal_v2_1_train.csv` | Supervised Train | 59,500 | `693220833357fb1a2d7f8d68f237efb84bc5e1a2f647e305711b7a2d4b79bca4` | Verified |
| `personal_v2_1_val.csv` | Calibration & Tuning | 8,500 | `7e554f0087221158c385cbf9ea1b203c9ebf77f864cfd8312fb05dbb6f178df6` | Verified |
| `personal_v2_1_unseen_test.csv` | Locked Zero-Shot Test | 8,500 | `32b7431d86570b810d7a0c648dc811464fb2bc7c0cf0f230da3cf905584bf782` | Verified |
| `personal_v2_1_oot_test.csv` | Locked Temporal Drift | 8,500 | `3e0636dd16f9fdad4153a56bb567a8aa35fa7c58ee1ef9da0a1a5b822d56a00a` | Verified |
| `personal_transactions_synthetic_v2_1.csv` | Full Synthesis Pool | 85,000 | `111b6a6ecd4228723c347f3fe1ffdf61da2d294ee5cfae67406a457a41461f87` | Verified |
| `personal_v2_1_adversarial_challenge.csv` | Challenge Suite | 1,000 | `fc7029d4abc258d55ff27f4daff3397368297b9894e6bf5f93933c46e372ebaa` | Verified |
| `personal_v2_1_abstention_review.csv` | Standalone Review | 382 | `430f3bd21f4eb120be8064d754b2f15ff2f49495ce70e9f4544d6ffcf3d5bc41` | Verified |

### Feature Representation
Predictive inputs were strictly confined to real-world customer transaction signals:
- **`description`**: Transaction narrative, normalized through in-memory PII sanitization (redacting phone numbers, UPI VPAs, account numbers, and card numbers).
- **`amount_inr`**: Transaction monetary value in Indian Rupees.
- Synthetic metadata columns (`synthetic_transaction_id`, `merchant_family_id`, `template_family_id`, `partition_split`, `is_synthetic_marker`, `data_version`) were **STRICTLY EXCLUDED** from the model feature matrix.

---

## 3. Architecture Comparison & Cross-Validation

To determine the optimal classification engine, a 5-fold Group-Aware Cross-Validation (`GroupKFold` grouped by `merchant_family_id`) was executed on the 59,500-record training split:

| Metric | Candidate A: TF-IDF + Logistic Regression | Candidate B: TF-IDF + LinearSVC | Delta (A - B) |
| :--- | :---: | :---: | :---: |
| **Pipeline Features** | TF-IDF (1, 2) n-grams, max 20,000 feats | TF-IDF (1, 2) n-grams, max 20,000 feats | Identical |
| **Class Weighting** | `balanced` | `balanced` | Identical |
| **Mean Accuracy** | **0.4930 ± 0.0455** | 0.4822 ± 0.0548 | **+1.08%** |
| **Mean Macro-F1** | **0.4964 ± 0.0602** | 0.4915 ± 0.0589 | **+0.49%** |
| **Mean Weighted-F1** | **0.5106 ± 0.0303** | 0.4971 ± 0.0419 | **+1.35%** |
| **Total CV Compute Time** | **8.23 s** | 9.34 s | **-1.11 s** |
| **Calibration Fit** | Native Multinomial Log-Odds | Post-hoc sigmoid wrapper required | Candidate A superior |

**Selection Decision:** Candidate A (TF-IDF + Multinomial Logistic Regression with $C=5.0$) was selected due to higher cross-validation accuracy, superior macro-F1, faster training/inference, and direct log-odds formulation suitable for post-hoc temperature scaling.

---

## 4. Probability Calibration & Operating Threshold Selection

Model calibration was performed exclusively on the 8,500-row Validation split (`personal_v2_1_val.csv`) without refitting the classifier weights.

### Temperature Scaling
Post-hoc temperature scaling parameter $T$ was optimized by minimizing negative log-likelihood (NLL) on validation logits:
$$\hat{T} = \arg\min_T -\frac{1}{N}\sum_{i=1}^N \log \left(\text{softmax}\left(\frac{\mathbf{z}_i}{T}\right)_{y_i}\right)$$

- **Optimal Temperature ($T$):** `0.8784`
- **Expected Calibration Error (ECE, 15 equal-frequency bins):**
  - **Raw Model ECE:** `0.0636`
  - **Calibrated ECE:** `0.0504` (**20.8% reduction in calibration error**)

### Operating Threshold Tuning
Operating thresholds were tuned to achieve the optimal tradeoff between selective accuracy and prediction coverage:
- **Confidence Threshold ($\tau_{\text{conf}}$):** `0.75`
- **Top-Two Margin Threshold ($\Delta_{\text{margin}}$):** `0.15`

**Validation Split Performance under ($\tau = 0.75, \Delta = 0.15$):**
- **Accepted Prediction Coverage:** `30.28%`
- **Selective Accuracy on Accepted:** `89.94%`

---

## 5. Locked Test Split Performance

### A. Unseen-Merchant Test Split (8,500 records)
*Contains zero merchant brands present in the training set (strictly disjoint `merchant_family_id`).*

- **Top-1 Accuracy:** `44.58%` (3,789 / 8,500 correct)
- **Top-3 Recall:** `67.81%`
- **Macro-F1 Score:** `0.4559`
- **Weighted-F1 Score:** `0.4294`
- **Accepted Prediction Coverage:** `29.21%` (2,483 / 8,500 accepted)
- **Selective Accuracy on Accepted:** `67.86%` (1,685 / 2,483 correct)

#### Per-Class Metrics (Unseen-Merchant Test):
| Canonical Class | Type | Support | Precision | Recall | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Salary** | Income | 450 | **0.9923** | 0.8600 | **0.9214** |
| **Freelance & Consulting** | Income | 350 | **0.7675** | 0.8771 | **0.8187** |
| **Financial Services** | Expense | 250 | **0.7742** | 0.8640 | **0.8166** |
| **Rental Income** | Income | 150 | 0.5505 | 0.8000 | 0.6522 |
| **Education** | Expense | 150 | 0.7558 | 0.4333 | 0.5508 |
| **Housing** | Expense | 350 | 0.7450 | 0.4257 | 0.5418 |
| **Business Income** | Income | 200 | 0.3797 | 0.7500 | 0.5042 |
| **Groceries** | Expense | 1,100 | 0.6091 | 0.3882 | 0.4742 |
| **Entertainment** | Expense | 400 | 0.5731 | 0.3725 | 0.4515 |
| **Investment Returns** | Income | 300 | 0.3105 | 0.8167 | 0.4500 |
| **Food & Dining** | Expense | 1,200 | 0.3319 | 0.5825 | 0.4229 |
| **Transportation** | Expense | 850 | 0.4593 | 0.3718 | 0.4109 |
| **Healthcare** | Expense | 350 | 0.7479 | 0.2543 | 0.3795 |
| **Utilities** | Expense | 600 | 0.2373 | 0.5050 | 0.3229 |
| **Subscriptions** | Expense | 300 | 0.9032 | 0.1867 | 0.3094 |
| **Travel** | Expense | 250 | 0.9722 | 0.1400 | 0.2448 |
| **Other Income** | Income | 150 | 0.1923 | 0.1667 | 0.1786 |
| **Other Expenses** | Expense | 200 | 0.2407 | 0.1300 | 0.1688 |
| **Shopping** | Expense | 900 | 0.0977 | 0.0278 | 0.0433 |
| **Macro Average** | — | **8,500** | **0.5600** | **0.4712** | **0.4559** |
| **Weighted Average** | — | **8,500** | **0.5065** | **0.4458** | **0.4294** |

---

### B. Out-of-Time Test Split (8,500 records)
*Simulates temporal drift across known merchant brands in Q4 (2026-10-01 to 2026-12-31).*

> [!NOTE]
> **Simulated Future Notice:** Transaction dates after 2026-11-23 represent synthetic forward projections for drift testing and do not reflect historical financial records.

- **Top-1 Accuracy:** `83.74%` (7,118 / 8,500 correct)
- **Top-3 Recall:** `91.53%`
- **Macro-F1 Score:** `0.8457`
- **Weighted-F1 Score:** `0.8402`
- **Accepted Prediction Coverage:** `77.95%` (6,626 / 8,500 accepted)
- **Selective Accuracy on Accepted:** `97.31%` (6,448 / 6,626 correct)

#### Per-Class Metrics (Out-of-Time Test):
| Canonical Class | Type | Support | Precision | Recall | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Salary** | Income | 450 | **0.9954** | 0.9578 | **0.9762** |
| **Investment Returns** | Income | 300 | **0.9226** | 0.9533 | **0.9377** |
| **Freelance & Consulting** | Income | 350 | **0.9459** | 0.9000 | **0.9224** |
| **Financial Services** | Expense | 250 | **0.9414** | 0.9000 | **0.9202** |
| **Rental Income** | Income | 150 | **0.8773** | 0.9533 | **0.9137** |
| **Utilities** | Expense | 600 | **0.9920** | 0.8233 | **0.8998** |
| **Education** | Expense | 150 | 0.8993 | 0.8933 | 0.8963 |
| **Transportation** | Expense | 850 | 0.9593 | 0.8318 | 0.8910 |
| **Entertainment** | Expense | 400 | 0.9101 | 0.8600 | 0.8843 |
| **Subscriptions** | Expense | 300 | 0.9623 | 0.7667 | 0.8534 |
| **Groceries** | Expense | 1,100 | 0.8503 | 0.8055 | 0.8273 |
| **Food & Dining** | Expense | 1,200 | 0.7437 | 0.9067 | 0.8171 |
| **Other Income** | Income | 150 | 0.8943 | 0.7333 | 0.8059 |
| **Travel** | Expense | 250 | 0.9316 | 0.7080 | 0.8045 |
| **Other Expenses** | Expense | 200 | 0.8382 | 0.7250 | 0.7775 |
| **Healthcare** | Expense | 350 | 0.7596 | 0.7943 | 0.7765 |
| **Business Income** | Income | 200 | 0.5994 | 0.9500 | 0.7350 |
| **Shopping** | Expense | 900 | 0.7728 | 0.6956 | 0.7322 |
| **Housing** | Expense | 350 | 0.5754 | 0.8829 | 0.6967 |
| **Macro Average** | — | **8,500** | **0.8616** | **0.8442** | **0.8457** |
| **Weighted Average** | — | **8,500** | **0.8548** | **0.8374** | **0.8402** |

---

## 6. Challenge Suite & Abstention Review Results

### Adversarial Challenge Suite (1,000 cases)
All records in this suite represent non-classifiable edge cases where the expected action is **`ABSTAIN`**.

- **Total Challenge Records:** 1,000
- **Total Abstained:** 950 (**95.0% Abstention Rate**)
- **False Positives Accepted:** 50 (**5.0% False Positive Rate**)

| Challenge Group | Records | Abstained | False Positives | Abstention Rate | Primary Failure Mode |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **OUT_OF_DISTRIBUTION_AMOUNT** | 200 | **200** | **0** | **100.0%** | Filtered by amount bounds ($\le 0$ or $> 1\text{M}$) |
| **REFUND_REVERSAL** | 200 | **200** | **0** | **100.0%** | Blocked by refund/chargeback regex |
| **NON_FINANCIAL_NOISE** | 200 | **200** | **0** | **100.0%** | Blocked by system/probe regex + confidence |
| **AMBIGUOUS_P2P** | 200 | 178 | 22 | 89.0% | P2P narratives resembling generic merchant strings |
| **OWN_ACCOUNT_TRANSFER** | 200 | 172 | 28 | 86.0% | Internal transfer terms matching financial keywords |

### Standalone Abstention Review Dataset (382 cases)
Covers accounting ambiguities segregated during Phase 4.2D.2 (tax refunds, PF settlements, security deposit returns, and policy maturities).

- **Total Review Records:** 382
- **Total Abstained:** 366 (**95.81% Abstention Rate**)
- **Accepted (Classified):** 16 (**4.19%**)

| Reason Code | Total | Abstained | Accepted | Abstention Rate |
| :--- | :---: | :---: | :---: | :---: |
| `TAX_REFUND_REVIEW` | 50 | **50** | 0 | **100.0%** |
| `PROVIDENT_FUND_SETTLEMENT` | 121 | **121** | 0 | **100.0%** |
| `SECURITY_DEPOSIT_RETURN` | 111 | **111** | 0 | **100.0%** |
| `POLICY_MATURITY_PROCEEDS` | 100 | 84 | 16 | 84.0% |

---

## 7. Inference Latency Benchmark

Benchmarked on 1,000 consecutive single-sample requests using local CPU execution (Apple Silicon M-series):

- **P50 Latency:** `0.310 ms`
- **P95 Latency:** `0.373 ms`
- **P99 Latency:** `0.425 ms`
- **Mean Latency:** `0.325 ms`
- **Provisional Gate (< 15.0 ms):** **PASSED** (P99 is $35\times$ faster than the 15 ms budget).

---

## 8. Provisional Production Acceptance Gate Assessment

The following table presents an uncompromising, honest evaluation of Personal Finance Classifier V2.1 against the provisional production criteria:

| Gate # | Acceptance Criterion | Threshold | Candidate V2.1 Result | Pass / Fail | Root Cause & Analysis |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **G1** | P99 Single-Sample Latency | $\le 15.0\text{ ms}$ | **0.425 ms** | **PASSED** | Highly compact TF-IDF + Logistic Regression pipeline. |
| **G2** | Expected Calibration Error | $\text{ECE} \le 0.10$ | **0.0504** | **PASSED** | Temperature scaling ($T=0.8784$) effectively aligns confidence. |
| **G3** | Out-of-Time Selective Accuracy | $\ge 95.0\%$ | **97.31%** | **PASSED** | High reliability on recurring merchants under Q4 temporal drift. |
| **G4** | Out-of-Time Coverage | $\ge 75.0\%$ | **77.95%** | **PASSED** | Successfully accepts the majority of known brand variants. |
| **G5** | Unseen-Merchant Top-1 Accuracy | $\ge 80.0\%$ | **44.58%** | **FAILED** | Model relies heavily on brand n-grams; cannot zero-shot unseen names. |
| **G6** | Unseen-Merchant Top-3 Recall | $\ge 90.0\%$ | **67.81%** | **FAILED** | Linear bag-of-words lacks semantic embeddings for novel merchants. |
| **G7** | Unseen-Merchant Coverage | $\ge 75.0\%$ | **29.21%** | **FAILED** | Low confidence triggers abstention on 70.8% of unseen merchants. |
| **G8** | Unseen-Merchant Selective Accuracy | $\ge 95.0\%$ | **67.86%** | **FAILED** | When model is confident on unseen merchants, it is frequently wrong. |
| **G9** | Challenge False Positive Rate | $\le 1.0\%$ | **5.00%** | **FAILED** | Softmax produces occasional high confidence on P2P/internal transfers. |
| **G10** | Accounting Review Abstention | $\ge 95.0\%$ | **95.81%** | **PASSED** | Policy maturities, tax refunds, PF settlements properly abstained. |
| **G11** | Zero Regression on Enterprise V2 | 100% Pass | **100% Pass** | **PASSED** | Zero changes to enterprise models; all tests green. |
| **G12** | Zero Regression on Personal V1 | 100% Pass | **100% Pass** | **PASSED** | V1 personal artifact untouched; all 38 tests green. |

### Overall Verdict: `FAILED_ACCEPTANCE_CRITERIA`
Due to failures on **G5, G6, G7, G8, and G9**, this model bundle is **UNFIT FOR PRODUCTION**.

---

## 9. Cryptographic Artifact Signatures & Governance Metadata

```json
{
  "model_bundle_name": "personal_finance_bundle_v2_1_candidate",
  "bundle_path": "ml/models/personal/v2_1/personal_finance_bundle_v2_1_candidate.joblib",
  "bundle_sha256": "9f86f8517532a92c3b222c16768dbdcd77aab53c646c983461c330917c55c39d",
  "metadata_path": "ml/models/personal/v2_1/personal_finance_metadata_v2_1.json",
  "governance_classification": "EXPERIMENTAL_SYNTHETIC_DATA_ONLY",
  "is_production_approved": false,
  "production_gate_status": "FAILED_ACCEPTANCE_CRITERIA_SEE_REPORT"
}
```

---

## 10. Architectural Recommendations for Next Phase

1. **Semantic Embeddings for Generalization:** A linear TF-IDF bag-of-words model memorizes merchant names well (83.7% accuracy on known brands), but degrades significantly (44.6%) on unseen merchant brands. Moving to semantic embeddings (e.g. lightweight domain-adapted sentence transformers or character-level subword embeddings) is necessary to recognize category semantics across arbitrary merchant names.
2. **Explicit Transfer Classifier:** Relying on regex and confidence thresholds to abstain on P2P transfers yielded a 5.0% false positive rate. A dedicated binary transfer detector or explicit "Transfer" class will provide stronger rejection guarantees.
3. **Preserve Current State:** Maintain candidate bundle V2.1 as a benchmark baseline for synthetic evaluation. Do not promote to production or register in `model_loader.py`.
