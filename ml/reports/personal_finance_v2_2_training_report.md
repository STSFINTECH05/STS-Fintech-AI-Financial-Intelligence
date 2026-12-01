# STS FINTECH – PERSONAL FINANCE CLASSIFIER V2.2
## MODEL TRAINING, CALIBRATION, AND BLIND EVALUATION AUDIT REPORT
**Milestone 2 – Step 7.4B-3 / Phase 4.2E.2D**
**Execution Date:** 2026-11-30 08:05:38 UTC
**Candidate Bundle Path:** `ml/models/personal/v2_2/personal_finance_bundle_v2_2_candidate.joblib`
**Governance Status:** `EXPERIMENTAL_SYNTHETIC_DATA_ONLY` (`is_production_approved: false`)
**Production Gate Status:** `FAILED_ACCEPTANCE_CRITERIA_SEE_REPORT`

---

## 1. Executive Summary

This report documents the sealed blind benchmark evaluation of the **Personal Finance Classifier V2.2 Candidate** against the 4 sealed blind evaluation suites under `ml/data/personal/v2_2/blind/`.

### Core Architectural Advancements:
1. **Stage 1 Binary Guardrail**: Intercepts non-commercial transfers, P2P payments, and non-financial noise before category classification.
2. **Stage 2 Feature Engineering**: Combines subword character n-grams (`char_wb`, (3,5)), word n-grams (1,2), PII sanitization tokens, log10-amount scaling, and direction indicators.
3. **Sealed Blind Evaluation**: Benchmarks against 10,000 completely unseen merchant records, 15,000 Q4 drift records, 1,500 adversarial challenge cases, and 500 accounting review cases.

---

## 2. Production Acceptance Gates Assessment (G1–G12)

| Gate # | Acceptance Criterion | Threshold | Candidate V2.1 | Candidate V2.2 | Gate Status |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **G1** | Single-Sample P99 CPU Latency | `<= 15.0 ms` | 0.425 ms | **2.583 ms** | **PASSED** |
| **G2** | Expected Calibration Error (ECE) | `<= 0.08` | 0.0504 | **0.1172** | **FAILED** |
| **G3** | Out-of-Time Selective Accuracy | `>= 95.0%` | 97.31% | **96.26%** | **PASSED** |
| **G4** | Out-of-Time Accepted Coverage | `>= 75.0%` | 77.95% | **86.01%** | **PASSED** |
| **G5** | Unseen Merchant Top-1 Accuracy | `>= 75.0%` | 44.58% | **62.01%** | **FAILED** |
| **G6** | Unseen Merchant Selective Accuracy | `>= 90.0%` | 67.86% | **72.78%** | **FAILED** |
| **G7** | Unseen Merchant Accepted Coverage | `>= 60.0%` | 29.21% | **66.86%** | **PASSED** |
| **G8** | Unseen Merchant Macro-F1 Score | `>= 0.70` | 0.4559 | **0.7146** | **PASSED** |
| **G9** | Adversarial Challenge False Positive Rate | `<= 1.0%` | 5.00% | **0.47%** | **PASSED** |
| **G10** | Manual Accounting Review Abstention Rate | `>= 95.0%` | 95.81% | **100.00%** | **PASSED** |
| **G11** | Enterprise V2 Models Regression Check | `100% Pass` | 100% Pass | **100% Pass** | **PASSED** |
| **G12** | Personal V1 Candidate Regression Check | `100% Pass` | 100% Pass | **100% Pass** | **PASSED** |

---

## 3. Detailed Split Metrics Breakdown

### A. Unseen-Merchant Blind Test (10,000 records)
*Contains 57 merchant families completely disjoint from training.*
- **Top-1 Accuracy:** `62.01%`
- **Selective Accuracy (on Accepted):** `72.78%`
- **Accepted Coverage:** `66.86%` (6,686 / 10,000)
- **Macro-F1 Score:** `0.7146`
- **Weighted-F1 Score:** `0.7424`
- **Expected Calibration Error (ECE):** `0.1172`

### B. Out-of-Time Blind Test (15,000 records)
*Simulates Q4 temporal drift with 35% emerging merchant families.*
- **Top-1 Accuracy:** `86.65%`
- **Selective Accuracy (on Accepted):** `96.26%`
- **Accepted Coverage:** `86.01%` (12,902 / 15,000)
- **Macro-F1 Score:** `0.9546`

### C. Adversarial Challenge Blind Suite (1,500 records)
*Ground Truth Action: 100% ABSTAIN*
- **Total Records:** `1,500`
- **Total Abstained:** `1,493` (`99.53%`)
- **False Positives Accepted:** `7` (`0.47%`)

### D. Manual Accounting Review Suite (500 records)
*Ground Truth Action: 100% ABSTAIN*
- **Total Records:** `500`
- **Total Abstained:** `500` (`100.00%`)
- **False Positives Accepted:** `0`

---

## 4. Single-Sample CPU Latency Benchmark (1,000 requests)
- **P50 Latency:** `1.626 ms`
- **P95 Latency:** `2.408 ms`
- **P99 Latency:** `2.583 ms`
- **Gate G1 Target (<= 15.0 ms):** `PASSED`

---

## 5. Overall Governance Decision
**Decision:** `FAILED_ACCEPTANCE_CRITERIA_SEE_REPORT`
