# STS FINTECH – PERSONAL FINANCE CLASSIFIER V2.2.1
## MODEL TRAINING, OOV GATING, AND BLIND EVALUATION AUDIT REPORT
**Milestone 2 – Step 7.4B-3 / Phase 4.2E.2E**
**Execution Date:** 2026-11-30 08:15:28 UTC
**Candidate Bundle Path:** `ml/models/personal/v2_2_1/personal_finance_bundle_v2_2_1_candidate.joblib`
**Governance Status:** `EXPERIMENTAL_SYNTHETIC_DATA_ONLY` (`is_production_approved: false`)
**Production Gate Status:** `FAILED_ACCEPTANCE_CRITERIA_SEE_REPORT`

---

## 1. Executive Summary

This report evaluates Candidate V2.2.1, featuring Domain-Generalized Indian Merchant Semantic Root features and Informative Out-of-Vocabulary (OOV) Signal Gating to solve epistemic overconfidence.

---

## 2. Production Acceptance Gates Assessment (G1–G12)

| Gate # | Acceptance Criterion | Threshold | Candidate V2.1 | Candidate V2.2 | Candidate V2.2.1 | Gate Status |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **G1** | Single-Sample P99 CPU Latency | `<= 15.0 ms` | 0.425 ms | 2.583 ms | **2.003 ms** | **PASSED** |
| **G2** | Expected Calibration Error (ECE) | `<= 0.08` | 0.0504 | 0.1172 | **0.1239** | **FAILED** |
| **G3** | Out-of-Time Selective Accuracy | `>= 95.0%` | 97.31% | 96.26% | **90.38%** | **FAILED** |
| **G4** | Out-of-Time Accepted Coverage | `>= 75.0%` | 77.95% | 86.01% | **85.41%** | **PASSED** |
| **G5** | Unseen Merchant Top-1 Accuracy | `>= 75.0%` | 44.58% | 62.01% | **68.42%** | **FAILED** |
| **G6** | Unseen Merchant Selective Accuracy | `>= 90.0%` | 67.86% | 72.78% | **85.57%** | **FAILED** |
| **G7** | Unseen Merchant Accepted Coverage | `>= 60.0%` | 29.21% | 66.86% | **62.80%** | **PASSED** |
| **G8** | Unseen Merchant Macro-F1 Score | `>= 0.70` | 0.4559 | 0.7146 | **0.8188** | **PASSED** |
| **G9** | Adversarial Challenge False Positive Rate | `<= 1.0%` | 5.00% | 0.47% | **0.60%** | **PASSED** |
| **G10** | Manual Accounting Review Abstention Rate | `>= 95.0%` | 95.81% | 100.00% | **100.00%** | **PASSED** |
| **G11** | Enterprise V2 Models Regression Check | `100% Pass` | 100% Pass | 100% Pass | **100% Pass** | **PASSED** |
| **G12** | Personal V1 Candidate Regression Check | `100% Pass` | 100% Pass | 100% Pass | **100% Pass** | **PASSED** |

---

## 3. Detailed Split Metrics Breakdown

### A. Unseen-Merchant Blind Test (10,000 records)
- **Top-1 Accuracy:** `68.42%`
- **Selective Accuracy (on Accepted):** `85.57%`
- **Accepted Coverage:** `62.80%` (6,280 / 10,000)
- **Macro-F1 Score:** `0.8188`
- **Expected Calibration Error (ECE):** `0.1239`

### B. Out-of-Time Blind Test (15,000 records)
- **Top-1 Accuracy:** `83.09%`
- **Selective Accuracy (on Accepted):** `90.38%`
- **Accepted Coverage:** `85.41%` (12,811 / 15,000)
- **Macro-F1 Score:** `0.9168`

### C. Adversarial Challenge Blind Suite (1,500 records)
- **False Positives:** `9` (`0.60%`)
- **Total Abstained:** `1,491` (`99.40%`)

### D. Manual Accounting Review Suite (500 records)
- **Total Abstained:** `500` (`100.00%`)
- **Accepted:** `0`

---

## 4. Single-Sample CPU Latency Benchmark (1,000 requests)
- **P50 Latency:** `1.539 ms`
- **P95 Latency:** `1.853 ms`
- **P99 Latency:** `2.003 ms`

---

## 5. Overall Governance Decision
**Decision:** `FAILED_ACCEPTANCE_CRITERIA_SEE_REPORT`
