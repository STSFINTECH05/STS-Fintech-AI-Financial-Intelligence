# STS FINTECH – PERSONAL FINANCE CLASSIFIER V2.3
## MODEL TRAINING, DENSE LSA PROJECTION & DUAL-REGIME CALIBRATION AUDIT REPORT
**Milestone 2 – Step 7.4B-3 / Phase 4.2E.2E**
**Execution Date:** 2026-11-30 08:35:33 UTC
**Candidate Bundle Path:** `ml/models/personal/v2_3/personal_finance_bundle_v2_3_candidate.joblib`
**Governance Status:** `EXPERIMENTAL_SYNTHETIC_DATA_ONLY` (`is_production_approved: false`)
**Production Gate Status:** `FAILED_ACCEPTANCE_CRITERIA_SEE_REPORT`

---

## 1. Executive Summary

This report evaluates Candidate V2.3, featuring:
1. 96-dimensional dense TruncatedSVD (LSA) semantic projection of character and word TF-IDF features.
2. L2-normalized semantic class centroid distance computation to quantify merchant novelty.
3. Dual-Regime Calibration separating Known Merchant transactions (sharp temperature to protect G3/G4) from Out-of-Vocabulary transactions (conservative temperature + gating to protect G6/G2).

---

## 2. Production Acceptance Gates Assessment (G1–G12)

| Gate # | Acceptance Criterion | Threshold | Candidate V2.1 | Candidate V2.2 | Candidate V2.2.1 | Candidate V2.3 | Gate Status |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **G1** | Single-Sample P99 CPU Latency | `<= 15.0 ms` | 0.425 ms | 2.583 ms | 2.610 ms | **6.699 ms** | **PASSED** |
| **G2** | Expected Calibration Error (ECE) | `<= 0.08` | 0.0504 | 0.1172 | 0.0569 | **0.0825** | **FAILED** |
| **G3** | Out-of-Time Selective Accuracy | `>= 95.0%` | 97.31% | 96.26% | 90.38% | **93.48%** | **FAILED** |
| **G4** | Out-of-Time Accepted Coverage | `>= 75.0%` | 77.95% | 86.01% | 73.17% | **82.02%** | **PASSED** |
| **G5** | Unseen Merchant Top-1 Accuracy | `>= 75.0%` | 44.58% | 62.01% | 68.42% | **67.45%** | **FAILED** |
| **G6** | Unseen Merchant Selective Accuracy | `>= 90.0%` | 67.86% | 72.78% | 85.57% | **83.73%** | **FAILED** |
| **G7** | Unseen Merchant Accepted Coverage | `>= 60.0%` | 29.21% | 66.86% | 62.80% | **66.46%** | **PASSED** |
| **G8** | Unseen Merchant Macro-F1 Score | `>= 0.70` | 0.4559 | 0.7146 | 0.8188 | **0.7795** | **PASSED** |
| **G9** | Adversarial Challenge False Positive Rate | `<= 1.0%` | 5.00% | 0.47% | 0.60% | **0.93%** | **PASSED** |
| **G10** | Manual Accounting Review Abstention Rate | `>= 95.0%` | 95.81% | 100.00% | 100.00% | **100.00%** | **PASSED** |
| **G11** | Enterprise V2 Models Regression Check | `100% Pass` | 100% Pass | 100% Pass | 100% Pass | **100% Pass** | **PASSED** |
| **G12** | Personal V1 Candidate Regression Check | `100% Pass` | 100% Pass | 100% Pass | 100% Pass | **100% Pass** | **PASSED** |

---

## 3. Detailed Split Metrics Breakdown

### A. Unseen-Merchant Blind Test (10,000 records)
- **Top-1 Accuracy:** `67.45%`
- **Selective Accuracy (on Accepted):** `83.73%`
- **Accepted Coverage:** `66.46%` (6,646 / 10,000)
- **Macro-F1 Score:** `0.7795`
- **Expected Calibration Error (ECE):** `0.0825`

### B. Out-of-Time Blind Test (15,000 records)
- **Top-1 Accuracy:** `82.53%`
- **Selective Accuracy (on Accepted):** `93.48%`
- **Accepted Coverage:** `82.02%` (12,303 / 15,000)
- **Macro-F1 Score:** `0.9352`

### C. Adversarial Challenge Blind Suite (1,500 records)
- **False Positives:** `14` (`0.93%`)
- **Total Abstained:** `1,486` (`99.07%`)

### D. Manual Accounting Review Suite (500 records)
- **Total Abstained:** `500` (`100.00%`)
- **Accepted:** `0`

---

## 4. Single-Sample CPU Latency Benchmark (1,000 requests)
- **P50 Latency:** `4.088 ms`
- **P95 Latency:** `5.955 ms`
- **P99 Latency:** `6.699 ms`

---

## 5. Overall Governance Decision
**Decision:** `FAILED_ACCEPTANCE_CRITERIA_SEE_REPORT`
