# STS FINTECH – PERSONAL FINANCE CLASSIFIER V2.4
## MODEL TRAINING, REAL-LEDGER AUGMENTATION & BLIND EVALUATION AUDIT REPORT
**Milestone 2 – Phase 3.1**
**Execution Date:** 2026-12-01 06:25:14 UTC
**Candidate Bundle Path:** `ml/models/personal/v2_4/personal_finance_bundle_v2_4_candidate.joblib`
**Governance Status:** `EXPERIMENTAL_CANDIDATE_V2_4` (`is_production_approved: false`)
**Production Gate Status:** `FAILED_ACCEPTANCE_CRITERIA_SEE_REPORT`
**Real Ledger Rows Included:** `20` (Train: `14`, Val: `6`)

---

## 1. Executive Summary

Candidate V2.4 preserves sharp sparse word/character TF-IDF + domain merchant root features in the Stage 2 classifier, restricts 96-dim TruncatedSVD class centroid distances to dual-regime routing (`KNOWN` vs `OOV_UNCERTAIN`), tunes per-regime temperature scaling and decision thresholds on `dev_val`, and optionally blends PII-stripped real ledger records when available.

---

## 2. Production Acceptance Gates Assessment (G1–G12)

| Gate # | Acceptance Criterion | Threshold | V2.1 | V2.2 | V2.2.1 | V2.3 | V2.4 | Gate Status |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **G1** | Single-Sample P99 CPU Latency | `<= 15.0 ms` | 0.425 ms | 2.583 ms | 2.003 ms | 6.699 ms | **6.429 ms** | **PASSED** |
| **G2** | Expected Calibration Error (ECE) | `<= 0.08` | 0.0504 | 0.1172 | 0.1239 | 0.0825 | **0.0865** | **FAILED** |
| **G3** | Out-of-Time Selective Accuracy | `>= 95.0%` | 97.31% | 96.26% | 90.38% | 93.48% | **91.11%** | **FAILED** |
| **G4** | Out-of-Time Accepted Coverage | `>= 75.0%` | 77.95% | 86.01% | 85.41% | 82.02% | **84.58%** | **PASSED** |
| **G5** | Unseen Merchant Top-1 Accuracy | `>= 75.0%` | 44.58% | 62.01% | 68.42% | 67.45% | **69.35%** | **FAILED** |
| **G6** | Unseen Merchant Selective Accuracy | `>= 90.0%` | 67.86% | 72.78% | 85.57% | 83.73% | **84.96%** | **FAILED** |
| **G7** | Unseen Merchant Accepted Coverage | `>= 60.0%` | 29.21% | 66.86% | 62.80% | 66.46% | **63.65%** | **PASSED** |
| **G8** | Unseen Merchant Macro-F1 Score | `>= 0.70` | 0.4559 | 0.7146 | 0.8188 | 0.7795 | **0.8008** | **PASSED** |
| **G9** | Adversarial Challenge False Positive Rate | `<= 1.0%` | 5.00% | 0.47% | 0.60% | 0.93% | **0.73%** | **PASSED** |
| **G10** | Manual Accounting Review Abstention Rate | `>= 95.0%` | 95.81% | 100.00% | 100.00% | 100.00% | **100.00%** | **PASSED** |
| **G11** | Enterprise V2 Models Regression Check | `100% Pass` | 100% Pass | 100% Pass | 100% Pass | 100% Pass | **100% Pass** | **PASSED** |
| **G12** | Personal V1 Candidate Regression Check | `100% Pass` | 100% Pass | 100% Pass | 100% Pass | 100% Pass | **100% Pass** | **PASSED** |

---

## 3. Detailed Split Metrics Breakdown

### A. Unseen-Merchant Blind Test (10,000 records)
- **Top-1 Accuracy:** `69.35%`
- **Selective Accuracy (on Accepted):** `84.96%`
- **Accepted Coverage:** `63.65%` (6,365 / 10,000)
- **Macro-F1 Score:** `0.8008`
- **Expected Calibration Error (ECE):** `0.0865`

### B. Out-of-Time Blind Test (15,000 records)
- **Top-1 Accuracy:** `83.11%`
- **Selective Accuracy (on Accepted):** `91.11%`
- **Accepted Coverage:** `84.58%` (12,687 / 15,000)
- **Macro-F1 Score:** `0.9232`

### C. Adversarial Challenge Blind Suite (1,500 records)
- **False Positives:** `11` (`0.73%`)
- **Total Abstained:** `1,489` (`99.27%`)

### D. Manual Accounting Review Suite (500 records)
- **Total Abstained:** `500` (`100.00%`)
- **Accepted:** `0`

---

## 4. Single-Sample CPU Latency Benchmark (1,000 requests)
- **P50 Latency:** `4.436 ms`
- **P95 Latency:** `5.941 ms`
- **P99 Latency:** `6.429 ms`

---

## 5. Overall Governance Decision
**Decision:** `FAILED_ACCEPTANCE_CRITERIA_SEE_REPORT`
