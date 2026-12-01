# STS FINTECH - PERSONAL FINANCE CLASSIFIER V2
## Synthetic Dataset Generation & Anti-Leakage Audit Report (Phase 4.2D)

**Date:** 2026-11-23  
**Repository:** `STS-Fintech-AI-Financial-Intelligence`  
**Git Branch:** `feature/step-7-3b-1-v2-models`  
**Pipeline Script:** `ml/training/generate_personal_data_v2.py`  
**Audit Script:** `ml/training/validate_personal_data_v2.py`  
**Test Suite:** `ml/service/tests/test_personal_v2_data_integrity.py`  
**Status:** **PASSED ALL 14 DATA INTEGRITY & ANTI-LEAKAGE AUDITS**

---

## 1. Executive Summary

In accordance with the approved Phase 4.2C.2 specification, a brand-new, reproducible synthetic dataset generation pipeline was implemented for the **Personal Finance Classifier V2**.

The pipeline generated:
1. **85,000 synthetic, labeled Indian personal-finance transaction records** across the approved 19-class canonical taxonomy (13 Expense, 6 Income).
2. A separate **1,000-record Adversarial & Out-of-Distribution (OOD) Challenge Suite** across 5 distinct failure-mode categories with `expected_action = "ABSTAIN"`.
3. An automated 14-point mathematical validation suite verifying merchant-family disjointness, template-family disjointness, MinHash LSH similarity, temporal boundaries, and SHA-256 integrity.

---

## 2. Generated Artifacts & Directory Structure

All new artifacts are housed in the dedicated, isolated directory `ml/data/personal/v2/` without overwriting or modifying any V1 personal files or enterprise V2 models:

```
ml/data/personal/v2/
├── dataset_manifest_v2.json                (Metadata, class distributions, parameters, SHA-256 hashes)
├── personal_transactions_synthetic_v2.csv  (85,000 rows - Consolidated main dataset)
├── personal_v2_train.csv                   (59,500 rows - 70.0% Training partition)
├── personal_v2_val.csv                     (8,500 rows  - 10.0% Validation partition)
├── personal_v2_unseen_test.csv             (8,500 rows  - 10.0% Unseen-Merchant Test partition)
├── personal_v2_oot_test.csv                (8,500 rows  - 10.0% Out-of-Time Q4 Test partition)
└── personal_v2_adversarial_challenge.csv   (1,000 rows  - Dedicated challenge suite)
```

---

## 3. Canonical 19-Class Taxonomy & Distribution

Every main-dataset row is labeled with a canonical class and valid transaction direction. Class counts match the approved specification with zero deviations:

| # | Canonical Label | Direction | Total Count | Train (70%) | Val (10%) | Unseen-Test (10%) | OOT-Test (10%) | Share (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `Food & Dining` | expense | 12,000 | 8,400 | 1,200 | 1,200 | 1,200 | 14.12% |
| 2 | `Groceries` | expense | 11,000 | 7,700 | 1,100 | 1,100 | 1,100 | 12.94% |
| 3 | `Shopping` | expense | 9,000 | 6,300 | 900 | 900 | 900 | 10.59% |
| 4 | `Transportation` | expense | 8,500 | 5,950 | 850 | 850 | 850 | 10.00% |
| 5 | `Utilities` | expense | 6,000 | 4,200 | 600 | 600 | 600 | 7.06% |
| 6 | `Entertainment` | expense | 4,000 | 2,800 | 400 | 400 | 400 | 4.71% |
| 7 | `Housing` | expense | 3,500 | 2,450 | 350 | 350 | 350 | 4.12% |
| 8 | `Healthcare` | expense | 3,500 | 2,450 | 350 | 350 | 350 | 4.12% |
| 9 | `Subscriptions` | expense | 3,000 | 2,100 | 300 | 300 | 300 | 3.53% |
| 10 | `Financial Services` | expense | 2,500 | 1,750 | 250 | 250 | 250 | 2.94% |
| 11 | `Travel` | expense | 2,500 | 1,750 | 250 | 250 | 250 | 2.94% |
| 12 | `Other Expenses` | expense | 2,000 | 1,400 | 200 | 200 | 200 | 2.35% |
| 13 | `Education` | expense | 1,500 | 1,050 | 150 | 150 | 150 | 1.76% |
| 14 | `Salary` | income | 4,500 | 3,150 | 450 | 450 | 450 | 5.29% |
| 15 | `Freelance & Consulting`| income | 3,500 | 2,450 | 350 | 350 | 350 | 4.12% |
| 16 | `Investment Returns` | income | 3,000 | 2,100 | 300 | 300 | 300 | 3.53% |
| 17 | `Business Income` | income | 2,000 | 1,400 | 200 | 200 | 200 | 2.35% |
| 18 | `Rental Income` | income | 1,500 | 1,050 | 150 | 150 | 150 | 1.76% |
| 19 | `Other Income` | income | 1,500 | 1,050 | 150 | 150 | 150 | 1.76% |
| **—** | **GRAND TOTAL** | — | **85,000** | **59,500** | **8,500** | **8,500** | **8,500** | **100.00%** |

- **Subtotal Expenses:** 69,000 records (81.18%)
- **Subtotal Income:** 16,000 records (18.82%)

---

## 4. Evaluation Partitions & Temporal Boundaries

| Partition Name | Record Count | Share (%) | Temporal Boundary | Merchant Families | Template Families | Purpose |
|---|---:|---:|---|---|---|---|
| **Train** | 59,500 | 70.0% | 2026-01-01 to 2026-09-30 (Q1–Q3) | Group A (194 families) | Group A (14 templates) | Core model parameter estimation |
| **Validation** | 8,500 | 10.0% | 2026-01-01 to 2026-09-30 (Q1–Q3) | Group B (38 families) | Group B (5 templates) | Hyperparameter search & probability calibration |
| **Unseen-Merchant Test** | 8,500 | 10.0% | 2026-01-01 to 2026-09-30 (Q1–Q3) | Group C (57 families) | Group C (5 templates) | Out-of-vocabulary vendor generalization audit |
| **Out-of-Time (OOT) Test**| 8,500 | 10.0% | 2026-10-01 to 2026-12-31 (Q4) | Mixed / Festive Catalog | Group D (5 templates) | Temporal drift and concept stability audit |

*Constraint Enforcement:* Neither test set (`Unseen-Merchant Test`, `Out-of-Time Test`) is ever used during training, hyperparameter grid search, feature engineering, probability calibration ($T$), or acceptance threshold selection ($\tau_{\text{conf}}, \Delta_{\text{margin}}$).

---

## 5. Adversarial & OOD Challenge Suite (1,000 Records)

Stored separately in `personal_v2_adversarial_challenge.csv` with `expected_action = "ABSTAIN"` and `ground_truth_category = "ABSTAIN"`:

| Challenge Group | Record Count | Sample Synthetic Narratives | Objective / Failure Mode Guarded |
|---|---:|---|---|
| **AMBIGUOUS_P2P** | 200 | `UPI/P2P/281928491028/Ramesh Kumar/Dinner split`<br>`Transfer to Priya Patel via UPI ref 492019284910` | Prevents peer transfers from being falsely labeled as Salary or Business. |
| **OWN_ACCOUNT_TRANSFER**| 200 | `Self transfer to own HDFC Savings A/c XX4812`<br>`Credit card bill payment from primary savings account` | Prevents internal liquidity movements from inflating income/expenses. |
| **REFUND_REVERSAL** | 200 | `REFUND: AMAZON PAY RET ORDER #492019`<br>`REVERSAL OF SWIGGY PUR TRANSACTION ID 882910284910` | Prevents credit reversals of past purchases from being labeled as earned income. |
| **NON_FINANCIAL_NOISE** | 200 | `Your OTP is 492019 for STS Portal login. Valid for 10 min.`<br>`System ping test 127.0.0.1 status 200 OK latency 12ms` | Verifies rejection of corrupted SMS logs, system pings, and gibberish. |
| **OUT_OF_DISTRIBUTION_AMOUNT**| 200 | `Micro debit test verification probe ref 992819283120` (₹0.01)<br>`Mega institutional sovereign treasury transfer` (₹500,000,000) | Flags micro-probes and unrealistic multi-crore amounts for human review. |

---

## 6. Anti-Leakage & Data Integrity Audit Results

The validation script `ml/training/validate_personal_data_v2.py` verified the following 14 checks:

1. **SHA-256 Manifest Integrity:** All CSV files match `dataset_manifest_v2.json` checksums exactly.
2. **Partition Record Counts:** Train (59,500), Val (8,500), Unseen-Test (8,500), OOT-Test (8,500), Main Consolidated (85,000).
3. **Challenge Suite Breakdown:** 1,000 records, exactly 200 per challenge group, all marked `ABSTAIN`.
4. **Canonical 19-Class Taxonomy:** Exactly 19 unique classes; exact class totals match specification.
5. **Direction Integrity:** 69,000 expense records mapped to `'expense'`; 16,000 income records mapped to `'income'`.
6. **Identifier Uniqueness:** 86,000 unique synthetic transaction IDs; zero cross-file collisions.
7. **Amount Validity:** All amounts $> 0$, numeric floats, non-null (Min: ₹11.02, Max: ₹449,358.00).
8. **Date Format & Calendar Validity:** 100% strict ISO 8601 YYYY-MM-DD parsing; zero non-existent calendar days.
9. **Temporal Boundaries:** Train/Val/Unseen-Test strictly in $[2026-01-01, 2026-09-30]$ (Q1–Q3); OOT-Test strictly in $[2026-10-01, 2026-12-31]$ (Q4).
10. **Merchant-Family Disjointness:** 
    $$\text{TrainFamilies (194)} \cap \text{ValFamilies (38)} = \emptyset$$
    $$\text{TrainFamilies (194)} \cap \text{UnseenTestFamilies (57)} = \emptyset$$
    $$\text{ValFamilies (38)} \cap \text{UnseenTestFamilies (57)} = \emptyset$$
11. **Narrative Uniqueness:** Zero exact narrative string collisions across Train vs. Val, Unseen-Test, OOT-Test, or Challenge Suite.
12. **Template Family Disjointness & MinHash LSH Audit:**
    - Template families are 100% disjoint across Train (14), Val (5), Unseen-Test (5), and OOT-Test (5).
    - 64-permutation MinHash LSH audit on 3-character normalized shingles observed a **maximum cross-split similarity of 0.344**, well below the strict 0.70 threshold.
13. **Class Representation Floor:** Every single class is present in every partition (Min class count in Train: 1,050; Min in Val/Test/OOT: 150).
14. **Deterministic Reproducibility:** Fixed seed (`GLOBAL_SEED = 42`) generates identical records and checksums.

---

## 7. Artifact Cryptographic SHA-256 Checksums

```json
{
  "personal_transactions_synthetic_v2.csv": "4704c568f7870aac78c857738f658045952d4314c14c514787ec3a1d95079a40",
  "personal_v2_train.csv": "56e9db23f8e193b3f27f0535c3c048bc8fc2909fe8d50bf69584e03f0b2f54a8",
  "personal_v2_val.csv": "96326919fd198a29a6e0c609ec252f976a5996df8a9a2a9694c9f1a2a4b2708b",
  "personal_v2_unseen_test.csv": "692d7f69637459a18d1a19664dbd228f44ff53b4ca6a8497645b23d577e113be",
  "personal_v2_oot_test.csv": "0d8bcc456f0133615f0135d1f855a79fe266d8f8c41ec26a8d867c2936a5cff5",
  "personal_v2_adversarial_challenge.csv": "51b277e1527ad12726487e6fae8593a863ec38f712536b042c0c16964fa6ee3a"
}
```

---

## 8. Preservation & Scope Compliance

- **Model Training:** Zero models trained or calibrated during this phase.
- **Model Artifacts:** All 4 enterprise V2 models and the candidate personal V1 bundle preserved untouched.
- **Microservice Service Code:** `ml/service/main.py`, `/internal/v2/health`, and existing routes remain untouched.
- **Backend Ledger:** `ExpenseTrack1` repository remains completely untouched.
- **Git State:** No commits, merges, or pushes performed. Preserved active working branches.
