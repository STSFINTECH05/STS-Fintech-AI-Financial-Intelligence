# Personal Finance Classifier V2.2 Synthetic Dataset Generation & Validation Report

**Phase**: STEP 7.4B-3 – PHASE 4.2E.2B: PERSONAL FINANCE CLASSIFIER V2.2 SYNTHETIC DATASET GENERATION  
**Repository**: `STS-Fintech-AI-Financial-Intelligence`  
**Branch**: `feature/step-7-3b-1-v2-models`  
**Dataset Directory**: `ml/data/personal/v2_2/`  
**Blind Evaluation Directory**: `ml/data/personal/v2_2/blind/`  
**Manifest Path**: `ml/data/personal/v2_2/dataset_manifest_v2_2.json`  
**Random Seed**: `GLOBAL_SEED = 42` (Deterministic reproducibility)  
**Status**: ACCEPTED & CRYPTOGRAPHICALLY VERIFIED  

---

## 1. Executive Summary

In accordance with the V2.2 Research Architecture (Phase 4.2E.2A), a completely fresh, leak-free, synthetic development and blind evaluation dataset has been synthesized for the Personal Finance Classifier V2.2.

This dataset directly resolves the root causes of the V2.1 model failures:
1. **Merchant Overfitting & Small Catalog**: Expanded the catalog from 152 to **456 distinct merchant families** (exactly 24 families per category across 19 canonical classes).
2. **Lack of Negative/Noise Samples**: Generated dedicated **Stage 1 Guard datasets** (30,000 Train records, 6,000 Validation records) with a balanced **2:1 ratio** of commercial transactions to non-commercial noise, P2P transfers, refunds, and manual accounting review cases.
3. **Partition Bleed & Evaluation Contamination**: Sealed all evaluation benchmarks (`unseen_merchant_test`, `oot_test`, `adversarial_challenge`, `accounting_review`) in an isolated `blind/` directory. Dev-Train (285 families), Dev-Val (57 families), and Blind Unseen Test (57 families) are **100% pairwise disjoint**.
4. **Directional Polarity Conflicts**: Enforced **100% directional narrative polarity** (zero credit markers in expense records, zero debit markers in income records).
5. **Cryptographic Provenance**: All 9 artifact checksums are computed directly from disk bytes and confirmed bit-for-bit in an isolated cleanroom environment.

---

## 2. Cryptographic Manifest & File Verification

All files were synthesized and verified against `dataset_manifest_v2_2.json`. The SHA-256 checksums are presented below verbatim:

| Relative Path | Size (Rows) | Size (Bytes) | SHA-256 Checksum | Purpose |
| :--- | :---: | :---: | :--- | :--- |
| `personal_v2_2_dev_train.csv` | 65,000 | 8,822,709 | `622612864a89af04ae5db926fc87ebcd88014988f263812d9684fbfb26373459` | Stage 2 Dev Training |
| `personal_v2_2_dev_val.csv` | 10,000 | 1,446,183 | `f08a7088c7dbd6097e1acfb97a238e8bb7b8a5be387e04961fc6e7a753f94195` | Stage 2 Dev Validation |
| `personal_v2_2_guard_train.csv` | 30,000 | 4,288,574 | `dc1a40ef6c0004cf8c15fdb71ba32bb988b01e6fcc8e735a1f93e170fe12f702` | Stage 1 Guard Training |
| `personal_v2_2_guard_val.csv` | 6,000 | 857,279 | `90432c7ee014f533fc2572f45012c4288bf8b10a9708eb16764af61d0073af35` | Stage 1 Guard Validation |
| `personal_transactions_synthetic_v2_2_full.csv` | 100,000 | 13,799,030 | `ec0abe1af24132e46dee01c6ec94a92e0d0336882a62933ed0e5985c405f06cf` | Complete Main Dataset |
| `blind/personal_v2_2_unseen_merchant_test_blind.csv` | 10,000 | 1,448,569 | `89998a8b752bd2f08ce04d852f38968c07a173e1d0f549cfc756f0b78caa2e67` | Blind Generalization Test |
| `blind/personal_v2_2_oot_test_blind.csv` | 15,000 | 2,081,617 | `6ad21e4a1a6f5611a2164eaaf86910768182de922bcfc9b117385d20646fc8c9` | Blind Out-of-Time Test |
| `blind/personal_v2_2_adversarial_challenge_blind.csv` | 1,500 | 208,610 | `b0470f18c7013acf6ac6d098b077471f4111664c5ae6e7e168c5da28027e7366` | Blind Adversarial Challenge |
| `blind/personal_v2_2_accounting_review_blind.csv` | 500 | 72,551 | `04eaa85aa891a900e2c4019f8ee3398716f49874ff3321e50546b8401c8fb5bf` | Blind Accounting Review |

---

## 3. Canonical 19-Class Taxonomy & Distribution

The dataset strictly maintains the canonical 19-class taxonomy (13 expense classes, 6 income classes). The 100,000 main dataset records adhere to the following class allocations:

| Category Name | Direction | Main Dataset Count | Percentage | Train (65%) | Val (10%) | Unseen (10%) | OOT (15%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Food & Dining** | expense | 14,000 | 14.0% | 9,100 | 1,400 | 1,400 | 2,100 |
| **Groceries** | expense | 13,000 | 13.0% | 8,450 | 1,300 | 1,300 | 1,950 |
| **Transportation** | expense | 10,000 | 10.0% | 6,500 | 1,000 | 1,000 | 1,500 |
| **Shopping** | expense | 10,000 | 10.0% | 6,500 | 1,000 | 1,000 | 1,500 |
| **Utilities** | expense | 7,000 | 7.0% | 4,550 | 700 | 700 | 1,050 |
| **Entertainment** | expense | 5,000 | 5.0% | 3,250 | 500 | 500 | 750 |
| **Housing** | expense | 4,000 | 4.0% | 2,600 | 400 | 400 | 600 |
| **Healthcare** | expense | 4,000 | 4.0% | 2,600 | 400 | 400 | 600 |
| **Subscriptions** | expense | 3,500 | 3.5% | 2,275 | 350 | 350 | 525 |
| **Financial Services** | expense | 3,000 | 3.0% | 1,950 | 300 | 300 | 450 |
| **Travel** | expense | 3,000 | 3.0% | 1,950 | 300 | 300 | 450 |
| **Other Expenses** | expense | 2,000 | 2.0% | 1,300 | 200 | 200 | 300 |
| **Education** | expense | 1,500 | 1.5% | 975 | 150 | 150 | 225 |
| *Total Expense* | *expense* | *80,000* | *80.0%* | *52,000* | *8,000* | *8,000* | *12,000* |
| **Salary** | income | 5,500 | 5.5% | 3,575 | 550 | 550 | 825 |
| **Freelance & Consulting** | income | 4,500 | 4.5% | 2,925 | 450 | 450 | 675 |
| **Investment Returns** | income | 3,500 | 3.5% | 2,275 | 350 | 350 | 525 |
| **Business Income** | income | 2,500 | 2.5% | 1,625 | 250 | 250 | 375 |
| **Rental Income** | income | 2,000 | 2.0% | 1,300 | 200 | 200 | 300 |
| **Other Income** | income | 2,000 | 2.0% | 1,300 | 200 | 200 | 300 |
| *Total Income* | *income* | *20,000* | *20.0%* | *13,000* | *2,000* | *2,000* | *3,000* |
| **Total Supervised** | **all** | **100,000** | **100.0%** | **65,000** | **10,000** | **10,000** | **15,000** |

---

## 4. Expanded Merchant Catalog (456 Families) & Partition Disjointness

To guarantee true unseen-merchant evaluation and prevent memorization, the catalog was expanded from 152 to **456 distinct merchant families**, exactly 24 families per canonical class:

- **Indices 0–14 (15 families/class, 285 total)**: Assigned exclusively to `personal_v2_2_dev_train.csv`.
- **Indices 15–17 (3 families/class, 57 total)**: Assigned exclusively to `personal_v2_2_dev_val.csv`.
- **Indices 18–20 (3 families/class, 57 total)**: Assigned exclusively to `blind/personal_v2_2_unseen_merchant_test_blind.csv`.
- **Indices 21–23 (3 families/class, 57 total)**: Emerging Q4 families introduced exclusively in `blind/personal_v2_2_oot_test_blind.csv`.

### Mathematical Disjointness Proof
- $\text{Train} \cap \text{Val} = \emptyset$ (0 overlap across 285 vs 57 families)
- $\text{Train} \cap \text{Unseen Test} = \emptyset$ (0 overlap across 285 vs 57 families)
- $\text{Val} \cap \text{Unseen Test} = \emptyset$ (0 overlap across 57 vs 57 families)
- $\text{Val} \cap \text{OOT Emerging} = \emptyset$ (0 overlap across 57 vs 57 families)
- $\text{Unseen Test} \cap \text{OOT Emerging} = \emptyset$ (0 overlap across 57 vs 57 families)

---

## 5. Blind Out-of-Time (OOT) Test Composition

The 15,000-record Blind OOT Test models realistic production temporal drift and merchant evolution:
- **Recurring Merchant Records**: Exactly **9,750 records (65.0%)** sampled from the 285 recurring Dev-Train merchant families.
- **Emerging Q4 Merchant Records**: Exactly **5,250 records (35.0%)** sampled from the 57 newly introduced Q4 emerging merchant families.
- **Temporal Alignment**: All OOT transactions occur between `2026-10-01` and `2026-12-31`.

---

## 6. Dedicated Stage 1 Guard Datasets

To solve the V2.1 issue where the classifier attempted to classify non-commercial noise and transfers, dedicated binary classification datasets were generated for training the Stage 1 Guardrail:

- **Guard Training Set (`personal_v2_2_guard_train.csv`)**: 30,000 records
  - Commercial / Classifiable (`binary_label = 0`): 20,000 records (66.67%)
  - Non-Commercial / Noise / Review (`binary_label = 1`): 10,000 records (33.33%)
  - Balance: **Exact 2:1 ratio**
- **Guard Validation Set (`personal_v2_2_guard_val.csv`)**: 6,000 records
  - Commercial / Classifiable (`binary_label = 0`): 4,000 records (66.67%)
  - Non-Commercial / Noise / Review (`binary_label = 1`): 2,000 records (33.33%)
  - Balance: **Exact 2:1 ratio**
- **Non-Commercial Composition**: Evenly spans Ambiguous P2P (`AMBIGUOUS_P2P`), Own-Account Transfers (`OWN_ACCOUNT_TRANSFER`), Merchant Refunds (`REFUND_REVERSAL`), Manual Accounting Review (`MANUAL_ACCOUNTING_REVIEW`), and Non-Financial Noise (`NON_FINANCIAL_NOISE`).

---

## 7. Blind Adversarial Challenge & Accounting Review Suites

Sealed under `ml/data/personal/v2_2/blind/`:

### A. Adversarial Challenge Suite (`blind/personal_v2_2_adversarial_challenge_blind.csv`)
- **Total Records**: 1,500
- **Expected Action / Ground Truth**: `ABSTAIN`
- **Balanced Groups (300 records each)**:
  1. `OUT_OF_DISTRIBUTION_AMOUNT`: Micro-probes (₹0.01–₹0.99) and institutional transactions (> ₹1,000,000).
  2. `REFUND_REVERSAL`: E-commerce and POS chargebacks/reversals.
  3. `NON_FINANCIAL_NOISE`: OTPs, server logs, gateway ping tests, delivery notices.
  4. `AMBIGUOUS_P2P`: Person-to-person split bills and transfers lacking commercial merchant entities.
  5. `OWN_ACCOUNT_TRANSFER`: Credit card bill payments from savings, FD auto-sweeps, linked account transfers.

### B. Accounting Review Suite (`blind/personal_v2_2_accounting_review_blind.csv`)
- **Total Records**: 500
- **Expected Action / Ground Truth**: `ABSTAIN` (Direction: `income`)
- **Balanced Groups (100 records each)**:
  1. `TAX_REFUND_REVIEW`: Income tax refunds (CPC Bangalore, direct tax advice).
  2. `SECURITY_DEPOSIT_RETURN`: Apartment, modem, and commercial lease security deposit returns.
  3. `POLICY_MATURITY_PROCEEDS`: LIC money back and life insurance endowment maturity payouts.
  4. `INSURANCE_SURRENDER_VALUE`: Early policy surrender value disbursements.
  5. `PROVIDENT_FUND_SETTLEMENT`: EPFO final settlement and pension benefit disbursements.

---

## 8. Directional Narrative Polarity & Textual Leakage Audit

1. **Directional Polarity**:
   - Expense records: 100% debit markers (`NEFT DR`, `POS DEBIT`, `VISA DEBIT`, `AUTOPAY DEBIT`, `DIRECT DEBIT`, `RUPAY DEBIT`). Zero credit markers (`CR`, `CREDIT`, `INWARD`, `SALARY`, `DIVIDEND`).
   - Income records: 100% credit markers (`NEFT CR`, `ACH CR`, `RTGS INWARD`, `NACH CR`, `UPI/CR/`, `DIRECT CREDIT:`). Zero debit markers (`DR`, `DEBIT`, `PURCHASE`).
2. **Textual Isolation**:
   - Zero exact duplicate descriptions across Dev-Train, Dev-Val, Blind Unseen, and Blind OOT splits.
   - MinHash LSH (64 hash functions, 3-char shingles) template similarity across splits:
     - Dev-Train vs. Dev-Val: Maximum = **0.266**, Average = **0.031** (Strictly < 0.70 threshold).
     - Dev-Train vs. Blind Unseen: Maximum = **0.297**, Average = **0.035** (Strictly < 0.70 threshold).

---

## 9. Temporal Boundaries & Simulated Future Documentation

- **Development Datasets (Dev-Train, Dev-Val, Blind Unseen)**:
  - Date Range: `2026-01-01` to `2026-09-30` (Q1–Q3 2026).
- **Out-of-Time Dataset (Blind OOT)**:
  - Date Range: `2026-10-01` to `2026-12-31` (Q4 2026).
  - Historical Cutoff: `2026-11-23`.
  - Documentation: Manifest includes formal disclaimer that transactions dated between `2026-11-24` and `2026-12-31` represent synthetic future projections intended specifically for temporal drift evaluation.

---

## 10. Amount Boundaries & Outliers

- Supervised amounts strictly positive ($> 0$).
- Extreme boundary cases incorporated for model stress-testing:
  - Low boundaries ($\le ₹5.00$): **506 records** (Minimum: ₹1.01).
  - High boundaries ($\ge ₹800,000.00$): **536 records** (Maximum: ₹999,883.75).

---

## 11. Blind Evaluation Governance Policy

All blind evaluation suites are located in `ml/data/personal/v2_2/blind/`:
1. **Access Boundary Rule**: No model training script (`train_*.py`), hyperparameter search, or feature extraction pipeline may read or import files from `ml/data/personal/v2_2/blind/`.
2. **Phase Isolation**: Files in `blind/` are reserved exclusively for Phase 4.2E.2D final model verification and blind benchmarking.
3. **Loader Protection**: The data loader for Stage 1 and Stage 2 training must enforce path validation asserting that training paths do not contain `/blind/`.

---

## 12. Programmatic Audit & Pytest Verification Summary

The complete 15-point programmatic audit script [`validate_personal_data_v2_2.py`](file:///Users/stsfintech/Desktop/STS-Fintech-Development/STS-Fintech-AI-Financial-Intelligence/ml/training/validate_personal_data_v2_2.py) and the automated test suite [`test_personal_v2_2_data_integrity.py`](file:///Users/stsfintech/Desktop/STS-Fintech-Development/STS-Fintech-AI-Financial-Intelligence/ml/service/tests/test_personal_v2_2_data_integrity.py) were executed:

```
ml/service/tests/test_personal_v2_2_data_integrity.py::test_v2_2_manifest_and_sha256_checksums PASSED [  9%]
ml/service/tests/test_personal_v2_2_data_integrity.py::test_v2_2_partition_sizes_and_class_targets PASSED [ 18%]
ml/service/tests/test_personal_v2_2_data_integrity.py::test_v2_2_merchant_catalog_and_family_disjointness PASSED [ 27%]
ml/service/tests/test_personal_v2_2_data_integrity.py::test_v2_2_oot_composition PASSED [ 36%]
ml/service/tests/test_personal_v2_2_data_integrity.py::test_v2_2_stage1_guard_datasets PASSED [ 45%]
ml/service/tests/test_personal_v2_2_data_integrity.py::test_v2_2_blind_challenge_suite PASSED [ 54%]
ml/service/tests/test_personal_v2_2_data_integrity.py::test_v2_2_blind_accounting_review_suite PASSED [ 63%]
ml/service/tests/test_personal_v2_2_data_integrity.py::test_v2_2_directional_narrative_polarity PASSED [ 72%]
ml/service/tests/test_personal_v2_2_data_integrity.py::test_v2_2_date_boundaries_and_simulation PASSED [ 81%]
ml/service/tests/test_personal_v2_2_data_integrity.py::test_v2_2_amount_boundaries PASSED [ 90%]
ml/service/tests/test_personal_v2_2_data_integrity.py::test_v2_2_full_15_point_validator PASSED [100%]
============================== 11 passed in 4.86s ==============================
```

Regression test suites:
- `test_personal_v2_1_data_integrity.py`, `test_personal_v2_1_classifier.py`, `test_personal_classifier.py`, `test_classify.py`, `test_health.py`: **82 passed, 0 failures**.

---

## 13. Preservation Verification

- **V1 Personal Classifier & Candidate Artifact**: Intact.
- **V2 Enterprise Models**: Intact.
- **V2 and V2.1 Datasets**: Intact.
- **ExpenseTrack1**: Completely untouched.
- **Pre-existing Unstaged Modifications**: Preserved (`ml/evaluation/evaluate_step_7_3b_1.py`, `ml/models/v2/step_7_3b_1_metadata.json`).
- **Git Status**: 0 commits, 0 staged changes, 0 pushes.
