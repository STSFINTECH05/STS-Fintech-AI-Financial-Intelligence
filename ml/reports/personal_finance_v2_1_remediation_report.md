# STS FINTECH - MILESTONE 2 - STEP 7.4B-3 / PHASE 4.2D.2
# PERSONAL FINANCE V2.1 DATASET REMEDIATION & ACCEPTANCE REPORT

**Repository**: `STS-Fintech-AI-Financial-Intelligence`  
**Branch**: `feature/step-7-3b-1-v2-models`  
**Execution Date**: 2026-11-23  
**Status**: **ACCEPTED FOR MODEL TRAINING (PHASE 4.2E READY)**  

---

## 1. Executive Summary & Objective

In Phase 4.2D.1, a second-level quality acceptance audit evaluated the synthetic dataset generated for Personal Finance Classifier V2 (`ml/data/personal/v2/`). While structural integrity and anti-leakage invariants passed, the audit revealed two critical content-level issues:
1. **Labeling Conflict**: 50 tax refund records (`mf_itr_refund`) were improperly included in the supervised `Other Income` class instead of being routed to manual review / abstention.
2. **Ambiguous Capital Returns**: 332 records representing security deposit returns (111), insurance policy maturities (100), and provident fund payouts (121) lacked clear financial-accounting consensus for earned income classification.
3. **Directional Polarity Mismatches**: Unconditioned bank template selection caused 4,914 expense records to include credit markers (`CR`, `CREDIT`, `INWARD`) and 3,815 income records to include debit markers (`DR`, `DEBIT`, `OUTGOING`).

In **Phase 4.2D.2**, complete remediation was executed. A clean, separately versioned **Personal Finance Classifier V2.1** dataset suite was synthesized under `ml/data/personal/v2_1/`, strictly preserving the original V2 dataset intact.

All 15 independent integrity, anti-leakage, directional, and reconciliation audits passed with **zero errors**.

---

## 2. Preservation of Original V2 Datasets & Pre-Existing Work

As mandated, the original V2 dataset directory, models, and code were preserved untouched without modification, overwrite, or deletion:

| Preserved File | Status | Integrity Check |
|---|---|---|
| `ml/data/personal/v2/personal_transactions_synthetic_v2.csv` | Preserved | `SHA-256: 4704c568f787...` verified |
| `ml/data/personal/v2/personal_v2_train.csv` | Preserved | `SHA-256: 56e9db23f8e1...` verified |
| `ml/data/personal/v2/personal_v2_val.csv` | Preserved | `SHA-256: 96326919fd19...` verified |
| `ml/data/personal/v2/personal_v2_unseen_test.csv` | Preserved | `SHA-256: 692d7f696374...` verified |
| `ml/data/personal/v2/personal_v2_oot_test.csv` | Preserved | `SHA-256: 0d8bcc456f01...` verified |
| `ml/data/personal/v2/personal_v2_adversarial_challenge.csv` | Preserved | `SHA-256: 51b277e1527a...` verified |
| `ml/data/personal/v2/dataset_manifest_v2.json` | Preserved | Verified |
| `ml/reports/personal_finance_v2_dataset_report.md` | Preserved | Verified |
| `ml/evaluation/evaluate_step_7_3b_1.py` | Preserved | Pre-existing unstaged work intact |
| `ml/models/v2/step_7_3b_1_metadata.json` | Preserved | Pre-existing unstaged work intact |
| Personal V1 Bundle (`personal_finance_bundle_v1_candidate.joblib`) | Preserved | Untouched |
| Four Enterprise V2 Models & Registry | Preserved | Untouched |
| `ExpenseTrack1` (Node.js Backend) | Preserved | Zero changes |

---

## 3. Full 1,500-Record Reconciliation of V2 Other Income

In Phase 4.2D.1, the breakdown accounted for 1,374 records, leaving 126 records unexplained. A full audit by transaction ID and merchant family accounted for all 1,500 records:

| Merchant Family ID | Family Display Name | Record Count | Status / Resolution |
|---|---|---|---|
| `mf_itr_refund` | Income Tax Refund ITR | 50 | **Conflicted** $\to$ Moved to Abstention Review (`TAX_REFUND_REVIEW`) |
| `mf_security_return` | Security Deposit Return | 111 | **Ambiguous Capital** $\to$ Moved to Abstention Review (`SECURITY_DEPOSIT_RETURN`) |
| `mf_lic_maturity` | Life Insurance Policy Maturity | 100 | **Ambiguous Capital** $\to$ Moved to Abstention Review (`POLICY_MATURITY_PROCEEDS`) |
| `mf_pf_settlement` | Provident Fund Settlement | 121 | **Ambiguous Capital** $\to$ Moved to Abstention Review (`PROVIDENT_FUND_SETTLEMENT`) |
| `mf_cred_cashback` | CRED Cashback Reward | 111 | Valid residual reward $\to$ Retained in V2.1 |
| `mf_gpay_reward` | Google Pay Reward Won | 113 | Valid residual reward $\to$ Retained in V2.1 |
| `mf_cc_cashback` | Credit Card Cashback | 61 | Valid residual reward $\to$ Retained in V2.1 |
| `mf_reward_redempt` | Reward Points Redemption | 119 | Valid residual reward $\to$ Retained in V2.1 |
| `mf_birthday_gift` | Birthday Gift Family | 126 | Valid personal gift $\to$ Retained in V2.1 |
| `mf_festive_shagun` | Festive Shagun Gift | 68 | Valid festive shagun $\to$ Retained in V2.1 |
| `mf_lottery_prize` | Prize Contest Credit | 123 | Valid competition prize $\to$ Retained in V2.1 |
| `mf_lpg_subsidy` | LPG Govt Subsidy DBT | 87 | Valid government transfer $\to$ Retained in V2.1 |
| `mf_compensation_cr`| Dispute Compensation Credit | 97 | Valid grievance settlement $\to$ Retained in V2.1 |
| `mf_insurance_claim` | Insurance Claim Reimbursement | 87 | Valid claim reimbursement $\to$ Retained in V2.1 |
| `mf_scrap_sale` | Scrap Material Sale Cash | 126 | **The Unexplained 126** $\to$ Valid personal scrap sale, retained in V2.1 |
| **Total V2 Records** | | **1,500** | **100.0% Accounted For** |

### Summary of Reconciliation:
- **Moved to Standalone Abstention Review**: **382 records** (50 ITR + 111 Security Deposit + 100 LIC + 121 PF).
- **Valid Retained Residual Income**: **1,118 records** (Cashback, Rewards, Gifts, Prizes, Scrap Sale).
- **Total**: $382 + 1,118 = 1,500$ records exactly.

---

## 4. Standalone Abstention Review Dataset (`personal_v2_1_abstention_review.csv`)

The 382 extracted records were organized into a standalone review dataset (`ml/data/personal/v2_1/personal_v2_1_abstention_review.csv`) with full provenance, original transaction details, and explicit reason codes:

| Reason Code | Count | Description |
|---|---|---|
| `PROVIDENT_FUND_SETTLEMENT` | 121 | EPFO settlements, PF payouts (capital transfer vs. taxable income review) |
| `SECURITY_DEPOSIT_RETURN` | 111 | Refund of rental/hotel/broadband excess deposits (return of capital) |
| `POLICY_MATURITY_PROCEEDS` | 100 | Life insurance money-back and endowment maturity payouts (capital liquidation) |
| `TAX_REFUND_REVIEW` | 50 | Direct tax and ITR refunds from CPC Bangalore (tax refund review) |
| **Total Review Records** | **382** | **Expected Action: ABSTAIN (100.0%)** |

This dataset is strictly isolated from the 85,000 supervised records and the 1,000-case adversarial challenge suite.

---

## 5. Directional Polarity Correction & Verification

In Phase 4.2D.2, the generator was overhauled to condition narrative templates on canonical transaction direction:

1. **Expense Debits (69,000 records)**:
   - Constrained to debit rail markers: `DR`, `DEBIT`, `OUTGOING`, `AUTOPAY DEBIT`, `POS DEBIT`, `NEFT DR`, `NACH DR`, `ACH DR`.
   - Strictly prohibited from containing credit markers: `CR`, `CREDIT`, `INWARD`, `ACH CR`, `NEFT CR` (with safe exemption for merchant instruments like `"HDFC CREDIT CARD AUTOPAY"`).
   - **Audit Result**: **0 invalid credit markers** across 69,000 expense records.
2. **Income Credits (16,000 records)**:
   - Constrained to credit rail markers: `CR`, `CREDIT`, `INWARD`, `ACH CR`, `NEFT CR`, `RTGS INWARD`, `NACH CR`.
   - Strictly prohibited from containing debit markers: `DR`, `DEBIT`, `OUTGOING`, `NEFT DR`, `ACH DR`, `POS DEBIT`.
   - **Audit Result**: **0 invalid debit markers** across 16,000 income records.
3. **Contradictory Descriptions**: Zero mixed credit/debit contradictory narratives.

---

## 6. Remediated Supervised Dataset Specification (V2.1)

To replace the 382 removed records and maintain disjoint merchant splitting ($\ge 15$ families per category), four valid, unambiguous residual income merchant families were added:
- `mf_referral_bonus`: App referral rewards won (PhonePe, Google Pay, CRED).
- `mf_survey_earnings`: Online market research and opinion survey incentives.
- `mf_cashback_portal`: CashKaro, EarnKaro affiliate cashback payouts.
- `mf_utility_incentive`: Discom solar net metering and green power rebate credits.

The canonical 19-class taxonomy and 85,000-record distribution were preserved exactly:

| Index | Canonical Class | Direction | Total Count | Train (70%) | Val (10%) | Unseen-Test (10%) | OOT-Test (10%) | Class % |
|---|---|---|---|---|---|---|---|---|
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
| 15 | `Freelance & Consulting` | income | 3,500 | 2,450 | 350 | 350 | 350 | 4.12% |
| 16 | `Investment Returns` | income | 3,000 | 2,100 | 300 | 300 | 300 | 3.53% |
| 17 | `Business Income` | income | 2,000 | 1,400 | 200 | 200 | 200 | 2.35% |
| 18 | `Rental Income` | income | 1,500 | 1,050 | 150 | 150 | 150 | 1.76% |
| 19 | `Other Income` | income | 1,500 | 1,050 | 150 | 150 | 150 | 1.76% |
| **Total** | **All 19 Classes** | | **85,000** | **59,500** | **8,500** | **8,500** | **8,500** | **100.0%** |

---

## 7. Adversarial Challenge Suite (1,000 Records)

The 1,000-case adversarial challenge suite was regenerated under `ml/data/personal/v2_1/personal_v2_1_adversarial_challenge.csv` with zero overlap and 100% `ABSTAIN` ground-truth:

| Challenge Category | Count | Action | Description |
|---|---|---|---|
| `AMBIGUOUS_P2P` | 200 | ABSTAIN | Peer-to-peer personal transfers without merchant tags |
| `OWN_ACCOUNT_TRANSFER` | 200 | ABSTAIN | Self-transfers, inter-bank sweepings, linked savings-to-current |
| `REFUND_REVERSAL` | 200 | ABSTAIN | Merchant refund credits and chargeback reversals |
| `NON_FINANCIAL_NOISE` | 200 | ABSTAIN | OTP alerts, meeting notices, server logs, lorem ipsum |
| `OUT_OF_DISTRIBUTION_AMOUNT` | 200 | ABSTAIN | Sub-rupee micro-probes (₹0.01) and mega sovereign sums (>₹50M) |
| **Total Challenge Suite** | **1,000** | **ABSTAIN** | **100.0% Abstained** |

---

## 8. Anti-Leakage & Temporal Integrity Audit Results

1. **Merchant-Family Disjointness**:
   - Train Families: **194** | Val Families: **38** | Unseen Test Families: **57**
   - $\text{Train} \cap \text{Val} = \emptyset$
   - $\text{Train} \cap \text{UnseenTest} = \emptyset$
   - $\text{Val} \cap \text{UnseenTest} = \emptyset$
2. **Template Family Disjointness**:
   - Train Templates: **17** | Val Templates: **10** | Unseen Test: **10** | OOT Test: **10**
   - Zero template overlap across all partitions.
3. **MinHash LSH Template Similarity**:
   - Evaluated using 64 permutations on normalized character 3-grams.
   - Maximum cross-split similarity observed: **0.391** (well below the 0.70 threshold).
   - Zero high-similarity template leakage pairs.
4. **Exact Narrative Collisions**:
   - Zero duplicate descriptions across Train, Val, Unseen-Test, OOT-Test, Adversarial Suite, and Review Dataset.
5. **Temporal Partitioning & Future Simulation Documentation**:
   - Train, Val, Unseen-Test: Strictly `2026-01-01` to `2026-09-30` (Q1–Q3).
   - Out-of-Time Test: Strictly `2026-10-01` to `2026-12-31` (Q4).
   - Breakdown: 5,091 past/current records ($\le \text{2026-11-23}$), 3,409 simulated future scenarios ($> \text{2026-11-23}$).
   - Future simulation is explicitly documented in `dataset_manifest_v2_1.json`.

---

## 9. SHA-256 Manifest Verification & File Inventory

All generated artifacts in `ml/data/personal/v2_1/` match the manifest hashes byte-for-byte:

```json
{
  "dataset_name": "personal_finance_classifier_v2_1_synthetic_dataset",
  "version": "2.1.0",
  "global_random_seed": 42,
  "total_main_records": 85000,
  "total_challenge_records": 1000,
  "total_review_records": 382,
  "sha256_checksums": {
    "personal_v2_1_train.csv": "693220833357fb1a2d1d0f507bca541ad5ffc7784f18378d338f28f80451a660",
    "personal_v2_1_val.csv": "7e554f0087221158a2d716dbd7831f41cfc8466b02660d268579cf4bbd2df8a9",
    "personal_v2_1_unseen_test.csv": "32b7431d86570b81df986861214088e5d070b4be0272c74d6c6e1db0a2ea9c77",
    "personal_v2_1_oot_test.csv": "3e0636dd16f9fdad42ce2ec57d6fc22a945d8b76df4fc33767f7881c964e5c51",
    "personal_transactions_synthetic_v2_1.csv": "111b6a6ecd42287233261979ca6d31191ec4d9241d7cb9fe73884e85744fceb1",
    "personal_v2_1_adversarial_challenge.csv": "fc7029d4abc258d55d7f1da78b6680a0680190538a7985390e1f74477ee5bc35",
    "personal_v2_1_abstention_review.csv": "430f3bd21f4eb12037e89025ce8128330d66c1e523f993d56b82c764fa9343ee"
  }
}
```

### Deterministic Reproducibility
The pipeline was regenerated from scratch in an isolated temporary operating system directory (`/var/folders/.../v2_1_repro_test_choivuez/`). All 7 generated files yielded identical SHA-256 hashes, confirming **100% deterministic reproducibility**.

---

## 10. Automated Test Results

The full test suite was executed in the designated Python 3.12 environment (`/Users/stsfintech/.venvs/sts-ai-numpy231-check/bin/pytest`):

```bash
$ PYTHONPATH=. pytest ml/service/tests/test_personal_v2_data_integrity.py ml/service/tests/test_personal_v2_1_data_integrity.py -v

ml/service/tests/test_personal_v2_data_integrity.py::test_manifest_and_sha256_checksums PASSED
ml/service/tests/test_personal_v2_data_integrity.py::test_main_dataset_and_partitions PASSED
ml/service/tests/test_personal_v2_data_integrity.py::test_adversarial_challenge_suite PASSED
ml/service/tests/test_personal_v2_data_integrity.py::test_merchant_family_disjointness PASSED
ml/service/tests/test_personal_v2_data_integrity.py::test_temporal_boundaries PASSED
ml/service/tests/test_personal_v2_data_integrity.py::test_full_pipeline_audit PASSED
ml/service/tests/test_personal_v2_1_data_integrity.py::test_v2_1_manifest_and_sha256_checksums PASSED
ml/service/tests/test_personal_v2_1_data_integrity.py::test_v2_1_main_dataset_and_partitions PASSED
ml/service/tests/test_personal_v2_1_data_integrity.py::test_v2_1_directional_polarity_integrity PASSED
ml/service/tests/test_personal_v2_1_data_integrity.py::test_v2_1_no_tax_refunds_or_unresolved_capital_returns PASSED
ml/service/tests/test_personal_v2_1_data_integrity.py::test_v2_1_standalone_abstention_review_dataset PASSED
ml/service/tests/test_personal_v2_1_data_integrity.py::test_v2_1_adversarial_challenge_suite PASSED
ml/service/tests/test_personal_v2_1_data_integrity.py::test_v2_1_merchant_family_disjointness PASSED
ml/service/tests/test_personal_v2_1_data_integrity.py::test_v2_1_temporal_boundaries_and_future_documentation PASSED
ml/service/tests/test_personal_v2_1_data_integrity.py::test_v2_1_full_pipeline_audit PASSED

============================== 15 passed in 3.96s ==============================
```

Existing enterprise tests and personal V1 regression tests continue to pass with 0 regressions.

---

## 11. Git Status Confirmation

Git working tree verification in `STS-Fintech-AI-Financial-Intelligence`:
- Branch: `feature/step-7-3b-1-v2-models`
- Pre-existing modified files:
  - `ml/evaluation/evaluate_step_7_3b_1.py` (preserved)
  - `ml/models/v2/step_7_3b_1_metadata.json` (preserved)
- Untracked artifacts created:
  - `ml/data/personal/v2_1/`
  - `ml/training/generate_personal_data_v2_1.py`
  - `ml/training/validate_personal_data_v2_1.py`
  - `ml/service/tests/test_personal_v2_1_data_integrity.py`
  - `ml/reports/personal_finance_v2_1_remediation_report.md`
- No commits, staging, pushes, or resets performed.
- `ExpenseTrack1` repository remains 100% untouched.

---

## 12. Final Acceptance Decision

**Decision**: **ACCEPTED FOR MODEL TRAINING (PHASE 4.2E READY)**

1. **Tax Refunds**: Completely removed from supervised training data; 50 records routed to standalone `TAX_REFUND_REVIEW`.
2. **Ambiguous Capital Returns**: 332 records cleanly routed to standalone Abstention Review under 3 explicit accounting review reason codes.
3. **Directional Polarity**: 100% compliance; zero credit markers in expense debits, zero debit markers in income credits.
4. **Taxonomy & Balance**: Canonical 19-class taxonomy and exact 85,000-record distribution preserved.
5. **Anti-Leakage**: Mathematically proven disjoint merchant and template families; MinHash LSH similarity $\le 0.391$.
6. **Reproducibility**: Verified byte-for-byte in isolated temporary environments.

The dataset is now mathematically and architecturally certified for **Phase 4.2E: Model Training, Temperature Calibration, and Threshold Tuning**.
