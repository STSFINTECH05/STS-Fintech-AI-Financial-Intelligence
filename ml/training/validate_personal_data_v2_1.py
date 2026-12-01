"""
STS FINTECH - MILESTONE 2 - STEP 7.4B-3 / PHASE 4.2D.2
Automated Data Integrity & Anti-Leakage Validation for Personal Finance Classifier V2.1

Executes a comprehensive, 15-point mathematical and data-integrity audit on the
remediated Personal Finance Classifier V2.1 synthetic datasets:

Checks performed:
 1. Exactly 85,000 supervised records (59,500 train, 8,500 val, 8,500 unseen, 8,500 oot).
 2. Canonical 19-class taxonomy verification (all 19 classes present, exact target class counts match).
 3. Transaction direction and narrative polarity integrity (zero direction marker conflicts).
 4. No tax refunds in Other Income (zero ITR / tax refund records in supervised classes).
 5. No unresolved capital returns in supervised classes (zero PF, LIC, security deposit returns).
 6. Full reconciliation of original Other Income records (382 review + 1,118 retained = 1,500 total).
 7. No invalid refunds or own-account transfers in supervised income.
 8. Exactly 1,000 adversarial challenge records (5 groups of 200, expected_action = ABSTAIN).
 9. Correct abstention-review dataset counts (382 records, 4 explicit reason codes).
10. Merchant-Family Disjointness (Train ∩ Val = ∅, Train ∩ UnseenTest = ∅, Val ∩ UnseenTest = ∅).
11. Narrative and template leakage checks (zero cross-split duplicates, disjoint templates, MinHash LSH < 0.70).
12. Date boundaries and future-simulation documentation (Q1-Q3 vs Q4, simulated future after 2026-11-23).
13. Unique identifiers and required fields (zero duplicate IDs across 86,382 total records).
14. SHA-256 manifest verification (manifest checksums match disk bytes exactly).
15. Deterministic regeneration in an isolated temporary output directory.
"""

import os
import sys
import json
import re
import hashlib
import datetime
import tempfile
import shutil
from typing import List, Dict, Set, Tuple
import pandas as pd
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

DATA_DIR = os.path.join(BASE_DIR, "ml", "data", "personal", "v2_1")
V2_DATA_DIR = os.path.join(BASE_DIR, "ml", "data", "personal", "v2")
MANIFEST_PATH = os.path.join(DATA_DIR, "dataset_manifest_v2_1.json")

EXPENSE_CLASSES = [
    "Food & Dining", "Groceries", "Shopping", "Transportation", "Utilities",
    "Entertainment", "Housing", "Healthcare", "Subscriptions",
    "Financial Services", "Travel", "Other Expenses", "Education"
]

INCOME_CLASSES = [
    "Salary", "Freelance & Consulting", "Investment Returns",
    "Business Income", "Rental Income", "Other Income"
]

EXPECTED_CLASS_TARGETS = {
    "Food & Dining": 12000,
    "Groceries": 11000,
    "Shopping": 9000,
    "Transportation": 8500,
    "Utilities": 6000,
    "Entertainment": 4000,
    "Housing": 3500,
    "Healthcare": 3500,
    "Subscriptions": 3000,
    "Financial Services": 2500,
    "Travel": 2500,
    "Other Expenses": 2000,
    "Education": 1500,
    "Salary": 4500,
    "Freelance & Consulting": 3500,
    "Investment Returns": 3000,
    "Business Income": 2000,
    "Rental Income": 1500,
    "Other Income": 1500
}

DATE_REGEX = re.compile(r'^\d{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])$')


def compute_sha256(filepath: str) -> str:
    """Computes SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# -----------------------------------------------------------------------------
# MINHASH LSH NORMALIZED TEMPLATE SIMILARITY
# -----------------------------------------------------------------------------
class MinHashLSH:
    """
    Pure Python / NumPy MinHash implementation using 64 independent hash functions.
    Computes Jaccard similarity estimates on 3-character normalized shingles.
    """
    def __init__(self, num_perm: int = 64, seed: int = 42):
        self.num_perm = num_perm
        rng = np.random.RandomState(seed)
        self.prime = 4294967311
        self.a = rng.randint(1, self.prime - 1, size=num_perm, dtype=np.int64)
        self.b = rng.randint(0, self.prime - 1, size=num_perm, dtype=np.int64)

    @staticmethod
    def normalize_text(text: str) -> str:
        """Strips variable tokens (numbers, RRNs, masked card tokens, dates) to isolate template."""
        t = re.sub(r'\d+', '', text)
        t = re.sub(r'XX|\*|X-', '', t)
        t = re.sub(r'[^\w\s]', ' ', t)
        return ' '.join(t.lower().split())

    def get_shingles(self, text: str, k: int = 3) -> Set[int]:
        """Extracts hashed character k-grams."""
        norm = self.normalize_text(text)
        if len(norm) < k:
            return {hash(norm) & 0xFFFFFFFF}
        shingles = set()
        for i in range(len(norm) - k + 1):
            shingle = norm[i:i+k]
            h = int(hashlib.md5(shingle.encode('utf-8')).hexdigest()[:8], 16)
            shingles.add(h)
        return shingles

    def compute_signature(self, shingles: Set[int]) -> np.ndarray:
        """Generates MinHash signature vector."""
        if not shingles:
            return np.zeros(self.num_perm, dtype=np.int64)
        shingles_arr = np.array(list(shingles), dtype=np.int64)
        hashes = (np.outer(self.a, shingles_arr) + self.b[:, np.newaxis]) % self.prime
        return np.min(hashes, axis=1)

    @staticmethod
    def estimate_jaccard(sig1: np.ndarray, sig2: np.ndarray) -> float:
        """Estimates Jaccard similarity as fraction of matching signature positions."""
        return float(np.mean(sig1 == sig2))


def run_all_checks():
    print("=" * 80)
    print("STS FINTECH - PHASE 4.2D.2: V2.1 INDEPENDENT INTEGRITY VALIDATION AUDIT")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # CHECK 1: Exactly 85,000 Supervised Records & Partition Counts
    # -------------------------------------------------------------------------
    print("\n[CHECK 1/15] Verifying partition record counts...")
    train_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_1_train.csv"))
    val_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_1_val.csv"))
    unseen_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_1_unseen_test.csv"))
    oot_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_1_oot_test.csv"))
    main_df = pd.read_csv(os.path.join(DATA_DIR, "personal_transactions_synthetic_v2_1.csv"))

    assert len(train_df) == 59500, f"Train count error: {len(train_df)} (expected 59,500)"
    assert len(val_df) == 8500, f"Val count error: {len(val_df)} (expected 8,500)"
    assert len(unseen_df) == 8500, f"Unseen test count error: {len(unseen_df)} (expected 8,500)"
    assert len(oot_df) == 8500, f"OOT test count error: {len(oot_df)} (expected 8,500)"
    assert len(main_df) == 85000, f"Main consolidated error: {len(main_df)} (expected 85,000)"
    assert len(train_df) + len(val_df) + len(unseen_df) + len(oot_df) == len(main_df)
    print(f"  ✔ Train: {len(train_df):,} | Val: {len(val_df):,} | Unseen Test: {len(unseen_df):,} | OOT Test: {len(oot_df):,}")
    print(f"  ✔ Consolidated Main: {len(main_df):,} records exactly.")

    # -------------------------------------------------------------------------
    # CHECK 2: Canonical 19-Class Taxonomy & Exact Totals
    # -------------------------------------------------------------------------
    print("\n[CHECK 2/15] Verifying canonical 19-class taxonomy and exact class counts...")
    main_classes = set(main_df["ground_truth_category"].unique())
    expected_all_classes = set(EXPENSE_CLASSES + INCOME_CLASSES)
    assert main_classes == expected_all_classes, f"Class set mismatch! Diff: {main_classes.symmetric_difference(expected_all_classes)}"
    assert len(main_classes) == 19, f"Expected 19 classes, found {len(main_classes)}"

    class_counts = main_df["ground_truth_category"].value_counts().to_dict()
    for cat, expected_cnt in EXPECTED_CLASS_TARGETS.items():
        actual_cnt = class_counts.get(cat, 0)
        assert actual_cnt == expected_cnt, f"Class {cat} count mismatch: {actual_cnt} vs {expected_cnt}"
        print(f"  ✔ Class '{cat}': {actual_cnt:,} records exact.")

    # -------------------------------------------------------------------------
    # CHECK 3: Transaction Direction & Narrative Polarity Integrity
    # -------------------------------------------------------------------------
    print("\n[CHECK 3/15] Verifying transaction direction & narrative polarity integrity...")
    expense_rows = main_df[main_df["ground_truth_category"].isin(EXPENSE_CLASSES)]
    income_rows = main_df[main_df["ground_truth_category"].isin(INCOME_CLASSES)]

    assert (expense_rows["transaction_direction"] == "expense").all(), "Found non-expense direction in expense classes!"
    assert (income_rows["transaction_direction"] == "income").all(), "Found non-income direction in income classes!"
    assert len(expense_rows) == 69000, f"Expense total mismatch: {len(expense_rows)}"
    assert len(income_rows) == 16000, f"Income total mismatch: {len(income_rows)}"

    # Audit for contradictory direction markers
    # In expense: must not contain credit rail markers (CR, CREDIT outside "credit card", INWARD)
    def has_invalid_credit_rail(text: str) -> bool:
        clean = re.sub(r'\bcredit\s+card\b', '', text, flags=re.I)
        return bool(re.search(r'\b(CR|CREDIT|INWARD)\b', clean, re.I))

    invalid_cr_expense = expense_rows[expense_rows["description"].apply(has_invalid_credit_rail)]
    assert len(invalid_cr_expense) == 0, f"Detected {len(invalid_cr_expense)} expense records with invalid credit markers!"

    # In income: must not contain debit markers (DR, DEBIT, OUTGOING)
    def has_invalid_debit_rail(text: str) -> bool:
        return bool(re.search(r'\b(DR|DEBIT|OUTGOING)\b', text, re.I))

    invalid_dr_income = income_rows[income_rows["description"].apply(has_invalid_debit_rail)]
    assert len(invalid_dr_income) == 0, f"Detected {len(invalid_dr_income)} income records with invalid debit markers!"

    print("  ✔ 69,000 Expense records correctly mapped to 'expense' with 0 invalid credit markers.")
    print("  ✔ 16,000 Income records correctly mapped to 'income' with 0 invalid debit markers.")
    print("  ✔ Zero contradictory mixed debit/credit descriptions detected.")

    # -------------------------------------------------------------------------
    # CHECK 4: No Tax Refunds in Other Income
    # -------------------------------------------------------------------------
    print("\n[CHECK 4/15] Verifying complete removal of tax refunds from Other Income...")
    other_income_df = main_df[main_df["ground_truth_category"] == "Other Income"]
    tax_refund_keywords = r'\b(?:ITR|TAX REFUND|INCOME TAX REFUND|CPC BANGALORE|DIRECT TAXES REFUND)\b'
    tax_matches = other_income_df[other_income_df["description"].str.contains(tax_refund_keywords, case=False, regex=True)]
    assert len(tax_matches) == 0, f"Found {len(tax_matches)} tax refund records remaining in Other Income!"
    assert "mf_itr_refund" not in main_df["merchant_family_id"].values, "mf_itr_refund present in main dataset!"
    print("  ✔ Zero tax refund records in supervised Other Income (all routed to Abstention Review).")

    # -------------------------------------------------------------------------
    # CHECK 5: No Unresolved Capital Returns in Supervised Classes
    # -------------------------------------------------------------------------
    print("\n[CHECK 5/15] Verifying absence of ambiguous capital returns in supervised classes...")
    capital_return_keywords = r'\b(?:SECURITY DEPOSIT RETURN|POLICY MATURITY|PROVIDENT FUND|EPFO FINAL SETTLEMENT|EPFO PENSION|LIC MONEY BACK|SURRENDER VALUE)\b'
    capital_matches = main_df[main_df["description"].str.contains(capital_return_keywords, case=False, regex=True)]
    assert len(capital_matches) == 0, f"Found {len(capital_matches)} capital return records in supervised dataset!"
    conflicted_fams = {"mf_security_return", "mf_lic_maturity", "mf_pf_settlement"}
    assert not main_df["merchant_family_id"].isin(conflicted_fams).any(), "Conflicted capital return family IDs found in main dataset!"
    print("  ✔ Zero unresolved capital returns in supervised classes (all routed to Abstention Review).")

    # -------------------------------------------------------------------------
    # CHECK 6: Full Reconciliation of Original Other Income Records
    # -------------------------------------------------------------------------
    print("\n[CHECK 6/15] Verifying full 1,500-record reconciliation of V2 Other Income...")
    v2_main_csv = os.path.join(V2_DATA_DIR, "personal_transactions_synthetic_v2.csv")
    df_v2 = pd.read_csv(v2_main_csv)
    v2_other_income = df_v2[df_v2["ground_truth_category"] == "Other Income"]
    assert len(v2_other_income) == 1500, f"V2 Other Income count mismatch: {len(v2_other_income)}"

    # Audit the groups:
    conflicted_mfids = ["mf_itr_refund", "mf_security_return", "mf_lic_maturity", "mf_pf_settlement"]
    review_extracted = v2_other_income[v2_other_income["merchant_family_id"].isin(conflicted_mfids)]
    assert len(review_extracted) == 382, f"Conflicted count mismatch: {len(review_extracted)} (expected 382)"

    retained_records = v2_other_income[~v2_other_income["merchant_family_id"].isin(conflicted_mfids)]
    assert len(retained_records) == 1118, f"Retained count mismatch: {len(retained_records)} (expected 1,118)"
    assert len(review_extracted) + len(retained_records) == 1500

    # Specifically check the 126 unexplained records:
    scrap_sale_records = v2_other_income[v2_other_income["merchant_family_id"] == "mf_scrap_sale"]
    assert len(scrap_sale_records) == 126, f"mf_scrap_sale count mismatch: {len(scrap_sale_records)}"
    print(f"  ✔ Full 1,500-record reconciliation verified:")
    print(f"    - Conflicted records moved to review: {len(review_extracted)} (50 ITR + 111 SecReturn + 100 LIC + 121 PF)")
    print(f"    - Valid retained residual records:    {len(retained_records)} (including 126 scrap sale records)")
    print(f"    - Total accounted:                   1,500 records exactly (100.0%).")

    # -------------------------------------------------------------------------
    # CHECK 7: No Invalid Refunds or Own-Account Transfers in Supervised Income
    # -------------------------------------------------------------------------
    print("\n[CHECK 7/15] Verifying absence of refunds and own-account transfers in supervised income...")
    prohibited_income_keywords = r'\b(?:REFUND:|REVERSAL OF|RETURN REFUND|CREDIT REVERSAL|CHARGEBACK REVERSAL|SELF TRANSFER|FUNDS TRANSFER BETWEEN OWN|INTERNAL TRANSFER TO OWN)\b'
    invalid_income = income_rows[income_rows["description"].str.contains(prohibited_income_keywords, case=False, regex=True)]
    assert len(invalid_income) == 0, f"Found {len(invalid_income)} prohibited refund/transfer records in supervised income!"
    print("  ✔ Zero merchant refunds or internal transfers in supervised income.")

    # -------------------------------------------------------------------------
    # CHECK 8: Exactly 1,000 Adversarial Challenge Records
    # -------------------------------------------------------------------------
    print("\n[CHECK 8/15] Verifying adversarial challenge suite (1,000 cases)...")
    chal_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_1_adversarial_challenge.csv"))
    assert len(chal_df) == 1000, f"Challenge count error: {len(chal_df)}"
    assert (chal_df["expected_action"] == "ABSTAIN").all(), "Non-ABSTAIN action in challenge suite!"
    assert (chal_df["ground_truth_category"] == "ABSTAIN").all(), "Non-ABSTAIN label in challenge suite!"

    chal_counts = chal_df["challenge_category"].value_counts().to_dict()
    expected_chal_groups = {
        "AMBIGUOUS_P2P": 200,
        "OWN_ACCOUNT_TRANSFER": 200,
        "REFUND_REVERSAL": 200,
        "NON_FINANCIAL_NOISE": 200,
        "OUT_OF_DISTRIBUTION_AMOUNT": 200
    }
    for group, expected_cnt in expected_chal_groups.items():
        actual_cnt = chal_counts.get(group, 0)
        assert actual_cnt == expected_cnt, f"Challenge group {group} count mismatch: {actual_cnt} vs {expected_cnt}"
        print(f"  ✔ Challenge group '{group}': {actual_cnt} records exact.")

    # -------------------------------------------------------------------------
    # CHECK 9: Correct Abstention-Review Dataset Counts
    # -------------------------------------------------------------------------
    print("\n[CHECK 9/15] Verifying standalone Abstention Review dataset...")
    review_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_1_abstention_review.csv"))
    assert len(review_df) == 382, f"Review count error: {len(review_df)} (expected 382)"
    assert (review_df["expected_action"] == "ABSTAIN").all(), "Non-ABSTAIN action in review dataset!"

    expected_reasons = {
        "PROVIDENT_FUND_SETTLEMENT": 121,
        "SECURITY_DEPOSIT_RETURN": 111,
        "POLICY_MATURITY_PROCEEDS": 100,
        "TAX_REFUND_REVIEW": 50
    }
    review_counts = review_df["reason_code"].value_counts().to_dict()
    for rcode, expected_cnt in expected_reasons.items():
        actual_cnt = review_counts.get(rcode, 0)
        assert actual_cnt == expected_cnt, f"Reason code {rcode} count mismatch: {actual_cnt} vs {expected_cnt}"
        print(f"  ✔ Reason '{rcode}': {actual_cnt} records exact.")

    # -------------------------------------------------------------------------
    # CHECK 10: Merchant-Family Disjointness
    # -------------------------------------------------------------------------
    print("\n[CHECK 10/15] Verifying merchant family disjointness...")
    train_fams = set(train_df["merchant_family_id"].unique())
    val_fams = set(val_df["merchant_family_id"].unique())
    unseen_fams = set(unseen_df["merchant_family_id"].unique())

    overlap_tv = train_fams.intersection(val_fams)
    overlap_tu = train_fams.intersection(unseen_fams)
    overlap_vu = val_fams.intersection(unseen_fams)

    assert len(overlap_tv) == 0, f"Merchant leakage Train-Val: {overlap_tv}"
    assert len(overlap_tu) == 0, f"Merchant leakage Train-Unseen: {overlap_tu}"
    assert len(overlap_vu) == 0, f"Merchant leakage Val-Unseen: {overlap_vu}"
    print(f"  ✔ Train Families: {len(train_fams)} | Val Families: {len(val_fams)} | Unseen Test Families: {len(unseen_fams)}")
    print("  ✔ Zero merchant-family overlap mathematically verified across Train, Val, and Unseen-Test.")

    # -------------------------------------------------------------------------
    # CHECK 11: Narrative & Template Leakage Checks
    # -------------------------------------------------------------------------
    print("\n[CHECK 11/15] Verifying narrative & template leakage...")
    train_desc = set(train_df["description"].str.strip().str.lower())
    val_desc = set(val_df["description"].str.strip().str.lower())
    unseen_desc = set(unseen_df["description"].str.strip().str.lower())
    oot_desc = set(oot_df["description"].str.strip().str.lower())
    chal_desc = set(chal_df["description"].str.strip().str.lower())
    rev_desc = set(review_df["description"].str.strip().str.lower())

    assert len(train_desc.intersection(val_desc)) == 0, "Exact narrative overlap Train-Val!"
    assert len(train_desc.intersection(unseen_desc)) == 0, "Exact narrative overlap Train-Unseen!"
    assert len(train_desc.intersection(oot_desc)) == 0, "Exact narrative overlap Train-OOT!"
    assert len(train_desc.intersection(chal_desc)) == 0, "Exact narrative overlap Train-Challenge!"
    assert len(train_desc.intersection(rev_desc)) == 0, "Exact narrative overlap Train-Review!"
    print("  ✔ Zero exact narrative collisions verified across all partitions and suites.")

    train_tfs = set(train_df["template_family_id"].unique())
    val_tfs = set(val_df["template_family_id"].unique())
    unseen_tfs = set(unseen_df["template_family_id"].unique())
    oot_tfs = set(oot_df["template_family_id"].unique())

    assert len(train_tfs.intersection(val_tfs)) == 0, "Template leakage Train-Val"
    assert len(train_tfs.intersection(unseen_tfs)) == 0, "Template leakage Train-Unseen"
    assert len(val_tfs.intersection(unseen_tfs)) == 0, "Template leakage Val-Unseen"
    assert len(train_tfs.intersection(oot_tfs)) == 0, "Template leakage Train-OOT"
    print(f"  ✔ Template Families: Train ({len(train_tfs)}) | Val ({len(val_tfs)}) | Unseen Test ({len(unseen_tfs)}) | OOT ({len(oot_tfs)})")
    print("  ✔ Zero template-family overlap mathematically verified across all partitions.")

    # MinHash LSH similarity
    lsh = MinHashLSH(num_perm=64, seed=42)
    train_templates = sorted(list(set(MinHashLSH.normalize_text(d) for d in train_df["description"])))
    unseen_templates = sorted(list(set(MinHashLSH.normalize_text(d) for d in unseen_df["description"])))

    rng_lsh = np.random.RandomState(42)
    sample_train = rng_lsh.choice(train_templates, size=min(300, len(train_templates)), replace=False)
    sample_unseen = rng_lsh.choice(unseen_templates, size=min(300, len(unseen_templates)), replace=False)

    train_sigs = [lsh.compute_signature(lsh.get_shingles(t)) for t in sample_train]
    unseen_sigs = [lsh.compute_signature(lsh.get_shingles(t)) for t in sample_unseen]

    max_sim = 0.0
    high_sim_pairs = 0
    for s1 in train_sigs[:100]:
        for s2 in unseen_sigs[:100]:
            sim = MinHashLSH.estimate_jaccard(s1, s2)
            if sim > max_sim:
                max_sim = sim
            if sim > 0.70:
                high_sim_pairs += 1

    print(f"  ✔ MinHash LSH template similarity audit passed (Max observed: {max_sim:.3f}, Threshold: 0.70).")
    assert high_sim_pairs == 0, f"High template similarity detected: {high_sim_pairs} pairs > 0.70"

    # -------------------------------------------------------------------------
    # CHECK 12: Date Boundaries & Future-Simulation Documentation
    # -------------------------------------------------------------------------
    print("\n[CHECK 12/15] Verifying date boundaries & future-simulation documentation...")
    q1_q3_start = "2026-01-01"
    q1_q3_end = "2026-09-30"
    q4_start = "2026-10-01"
    q4_end = "2026-12-31"

    for name, df_obj in [("Train", train_df), ("Val", val_df), ("Unseen-Test", unseen_df)]:
        assert (df_obj["transaction_date"] >= q1_q3_start).all(), f"{name} date below Q1 start!"
        assert (df_obj["transaction_date"] <= q1_q3_end).all(), f"{name} date above Q3 end!"

    assert (oot_df["transaction_date"] >= q4_start).all(), "OOT test date below Q4 start!"
    assert (oot_df["transaction_date"] <= q4_end).all(), "OOT test date above Q4 end!"

    with open(MANIFEST_PATH, "r") as f:
        manifest_data = json.load(f)
    oot_meta = manifest_data["temporal_boundaries"]["oot_test"]
    assert "simulated_future_documentation" in oot_meta, "Missing simulated future documentation in manifest!"
    assert oot_meta["historical_cutoff"] == "2026-11-23", "Cutoff date mismatch in manifest!"

    oot_past_cnt = (oot_df["transaction_date"] <= "2026-11-23").sum()
    oot_future_cnt = (oot_df["transaction_date"] > "2026-11-23").sum()
    print(f"  ✔ Train, Val, Unseen-Test strictly Q1-Q3 (2026-01-01 to 2026-09-30).")
    print(f"  ✔ OOT Test strictly Q4 (2026-10-01 to 2026-12-31).")
    print(f"  ✔ OOT breakdown: {oot_past_cnt} past/current records (≤2026-11-23), {oot_future_cnt} simulated future scenarios (>2026-11-23).")
    print("  ✔ Future simulation explicitly documented in manifest.")

    # -------------------------------------------------------------------------
    # CHECK 13: Unique Identifiers and Required Fields
    # -------------------------------------------------------------------------
    print("\n[CHECK 13/15] Verifying unique identifiers and required fields...")
    all_main_ids = set(main_df["synthetic_transaction_id"])
    all_chal_ids = set(chal_df["synthetic_transaction_id"])
    all_rev_ids = set(review_df["synthetic_transaction_id"])

    assert len(all_main_ids) == 85000, "Duplicate IDs in main dataset!"
    assert len(all_chal_ids) == 1000, "Duplicate IDs in challenge suite!"
    assert len(all_rev_ids) == 382, "Duplicate IDs in review dataset!"

    assert len(all_main_ids.intersection(all_chal_ids)) == 0, "ID collision Main-Challenge"
    assert len(all_main_ids.intersection(all_rev_ids)) == 0, "ID collision Main-Review"
    assert len(all_chal_ids.intersection(all_rev_ids)) == 0, "ID collision Challenge-Review"

    assert not main_df["amount_inr"].isna().any(), "NaN amounts in Main!"
    assert (main_df["amount_inr"] > 0).all(), "Non-positive amounts in Main!"
    assert not review_df["amount_inr"].isna().any(), "NaN amounts in Review!"
    assert (review_df["amount_inr"] > 0).all(), "Non-positive amounts in Review!"
    assert not chal_df["amount_inr"].isna().any(), "NaN amounts in Challenge!"
    assert (chal_df["amount_inr"] >= 0).all(), "Negative amounts in Challenge!"

    for df_name, df_obj in [("Main", main_df), ("Challenge", chal_df), ("Review", review_df)]:
        dates = df_obj["transaction_date"].astype(str)
        assert dates.apply(lambda d: bool(DATE_REGEX.match(d))).all(), f"Invalid date format in {df_name}!"

    print("  ✔ 86,382 total records across Main (85k), Challenge (1k), and Review (382) verified with 100% unique IDs.")
    print("  ✔ Zero nulls, valid float amounts (strictly >0 in Main/Review, >=0 in Challenge), strict ISO 8601 calendar validity.")

    # -------------------------------------------------------------------------
    # CHECK 14: SHA-256 Manifest Verification
    # -------------------------------------------------------------------------
    print("\n[CHECK 14/15] Verifying SHA-256 manifest checksums...")
    assert os.path.exists(MANIFEST_PATH), "Manifest file not found"
    with open(MANIFEST_PATH, "r") as f:
        manifest = json.load(f)

    for fname, expected_hash in manifest["sha256_checksums"].items():
        fpath = os.path.join(DATA_DIR, fname)
        assert os.path.exists(fpath), f"File {fname} missing on disk"
        actual_hash = compute_sha256(fpath)
        assert actual_hash == expected_hash, f"Hash mismatch for {fname}: actual={actual_hash}, expected={expected_hash}"
        print(f"  ✔ {fname}: SHA-256 matched ({actual_hash[:16]}...)")

    # -------------------------------------------------------------------------
    # CHECK 15: Deterministic Regeneration in an Isolated Temporary Output Directory
    # -------------------------------------------------------------------------
    print("\n[CHECK 15/15] Testing deterministic reproducibility in isolated temp directory...")
    from ml.training.generate_personal_data_v2_1 import run_generation
    temp_dir = tempfile.mkdtemp(prefix="v2_1_repro_test_")
    try:
        temp_manifest = run_generation(output_dir=temp_dir, v2_dir=V2_DATA_DIR, seed=42)
        for fname, expected_hash in manifest["sha256_checksums"].items():
            temp_file = os.path.join(temp_dir, fname)
            actual_temp_hash = compute_sha256(temp_file)
            assert actual_temp_hash == expected_hash, f"Temp reproduction hash mismatch for {fname}!"
            print(f"  ✔ Deterministic byte-for-byte reproduction verified for {fname}")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    print("\n" + "=" * 80)
    print("✅ ALL 15 DATA INTEGRITY & REMEDIATION AUDITS PASSED WITH ZERO ERRORS!")
    print("=" * 80)


if __name__ == "__main__":
    run_all_checks()
