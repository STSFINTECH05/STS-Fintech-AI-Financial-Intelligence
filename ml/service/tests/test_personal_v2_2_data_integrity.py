"""
STS FINTECH - MILESTONE 2 - STEP 7.4B-3 / PHASE 4.2E.2B
Unit & Integration Test Suite: Personal Finance Classifier V2.2 Dataset Integrity

Tests all critical mathematical and structural invariants of the V2.2 datasets:
- Manifest existence and exact SHA-256 checksum verification for all 9 artifacts.
- Exact partition sizes: Dev-Train (65,000), Dev-Val (10,000), Blind Unseen Test (10,000), Blind OOT Test (15,000), Full Main (100,000).
- Canonical 19-class taxonomy and exact category allocations.
- Expanded merchant catalog: 456 distinct merchant families (exactly 24 per class).
- 100% merchant family disjointness across Dev-Train (285), Dev-Val (57), and Blind Unseen Test (57).
- Blind OOT composition: exactly 9,750 recurring Train families (65.0%) and 5,250 emerging Q4 families (35.0%).
- Dedicated Stage 1 Guard datasets: Guard Train (30,000 rows, 20k:10k) and Guard Val (6,000 rows, 4k:2k) with 2:1 balance.
- Blind Adversarial Challenge suite: 1,500 records across 5 balanced groups of 300, all ABSTAIN.
- Blind Accounting Review suite: 500 records across 5 balanced groups of 100, all ABSTAIN, direction=income.
- 100% directional narrative polarity consistency (zero credit markers in expense, zero debit in income).
- Narrative template isolation & MinHash LSH similarity (< 0.70).
- Temporal bounds & simulated future documentation (> 2026-11-23).
- Amount bounds and extreme boundary test cases.
- Unique transaction IDs and schema integrity.
- Sealed blind directory governance.
"""

import os
import sys
import json
import re
import pytest
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from ml.training.validate_personal_data_v2_2 import (
    validate_v2_2_datasets,
    compute_sha256,
    MinHashLSH,
    EXPENSE_CLASSES,
    INCOME_CLASSES,
    CANONICAL_CLASSES,
    EXPECTED_CLASS_TARGETS,
    DATA_DIR,
    BLIND_DIR,
    MANIFEST_PATH
)
from ml.training.generate_personal_data_v2_2 import MERCHANT_CATALOG


@pytest.fixture(scope="module")
def manifest_data():
    assert os.path.exists(MANIFEST_PATH), f"Manifest file not found: {MANIFEST_PATH}"
    with open(MANIFEST_PATH, "r") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def loaded_datasets():
    return {
        "train": pd.read_csv(os.path.join(DATA_DIR, "personal_v2_2_dev_train.csv")),
        "val": pd.read_csv(os.path.join(DATA_DIR, "personal_v2_2_dev_val.csv")),
        "guard_train": pd.read_csv(os.path.join(DATA_DIR, "personal_v2_2_guard_train.csv")),
        "guard_val": pd.read_csv(os.path.join(DATA_DIR, "personal_v2_2_guard_val.csv")),
        "full": pd.read_csv(os.path.join(DATA_DIR, "personal_transactions_synthetic_v2_2_full.csv")),
        "unseen": pd.read_csv(os.path.join(BLIND_DIR, "personal_v2_2_unseen_merchant_test_blind.csv")),
        "oot": pd.read_csv(os.path.join(BLIND_DIR, "personal_v2_2_oot_test_blind.csv")),
        "chal": pd.read_csv(os.path.join(BLIND_DIR, "personal_v2_2_adversarial_challenge_blind.csv")),
        "rev": pd.read_csv(os.path.join(BLIND_DIR, "personal_v2_2_accounting_review_blind.csv")),
    }


def test_v2_2_manifest_and_sha256_checksums(manifest_data):
    """Verify manifest metadata, record counts, and bit-for-bit SHA-256 checksums."""
    assert manifest_data["version"] == "2.2.0"
    assert manifest_data["total_main_records"] == 100000
    assert manifest_data["total_guard_train_records"] == 30000
    assert manifest_data["total_guard_val_records"] == 6000
    assert manifest_data["total_challenge_records"] == 1500
    assert manifest_data["total_review_records"] == 500
    assert manifest_data["merchant_catalog_family_count"] == 456
    assert manifest_data["canonical_classes_count"] == 19

    checksums = manifest_data["sha256_checksums"]
    assert len(checksums) == 9

    for rel_path, expected_h in checksums.items():
        full_p = os.path.join(DATA_DIR, rel_path)
        assert os.path.exists(full_p), f"Artifact missing on disk: {full_p}"
        actual_h = compute_sha256(full_p)
        assert actual_h == expected_h, f"SHA-256 mismatch for {rel_path}:\n  expected: {expected_h}\n  actual:   {actual_h}"


def test_v2_2_partition_sizes_and_class_targets(loaded_datasets):
    """Verify exact partition record counts and canonical 19-class targets."""
    df_train = loaded_datasets["train"]
    df_val = loaded_datasets["val"]
    df_unseen = loaded_datasets["unseen"]
    df_oot = loaded_datasets["oot"]
    df_full = loaded_datasets["full"]

    assert len(df_train) == 65000
    assert len(df_val) == 10000
    assert len(df_unseen) == 10000
    assert len(df_oot) == 15000
    assert len(df_full) == 100000

    assert df_full["ground_truth_category"].nunique() == 19
    full_counts = df_full["ground_truth_category"].value_counts().to_dict()
    for cat, exp_cnt in EXPECTED_CLASS_TARGETS.items():
        assert full_counts[cat] == exp_cnt, f"Class {cat} count mismatch: {full_counts.get(cat)} vs {exp_cnt}"


def test_v2_2_merchant_catalog_and_family_disjointness(loaded_datasets):
    """Verify 456 merchant families and 100% pairwise disjointness between Dev-Train, Dev-Val, and Blind Unseen."""
    assert len(MERCHANT_CATALOG) == 19
    for cat, fams in MERCHANT_CATALOG.items():
        assert len(fams) == 24

    df_train = loaded_datasets["train"]
    df_val = loaded_datasets["val"]
    df_unseen = loaded_datasets["unseen"]
    df_oot = loaded_datasets["oot"]

    train_fams = set(df_train["merchant_family_id"].unique())
    val_fams = set(df_val["merchant_family_id"].unique())
    unseen_fams = set(df_unseen["merchant_family_id"].unique())
    oot_fams = set(df_oot["merchant_family_id"].unique())

    assert len(train_fams) == 285
    assert len(val_fams) == 57
    assert len(unseen_fams) == 57

    # Strict pairwise disjointness
    assert len(train_fams & val_fams) == 0, f"Train-Val leak: {train_fams & val_fams}"
    assert len(train_fams & unseen_fams) == 0, f"Train-Unseen leak: {train_fams & unseen_fams}"
    assert len(val_fams & unseen_fams) == 0, f"Val-Unseen leak: {val_fams & unseen_fams}"

    # Emerging Q4 families in OOT
    oot_emerging = oot_fams - train_fams
    assert len(oot_emerging) == 57
    assert len(val_fams & oot_emerging) == 0
    assert len(unseen_fams & oot_emerging) == 0


def test_v2_2_oot_composition(loaded_datasets):
    """Verify Blind OOT has exactly 65% recurring Train families and 35% emerging Q4 families."""
    df_oot = loaded_datasets["oot"]
    df_train = loaded_datasets["train"]
    train_fams = set(df_train["merchant_family_id"].unique())

    is_recurring = df_oot["merchant_family_id"].isin(train_fams)
    rec_count = int(is_recurring.sum())
    emg_count = int((~is_recurring).sum())

    assert rec_count == 9750  # exactly 65.0%
    assert emg_count == 5250  # exactly 35.0%
    assert rec_count + emg_count == 15000


def test_v2_2_stage1_guard_datasets(loaded_datasets):
    """Verify Guard Train (30k) and Guard Val (6k) 2:1 commercial:non-commercial balance."""
    df_gt = loaded_datasets["guard_train"]
    df_gv = loaded_datasets["guard_val"]

    assert len(df_gt) == 30000
    assert (df_gt["binary_label"] == 0).sum() == 20000
    assert (df_gt["binary_label"] == 1).sum() == 10000

    assert len(df_gv) == 6000
    assert (df_gv["binary_label"] == 0).sum() == 4000
    assert (df_gv["binary_label"] == 1).sum() == 2000

    assert df_gt["synthetic_transaction_id"].is_unique
    assert df_gv["synthetic_transaction_id"].is_unique


def test_v2_2_blind_challenge_suite(loaded_datasets):
    """Verify Blind Adversarial Challenge suite has 1,500 records across 5 groups of 300."""
    df_chal = loaded_datasets["chal"]
    assert len(df_chal) == 1500
    assert (df_chal["expected_action"] == "ABSTAIN").all()
    assert (df_chal["ground_truth_category"] == "ABSTAIN").all()

    counts = df_chal["challenge_category"].value_counts().to_dict()
    assert counts == {
        "OUT_OF_DISTRIBUTION_AMOUNT": 300,
        "REFUND_REVERSAL": 300,
        "NON_FINANCIAL_NOISE": 300,
        "AMBIGUOUS_P2P": 300,
        "OWN_ACCOUNT_TRANSFER": 300
    }


def test_v2_2_blind_accounting_review_suite(loaded_datasets):
    """Verify Blind Accounting Review suite has 500 records across 5 groups of 100."""
    df_rev = loaded_datasets["rev"]
    assert len(df_rev) == 500
    assert (df_rev["expected_action"] == "ABSTAIN").all()
    assert (df_rev["ground_truth_category"] == "ABSTAIN").all()
    assert (df_rev["transaction_direction"] == "income").all()

    counts = df_rev["reason_code"].value_counts().to_dict()
    assert counts == {
        "TAX_REFUND_REVIEW": 100,
        "SECURITY_DEPOSIT_RETURN": 100,
        "POLICY_MATURITY_PROCEEDS": 100,
        "INSURANCE_SURRENDER_VALUE": 100,
        "PROVIDENT_FUND_SETTLEMENT": 100
    }


def test_v2_2_directional_narrative_polarity(loaded_datasets):
    """Verify 100% directional narrative polarity (zero credit in expense, zero debit in income)."""
    def has_invalid_credit_rail(text: str) -> bool:
        clean = re.sub(r'\b(?:credit\s+card|home\s+credit|tvs\s+credit)\b', '', text, flags=re.I)
        return bool(re.search(r'\b(CR|CREDIT|INWARD|CREDITED)\b', clean, re.I))

    def has_invalid_debit_rail(text: str) -> bool:
        return bool(re.search(r'\b(DR|DEBIT|OUTGOING|PURCHASE)\b', text, re.I))

    for split_key in ["train", "val", "unseen", "oot"]:
        df = loaded_datasets[split_key]
        exp_df = df[df["transaction_direction"] == "expense"]
        inc_df = df[df["transaction_direction"] == "income"]

        assert len(exp_df[exp_df["description"].apply(has_invalid_credit_rail)]) == 0
        assert len(inc_df[inc_df["description"].apply(has_invalid_debit_rail)]) == 0


def test_v2_2_date_boundaries_and_simulation(loaded_datasets, manifest_data):
    """Verify Q1-Q3 vs Q4 temporal split and simulated future documentation."""
    date_regex = re.compile(r'^\d{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])$')
    for split_key in ["train", "val", "unseen", "oot"]:
        df = loaded_datasets[split_key]
        assert df["transaction_date"].str.match(date_regex).all()

    tr_max = pd.to_datetime(loaded_datasets["train"]["transaction_date"]).max()
    va_max = pd.to_datetime(loaded_datasets["val"]["transaction_date"]).max()
    un_max = pd.to_datetime(loaded_datasets["unseen"]["transaction_date"]).max()
    oot_min = pd.to_datetime(loaded_datasets["oot"]["transaction_date"]).min()
    oot_max = pd.to_datetime(loaded_datasets["oot"]["transaction_date"]).max()

    assert tr_max <= pd.Timestamp("2026-09-30")
    assert va_max <= pd.Timestamp("2026-09-30")
    assert un_max <= pd.Timestamp("2026-09-30")
    assert oot_min >= pd.Timestamp("2026-10-01")
    assert oot_max <= pd.Timestamp("2026-12-31")

    oot_boundaries = manifest_data["temporal_boundaries"]["blind_oot_test"]
    assert oot_boundaries["historical_cutoff"] == "2026-11-23"
    assert "simulated_future_documentation" in oot_boundaries


def test_v2_2_amount_boundaries(loaded_datasets):
    """Verify positive amount values and presence of boundary test cases near ₹1.0 and ₹900k-₹1M."""
    df_full = loaded_datasets["full"]
    assert (df_full["amount_inr"] > 0).all()
    assert len(df_full[df_full["amount_inr"] <= 5.0]) > 0
    assert len(df_full[df_full["amount_inr"] >= 800000.0]) > 0


def test_v2_2_full_15_point_validator():
    """Execute the full 15-point programmatic audit and assert all checks pass."""
    results = validate_v2_2_datasets()
    assert len(results) == 15
    for check_name, status in results.items():
        assert status == "PASSED", f"Check {check_name} did not pass: {status}"
