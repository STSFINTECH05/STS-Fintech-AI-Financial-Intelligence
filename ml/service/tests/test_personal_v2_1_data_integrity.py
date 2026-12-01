"""
STS FINTECH - MILESTONE 2 - STEP 7.4B-3 / PHASE 4.2D.2
Unit & Integration Test Suite: Personal Finance Classifier V2.1 Dataset Integrity

Tests all critical mathematical and structural invariants of the remediated V2.1 datasets:
- Manifest existence and SHA-256 checksum verification.
- Partition sizes and exact 19-class counts (85,000 main records).
- 100% directional polarity consistency (zero credit markers in expense, zero debit in income).
- Complete removal of tax refunds and unresolved capital returns from supervised classes.
- Full 1,500-record reconciliation of V2 Other Income.
- Standalone Abstention Review dataset structure (382 records across 4 reason codes).
- Adversarial challenge suite structure (1,000 cases, 5 groups of 200, all ABSTAIN).
- Merchant family disjointness across Train, Val, and Unseen-Test.
- Temporal bounds and simulated future documentation.
- Template family disjointness and MinHash LSH similarity.
- Deterministic reproducibility.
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

from ml.training.validate_personal_data_v2_1 import (
    run_all_checks,
    compute_sha256,
    MinHashLSH,
    EXPENSE_CLASSES,
    INCOME_CLASSES,
    EXPECTED_CLASS_TARGETS
)

DATA_DIR = os.path.join(BASE_DIR, "ml", "data", "personal", "v2_1")
V2_DATA_DIR = os.path.join(BASE_DIR, "ml", "data", "personal", "v2")
MANIFEST_PATH = os.path.join(DATA_DIR, "dataset_manifest_v2_1.json")


def test_v2_1_manifest_and_sha256_checksums():
    """Verify that the V2.1 manifest exists and matches file SHA-256 hashes exactly."""
    assert os.path.exists(MANIFEST_PATH), "Manifest file not found"
    with open(MANIFEST_PATH, "r") as f:
        manifest = json.load(f)

    assert manifest["version"] == "2.1.0"
    assert manifest["total_main_records"] == 85000
    assert manifest["total_challenge_records"] == 1000
    assert manifest["total_review_records"] == 382
    assert len(manifest["sha256_checksums"]) == 7

    for fname, expected_hash in manifest["sha256_checksums"].items():
        fpath = os.path.join(DATA_DIR, fname)
        assert os.path.exists(fpath), f"File {fname} missing"
        actual_hash = compute_sha256(fpath)
        assert actual_hash == expected_hash, f"Hash mismatch for {fname}"


def test_v2_1_main_dataset_and_partitions():
    """Verify exact partition sizes and 19-class distribution."""
    train_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_1_train.csv"))
    val_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_1_val.csv"))
    unseen_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_1_unseen_test.csv"))
    oot_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_1_oot_test.csv"))
    main_df = pd.read_csv(os.path.join(DATA_DIR, "personal_transactions_synthetic_v2_1.csv"))

    assert len(train_df) == 59500
    assert len(val_df) == 8500
    assert len(unseen_df) == 8500
    assert len(oot_df) == 8500
    assert len(main_df) == 85000

    assert main_df["ground_truth_category"].nunique() == 19
    class_counts = main_df["ground_truth_category"].value_counts().to_dict()
    for cat, exp_cnt in EXPECTED_CLASS_TARGETS.items():
        assert class_counts[cat] == exp_cnt


def test_v2_1_directional_polarity_integrity():
    """Verify zero directional polarity conflicts across all 85,000 records."""
    main_df = pd.read_csv(os.path.join(DATA_DIR, "personal_transactions_synthetic_v2_1.csv"))
    exp_df = main_df[main_df["transaction_direction"] == "expense"]
    inc_df = main_df[main_df["transaction_direction"] == "income"]

    assert len(exp_df) == 69000
    assert len(inc_df) == 16000

    # No credit markers in expense (except allowed instrument 'credit card')
    def has_cr(text: str) -> bool:
        clean = re.sub(r'\bcredit\s+card\b', '', text, flags=re.I)
        return bool(re.search(r'\b(CR|CREDIT|INWARD)\b', clean, re.I))

    # No debit markers in income
    def has_dr(text: str) -> bool:
        return bool(re.search(r'\b(DR|DEBIT|OUTGOING)\b', text, re.I))

    assert exp_df["description"].apply(has_cr).sum() == 0
    assert inc_df["description"].apply(has_dr).sum() == 0


def test_v2_1_no_tax_refunds_or_unresolved_capital_returns():
    """Verify complete removal of tax refunds and capital returns from supervised data."""
    main_df = pd.read_csv(os.path.join(DATA_DIR, "personal_transactions_synthetic_v2_1.csv"))
    prohibited_fams = {"mf_itr_refund", "mf_security_return", "mf_lic_maturity", "mf_pf_settlement"}
    assert not main_df["merchant_family_id"].isin(prohibited_fams).any()

    # Prohibited keywords in Other Income
    other_inc = main_df[main_df["ground_truth_category"] == "Other Income"]
    prohibited_kw = r'\b(?:ITR|TAX REFUND|SECURITY DEPOSIT RETURN|POLICY MATURITY|PROVIDENT FUND|EPFO FINAL SETTLEMENT)\b'
    assert other_inc["description"].str.contains(prohibited_kw, case=False, regex=True).sum() == 0


def test_v2_1_standalone_abstention_review_dataset():
    """Verify standalone Abstention Review dataset structure (382 records across 4 reason codes)."""
    review_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_1_abstention_review.csv"))
    assert len(review_df) == 382
    assert (review_df["expected_action"] == "ABSTAIN").all()

    counts = review_df["reason_code"].value_counts().to_dict()
    assert counts["PROVIDENT_FUND_SETTLEMENT"] == 121
    assert counts["SECURITY_DEPOSIT_RETURN"] == 111
    assert counts["POLICY_MATURITY_PROCEEDS"] == 100
    assert counts["TAX_REFUND_REVIEW"] == 50


def test_v2_1_adversarial_challenge_suite():
    """Verify 1,000-record challenge suite with 5 groups of 200, all marked ABSTAIN."""
    chal_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_1_adversarial_challenge.csv"))
    assert len(chal_df) == 1000
    assert (chal_df["expected_action"] == "ABSTAIN").all()
    assert (chal_df["ground_truth_category"] == "ABSTAIN").all()
    assert chal_df["challenge_category"].nunique() == 5
    for cnt in chal_df["challenge_category"].value_counts():
        assert cnt == 200


def test_v2_1_merchant_family_disjointness():
    """Verify zero merchant-family leakage between Train, Val, and Unseen-Test."""
    train_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_1_train.csv"))
    val_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_1_val.csv"))
    unseen_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_1_unseen_test.csv"))

    train_fams = set(train_df["merchant_family_id"].unique())
    val_fams = set(val_df["merchant_family_id"].unique())
    unseen_fams = set(unseen_df["merchant_family_id"].unique())

    assert len(train_fams.intersection(val_fams)) == 0
    assert len(train_fams.intersection(unseen_fams)) == 0
    assert len(val_fams.intersection(unseen_fams)) == 0


def test_v2_1_temporal_boundaries_and_future_documentation():
    """Verify Q1-Q3 vs Q4 temporal split and simulated future documentation."""
    train_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_1_train.csv"))
    val_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_1_val.csv"))
    unseen_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_1_unseen_test.csv"))
    oot_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_1_oot_test.csv"))

    for df in [train_df, val_df, unseen_df]:
        assert (df["transaction_date"] >= "2026-01-01").all()
        assert (df["transaction_date"] <= "2026-09-30").all()

    assert (oot_df["transaction_date"] >= "2026-10-01").all()
    assert (oot_df["transaction_date"] <= "2026-12-31").all()

    with open(MANIFEST_PATH, "r") as f:
        manifest = json.load(f)
    oot_meta = manifest["temporal_boundaries"]["oot_test"]
    assert "simulated_future_documentation" in oot_meta


def test_v2_1_full_pipeline_audit():
    """Execute the full 15-point audit function."""
    run_all_checks()
