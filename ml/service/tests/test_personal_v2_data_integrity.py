"""
STS FINTECH - MILESTONE 2 - STEP 7.4B-3 / PHASE 4.2D
Unit & Integration Test Suite: Personal Finance Classifier V2 Dataset Integrity

Tests all critical mathematical and structural invariants of the generated V2 datasets:
- Partition sizes and class counts.
- 19-class canonical taxonomy coverage.
- Merchant family disjointness across Train, Val, and Unseen-Test.
- Temporal bounds (Q1-Q3 vs Q4).
- Adversarial challenge suite structure (1,000 cases, 5 groups of 200, expected_action = ABSTAIN).
- Narrative deduplication and MinHash LSH template similarity.
- SHA-256 manifest verification.
"""

import os
import json
import pytest
import pandas as pd
from ml.training.validate_personal_data_v2 import run_all_checks, compute_sha256, MinHashLSH

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DATA_DIR = os.path.join(BASE_DIR, "ml", "data", "personal", "v2")
MANIFEST_PATH = os.path.join(DATA_DIR, "dataset_manifest_v2.json")


def test_manifest_and_sha256_checksums():
    """Verify that the manifest exists and matches file SHA-256 hashes exactly."""
    assert os.path.exists(MANIFEST_PATH), "Manifest file not found"
    with open(MANIFEST_PATH, "r") as f:
        manifest = json.load(f)

    for fname, expected_hash in manifest["sha256_checksums"].items():
        fpath = os.path.join(DATA_DIR, fname)
        assert os.path.exists(fpath), f"File {fname} missing"
        actual_hash = compute_sha256(fpath)
        assert actual_hash == expected_hash, f"Hash mismatch for {fname}"


def test_main_dataset_and_partitions():
    """Verify exact partition sizes and 19-class distribution."""
    train_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_train.csv"))
    val_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_val.csv"))
    unseen_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_unseen_test.csv"))
    oot_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_oot_test.csv"))
    main_df = pd.read_csv(os.path.join(DATA_DIR, "personal_transactions_synthetic_v2.csv"))

    assert len(train_df) == 59500
    assert len(val_df) == 8500
    assert len(unseen_df) == 8500
    assert len(oot_df) == 8500
    assert len(main_df) == 85000

    # 19 unique canonical classes
    assert main_df["ground_truth_category"].nunique() == 19
    # Direction integrity
    assert (main_df[main_df["ground_truth_category"] == "Salary"]["transaction_direction"] == "income").all()
    assert (main_df[main_df["ground_truth_category"] == "Food & Dining"]["transaction_direction"] == "expense").all()


def test_adversarial_challenge_suite():
    """Verify 1,000-record challenge suite with 5 groups of 200, all marked ABSTAIN."""
    challenge_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_adversarial_challenge.csv"))
    assert len(challenge_df) == 1000
    assert (challenge_df["expected_action"] == "ABSTAIN").all()
    assert (challenge_df["ground_truth_category"] == "ABSTAIN").all()
    assert challenge_df["challenge_category"].nunique() == 5
    for count in challenge_df["challenge_category"].value_counts():
        assert count == 200


def test_merchant_family_disjointness():
    """Verify zero merchant-family leakage between Train, Val, and Unseen-Test."""
    train_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_train.csv"))
    val_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_val.csv"))
    unseen_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_unseen_test.csv"))

    train_fams = set(train_df["merchant_family_id"].unique())
    val_fams = set(val_df["merchant_family_id"].unique())
    unseen_fams = set(unseen_df["merchant_family_id"].unique())

    assert len(train_fams.intersection(val_fams)) == 0
    assert len(train_fams.intersection(unseen_fams)) == 0
    assert len(val_fams.intersection(unseen_fams)) == 0


def test_temporal_boundaries():
    """Verify Q1-Q3 vs Q4 temporal split."""
    train_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_train.csv"))
    val_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_val.csv"))
    unseen_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_unseen_test.csv"))
    oot_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_oot_test.csv"))

    for df in [train_df, val_df, unseen_df]:
        assert (df["transaction_date"] >= "2026-01-01").all()
        assert (df["transaction_date"] <= "2026-09-30").all()

    assert (oot_df["transaction_date"] >= "2026-10-01").all()
    assert (oot_df["transaction_date"] <= "2026-12-31").all()


def test_full_pipeline_audit():
    """Execute the full 14-point audit function."""
    run_all_checks()
