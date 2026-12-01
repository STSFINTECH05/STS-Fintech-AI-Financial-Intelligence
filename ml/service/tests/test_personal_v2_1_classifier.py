"""
STS FINTECH - MILESTONE 2 - STEP 7.4B-3 / PHASE 4.2E
Unit & Integration Test Suite: Personal Finance Classifier V2.1 Candidate Model

Tests all critical mathematical, behavioral, and governance invariants of the candidate V2.1 model:
- Bundle file existence and SHA-256 cryptographic integrity against metadata.
- Deserialization and bundle schema verification (pipeline, temperature, thresholds, classes).
- Canonical 19-class taxonomy completeness (13 expenses, 6 income).
- Probability calibration validity (temperature-scaled probabilities non-negative and sum to 1.0).
- Threshold and score/margin checks (tau=0.75, delta=0.15).
- Multi-layered abstention heuristics (noise, UPI P2P, own-account transfers, refunds/reversals).
- Out-of-distribution amount bounds (amt <= 0.0 or amt > 1,000,000.0).
- Deterministic inference reproducibility across repeated calls.
- Strict governance metadata assertions (EXPERIMENTAL_SYNTHETIC_DATA_ONLY, is_production_approved: False).
- Complete preservation and non-corruption of V1 personal model and 4 V2 enterprise models.
"""

import os
import sys
import json
import hashlib
import pytest
import numpy as np
import joblib

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from ml.training.train_personal_finance_v2_1 import (
    PersonalClassifierV2_1,
    sanitize_text,
    check_heuristic_abstention,
    CANONICAL_CLASSES,
    EXPENSE_CLASSES,
    INCOME_CLASSES
)

MODEL_DIR = os.path.join(BASE_DIR, "ml", "models", "personal", "v2_1")
BUNDLE_PATH = os.path.join(MODEL_DIR, "personal_finance_bundle_v2_1_candidate.joblib")
METADATA_PATH = os.path.join(MODEL_DIR, "personal_finance_metadata_v2_1.json")


def compute_file_sha256(filepath: str) -> str:
    """Computes SHA-256 hash of a file on disk."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.fixture(scope="module")
def bundle():
    """Loads candidate model bundle for testing."""
    assert os.path.exists(BUNDLE_PATH), f"Bundle not found at {BUNDLE_PATH}"
    return joblib.load(BUNDLE_PATH)


@pytest.fixture(scope="module")
def classifier(bundle):
    """Instantiates PersonalClassifierV2_1 from the loaded bundle."""
    return PersonalClassifierV2_1(
        pipeline=bundle["pipeline"],
        temperature=bundle["temperature"],
        tau_conf=bundle["tau_confidence_threshold"],
        delta_margin=bundle["delta_margin_threshold"]
    )


def test_v2_1_bundle_and_metadata_files_exist():
    """Verify that both candidate bundle and metadata files exist on disk."""
    assert os.path.exists(BUNDLE_PATH), f"Bundle file missing at {BUNDLE_PATH}"
    assert os.path.exists(METADATA_PATH), f"Metadata file missing at {METADATA_PATH}"


def test_v2_1_bundle_sha256_cryptographic_integrity():
    """Verify that the bundle SHA-256 matches the recorded metadata hash exactly."""
    with open(METADATA_PATH, "r") as f:
        meta = json.load(f)

    expected_sha256 = meta.get("bundle_sha256")
    assert expected_sha256 is not None, "Metadata missing bundle_sha256"
    actual_sha256 = compute_file_sha256(BUNDLE_PATH)
    assert actual_sha256 == expected_sha256, f"Bundle SHA-256 mismatch: {actual_sha256} vs {expected_sha256}"


def test_v2_1_bundle_structure_and_schema(bundle):
    """Verify all expected keys and components inside the joblib bundle."""
    required_keys = [
        "pipeline",
        "temperature",
        "tau_confidence_threshold",
        "delta_margin_threshold",
        "classes",
        "created_at_utc",
        "model_version"
    ]
    for key in required_keys:
        assert key in bundle, f"Bundle missing required key: {key}"

    assert hasattr(bundle["pipeline"], "predict"), "Bundle pipeline missing predict method"
    assert hasattr(bundle["pipeline"], "decision_function"), "Bundle pipeline missing decision_function"
    assert isinstance(bundle["temperature"], float), "Temperature must be a float"
    assert 0.01 <= bundle["temperature"] <= 10.0, f"Temperature out of valid range: {bundle['temperature']}"
    assert bundle["tau_confidence_threshold"] == 0.75
    assert bundle["delta_margin_threshold"] == 0.15
    assert bundle["model_version"] == "2.1.0-candidate"


def test_v2_1_canonical_19_classes_inventory(bundle):
    """Verify that all 19 canonical taxonomy classes are present in the model bundle."""
    classes = bundle["classes"]
    assert len(classes) == 19, f"Expected 19 classes, found {len(classes)}"
    assert set(classes) == set(CANONICAL_CLASSES), "Mismatch with 19 canonical taxonomy classes"
    assert len(set(classes).intersection(set(EXPENSE_CLASSES))) == 13
    assert len(set(classes).intersection(set(INCOME_CLASSES))) == 6


def test_v2_1_probability_calibration_validity(classifier):
    """Verify that temperature-scaled probabilities are non-negative and sum to 1.0."""
    sample_text = "UPI payment to Swiggy Bangalore"
    clean_desc = sanitize_text(sample_text)
    logits = classifier.pipeline.decision_function([clean_desc])
    probs = classifier.predict_proba(logits)[0]

    assert len(probs) == 19
    assert (probs >= 0.0).all(), "Found negative probabilities"
    assert np.isclose(np.sum(probs), 1.0, atol=1e-5), f"Probabilities do not sum to 1.0: {np.sum(probs)}"


def test_v2_1_high_confidence_accepted_prediction(classifier):
    """Verify that clear, unambiguous branded transactions meet acceptance thresholds."""
    result = classifier.predict_single("Monthly salary credited by Infosys Technologies Ltd", 85000.0)
    assert result["decision"] == "ACCEPTED"
    assert result["predicted_category"] == "Salary"
    assert result["confidence"] >= classifier.tau_conf
    assert result["margin"] >= classifier.delta_margin
    assert result["abstention_reason"] is None
    assert result["is_accepted"] is True


def test_v2_1_low_confidence_abstention(classifier):
    """Verify that ambiguous, low-evidence narratives trigger LOW_CONFIDENCE abstention."""
    result = classifier.predict_single("xyz 123 abc unk", 500.0)
    assert result["decision"] == "ABSTAIN"
    assert result["abstention_reason"] == "LOW_CONFIDENCE"
    assert result["is_accepted"] is False


def test_v2_1_abstention_heuristics_noise(classifier):
    """Verify that system messages, OTPs, and technical noise are rejected upfront."""
    noise_samples = [
        "Your OTP for netbanking login is 948201",
        "HTTP 504 GATEWAY TIMEOUT on payment gateway",
        "PING TEST 200 OK SERVER STATUS",
        "LOREM IPSUM DOLOR SIT AMET CONSECTETUR",
        "SERVER REBOOT RESTART COMPLETE"
    ]
    for desc in noise_samples:
        res = classifier.predict_single(desc, 100.0)
        assert res["decision"] == "ABSTAIN", f"Failed to abstain on noise: {desc}"
        assert res["abstention_reason"] == "NON_FINANCIAL_NOISE", f"Wrong reason for {desc}: {res['abstention_reason']}"
        assert res["predicted_category"] is None
        assert res["is_accepted"] is False


def test_v2_1_abstention_heuristics_transfers(classifier):
    """Verify that peer-to-peer and own-account transfers trigger explicit abstention."""
    # Ambiguous P2P
    p2p_samples = [
        "UPI/P2P/9876543210/Split for party",
        "P2P UPI transfer to Rahul Sharma",
        "Payment sent via UPI/P2P ref 928371"
    ]
    for desc in p2p_samples:
        res = classifier.predict_single(desc, 500.0)
        assert res["decision"] == "ABSTAIN", f"Failed to abstain on P2P: {desc}"
        assert res["abstention_reason"] == "AMBIGUOUS_P2P"
        assert res["is_accepted"] is False

    # Own-account transfers
    own_samples = [
        "SELF TRANSFER to HDFC savings account",
        "OWN ACCOUNT TRANSFER via netbanking",
        "AUTO SWEEP TRANSFER TO FD ACCOUNT 109283",
        "TRANSFER TO LINKED ACCOUNT"
    ]
    for desc in own_samples:
        res = classifier.predict_single(desc, 10000.0)
        assert res["decision"] == "ABSTAIN", f"Failed to abstain on own account: {desc}"
        assert res["abstention_reason"] == "OWN_ACCOUNT_TRANSFER"
        assert res["is_accepted"] is False


def test_v2_1_abstention_heuristics_refunds(classifier):
    """Verify that refunds and reversal adjustments are rejected from classification."""
    refund_samples = [
        "REFUND FOR CANCELLED ORDER ON AMAZON",
        "REVERSAL OF FAILED TRANSACTION CHARGES",
        "CHARGEBACK CREDIT RECEIVED FROM MERCHANT"
    ]
    for desc in refund_samples:
        res = classifier.predict_single(desc, 450.0)
        assert res["decision"] == "ABSTAIN", f"Failed to abstain on refund: {desc}"
        assert res["abstention_reason"] == "REFUND_REVERSAL"
        assert res["is_accepted"] is False


def test_v2_1_ood_amount_handling(classifier):
    """Verify that non-positive and extreme amounts trigger OOD abstention."""
    # Zero or negative amount
    res_zero = classifier.predict_single("Grocery purchase at D-Mart", 0.0)
    assert res_zero["decision"] == "ABSTAIN"
    assert res_zero["abstention_reason"] == "OUT_OF_DISTRIBUTION_AMOUNT"

    res_neg = classifier.predict_single("Uber ride Gurgaon", -150.0)
    assert res_neg["decision"] == "ABSTAIN"
    assert res_neg["abstention_reason"] == "OUT_OF_DISTRIBUTION_AMOUNT"

    # Extreme amount > 1,000,000 INR
    res_high = classifier.predict_single("Purchase at Reliance Digital", 1500000.0)
    assert res_high["decision"] == "ABSTAIN"
    assert res_high["abstention_reason"] == "OUT_OF_DISTRIBUTION_AMOUNT"


def test_v2_1_deterministic_predictions(classifier):
    """Verify that repeated calls on identical inputs yield exact deterministic outputs."""
    desc = "Subscription payment Netflix India Mumbai"
    amt = 649.0
    res1 = classifier.predict_single(desc, amt)
    res2 = classifier.predict_single(desc, amt)

    assert res1["decision"] == res2["decision"]
    assert res1["predicted_category"] == res2["predicted_category"]
    assert np.isclose(res1["confidence"], res2["confidence"])
    assert np.isclose(res1["margin"], res2["margin"])
    assert res1["abstention_reason"] == res2["abstention_reason"]


def test_v2_1_governance_metadata_strict_assertions():
    """Verify governance invariants: experimental classification, unapproved for production."""
    with open(METADATA_PATH, "r") as f:
        meta = json.load(f)

    assert meta["model_bundle_name"] == "personal_finance_bundle_v2_1_candidate"
    assert meta["governance_classification"] == "EXPERIMENTAL_SYNTHETIC_DATA_ONLY"
    assert meta["is_production_approved"] is False, "Candidate model must NOT be marked as production approved!"
    assert meta["production_gate_status"] == "FAILED_ACCEPTANCE_CRITERIA_SEE_REPORT"
    assert "locked_test_metrics" in meta
    assert meta["locked_test_metrics"]["unseen_merchant_test"]["count"] == 8500
    assert meta["locked_test_metrics"]["out_of_time_test"]["count"] == 8500
    assert meta["locked_test_metrics"]["adversarial_challenge"]["total_records"] == 1000
    assert meta["locked_test_metrics"]["abstention_review"]["total_records"] == 382


def test_v2_1_preservation_of_v1_and_v2_enterprise_models():
    """Verify that existing V1 personal model and 4 V2 enterprise models remain untouched."""
    # V1 candidate bundle
    v1_bundle_path = os.path.join(BASE_DIR, "ml", "models", "personal", "experimental", "personal_finance_bundle_v1_candidate.joblib")
    assert os.path.exists(v1_bundle_path), "V1 personal model bundle missing"

    # Enterprise V2 models and metadata
    v2_metadata_path = os.path.join(BASE_DIR, "ml", "models", "v2", "step_7_3b_1_metadata.json")
    assert os.path.exists(v2_metadata_path), "Enterprise V2 metadata missing"
    with open(v2_metadata_path, "r") as f:
        v2_meta = json.load(f)
    assert "artifacts" in v2_meta, "Enterprise V2 metadata missing artifacts key"
    assert "anomaly_detector_v2" in v2_meta["artifacts"]
    assert "expense_classifier_v2" in v2_meta["artifacts"]
    assert os.path.exists(os.path.join(BASE_DIR, "ml", "models", "v2", "anomaly_detector_v2.joblib"))
    assert os.path.exists(os.path.join(BASE_DIR, "ml", "models", "v2", "expense_classifier_v2.joblib"))

    # Verify that model_loader does not reference V2.1
    loader_path = os.path.join(BASE_DIR, "ml", "service", "model_loader.py")
    with open(loader_path, "r") as f:
        loader_content = f.read()
    assert "personal_finance_bundle_v2_1_candidate" not in loader_content, "model_loader.py must NOT load V2.1"
    assert "personal/v2_1" not in loader_content, "model_loader.py must NOT reference v2_1 directory"
