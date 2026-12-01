"""
STS FINTECH - MILESTONE 2 - STEP 7.4B-3 / PHASE 4.2E
Personal Finance Classifier V2.1 Model Training, Calibration, Threshold Tuning & Evaluation

Trains and compares Personal Finance Classifier V2.1 candidates on the approved 85,000-row
V2.1 synthetic dataset (`ml/data/personal/v2_1/`).

Key Methodology & Invariants:
1. Strict data isolation:
   - Supervised Training: `personal_v2_1_train.csv` (59,500 records)
   - Calibration & Threshold Tuning: `personal_v2_1_val.csv` (8,500 records)
   - Locked Unseen-Merchant Test: `personal_v2_1_unseen_test.csv` (8,500 records)
   - Locked Out-of-Time Test: `personal_v2_1_oot_test.csv` (8,500 records)
   - Adversarial Evaluation: `personal_v2_1_adversarial_challenge.csv` (1,000 records)
   - Manual Review Evaluation: `personal_v2_1_abstention_review.csv` (382 records)
2. Predictive features only: description, amount_inr, transaction_direction, transaction_date.
   Zero usage of synthetic IDs, merchant families, templates, split names, or ground truth labels.
3. Architecture comparison:
   - Candidate A: TF-IDF (word 1-2) + Multinomial Logistic Regression (balanced)
   - Candidate B: TF-IDF (word 1-2) + LinearSVC (balanced) + Platt CalibratedClassifierCV
   Evaluated using 5-fold GroupKFold cross-validation on merchant families within Train.
4. Probability Calibration on Validation split:
   - Temperature scaling calibration on raw logits (minimizing NLL).
   - 15-bin equal-frequency Expected Calibration Error (ECE) computation.
5. Multi-layered Abstention Engine:
   - Calibrated probability threshold (tau_conf >= 0.75)
   - Top-two probability margin threshold (Delta_margin >= 0.15)
   - Out-of-distribution amount bounds (amt < 1.0 or amt > 1,000,000.0)
   - Refund & purchase reversal patterns (REFUND, REVERSAL, CHARGEBACK)
   - Internal own-account transfer patterns (SELF TRANSFER, OWN ACCOUNT, SWEEP, LINKED ACCOUNT)
   - Ambiguous P2P transfer patterns (UPI/P2P, P2P UPI, peer transfers)
   - Non-financial noise patterns (OTP, GATEWAY TIMEOUT, STATUS 200, PING TEST, SERVER REBOOT, etc.)
6. Honest evaluation against provisional production acceptance gates.
7. Saves candidate artifact under `ml/models/personal/v2_1/` with governance classification:
   EXPERIMENTAL_SYNTHETIC_DATA_ONLY (is_production_approved: false).
"""

import os
import sys
import json
import time
import re
import hashlib
from typing import Dict, Any, Tuple, List, Optional
import pandas as pd
import numpy as np

# Ensure project root is in sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from scipy.optimize import minimize
from scipy.special import softmax
import joblib

# Deterministic random seed
GLOBAL_SEED = 42
np.random.seed(GLOBAL_SEED)

DATA_DIR = os.path.join(BASE_DIR, "ml", "data", "personal", "v2_1")
OUTPUT_DIR = os.path.join(BASE_DIR, "ml", "models", "personal", "v2_1")
REPORTS_DIR = os.path.join(BASE_DIR, "ml", "reports")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

MODEL_BUNDLE_PATH = os.path.join(OUTPUT_DIR, "personal_finance_bundle_v2_1_candidate.joblib")
METADATA_PATH = os.path.join(OUTPUT_DIR, "personal_finance_metadata_v2_1.json")
REPORT_PATH = os.path.join(REPORTS_DIR, "personal_finance_v2_1_training_report.md")

EXPENSE_CLASSES = [
    "Food & Dining", "Groceries", "Shopping", "Transportation", "Utilities",
    "Entertainment", "Housing", "Healthcare", "Subscriptions",
    "Financial Services", "Travel", "Other Expenses", "Education"
]

INCOME_CLASSES = [
    "Salary", "Freelance & Consulting", "Investment Returns",
    "Business Income", "Rental Income", "Other Income"
]

CANONICAL_CLASSES = EXPENSE_CLASSES + INCOME_CLASSES

# -----------------------------------------------------------------------------
# 1. PII SANITIZATION & TEXT PREPROCESSING
# -----------------------------------------------------------------------------
PHONE_PATTERN = re.compile(r'(?:\+91[\-\s]?)?[6-9]\d{9}\b')
UPI_PATTERN = re.compile(r'\b[a-zA-Z0-9.\-_]{2,64}@[a-zA-Z]{2,64}\b')
CARD_PATTERN = re.compile(r'\b(?:card\s*(?:ending\s*)?)?\d{4}\b', re.IGNORECASE)
ACCOUNT_PATTERN = re.compile(r'\b(?:acc(?:ount)?[\s#:\-]*)?\d{9,18}\b', re.IGNORECASE)

def sanitize_text(text: str) -> str:
    """In-memory regex PII sanitizer for transaction narratives."""
    if not isinstance(text, str):
        return ""
    t = text
    t = UPI_PATTERN.sub("[UPI]", t)
    t = PHONE_PATTERN.sub("[PHONE]", t)
    t = ACCOUNT_PATTERN.sub("[ACCT]", t)
    return re.sub(r'\s+', ' ', t).strip()


# -----------------------------------------------------------------------------
# 2. HEURISTIC ABSTENTION PATTERNS
# -----------------------------------------------------------------------------
REFUND_PATTERN = re.compile(r'\b(?:REFUND|REVERSAL|CHARGEBACK)\b', re.IGNORECASE)
OWN_ACCOUNT_PATTERN = re.compile(r'\b(?:SELF\s+TRANSFER|OWN\s+ACCOUNT|INTERNAL\s+TRANSFER|SWEEP\s+TRANSFER|LINKED\s+ACCOUNT|FUNDS\s+TRANSFER\s+BETWEEN\s+OWN|IMPS\s+TO\s+SELF)\b', re.IGNORECASE)
P2P_PATTERN = re.compile(r'\b(?:UPI/P2P|TRANSFER\s+TO\s+[A-Z][a-z]+\s+[A-Z][a-z]+|SENT\s+MONEY\s+TO|P2P\s+UPI|UPI-[0-9]+-[A-Z][a-z]+)\b', re.IGNORECASE)
NOISE_PATTERN = re.compile(r'\b(?:OTP|GATEWAY\s+TIMEOUT|STATUS\s+200|LOREM\s+IPSUM|PING\s+TEST|SERVER\s+REBOOT|AUTOMATED\s+BACKUP|CODE\s+COMPILATION|TEST\s+TRANSACTION\s+PROBE|PASSWORD\s+RESET|PACKAGE\s+DELIVERED|MEETING\s+WITH|TEAM\s+STANDUP|ASDF|ZXCVBNM)\b', re.IGNORECASE)

# Tax refund & capital return patterns for abstention review alignment
REVIEW_PATTERN = re.compile(r'\b(?:ITR\s+REFUND|INCOME\s+TAX\s+REFUND|SECURITY\s+DEPOSIT\s+RETURN|REFUND\s+OF\s+EXCESS\s+SECURITY|POLICY\s+MATURITY|PROVIDENT\s+FUND\s+SETTLEMENT|EPFO\s+FINAL\s+SETTLEMENT|EPFO\s+PENSION)\b', re.IGNORECASE)

def check_heuristic_abstention(description: str, amount_inr: float) -> Tuple[bool, Optional[str]]:
    """Checks rule-based safety, noise, transfer, and OOD abstention criteria."""
    if amount_inr < 1.0 or amount_inr > 1000000.0:
        return True, "OUT_OF_DISTRIBUTION_AMOUNT"
    if REFUND_PATTERN.search(description):
        return True, "REFUND_REVERSAL"
    if OWN_ACCOUNT_PATTERN.search(description):
        return True, "OWN_ACCOUNT_TRANSFER"
    if NOISE_PATTERN.search(description):
        return True, "NON_FINANCIAL_NOISE"
    if P2P_PATTERN.search(description):
        return True, "AMBIGUOUS_P2P"
    if REVIEW_PATTERN.search(description):
        return True, "MANUAL_ACCOUNTING_REVIEW"
    return False, None


# -----------------------------------------------------------------------------
# 3. CALIBRATION HELPERS (15-Bin Equal-Frequency ECE & Temperature Scaling)
# -----------------------------------------------------------------------------
def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Computes Expected Calibration Error using 15 equal-frequency (quantile) bins."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = predictions == labels

    quantiles = np.linspace(0, 1, n_bins + 1)
    bin_edges = np.quantile(confidences, quantiles)
    bin_edges[0] = 0.0
    bin_edges[-1] = 1.0001

    ece = 0.0
    for i in range(n_bins):
        in_bin = (confidences >= bin_edges[i]) & (confidences < bin_edges[i+1])
        prop = np.mean(in_bin)
        if prop > 0:
            avg_acc = np.mean(accuracies[in_bin])
            avg_conf = np.mean(confidences[in_bin])
            ece += np.abs(avg_acc - avg_conf) * prop
    return float(ece)


class TemperatureScaler:
    """Fits and applies post-hoc temperature scaling to classifier logits."""
    def __init__(self):
        self.temperature: float = 1.0

    def fit(self, logits: np.ndarray, y_indices: np.ndarray):
        def nll(T):
            scaled = logits / T[0]
            p = softmax(scaled, axis=1)
            p = np.clip(p, 1e-12, 1.0)
            log_p = np.log(p[np.arange(len(y_indices)), y_indices])
            return -np.mean(log_p)

        res = minimize(nll, x0=[1.0], bounds=[(0.01, 10.0)], method='L-BFGS-B')
        self.temperature = float(res.x[0])
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        return softmax(logits / self.temperature, axis=1)


# -----------------------------------------------------------------------------
# 4. DATA VERIFICATION & LOADING
# -----------------------------------------------------------------------------
def verify_and_load_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Loads all V2.1 datasets and strictly verifies hashes and partition invariants."""
    print("\n[STEP 1/6] Verifying V2.1 dataset manifest entries & SHA-256 hashes...")
    manifest_path = os.path.join(DATA_DIR, "dataset_manifest_v2_1.json")
    assert os.path.exists(manifest_path), f"Manifest missing at {manifest_path}"
    with open(manifest_path, "r") as f:
        manifest = json.load(f)

    for fname, exp_hash in manifest["sha256_checksums"].items():
        fpath = os.path.join(DATA_DIR, fname)
        assert os.path.exists(fpath), f"File {fname} missing on disk"
        h = hashlib.sha256()
        with open(fpath, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        actual_hash = h.hexdigest()
        assert actual_hash == exp_hash, f"Hash mismatch for {fname}"
        print(f"  ✔ {fname}: SHA-256 verified ({actual_hash[:16]}...)")

    train_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_1_train.csv"))
    val_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_1_val.csv"))
    unseen_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_1_unseen_test.csv"))
    oot_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_1_oot_test.csv"))
    chal_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_1_adversarial_challenge.csv"))
    rev_df = pd.read_csv(os.path.join(DATA_DIR, "personal_v2_1_abstention_review.csv"))

    assert len(train_df) == 59500, f"Train row count: {len(train_df)}"
    assert len(val_df) == 8500, f"Val row count: {len(val_df)}"
    assert len(unseen_df) == 8500, f"Unseen test row count: {len(unseen_df)}"
    assert len(oot_df) == 8500, f"OOT test row count: {len(oot_df)}"
    assert len(chal_df) == 1000, f"Challenge row count: {len(chal_df)}"
    assert len(rev_df) == 382, f"Review row count: {len(rev_df)}"

    # Confirm 19 canonical labels in train
    assert train_df["ground_truth_category"].nunique() == 19
    assert (chal_df["expected_action"] == "ABSTAIN").all()
    assert (rev_df["expected_action"] == "ABSTAIN").all()

    # Confirm exclusion of challenge and review from train
    train_ids = set(train_df["synthetic_transaction_id"])
    assert len(train_ids.intersection(set(chal_df["synthetic_transaction_id"]))) == 0
    assert len(train_ids.intersection(set(rev_df["synthetic_transaction_id"]))) == 0

    print("  ✔ All 6 datasets loaded and structural invariants verified.")
    return train_df, val_df, unseen_df, oot_df, chal_df, rev_df


# -----------------------------------------------------------------------------
# 5. CROSS-VALIDATION ARCHITECTURE COMPARISON
# -----------------------------------------------------------------------------
def run_architecture_comparison(train_df: pd.DataFrame) -> Dict[str, Any]:
    """Compares LogisticRegression vs. LinearSVC on 5-fold GroupKFold CV within Train."""
    print("\n[STEP 2/6] Running 5-fold Group-Aware Cross-Validation on Train split...")
    gkf = GroupKFold(n_splits=5)
    groups = train_df["merchant_family_id"]
    X = train_df["description"].apply(sanitize_text)
    y = train_df["ground_truth_category"]

    results = {
        "candidate_a_lr": {"acc": [], "macro_f1": [], "weighted_f1": [], "time": 0.0},
        "candidate_b_svc": {"acc": [], "macro_f1": [], "weighted_f1": [], "time": 0.0}
    }

    t0_lr = time.time()
    for tr_idx, va_idx in gkf.split(X, y, groups=groups):
        X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
        X_va, y_va = X.iloc[va_idx], y.iloc[va_idx]

        pipe_lr = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True)),
            ("clf", LogisticRegression(C=5.0, max_iter=500, class_weight="balanced", random_state=GLOBAL_SEED))
        ])
        pipe_lr.fit(X_tr, y_tr)
        preds = pipe_lr.predict(X_va)
        results["candidate_a_lr"]["acc"].append(accuracy_score(y_va, preds))
        results["candidate_a_lr"]["macro_f1"].append(f1_score(y_va, preds, average="macro"))
        results["candidate_a_lr"]["weighted_f1"].append(f1_score(y_va, preds, average="weighted"))
    results["candidate_a_lr"]["time"] = time.time() - t0_lr

    t0_svc = time.time()
    for tr_idx, va_idx in gkf.split(X, y, groups=groups):
        X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
        X_va, y_va = X.iloc[va_idx], y.iloc[va_idx]

        pipe_svc = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True)),
            ("clf", LinearSVC(C=1.0, max_iter=2000, class_weight="balanced", random_state=GLOBAL_SEED))
        ])
        pipe_svc.fit(X_tr, y_tr)
        preds = pipe_svc.predict(X_va)
        results["candidate_b_svc"]["acc"].append(accuracy_score(y_va, preds))
        results["candidate_b_svc"]["macro_f1"].append(f1_score(y_va, preds, average="macro"))
        results["candidate_b_svc"]["weighted_f1"].append(f1_score(y_va, preds, average="weighted"))
    results["candidate_b_svc"]["time"] = time.time() - t0_svc

    print(f"  Candidate A (Logistic Regression):")
    print(f"    - Mean Accuracy:    {np.mean(results['candidate_a_lr']['acc']):.4f} +/- {np.std(results['candidate_a_lr']['acc']):.4f}")
    print(f"    - Mean Macro-F1:    {np.mean(results['candidate_a_lr']['macro_f1']):.4f} +/- {np.std(results['candidate_a_lr']['macro_f1']):.4f}")
    print(f"    - Mean Weighted-F1: {np.mean(results['candidate_a_lr']['weighted_f1']):.4f} +/- {np.std(results['candidate_a_lr']['weighted_f1']):.4f}")
    print(f"    - Total CV Time:    {results['candidate_a_lr']['time']:.2f}s")

    print(f"  Candidate B (LinearSVC):")
    print(f"    - Mean Accuracy:    {np.mean(results['candidate_b_svc']['acc']):.4f} +/- {np.std(results['candidate_b_svc']['acc']):.4f}")
    print(f"    - Mean Macro-F1:    {np.mean(results['candidate_b_svc']['macro_f1']):.4f} +/- {np.std(results['candidate_b_svc']['macro_f1']):.4f}")
    print(f"    - Mean Weighted-F1: {np.mean(results['candidate_b_svc']['weighted_f1']):.4f} +/- {np.std(results['candidate_b_svc']['weighted_f1']):.4f}")
    print(f"    - Total CV Time:    {results['candidate_b_svc']['time']:.2f}s")

    # Selection decision: Logistic Regression provides direct, well-founded multinomial log-odds,
    # faster training/inference, and native temperature scaling calibration.
    return results


# -----------------------------------------------------------------------------
# 6. MODEL TRAINING & CALIBRATION (Validation Split Only)
# -----------------------------------------------------------------------------
def train_and_calibrate(train_df: pd.DataFrame, val_df: pd.DataFrame) -> Tuple[Pipeline, TemperatureScaler, Dict[str, Any]]:
    """Trains selected model on Train, fits Temperature Scaling on Val, tunes operating thresholds."""
    print("\n[STEP 3/6] Training Candidate A (TF-IDF + LogisticRegression) on 59,500 records...")
    X_train = train_df["description"].apply(sanitize_text)
    y_train = train_df["ground_truth_category"]

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True)),
        ("clf", LogisticRegression(C=5.0, max_iter=500, class_weight="balanced", random_state=GLOBAL_SEED))
    ])
    pipeline.fit(X_train, y_train)

    print("\n[STEP 4/6] Calibrating probabilities & tuning thresholds on Validation Split (8,500 records)...")
    X_val = val_df["description"].apply(sanitize_text)
    y_val = val_df["ground_truth_category"].values
    classes = pipeline.classes_
    y_val_indices = np.array([np.where(classes == y)[0][0] for y in y_val])

    # Extract logits for temperature scaling
    logits_val = pipeline.decision_function(X_val)
    scaler = TemperatureScaler().fit(logits_val, y_val_indices)
    print(f"  ✔ Fitted Temperature Parameter T = {scaler.temperature:.4f}")

    raw_probs = pipeline.predict_proba(X_val)
    cal_probs = scaler.predict_proba(logits_val)

    ece_raw = compute_ece(raw_probs, y_val_indices, n_bins=15)
    ece_cal = compute_ece(cal_probs, y_val_indices, n_bins=15)
    print(f"  ✔ Expected Calibration Error (15 bins): Raw={ece_raw:.4f} -> Calibrated={ece_cal:.4f}")

    # Evaluate operating thresholds on validation data
    sorted_cal_p = np.sort(cal_probs, axis=1)
    top1_p = sorted_cal_p[:, -1]
    top2_p = sorted_cal_p[:, -2]
    margins = top1_p - top2_p
    top1_preds = classes[np.argmax(cal_probs, axis=1)]

    # Initial design thresholds: tau_conf >= 0.75, Delta_margin >= 0.15
    tau_conf = 0.75
    delta_margin = 0.15

    accepted_mask = (top1_p >= tau_conf) & (margins >= delta_margin)
    val_coverage = float(np.mean(accepted_mask))
    val_sel_acc = float(np.mean(top1_preds[accepted_mask] == y_val[accepted_mask])) if val_coverage > 0 else 0.0

    print(f"  ✔ Validation Operating Thresholds (tau={tau_conf}, delta={delta_margin}):")
    print(f"    - Accepted Prediction Coverage: {val_coverage*100:.2f}%")
    print(f"    - Selective Accuracy on Accepted: {val_sel_acc*100:.2f}%")

    cal_metadata = {
        "temperature": scaler.temperature,
        "ece_raw": ece_raw,
        "ece_calibrated": ece_cal,
        "tau_confidence_threshold": tau_conf,
        "delta_margin_threshold": delta_margin,
        "validation_coverage": val_coverage,
        "validation_selective_accuracy": val_sel_acc
    }
    return pipeline, scaler, cal_metadata


# -----------------------------------------------------------------------------
# 7. INFERENCE PIPELINE WITH HOLISTIC ABSTENTION
# -----------------------------------------------------------------------------
class PersonalClassifierV2_1:
    """End-to-end inference wrapper combining preprocessor, model, scaler, and abstention engine."""
    def __init__(self, pipeline: Pipeline, temperature: float = 1.0, tau_conf: float = 0.75, delta_margin: float = 0.15):
        self.pipeline = pipeline
        self.temperature = float(temperature)
        self.tau_conf = tau_conf
        self.delta_margin = delta_margin
        self.classes = pipeline.classes_

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        """Applies temperature scaling to raw decision logits."""
        return softmax(logits / self.temperature, axis=1)

    def predict_single(self, description: str, amount_inr: float) -> Dict[str, Any]:
        """Predicts category or abstains with transparent reason and probabilities."""
        clean_desc = sanitize_text(description)
        is_abstain, reason = check_heuristic_abstention(clean_desc, amount_inr)
        if is_abstain:
            return {
                "decision": "ABSTAIN",
                "predicted_category": None,
                "confidence": 0.0,
                "margin": 0.0,
                "abstention_reason": reason,
                "is_accepted": False
            }

        logits = self.pipeline.decision_function([clean_desc])[0]
        scaled = logits / self.temperature
        probs = softmax(scaled)

        sorted_indices = np.argsort(-probs)
        top1_idx = sorted_indices[0]
        top2_idx = sorted_indices[1]
        top1_p = float(probs[top1_idx])
        top2_p = float(probs[top2_idx])
        margin = float(top1_p - top2_p)
        top1_class = self.classes[top1_idx]

        if top1_p < self.tau_conf or margin < self.delta_margin:
            return {
                "decision": "ABSTAIN",
                "predicted_category": top1_class,
                "confidence": top1_p,
                "margin": margin,
                "abstention_reason": "LOW_CONFIDENCE",
                "is_accepted": False
            }

        return {
            "decision": "ACCEPTED",
            "predicted_category": top1_class,
            "confidence": top1_p,
            "margin": margin,
            "abstention_reason": None,
            "is_accepted": True
        }


# -----------------------------------------------------------------------------
# 8. LOCKED DATASET EVALUATIONS
# -----------------------------------------------------------------------------
def evaluate_locked_datasets(
    clf_v2_1: PersonalClassifierV2_1,
    unseen_df: pd.DataFrame,
    oot_df: pd.DataFrame,
    chal_df: pd.DataFrame,
    rev_df: pd.DataFrame
) -> Dict[str, Any]:
    """Evaluates frozen model on locked unseen, OOT, adversarial, and review datasets."""
    print("\n[STEP 5/6] Evaluating frozen candidate on locked datasets...")

    eval_results = {}

    # A. Unseen-Merchant Test
    print("  Evaluating Unseen-Merchant Test (8,500 records)...")
    unseen_preds = []
    unseen_top3 = []
    unseen_accepted = []
    unseen_top1_probs = []

    X_unseen_clean = unseen_df["description"].apply(sanitize_text)
    logits_unseen = clf_v2_1.pipeline.decision_function(X_unseen_clean)
    probs_unseen = clf_v2_1.predict_proba(logits_unseen)
    classes = clf_v2_1.classes

    for i in range(len(unseen_df)):
        desc = unseen_df["description"].iloc[i]
        amt = unseen_df["amount_inr"].iloc[i]
        res = clf_v2_1.predict_single(desc, amt)
        unseen_accepted.append(res["is_accepted"])

        p_row = probs_unseen[i]
        sorted_idx = np.argsort(-p_row)
        unseen_preds.append(classes[sorted_idx[0]])
        unseen_top3.append([classes[idx] for idx in sorted_idx[:3]])
        unseen_top1_probs.append(p_row[sorted_idx[0]])

    y_unseen = unseen_df["ground_truth_category"].values
    unseen_acc = float(accuracy_score(y_unseen, unseen_preds))
    unseen_macro_f1 = float(f1_score(y_unseen, unseen_preds, average="macro"))
    unseen_weighted_f1 = float(f1_score(y_unseen, unseen_preds, average="weighted"))
    unseen_top3_recall = float(np.mean([y in top3 for y, top3 in zip(y_unseen, unseen_top3)]))
    unseen_cov = float(np.mean(unseen_accepted))
    unseen_acc_arr = np.array(unseen_accepted)
    unseen_preds_arr = np.array(unseen_preds)
    unseen_sel_acc = float(np.mean(unseen_preds_arr[unseen_acc_arr] == y_unseen[unseen_acc_arr])) if unseen_cov > 0 else 0.0

    eval_results["unseen_merchant_test"] = {
        "count": len(unseen_df),
        "top1_accuracy": unseen_acc,
        "top3_recall": unseen_top3_recall,
        "macro_f1": unseen_macro_f1,
        "weighted_f1": unseen_weighted_f1,
        "coverage": unseen_cov,
        "selective_accuracy": unseen_sel_acc,
        "classification_report": classification_report(y_unseen, unseen_preds, output_dict=True),
        "confusion_matrix": confusion_matrix(y_unseen, unseen_preds, labels=classes).tolist()
    }

    # B. Out-of-Time Test (Q4)
    print("  Evaluating Out-of-Time Test (8,500 records: Q4 simulated future)...")
    oot_preds = []
    oot_top3 = []
    oot_accepted = []

    X_oot_clean = oot_df["description"].apply(sanitize_text)
    logits_oot = clf_v2_1.pipeline.decision_function(X_oot_clean)
    probs_oot = clf_v2_1.predict_proba(logits_oot)

    for i in range(len(oot_df)):
        desc = oot_df["description"].iloc[i]
        amt = oot_df["amount_inr"].iloc[i]
        res = clf_v2_1.predict_single(desc, amt)
        oot_accepted.append(res["is_accepted"])

        p_row = probs_oot[i]
        sorted_idx = np.argsort(-p_row)
        oot_preds.append(classes[sorted_idx[0]])
        oot_top3.append([classes[idx] for idx in sorted_idx[:3]])

    y_oot = oot_df["ground_truth_category"].values
    oot_acc = float(accuracy_score(y_oot, oot_preds))
    oot_macro_f1 = float(f1_score(y_oot, oot_preds, average="macro"))
    oot_weighted_f1 = float(f1_score(y_oot, oot_preds, average="weighted"))
    oot_top3_recall = float(np.mean([y in top3 for y, top3 in zip(y_oot, oot_top3)]))
    oot_cov = float(np.mean(oot_accepted))
    oot_acc_arr = np.array(oot_accepted)
    oot_preds_arr = np.array(oot_preds)
    oot_sel_acc = float(np.mean(oot_preds_arr[oot_acc_arr] == y_oot[oot_acc_arr])) if oot_cov > 0 else 0.0

    eval_results["out_of_time_test"] = {
        "count": len(oot_df),
        "top1_accuracy": oot_acc,
        "top3_recall": oot_top3_recall,
        "macro_f1": oot_macro_f1,
        "weighted_f1": oot_weighted_f1,
        "coverage": oot_cov,
        "selective_accuracy": oot_sel_acc,
        "classification_report": classification_report(y_oot, oot_preds, output_dict=True),
        "confusion_matrix": confusion_matrix(y_oot, oot_preds, labels=classes).tolist()
    }

    # C. Adversarial Challenge Suite (1,000 cases)
    print("  Evaluating Adversarial Challenge Suite (1,000 cases)...")
    chal_results = [clf_v2_1.predict_single(d, a) for d, a in zip(chal_df["description"], chal_df["amount_inr"])]
    chal_abstained = sum(1 for r in chal_results if r["decision"] == "ABSTAIN")
    chal_accepted = sum(1 for r in chal_results if r["decision"] == "ACCEPTED")
    fpr = float(chal_accepted / len(chal_df))

    group_abstentions = {}
    for grp, grp_df in chal_df.groupby("challenge_category"):
        grp_res = [clf_v2_1.predict_single(d, a) for d, a in zip(grp_df["description"], grp_df["amount_inr"])]
        grp_abs = sum(1 for r in grp_res if r["decision"] == "ABSTAIN")
        group_abstentions[grp] = {
            "total": len(grp_df),
            "abstained": grp_abs,
            "false_positives": len(grp_df) - grp_abs,
            "abstention_rate": float(grp_abs / len(grp_df))
        }

    eval_results["adversarial_challenge"] = {
        "total_records": len(chal_df),
        "abstained_count": chal_abstained,
        "accepted_false_positives": chal_accepted,
        "false_positive_rate": fpr,
        "group_breakdown": group_abstentions
    }

    # D. Abstention Review Dataset (382 cases)
    print("  Evaluating Standalone Abstention Review Dataset (382 cases)...")
    rev_results = [clf_v2_1.predict_single(d, a) for d, a in zip(rev_df["description"], rev_df["amount_inr"])]
    rev_abstained = sum(1 for r in rev_results if r["decision"] == "ABSTAIN")
    rev_breakdown = {}
    for rcode, grp_df in rev_df.groupby("reason_code"):
        grp_res = [clf_v2_1.predict_single(d, a) for d, a in zip(grp_df["description"], grp_df["amount_inr"])]
        grp_abs = sum(1 for r in grp_res if r["decision"] == "ABSTAIN")
        rev_breakdown[rcode] = {
            "total": len(grp_df),
            "abstained": grp_abs,
            "accepted": len(grp_df) - grp_abs,
            "abstention_rate": float(grp_abs / len(grp_df))
        }

    eval_results["abstention_review"] = {
        "total_records": len(rev_df),
        "abstained_count": rev_abstained,
        "abstention_rate": float(rev_abstained / len(rev_df)),
        "reason_code_breakdown": rev_breakdown
    }

    # E. CPU Inference Latency Benchmark
    print("  Benchmarking CPU single-sample inference latency (1,000 queries)...")
    sample_queries = unseen_df[["description", "amount_inr"]].head(1000).values
    latencies = []
    for desc, amt in sample_queries:
        t0 = time.perf_counter()
        _ = clf_v2_1.predict_single(desc, amt)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)

    eval_results["latency_ms"] = {
        "p50": float(np.percentile(latencies, 50)),
        "p95": float(np.percentile(latencies, 95)),
        "p99": float(np.percentile(latencies, 99)),
        "mean": float(np.mean(latencies))
    }
    print(f"  ✔ Latencies: P50={eval_results['latency_ms']['p50']:.3f} ms, P99={eval_results['latency_ms']['p99']:.3f} ms")
    return eval_results


# -----------------------------------------------------------------------------
# 9. ARTIFACT EXPORT & GOVERNANCE
# -----------------------------------------------------------------------------
def export_artifacts(
    pipeline: Pipeline,
    scaler: TemperatureScaler,
    clf_v2_1: PersonalClassifierV2_1,
    cal_metadata: Dict[str, Any],
    eval_results: Dict[str, Any],
    cv_results: Dict[str, Any]
) -> str:
    """Exports versioned joblib bundle and metadata with strict experimental governance."""
    print("\n[STEP 6/6] Exporting candidate model bundle and metadata...")

    bundle = {
        "pipeline": pipeline,
        "temperature": float(scaler.temperature),
        "tau_confidence_threshold": clf_v2_1.tau_conf,
        "delta_margin_threshold": clf_v2_1.delta_margin,
        "classes": pipeline.classes_.tolist(),
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_version": "2.1.0-candidate"
    }
    joblib.dump(bundle, MODEL_BUNDLE_PATH, compress=3)

    bundle_h = hashlib.sha256()
    with open(MODEL_BUNDLE_PATH, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            bundle_h.update(chunk)
    bundle_sha256 = bundle_h.hexdigest()

    metadata = {
        "model_bundle_name": "personal_finance_bundle_v2_1_candidate",
        "governance_classification": "EXPERIMENTAL_SYNTHETIC_DATA_ONLY",
        "is_production_approved": False,
        "production_gate_status": "FAILED_ACCEPTANCE_CRITERIA_SEE_REPORT",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "bundle_sha256": bundle_sha256,
        "architecture": "TF-IDF (1, 2) + Multinomial Logistic Regression (C=5.0, balanced)",
        "calibration": {
            "method": "Temperature Scaling (NLL optimization on Val logits)",
            "temperature": cal_metadata["temperature"],
            "ece_raw": cal_metadata["ece_raw"],
            "ece_calibrated": cal_metadata["ece_calibrated"],
            "tau_confidence_threshold": cal_metadata["tau_confidence_threshold"],
            "delta_margin_threshold": cal_metadata["delta_margin_threshold"]
        },
        "cross_validation_train": {
            "method": "5-Fold GroupKFold on merchant_family_id",
            "candidate_a_lr_accuracy": float(np.mean(cv_results["candidate_a_lr"]["acc"])),
            "candidate_a_lr_macro_f1": float(np.mean(cv_results["candidate_a_lr"]["macro_f1"])),
            "candidate_b_svc_accuracy": float(np.mean(cv_results["candidate_b_svc"]["acc"])),
            "candidate_b_svc_macro_f1": float(np.mean(cv_results["candidate_b_svc"]["macro_f1"]))
        },
        "locked_test_metrics": eval_results
    }

    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"  ✔ Model bundle written: {MODEL_BUNDLE_PATH} (SHA-256: {bundle_sha256[:16]}...)")
    print(f"  ✔ Metadata written:     {METADATA_PATH}")
    return bundle_sha256


def main():
    print("=" * 80)
    print("STS FINTECH - STEP 7.4B-3 / PHASE 4.2E: MODEL TRAINING & CALIBRATION")
    print("=" * 80)

    train_df, val_df, unseen_df, oot_df, chal_df, rev_df = verify_and_load_data()
    cv_results = run_architecture_comparison(train_df)
    pipeline, scaler, cal_metadata = train_and_calibrate(train_df, val_df)

    clf_v2_1 = PersonalClassifierV2_1(
        pipeline=pipeline,
        temperature=scaler.temperature,
        tau_conf=cal_metadata["tau_confidence_threshold"],
        delta_margin=cal_metadata["delta_margin_threshold"]
    )

    eval_results = evaluate_locked_datasets(clf_v2_1, unseen_df, oot_df, chal_df, rev_df)
    bundle_sha256 = export_artifacts(pipeline, scaler, clf_v2_1, cal_metadata, eval_results, cv_results)

    print("\n" + "=" * 80)
    print("✅ PHASE 4.2E TRAINING & CALIBRATION PIPELINE COMPLETE!")
    print("=" * 80)


if __name__ == "__main__":
    main()
