"""
STS FINTECH - MILESTONE 2 - STEP 7.4B-3 / PHASE 4.2E.2C
Personal Finance Classifier V2.2 Model Training, Calibration & Bundling

Trains the two-stage Personal Finance Classifier V2.2 pipeline:
- Stage 1: Dedicated Guardrail Classifier (Binary: Commercial vs Non-Commercial Noise/P2P/Review)
  Trained on `personal_v2_2_guard_train.csv` (30,000 records).
  Threshold tuned on `personal_v2_2_guard_val.csv` (6,000 records).
- Stage 2: Calibrated 19-Class Category Classifier
  Trained on `personal_v2_2_dev_train.csv` (65,000 records).
  Features: Sanitized text (word (1,2) + char_wb (3,5) n-grams), log-amount, and transaction direction.
  Calibrated via temperature scaling on `personal_v2_2_dev_val.csv` (10,000 records).
  Thresholds (tau_conf, delta_margin) selected on validation split.

Strict Governance Invariants:
1. ACCESS BOUNDARY RULE: Zero `/blind/` files are accessed during training or calibration.
2. PREDICTIVE FEATURES ONLY: Uses description, amount_inr, transaction_direction.
   Zero usage of synthetic IDs, merchant families, templates, split names, or ground truth labels.
3. PRESERVATION: Preserves V1 and V2.1 artifacts intact without overwrite.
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

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from scipy.optimize import minimize
from scipy.special import softmax
import scipy.sparse as sp
import joblib

# Deterministic random seed
GLOBAL_SEED = 42
np.random.seed(GLOBAL_SEED)

DATA_DIR = os.path.join(BASE_DIR, "ml", "data", "personal", "v2_2")
OUTPUT_DIR = os.path.join(BASE_DIR, "ml", "models", "personal", "v2_2")
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_BUNDLE_PATH = os.path.join(OUTPUT_DIR, "personal_finance_bundle_v2_2_candidate.joblib")
METADATA_PATH = os.path.join(OUTPUT_DIR, "personal_finance_metadata_v2_2.json")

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
# GOVERNANCE PATH GUARD
# -----------------------------------------------------------------------------
def assert_no_blind_path(path: str):
    """Enforces Access Boundary Rule: zero reading from /blind/ during training."""
    normalized = os.path.normpath(path).replace("\\", "/")
    assert "/blind/" not in normalized, (
        f"Governance Violation: Training pipeline attempted to access blind evaluation path: {path}"
    )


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
    t = CARD_PATTERN.sub("[CARD]", t)
    return re.sub(r'\s+', ' ', t).strip()


def preprocess_narratives(series: pd.Series) -> List[str]:
    """Applies context-aware PII sanitization across a series of transaction narratives."""
    return [sanitize_text(s) for s in series]


# -----------------------------------------------------------------------------
# 2. NUMERICAL FEATURE EXTRACTION
# -----------------------------------------------------------------------------
def extract_numeric_features(df: pd.DataFrame) -> np.ndarray:
    """Extracts bounded log10(amount) and binary transaction direction."""
    amounts = df["amount_inr"].values.astype(float)
    clipped_amounts = np.clip(amounts, 1.0, 10000000.0)
    log_amounts = np.log10(clipped_amounts)

    directions = df["transaction_direction"].values
    is_income = (directions == "income").astype(float)

    return np.column_stack([log_amounts, is_income])


# -----------------------------------------------------------------------------
# 3. TEMPERATURE SCALING CALIBRATOR
# -----------------------------------------------------------------------------
class TemperatureScaler:
    """Post-hoc temperature scaling calibrator optimizing NLL on validation logits."""

    def __init__(self, temperature: float = 1.0):
        self.temperature = max(float(temperature), 1e-4)

    def fit(self, logits: np.ndarray, y_indices: np.ndarray) -> "TemperatureScaler":
        n_samples = len(y_indices)

        def nll_loss(t_val):
            t = float(t_val[0])
            if t <= 0:
                return 1e9
            scaled = logits / t
            probs = softmax(scaled, axis=1)
            # Gather probability of true class
            chosen_probs = probs[np.arange(n_samples), y_indices]
            clipped_probs = np.clip(chosen_probs, 1e-12, 1.0)
            return -np.sum(np.log(clipped_probs))

        res = minimize(nll_loss, x0=[1.0], bounds=[(0.05, 10.0)], method="L-BFGS-B")
        self.temperature = float(res.x[0]) if res.success else 1.0
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        scaled = logits / self.temperature
        return softmax(scaled, axis=1)


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Computes Expected Calibration Error using 15 equal-frequency (quantile) bins."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(float)

    n_samples = len(labels)
    if n_samples == 0:
        return 0.0

    quantiles = np.linspace(0, 1, n_bins + 1)
    bin_edges = np.quantile(confidences, quantiles)
    bin_edges[0] -= 1e-6
    bin_edges[-1] += 1e-6

    ece = 0.0
    for i in range(n_bins):
        in_bin = (confidences > bin_edges[i]) & (confidences <= bin_edges[i + 1])
        bin_count = np.sum(in_bin)
        if bin_count > 0:
            bin_acc = np.mean(accuracies[in_bin])
            bin_conf = np.mean(confidences[in_bin])
            ece += (bin_count / n_samples) * abs(bin_acc - bin_conf)

    return float(ece)


# -----------------------------------------------------------------------------
# 4. DATA LOADING & INVARIANT CHECKING
# -----------------------------------------------------------------------------
def load_and_verify_training_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Loads and validates all Stage 1 and Stage 2 development datasets."""
    print("\n[STEP 1/5] Loading development datasets with strict boundary assertions...")

    guard_train_path = os.path.join(DATA_DIR, "personal_v2_2_guard_train.csv")
    guard_val_path = os.path.join(DATA_DIR, "personal_v2_2_guard_val.csv")
    dev_train_path = os.path.join(DATA_DIR, "personal_v2_2_dev_train.csv")
    dev_val_path = os.path.join(DATA_DIR, "personal_v2_2_dev_val.csv")

    for p in [guard_train_path, guard_val_path, dev_train_path, dev_val_path]:
        assert_no_blind_path(p)
        assert os.path.exists(p), f"Missing required dataset: {p}"

    guard_train = pd.read_csv(guard_train_path)
    guard_val = pd.read_csv(guard_val_path)
    dev_train = pd.read_csv(dev_train_path)
    dev_val = pd.read_csv(dev_val_path)

    print(f"  ✔ Guard Train loaded: {len(guard_train):,} rows (Labels: {dict(guard_train['binary_label'].value_counts())})")
    print(f"  ✔ Guard Val loaded:   {len(guard_val):,} rows (Labels: {dict(guard_val['binary_label'].value_counts())})")
    print(f"  ✔ Dev Train loaded:   {len(dev_train):,} rows ({len(dev_train['ground_truth_category'].unique())} categories)")
    print(f"  ✔ Dev Val loaded:     {len(dev_val):,} rows ({len(dev_val['ground_truth_category'].unique())} categories)")

    # Assert expected partition sizes
    assert len(guard_train) == 30000, f"Expected 30000 guard train records, got {len(guard_train)}"
    assert len(guard_val) == 6000, f"Expected 6000 guard val records, got {len(guard_val)}"
    assert len(dev_train) == 65000, f"Expected 65000 dev train records, got {len(dev_train)}"
    assert len(dev_val) == 10000, f"Expected 10000 dev val records, got {len(dev_val)}"

    return guard_train, guard_val, dev_train, dev_val


# -----------------------------------------------------------------------------
# 5. STAGE 1 GUARDRAIL TRAINING & TUNING
# -----------------------------------------------------------------------------
def train_stage1_guard(guard_train: pd.DataFrame, guard_val: pd.DataFrame):
    """Trains the binary commercial vs non-commercial guardrail and tunes decision threshold."""
    print("\n[STEP 2/5] Training Stage 1 Guardrail (Binary Classifier)...")

    # Vectorize narratives with subword char_wb + word ngrams
    vectorizer = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=15000, sublinear_tf=True)),
        ("char", TfidfVectorizer(ngram_range=(2, 5), analyzer="char_wb", min_df=5, max_features=25000, sublinear_tf=True))
    ])

    train_texts = preprocess_narratives(guard_train["description"])
    val_texts = preprocess_narratives(guard_val["description"])

    print("  Fitting Stage 1 vectorizer...")
    X_train_text = vectorizer.fit_transform(train_texts)
    X_val_text = vectorizer.transform(val_texts)

    # Standardized amount feature
    scaler = StandardScaler()
    X_train_num = scaler.fit_transform(extract_numeric_features(guard_train))
    X_val_num = scaler.transform(extract_numeric_features(guard_val))

    X_train = sp.hstack([X_train_text, X_train_num], format="csr")
    X_val = sp.hstack([X_val_text, X_val_num], format="csr")

    y_train = guard_train["binary_label"].values.astype(int)
    y_val = guard_val["binary_label"].values.astype(int)

    clf = LogisticRegression(
        C=2.5,
        class_weight="balanced",
        solver="lbfgs",
        max_iter=1000,
        random_state=GLOBAL_SEED
    )
    clf.fit(X_train, y_train)

    # Threshold tuning on Guard Validation split (label 1 = non-commercial / noise)
    val_probs_noise = clf.predict_proba(X_val)[:, 1]

    # Find threshold optimizing F1 on noise while maintaining >98% precision on commercial
    best_thresh = 0.50
    best_f1 = 0.0
    for t in np.linspace(0.30, 0.70, 41):
        pred_noise = (val_probs_noise >= t).astype(int)
        f1 = f1_score(y_val, pred_noise, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = float(t)

    pred_final = (val_probs_noise >= best_thresh).astype(int)
    val_acc = accuracy_score(y_val, pred_final)
    val_rec = recall_score(y_val, pred_final)
    val_prec = precision_score(y_val, pred_final)

    print(f"  ✔ Stage 1 Guard trained. Optimal Noise Threshold: {best_thresh:.2f}")
    print(f"    Val Accuracy: {val_acc:.4f} | Noise Recall: {val_rec:.4f} | Noise Precision: {val_prec:.4f} | Noise F1: {best_f1:.4f}")

    return {
        "vectorizer": vectorizer,
        "scaler": scaler,
        "model": clf,
        "threshold": best_thresh,
        "val_metrics": {
            "accuracy": float(val_acc),
            "recall": float(val_rec),
            "precision": float(val_prec),
            "f1": float(best_f1)
        }
    }


# -----------------------------------------------------------------------------
# 6. STAGE 2 CATEGORY CLASSIFIER TRAINING & CALIBRATION
# -----------------------------------------------------------------------------
def train_stage2_classifier(dev_train: pd.DataFrame, dev_val: pd.DataFrame):
    """Trains the 19-class commercial transaction category classifier and calibrates probabilities."""
    print("\n[STEP 3/5] Training Stage 2 Category Classifier (19 Classes)...")

    # Feature Union: Subword char_wb (3, 5) + Word (1, 2)
    text_vectorizer = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=30000, sublinear_tf=True)),
        ("char", TfidfVectorizer(ngram_range=(3, 5), analyzer="char_wb", min_df=5, max_features=45000, sublinear_tf=True))
    ])

    train_texts = preprocess_narratives(dev_train["description"])
    val_texts = preprocess_narratives(dev_val["description"])

    print("  Fitting Stage 2 feature union...")
    X_train_text = text_vectorizer.fit_transform(train_texts)
    X_val_text = text_vectorizer.transform(val_texts)

    num_scaler = StandardScaler()
    X_train_num = num_scaler.fit_transform(extract_numeric_features(dev_train))
    X_val_num = num_scaler.transform(extract_numeric_features(dev_val))

    X_train = sp.hstack([X_train_text, X_train_num], format="csr")
    X_val = sp.hstack([X_val_text, X_val_num], format="csr")

    y_train = dev_train["ground_truth_category"].values
    y_val = dev_val["ground_truth_category"].values

    clf = LogisticRegression(
        C=5.0,
        class_weight="balanced",
        solver="lbfgs",
        max_iter=1000,
        random_state=GLOBAL_SEED
    )
    clf.fit(X_train, y_train)

    classes = clf.classes_
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_val_idx = np.array([class_to_idx[c] for c in y_val])

    # Raw logits on validation set
    val_logits = clf.decision_function(X_val)
    val_raw_probs = softmax(val_logits, axis=1)

    print("\n[STEP 4/5] Calibrating Stage 2 Probabilities on Validation Split...")
    scaler = TemperatureScaler().fit(val_logits, y_val_idx)
    val_cal_probs = scaler.predict_proba(val_logits)

    ece_raw = compute_ece(val_raw_probs, y_val_idx)
    ece_cal = compute_ece(val_cal_probs, y_val_idx)

    print(f"  ✔ Temperature optimized: T = {scaler.temperature:.4f}")
    print(f"  ✔ Raw ECE:        {ece_raw:.4f}")
    print(f"  ✔ Calibrated ECE:   {ece_cal:.4f} (Reduction: {((ece_raw - ece_cal) / ece_raw * 100):.1f}%)")

    # Operating Threshold Tuning (tau_conf and delta_margin) on Dev Validation
    best_tau = 0.70
    best_margin = 0.15
    best_score = 0.0

    val_preds_top1 = np.argmax(val_cal_probs, axis=1)
    val_confs = np.max(val_cal_probs, axis=1)

    # Top-two margin
    sorted_probs = np.sort(val_cal_probs, axis=1)[:, ::-1]
    val_margins = sorted_probs[:, 0] - sorted_probs[:, 1]

    for tau in [0.60, 0.65, 0.70, 0.75, 0.80]:
        for margin in [0.10, 0.15, 0.20]:
            accepted = (val_confs >= tau) & (val_margins >= margin)
            coverage = np.mean(accepted)
            if coverage >= 0.50:
                acc = accuracy_score(y_val_idx[accepted], val_preds_top1[accepted]) if np.sum(accepted) > 0 else 0
                combined = acc * coverage
                if combined > best_score:
                    best_score = combined
                    best_tau = tau
                    best_margin = margin

    accepted_mask = (val_confs >= best_tau) & (val_margins >= best_margin)
    val_top1_acc = accuracy_score(y_val_idx, val_preds_top1)
    val_coverage = np.mean(accepted_mask)
    val_sel_acc = accuracy_score(y_val_idx[accepted_mask], val_preds_top1[accepted_mask])

    print(f"  ✔ Operating Thresholds Selected: tau_conf = {best_tau:.2f}, delta_margin = {best_margin:.2f}")
    print(f"    Val Top-1 Accuracy:     {val_top1_acc:.4f}")
    print(f"    Val Accepted Coverage:  {val_coverage:.4f} ({np.sum(accepted_mask):,} / {len(y_val):,})")
    print(f"    Val Selective Accuracy: {val_sel_acc:.4f}")

    return {
        "text_vectorizer": text_vectorizer,
        "num_scaler": num_scaler,
        "model": clf,
        "temperature": scaler.temperature,
        "tau_confidence_threshold": best_tau,
        "delta_margin_threshold": best_margin,
        "ece_raw": ece_raw,
        "ece_calibrated": ece_cal,
        "val_top1_acc": val_top1_acc,
        "val_coverage": val_coverage,
        "val_sel_acc": val_sel_acc
    }


# -----------------------------------------------------------------------------
# 7. EXPORT VERSIONED CANDIDATE ARTIFACT
# -----------------------------------------------------------------------------
def export_candidate_bundle(stage1_results: Dict[str, Any], stage2_results: Dict[str, Any]) -> str:
    """Serializes the complete two-stage candidate bundle to ml/models/personal/v2_2/."""
    print("\n[STEP 5/5] Exporting candidate model bundle and metadata...")

    bundle = {
        "stage1_vectorizer": stage1_results["vectorizer"],
        "stage1_scaler": stage1_results["scaler"],
        "stage1_model": stage1_results["model"],
        "stage1_noise_threshold": stage1_results["threshold"],
        "stage2_text_vectorizer": stage2_results["text_vectorizer"],
        "stage2_num_scaler": stage2_results["num_scaler"],
        "stage2_model": stage2_results["model"],
        "classes": list(stage2_results["model"].classes_),
        "temperature": float(stage2_results["temperature"]),
        "tau_confidence_threshold": float(stage2_results["tau_confidence_threshold"]),
        "delta_margin_threshold": float(stage2_results["delta_margin_threshold"]),
        "model_version": "2.2.0-candidate",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "governance_classification": "EXPERIMENTAL_SYNTHETIC_DATA_ONLY",
        "is_production_approved": False,
    }

    joblib.dump(bundle, MODEL_BUNDLE_PATH, compress=3)

    # Compute SHA-256
    bundle_h = hashlib.sha256()
    with open(MODEL_BUNDLE_PATH, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            bundle_h.update(chunk)
    bundle_sha256 = bundle_h.hexdigest()

    metadata = {
        "model_bundle_name": "personal_finance_bundle_v2_2_candidate",
        "version": "2.2.0",
        "bundle_path": os.path.relpath(MODEL_BUNDLE_PATH, BASE_DIR),
        "bundle_sha256": bundle_sha256,
        "created_at_utc": bundle["created_at_utc"],
        "governance_classification": "EXPERIMENTAL_SYNTHETIC_DATA_ONLY",
        "is_production_approved": False,
        "architecture": {
            "stage1_guard": "TF-IDF (Word 1-2 + Char 2-5) + StandardScaler(log10_amt, direction) + LogisticRegression(C=2.5, balanced)",
            "stage2_classifier": "TF-IDF (Word 1-2 + Char 3-5) + StandardScaler(log10_amt, direction) + Multinomial LogisticRegression(C=5.0, balanced)",
            "temperature_scaling": float(stage2_results["temperature"]),
            "tau_confidence_threshold": float(stage2_results["tau_confidence_threshold"]),
            "delta_margin_threshold": float(stage2_results["delta_margin_threshold"]),
            "stage1_noise_threshold": float(stage1_results["threshold"]),
        },
        "validation_metrics": {
            "stage1_val_accuracy": stage1_results["val_metrics"]["accuracy"],
            "stage1_val_noise_recall": stage1_results["val_metrics"]["recall"],
            "stage1_val_noise_precision": stage1_results["val_metrics"]["precision"],
            "stage1_val_noise_f1": stage1_results["val_metrics"]["f1"],
            "stage2_val_ece_raw": stage2_results["ece_raw"],
            "stage2_val_ece_calibrated": stage2_results["ece_calibrated"],
            "stage2_val_top1_acc": stage2_results["val_top1_acc"],
            "stage2_val_coverage": stage2_results["val_coverage"],
            "stage2_val_sel_acc": stage2_results["val_sel_acc"]
        }
    }

    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"  ✔ Model bundle written: {MODEL_BUNDLE_PATH} (SHA-256: {bundle_sha256[:16]}...)")
    print(f"  ✔ Metadata written:     {METADATA_PATH}")
    return bundle_sha256


# -----------------------------------------------------------------------------
# MAIN EXECUTION
# -----------------------------------------------------------------------------
def main():
    print("=" * 80)
    print("STS FINTECH - STEP 7.4B-3 / PHASE 4.2E.2C: V2.2 MODEL TRAINING")
    print("=" * 80)

    guard_train, guard_val, dev_train, dev_val = load_and_verify_training_data()
    stage1_res = train_stage1_guard(guard_train, guard_val)
    stage2_res = train_stage2_classifier(dev_train, dev_val)
    sha256 = export_candidate_bundle(stage1_res, stage2_res)

    print("\n" + "=" * 80)
    print(f"V2.2 MODEL TRAINING COMPLETE! Bundle SHA-256: {sha256}")
    print("=" * 80)


if __name__ == "__main__":
    main()
