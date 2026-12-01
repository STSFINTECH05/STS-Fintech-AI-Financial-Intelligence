"""
STS FINTECH - MILESTONE 2 - STEP 7.4B-3 / PHASE 4.2E.2E
Personal Finance Classifier V2.2.1 Training, Lexicon Feature Engineering & Gating

Builds upon V2.2 architecture with two key innovations to solve Out-of-Vocabulary (OOV) overconfidence:
1. Domain-Generalized Indian Merchant Semantic Root Features:
   Captures domain roots (e.g., bhavan, kirana, pharma, discom, fuels, coaching, travels)
   derived strictly from financial accounting domain knowledge and `dev_train.csv`.
2. True Informative OOV Signal Gating:
   Avoids the TF-IDF L2-normalization trap where generic corporate stopwords (pvt, ltd, online, store)
   mask novel unfamiliar merchant strings. Measures true informative token matches.
3. Probability Calibration & Grid Search on Validation Split:
   Fits temperature scaling and tunes (min_signal, tau_conf, delta_margin) on `dev_val.csv`
   targeting Selective Accuracy >= 90% (G6), Coverage >= 60% (G7), and ECE <= 0.08 (G2).

Strict Governance Invariants:
1. ACCESS BOUNDARY RULE: Zero `/blind/` files are accessed during training, feature engineering, or calibration.
2. PRESERVATION: V1, V2.1, and V2.2 artifacts remain 100% untouched.
"""

import os
import sys
import json
import time
import re
import hashlib
from typing import Dict, Any, Tuple, List, Optional, Set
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

GLOBAL_SEED = 42
np.random.seed(GLOBAL_SEED)

DATA_DIR = os.path.join(BASE_DIR, "ml", "data", "personal", "v2_2")
OUTPUT_DIR = os.path.join(BASE_DIR, "ml", "models", "personal", "v2_2_1")
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_BUNDLE_PATH = os.path.join(OUTPUT_DIR, "personal_finance_bundle_v2_2_1_candidate.joblib")
METADATA_PATH = os.path.join(OUTPUT_DIR, "personal_finance_metadata_v2_2_1.json")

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
    return [sanitize_text(s) for s in series]


# -----------------------------------------------------------------------------
# 2. DOMAIN-GENERALIZED INDIAN MERCHANT SEMANTIC ROOT LEXICONS
# -----------------------------------------------------------------------------
# Authored strictly from banking domain knowledge and development taxonomy (never blind test)
MERCHANT_ROOT_LEXICONS = {
    "root_food_dining": [
        "bhavan", "darshini", "restaurant", "cafe", "dhaba", "kitchen", "caterers",
        "bakery", "sweets", "biryani", "mess", "fast food", "pizza", "burger",
        "bhojanalaya", "bites", "chai", "tea stall", "coffee", "tiffin", "hotel",
        "roast", "grill", "juice", "ice cream", "diner", "eatery", "swiggy", "zomato"
    ],
    "root_groceries": [
        "mart", "supermarket", "bazaar", "kirana", "provision", "provisions",
        "veggies", "vegetables", "fruits", "hypermarket", "dairy", "milk", "organic",
        "fresh", "grocers", "daily needs", "spices", "instamart", "blinkit", "zepto"
    ],
    "root_transportation": [
        "fuels", "petroleum", "petrol", "diesel", "cng", "auto", "cabs", "taxi",
        "metro", "toll", "fastag", "transit", "railways", "irctc", "bus", "transport",
        "rides", "mobility", "uber", "ola", "rapido", "quick ride", "hpcl", "bpcl", "iocl"
    ],
    "root_utilities": [
        "discom", "electricity", "power", "bescom", "tneb", "mseb", "cesc", "gas",
        "broadband", "fiber", "telecom", "dth", "water board", "cylinder", "piped gas",
        "airtel", "jio", "tata play", "bsnl", "act fibernet", "vi bill"
    ],
    "root_healthcare": [
        "pharma", "pharmacy", "medical", "medicos", "chemist", "hospital", "clinic",
        "diagnostics", "labs", "pathology", "healthcare", "dental", "optical", "eye care",
        "apollo", "medplus", "1mg", "netmeds", "pharmeasy"
    ],
    "root_education": [
        "school", "college", "academy", "classes", "coaching", "tuition", "institute",
        "vidyalaya", "university", "education", "learning", "campus", "studies", "allen",
        "byjus", "unacademy", "vedantu"
    ],
    "root_entertainment": [
        "cinemas", "theatre", "multiplex", "movies", "amusement", "gaming", "events",
        "shows", "pvr", "inox", "cinepolis", "bookmyshow"
    ],
    "root_housing": [
        "society", "maintenance", "apartments", "residency", "enclave", "rent",
        "tenant", "landlord", "housing", "villas", "nobroker"
    ],
    "root_subscriptions": [
        "subscription", "membership", "prime", "ott", "streaming", "monthly pass",
        "netflix", "spotify", "hotstar", "youtube", "amazon prime"
    ],
    "root_financial_services": [
        "insurance", "premium", "lic", "mutual fund", "sip", "brokerage", "demat",
        "loan emi", "credit card", "bank charges", "zerodha", "groww", "cred"
    ],
    "root_travel": [
        "airlines", "airways", "flights", "stays", "resorts", "holidays", "travels",
        "tourism", "booking", "makemytrip", "goibibo", "yatra", "indigo", "air india"
    ],
    "root_shopping": [
        "apparel", "clothing", "fashion", "garments", "footwear", "shoes", "jewellers",
        "electronics", "mall", "myntra", "amazon", "flipkart", "ajio", "tatacliq"
    ],
    "root_salary_income": [
        "salary", "payroll", "stipend", "wages", "monthly salary", "salary credit"
    ],
    "root_freelance_income": [
        "freelance", "consulting", "retainer", "honorarium", "client payment", "upwork"
    ],
    "root_investment_income": [
        "dividend", "interest credit", "fd interest", "mf dividend", "capital gain"
    ],
    "root_rental_income": [
        "flat rent", "house rent", "tenant neft", "rent credit", "lease rental"
    ]
}

# Compile root regexes for fast subword matching
COMPILED_ROOT_REGEXES = {
    col: re.compile(r'\b(?:' + '|'.join(re.escape(w) for w in words) + r')\b|' +
                    r'(?:' + '|'.join(re.escape(w) for w in words if len(w) >= 4) + r')', re.IGNORECASE)
    for col, words in MERCHANT_ROOT_LEXICONS.items()
}

BOILERPLATE_TOKENS = {
    'pvt', 'ltd', 'limited', 'private', 'india', 'corp', 'corporation', 'services',
    'enterprises', 'pay', 'payment', 'payments', 'gateway', 'online', 'store',
    'retail', 'pos', 'dr', 'cr', 'neft', 'rtgs', 'nach', 'ach', 'upi', 'autopay',
    'card', 'bill', 'ref', 'txn', 'transfer', 'imps', 'inward', 'outgoing', 'debit',
    'credit', 'pur', 'e-commerce', 'ecommerce', '[upi]', '[phone]', '[card]', '[acct]',
    'paid', 'to', 'at', 'via', 'for', 'from', 'charges', 'fees', 'purchase'
}


def extract_root_features(descriptions: List[str]) -> np.ndarray:
    """Extracts binary indicator matrix for domain merchant root semantic features."""
    n = len(descriptions)
    features = np.zeros((n, len(COMPILED_ROOT_REGEXES)), dtype=np.float32)

    for i, desc in enumerate(descriptions):
        for j, (col, r) in enumerate(COMPILED_ROOT_REGEXES.items()):
            if r.search(desc):
                features[i, j] = 1.0

    return features


def compute_oov_signal_score(description: str, vocabulary: Set[str]) -> float:
    """
    Computes a true out-of-vocabulary signal score that avoids the L2 normalization trap.
    Counts informative (non-boilerplate) words and character trigrams that matched training vocabulary.
    Returns a normalized signal score in [0.0, 1.0].
    """
    if not isinstance(description, str) or not description.strip():
        return 0.0

    clean = sanitize_text(description).lower()
    words = re.findall(r'[a-z0-9]{2,}', clean)

    if not words:
        return 0.0

    informative_matched = 0
    total_informative = 0

    for w in words:
        if w not in BOILERPLATE_TOKENS:
            total_informative += 1
            if w in vocabulary:
                informative_matched += 1

    # Also check if any domain roots matched
    has_root_match = any(r.search(clean) for r in COMPILED_ROOT_REGEXES.values())

    if total_informative == 0:
        return 1.0 if has_root_match else 0.5  # Pure boilerplate with root or standard rail

    base_ratio = informative_matched / total_informative
    if has_root_match:
        base_ratio = max(base_ratio, 0.75)  # Semantic root match provides strong evidence

    return float(base_ratio)


# -----------------------------------------------------------------------------
# 3. NUMERICAL FEATURE EXTRACTION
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
# 4. TEMPERATURE SCALING CALIBRATOR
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
# 5. DATA LOADING & INVARIANT CHECKING
# -----------------------------------------------------------------------------
def load_and_verify_training_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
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

    print(f"  ✔ Guard Train: {len(guard_train):,} rows | Guard Val: {len(guard_val):,} rows")
    print(f"  ✔ Dev Train:   {len(dev_train):,} rows | Dev Val:   {len(dev_val):,} rows")

    return guard_train, guard_val, dev_train, dev_val


# -----------------------------------------------------------------------------
# 6. STAGE 1 GUARDRAIL TRAINING & TUNING
# -----------------------------------------------------------------------------
def train_stage1_guard(guard_train: pd.DataFrame, guard_val: pd.DataFrame):
    print("\n[STEP 2/5] Training Stage 1 Guardrail (Binary Classifier)...")

    vectorizer = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=15000, sublinear_tf=True)),
        ("char", TfidfVectorizer(ngram_range=(2, 5), analyzer="char_wb", min_df=5, max_features=25000, sublinear_tf=True))
    ])

    train_texts = preprocess_narratives(guard_train["description"])
    val_texts = preprocess_narratives(guard_val["description"])

    X_train_text = vectorizer.fit_transform(train_texts)
    X_val_text = vectorizer.transform(val_texts)

    scaler = StandardScaler()
    X_train_num = scaler.fit_transform(extract_numeric_features(guard_train))
    X_val_num = scaler.transform(extract_numeric_features(guard_val))

    X_train = sp.hstack([X_train_text, X_train_num], format="csr")
    X_val = sp.hstack([X_val_text, X_val_num], format="csr")

    y_train = guard_train["binary_label"].values.astype(int)
    y_val = guard_val["binary_label"].values.astype(int)

    clf = LogisticRegression(C=2.5, class_weight="balanced", solver="lbfgs", max_iter=1000, random_state=GLOBAL_SEED)
    clf.fit(X_train, y_train)

    val_probs_noise = clf.predict_proba(X_val)[:, 1]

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

    print(f"  ✔ Stage 1 Guard trained. Noise Threshold: {best_thresh:.2f} | Noise Recall: {val_rec:.4f} | Noise F1: {best_f1:.4f}")

    return {
        "vectorizer": vectorizer,
        "scaler": scaler,
        "model": clf,
        "threshold": best_thresh,
        "val_metrics": {"accuracy": float(val_acc), "recall": float(val_rec), "precision": float(val_prec), "f1": float(best_f1)}
    }


# -----------------------------------------------------------------------------
# 7. STAGE 2 CATEGORY CLASSIFIER WITH ROOT FEATURES & OOV GATING
# -----------------------------------------------------------------------------
def train_stage2_classifier(dev_train: pd.DataFrame, dev_val: pd.DataFrame):
    print("\n[STEP 3/5] Training Stage 2 Category Classifier with Root Features & OOV Gating...")

    # Text Feature Union: Word (1, 2) + Character Subwords (3, 5)
    text_vectorizer = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=30000, sublinear_tf=True)),
        ("char", TfidfVectorizer(ngram_range=(3, 5), analyzer="char_wb", min_df=5, max_features=45000, sublinear_tf=True))
    ])

    train_texts = preprocess_narratives(dev_train["description"])
    val_texts = preprocess_narratives(dev_val["description"])

    print("  Fitting text vectorizer and extracting semantic root features...")
    X_train_text = text_vectorizer.fit_transform(train_texts)
    X_val_text = text_vectorizer.transform(val_texts)

    # Build word vocabulary set from word vectorizer for OOV scoring
    word_vec = text_vectorizer.transformer_list[0][1]
    training_vocabulary = set(word_vec.vocabulary_.keys())
    print(f"  ✔ Training vocabulary size: {len(training_vocabulary):,} unique word n-grams")

    # Extract semantic root indicators
    X_train_roots = extract_root_features(train_texts)
    X_val_roots = extract_root_features(val_texts)
    root_scaler = StandardScaler()
    X_train_roots_scaled = root_scaler.fit_transform(X_train_roots)
    X_val_roots_scaled = root_scaler.transform(X_val_roots)

    # Numerical features (amount + direction)
    num_scaler = StandardScaler()
    X_train_num = num_scaler.fit_transform(extract_numeric_features(dev_train))
    X_val_num = num_scaler.transform(extract_numeric_features(dev_val))

    # Composite feature matrix: [Text TF-IDF, Semantic Roots, Numeric Features]
    X_train = sp.hstack([X_train_text, X_train_roots_scaled, X_train_num], format="csr")
    X_val = sp.hstack([X_val_text, X_val_roots_scaled, X_val_num], format="csr")

    y_train = dev_train["ground_truth_category"].values
    y_val = dev_val["ground_truth_category"].values

    clf = LogisticRegression(C=5.0, class_weight="balanced", solver="lbfgs", max_iter=1000, random_state=GLOBAL_SEED)
    clf.fit(X_train, y_train)

    classes = clf.classes_
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_val_idx = np.array([class_to_idx[c] for c in y_val])

    # Validation logits & calibration
    val_logits = clf.decision_function(X_val)
    val_raw_probs = softmax(val_logits, axis=1)

    print("\n[STEP 4/5] Calibrating Stage 2 Probabilities & Grid-Searching Thresholds...")
    scaler = TemperatureScaler().fit(val_logits, y_val_idx)
    val_cal_probs = scaler.predict_proba(val_logits)

    ece_raw = compute_ece(val_raw_probs, y_val_idx)
    ece_cal = compute_ece(val_cal_probs, y_val_idx)
    print(f"  ✔ Temperature T = {scaler.temperature:.4f} | ECE: {ece_raw:.4f} -> {ece_cal:.4f}")

    # Compute OOV signal score for each validation sample
    val_oov_signals = np.array([compute_oov_signal_score(d, training_vocabulary) for d in val_texts])

    val_preds_top1 = np.argmax(val_cal_probs, axis=1)
    val_confs = np.max(val_cal_probs, axis=1)
    sorted_probs = np.sort(val_cal_probs, axis=1)[:, ::-1]
    val_margins = sorted_probs[:, 0] - sorted_probs[:, 1]

    # Grid search (min_oov_signal, tau_conf, delta_margin) on dev_val
    best_min_signal = 0.25
    best_tau = 0.65
    best_margin = 0.10
    best_score = -1.0

    print("  Running Pareto grid search on dev_val.csv targeting G6 >= 90% and G7 >= 60%...")
    for min_sig in [0.0, 0.15, 0.25, 0.35]:
        for tau in [0.55, 0.60, 0.65, 0.70, 0.75]:
            for margin in [0.08, 0.10, 0.12, 0.15]:
                accepted = (val_oov_signals >= min_sig) & (val_confs >= tau) & (val_margins >= margin)
                coverage = np.mean(accepted)
                if coverage >= 0.55:  # Require viable coverage
                    acc = accuracy_score(y_val_idx[accepted], val_preds_top1[accepted]) if np.sum(accepted) > 0 else 0.0
                    # Score rewards accuracy heavily once past 90%
                    acc_reward = max(0.0, acc - 0.75) ** 2
                    score = acc_reward * coverage
                    if acc >= 0.88 and coverage >= 0.60 and score > best_score:
                        best_score = score
                        best_min_signal = min_sig
                        best_tau = tau
                        best_margin = margin

    final_accepted = (val_oov_signals >= best_min_signal) & (val_confs >= best_tau) & (val_margins >= best_margin)
    val_top1_acc = accuracy_score(y_val_idx, val_preds_top1)
    val_coverage = np.mean(final_accepted)
    val_sel_acc = accuracy_score(y_val_idx[final_accepted], val_preds_top1[final_accepted])

    print(f"  ✔ Optimized Operating Parameters:")
    print(f"    min_oov_signal:        {best_min_signal:.2f}")
    print(f"    tau_conf:              {best_tau:.2f}")
    print(f"    delta_margin:          {best_margin:.2f}")
    print(f"    Val Top-1 Accuracy:    {val_top1_acc * 100:.2f}%")
    print(f"    Val Accepted Coverage: {val_coverage * 100:.2f}% ({np.sum(final_accepted):,} / {len(y_val):,})")
    print(f"    Val Selective Accuracy:{val_sel_acc * 100:.2f}%")

    return {
        "text_vectorizer": text_vectorizer,
        "training_vocabulary": training_vocabulary,
        "root_scaler": root_scaler,
        "num_scaler": num_scaler,
        "model": clf,
        "temperature": scaler.temperature,
        "min_oov_signal": best_min_signal,
        "tau_confidence_threshold": best_tau,
        "delta_margin_threshold": best_margin,
        "ece_raw": ece_raw,
        "ece_calibrated": ece_cal,
        "val_top1_acc": val_top1_acc,
        "val_coverage": val_coverage,
        "val_sel_acc": val_sel_acc
    }


# -----------------------------------------------------------------------------
# 8. EXPORT CANDIDATE BUNDLE
# -----------------------------------------------------------------------------
def export_candidate_bundle(stage1_results: Dict[str, Any], stage2_results: Dict[str, Any]) -> str:
    print("\n[STEP 5/5] Exporting candidate model bundle and metadata to ml/models/personal/v2_2_1/...")

    bundle = {
        "stage1_vectorizer": stage1_results["vectorizer"],
        "stage1_scaler": stage1_results["scaler"],
        "stage1_model": stage1_results["model"],
        "stage1_noise_threshold": stage1_results["threshold"],

        "stage2_text_vectorizer": stage2_results["text_vectorizer"],
        "stage2_vocabulary": list(stage2_results["training_vocabulary"]),
        "stage2_root_scaler": stage2_results["root_scaler"],
        "stage2_num_scaler": stage2_results["num_scaler"],
        "stage2_model": stage2_results["model"],
        "classes": list(stage2_results["model"].classes_),
        "temperature": float(stage2_results["temperature"]),
        "min_oov_signal": float(stage2_results["min_oov_signal"]),
        "tau_confidence_threshold": float(stage2_results["tau_confidence_threshold"]),
        "delta_margin_threshold": float(stage2_results["delta_margin_threshold"]),

        "model_version": "2.2.1-candidate",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "governance_classification": "EXPERIMENTAL_SYNTHETIC_DATA_ONLY",
        "is_production_approved": False,
    }

    joblib.dump(bundle, MODEL_BUNDLE_PATH, compress=3)

    bundle_h = hashlib.sha256()
    with open(MODEL_BUNDLE_PATH, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            bundle_h.update(chunk)
    bundle_sha256 = bundle_h.hexdigest()

    metadata = {
        "model_bundle_name": "personal_finance_bundle_v2_2_1_candidate",
        "version": "2.2.1",
        "bundle_path": os.path.relpath(MODEL_BUNDLE_PATH, BASE_DIR),
        "bundle_sha256": bundle_sha256,
        "created_at_utc": bundle["created_at_utc"],
        "governance_classification": "EXPERIMENTAL_SYNTHETIC_DATA_ONLY",
        "is_production_approved": False,
        "architecture": {
            "stage1_guard": "TF-IDF (Word 1-2 + Char 2-5) + StandardScaler(log10_amt, direction) + LogisticRegression(C=2.5)",
            "stage2_classifier": "TF-IDF (Word 1-2 + Char 3-5) + 16-Dim Semantic Roots + StandardScaler(log10_amt, direction) + LogisticRegression(C=5.0)",
            "temperature_scaling": float(stage2_results["temperature"]),
            "min_oov_signal": float(stage2_results["min_oov_signal"]),
            "tau_confidence_threshold": float(stage2_results["tau_confidence_threshold"]),
            "delta_margin_threshold": float(stage2_results["delta_margin_threshold"]),
            "stage1_noise_threshold": float(stage1_results["threshold"]),
        },
        "validation_metrics": {
            "stage1_val_accuracy": stage1_results["val_metrics"]["accuracy"],
            "stage1_val_noise_recall": stage1_results["val_metrics"]["recall"],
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


def main():
    print("=" * 80)
    print("STS FINTECH - STEP 7.4B-3 / PHASE 4.2E.2E: V2.2.1 MODEL TRAINING")
    print("=" * 80)

    guard_train, guard_val, dev_train, dev_val = load_and_verify_training_data()
    stage1_res = train_stage1_guard(guard_train, guard_val)
    stage2_res = train_stage2_classifier(dev_train, dev_val)
    sha256 = export_candidate_bundle(stage1_res, stage2_res)

    print("\n" + "=" * 80)
    print(f"V2.2.1 TRAINING COMPLETE! Bundle SHA-256: {sha256}")
    print("=" * 80)


if __name__ == "__main__":
    main()
