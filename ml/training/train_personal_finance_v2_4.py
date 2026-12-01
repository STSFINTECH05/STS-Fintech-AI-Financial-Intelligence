"""
STS FINTECH - MILESTONE 2 - PHASE 3.1
Personal Finance Classifier V2.4 Training Pipeline
(PII-Stripped Real Ledger Augmentation + Sharp Sparse/Root Classifier + SVD Dual-Regime Calibration)

Key Architectural Advancements over V2.3:
1. Optional Real Verified Ledger Integration:
   Loads `ml/data/personal/real/verified_personal_ledger_anonymized.csv` (if present) using a
   deterministic GLOBAL_SEED=42 stratified 80/20 split (handling singleton classes gracefully)
   to augment `dev_train` and `dev_val` without ever touching `/blind/`.
2. Sharp Sparse + Domain-Root Classification Matrix:
   Removes the 96 dense SVD dimensions from the LogisticRegression feature matrix so exact sparse
   word/char TF-IDF n-grams and domain merchant roots retain full discriminative sharpness (fixing
   the V2.3 G5/G8 regression and keeping P99 CPU latency well under 15 ms).
3. LSA Centroid Distance for Dual-Regime Routing + `dev_val`-Tuned Calibration:
   Computes 96-dim TruncatedSVD class centroids solely for cosine-distance routing between Known
   Merchant Regime (d <= delta) and OOV Uncertainty Regime (d > delta), tuning per-regime
   temperature scaling (T_known, T_oov) and decision thresholds (tau_known, margin_known,
   tau_oov, margin_oov, min_oov_signal) strictly on `dev_val`.
4. Quarantined Candidate Artifacts:
   Writes strictly to `ml/models/personal/v2_4/` with `EXPERIMENTAL_CANDIDATE_V2_4` governance
   classification and `is_production_approved: False` until G1-G12 blind evaluation passes.
"""

import os
import sys
import json
import time
import hashlib
from typing import Dict, Any, Tuple, List
import pandas as pd
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from scipy.special import softmax
import scipy.sparse as sp
import joblib

from ml.training.train_personal_finance_v2_3 import (
    sanitize_text,
    preprocess_narratives,
    extract_root_features,
    compute_oov_signal_score,
    extract_numeric_features,
    TemperatureScaler,
    compute_ece,
)

GLOBAL_SEED = 42
np.random.seed(GLOBAL_SEED)

DATA_DIR = os.path.join(BASE_DIR, "ml", "data", "personal", "v2_2")
REAL_LEDGER_PATH = os.path.join(
    BASE_DIR, "ml", "data", "personal", "real", "verified_personal_ledger_anonymized.csv"
)
OUTPUT_DIR = os.path.join(BASE_DIR, "ml", "models", "personal", "v2_4")
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_BUNDLE_PATH = os.path.join(OUTPUT_DIR, "personal_finance_bundle_v2_4_candidate.joblib")
METADATA_PATH = os.path.join(OUTPUT_DIR, "personal_finance_metadata_v2_4.json")


def assert_no_blind_path(path: str) -> None:
    """Enforces Access Boundary Rule: zero reading from /blind/ during training."""
    normalized = os.path.normpath(path).replace("\\", "/")
    assert "/blind/" not in normalized, (
        f"Governance Violation: Training pipeline attempted to access blind evaluation path: {path}"
    )


def split_real_ledger_deterministically(
    real_df: pd.DataFrame, seed: int = GLOBAL_SEED
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Deterministically splits verified real ledger rows 80/20 per class.
    Classes with fewer than 2 samples route safely to train to prevent split errors.
    """
    if real_df.empty:
        return real_df.copy(), real_df.copy()

    rng = np.random.RandomState(seed)
    train_indices: List[int] = []
    val_indices: List[int] = []

    for _, group_df in real_df.groupby("ground_truth_category", sort=True):
        idx = np.array(group_df.index.tolist(), dtype=int)
        rng.shuffle(idx)
        if len(idx) < 2:
            train_indices.extend(idx.tolist())
        else:
            val_count = max(1, int(round(len(idx) * 0.20)))
            if val_count >= len(idx):
                val_count = len(idx) - 1
            val_indices.extend(idx[:val_count].tolist())
            train_indices.extend(idx[val_count:].tolist())

    return (
        real_df.loc[sorted(train_indices)].reset_index(drop=True),
        real_df.loc[sorted(val_indices)].reset_index(drop=True),
    )


def load_and_verify_training_data() -> (
    Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, int]]
):
    print("\n[STEP 1/6] Loading development datasets with strict boundary assertions...")

    guard_train_path = os.path.join(DATA_DIR, "personal_v2_2_guard_train.csv")
    guard_val_path = os.path.join(DATA_DIR, "personal_v2_2_guard_val.csv")
    dev_train_path = os.path.join(DATA_DIR, "personal_v2_2_dev_train.csv")
    dev_val_path = os.path.join(DATA_DIR, "personal_v2_2_dev_val.csv")

    for p in [guard_train_path, guard_val_path, dev_train_path, dev_val_path, REAL_LEDGER_PATH]:
        assert_no_blind_path(p)

    for p in [guard_train_path, guard_val_path, dev_train_path, dev_val_path]:
        assert os.path.exists(p), f"Missing required dataset: {p}"

    guard_train = pd.read_csv(guard_train_path)
    guard_val = pd.read_csv(guard_val_path)
    dev_train = pd.read_csv(dev_train_path)
    dev_val = pd.read_csv(dev_val_path)

    dev_train["sample_weight"] = 1.0
    dev_val["sample_weight"] = 1.0

    real_stats = {
        "real_rows_loaded": 0,
        "real_train_rows": 0,
        "real_val_rows": 0,
    }

    if os.path.exists(REAL_LEDGER_PATH):
        real_df = pd.read_csv(REAL_LEDGER_PATH)
        if not real_df.empty:
            valid_cats = set(dev_train["ground_truth_category"].unique())
            real_df = real_df[
                real_df["ground_truth_category"].isin(valid_cats)
                & real_df["transaction_direction"].isin(["expense", "income"])
                & (real_df["amount_inr"].astype(float) >= 1.0)
            ].copy()

            real_stats["real_rows_loaded"] = int(len(real_df))
            if len(real_df) > 0:
                real_train, real_val = split_real_ledger_deterministically(real_df, seed=GLOBAL_SEED)
                real_train["sample_weight"] = 2.0
                real_val["sample_weight"] = 1.0

                real_stats["real_train_rows"] = int(len(real_train))
                real_stats["real_val_rows"] = int(len(real_val))

                dev_train = pd.concat([dev_train, real_train], ignore_index=True)
                if len(real_val) > 0:
                    dev_val = pd.concat([dev_val, real_val], ignore_index=True)
        else:
            print("  ℹ Real verified ledger CSV exists with 0 rows; proceeding cleanly with synthetic V2.2 splits.")
    else:
        print("  ℹ Real verified ledger CSV not found; proceeding cleanly with synthetic V2.2 splits.")

    print(f"  ✔ Guard Train: {len(guard_train):,} rows | Guard Val: {len(guard_val):,} rows")
    print(
        f"  ✔ Dev Train:   {len(dev_train):,} rows (Real: {real_stats['real_train_rows']:,}) | "
        f"Dev Val: {len(dev_val):,} rows (Real: {real_stats['real_val_rows']:,})"
    )

    return guard_train, guard_val, dev_train, dev_val, real_stats


def train_stage1_guard(guard_train: pd.DataFrame, guard_val: pd.DataFrame) -> Dict[str, Any]:
    print("\n[STEP 2/6] Training Stage 1 Guardrail (Binary Classifier)...")

    vectorizer = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2), min_df=3, max_features=15000, sublinear_tf=True
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    ngram_range=(2, 5),
                    analyzer="char_wb",
                    min_df=5,
                    max_features=25000,
                    sublinear_tf=True,
                ),
            ),
        ]
    )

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

    clf = LogisticRegression(
        C=2.5,
        class_weight="balanced",
        solver="lbfgs",
        max_iter=1000,
        random_state=GLOBAL_SEED,
    )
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

    print(
        f"  ✔ Stage 1 Guard trained. Noise Threshold: {best_thresh:.2f} | "
        f"Noise Recall: {val_rec:.4f} | Noise F1: {best_f1:.4f}"
    )

    return {
        "vectorizer": vectorizer,
        "scaler": scaler,
        "model": clf,
        "threshold": best_thresh,
        "val_metrics": {
            "accuracy": float(val_acc),
            "recall": float(val_rec),
            "precision": float(val_prec),
            "f1": float(best_f1),
        },
    }


def train_stage2_classifier(dev_train: pd.DataFrame, dev_val: pd.DataFrame) -> Dict[str, Any]:
    print("\n[STEP 3/6] Fitting Sharp Sparse TF-IDF + Domain Roots + Numeric Features...")

    text_vectorizer = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2), min_df=3, max_features=30000, sublinear_tf=True
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    ngram_range=(3, 5),
                    analyzer="char_wb",
                    min_df=5,
                    max_features=45000,
                    sublinear_tf=True,
                ),
            ),
        ]
    )

    train_texts = preprocess_narratives(dev_train["description"])
    val_texts = preprocess_narratives(dev_val["description"])

    X_train_text = text_vectorizer.fit_transform(train_texts)
    X_val_text = text_vectorizer.transform(val_texts)

    word_vec = text_vectorizer.transformer_list[0][1]
    training_vocabulary = set(word_vec.vocabulary_.keys())
    print(
        f"  ✔ Text TF-IDF fitted: {X_train_text.shape[1]:,} sparse features. "
        f"Vocab: {len(training_vocabulary):,} words"
    )

    # Fit 96-component TruncatedSVD purely for Dual-Regime centroid distance routing
    svd = TruncatedSVD(
        n_components=96, algorithm="randomized", n_iter=7, random_state=GLOBAL_SEED
    )
    X_train_svd_norm = normalize(svd.fit_transform(X_train_text), norm="l2")
    X_val_svd_norm = normalize(svd.transform(X_val_text), norm="l2")
    explained_var = float(np.sum(svd.explained_variance_ratio_))
    print(f"  ✔ TruncatedSVD(96) routing projection fitted. Explained var: {explained_var:.4f}")

    # Domain merchant roots + numeric features (sharp classification matrix without SVD dilution)
    X_train_roots = extract_root_features(train_texts)
    X_val_roots = extract_root_features(val_texts)
    root_scaler = StandardScaler()
    X_train_roots_scaled = root_scaler.fit_transform(X_train_roots)
    X_val_roots_scaled = root_scaler.transform(X_val_roots)

    num_scaler = StandardScaler()
    X_train_num = num_scaler.fit_transform(extract_numeric_features(dev_train))
    X_val_num = num_scaler.transform(extract_numeric_features(dev_val))

    X_train = sp.hstack([X_train_text, X_train_roots_scaled, X_train_num], format="csr")
    X_val = sp.hstack([X_val_text, X_val_roots_scaled, X_val_num], format="csr")
    print(f"  ✔ Sharp Stage 2 feature matrix shape: {X_train.shape}")

    y_train = dev_train["ground_truth_category"].values
    y_val = dev_val["ground_truth_category"].values
    sample_weights = (
        dev_train["sample_weight"].values.astype(float)
        if "sample_weight" in dev_train.columns
        else None
    )

    classes = np.sort(np.unique(y_train))
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_train_idx = np.array([class_to_idx[c] for c in y_train])
    y_val_idx = np.array([class_to_idx[c] for c in y_val])

    # Compute L2-normalized class centroids in dense LSA routing space
    print("\n[STEP 4/6] Computing L2-normalized class centroids in LSA routing space...")
    class_centroids = np.zeros((len(classes), 96), dtype=np.float32)
    for i in range(len(classes)):
        pts = X_train_svd_norm[y_train_idx == i]
        c = np.mean(pts, axis=0)
        c_norm = np.linalg.norm(c)
        class_centroids[i] = (c / c_norm) if c_norm > 1e-8 else c

    val_sims = X_val_svd_norm.dot(class_centroids.T)
    val_centroid_dists = 1.0 - np.max(val_sims, axis=1)
    print(
        "  ✔ Class centroids computed. Val distance quantiles (25%, 50%, 75%): "
        f"{np.quantile(val_centroid_dists, 0.25):.4f}, "
        f"{np.quantile(val_centroid_dists, 0.50):.4f}, "
        f"{np.quantile(val_centroid_dists, 0.75):.4f}"
    )

    # Fit Stage 2 LogisticRegression
    print("  Fitting Stage 2 LogisticRegression (C=5.0, balanced weights)...")
    clf = LogisticRegression(
        C=5.0,
        class_weight="balanced",
        solver="lbfgs",
        max_iter=1000,
        random_state=GLOBAL_SEED,
    )
    clf.fit(X_train, y_train_idx, sample_weight=sample_weights)

    val_logits = clf.decision_function(X_val)
    val_raw_probs = softmax(val_logits, axis=1)
    val_top1_raw = np.argmax(val_raw_probs, axis=1)
    raw_acc = float(accuracy_score(y_val_idx, val_top1_raw))
    raw_ece = float(compute_ece(val_raw_probs, y_val_idx))
    print(f"  ✔ Stage 2 fitted. Val Raw Top-1 Accuracy: {raw_acc * 100:.2f}% | Raw ECE: {raw_ece:.4f}")

    # -------------------------------------------------------------------------
    # STEP 5/6: Dual-Regime Temperature Calibration & Threshold Grid Search
    # -------------------------------------------------------------------------
    print("\n[STEP 5/6] Tuning Dual-Regime Calibration & Thresholds strictly on dev_val...")
    val_oov_signals = np.array([compute_oov_signal_score(d, training_vocabulary) for d in val_texts])

    # Global optimal temperature via L-BFGS-B for reference
    global_scaler = TemperatureScaler().fit(val_logits, y_val_idx)
    t_global = float(global_scaler.temperature)
    print(f"  ✔ Global NLL TemperatureScaler optimum: T_global = {t_global:.4f}")

    best_config = None
    best_score = -1e9

    delta_candidates = [0.35, 0.40, 0.45, 0.50, 0.55]
    min_oov_signal = 0.25

    for delta in delta_candidates:
        known_mask = val_centroid_dists <= delta
        oov_mask = ~known_mask

        if np.sum(known_mask) < 50 or np.sum(oov_mask) < 50:
            continue

        # Fit regime-specific NLL temperatures on dev_val; enforce conservative T_oov >= 1.45
        # to protect against OOV/adversarial overconfidence.
        t_k_fit = TemperatureScaler().fit(val_logits[known_mask], y_val_idx[known_mask]).temperature
        t_o_fit = TemperatureScaler().fit(val_logits[oov_mask], y_val_idx[oov_mask]).temperature

        t_k_candidates = sorted({1.00, 1.05, 1.15, 1.25, round(min(max(t_k_fit, 0.95), 1.45), 2)})
        t_o_candidates = sorted({1.45, 1.60, 1.75, 1.90, round(min(max(t_o_fit, 1.45), 2.15), 2)})

        for t_k in t_k_candidates:
            probs_known = softmax(val_logits[known_mask] / t_k, axis=1)
            confs_k = np.max(probs_known, axis=1)
            sorted_k = np.sort(probs_known, axis=1)[:, ::-1]
            margins_k = sorted_k[:, 0] - sorted_k[:, 1]
            preds_k = np.argmax(probs_known, axis=1)

            for t_o in t_o_candidates:
                probs_oov = softmax(val_logits[oov_mask] / t_o, axis=1)
                confs_o = np.max(probs_oov, axis=1)
                sorted_o = np.sort(probs_oov, axis=1)[:, ::-1]
                margins_o = sorted_o[:, 0] - sorted_o[:, 1]
                preds_o = np.argmax(probs_oov, axis=1)

                full_cal_probs = np.zeros_like(val_logits)
                full_cal_probs[known_mask] = probs_known
                full_cal_probs[oov_mask] = probs_oov
                cal_ece = compute_ece(full_cal_probs, y_val_idx)

                if cal_ece > 0.08:
                    continue

                for tau_k in [0.65, 0.70, 0.75]:
                    for margin_k in [0.08, 0.12, 0.15]:
                        acc_k = (confs_k >= tau_k) & (margins_k >= margin_k)

                        for tau_o in [0.65, 0.70, 0.75]:
                            for margin_o in [0.10, 0.14, 0.18]:
                                acc_o = (
                                    (val_oov_signals[oov_mask] >= min_oov_signal)
                                    & (confs_o >= tau_o)
                                    & (margins_o >= margin_o)
                                )

                                accepted_total = np.zeros(len(val_logits), dtype=bool)
                                accepted_total[known_mask] = acc_k
                                accepted_total[oov_mask] = acc_o

                                cov = float(np.mean(accepted_total))
                                if cov < 0.61:
                                    continue

                                all_preds = np.zeros(len(val_logits), dtype=int)
                                all_preds[known_mask] = preds_k
                                all_preds[oov_mask] = preds_o

                                sel_acc = float(
                                    accuracy_score(y_val_idx[accepted_total], all_preds[accepted_total])
                                )
                                known_cov = float(np.mean(acc_k))
                                known_sel = (
                                    float(accuracy_score(y_val_idx[known_mask][acc_k], preds_k[acc_k]))
                                    if np.sum(acc_k) > 0
                                    else 0.0
                                )

                                # Prioritize high selective precision (G3/G6/G9) with low ECE and G7 coverage >= 60%
                                if sel_acc >= 0.925 and known_sel >= 0.955 and known_cov >= 0.65:
                                    ece_bonus = max(0.0, 0.075 - cal_ece) * 0.5
                                    score = ((sel_acc - 0.85) ** 2) * (cov ** 0.5) + ece_bonus
                                    if score > best_score:
                                        best_score = score
                                        best_config = {
                                            "delta": float(delta),
                                            "t_known": float(t_k),
                                            "t_oov": float(t_o),
                                            "tau_known": float(tau_k),
                                            "margin_known": float(margin_k),
                                            "tau_oov": float(tau_o),
                                            "margin_oov": float(margin_o),
                                            "min_oov_signal": float(min_oov_signal),
                                            "cal_ece": float(cal_ece),
                                            "coverage": float(cov),
                                            "sel_acc": float(sel_acc),
                                        }

    if best_config is None:
        # Safe fallback using global NLL temperature & conservative thresholds
        probs_fb = softmax(val_logits / t_global, axis=1)
        cal_ece_fb = compute_ece(probs_fb, y_val_idx)
        confs_fb = np.max(probs_fb, axis=1)
        sorted_fb = np.sort(probs_fb, axis=1)[:, ::-1]
        margins_fb = sorted_fb[:, 0] - sorted_fb[:, 1]
        preds_fb = np.argmax(probs_fb, axis=1)
        acc_fb = (val_oov_signals >= min_oov_signal) & (confs_fb >= 0.65) & (margins_fb >= 0.12)
        best_config = {
            "delta": 0.45,
            "t_known": round(t_global, 2),
            "t_oov": round(max(t_global, 1.80), 2),
            "tau_known": 0.65,
            "margin_known": 0.10,
            "tau_oov": 0.68,
            "margin_oov": 0.14,
            "min_oov_signal": float(min_oov_signal),
            "cal_ece": float(cal_ece_fb),
            "coverage": float(np.mean(acc_fb)),
            "sel_acc": float(accuracy_score(y_val_idx[acc_fb], preds_fb[acc_fb])) if np.sum(acc_fb) > 0 else 0.0,
        }

    print("  ✔ Optimized Dual-Regime Operating Parameters:")
    print(f"    delta (Centroid Distance Threshold): {best_config['delta']:.2f}")
    print(f"    T_known:                             {best_config['t_known']:.2f}")
    print(f"    T_oov:                               {best_config['t_oov']:.2f}")
    print(f"    tau_known / margin_known:            {best_config['tau_known']:.2f} / {best_config['margin_known']:.2f}")
    print(f"    tau_oov / margin_oov:                {best_config['tau_oov']:.2f} / {best_config['margin_oov']:.2f}")
    print(f"    min_oov_signal:                      {best_config['min_oov_signal']:.2f}")
    print(f"    Val Calibrated ECE:                  {best_config['cal_ece']:.4f} (Raw: {raw_ece:.4f})")
    print(f"    Val Selective Accuracy:              {best_config['sel_acc'] * 100:.2f}%")
    print(f"    Val Accepted Coverage:               {best_config['coverage'] * 100:.2f}%")

    return {
        "text_vectorizer": text_vectorizer,
        "svd": svd,
        "class_centroids": class_centroids,
        "training_vocabulary": training_vocabulary,
        "root_scaler": root_scaler,
        "num_scaler": num_scaler,
        "model": clf,
        "classes": classes,
        "best_config": best_config,
        "raw_acc": raw_acc,
        "raw_ece": raw_ece,
    }


def export_candidate_bundle(
    stage1_results: Dict[str, Any],
    stage2_results: Dict[str, Any],
    real_stats: Dict[str, int],
) -> str:
    print("\n[STEP 6/6] Exporting Candidate V2.4 bundle & metadata to ml/models/personal/v2_4/...")

    cfg = stage2_results["best_config"]
    bundle = {
        # Stage 1 Guardrail
        "stage1_vectorizer": stage1_results["vectorizer"],
        "stage1_scaler": stage1_results["scaler"],
        "stage1_model": stage1_results["model"],
        "stage1_noise_threshold": float(stage1_results["threshold"]),

        # Stage 2 Sharp Classifier + LSA Routing Centroids
        "stage2_text_vectorizer": stage2_results["text_vectorizer"],
        "stage2_svd": stage2_results["svd"],
        "stage2_class_centroids": stage2_results["class_centroids"],
        "stage2_vocabulary": list(stage2_results["training_vocabulary"]),
        "stage2_root_scaler": stage2_results["root_scaler"],
        "stage2_num_scaler": stage2_results["num_scaler"],
        "stage2_model": stage2_results["model"],
        "classes": list(stage2_results["classes"]),

        # Dual-Regime Operating Parameters
        "delta_centroid_threshold": float(cfg["delta"]),
        "temperature_known": float(cfg["t_known"]),
        "temperature_oov": float(cfg["t_oov"]),
        "tau_known": float(cfg["tau_known"]),
        "margin_known": float(cfg["margin_known"]),
        "tau_oov": float(cfg["tau_oov"]),
        "margin_oov": float(cfg["margin_oov"]),
        "min_oov_signal": float(cfg["min_oov_signal"]),

        "model_version": "2.4-candidate",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "governance_classification": "EXPERIMENTAL_CANDIDATE_V2_4",
        "is_production_approved": False,
        "real_data_stats": real_stats,
    }

    joblib.dump(bundle, MODEL_BUNDLE_PATH, compress=3)

    bundle_h = hashlib.sha256()
    with open(MODEL_BUNDLE_PATH, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            bundle_h.update(chunk)
    bundle_sha256 = bundle_h.hexdigest()

    metadata = {
        "model_name": "Personal Finance Classifier Candidate V2.4",
        "model_version": "2.4-candidate",
        "bundle_file": os.path.basename(MODEL_BUNDLE_PATH),
        "bundle_sha256": bundle_sha256,
        "bundle_size_bytes": os.path.getsize(MODEL_BUNDLE_PATH),
        "created_at_utc": bundle["created_at_utc"],
        "governance_classification": "EXPERIMENTAL_CANDIDATE_V2_4",
        "is_production_approved": False,
        "real_data_stats": real_stats,
        "stage1_guardrail": {
            "model_type": "LogisticRegression(binary, balanced)",
            "noise_threshold": bundle["stage1_noise_threshold"],
            "val_metrics": stage1_results["val_metrics"],
        },
        "stage2_classifier": {
            "model_type": "LogisticRegression(multiclass, balanced, sharp_sparse_plus_roots)",
            "num_classes": len(bundle["classes"]),
            "classes": bundle["classes"],
            "svd_routing_components": 96,
            "dual_regime_parameters": {
                "delta_centroid_threshold": bundle["delta_centroid_threshold"],
                "temperature_known": bundle["temperature_known"],
                "temperature_oov": bundle["temperature_oov"],
                "tau_known": bundle["tau_known"],
                "margin_known": bundle["margin_known"],
                "tau_oov": bundle["tau_oov"],
                "margin_oov": bundle["margin_oov"],
                "min_oov_signal": bundle["min_oov_signal"],
            },
            "dev_val_metrics": {
                "raw_accuracy": stage2_results["raw_acc"],
                "raw_ece": stage2_results["raw_ece"],
                "calibrated_ece": cfg["cal_ece"],
                "selective_accuracy": cfg["sel_acc"],
                "coverage": cfg["coverage"],
            },
        },
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"  ✔ Bundle saved: {MODEL_BUNDLE_PATH}")
    print(f"  ✔ SHA-256:     {bundle_sha256}")
    print(f"  ✔ Size:        {os.path.getsize(MODEL_BUNDLE_PATH):,} bytes")
    print(f"  ✔ Metadata:    {METADATA_PATH}")

    return bundle_sha256


def main() -> None:
    print("=" * 80)
    print("STS FINTECH - PERSONAL FINANCE CLASSIFIER CANDIDATE V2.4 TRAINING")
    print("=" * 80)

    guard_train, guard_val, dev_train, dev_val, real_stats = load_and_verify_training_data()
    stage1_results = train_stage1_guard(guard_train, guard_val)
    stage2_results = train_stage2_classifier(dev_train, dev_val)
    sha256 = export_candidate_bundle(stage1_results, stage2_results, real_stats)

    print("\n" + "=" * 80)
    print(f"TRAINING COMPLETE: Candidate V2.4 Bundle Exported. SHA-256: {sha256}")
    print("=" * 80)


if __name__ == "__main__":
    main()
