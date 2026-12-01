"""
STS FINTECH - MILESTONE 2 - PHASE 3.1
Read-Only Offline PII-Stripped Personal Ledger Exporter

Connects in strictly READ ONLY transaction mode to the local PostgreSQL database
(DATABASE_URL or fallback to ../ExpenseTrack1/.env), extracts verified rows from
the `segregation` table without ever selecting user/wallet/record IDs, scrubs all
PII using the Phase 2.7 regex suite, maps categories direction-safely into the
19-class V2.2 canonical taxonomy, deduplicates, and writes an anonymized local CSV
under gitignored `ml/data/personal/real/`.

Strict Governance & Privacy Invariants:
1. Never selects `id`, `user_id`, `wallet_id`, or `associated_wallet`.
2. Never logs raw transaction narratives, descriptions, or PII to stdout/stderr.
3. Enforces `assert_no_blind_path()` so `/blind/` directories are never accessed.
4. Runs a post-write verification pass ensuring zero PII tokens or forbidden columns.
"""

import os
import sys
import re
import csv
from collections import Counter
from typing import Optional, Tuple, Dict, List
import psycopg2

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ML_DIR = os.path.dirname(SCRIPT_DIR)
BASE_DIR = os.path.dirname(ML_DIR)

OUTPUT_DIR = os.path.join(ML_DIR, "data", "personal", "real")
OUTPUT_CSV_PATH = os.path.join(OUTPUT_DIR, "verified_personal_ledger_anonymized.csv")
DEFAULT_ENV_PATH = os.path.join(os.path.dirname(BASE_DIR), "ExpenseTrack1", ".env")

ELIGIBLE_LEDGER_TYPES = (
    "fixed_expense",
    "additional_expense",
    "bill",
    "fixed_income",
    "additional_income",
)

EXPENSE_TYPES = {"fixed_expense", "additional_expense", "bill"}
INCOME_TYPES = {"fixed_income", "additional_income"}

CANONICAL_EXPENSE_CLASSES = {
    "food & dining": "Food & Dining",
    "groceries": "Groceries",
    "transportation": "Transportation",
    "shopping": "Shopping",
    "utilities": "Utilities",
    "entertainment": "Entertainment",
    "housing": "Housing",
    "healthcare": "Healthcare",
    "subscriptions": "Subscriptions",
    "travel": "Travel",
    "financial services": "Financial Services",
    "education": "Education",
    "other expenses": "Other Expenses",
}

CANONICAL_INCOME_CLASSES = {
    "salary": "Salary",
    "freelance & consulting": "Freelance & Consulting",
    "investment returns": "Investment Returns",
    "business income": "Business Income",
    "rental income": "Rental Income",
    "other income": "Other Income",
}

# Frontend-to-canonical mappings (direction-safe)
FRONTEND_TO_CANONICAL_EXPENSE = {
    **CANONICAL_EXPENSE_CLASSES,
    "software subscription": "Subscriptions",
    "office rent": "Housing",
    "utilities & bills": "Utilities",
    "legal & compliance": "Financial Services",
    "infrastructure & cloud": "Subscriptions",
    "general": "Other Expenses",
}

FRONTEND_TO_CANONICAL_INCOME = {
    **CANONICAL_INCOME_CLASSES,
    "consulting": "Freelance & Consulting",
    "retainer": "Business Income",
    "investment & yield": "Investment Returns",
    "general": "Other Income",
}

TRAVEL_KEYWORD_REGEX = re.compile(
    r"\b(?:flight|airline|indigo|air\s*india|vistara|hotel|resort|holiday|makemytrip|goibibo|yatra|irctc|train|outstation|stay|booking\.com|airbnb)\b",
    re.IGNORECASE,
)

# Defense-in-depth PII redaction patterns matching ExpenseTrack1/routes/aiMicroservice.routes.js
EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
UPI_REGEX = re.compile(r"\b[a-zA-Z0-9.\-_]{2,64}@[a-zA-Z]{2,64}\b")
PHONE_REGEX = re.compile(r"(?:\+91[\-\s]?)?[6-9]\d{9}\b")
CARD_REF_REGEX = re.compile(
    r"\b(?:card\s*(?:ending\s*(?:in\s*)?|no\.?\s*|number\s*)?|xxxx[\-\s]*)"
    r"(?:\d{4}[\-\s]?\d{4}[\-\s]?\d{4}[\-\s]?\d{4}|\d{4}|[xX*]{4,12}[\-\s]?\d{4})\b",
    re.IGNORECASE,
)
FULL_CARD_REGEX = re.compile(r"\b\d{4}[\-\s]?\d{4}[\-\s]?\d{4}[\-\s]?\d{4}\b")
ACCOUNT_REGEX = re.compile(r"\b(?:acc(?:ount)?[\s#:\-]*)?\d{9,18}\b", re.IGNORECASE)

PLACEHOLDER_ONLY_REGEX = re.compile(r"\[(?:EMAIL|UPI|PHONE|CARD|ACCT)\]")

CSV_FIELDNAMES = [
    "synthetic_transaction_id",
    "transaction_direction",
    "ground_truth_category",
    "amount_inr",
    "description",
    "transaction_date",
    "merchant_family_id",
    "partition_split",
    "is_synthetic_marker",
    "data_version",
]

FORBIDDEN_COLUMNS = {"id", "user_id", "userid", "wallet_id", "associated_wallet"}


def assert_no_blind_path(path: str) -> None:
    normalized = os.path.normpath(path).replace("\\", "/")
    assert "/blind/" not in normalized, (
        f"Governance Violation: Export utility attempted to access blind path: {path}"
    )


def resolve_database_url() -> str:
    env_url = os.environ.get("DATABASE_URL", "").strip()
    if env_url:
        return env_url

    if os.path.exists(DEFAULT_ENV_PATH):
        with open(DEFAULT_ENV_PATH, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                if stripped.startswith("DATABASE_URL="):
                    val = stripped.split("=", 1)[1].strip()
                    if (val.startswith('"') and val.endswith('"')) or (
                        val.startswith("'") and val.endswith("'")
                    ):
                        val = val[1:-1]
                    if val:
                        return val

    raise RuntimeError(
        "DATABASE_URL is not set in environment and could not be resolved from ../ExpenseTrack1/.env."
    )


def strip_pii_from_description(raw_text: str) -> str:
    if not isinstance(raw_text, str):
        return ""
    text = raw_text
    text = EMAIL_REGEX.sub("[EMAIL]", text)
    text = UPI_REGEX.sub("[UPI]", text)
    text = PHONE_REGEX.sub("[PHONE]", text)
    text = CARD_REF_REGEX.sub("[CARD]", text)
    text = FULL_CARD_REGEX.sub("[CARD]", text)
    text = ACCOUNT_REGEX.sub("[ACCT]", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:500]


def combine_narrative(name: Optional[str], description: Optional[str]) -> str:
    n = (name or "").strip()
    d = (description or "").strip()
    if n and d:
        if n.lower() in d.lower():
            return d
        if d.lower() in n.lower():
            return n
        return f"{n} - {d}"
    return n or d


def map_ledger_category(
    raw_category: Optional[str],
    direction: str,
    sanitized_narrative: str,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Maps a segregation row category into the 19-class canonical taxonomy.
    Returns (canonical_category, skip_reason).
    """
    norm = (raw_category or "").strip().lower()
    if not norm:
        return ("Other Income" if direction == "income" else "Other Expenses"), None

    if direction == "income":
        if norm in FRONTEND_TO_CANONICAL_INCOME:
            return FRONTEND_TO_CANONICAL_INCOME[norm], None
        if norm in FRONTEND_TO_CANONICAL_EXPENSE and norm != "general":
            return None, "DIRECTION_CATEGORY_MISMATCH"
        return None, "UNMAPPABLE_CATEGORY"

    # direction == "expense"
    if norm == "operations & travel":
        if TRAVEL_KEYWORD_REGEX.search(sanitized_narrative):
            return "Travel", None
        return "Transportation", None

    if norm in FRONTEND_TO_CANONICAL_EXPENSE:
        return FRONTEND_TO_CANONICAL_EXPENSE[norm], None
    if norm in FRONTEND_TO_CANONICAL_INCOME and norm != "general":
        return None, "DIRECTION_CATEGORY_MISMATCH"
    return None, "UNMAPPABLE_CATEGORY"


def verify_exported_csv(csv_path: str) -> None:
    """Post-write verification ensuring zero PII tokens and zero forbidden columns."""
    assert_no_blind_path(csv_path)
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        headers = {h.strip().lower() for h in (reader.fieldnames or [])}
        overlap = headers.intersection(FORBIDDEN_COLUMNS)
        assert not overlap, f"Privacy Violation: Forbidden columns present: {overlap}"

        valid_cats = set(CANONICAL_EXPENSE_CLASSES.values()) | set(CANONICAL_INCOME_CLASSES.values())
        for row in reader:
            desc = row.get("description", "")
            assert not EMAIL_REGEX.search(desc), "Post-write audit detected residual email pattern"
            assert not UPI_REGEX.search(desc), "Post-write audit detected residual UPI VPA pattern"
            assert not PHONE_REGEX.search(desc), "Post-write audit detected residual phone pattern"
            assert not FULL_CARD_REGEX.search(desc), "Post-write audit detected residual card pattern"
            assert not ACCOUNT_REGEX.search(desc), "Post-write audit detected residual account pattern"
            assert row.get("ground_truth_category") in valid_cats, (
                f"Invalid canonical category written: {row.get('ground_truth_category')}"
            )
            direction = row.get("transaction_direction")
            if direction == "income":
                assert row["ground_truth_category"] in CANONICAL_INCOME_CLASSES.values()
            elif direction == "expense":
                assert row["ground_truth_category"] in CANONICAL_EXPENSE_CLASSES.values()
            else:
                raise AssertionError(f"Invalid transaction_direction: {direction}")


def export_verified_ledger() -> Dict[str, object]:
    assert_no_blind_path(OUTPUT_CSV_PATH)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    db_url = resolve_database_url()
    conn = psycopg2.connect(db_url)
    conn.set_session(readonly=True, autocommit=False)

    stats = Counter()
    class_counts = Counter()
    seen_dedup_keys = set()
    exported_rows: List[Dict[str, object]] = []

    query = """
        SELECT name, description, category, type, amount, date
        FROM segregation
        WHERE amount > 0
          AND type IN ('fixed_expense', 'additional_expense', 'bill', 'fixed_income', 'additional_income')
        ORDER BY date ASC, name ASC;
    """

    try:
        with conn.cursor() as cur:
            cur.execute("SET TRANSACTION READ ONLY;")
            cur.execute(query)
            rows = cur.fetchall()
            stats["fetched_rows"] = len(rows)

            for name, description, category, tx_type, amount, tx_date in rows:
                clean_type = (tx_type or "").strip().lower()
                if clean_type in EXPENSE_TYPES:
                    direction = "expense"
                elif clean_type in INCOME_TYPES:
                    direction = "income"
                else:
                    stats["skipped_invalid_type"] += 1
                    continue

                try:
                    amt_val = round(float(amount), 2)
                except (TypeError, ValueError):
                    stats["skipped_invalid_amount"] += 1
                    continue
                if amt_val < 1.0 or amt_val > 10000000.0:
                    stats["skipped_out_of_bounds_amount"] += 1
                    continue

                raw_narrative = combine_narrative(name, description)
                sanitized_desc = strip_pii_from_description(raw_narrative)

                non_placeholder = PLACEHOLDER_ONLY_REGEX.sub("", sanitized_desc)
                alnum_chars = re.findall(r"[A-Za-z0-9]", non_placeholder)
                if len(alnum_chars) < 2:
                    stats["skipped_empty_after_redaction"] += 1
                    continue

                canonical_cat, skip_reason = map_ledger_category(category, direction, sanitized_desc)
                if skip_reason:
                    stats[f"skipped_{skip_reason.lower()}"] += 1
                    continue

                dedup_key = (sanitized_desc.lower(), amt_val, direction, canonical_cat)
                if dedup_key in seen_dedup_keys:
                    stats["deduplicated_duplicates"] += 1
                    continue
                seen_dedup_keys.add(dedup_key)

                date_str = tx_date.strftime("%Y-%m-%d") if hasattr(tx_date, "strftime") else str(tx_date or "")[:10]
                row_idx = len(exported_rows) + 1
                exported_rows.append(
                    {
                        "synthetic_transaction_id": f"REAL_{row_idx:06d}",
                        "transaction_direction": direction,
                        "ground_truth_category": canonical_cat,
                        "amount_inr": f"{amt_val:.2f}",
                        "description": sanitized_desc,
                        "transaction_date": date_str,
                        "merchant_family_id": "real_ledger",
                        "partition_split": "real_verified",
                        "is_synthetic_marker": 0,
                        "data_version": "real_ledger_1.0",
                    }
                )
                class_counts[canonical_cat] += 1

        conn.rollback()
    finally:
        conn.close()

    with open(OUTPUT_CSV_PATH, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        writer.writerows(exported_rows)

    verify_exported_csv(OUTPUT_CSV_PATH)
    stats["exported_rows"] = len(exported_rows)

    return {
        "output_path": OUTPUT_CSV_PATH,
        "stats": dict(stats),
        "class_counts": dict(sorted(class_counts.items())),
    }


def main() -> None:
    print("=" * 80)
    print("STS FINTECH - PHASE 3.1: READ-ONLY PII-STRIPPED LEDGER EXPORT")
    print("=" * 80)
    result = export_verified_ledger()
    s = result["stats"]
    print(f"  Output Path:             {result['output_path']}")
    print(f"  Fetched Eligible Rows:   {s.get('fetched_rows', 0)}")
    print(f"  Exported Clean Rows:     {s.get('exported_rows', 0)}")
    print(f"  Deduplicated Rows:       {s.get('deduplicated_duplicates', 0)}")
    skipped_keys = [k for k in sorted(s.keys()) if k.startswith("skipped_")]
    if skipped_keys:
        for k in skipped_keys:
            print(f"  Quarantined ({k}): {s[k]}")
    else:
        print("  Quarantined Rows:        0")
    print(f"  Canonical Classes Found: {len(result['class_counts'])}")
    print("  Post-Write PII Audit:    PASSED (0 residual PII tokens, 0 forbidden columns)")


if __name__ == "__main__":
    main()
