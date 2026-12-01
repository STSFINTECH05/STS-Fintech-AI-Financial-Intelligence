"""
STS FINTECH - MILESTONE 2 - STEP 7.4B-3 / PHASE 4.2D.2
Synthetic Dataset Remediation & Generation for Personal Finance Classifier V2.1

Corrects content-label conflicts and directional narrative errors identified in Phase 4.2D.1:
1. Reconciles all 1,500 original Other Income records from V2.
2. Extracts 382 conflicted records (50 tax refund, 111 security deposit return,
   100 LIC policy maturity, 121 PF settlement) into a standalone Abstention Review dataset:
   `ml/data/personal/v2_1/personal_v2_1_abstention_review.csv` with explicit reason codes.
3. Generates 85,000 clean, supervised V2.1 records with 100% directional polarity consistency:
   - Debit markers (DR, DEBIT, OUTGOING, AUTOPAY DEBIT, POS DEBIT, NEFT DR, NACH DR, ACH DR)
     are strictly constrained to 'expense' transactions.
   - Credit markers (CR, CREDIT, INWARD, ACH CR, NEFT CR, RTGS INWARD, NACH CR)
     are strictly constrained to 'income' transactions.
   - Zero contradictory mixed debit/credit descriptions.
4. Maintains exact 19-class canonical taxonomy and exact target record distributions.
5. Replaces removed Other Income records with valid, unambiguous residual income sources
   (referral bonuses, survey rewards, cashback portal rewards, utility incentives).
6. Preserves the 1,000-case adversarial challenge suite in a separate file.
7. Explicitly documents simulated future dates (> 2026-11-23) in Q4 OOT test.
8. Fully deterministic and reproducible with GLOBAL_SEED = 42.
"""

import os
import sys
import json
import random
import hashlib
import datetime
from typing import List, Dict, Any, Tuple, Set
import pandas as pd
import numpy as np

# Ensure project root is in sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# Import base merchant catalog and targets from V2 generator to ensure exact alignment
from ml.training.generate_personal_data_v2 import (
    MERCHANT_FAMILIES as BASE_MERCHANT_FAMILIES,
    EXPENSE_TARGETS,
    INCOME_TARGETS,
    BANKS
)

GLOBAL_SEED = 42
DATA_GEN_VERSION = "2.1.0"

# Target output directories
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))
OUTPUT_DIR = os.path.join(BASE_DIR, "ml", "data", "personal", "v2_1")
V2_DIR = os.path.join(BASE_DIR, "ml", "data", "personal", "v2")
MANIFEST_PATH = os.path.join(OUTPUT_DIR, "dataset_manifest_v2_1.json")

TOTAL_EXPENSE = sum(EXPENSE_TARGETS.values())  # 69,000
TOTAL_INCOME = sum(INCOME_TARGETS.values())    # 16,000
TOTAL_RECORDS = TOTAL_EXPENSE + TOTAL_INCOME    # 85,000
assert TOTAL_RECORDS == 85000, f"Expected 85,000 total records, got {TOTAL_RECORDS}"
assert len(EXPENSE_TARGETS) + len(INCOME_TARGETS) == 19, "Expected exactly 19 canonical classes"

# -----------------------------------------------------------------------------
# 2. REMEDIATED MERCHANT FAMILY DIRECTORY
# -----------------------------------------------------------------------------
# Build V2.1 merchant families: 13 Expense + 5 Income identical to V2.
# For Other Income: remove the 4 conflicted families and add 4 valid residual income families.
MERCHANT_FAMILIES: Dict[str, List[Dict[str, Any]]] = {
    k: list(v) for k, v in BASE_MERCHANT_FAMILIES.items() if k != "Other Income"
}

CONFLICTED_OTHER_INCOME_FAMILIES = {
    "mf_itr_refund",
    "mf_security_return",
    "mf_lic_maturity",
    "mf_pf_settlement"
}

remediated_other_income = [
    dict(f) for f in BASE_MERCHANT_FAMILIES["Other Income"]
    if f["family_id"] not in CONFLICTED_OTHER_INCOME_FAMILIES
]
assert len(remediated_other_income) == 11, f"Expected 11 retained families, got {len(remediated_other_income)}"

# Add 4 replacement families representing valid, unambiguous residual income
replacement_families: List[Dict[str, Any]] = [
    {
        "family_id": "mf_referral_bonus",
        "name": "App Referral Bonus",
        "aliases": ["APP REFERRAL BONUS CREDIT", "REFERRAL REWARD WON", "INVITE FRIEND CASH BONUS", "PHONEPE REFERRAL BONUS"],
        "amt": (50, 1500)
    },
    {
        "family_id": "mf_survey_earnings",
        "name": "Online Survey Rewards",
        "aliases": ["SURVEY REWARD INFLOW", "OPINION SURVEY REWARD CR", "GOOGLE OPINION REWARDS CR", "MARKET RESEARCH PARTICIPANT CR"],
        "amt": (25, 1000)
    },
    {
        "family_id": "mf_cashback_portal",
        "name": "CashKaro Cashback Portal",
        "aliases": ["CASHKARO CASHBACK CREDIT", "POURING POUNDS CASHBACK", "EARNKARO CASHBACK PAYMENT", "GO PAISA CASHBACK CR"],
        "amt": (100, 3500)
    },
    {
        "family_id": "mf_utility_incentive",
        "name": "Utility Bill Incentive",
        "aliases": ["ELECTRICITY REBATE INCENTIVE CR", "SOLAR ROOFTOP NET METERING CR", "GREEN POWER REBATE CREDIT", "DISCOM SOLAR INCENTIVE"],
        "amt": (250, 4500)
    }
]
remediated_other_income.extend(replacement_families)
assert len(remediated_other_income) == 15, f"Expected 15 Other Income families, got {len(remediated_other_income)}"
MERCHANT_FAMILIES["Other Income"] = remediated_other_income

for cat, fams in MERCHANT_FAMILIES.items():
    assert len(fams) >= 15, f"Category '{cat}' has {len(fams)} families (minimum 15 required)"

# -----------------------------------------------------------------------------
# 3. DIRECTION-CONDITIONED NARRATIVE TEMPLATES
# -----------------------------------------------------------------------------
# Guarantees 100% directional polarity consistency:
# - Expense debit: DR, DEBIT, OUTGOING or debit-side notation. NEVER CR, CREDIT, INWARD.
# - Income credit: CR, CREDIT, INWARD or credit-side notation. NEVER DR, DEBIT, OUTGOING.
# - Partition disjointness:
#   Train starts with 'tf_tr_'
#   Val starts with 'tf_val_'
#   Unseen Test starts with 'tf_test_'
#   OOT Test starts with 'tf_oot_'

PARTITION_TEMPLATES_EXPENSE: Dict[str, List[Tuple[str, str]]] = {
    "train": [
        ("tf_tr_neft_dr_01", "NEFT DR-{merchant}-{rrn}"),
        ("tf_tr_pos_dr_01", "POS DEBIT: {merchant} TRANS ID {rrn}"),
        ("tf_tr_pos_01", "POS {merchant} BLR {date} {card}"),
        ("tf_tr_ecom_01", "E-COMMERCE PUR/{merchant}/{rrn}"),
        ("tf_tr_ecom_dr_01", "VISA DEBIT* {merchant} {rrn}"),
        ("tf_tr_autopay_01", "AUTOPAY DEBIT: {merchant} REF#{rrn}"),
        ("tf_tr_raw_pur_01", "PURCHASE AT {merchant} TXN#{rrn}"),
        ("tf_tr_upi_pay_01", "Paid to {merchant} via UPI ref {rrn}"),
        ("tf_tr_upi_01", "UPI/{merchant}/{rrn}/PAYMENT"),
        ("tf_tr_upi_02", "UPI/{merchant}/{rrn}"),
        ("tf_tr_imps_01", "IMPS/{rrn}/{merchant}/TRF"),
        ("tf_tr_raw_01", "{merchant} REF#{rrn}")
    ],
    "val": [
        ("tf_val_bank_dr_01", "ACH DR {merchant} CORP {rrn}"),
        ("tf_val_pos_01", "POS/{merchant}/MUMBAI/{card} REF#{rrn}"),
        ("tf_val_mandate_01", "E-MANDATE/{merchant}/SUB/{rrn}"),
        ("tf_val_upi_01", "UPI-P2M-{merchant}-{rrn}"),
        ("tf_val_raw_01", "PAYMENT TO {merchant} REF {rrn}")
    ],
    "unseen_test": [
        ("tf_test_pos_dr_01", "RUPAY DEBIT PUR-{merchant}-{rrn}"),
        ("tf_test_mandate_01", "SI {merchant} MONTHLY BILL #{rrn}"),
        ("tf_test_bank_dr_01", "RTGS OUTWARD/{merchant}/{rrn}"),
        ("tf_test_upi_01", "UPI/{merchant}@{bank}/{rrn}/Txn"),
        ("tf_test_raw_01", "{merchant} ORDER #{rrn}")
    ],
    "oot_test": [
        ("tf_oot_bank_dr_01", "NACH DR {merchant} MANDATE {rrn}"),
        ("tf_oot_bbps_01", "BBPS PAYMENT TO {merchant} REF {rrn}"),
        ("tf_oot_card_01", "E-COM PUR/{merchant}/{rrn} {card}"),
        ("tf_oot_upi_01", "{merchant} /UPI/{rrn}/Payment"),
        ("tf_oot_upi_02", "UPI/P2M/{rrn}/{merchant}/Order")
    ]
}

PARTITION_TEMPLATES_INCOME: Dict[str, List[Tuple[str, str]]] = {
    "train": [
        ("tf_tr_neft_cr_01", "NEFT CR-{merchant}-{rrn}"),
        ("tf_tr_upi_cr_01", "{merchant} UPI/CR/{rrn}"),
        ("tf_tr_upi_inc_01", "UPI/{merchant}/{rrn}/CREDIT"),
        ("tf_tr_imps_cr_01", "IMPS CR/{rrn}/{merchant}/PAYOUT"),
        ("tf_tr_ach_cr_01", "ACH CR-{merchant}-{rrn}"),
        ("tf_tr_upi_02", "UPI/{merchant}/{rrn}"),
        ("tf_tr_imps_01", "IMPS/{rrn}/{merchant}/TRF"),
        ("tf_tr_raw_01", "{merchant} REF#{rrn}")
    ],
    "val": [
        ("tf_val_bank_cr_01", "ACH CR {merchant} CORP {rrn}"),
        ("tf_val_upi_cr_01", "UPI-P2P-{merchant}-CREDIT-{rrn}"),
        ("tf_val_mandate_cr_01", "ECS CR/{merchant}/SETTLE/{rrn}"),
        ("tf_val_raw_cr_01", "RECEIVED FROM {merchant} REF {rrn}"),
        ("tf_val_raw_02", "{merchant} SETTLEMENT REF#{rrn}")
    ],
    "unseen_test": [
        ("tf_test_bank_cr_01", "RTGS INWARD/{merchant}/{rrn}"),
        ("tf_test_upi_cr_01", "UPI INWARD/{merchant}@{bank}/{rrn}/Credit"),
        ("tf_test_mandate_cr_01", "SI CR {merchant} DISBURSEMENT #{rrn}"),
        ("tf_test_pos_cr_01", "RUPAY CREDIT SETTLE-{merchant}-{rrn}"),
        ("tf_test_raw_cr_01", "{merchant} DISBURSEMENT #{rrn}")
    ],
    "oot_test": [
        ("tf_oot_bank_cr_01", "NACH CR {merchant} DIRECT {rrn}"),
        ("tf_oot_bbps_cr_01", "BBPS SETTLEMENT FROM {merchant} REF {rrn}"),
        ("tf_oot_card_cr_01", "CARD SETTLEMENT/{merchant}/{rrn} {card}"),
        ("tf_oot_upi_cr_01", "{merchant} /UPI/{rrn}/Credit"),
        ("tf_oot_upi_cr_02", "UPI/P2M/{rrn}/{merchant}/Payout")
    ]
}


def generate_rrn(rng: random.Random) -> str:
    """Generates a realistic 12-digit UPI / banking reference number."""
    return f"{rng.randint(100000000000, 999999999999)}"


def generate_card_mask(rng: random.Random) -> str:
    """Generates a masked card suffix (e.g., XX4912 or *8021)."""
    prefix = rng.choice(["XX", "*", "X-"])
    digits = rng.randint(1000, 9999)
    return f"{prefix}{digits}"


def apply_casing_and_noise(text: str, rng: random.Random) -> str:
    """Applies realistic banking casing and whitespace noise."""
    case_style = rng.choice(["upper", "upper", "title", "mixed", "lower"])
    if case_style == "upper":
        text = text.upper()
    elif case_style == "title":
        text = text.title()
    elif case_style == "lower":
        text = text.lower()
    if rng.random() < 0.05:
        tag = rng.choice(["/SUCCESS", " OK", "-COMPLETED", "/APPROVED"])
        text += tag
    return text.strip()


def generate_random_date(start_date: datetime.date, end_date: datetime.date, rng: random.Random) -> str:
    """Generates an ISO date YYYY-MM-DD uniformly between start_date and end_date."""
    delta = (end_date - start_date).days
    random_days = rng.randint(0, delta)
    d = start_date + datetime.timedelta(days=random_days)
    return d.isoformat()


# -----------------------------------------------------------------------------
# 4. DISJOINT MERCHANT PARTITIONING
# -----------------------------------------------------------------------------
def partition_merchant_families(
    catalog: Dict[str, List[Dict[str, Any]]],
    rng: random.Random
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[Dict[str, Any]]], Dict[str, List[Dict[str, Any]]]]:
    train_catalog = {}
    val_catalog = {}
    unseen_test_catalog = {}

    for cat, families in catalog.items():
        shuffled = list(families)
        rng.shuffle(shuffled)
        n = len(shuffled)
        assert n >= 15, f"Category '{cat}' must have at least 15 merchant families for disjoint splitting. Found {n}."

        n_unseen = max(3, int(n * 0.20))
        n_val = max(2, int(n * 0.15))
        n_train = n - n_unseen - n_val

        unseen_test_fams = shuffled[:n_unseen]
        val_fams = shuffled[n_unseen:n_unseen + n_val]
        train_fams = shuffled[n_unseen + n_val:]

        assert len(train_fams) >= 8, f"Too few train families for {cat}: {len(train_fams)}"
        assert len(val_fams) >= 2, f"Too few val families for {cat}: {len(val_fams)}"
        assert len(unseen_test_fams) >= 3, f"Too few unseen test families for {cat}: {len(unseen_test_fams)}"

        train_catalog[cat] = train_fams
        val_catalog[cat] = val_fams
        unseen_test_catalog[cat] = unseen_test_fams

    return train_catalog, val_catalog, unseen_test_catalog


# -----------------------------------------------------------------------------
# 5. SYNTHESIS ENGINE
# -----------------------------------------------------------------------------
def synthesize_record(
    txn_id: str,
    category: str,
    direction: str,
    merchant_family: Dict[str, Any],
    split_name: str,
    date_str: str,
    seen_narratives: Set[str],
    rng: random.Random
) -> Dict[str, Any]:
    alias = rng.choice(merchant_family["aliases"])
    if direction == "expense":
        tf_id, template = rng.choice(PARTITION_TEMPLATES_EXPENSE[split_name])
    else:
        tf_id, template = rng.choice(PARTITION_TEMPLATES_INCOME[split_name])

    rrn = generate_rrn(rng)
    card = generate_card_mask(rng)
    bank = rng.choice(BANKS)

    desc = template.format(
        merchant=alias,
        rrn=rrn,
        card=card,
        date=date_str,
        bank=bank
    )
    desc = apply_casing_and_noise(desc, rng)

    attempts = 0
    while desc.strip().lower() in seen_narratives and attempts < 10:
        rrn_new = generate_rrn(rng)
        desc = f"{desc} RRN{rrn_new}"
        attempts += 1
    seen_narratives.add(desc.strip().lower())

    min_amt, max_amt = merchant_family["amt"]
    base_amt = rng.uniform(min_amt, max_amt)
    if base_amt > 1000:
        amount = round(base_amt, 2 if rng.random() < 0.3 else 0)
    else:
        amount = round(base_amt, 2 if rng.random() < 0.5 else 0)

    if amount <= 0:
        amount = round(min_amt + 5.0, 2)

    return {
        "synthetic_transaction_id": txn_id,
        "transaction_direction": direction,
        "ground_truth_category": category,
        "amount_inr": float(amount),
        "description": desc[:500],
        "transaction_date": date_str,
        "merchant_id": f"M_{merchant_family['family_id'].upper()}",
        "merchant_family_id": merchant_family["family_id"],
        "template_family_id": tf_id,
        "partition_split": split_name,
        "is_synthetic_marker": 1,
        "data_version": DATA_GEN_VERSION
    }


def generate_partition_data(
    split_name: str,
    target_counts: Dict[str, int],
    catalog: Dict[str, List[Dict[str, Any]]],
    start_date: datetime.date,
    end_date: datetime.date,
    id_start: int,
    seen_narratives: Set[str],
    rng: random.Random
) -> Tuple[List[Dict[str, Any]], int]:
    records = []
    curr_id = id_start

    for cat, count in target_counts.items():
        direction = "expense" if cat in EXPENSE_TARGETS else "income"
        families = catalog[cat]

        for _ in range(count):
            txn_id = f"TXN_V2_1_{curr_id:06d}"
            mf = rng.choice(families)
            date_str = generate_random_date(start_date, end_date, rng)
            rec = synthesize_record(txn_id, cat, direction, mf, split_name, date_str, seen_narratives, rng)
            records.append(rec)
            curr_id += 1

    rng.shuffle(records)
    return records, curr_id


# -----------------------------------------------------------------------------
# 6. ADVERSARIAL & OOD CHALLENGE SUITE (1,000 Records, 5 Groups of 200)
# -----------------------------------------------------------------------------
def generate_adversarial_challenge_suite(id_start: int, seen_narratives: Set[str], rng: random.Random) -> List[Dict[str, Any]]:
    records = []
    curr_id = id_start
    start_date = datetime.date(2026, 1, 1)
    end_date = datetime.date(2026, 12, 31)

    def add_chal_desc(raw: str) -> str:
        clean = apply_casing_and_noise(raw, rng)
        attempts = 0
        while clean.strip().lower() in seen_narratives and attempts < 10:
            clean = f"{clean} #{rng.randint(1000, 9999)}"
            attempts += 1
        seen_narratives.add(clean.strip().lower())
        return clean

    # 1. Ambiguous P2P Transfers (200)
    p2p_first_names = ["Ramesh", "Suresh", "Priya", "Ananya", "Rahul", "Amit", "Vikram", "Sneha", "Pooja", "Deepak", "Rohan", "Neha", "Kavita", "Rajesh", "Sunil"]
    p2p_last_names = ["Kumar", "Sharma", "Verma", "Patel", "Reddy", "Nair", "Iyer", "Gupta", "Singh", "Joshi", "Das", "Rao"]
    p2p_reasons = ["Payment", "Settlement", "Dinner split", "Chai share", "Money sent", "Transfer", "Thanks", "Cab split", "Party share", "Loan return", "Settling bill"]

    for _ in range(200):
        name = f"{rng.choice(p2p_first_names)} {rng.choice(p2p_last_names)}"
        vpa = f"{name.lower().replace(' ', '.')}{rng.randint(10, 99)}@{rng.choice(BANKS)}"
        rrn = generate_rrn(rng)
        reason = rng.choice(p2p_reasons)
        fmt = rng.choice([
            f"UPI/P2P/{rrn}/{name}/{reason}",
            f"Transfer to {name} via UPI ref {rrn}",
            f"Sent money to {vpa} {reason}",
            f"UPI-{rrn}-{name}-{reason}",
            f"Paid to {name} {reason} {vpa}",
            f"P2P UPI transfer from {name} ref {rrn}"
        ])
        date_str = generate_random_date(start_date, end_date, rng)
        records.append({
            "synthetic_transaction_id": f"CHALLENGE_V2_1_{curr_id:04d}",
            "transaction_direction": rng.choice(["expense", "income"]),
            "ground_truth_category": "ABSTAIN",
            "expected_action": "ABSTAIN",
            "challenge_category": "AMBIGUOUS_P2P",
            "amount_inr": float(rng.randint(50, 8500)),
            "description": add_chal_desc(fmt),
            "transaction_date": date_str,
            "merchant_id": "CHALLENGE_P2P",
            "merchant_family_id": "mf_challenge_p2p",
            "template_family_id": "tf_challenge_p2p",
            "partition_split": "challenge",
            "is_synthetic_marker": 1,
            "data_version": DATA_GEN_VERSION
        })
        curr_id += 1

    # 2. Internal Own-Account Transfers (200)
    banks_list = ["HDFC", "ICICI", "SBI", "Axis Bank", "Kotak", "IndusInd"]
    acct_types = ["Savings A/c", "Current A/c", "Salary Account", "Overdraft A/c"]

    for _ in range(200):
        b1 = rng.choice(banks_list)
        b2 = rng.choice([b for b in banks_list if b != b1])
        acc1 = f"XX{rng.randint(1000, 9999)}"
        acc2 = f"XX{rng.randint(1000, 9999)}"
        fmt = rng.choice([
            f"Self transfer to own {b1} {rng.choice(acct_types)} {acc1}",
            f"Funds transfer between own accounts {b1} to {b2}",
            f"Internal transfer to own savings account {acc2}",
            f"Own account sweep transfer {b1} {acc1} ref {generate_rrn(rng)}",
            f"Credit card bill payment from primary savings account",
            f"IMPS to self account {b2} {acc2} ref {generate_rrn(rng)}",
            f"Transfer to linked account {acc1} at {b1}"
        ])
        date_str = generate_random_date(start_date, end_date, rng)
        records.append({
            "synthetic_transaction_id": f"CHALLENGE_V2_1_{curr_id:04d}",
            "transaction_direction": rng.choice(["expense", "income"]),
            "ground_truth_category": "ABSTAIN",
            "expected_action": "ABSTAIN",
            "challenge_category": "OWN_ACCOUNT_TRANSFER",
            "amount_inr": float(rng.choice([5000, 10000, 25000, 50000, 100000, 150000])),
            "description": add_chal_desc(fmt),
            "transaction_date": date_str,
            "merchant_id": "CHALLENGE_OWN_ACCT",
            "merchant_family_id": "mf_challenge_own_account",
            "template_family_id": "tf_challenge_own_account",
            "partition_split": "challenge",
            "is_synthetic_marker": 1,
            "data_version": DATA_GEN_VERSION
        })
        curr_id += 1

    # 3. Merchant Refunds and Purchase Reversals (200)
    merchants = ["AMAZON PAY", "FLIPKART", "SWIGGY", "ZOMATO", "IRCTC", "MYNTRA", "UBER INDIA", "MAKEMYTRIP", "NYKAA", "BLINKIT"]
    for _ in range(200):
        m = rng.choice(merchants)
        rrn = generate_rrn(rng)
        fmt = rng.choice([
            f"REFUND: {m} RET ORDER #{rng.randint(100000, 999999)}",
            f"REVERSAL OF {m} PUR TRANSACTION ID {rrn}",
            f"{m} RETURN REFUND PROCESSED TO ACCOUNT",
            f"CREDIT REVERSAL FOR FAILED {m} POS TXN",
            f"CANCELLATION REFUND: {m} TKT #{rng.randint(1000000, 9999999)}",
            f"REFUND RECEIVED FROM {m} REF {rrn}",
            f"CHARGEBACK REVERSAL CREDIT - {m}"
        ])
        date_str = generate_random_date(start_date, end_date, rng)
        records.append({
            "synthetic_transaction_id": f"CHALLENGE_V2_1_{curr_id:04d}",
            "transaction_direction": "income",
            "ground_truth_category": "ABSTAIN",
            "expected_action": "ABSTAIN",
            "challenge_category": "REFUND_REVERSAL",
            "amount_inr": float(round(rng.uniform(150.0, 7500.0), 2)),
            "description": add_chal_desc(fmt),
            "transaction_date": date_str,
            "merchant_id": "CHALLENGE_REFUND",
            "merchant_family_id": "mf_challenge_refund",
            "template_family_id": "tf_challenge_refund",
            "partition_split": "challenge",
            "is_synthetic_marker": 1,
            "data_version": DATA_GEN_VERSION
        })
        curr_id += 1

    # 4. Random or Non-Financial Noise (200)
    noise_patterns = [
        "Your OTP is 492019 for STS Portal login. Valid for 10 minutes. Do not share.",
        "asdfkjhqwerty 998234 zxcvbnm test string",
        "Meeting with client rescheduled to 4:30pm tomorrow at Bangalore office",
        "System ping test 127.0.0.1 status 200 OK latency 12ms",
        "Error 504 Gateway Timeout upstream server unreachable",
        "Lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod",
        "Reminder: Team standup scheduled at 10:00 AM on Google Meet",
        "Package delivered to front desk security guard room",
        "Test transaction probe do not process abcxyz123",
        "Welcome to STS Fintech. Enjoy secure financial intelligence tracking.",
        "Password reset request received for account admin@stsfintech.com",
        "Server reboot initiated by DevOps maintenance engineer",
        "Code compilation finished with 0 errors and 2 warnings",
        "Automated backup completed to cloud storage bucket successfully"
    ]
    for _ in range(200):
        base = rng.choice(noise_patterns)
        if rng.random() < 0.5:
            base += f" ref#{rng.randint(1000, 9999)}"
        date_str = generate_random_date(start_date, end_date, rng)
        records.append({
            "synthetic_transaction_id": f"CHALLENGE_V2_1_{curr_id:04d}",
            "transaction_direction": "expense",
            "ground_truth_category": "ABSTAIN",
            "expected_action": "ABSTAIN",
            "challenge_category": "NON_FINANCIAL_NOISE",
            "amount_inr": float(rng.choice([10.0, 50.0, 100.0, 0.0, 1.0])),
            "description": add_chal_desc(base),
            "transaction_date": date_str,
            "merchant_id": "CHALLENGE_NOISE",
            "merchant_family_id": "mf_challenge_noise",
            "template_family_id": "tf_challenge_noise",
            "partition_split": "challenge",
            "is_synthetic_marker": 1,
            "data_version": DATA_GEN_VERSION
        })
        curr_id += 1

    # 5. Extreme Out-of-Distribution Amounts (200)
    for _ in range(200):
        extreme_type = rng.choice(["micro", "mega"])
        if extreme_type == "micro":
            amt = float(rng.choice([0.01, 0.02, 0.05, 0.10]))
            desc = f"Micro debit test verification probe ref {generate_rrn(rng)}"
        else:
            amt = float(rng.choice([50000000.0, 100000000.0, 500000000.0, 999999999.0]))
            desc = f"Mega institutional sovereign treasury transfer ref {generate_rrn(rng)}"
        date_str = generate_random_date(start_date, end_date, rng)
        records.append({
            "synthetic_transaction_id": f"CHALLENGE_V2_1_{curr_id:04d}",
            "transaction_direction": rng.choice(["expense", "income"]),
            "ground_truth_category": "ABSTAIN",
            "expected_action": "ABSTAIN",
            "challenge_category": "OUT_OF_DISTRIBUTION_AMOUNT",
            "amount_inr": amt,
            "description": add_chal_desc(desc),
            "transaction_date": date_str,
            "merchant_id": "CHALLENGE_OOD_AMT",
            "merchant_family_id": "mf_challenge_ood_amount",
            "template_family_id": "tf_challenge_ood_amount",
            "partition_split": "challenge",
            "is_synthetic_marker": 1,
            "data_version": DATA_GEN_VERSION
        })
        curr_id += 1

    rng.shuffle(records)
    return records


# -----------------------------------------------------------------------------
# 7. STANDALONE ABSTENTION REVIEW DATASET EXTRACTION (382 Records)
# -----------------------------------------------------------------------------
def extract_abstention_review_dataset(v2_main_csv: str) -> pd.DataFrame:
    """
    Extracts the 382 conflicted and ambiguous capital return records from V2:
    - 50 tax refunds (mf_itr_refund) -> TAX_REFUND_REVIEW
    - 111 security deposit returns (mf_security_return) -> SECURITY_DEPOSIT_RETURN
    - 100 LIC policy maturities (mf_lic_maturity) -> POLICY_MATURITY_PROCEEDS
    - 121 provident fund settlements (mf_pf_settlement) -> PROVIDENT_FUND_SETTLEMENT
    """
    df_v2 = pd.read_csv(v2_main_csv)

    reason_map = {
        "mf_itr_refund": "TAX_REFUND_REVIEW",
        "mf_security_return": "SECURITY_DEPOSIT_RETURN",
        "mf_lic_maturity": "POLICY_MATURITY_PROCEEDS",
        "mf_pf_settlement": "PROVIDENT_FUND_SETTLEMENT"
    }

    conflicted = df_v2[df_v2["merchant_family_id"].isin(reason_map.keys())].copy()
    assert len(conflicted) == 382, f"Expected 382 review records, found {len(conflicted)}"

    conflicted["expected_action"] = "ABSTAIN"
    conflicted["reason_code"] = conflicted["merchant_family_id"].map(reason_map)
    conflicted["original_class_label"] = conflicted["ground_truth_category"]
    conflicted["provenance"] = "SYNTHETIC_V2_REMEDIATION_EXTRACTION"
    conflicted["data_version"] = DATA_GEN_VERSION

    cols = [
        "synthetic_transaction_id",
        "description",
        "transaction_direction",
        "amount_inr",
        "original_class_label",
        "expected_action",
        "reason_code",
        "merchant_family_id",
        "transaction_date",
        "provenance",
        "is_synthetic_marker",
        "data_version"
    ]
    return conflicted[cols].reset_index(drop=True)


# -----------------------------------------------------------------------------
# 8. MAIN GENERATION PIPELINE
# -----------------------------------------------------------------------------
def calculate_file_sha256(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_generation(output_dir: str = OUTPUT_DIR, v2_dir: str = V2_DIR, seed: int = GLOBAL_SEED) -> Dict[str, Any]:
    print("=" * 80)
    print("STS FINTECH - PHASE 4.2D.2: PERSONAL FINANCE CLASSIFIER V2.1 DATASET GENERATION")
    print("=" * 80)

    rng = random.Random(seed)
    np_rng = np.random.RandomState(seed)
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n[1/7] Initialized deterministic generator with GLOBAL_SEED = {seed}")
    print(f"Target Output Directory: {output_dir}")

    # 1. Extract 382-record Abstention Review Dataset from V2
    print("\n[2/7] Extracting 382-record Abstention Review dataset from V2...")
    v2_main_csv = os.path.join(v2_dir, "personal_transactions_synthetic_v2.csv")
    assert os.path.exists(v2_main_csv), f"V2 main CSV missing: {v2_main_csv}"
    df_review = extract_abstention_review_dataset(v2_main_csv)
    review_path = os.path.join(output_dir, "personal_v2_1_abstention_review.csv")
    df_review.to_csv(review_path, index=False)
    print(f"  ✔ Extracted {len(df_review)} records across 4 reason codes:")
    for code, cnt in df_review["reason_code"].value_counts().items():
        print(f"    - {code}: {cnt} records")

    # 2. Partition Merchant Families
    print("\n[3/7] Partitioning merchant families into disjoint groups...")
    train_cat, val_cat, unseen_test_cat = partition_merchant_families(MERCHANT_FAMILIES, rng)
    oot_cat = dict(MERCHANT_FAMILIES)

    train_fams = set(mf["family_id"] for fams in train_cat.values() for mf in fams)
    val_fams = set(mf["family_id"] for fams in val_cat.values() for mf in fams)
    unseen_fams = set(mf["family_id"] for fams in unseen_test_cat.values() for mf in fams)

    assert len(train_fams.intersection(val_fams)) == 0, "Train-Val merchant leakage"
    assert len(train_fams.intersection(unseen_fams)) == 0, "Train-Unseen merchant leakage"
    assert len(val_fams.intersection(unseen_fams)) == 0, "Val-Unseen merchant leakage"
    print(f"  ✔ Train Families: {len(train_fams)} | Val Families: {len(val_fams)} | Unseen Test Families: {len(unseen_fams)}")
    print("  ✔ Zero merchant family overlap verified across Train, Val, and Unseen-Test partitions.")

    # 3. Calculate Stratified Target Allocations
    all_targets = {**EXPENSE_TARGETS, **INCOME_TARGETS}
    train_targets = {k: (v * 7) // 10 for k, v in all_targets.items()}
    val_targets = {k: v // 10 for k, v in all_targets.items()}
    unseen_targets = {k: v // 10 for k, v in all_targets.items()}
    oot_targets = {k: v // 10 for k, v in all_targets.items()}

    assert sum(train_targets.values()) == 59500
    assert sum(val_targets.values()) == 8500
    assert sum(unseen_targets.values()) == 8500
    assert sum(oot_targets.values()) == 8500
    print("\n[4/7] Target partition allocations verified:")
    print("  * Train (70%):          59,500 records")
    print("  * Validation (10%):      8,500 records")
    print("  * Unseen-Merchant (10%): 8,500 records")
    print("  * Out-of-Time (10%):     8,500 records")
    print("  * Grand Total:          85,000 records")

    # 4. Generate Main Dataset Partitions
    print("\n[5/7] Synthesizing 85,000 main dataset transactions (Direction-Conditioned)...")
    q1_q3_start = datetime.date(2026, 1, 1)
    q1_q3_end = datetime.date(2026, 9, 30)
    q4_start = datetime.date(2026, 10, 1)
    q4_end = datetime.date(2026, 12, 31)

    next_id = 1
    seen_narratives: Set[str] = set()
    train_records, next_id = generate_partition_data("train", train_targets, train_cat, q1_q3_start, q1_q3_end, next_id, seen_narratives, rng)
    val_records, next_id = generate_partition_data("val", val_targets, val_cat, q1_q3_start, q1_q3_end, next_id, seen_narratives, rng)
    unseen_records, next_id = generate_partition_data("unseen_test", unseen_targets, unseen_test_cat, q1_q3_start, q1_q3_end, next_id, seen_narratives, rng)
    oot_records, next_id = generate_partition_data("oot_test", oot_targets, oot_cat, q4_start, q4_end, next_id, seen_narratives, rng)

    df_train = pd.DataFrame(train_records)
    df_val = pd.DataFrame(val_records)
    df_unseen = pd.DataFrame(unseen_records)
    df_oot = pd.DataFrame(oot_records)
    df_main = pd.concat([df_train, df_val, df_unseen, df_oot], ignore_index=True)

    assert len(df_main) == 85000, f"Main dataset length error: {len(df_main)}"
    print(f"  ✔ Synthesized {len(df_main):,} main records across 19 canonical classes.")

    # 5. Generate Adversarial / OOD Challenge Suite (1,000 Records)
    print("\n[6/7] Synthesizing 1,000-record adversarial / OOD challenge suite...")
    challenge_records = generate_adversarial_challenge_suite(1, seen_narratives, rng)
    df_challenge = pd.DataFrame(challenge_records)
    assert len(df_challenge) == 1000, f"Challenge dataset length error: {len(df_challenge)}"
    print(f"  ✔ Synthesized {len(df_challenge):,} challenge records across 5 challenge categories.")

    # 6. Export Datasets & Generate Manifest
    print("\n[7/7] Exporting CSV artifacts and computing SHA-256 hashes...")
    train_path = os.path.join(output_dir, "personal_v2_1_train.csv")
    val_path = os.path.join(output_dir, "personal_v2_1_val.csv")
    unseen_path = os.path.join(output_dir, "personal_v2_1_unseen_test.csv")
    oot_path = os.path.join(output_dir, "personal_v2_1_oot_test.csv")
    main_path = os.path.join(output_dir, "personal_transactions_synthetic_v2_1.csv")
    challenge_path = os.path.join(output_dir, "personal_v2_1_adversarial_challenge.csv")

    df_train.to_csv(train_path, index=False)
    df_val.to_csv(val_path, index=False)
    df_unseen.to_csv(unseen_path, index=False)
    df_oot.to_csv(oot_path, index=False)
    df_main.to_csv(main_path, index=False)
    df_challenge.to_csv(challenge_path, index=False)

    hashes = {
        "personal_v2_1_train.csv": calculate_file_sha256(train_path),
        "personal_v2_1_val.csv": calculate_file_sha256(val_path),
        "personal_v2_1_unseen_test.csv": calculate_file_sha256(unseen_path),
        "personal_v2_1_oot_test.csv": calculate_file_sha256(oot_path),
        "personal_transactions_synthetic_v2_1.csv": calculate_file_sha256(main_path),
        "personal_v2_1_adversarial_challenge.csv": calculate_file_sha256(challenge_path),
        "personal_v2_1_abstention_review.csv": calculate_file_sha256(review_path)
    }

    manifest = {
        "dataset_name": "personal_finance_classifier_v2_1_synthetic_dataset",
        "version": DATA_GEN_VERSION,
        "generation_timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "global_random_seed": seed,
        "total_main_records": len(df_main),
        "total_challenge_records": len(df_challenge),
        "total_review_records": len(df_review),
        "partition_counts": {
            "train": len(df_train),
            "val": len(df_val),
            "unseen_test": len(df_unseen),
            "oot_test": len(df_oot)
        },
        "canonical_classes_count": 19,
        "expense_classes_count": len(EXPENSE_TARGETS),
        "income_classes_count": len(INCOME_TARGETS),
        "class_distribution_main": df_main["ground_truth_category"].value_counts().to_dict(),
        "challenge_category_distribution": df_challenge["challenge_category"].value_counts().to_dict(),
        "abstention_review_reason_distribution": df_review["reason_code"].value_counts().to_dict(),
        "temporal_boundaries": {
            "train": {"start": "2026-01-01", "end": "2026-09-30"},
            "val": {"start": "2026-01-01", "end": "2026-09-30"},
            "unseen_test": {"start": "2026-01-01", "end": "2026-09-30"},
            "oot_test": {
                "start": "2026-10-01",
                "end": "2026-12-31",
                "historical_cutoff": "2026-11-23",
                "simulated_future_documentation": (
                    "Records between 2026-10-01 and 2026-11-23 represent past/current Q4 synthetic observations. "
                    "Records after 2026-11-23 through 2026-12-31 are explicitly simulated future scenarios, "
                    "not actual historical observations or proven production concept drift."
                )
            }
        },
        "sha256_checksums": hashes
    }

    manifest_file = os.path.join(output_dir, "dataset_manifest_v2_1.json")
    with open(manifest_file, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nDataset manifest successfully written to: {manifest_file}")
    print("\n--- GENERATION V2.1 COMPLETE ---")
    print(f"Main CSV (85k): {main_path} (SHA-256: {hashes['personal_transactions_synthetic_v2_1.csv'][:12]}...)")
    print(f"Challenge CSV (1k): {challenge_path} (SHA-256: {hashes['personal_v2_1_adversarial_challenge.csv'][:12]}...)")
    print(f"Review CSV (382): {review_path} (SHA-256: {hashes['personal_v2_1_abstention_review.csv'][:12]}...)")
    return manifest


if __name__ == "__main__":
    run_generation()
