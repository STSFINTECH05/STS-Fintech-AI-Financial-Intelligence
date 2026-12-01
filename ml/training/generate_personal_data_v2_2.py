"""
STS FINTECH - MILESTONE 2 - STEP 7.4B-3 / PHASE 4.2E.2B
Synthetic Dataset Generation for Personal Finance Classifier V2.2

Generates a completely fresh, reproducible synthetic development and blind evaluation dataset:
1. Canonical 19-class taxonomy (13 expense, 6 income).
2. Expanded Merchant Catalog: 456 distinct merchant families (exactly 24 per class).
3. 100,000 Main Dataset Records:
   - Development Training: 65,000 records (65%)
   - Development Validation: 10,000 records (10%)
   - Blind Unseen-Merchant Test: 10,000 records (10%)
   - Blind Out-of-Time Test: 15,000 records (15%)
4. Strict Partition Isolation:
   - Dev-Train (285 families), Dev-Val (57 families), and Blind Unseen Test (57 families)
     are 100% pairwise disjoint.
   - Blind OOT Test contains 65% recurring Train merchant families (285 families) and 35%
     newly introduced Q4 families (57 families).
   - Q1-Q3 dates for Train, Val, Unseen; Q4 dates for OOT (with simulated future documentation).
5. Dedicated Stage 1 Guard Datasets:
   - Guard Training (30,000 records: 20,000 commercial, 10,000 non-commercial/noise/transfers).
   - Guard Validation (6,000 records: 4,000 commercial, 2,000 non-commercial/noise/transfers).
6. Independent Blind Challenge & Review Suites:
   - Adversarial Challenge Suite: 1,500 records (5 groups of 300).
   - Accounting Review Suite: 500 records (5 groups of 100).
7. 100% Directional Polarity Integrity:
   - Debit rails strictly on expense, credit rails strictly on income.
8. Deterministic random seed: GLOBAL_SEED = 42.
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

GLOBAL_SEED = 42
DATA_GEN_VERSION = "2.2.0"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))
OUTPUT_DIR = os.path.join(BASE_DIR, "ml", "data", "personal", "v2_2")
BLIND_DIR = os.path.join(OUTPUT_DIR, "blind")
MANIFEST_PATH = os.path.join(OUTPUT_DIR, "dataset_manifest_v2_2.json")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(BLIND_DIR, exist_ok=True)

# -----------------------------------------------------------------------------
# 1. CANONICAL 19-CLASS TAXONOMY & TARGET ALLOCATIONS (100,000 RECORDS)
# -----------------------------------------------------------------------------
EXPENSE_TARGETS = {
    "Food & Dining": 14000,
    "Groceries": 13000,
    "Shopping": 10000,
    "Transportation": 10000,
    "Utilities": 7000,
    "Entertainment": 5000,
    "Housing": 4000,
    "Healthcare": 4000,
    "Subscriptions": 3500,
    "Financial Services": 3000,
    "Travel": 3000,
    "Other Expenses": 2000,
    "Education": 1500,
}

INCOME_TARGETS = {
    "Salary": 5500,
    "Freelance & Consulting": 4500,
    "Investment Returns": 3500,
    "Business Income": 2500,
    "Rental Income": 2000,
    "Other Income": 2000,
}

TOTAL_EXPENSE = sum(EXPENSE_TARGETS.values())  # 80,000
TOTAL_INCOME = sum(INCOME_TARGETS.values())    # 20,000
TOTAL_RECORDS = TOTAL_EXPENSE + TOTAL_INCOME    # 100,000
assert TOTAL_RECORDS == 100000, f"Expected 100k records, got {TOTAL_RECORDS}"

CANONICAL_CLASSES = list(EXPENSE_TARGETS.keys()) + list(INCOME_TARGETS.keys())
assert len(CANONICAL_CLASSES) == 19

# -----------------------------------------------------------------------------
# 2. EXPANDED MERCHANT CATALOG (456 FAMILIES: EXACTLY 24 PER CATEGORY)
# -----------------------------------------------------------------------------
# For each category:
# indices 0..14 (15 families) -> Dev-Train
# indices 15..17 (3 families) -> Dev-Val (disjoint)
# indices 18..20 (3 families) -> Blind Unseen Test (disjoint)
# indices 21..23 (3 families) -> Blind OOT Emerging Q4 (disjoint)

def make_family(fid: str, name: str, aliases: List[str], amt: Tuple[int, int]) -> Dict[str, Any]:
    return {"family_id": fid, "name": name, "aliases": aliases, "amt": amt}

MERCHANT_CATALOG: Dict[str, List[Dict[str, Any]]] = {
    "Food & Dining": [
        make_family("mf_fd_01", "Swiggy", ["SWIGGY", "SWIGGY FOOD", "SWIGGY DELIVERY"], (150, 1500)),
        make_family("mf_fd_02", "Zomato", ["ZOMATO", "ZOMATO RESTAURANTS", "ZOMATO ONLINE"], (180, 1800)),
        make_family("mf_fd_03", "Starbucks", ["STARBUCKS", "STARBUCKS COFFEE IND", "TATA STARBUCKS"], (250, 950)),
        make_family("mf_fd_04", "McDonalds", ["MCDONALDS", "HARDCASTLE RESTAURANTS", "MCD RESTAURANT"], (200, 1100)),
        make_family("mf_fd_05", "Dominos Pizza", ["DOMINOS PIZZA", "JUBILANT FOODWORKS", "DOMINOS ONLINE"], (300, 1400)),
        make_family("mf_fd_06", "Chaayos", ["CHAAYOS", "CHAAYOS TEA CAFE", "SUNSHINE TEAHOUSE"], (120, 600)),
        make_family("mf_fd_07", "Chai Point", ["CHAI POINT", "MOUNTAIN TRAIL FOODS", "CHAI POINT CAFE"], (100, 500)),
        make_family("mf_fd_08", "Haldirams", ["HALDIRAMS", "HALDIRAMS SWEETS", "HALDIRAM RESTAURANT"], (200, 2000)),
        make_family("mf_fd_09", "Bikanervala", ["BIKANERVALA", "BIKANERVALA FOODS", "BIKANER SWEETS"], (200, 1800)),
        make_family("mf_fd_10", "Sagar Ratna", ["SAGAR RATNA", "SAGAR RATNA RESTAURANT", "SAGAR RATNA SOUTH"], (300, 1500)),
        make_family("mf_fd_11", "Behrouz Biryani", ["BEHROUZ BIRYANI", "REBEL FOODS BEHROUZ", "BEHROUZ ONLINE"], (400, 1600)),
        make_family("mf_fd_12", "Biryani By Kilo", ["BIRYANI BY KILO", "BBK BIRYANI", "SKY GATE HOSPITALITY"], (450, 2200)),
        make_family("mf_fd_13", "Cafe Coffee Day", ["CAFE COFFEE DAY", "COFFEE DAY ENTERPRISES", "CCD OUTLET"], (150, 750)),
        make_family("mf_fd_14", "Barbeque Nation", ["BARBEQUE NATION", "BBQ NATION HOSPITALITY", "BARBEQUE BUFFET"], (1200, 4500)),
        make_family("mf_fd_15", "Subway India", ["SUBWAY", "SUBWAY SANDWICH", "SUBWAY RESTAURANT"], (200, 850)),
        # Val (15..17)
        make_family("mf_fd_16", "Burger King", ["BURGER KING", "BURGER KING INDIA", "BK RESTAURANT"], (180, 950)),
        make_family("mf_fd_17", "Wow Momo", ["WOW MOMO", "WOW MOMO FOODS", "WOW CHINA"], (150, 700)),
        make_family("mf_fd_18", "Paradise Biryani", ["PARADISE BIRYANI", "PARADISE FOOD COURT", "PARADISE HYDERABAD"], (350, 1600)),
        # Unseen Test (18..20)
        make_family("mf_fd_19", "Pizza Hut India", ["PIZZA HUT", "YUM RESTAURANTS PIZZA HUT", "PIZZA HUT DINE"], (350, 1600)),
        make_family("mf_fd_20", "KFC India", ["KFC RESTAURANT", "YUM RESTAURANTS KFC", "KFC CHICKEN"], (250, 1400)),
        make_family("mf_fd_21", "Mainland China", ["MAINLAND CHINA", "SPECIALITY RESTAURANTS", "MAINLAND DINE"], (800, 3500)),
        # Emerging Q4 OOT (21..23)
        make_family("mf_fd_22", "Taco Bell India", ["TACO BELL", "BURMAN HOSPITALITY TACO", "TACO BELL REST"], (200, 950)),
        make_family("mf_fd_23", "Belgian Waffle Co", ["BELGIAN WAFFLE", "BLOOM FOODS WAFFLE", "BELGIAN WAFFLE CO"], (150, 650)),
        make_family("mf_fd_24", "Naturals Ice Cream", ["NATURALS ICE CREAM", "KAMATHS OUR TIMES", "NATURALS PARLOUR"], (120, 800)),
    ],
    "Groceries": [
        make_family("mf_gr_01", "Blinkit", ["BLINKIT", "BLINK COMMERCE", "BLINKIT QUICK DELIVERY"], (200, 3500)),
        make_family("mf_gr_02", "Zepto", ["ZEPTO", "KIRANAKART ZEPTO", "ZEPTO QUICK DELIVERY"], (180, 3200)),
        make_family("mf_gr_03", "Swiggy Instamart", ["INSTAMART", "SWIGGY INSTAMART", "INSTAMART GROCERY"], (250, 4000)),
        make_family("mf_gr_04", "DMart", ["DMART", "AVENUE SUPERMARTS", "DMART RETAIL"], (1000, 12000)),
        make_family("mf_gr_05", "BigBasket", ["BIGBASKET", "SUPERMARKET GROCERY SUPPLIES", "BB DAILY"], (500, 6500)),
        make_family("mf_gr_06", "Natures Basket", ["NATURES BASKET", "NATURES BASKET RETAIL", "SPENCERS NATURES"], (600, 5000)),
        make_family("mf_gr_07", "Reliance Fresh", ["RELIANCE FRESH", "RELIANCE RETAIL GROCERY", "RELIANCE SMART"], (400, 7000)),
        make_family("mf_gr_08", "More Retail", ["MORE RETAIL", "MORE SUPERMARKET", "MORE MEGASTORE"], (350, 5500)),
        make_family("mf_gr_09", "Spencers Retail", ["SPENCERS", "SPENCERS RETAIL", "SPENCERS HYPER"], (400, 6000)),
        make_family("mf_gr_10", "FreshToHome", ["FRESHTOHOME", "FRESHTOHOME FOODS", "FTH GROCERY"], (300, 2500)),
        make_family("mf_gr_11", "Licious", ["LICIOUS", "DELIGHTFUL GOURMET LICIOUS", "LICIOUS MEATS"], (350, 2800)),
        make_family("mf_gr_12", "Country Delight", ["COUNTRY DELIGHT", "BEEJ LIVING COUNTRY DELIGHT", "COUNTRY DELIGHT MILK"], (200, 3000)),
        make_family("mf_gr_13", "Heritage Daily", ["HERITAGE DAILY", "HERITAGE FOODS GROCERY", "HERITAGE PARLOUR"], (100, 1500)),
        make_family("mf_gr_14", "Local Kirana Store", ["KIRANA STORE", "GENERAL PROVISION STORE", "APNA BAZAR"], (100, 3000)),
        make_family("mf_gr_15", "Star Bazaar", ["STAR BAZAAR", "TRENT HYPERMARKET", "STAR DAILY GROCERY"], (800, 8000)),
        # Val (15..17)
        make_family("mf_gr_16", "Ratnadeep Supermarket", ["RATNADEEP", "RATNADEEP SUPERMARKET", "RATNADEEP RETAIL"], (350, 4500)),
        make_family("mf_gr_17", "BB Now", ["BB NOW", "BIGBASKET NOW QUICK", "BB NOW GROCERY"], (200, 2500)),
        make_family("mf_gr_18", "Smart Bazaar", ["SMART BAZAAR", "RELIANCE SMART BAZAAR", "SMART HYPERMARKET"], (500, 6500)),
        # Unseen Test (18..20)
        make_family("mf_gr_19", "MilkBasket", ["MILKBASKET", "RELIANCE RETAIL MILKBASKET", "MILKBASKET DAILY"], (150, 2200)),
        make_family("mf_gr_20", "Dunzo Daily", ["DUNZO DAILY", "DUNZO DIGITAL GROCERY", "DUNZO INSTANT"], (180, 2800)),
        make_family("mf_gr_21", "Organic India Grocery", ["ORGANIC INDIA", "ORGANIC INDIA RETAIL", "ORGANIC FOOD STORE"], (400, 3500)),
        # Emerging Q4 OOT (21..23)
        make_family("mf_gr_22", "Modern Bazaar", ["MODERN BAZAAR", "MODERN BAZAAR DEPT", "MODERN BAZAAR FOODS"], (600, 5500)),
        make_family("mf_gr_23", "Namdhari Fresh", ["NAMDHARI FRESH", "NAMDHARI AGRO FRESH", "NAMDHARI SUPERMARKET"], (300, 4000)),
        make_family("mf_gr_24", "Easyday Club", ["EASYDAY", "EASYDAY CLUB STORE", "EASYDAY SUPERMARKET"], (250, 3800)),
    ],
    "Shopping": [
        make_family("mf_sh_01", "Amazon India", ["AMAZON SELLER SERVICES", "AMAZON PAY INDIA", "AMZN MKTP"], (300, 18000)),
        make_family("mf_sh_02", "Flipkart", ["FLIPKART INTERNET", "FLIPKART INDIA", "FKRT ONLINE"], (350, 16000)),
        make_family("mf_sh_03", "Myntra", ["MYNTRA", "MYNTRA DESIGNS", "MYNTRA FASHION"], (600, 9000)),
        make_family("mf_sh_04", "Nykaa", ["NYKAA", "FSN E-COMMERCE NYKAA", "NYKAA COSMETICS"], (450, 7500)),
        make_family("mf_sh_05", "AJIO", ["AJIO", "RELIANCE RETAIL AJIO", "AJIO TRENDS"], (500, 8000)),
        make_family("mf_sh_06", "Tata CLiQ", ["TATA CLIQ", "TATA UNISTORE CLIQ", "TATA CLIQ LUXURY"], (700, 15000)),
        make_family("mf_sh_07", "Decathlon", ["DECATHLON", "DECATHLON SPORTS INDIA", "DECATHLON RETAIL"], (400, 9500)),
        make_family("mf_sh_08", "Zara India", ["ZARA", "INDITEX ZARA INDIA", "ZARA RETAIL STORE"], (1500, 18000)),
        make_family("mf_sh_09", "H&M", ["H&M", "H&M HENNES MAURITZ", "H&M RETAIL STORE"], (900, 12000)),
        make_family("mf_sh_10", "Croma", ["CROMA", "INFINITI RETAIL CROMA", "CROMA MEGACENTER"], (500, 35000)),
        make_family("mf_sh_11", "Reliance Digital", ["RELIANCE DIGITAL", "RELIANCE RETAIL ELECTRONICS"], (600, 40000)),
        make_family("mf_sh_12", "Vijay Sales", ["VIJAY SALES", "VIJAY SALES ELECTRONICS", "VIJAY SALES RETAIL"], (800, 30000)),
        make_family("mf_sh_13", "Shoppers Stop", ["SHOPPERS STOP", "SHOPPERS STOP DEPT", "SHOPPERS STOP FASHION"], (1000, 15000)),
        make_family("mf_sh_14", "Lifestyle", ["LIFESTYLE", "LIFESTYLE INTERNATIONAL", "LIFESTYLE DEPT"], (800, 14000)),
        make_family("mf_sh_15", "Lenskart", ["LENSKART", "LENSKART SOLUTIONS", "LENSKART OPTICALS"], (700, 8500)),
        # Val (15..17)
        make_family("mf_sh_16", "Meesho", ["MEESHO", "FASHNEAR TECHNOLOGIES MEESHO", "MEESHO SUPPLY"], (250, 3500)),
        make_family("mf_sh_17", "Westside", ["WESTSIDE", "TRENT LIMITED WESTSIDE", "WESTSIDE APPAREL"], (700, 8500)),
        make_family("mf_sh_18", "Pantaloons", ["PANTALOONS", "ADITYA BIRLA FASHION PANTALOONS"], (600, 7500)),
        # Unseen Test (18..20)
        make_family("mf_sh_19", "Marks & Spencer", ["MARKS AND SPENCER", "M&S RELIANCE INDIA", "MARKS SPENCER STORE"], (1200, 14000)),
        make_family("mf_sh_20", "Uniqlo India", ["UNIQLO", "UNIQLO INDIA RETAIL", "UNIQLO CLOTHING"], (1000, 12000)),
        make_family("mf_sh_21", "Max Fashion", ["MAX FASHION", "LIFESTYLE MAX FASHION", "MAX CLOTHING STORE"], (450, 5500)),
        # Emerging Q4 OOT (21..23)
        make_family("mf_sh_22", "Fabindia", ["FABINDIA", "FABINDIA OVERSEAS", "FABINDIA ETHNIC WEAR"], (800, 9500)),
        make_family("mf_sh_23", "Kalyan Jewellers", ["KALYAN JEWELLERS", "KALYAN JEWELLERS INDIA", "KALYAN GOLD RETAIL"], (2500, 85000)),
        make_family("mf_sh_24", "Titan Eyeplus", ["TITAN EYEPLUS", "TITAN COMPANY OPTICALS", "TITAN EYE STORE"], (600, 7500)),
    ],
    "Transportation": [
        make_family("mf_tr_01", "Uber", ["UBER", "UBER INDIA SYSTEMS", "UBER TRIP", "UBER RIDES"], (80, 1200)),
        make_family("mf_tr_02", "Ola", ["OLA", "ANI TECHNOLOGIES OLA", "OLA CABS", "OLA RIDES"], (70, 1100)),
        make_family("mf_tr_03", "Rapido", ["RAPIDO", "ROPPEN TRANSPORT RAPIDO", "RAPIDO BIKE TAXI"], (35, 450)),
        make_family("mf_tr_04", "Namma Metro", ["NAMMA METRO", "BMRCL BANGALORE METRO", "METRO SMARTCARD"], (50, 500)),
        make_family("mf_tr_05", "DMRC Metro", ["DMRC", "DELHI METRO RAIL CORP", "DMRC SMARTCARD RECHARGE"], (40, 600)),
        make_family("mf_tr_06", "FASTag NHAI", ["FASTAG TOLL", "IHMCL FASTAG DEBIT", "NHAI TOLL PLAZA"], (85, 1500)),
        make_family("mf_tr_07", "Indian Oil", ["INDIAN OIL", "IOCL PETROL BUNK", "INDIAN OIL FUEL"], (300, 4500)),
        make_family("mf_tr_08", "Bharat Petroleum", ["BHARAT PETROLEUM", "BPCL PETROL PUMP", "BPCL AUTO FUELS"], (300, 4500)),
        make_family("mf_tr_09", "HPCL", ["HPCL", "HINDUSTAN PETROLEUM BUNK", "HPCL AUTO FUEL"], (300, 4500)),
        make_family("mf_tr_10", "Shell Petrol", ["SHELL", "SHELL INDIA MARKETS", "SHELL PETROL STATION"], (400, 5000)),
        make_family("mf_tr_11", "BluSmart", ["BLUSMART", "BLU-SMART MOBILITY", "BLUSMART ELECTRIC RIDES"], (150, 1400)),
        make_family("mf_tr_12", "Chalo Bus", ["CHALO BUS", "CHALO MOBILITY", "CITY BUS CHALO TICKET"], (20, 300)),
        make_family("mf_tr_13", "State Road Transport", ["MSRTC BUS FARE", "KSRTC LOCAL TICKET", "BMTC BUS COMMUTE"], (25, 400)),
        make_family("mf_tr_14", "Park+", ["PARK+", "PARK PLUS FASTAG PARKING", "PARKING CHARGES MALL"], (40, 350)),
        make_family("mf_tr_15", "Local Train Suburban", ["UTS MUMBAI LOCAL TICKET", "SOUTHERN RAILWAY COMMUTE"], (15, 300)),
        # Val (15..17)
        make_family("mf_tr_16", "Maha Metro", ["MAHA METRO", "PUNE METRO RAIL", "MAHA METRO SMART CARD"], (30, 400)),
        make_family("mf_tr_17", "Chennai Metro", ["CMRL METRO", "CHENNAI METRO RAIL", "CMRL SMARTCARD"], (30, 450)),
        make_family("mf_tr_18", "Nayara Energy", ["NAYARA ENERGY", "NAYARA PETROL PUMP", "NAYARA FUEL BUNK"], (300, 4500)),
        # Unseen Test (18..20)
        make_family("mf_tr_19", "Jio-bp Fuel", ["JIO BP PETROL", "RELIANCE BP MOBILITY", "JIO BP AUTO FUEL"], (350, 4800)),
        make_family("mf_tr_20", "InDrive Rides", ["INDRIVE", "INDRIVE CABS INDIA", "INDRIVE CITY RIDE"], (80, 950)),
        make_family("mf_tr_21", "Quick Ride Carpool", ["QUICK RIDE", "QUICK RIDE CARPOOL", "QUICK RIDE COMMUTE"], (50, 400)),
        # Emerging Q4 OOT (21..23)
        make_family("mf_tr_22", "Avis Car Rental", ["AVIS CAR RENTAL", "AVIS INDIA SELF DRIVE", "AVIS MOBILITY"], (1500, 12000)),
        make_family("mf_tr_23", "Yulu Bikes", ["YULU BIKES", "YULU BIKES ELECTRIC", "YULU COMMUTE RIDE"], (25, 250)),
        make_family("mf_tr_24", "Toll Plaza E-Way", ["SAMRUDDHI TOLL PLAZA", "MUMBAI PUNE EXPRESSWAY TOLL"], (120, 1800)),
    ],
    "Utilities": [
        make_family("mf_ut_01", "BESCOM Electricity", ["BESCOM", "BANGALORE ELECTRICITY SUPPLY", "BESCOM POWER BILL"], (400, 6500)),
        make_family("mf_ut_02", "Tata Power", ["TATA POWER", "TATA POWER CO LTD", "TATA POWER MUMBAI BILL"], (500, 7500)),
        make_family("mf_ut_03", "BSES Delhi", ["BSES", "BSES RAJDHANI POWER", "BSES YAMUNA POWER"], (450, 7000)),
        make_family("mf_ut_04", "Adani Electricity", ["ADANI ELECTRICITY", "ADANI POWER MUMBAI", "ADANI ENERGY BILL"], (500, 8000)),
        make_family("mf_ut_05", "MSEDCL Maharashtra", ["MSEDCL", "MAHAVITARAN ELECTRICITY", "MAHA DISCOM POWER"], (350, 5500)),
        make_family("mf_ut_06", "IGL Gas Delhi", ["IGL", "INDRAPRASTHA GAS LTD", "IGL PIPED NATURAL GAS"], (300, 2500)),
        make_family("mf_ut_07", "MGL Gas Mumbai", ["MGL", "MAHANAGAR GAS LTD", "MGL PNG PIPED GAS"], (300, 2400)),
        make_family("mf_ut_08", "Airtel Broadband", ["AIRTEL FIBER", "BHARTI AIRTEL BROADBAND", "AIRTEL BROADBAND BILL"], (499, 2359)),
        make_family("mf_ut_09", "Jio Fiber Broadband", ["JIO FIBER", "RELIANCE JIO BROADBAND", "JIO FIBER RECHARGE"], (470, 1770)),
        make_family("mf_ut_10", "ACT Fibernet", ["ACT FIBERNET", "ATRIA CONVERGENCE TECH", "ACT BROADBAND BILL"], (650, 2100)),
        make_family("mf_ut_11", "Tata Play DTH", ["TATA PLAY", "TATA SKY DTH", "TATA PLAY RECHARGE"], (250, 1200)),
        make_family("mf_ut_12", "Delhi Jal Board", ["DELHI JAL BOARD", "DJB WATER SUPPLY", "DJB BILL PAYMENT"], (200, 1800)),
        make_family("mf_ut_13", "BWSSB Water Bangalore", ["BWSSB", "BWSSB WATER SUPPLY", "BWSSB WATER CHARGES"], (250, 2200)),
        make_family("mf_ut_14", "Vodafone Idea Vi", ["VODAFONE IDEA", "VI POSTPAID BILL", "VODAFONE BILL PAYMENT"], (399, 1499)),
        make_family("mf_ut_15", "BSNL Landline Fiber", ["BSNL BROADBAND", "MTNL DELHI TELEPHONE", "BSNL FIBER BILL"], (300, 1600)),
        # Val (15..17)
        make_family("mf_ut_16", "Torrent Power", ["TORRENT POWER", "TORRENT POWER LIMITED", "TORRENT POWER BILL"], (450, 6800)),
        make_family("mf_ut_17", "CESC Kolkata", ["CESC LIMITED", "CESC ELECTRICITY KOLKATA", "CESC POWER SUPPLY"], (500, 7200)),
        make_family("mf_ut_18", "Gujarat Gas", ["GUJARAT GAS", "GUJARAT GAS LIMITED", "GUJARAT PNG BILL"], (300, 2200)),
        # Unseen Test (18..20)
        make_family("mf_ut_19", "Hathway Cable", ["HATHWAY BROADBAND", "HATHWAY CABLE AND DATACOM"], (400, 1600)),
        make_family("mf_ut_20", "Dish TV India", ["DISH TV", "DISH TV DTH RECHARGE", "DISH INFRA SERVICES"], (200, 950)),
        make_family("mf_ut_21", "You Broadband", ["YOU BROADBAND", "VODAFONE FIBER YOU BROADBAND"], (550, 1800)),
        # Emerging Q4 OOT (21..23)
        make_family("mf_ut_22", "Tikona Internet", ["TIKONA BROADBAND", "TIKONA INFINET WIRELESS"], (450, 1500)),
        make_family("mf_ut_23", "HMWSSB Water Hyderabad", ["HMWSSB WATER BILL", "HYDERABAD METRO WATER DUES"], (250, 2000)),
        make_family("mf_ut_24", "Indane LPG Refill", ["INDANE GAS REFILL", "IOCL INDANE CYLINDER BOOKING"], (850, 1150)),
    ],
    "Entertainment": [
        make_family("mf_en_01", "BookMyShow", ["BOOKMYSHOW", "BIGTREE ENTERTAINMENT", "BMS TICKETS"], (250, 2800)),
        make_family("mf_en_02", "PVR Cinemas", ["PVR CINEMAS", "PVR INOX LTD", "PVR MOVIE TICKETS"], (300, 3200)),
        make_family("mf_en_03", "INOX Leisure", ["INOX LEISURE", "INOX MULTIPLEX", "INOX CINEMA TICKETS"], (250, 2600)),
        make_family("mf_en_04", "Cinepolis", ["CINEPOLIS", "CINEPOLIS INDIA MULTIPLEX", "CINEPOLIS TICKETS"], (250, 2500)),
        make_family("mf_en_05", "Smaaash", ["SMAAASH", "SMAAASH ENTERTAINMENT", "SMAAASH GAMING ARCADE"], (500, 3500)),
        make_family("mf_en_06", "Timezone Games", ["TIMEZONE", "TIMEZONE ENTERTAINMENT", "TIMEZONE ARCADE CARD"], (400, 2500)),
        make_family("mf_en_07", "Wonderla Holidays", ["WONDERLA", "WONDERLA HOLIDAYS PARK", "WONDERLA TICKETS"], (1000, 5500)),
        make_family("mf_en_08", "Imagicaa World", ["IMAGICAA", "IMAGICAA THEME PARK", "IMAGICAA ENTERTAINMENT"], (1200, 6000)),
        make_family("mf_en_09", "Paytm Insider", ["PAYTM INSIDER", "INSIDER.IN TICKETS", "INSIDER CONCERT"], (400, 6500)),
        make_family("mf_en_10", "Hard Rock Cafe", ["HARD ROCK CAFE", "JSM CORP HARD ROCK", "HRC LIVE MUSIC"], (800, 4500)),
        make_family("mf_en_11", "Miraj Cinemas", ["MIRAJ CINEMAS", "MIRAJ ENTERTAINMENT", "MIRAJ THEATRE TICKETS"], (200, 1800)),
        make_family("mf_en_12", "Wave Cinemas", ["WAVE CINEMAS", "WAVE INFRATECH CINEMAS", "WAVE MOVIE TICKETS"], (200, 1600)),
        make_family("mf_en_13", "Play Arena Sports", ["PLAY ARENA", "PLAY ARENA SPORTS", "BOWLING ALLEY CHARGES"], (500, 3000)),
        make_family("mf_en_14", "Snow World", ["SNOW WORLD", "SNOW WORLD PARK", "ICE SKATING ARENA"], (600, 2500)),
        make_family("mf_en_15", "Live Music Standup", ["LIVE MUSIC PASS", "STANDUP COMEDY SHOW", "THEATRE DRAMA PLAY"], (350, 4000)),
        # Val (15..17)
        make_family("mf_en_16", "Fun City Arcade", ["FUN CITY", "LANDMARK LEISURE FUN CITY", "FUN CITY GAMING"], (400, 2200)),
        make_family("mf_en_17", "Mystery Rooms", ["MYSTERY ROOMS", "ESCAPE ROOM ADVENTURES", "MYSTERY ROOM PASS"], (600, 3000)),
        make_family("mf_en_18", "Movietime Cinemas", ["MOVIETIME CINEMAS", "MOVIETIME MULTIPLEX TICKETS"], (200, 1600)),
        # Unseen Test (18..20)
        make_family("mf_en_19", "EsselWorld Water", ["ESSELWORLD", "WATER KINGDOM PARK", "AMUSEMENT PARK ENTRY"], (800, 4500)),
        make_family("mf_en_20", "Ramoji Film City", ["RAMOJI FILM CITY", "RAMOJI TOURS TICKETS", "STUDIO TOUR PASS"], (1200, 5000)),
        make_family("mf_en_21", "Kingdom of Dreams", ["KINGDOM OF DREAMS", "GREAT INDIAN NAUTANKI CO"], (900, 4200)),
        # Emerging Q4 OOT (21..23)
        make_family("mf_en_22", "Gaming Arcade Zone", ["SMAAASH JUNIOR", "VR GAMING LOUNGE PASS"], (300, 1800)),
        make_family("mf_en_23", "Gokarting Arena", ["TORQ03 GOKARTING", "GOKART RACING TRACK PASS"], (500, 2800)),
        make_family("mf_en_24", "Symphony Orchestra", ["NATIONAL CENTRE PERFORMING ARTS", "NCPA CONCERT TICKETS"], (600, 5500)),
    ],
    "Housing": [
        make_family("mf_ho_01", "NoBroker Rent Pay", ["NOBROKER RENT", "NOBROKER TECHNOLOGIES", "NOBROKER PAY RENT"], (10000, 75000)),
        make_family("mf_ho_02", "MyGate Society", ["MYGATE", "VIVIGAN SMART MYGATE", "MYGATE SOCIETY MAINTENANCE"], (2000, 12000)),
        make_family("mf_ho_03", "NoBrokerHood", ["NOBROKERHOOD", "NOBROKERHOOD SOCIETY CHARGES"], (2500, 11000)),
        make_family("mf_ho_04", "Housing.com Rent", ["HOUSING.COM", "LOCON SOLUTIONS HOUSING", "HOUSING RENT PAY"], (12000, 65000)),
        make_family("mf_ho_05", "CRED RentPay", ["CRED RENTPAY", "DREAMPLUG RENT PAYMENT", "CRED RENT TRANSFER"], (11000, 70000)),
        make_family("mf_ho_06", "Society Maintenance", ["SOCIETY MAINTENANCE", "RWA MONTHLY CHARGES", "APARTMENT OWNERS ASSOC"], (1800, 10000)),
        make_family("mf_ho_07", "Prestige Estate Maint", ["PRESTIGE LAKE RIDGE ASSOC", "PRESTIGE SHANTINIKETAN MAINT"], (3000, 14000)),
        make_family("mf_ho_08", "Sobha City Assoc", ["SOBHA DEVELOPERS ASSOC", "SOBHA CITY MAINTENANCE"], (3500, 15000)),
        make_family("mf_ho_09", "Brigade Metropolis", ["BRIGADE RESIDENCES MAINT", "BRIGADE METROPOLIS ASSOC"], (3000, 13000)),
        make_family("mf_ho_10", "DLF Phase Maint", ["DLF PHASE RWA CHARGES", "DLF FLAT OWNERS ASSOC"], (3500, 18000)),
        make_family("mf_ho_11", "Hiranandani Estate", ["HIRANANDANI ESTATE ASSOC", "HIRANANDANI RESIDENTIAL DUES"], (4000, 20000)),
        make_family("mf_ho_12", "Godrej Properties Dues", ["GODREJ PROPERTIES ASSOC", "GODREJ GARDEN CITY MAINT"], (2800, 13500)),
        make_family("mf_ho_13", "Lodha Fiorenza Maint", ["LODHA FIORENZA ASSOC", "LODHA RESIDENTIAL DUES"], (4500, 22000)),
        make_family("mf_ho_14", "Puravankara Maint", ["PURAVANKARA ASSOC", "PURVA WINDFALL MAINTENANCE"], (3200, 14000)),
        make_family("mf_ho_15", "RWA Maintenance Dues", ["RWA FLAT MAINTENANCE", "RESIDENTIAL HOUSING COOP SOCIETY"], (1500, 8500)),
        # Val (15..17)
        make_family("mf_ho_16", "Tata Housing Dues", ["TATA HOUSING ASSOC", "TATA PROMONT MAINTENANCE"], (3500, 16000)),
        make_family("mf_ho_17", "Salarpuria Sattva Maint", ["SALARPURIA SATTVA ASSOC", "SATTVA GREENAGE CHARGES"], (3000, 14000)),
        make_family("mf_ho_18", "Kolte Patil Assoc", ["KOLTE PATIL LIFE REPUBLIC", "KOLTE PATIL RESIDENTS DUES"], (2500, 11000)),
        # Unseen Test (18..20)
        make_family("mf_ho_19", "Oberoi Realty Dues", ["OBEROI REALTY ASSOC", "OBEROI EXQUISITE MAINT"], (5000, 25000)),
        make_family("mf_ho_20", "Kalpataru Maint", ["KALPATARU RESIDENCY DUES", "KALPATARU TOWERS RWA"], (3500, 17000)),
        make_family("mf_ho_21", "Urban Deep Cleaning", ["URBAN COMPANY DEEP CLEANING", "HOME PAINTING URBAN COMPANY"], (2000, 15000)),
        # Emerging Q4 OOT (21..23)
        make_family("mf_ho_22", "Aparna Sarovar Maint", ["APARNA SAROVAR ASSOC", "APARNA TOWERS MAINTENANCE"], (2800, 12000)),
        make_family("mf_ho_23", "Shapoorji Pallonji Dues", ["SHAPOORJI JOYVILLE ASSOC", "SHAPOORJI RESIDENTIAL MAINT"], (2500, 11500)),
        make_family("mf_ho_24", "Apartment Monthly Rent", ["APARTMENT MONTHLY RENT DR", "FLAT RENT DEBIT LANDLORD"], (12000, 60000)),
    ],
    "Healthcare": [
        make_family("mf_hc_01", "Apollo Pharmacy", ["APOLLO PHARMACY", "APOLLO HOSPITALS PHARMACY", "APOLLO HEALTH DRUG"], (150, 4500)),
        make_family("mf_hc_02", "Netmeds", ["NETMEDS", "NETMEDS MARKETPLACE PHARMACY", "RELIANCE NETMEDS"], (250, 3800)),
        make_family("mf_hc_03", "Tata 1mg", ["TATA 1MG", "1MG TECHNOLOGIES PHARMACY", "TATA 1MG HEALTH"], (200, 4200)),
        make_family("mf_hc_04", "Pharmeasy", ["PHARMEASY", "API HOLDINGS PHARMEASY", "PHARMEASY MEDICINES"], (220, 3900)),
        make_family("mf_hc_05", "Medplus", ["MEDPLUS", "MEDPLUS HEALTH SERVICES", "MEDPLUS PHARMACY OUTLET"], (180, 3500)),
        make_family("mf_hc_06", "Practo", ["PRACTO", "PRACTO TECHNOLOGIES CONSULT", "PRACTO CARE SURGERIES"], (350, 2500)),
        make_family("mf_hc_07", "Dr Lal Pathlabs", ["DR LAL PATHLABS", "DR LAL PATH LABS DIAGNOSTICS"], (400, 5500)),
        make_family("mf_hc_08", "Metropolis Healthcare", ["METROPOLIS", "METROPOLIS HEALTHCARE DIAGNOSTICS"], (450, 6000)),
        make_family("mf_hc_09", "Max Healthcare", ["MAX HEALTHCARE", "MAX SUPER SPECIALITY HOSPITAL"], (800, 35000)),
        make_family("mf_hc_10", "Fortis Hospital", ["FORTIS HOSPITAL", "FORTIS HEALTHCARE HOSPITALS"], (900, 40000)),
        make_family("mf_hc_11", "Manipal Hospitals", ["MANIPAL HOSPITALS", "MANIPAL HEALTH ENTERPRISES"], (850, 38000)),
        make_family("mf_hc_12", "Apollo Hospitals", ["APOLLO HOSPITALS", "APOLLO CLINIC OUTLET"], (750, 35000)),
        make_family("mf_hc_13", "Medanta The Medicity", ["MEDANTA", "GLOBAL HEALTH MEDANTA HOSPITAL"], (1000, 45000)),
        make_family("mf_hc_14", "Cult.fit Gym", ["CULT.FIT", "CUREFIT HEALTHCARE", "CULT GYM MEMBERSHIP"], (999, 14999)),
        make_family("mf_hc_15", "Clove Dental", ["CLOVE DENTAL", "STAR DENTAL CLOVE CLINIC"], (500, 12000)),
        # Val (15..17)
        make_family("mf_hc_16", "SRL Diagnostics", ["SRL DIAGNOSTICS", "SRL LIMITED PATH LAB", "SRL PATHOLOGY"], (350, 4500)),
        make_family("mf_hc_17", "Narayana Health", ["NARAYANA HEALTH", "NARAYANA HRUDAYALAYA HOSPITAL"], (800, 30000)),
        make_family("mf_hc_18", "Aster DM Hospital", ["ASTER DM HEALTHCARE", "ASTER HOSPITAL PHARMACY"], (650, 25000)),
        # Unseen Test (18..20)
        make_family("mf_hc_19", "Cloudnine Maternity", ["CLOUDNINE HOSPITAL", "KIDS CLINIC CLOUDNINE"], (1200, 45000)),
        make_family("mf_hc_20", "Gold's Gym India", ["GOLDS GYM", "GOLDS GYM FITNESS MEMBERSHIP"], (1500, 18000)),
        make_family("mf_hc_21", "Wellness Forever", ["WELLNESS FOREVER", "WELLNESS FOREVER PHARMACIES"], (200, 4000)),
        # Emerging Q4 OOT (21..23)
        make_family("mf_hc_22", "Healthians Lab", ["HEALTHIANS", "EXPEDIENT HEALTHCARE HEALTHIANS"], (450, 3500)),
        make_family("mf_hc_23", "Eye-Q Hospital", ["EYE-Q SUPER SPECIALITY EYE CARE"], (500, 15000)),
        make_family("mf_hc_24", "Anytime Fitness", ["ANYTIME FITNESS", "ANYTIME FITNESS GYM DUES"], (1800, 21000)),
    ],
    "Subscriptions": [
        make_family("mf_sb_01", "Netflix India", ["NETFLIX", "NETFLIX ENTERTAINMENT IND", "NETFLIX SUBSCRIPTION"], (199, 649)),
        make_family("mf_sb_02", "Amazon Prime", ["AMAZON PRIME", "AMAZON DIGITAL PRIME VIDEO"], (299, 1499)),
        make_family("mf_sb_03", "Disney+ Hotstar", ["HOTSTAR", "NOVI DIGITAL HOTSTAR", "DISNEY HOTSTAR SUB"], (149, 1499)),
        make_family("mf_sb_04", "Spotify India", ["SPOTIFY", "SPOTIFY INDIA ENTERTAINMENT", "SPOTIFY PREMIUM"], (119, 179)),
        make_family("mf_sb_05", "YouTube Premium", ["YOUTUBE PREMIUM", "GOOGLE YOUTUBE MEMBERSHIP"], (129, 399)),
        make_family("mf_sb_06", "Apple Services", ["APPLE.COM/BILL", "APPLE SERVICES ITUNES", "ICLOUD STORAGE SUB"], (75, 999)),
        make_family("mf_sb_07", "SonyLIV", ["SONYLIV", "SONY PICTURES NETWORKS SONYLIV"], (299, 999)),
        make_family("mf_sb_08", "Zee5 Premium", ["ZEE5", "ZEE ENTERTAINMENT ZEE5 SUB"], (199, 899)),
        make_family("mf_sb_09", "Google One Storage", ["GOOGLE ONE", "GOOGLE STORAGE SUBSCRIPTION"], (130, 650)),
        make_family("mf_sb_10", "Microsoft 365", ["MICROSOFT 365", "MSFT MICROSOFT SUBSCRIPTION"], (489, 4899)),
        make_family("mf_sb_11", "The Ken", ["THE KEN", "THE KEN MEDIA SUBSCRIPTION"], (500, 3200)),
        make_family("mf_sb_12", "ET Prime", ["ET PRIME", "ECONOMIC TIMES PRIME SUB"], (399, 2999)),
        make_family("mf_sb_13", "ChatGPT Plus", ["OPENAI CHATGPT", "CHATGPT SUBSCRIPTION IND"], (1650, 2000)),
        make_family("mf_sb_14", "Canva Subscription", ["CANVA PTY LTD", "CANVA PRO DESIGN SUB"], (499, 3999)),
        make_family("mf_sb_15", "Audible India", ["AUDIBLE INDIA", "AMAZON AUDIBLE MEMBERSHIP"], (199, 599)),
        # Val (15..17)
        make_family("mf_sb_16", "JioCinema Premium", ["JIOCINEMA", "RELIANCE JIO CINEMA PREMIUM"], (29, 299)),
        make_family("mf_sb_17", "Gaana Plus", ["GAANA PLUS", "GAMMA GAANA MUSIC SUBSCRIPTION"], (99, 399)),
        make_family("mf_sb_18", "Times Prime", ["TIMES PRIME", "TIMES INTERNET TIMES PRIME"], (899, 1299)),
        # Unseen Test (18..20)
        make_family("mf_sb_19", "Grammarly Sub", ["GRAMMARLY", "GRAMMARLY PREMIUM WRITING SUB"], (950, 4500)),
        make_family("mf_sb_20", "Medium Membership", ["MEDIUM", "A MEDIUM CORPORATION MEMBERSHIP"], (350, 1800)),
        make_family("mf_sb_21", "Duolingo Super", ["DUOLINGO", "DUOLINGO LANGUAGE LEARNING SUB"], (299, 1499)),
        # Emerging Q4 OOT (21..23)
        make_family("mf_sb_22", "Headspace Meditation", ["HEADSPACE", "HEADSPACE MEDITATION HEALTH SUB"], (499, 1999)),
        make_family("mf_sb_23", "LinkedIn Premium", ["LINKEDIN", "LINKEDIN IRELAND SUBSCRIPTION"], (1499, 4500)),
        make_family("mf_sb_24", "Notion Plus", ["NOTION LABS", "NOTION PLUS PRODUCTIVITY SUB"], (400, 2500)),
    ],
    "Financial Services": [
        make_family("mf_fs_01", "HDFC Card Bill", ["HDFC CREDIT CARD AUTOPAY", "HDFC BANK CARD PAYMENT"], (1500, 75000)),
        make_family("mf_fs_02", "ICICI Card Bill", ["ICICI CREDIT CARD PAYMENT", "ICICI BANK CARDS DEBIT"], (1200, 68000)),
        make_family("mf_fs_03", "SBI Card Payment", ["SBI CARD PAYMENT", "SBI CARDS AND PAYMENT SVCS"], (1000, 55000)),
        make_family("mf_fs_04", "Axis Bank Card", ["AXIS BANK CREDIT CARD AUTOPAY", "AXIS CARD PAYMENT"], (1500, 60000)),
        make_family("mf_fs_05", "Amex India", ["AMERICAN EXPRESS", "AMEX CARD PAYMENT INDIA"], (2500, 95000)),
        make_family("mf_fs_06", "Bajaj Finance EMI", ["BAJAJ FINANCE EMI", "BAJAJ FINSERV LOAN DEBIT"], (800, 18500)),
        make_family("mf_fs_07", "Home Credit EMI", ["HOME CREDIT INDIA", "HOME CREDIT PERSONAL LOAN"], (1200, 8500)),
        make_family("mf_fs_08", "Tata Capital Loan", ["TATA CAPITAL FINANCIAL", "TATA CAPITAL LOAN EMI"], (2500, 28000)),
        make_family("mf_fs_09", "Muthoot Finance", ["MUTHOOT FINANCE", "MUTHOOT GOLD LOAN INTEREST"], (1000, 15000)),
        make_family("mf_fs_10", "CRED Card Payment", ["CRED CLUB", "DREAMPLUG CRED PAY CARD DUES"], (2000, 65000)),
        make_family("mf_fs_11", "PayU Payments", ["PAYU PAYMENTS PVT LTD", "PAYU INTERNET SERVICES"], (500, 15000)),
        make_family("mf_fs_12", "Razorpay Software", ["RAZORPAY SOFTWARE", "RAZORPAY PAYMENT GATEWAY"], (300, 18000)),
        make_family("mf_fs_13", "Paytm PG Charges", ["PAYTM PAYMENT GATEWAY", "ONE97 COMMUNICATIONS PG"], (200, 8500)),
        make_family("mf_fs_14", "HDFC Life Insur", ["HDFC LIFE INSURANCE", "HDFC LIFE PREMIUM AUTOPAY"], (1500, 35000)),
        make_family("mf_fs_15", "ICICI Pru Life", ["ICICI PRUDENTIAL LIFE INSURANCE PREMIUM"], (1800, 40000)),
        # Val (15..17)
        make_family("mf_fs_16", "Kotak Mahindra Card", ["KOTAK MAHINDRA BANK CARDS", "KOTAK CARD PAYMENT"], (1200, 45000)),
        make_family("mf_fs_17", "RBL Bank Card", ["RBL BANK CREDIT CARD AUTOPAY", "RBL CARDS DUES"], (1000, 38000)),
        make_family("mf_fs_18", "TVS Credit EMI", ["TVS CREDIT SERVICES", "TVS TWO WHEELER LOAN EMI"], (1500, 6500)),
        # Unseen Test (18..20)
        make_family("mf_fs_19", "IndusInd Card", ["INDUSIND BANK CREDIT CARD BILL", "INDUSIND CARD PAY"], (1500, 50000)),
        make_family("mf_fs_20", "IDFC First Card", ["IDFC FIRST BANK CREDIT CARD AUTOPAY"], (1200, 48000)),
        make_family("mf_fs_21", "Aditya Birla Finance", ["ADITYA BIRLA FINANCE LOAN EMI DEBIT"], (2000, 22000)),
        # Emerging Q4 OOT (21..23)
        make_family("mf_fs_22", "Max Life Insurance", ["MAX LIFE INSURANCE CO LTD PREMIUM DEBIT"], (2500, 32000)),
        make_family("mf_fs_23", "Star Health Insur", ["STAR HEALTH AND ALLIED INSURANCE PREMIUM"], (3000, 28000)),
        make_family("mf_fs_24", "SBI Life Insurance", ["SBI LIFE INSURANCE COMPANY LTD PREMIUM"], (2000, 30000)),
    ],
    "Travel": [
        make_family("mf_tv_01", "MakeMyTrip", ["MAKEMYTRIP", "MAKEMYTRIP INDIA TRAVEL", "MMT TICKETS"], (800, 28000)),
        make_family("mf_tv_02", "Cleartrip", ["CLEARTRIP", "CLEARTRIP TRAVEL SERVICES", "CLEARTRIP AIR"], (900, 25000)),
        make_family("mf_tv_03", "Yatra Online", ["YATRA", "YATRA ONLINE TRAVEL", "YATRA TOURS TICKETS"], (850, 24000)),
        make_family("mf_tv_04", "EaseMyTrip", ["EASEMYTRIP", "EASY TRIP PLANNERS", "EASEMYTRIP AIR"], (800, 22000)),
        make_family("mf_tv_05", "Goibibo", ["GOIBIBO", "IBIBO GROUP GOIBIBO", "GOIBIBO HOTEL TICKET"], (600, 18000)),
        make_family("mf_tv_06", "IRCTC Rail Booking", ["IRCTC", "IRCTC E-TICKETING", "INDIAN RAILWAYS IRCTC"], (250, 5500)),
        make_family("mf_tv_07", "IndiGo Airlines", ["INDIGO AIRLINES", "INTERGLOBE AVIATION INDIGO"], (2500, 22000)),
        make_family("mf_tv_08", "Air India", ["AIR INDIA", "AIR INDIA LIMITED FLIGHT TICKETS"], (3500, 35000)),
        make_family("mf_tv_09", "Vistara", ["VISTARA", "TATA SIA AIRLINES VISTARA"], (3200, 32000)),
        make_family("mf_tv_10", "Akasa Air", ["AKASA AIR", "SNV AVIATION AKASA AIR"], (2200, 18000)),
        make_family("mf_tv_11", "OYO Rooms", ["OYO", "ORAVEL STAYS OYO ROOMS", "OYO HOTELS BOOKING"], (700, 4500)),
        make_family("mf_tv_12", "Treebo Hotels", ["TREEBO HOTELS", "TREEBO INN ACCOMMODATION"], (1200, 6500)),
        make_family("mf_tv_13", "FabHotels", ["FABHOTELS", "CASA2 STAYS FABHOTELS"], (1100, 6000)),
        make_family("mf_tv_14", "Taj Hotels IHCL", ["TAJ HOTELS", "INDIAN HOTELS COMPANY TAJ"], (6000, 45000)),
        make_family("mf_tv_15", "ITC Hotels", ["ITC HOTELS", "ITC LIMITED LUXURY RESORT"], (5500, 42000)),
        # Val (15..17)
        make_family("mf_tv_16", "SpiceJet Flights", ["SPICEJET", "SPICEJET LIMITED AIR TICKETS"], (2200, 16000)),
        make_family("mf_tv_17", "RedBus Tickets", ["REDBUS", "IBIBO REDBUS TRAVELS", "REDBUS TICKETING"], (400, 2800)),
        make_family("mf_tv_18", "AbhiBus Booking", ["ABHIBUS", "LE TRAVENUES ABHIBUS TICKETS"], (350, 2500)),
        # Unseen Test (18..20)
        make_family("mf_tv_19", "Zoomcar Rental", ["ZOOMCAR", "ZOOMCAR INDIA SELF DRIVE"], (1800, 14000)),
        make_family("mf_tv_20", "Marriott India", ["MARRIOTT HOTELS", "MARRIOTT INTERNATIONAL STAYS"], (5500, 55000)),
        make_family("mf_tv_21", "Lemon Tree Hotels", ["LEMON TREE HOTELS", "LEMON TREE PREMIER STAYS"], (2800, 12000)),
        # Emerging Q4 OOT (21..23)
        make_family("mf_tv_22", "Ginger Hotels", ["GINGER HOTELS", "ROOTS CORPORATION GINGER"], (1800, 7500)),
        make_family("mf_tv_23", "Booking.com India", ["BOOKING.COM", "BOOKING DOT COM STAYS"], (1500, 35000)),
        make_family("mf_tv_24", "Agoda Travel", ["AGODA TRAVEL", "AGODA COMPANY PTE LTD FLIGHTS"], (1200, 28000)),
    ],
    "Other Expenses": [
        make_family("mf_oe_01", "Ferns N Petals", ["FERNS N PETALS", "FNP E-RETAIL GIFTS", "FNP FLOWERS"], (350, 3500)),
        make_family("mf_oe_02", "Archies Gifts", ["ARCHIES", "ARCHIES LIMITED GIFT GALLERY"], (150, 2000)),
        make_family("mf_oe_03", "Urban Salon At Home", ["URBAN COMPANY SALON", "URBAN COMPANY BEAUTY SERVICES"], (500, 4500)),
        make_family("mf_oe_04", "BBlunt Salon", ["BBLUNT SALON", "BHABANI BLUNT HAIR DRESSING"], (600, 5500)),
        make_family("mf_oe_05", "Lakme Salon", ["LAKME SALON", "HINDUSTAN UNILEVER LAKME BEAUTY"], (500, 5000)),
        make_family("mf_oe_06", "Heads Up For Tails", ["HEADS UP FOR TAILS", "PET FOOD AND ACCESSORIES"], (300, 4500)),
        make_family("mf_oe_07", "Pet Clinic Vet", ["PET CLINIC ANIMAL HOSPITAL", "VETERINARY DOCTOR FEES"], (400, 3500)),
        make_family("mf_oe_08", "Local Tailor Shop", ["TAILORING CHARGES", "BOUTIQUE STITCHING SUIT"], (200, 3000)),
        make_family("mf_oe_09", "Laundry Dry Clean", ["DRY CLEANING LAUNDRY", "FABRICO LAUNDRY SERVICES"], (150, 2200)),
        make_family("mf_oe_10", "Watch Repair Shop", ["WATCH REPAIR CHARGES", "TITAN SERVICE CENTER REPAIR"], (100, 1500)),
        make_family("mf_oe_11", "Key Maker Locks", ["KEY MAKER HARDWARE", "LOCK REPAIR SERVICE CHARGES"], (80, 800)),
        make_family("mf_oe_12", "Shoe Repair Cobbler", ["SHOE REPAIR POLISH", "COBBLER SERVICE OUTLET"], (50, 600)),
        make_family("mf_oe_13", "Blue Dart Courier", ["BLUE DART EXPRESS", "BLUE DART COURIER SHIPMENT"], (120, 1800)),
        make_family("mf_oe_14", "DTDC Express Courier", ["DTDC COURIER", "DTDC EXPRESS PARCEL CHARGES"], (100, 1400)),
        make_family("mf_oe_15", "Speed Post India", ["SPEED POST", "INDIA POST POSTAGE CHARGES"], (50, 650)),
        # Val (15..17)
        make_family("mf_oe_16", "Kaya Skin Clinic", ["KAYA SKIN CLINIC", "KAYA LIMITED DERMA SERVICES"], (800, 6500)),
        make_family("mf_oe_17", "Geetanjali Salon", ["GEETANJALI SALON", "GEETANJALI HAIR SALON STYLIST"], (700, 6000)),
        make_family("mf_oe_18", "Local Florist Bouquet", ["FRESH FLOWER BOUQUET SHOP", "FLORIST FLOWER DECOR"], (150, 1800)),
        # Unseen Test (18..20)
        make_family("mf_oe_19", "Photo Framing Studio", ["PHOTO STUDIO PRINT", "PICTURE FRAMING CHARGES"], (200, 2500)),
        make_family("mf_oe_20", "Delhivery Courier", ["DELHIVERY", "DELHIVERY COURIER PARCEL EXPRESS"], (120, 1600)),
        make_family("mf_oe_21", "Packers & Movers", ["PACKERS AND MOVERS SHIFTING CHARGES"], (3500, 28000)),
        # Emerging Q4 OOT (21..23)
        make_family("mf_oe_22", "Passport Seva Kendra", ["PASSPORT SEVA KENDRA FEES", "GOI CONSULAR CHARGES"], (1500, 2000)),
        make_family("mf_oe_23", "Car Washing Spa", ["CAR WASHING DETAILING SPA", "SPEED CAR WASH OUTLET"], (350, 2200)),
        make_family("mf_oe_24", "Pest Control Services", ["PEST CONTROL TREATMENT", "URBAN COMPANY PEST CONTROL"], (800, 3800)),
    ],
    "Education": [
        make_family("mf_ed_01", "Coursera", ["COURSERA", "COURSERA INC LEARNING SUB"], (1500, 6500)),
        make_family("mf_ed_02", "Udemy Online", ["UDEMY", "UDEMY ONLINE COURSE PURCHASE"], (450, 3200)),
        make_family("mf_ed_03", "edX Learning", ["EDX", "EDX ONLINE CERTIFICATE FEES"], (1200, 8500)),
        make_family("mf_ed_04", "LinkedIn Learning", ["LINKEDIN LEARNING", "LINKEDIN SUBSCRIPTION COURSE"], (800, 2400)),
        make_family("mf_ed_05", "upGrad Courses", ["UPGRAD", "UPGRAD EDUCATION PRIVATE LTD"], (8000, 95000)),
        make_family("mf_ed_06", "Simplilearn", ["SIMPLILEARN", "SIMPLILEARN SOLUTIONS TRAINING"], (4000, 45000)),
        make_family("mf_ed_07", "Byjus Learning", ["BYJUS", "THINK AND LEARN BYJUS APP"], (2500, 25000)),
        make_family("mf_ed_08", "Unacademy", ["UNACADEMY", "SORTING HAT TECH UNACADEMY PLUS"], (1500, 18000)),
        make_family("mf_ed_09", "Vedantu", ["VEDANTU INNOVATIONS", "VEDANTU ONLINE TUITION"], (1200, 15000)),
        make_family("mf_ed_10", "FIITJEE Coaching", ["FIITJEE", "FIITJEE LTD COACHING FEES"], (5000, 65000)),
        make_family("mf_ed_11", "Allen Career Inst", ["ALLEN CAREER INSTITUTE KOTA", "ALLEN COACHING FEES"], (6000, 75000)),
        make_family("mf_ed_12", "Aakash Institute", ["AAKASH EDUCATIONAL SERVICES", "AAKASH MEDICAL COACHING"], (5500, 70000)),
        make_family("mf_ed_13", "School Tuition Fees", ["SCHOOL QUARTERLY TUITION FEES", "PRIVATE SCHOOL ADMISSION"], (4500, 48000)),
        make_family("mf_ed_14", "College Semester Fees", ["COLLEGE SEMESTER TUITION FEE", "UNIVERSITY EXAM FEES"], (8000, 90000)),
        make_family("mf_ed_15", "DPS School Fees", ["DELHI PUBLIC SCHOOL FEES", "DPS SOCIETY QUARTERLY FEE"], (6500, 38000)),
        # Val (15..17)
        make_family("mf_ed_16", "Great Learning", ["GREAT LEARNING", "GREAT LAKES E-LEARNING COURSES"], (5000, 55000)),
        make_family("mf_ed_17", "Physics Wallah", ["PHYSICS WALLAH", "PW APP ONLINE LIVE COURSE"], (1000, 8500)),
        make_family("mf_ed_18", "Career Launcher", ["CAREER LAUNCHER", "CL EDUCATE TEST PREP FEES"], (3500, 35000)),
        # Unseen Test (18..20)
        make_family("mf_ed_19", "IMS India CAT", ["IMS LEARNING RESOURCES", "IMS CAT COACHING FEES"], (4000, 42000)),
        make_family("mf_ed_20", "Resonance Kota", ["RESONANCE EDUVENTURES", "RESONANCE IIT COACHING DUES"], (5500, 65000)),
        make_family("mf_ed_21", "EuroKids Pre-School", ["EUROKIDS INTERNATIONAL", "EUROKIDS TERM FEE"], (3500, 22000)),
        # Emerging Q4 OOT (21..23)
        make_family("mf_ed_22", "Orchids School", ["ORCHIDS THE INTERNATIONAL SCHOOL TERM FEES"], (5500, 32000)),
        make_family("mf_ed_23", "Cambridge Assessment", ["CAMBRIDGE UNIVERSITY ASSESSMENT FEES"], (2500, 15000)),
        make_family("mf_ed_24", "IGNOU Exam Fees", ["INDIRA GANDHI NATIONAL OPEN UNIV EXAM FEE"], (600, 3500)),
    ],
    # -------------------------------------------------------------------------
    # INCOME CLASSES (6)
    # -------------------------------------------------------------------------
    "Salary": [
        make_family("mf_sa_01", "Infosys Salary", ["INFOSYS TECHNOLOGIES SALARY CR", "INFOSYS LIMITED PAYROLL INWARD"], (35000, 220000)),
        make_family("mf_sa_02", "TCS Payroll", ["TATA CONSULTANCY SERVICES SALARY", "TCS CORP PAYROLL CREDIT"], (32000, 195000)),
        make_family("mf_sa_03", "Wipro Salary", ["WIPRO LIMITED SALARY CREDIT", "WIPRO PAYROLL DIRECT DEPOSIT"], (30000, 180000)),
        make_family("mf_sa_04", "HCL Tech Salary", ["HCL TECHNOLOGIES SALARY CR", "HCL TECH MONTHLY REMUNERATION"], (35000, 210000)),
        make_family("mf_sa_05", "Tech Mahindra", ["TECH MAHINDRA LIMITED SALARY", "TECHM CORP PAYROLL CREDIT"], (28000, 175000)),
        make_family("mf_sa_06", "Cognizant Technology", ["COGNIZANT TECH SOLUTIONS SALARY", "CTS PAYROLL INWARD DIRECT"], (35000, 230000)),
        make_family("mf_sa_07", "Accenture India", ["ACCENTURE SOLUTIONS SALARY", "ACCENTURE SERVICES PAYROLL"], (40000, 260000)),
        make_family("mf_sa_08", "Capgemini India", ["CAPGEMINI TECHNOLOGY SERVICES SALARY"], (32000, 190000)),
        make_family("mf_sa_09", "Amazon Dev Center", ["AMAZON DEVELOPMENT CENTRE INDIA SALARY"], (65000, 450000)),
        make_family("mf_sa_10", "Microsoft India", ["MICROSOFT INDIA R&D SALARY", "MICROSOFT PAYROLL INWARD"], (70000, 500000)),
        make_family("mf_sa_11", "Google India", ["GOOGLE INDIA PVT LTD SALARY CR", "GOOGLE CORP PAYROLL DIRECT"], (75000, 550000)),
        make_family("mf_sa_12", "Flipkart Internet", ["FLIPKART INTERNET SALARY CREDIT", "FLIPKART TECH MONTHLY PAY"], (50000, 320000)),
        make_family("mf_sa_13", "HDFC Bank Payroll", ["HDFC BANK SALARY DISBURSEMENT", "HDFC BANK CORP SALARY INFLOW"], (35000, 250000)),
        make_family("mf_sa_14", "ICICI Bank Salary", ["ICICI BANK SALARY CREDIT", "ICICI CORP SALARY INWARD"], (35000, 240000)),
        make_family("mf_sa_15", "Govt Treasury Salary", ["GOVT OF INDIA SALARY DISBURSEMENT", "CENTRAL GOVT EMP SALARY CR"], (45000, 180000)),
        # Val (15..17)
        make_family("mf_sa_16", "Larsen & Toubro", ["LARSEN AND TOUBRO SALARY CR", "L&T CORP PAYROLL INFLOW"], (38000, 240000)),
        make_family("mf_sa_17", "Reliance Industries", ["RELIANCE INDUSTRIES SALARY", "RIL GROUP PAYROLL INWARD"], (42000, 280000)),
        make_family("mf_sa_18", "Deloitte India", ["DELOITTE CONSULTING SALARY CR", "DELOITTE INDIA PAYROLL"], (45000, 310000)),
        # Unseen Test (18..20)
        make_family("mf_sa_19", "PwC India Payroll", ["PRICEWATERHOUSECOOPERS SALARY", "PWC SERVICES PAYROLL CR"], (45000, 300000)),
        make_family("mf_sa_20", "EY India Salary", ["ERNST AND YOUNG SERVICES SALARY", "EY CORP PAYROLL CR"], (44000, 290000)),
        make_family("mf_sa_21", "KPMG India Payroll", ["KPMG ASSURANCE AND CONSULTING SALARY"], (42000, 280000)),
        # Emerging Q4 OOT (21..23)
        make_family("mf_sa_22", "Bharti Airtel Salary", ["BHARTI AIRTEL LIMITED SALARY", "AIRTEL CORP PAYROLL CR"], (40000, 260000)),
        make_family("mf_sa_23", "State Bank of India", ["STATE BANK OF INDIA STAFF SALARY CR"], (38000, 195000)),
        make_family("mf_sa_24", "Pay Commission Govt", ["STATE GOVT TREASURY PAYROLL DISBURSEMENT"], (40000, 185000)),
    ],
    "Freelance & Consulting": [
        make_family("mf_fc_01", "Upwork Escrow", ["UPWORK ESCROW INC REMITTANCE", "UPWORK PAYOUT INWARD"], (8000, 140000)),
        make_family("mf_fc_02", "Fiverr Int", ["FIVERR INTERNATIONAL PAYOUT", "FIVERR REVENUE CREDIT"], (4000, 75000)),
        make_family("mf_fc_03", "Toptal Escrow", ["TOPTAL LLC REMITTANCE INWARD", "TOPTAL TALENT DISBURSEMENT"], (25000, 280000)),
        make_family("mf_fc_04", "Deel Payroll", ["DEEL INC CONTRACTOR DISBURSEMENT", "DEEL PAYROLL CONTRACTOR CR"], (20000, 250000)),
        make_family("mf_fc_05", "Payoneer Payout", ["PAYONEER REMITTANCE INWARD", "PAYONEER TECH DISBURSEMENT"], (6000, 120000)),
        make_family("mf_fc_06", "Freelancer.com", ["FREELANCER INTERNATIONAL DISBURSEMENT"], (3500, 65000)),
        make_family("mf_fc_07", "Stripe Payout", ["STRIPE CONNECT DISBURSEMENT CR", "STRIPE PAYMENTS INWARD"], (5000, 160000)),
        make_family("mf_fc_08", "Razorpay Freelance", ["RAZORPAY LINK DISBURSEMENT CR", "RAZORPAYX PROFESSIONAL FEE"], (4500, 130000)),
        make_family("mf_fc_09", "RazorpayX Payout", ["RAZORPAYX VENDOR PAYOUT", "RAZORPAYX CONSULTING INFLOW"], (8000, 150000)),
        make_family("mf_fc_10", "Consulting Retainer", ["MONTHLY CONSULTING RETAINER CR", "STRATEGIC ADVISORY RETAINER"], (15000, 180000)),
        make_family("mf_fc_11", "Software Dev Services", ["SOFTWARE DEV SERVICES INVOICE PAYMENT", "FULL STACK CONTRACT FEE"], (12000, 160000)),
        make_family("mf_fc_12", "UI/UX Contract", ["UI/UX DESIGN SERVICES INWARD", "PRODUCT DESIGN CONTRACT FEE"], (8000, 95000)),
        make_family("mf_fc_13", "Marketing Retainer", ["DIGITAL MARKETING RETAINER FEE", "GROWTH CONSULTING INFLOW"], (10000, 120000)),
        make_family("mf_fc_14", "Content Writing", ["TECHNICAL CONTENT WRITING FEES", "COPYWRITING SERVICES PAYMENT"], (3500, 45000)),
        make_family("mf_fc_15", "Legal Advisory", ["LEGAL ADVISORY CONSULTING FEES", "LEGAL RETAINER INFLOW"], (12000, 140000)),
        # Val (15..17)
        make_family("mf_fc_16", "Contra Freelance", ["CONTRA PAYMENTS INWARD", "CONTRA INDEPENDENT CONTRACTOR"], (6000, 85000)),
        make_family("mf_fc_17", "PeoplePerHour", ["PEOPLE PER HOUR REVENUE CR", "PPH FREELANCE PAYMENT"], (4500, 65000)),
        make_family("mf_fc_18", "Remote.com Contractor", ["REMOTE TECHNOLOGY CONTRACTOR DISBURSEMENT"], (22000, 260000)),
        # Unseen Test (18..20)
        make_family("mf_fc_19", "Lemon.io Freelance", ["LEMON IO DEV PAYOUT", "LEMON TECH SERVICES INFLOW"], (25000, 240000)),
        make_family("mf_fc_10_2", "Architect Design Fee", ["ARCHITECTURAL DESIGN CONSULTANCY FEE CR"], (15000, 180000)),
        make_family("mf_fc_21", "Financial Advisory", ["FINANCIAL CONSULTING ADVISORY INWARD CR"], (12000, 150000)),
        # Emerging Q4 OOT (21..23)
        make_family("mf_fc_22", "Video Editing Contract", ["VIDEO PRODUCTION POST PROCESSING CONTRACT"], (5000, 65000)),
        make_family("mf_fc_23", "Data Science Consulting", ["DATA SCIENCE MODELING SERVICES INVOICE"], (18000, 220000)),
        make_family("mf_fc_24", "Product Management Fee", ["FRACTIONAL PRODUCT MANAGEMENT RETAINER"], (20000, 250000)),
    ],
    "Investment Returns": [
        make_family("mf_ir_01", "Zerodha Broking", ["ZERODHA BROKING LTD PAYOUT", "ZERODHA WITHDRAWAL INFLOW"], (1500, 180000)),
        make_family("mf_ir_02", "Groww Nextbillion", ["GROWW NEXTBILLION TECHNOLOGY PAYOUT", "GROWW WITHDRAWAL CR"], (1200, 160000)),
        make_family("mf_ir_03", "Angel One", ["ANGEL ONE LIMITED PAYOUT", "ANGEL BROKING WITHDRAWAL CR"], (1000, 150000)),
        make_family("mf_ir_04", "Upstox RKSV", ["RKSV SECURITIES UPSTOX PAYOUT", "UPSTOX WITHDRAWAL INWARD"], (1000, 140000)),
        make_family("mf_ir_05", "ICICI Direct", ["ICICI SECURITIES DIRECT PAYOUT", "ICICI DIRECT INWARD CR"], (1500, 175000)),
        make_family("mf_ir_06", "Motilal Oswal", ["MOTILAL OSWAL FINANCIAL SERVICES PAYOUT"], (2000, 190000)),
        make_family("mf_ir_07", "HDFC Mutual Fund", ["HDFC MUTUAL FUND REDEMPTION PAYOUT", "HDFC AMC DIVIDEND"], (2500, 220000)),
        make_family("mf_ir_08", "SBI Mutual Fund", ["SBI MUTUAL FUND DIVIDEND PAYOUT", "SBI AMC REDEMPTION CR"], (2000, 200000)),
        make_family("mf_ir_09", "ICICI Pru Mutual Fund", ["ICICI PRUDENTIAL MUTUAL FUND REDEMPTION"], (2200, 210000)),
        make_family("mf_ir_10", "Nippon Mutual Fund", ["NIPPON INDIA MUTUAL FUND PAYOUT", "NIPPON AMC REDEMPTION"], (1800, 185000)),
        make_family("mf_ir_11", "Mirae Asset AMC", ["MIRAE ASSET MUTUAL FUND REDEMPTION CR"], (2000, 195000)),
        make_family("mf_ir_12", "RBI Floating Bond", ["RESERVE BANK OF INDIA BOND INTEREST CR", "RBI BOND COUPON"], (1500, 45000)),
        make_family("mf_ir_13", "Treasury Bill Maturity", ["TREASURY BILL REDEMPTION INFLOW", "RBI T-BILL MATURITY"], (8000, 250000)),
        make_family("mf_ir_14", "Sovereign Gold Bond", ["SOVEREIGN GOLD BOND SEMI ANNUAL INTEREST"], (1250, 25000)),
        make_family("mf_ir_15", "Listed Equity Div", ["ACH CR-DIVIDEND CREDIT-LISTED SHARES", "INTERIM DIVIDEND"], (350, 35000)),
        # Val (15..17)
        make_family("mf_ir_16", "Axis Mutual Fund", ["AXIS MUTUAL FUND AMC REDEMPTION PAYOUT CR"], (2000, 190000)),
        make_family("mf_ir_17", "UTI Mutual Fund", ["UTI MUTUAL FUND DIVIDEND DISTRIBUTION CR"], (1500, 140000)),
        make_family("mf_ir_18", "Kotak Mutual Fund", ["KOTAK MAHINDRA AMC MUTUAL FUND REDEMPTION"], (2200, 210000)),
        # Unseen Test (18..20)
        make_family("mf_ir_19", "Tata Mutual Fund", ["TATA MUTUAL FUND REDEMPTION PROCEEDS CR"], (1800, 175000)),
        make_family("mf_ir_20", "5Paisa Capital", ["5PAISA CAPITAL LIMITED TRADING PAYOUT CR"], (1200, 120000)),
        make_family("mf_ir_21", "Dhan Broking Payout", ["DHAN RAISE FINANCIAL WITHDRAWAL INFLOW CR"], (1500, 140000)),
        # Emerging Q4 OOT (21..23)
        make_family("mf_ir_22", "Fixed Deposit Interest", ["QUARTERLY FIXED DEPOSIT INTEREST CREDIT BANK"], (1200, 48000)),
        make_family("mf_ir_23", "Corporate Bond Interest", ["CORPORATE DEBENTURE BOND COUPON INTEREST CR"], (2500, 65000)),
        make_family("mf_ir_24", "SGB Final Redemption", ["SOVEREIGN GOLD BOND FINAL CAPITAL REDEMPTION"], (15000, 180000)),
    ],
    "Business Income": [
        make_family("mf_bi_01", "Razorpay Merchant Set", ["RAZORPAY MERCHANT SETTLEMENT CR", "RAZORPAY PAYOUT TO VENDOR"], (2500, 280000)),
        make_family("mf_bi_02", "Paytm Merchant QR", ["PAYTM BUSINESS QR SETTLEMENT", "ONE97 MERCHANT SETTLEMENT"], (800, 85000)),
        make_family("mf_bi_03", "PhonePe Merchant QR", ["PHONEPE MERCHANT SETTLEMENT DIRECT", "PHONEPE QR INWARD"], (900, 95000)),
        make_family("mf_bi_04", "BharatPe Settlement", ["BHARATPE QR MERCHANT SETTLEMENT", "RESILIENT BHARATPE PAYOUT"], (1000, 90000)),
        make_family("mf_bi_05", "Pine Labs POS Set", ["PINE LABS MERCHANT SETTLEMENT INFLOW", "PINE LABS POS CR"], (2000, 180000)),
        make_family("mf_bi_06", "Mswipe POS Set", ["MSWIPE TECHNOLOGIES MERCHANT SETTLEMENT"], (1500, 120000)),
        make_family("mf_bi_07", "Amazon Seller Central", ["AMAZON SELLER CENTRAL DISBURSEMENT INWARD"], (3500, 320000)),
        make_family("mf_bi_08", "Flipkart Marketplace", ["FLIPKART MARKETPLACE VENDOR SETTLEMENT"], (3000, 290000)),
        make_family("mf_bi_09", "Meesho Supplier Pay", ["MEESHO SUPPLIER DISBURSEMENT INFLOW CR"], (2000, 160000)),
        make_family("mf_bi_10", "Zomato Restaurant Set", ["ZOMATO RESTAURANT PARTNER SETTLEMENT"], (2500, 180000)),
        make_family("mf_bi_11", "Swiggy Partner Pay", ["SWIGGY RESTAURANT PARTNER PAYOUT INWARD"], (2500, 175000)),
        make_family("mf_bi_12", "Urban Company Partner", ["URBAN COMPANY SERVICE PROFESSIONAL EARNINGS"], (1800, 65000)),
        make_family("mf_bi_13", "B2B Commercial Sales", ["B2B COMMERCIAL GOODS SALES INVOICE SETTLEMENT"], (10000, 450000)),
        make_family("mf_bi_14", "Client Invoice Remit", ["CLIENT TRADE INVOICE SETTLEMENT NEFT CR"], (12000, 480000)),
        make_family("mf_bi_15", "Daily Retail Cash Sales", ["DAILY COMMERCIAL RETAIL COUNTER INFLOW CR"], (3000, 95000)),
        # Val (15..17)
        make_family("mf_bi_16", "Google Pay Merchant", ["GOOGLE PAY FOR BUSINESS SETTLEMENT INFLOW"], (1200, 110000)),
        make_family("mf_bi_17", "Cashfree Payments", ["CASHFREE PAYMENTS INDIA MERCHANT SETTLEMENT"], (2500, 210000)),
        make_family("mf_bi_18", "Mosambee POS Pay", ["MOSAMBEE POS CARD SWIPE MERCHANT SETTLEMENT"], (1800, 130000)),
        # Unseen Test (18..20)
        make_family("mf_bi_19", "IndiaMART Lead Trade", ["INDIAMART B2B BUYER PAYMENT SETTLEMENT CR"], (5000, 250000)),
        make_family("mf_bi_20", "JioMart Merchant Set", ["JIOMART MERCHANT PARTNER SETTLEMENT INWARD"], (2500, 180000)),
        make_family("mf_bi_21", "Wholesale Dist Payout", ["WHOLESALE DISTRIBUTOR INVOICE SETTLEMENT"], (8000, 350000)),
        # Emerging Q4 OOT (21..23)
        make_family("mf_bi_22", "Export Remittance Trade", ["EXPORT INWARD TRADE REMITTANCE USD INFLOW"], (25000, 500000)),
        make_family("mf_bi_23", "Contract Manufacturing", ["CONTRACT MANUFACTURING SUPPLY INVOICE CR"], (15000, 450000)),
        make_family("mf_bi_24", "E-Commerce Hub Payout", ["DARK STORE FRANCHISE MONTHLY DISBURSEMENT"], (8000, 160000)),
    ],
    "Rental Income": [
        make_family("mf_ri_01", "Residential Rent In", ["RESIDENTIAL APARTMENT MONTHLY RENT CREDIT"], (12000, 65000)),
        make_family("mf_ri_02", "Tenant Flat Rental", ["MONTHLY FLAT RENT FROM TENANT NEFT INWARD"], (10000, 55000)),
        make_family("mf_ri_03", "Commercial Shop Lease", ["COMMERCIAL RETAIL SHOP MONTHLY LEASE RENT"], (18000, 120000)),
        make_family("mf_ri_04", "Warehouse Space Lease", ["WAREHOUSE INDUSTRIAL SPACE MONTHLY LEASE CR"], (25000, 180000)),
        make_family("mf_ri_05", "Office Floor Lease", ["OFFICE PREMISES COMMERCIAL RENT INWARD"], (30000, 250000)),
        make_family("mf_ri_06", "Co-Living Rent Inward", ["CO-LIVING BEDROOM MONTHLY RENTAL INFLOW"], (7500, 25000)),
        make_family("mf_ri_07", "PG Accom Rent", ["PG ACCOMMODATION MONTHLY RENT INWARD NEFT"], (6000, 22000)),
        make_family("mf_ri_08", "Studio Apartment Rent", ["STUDIO APARTMENT MONTHLY RENT CREDIT"], (9000, 35000)),
        make_family("mf_ri_09", "Villa Vacation Rent", ["VACATION VILLA HOMESTAY LEASE RENTAL INFLOW"], (15000, 95000)),
        make_family("mf_ri_10", "Farmhouse Lease Rent", ["FARMHOUSE LEASE RENT QUARTERLY INFLOW CR"], (20000, 140000)),
        make_family("mf_ri_11", "Agricultural Land Lease", ["AGRICULTURAL FARMLAND ANNUAL LEASE RENT CR"], (25000, 120000)),
        make_family("mf_ri_12", "Basement Storage Lease", ["BASEMENT COMMERCIAL STORAGE SPACE LEASE RENT"], (8000, 45000)),
        make_family("mf_ri_13", "Rooftop Telecom Rent", ["INDUS TOWERS ROOFTOP MOBILE TOWER RENT CR"], (12000, 48000)),
        make_family("mf_ri_14", "Parking Space Rent", ["MONTHLY CAR PARKING SPACE LEASE RENT INWARD"], (1500, 6000)),
        make_family("mf_ri_15", "Penthouse Luxury Rent", ["LUXURY PENTHOUSE MONTHLY LEASE RENT CREDIT"], (35000, 160000)),
        # Val (15..17)
        make_family("mf_ri_16", "Stanza Living PG Rent", ["STANZA LIVING PG TENANT MONTHLY RENT CR"], (8000, 26000)),
        make_family("mf_ri_17", "Zolo Stays Rent In", ["ZOLO STAYS CO-LIVING ROOM RENT PAYMENT CR"], (7500, 24000)),
        make_family("mf_ri_18", "Flat Rental Tenant In", ["MONTHLY APARTMENT RENT CREDIT FROM SHARMA"], (11000, 50000)),
        # Unseen Test (18..20)
        make_family("mf_ri_19", "Industrial Gala Rent", ["INDUSTRIAL GALA MONTHLY SHED LEASE RENT"], (16000, 95000)),
        make_family("mf_ri_20", "Solar Rooftop Land Rent", ["SOLAR ROOFTOP SPACE LEASE RENTAL INFLOW"], (6000, 32000)),
        make_family("mf_ri_21", "ATM Kiosk Space Rent", ["HITACHI PAYMENT ATM SPACE LEASE RENT INFLOW"], (15000, 45000)),
        # Emerging Q4 OOT (21..23)
        make_family("mf_ri_22", "Coworking Desk Rental", ["COWORKING SPACE DEDICATED DESK LEASE RENT"], (7000, 35000)),
        make_family("mf_ri_23", "Godrej Woods Rent In", ["GODREJ RESIDENCY FLAT MONTHLY RENT CREDIT"], (18000, 75000)),
        make_family("mf_ri_24", "Prestige Falcon Rent", ["PRESTIGE FALCON CITY APARTMENT RENT INFLOW"], (16000, 70000)),
    ],
    "Other Income": [
        make_family("mf_oi_01", "App Referral Bonus", ["APP REFERRAL BONUS CREDIT", "REFERRAL REWARD WON", "INVITE FRIEND CASH BONUS"], (50, 1500)),
        make_family("mf_oi_02", "Online Survey Rewards", ["SURVEY REWARD INFLOW", "OPINION SURVEY REWARD CR", "GOOGLE OPINION REWARDS CR"], (25, 1000)),
        make_family("mf_oi_03", "CashKaro Portal", ["CASHKARO CASHBACK CREDIT", "POURING POUNDS CASHBACK", "EARNKARO CASHBACK PAYMENT"], (100, 3500)),
        make_family("mf_oi_04", "Utility Solar Rebate", ["ELECTRICITY REBATE INCENTIVE CR", "SOLAR ROOFTOP NET METERING CR"], (250, 4500)),
        make_family("mf_oi_05", "CRED Cash Reward", ["CRED CASH REWARD INWARD", "CRED BOUNTY WINNINGS"], (50, 2000)),
        make_family("mf_oi_06", "GPay Scratch Card", ["GOOGLE PAY SCRATCH CARD REWARD CR", "GPAY CASHBACK WON"], (15, 800)),
        make_family("mf_oi_07", "Birthday Cash Gift", ["BIRTHDAY CASH GIFT FROM RELATIVE", "BIRTHDAY BLESSING SHAGUN CR"], (500, 15000)),
        make_family("mf_oi_08", "Festive Shagun Gift", ["DIWALI SHAGUN BLESSING INFLOW", "FESTIVE CASH GIFT CR"], (501, 21000)),
        make_family("mf_oi_09", "Contest Prize Credit", ["COMPETITION CONTEST PRIZE WON", "HACKATHON WINNING PRIZE CR"], (1000, 50000)),
        make_family("mf_oi_10", "LPG Govt Subsidy", ["DBT LPG SUBSIDY CREDIT", "MINISTRY OF PETROLEUM DBT SUBSIDY"], (200, 650)),
        make_family("mf_oi_11", "Dispute Compensation", ["GRIEVANCE SETTLEMENT COMPENSATION CR", "CONSUMER DISPUTE REBATE"], (500, 12000)),
        make_family("mf_oi_12", "Insurance Claim Reimb", ["HEALTH INSURANCE CASHLESS CLAIM SETTLEMENT", "TPA MEDICAL CLAIM"], (2000, 85000)),
        make_family("mf_oi_13", "Scrap Material Sale", ["HOUSEHOLD SCRAP MATERIAL SALE CASH", "KABADDI SCRAP METAL RECYCLE"], (150, 3500)),
        make_family("mf_oi_14", "Diwali Annual Bonus", ["ANNUAL DIWALI FESTIVE BONUS INWARD", "FESTIVAL CASH INCENTIVE"], (2000, 45000)),
        make_family("mf_oi_15", "Lucky Draw Prize Won", ["PROMOTIONAL LUCKY DRAW PRIZE WON INFLOW"], (500, 25000)),
        # Val (15..17)
        make_family("mf_oi_16", "Govt PM Kisan DBT", ["PM KISAN SAMMAN NIDHI DBT CREDIT INWARD"], (2000, 2000)),
        make_family("mf_oi_17", "Old Newspaper Sale", ["RADDHI OLD NEWSPAPER SALE CASH PROCEEDS"], (80, 1200)),
        make_family("mf_oi_18", "Used Furniture Sale", ["OLX USED FURNITURE SALE CASH INWARD"], (1000, 18000)),
        # Unseen Test (18..20)
        make_family("mf_oi_19", "Used Car Sale Part", ["CARS24 USED CAR SALE ADVANCE PROCEEDS"], (25000, 250000)),
        make_family("mf_oi_20", "Brokerage Rebate", ["MUTUAL FUND BROKERAGE INCENTIVE REBATE CR"], (200, 3500)),
        make_family("mf_oi_21", "Credit Reward Redemp", ["CREDIT CARD REWARD POINTS CASH CONVERSION CR"], (500, 8500)),
        # Emerging Q4 OOT (21..23)
        make_family("mf_oi_22", "Warranty Claim Settlement", ["ELECTRONICS WARRANTY CLAIM SETTLEMENT INFLOW"], (800, 14000)),
        make_family("mf_oi_23", "Flight Delay Compensation", ["AIRLINE FLIGHT CANCELLATION STATUTORY COMPENSATION"], (1500, 10000)),
        make_family("mf_oi_24", "Class Action Rebate", ["LEGAL CONSUMER CLASS ACTION REDRESSAL SETTLEMENT"], (750, 15000)),
    ]
}

# Verify catalog integrity: exactly 19 categories, exactly 24 families each
assert len(MERCHANT_CATALOG) == 19
total_fams = sum(len(fams) for fams in MERCHANT_CATALOG.values())
assert total_fams == 456, f"Expected 456 families, got {total_fams}"
for cat, fams in MERCHANT_CATALOG.items():
    assert len(fams) == 24, f"Category '{cat}' has {len(fams)} families (expected 24)"
print(f"✔ Verified 456 distinct merchant families across 19 canonical categories (24 per category).")

# -----------------------------------------------------------------------------
# 3. DIRECTION-CONDITIONED NARRATIVE TEMPLATES
# -----------------------------------------------------------------------------
EXPENSE_TEMPLATES_TRAIN = [
    "NEFT DR-{merchant}-{rrn}",
    "POS DEBIT: {merchant} TRANS ID {rrn}",
    "POS {merchant} BLR {date} {card}",
    "E-COMMERCE PUR/{merchant}/{rrn}",
    "VISA DEBIT* {merchant} {rrn}",
    "AUTOPAY DEBIT: {merchant} REF#{rrn}",
    "PURCHASE AT {merchant} TXN#{rrn}",
    "Paid to {merchant} via UPI ref {rrn}",
    "UPI/{merchant}/{rrn}/PAYMENT",
    "UPI/{merchant}/{rrn}",
    "IMPS/{rrn}/{merchant}/TRF",
    "{merchant} REF#{rrn}"
]

EXPENSE_TEMPLATES_VAL = [
    "ACH DR {merchant} CORP {rrn}",
    "POS/{merchant}/MUMBAI/{card} REF#{rrn}",
    "E-MANDATE/{merchant}/SUB/{rrn}",
    "MASTERCARD DEBIT/{merchant}/{rrn}",
    "UPI-DEBIT-{merchant}-{rrn}",
    "DIRECT DEBIT {merchant} AUTOPAY"
]

EXPENSE_TEMPLATES_UNSEEN = [
    "RUPAY DEBIT AT {merchant} TXN#{rrn}",
    "ONLINE PAYMENT GATEWAY/{merchant}/{rrn}",
    "STANDING INSTRUCTION DEBIT {merchant}",
    "POS PURCHASE-{merchant}-OUTLET#{rrn}",
    "UPI AUTOPAY DR/{merchant}/{rrn}",
    "BILLPAY DR {merchant} REF#{rrn}"
]

EXPENSE_TEMPLATES_OOT = [
    "Q4 E-COM PUR/{merchant}/{rrn}",
    "HOLIDAY POS DEBIT/{merchant}/{rrn}",
    "SMART CARD RECHARGE/{merchant}/{rrn}",
    "UPI/2026/Q4/{merchant}/{rrn}",
    "AUTOPAY NACH DR {merchant} {rrn}",
    "MERCHANT DEBIT PURCHASE {merchant}"
]

INCOME_TEMPLATES_TRAIN = [
    "NEFT CR-{merchant}-{rrn}",
    "ACH CR: {merchant} SALARY REF {rrn}",
    "RTGS INWARD/{merchant}/{rrn}",
    "IMPS CR/{rrn}/{merchant}/INFLOW",
    "NACH CR {merchant} DIVIDEND {rrn}",
    "UPI/CR/{rrn}/{merchant}",
    "Credited by {merchant} via UPI ref {rrn}",
    "Received from {merchant} ref {rrn}",
    "{merchant} CREDIT INFLOW REF#{rrn}",
    "DIRECT CREDIT: {merchant} {rrn}"
]

INCOME_TEMPLATES_VAL = [
    "INWARD REMITTANCE CR/{merchant}/{rrn}",
    "ACH CREDIT {merchant} CORP DISBURSEMENT",
    "NEFT INFLOW: {merchant} REF#{rrn}",
    "UPI-CREDIT-{merchant}-{rrn}",
    "ONLINE SETTLEMENT CR/{merchant}/{rrn}"
]

INCOME_TEMPLATES_UNSEEN = [
    "DIRECT SALARY / INFLOW CR {merchant} {rrn}",
    "RTGS SETTLEMENT CREDIT: {merchant}",
    "IMPS INWARD TRF/{rrn}/{merchant}",
    "UPI RECEIPT/{merchant}/{rrn}",
    "CREDIT INWARD ADVICE {merchant} REF#{rrn}"
]

INCOME_TEMPLATES_OOT = [
    "Q4 INFLOW CR/{merchant}/{rrn}",
    "YEAR END SETTLEMENT CR {merchant} {rrn}",
    "UPI/2026/Q4/CR/{merchant}/{rrn}",
    "DIRECT INFLOW CREDIT {merchant}",
    "ACH CR BONUS / SETTLEMENT {merchant}"
]

def generate_random_date(start_date: datetime.date, end_date: datetime.date, rng: random.Random) -> str:
    days_range = (end_date - start_date).days
    random_days = rng.randint(0, days_range)
    return (start_date + datetime.timedelta(days=random_days)).isoformat()

def generate_rrn(rng: random.Random) -> str:
    return "".join(rng.choices("0123456789", k=12))

def generate_card(rng: random.Random) -> str:
    return f"XX{rng.randint(1000, 9999)}"

# -----------------------------------------------------------------------------
# 4. PARTITION DATA SYNTHESIS
# -----------------------------------------------------------------------------
def synthesize_partition(
    split_name: str,
    target_counts: Dict[str, int],
    family_slice: Tuple[int, int],
    start_date: datetime.date,
    end_date: datetime.date,
    start_id: int,
    rng: random.Random,
    is_oot: bool = False
) -> Tuple[List[Dict[str, Any]], int]:
    records = []
    curr_id = start_id

    for category, total_target in target_counts.items():
        is_expense = category in EXPENSE_TARGETS
        direction = "expense" if is_expense else "income"

        if is_oot:
            # OOT Mix: exactly 65% recurring (9,750 rows), 35% emerging (5,250 rows)
            fams_recurring = MERCHANT_CATALOG[category][0:15]
            fams_emerging = MERCHANT_CATALOG[category][21:24]
            # Exact recurring targets to sum to 9,750 (65.0%) across all 19 classes
            oot_rec_map = {
                "Food & Dining": 1365, "Groceries": 1268, "Shopping": 975, "Transportation": 975,
                "Utilities": 683, "Entertainment": 488, "Housing": 390, "Healthcare": 390,
                "Subscriptions": 341, "Financial Services": 292, "Travel": 292, "Other Expenses": 195,
                "Education": 146, "Salary": 536, "Freelance & Consulting": 439, "Investment Returns": 341,
                "Business Income": 244, "Rental Income": 195, "Other Income": 195
            }
            rec_target = oot_rec_map.get(category, int(round(total_target * 0.65)))
            emg_target = total_target - rec_target
            family_batches = [(fams_recurring, rec_target, EXPENSE_TEMPLATES_OOT if is_expense else INCOME_TEMPLATES_OOT),
                              (fams_emerging, emg_target, EXPENSE_TEMPLATES_OOT if is_expense else INCOME_TEMPLATES_OOT)]
        else:
            cat_fams = MERCHANT_CATALOG[category][family_slice[0]:family_slice[1]]
            if split_name == "train":
                templates = EXPENSE_TEMPLATES_TRAIN if is_expense else INCOME_TEMPLATES_TRAIN
            elif split_name == "val":
                templates = EXPENSE_TEMPLATES_VAL if is_expense else INCOME_TEMPLATES_VAL
            else:  # unseen_test
                templates = EXPENSE_TEMPLATES_UNSEEN if is_expense else INCOME_TEMPLATES_UNSEEN
            family_batches = [(cat_fams, total_target, templates)]

        for fam_pool, batch_target, tmpl_pool in family_batches:
            base_alloc = batch_target // len(fam_pool)
            rem = batch_target % len(fam_pool)

            for i, fam in enumerate(fam_pool):
                n_fam = base_alloc + (1 if i < rem else 0)
                for _ in range(n_fam):
                    merchant_str = rng.choice(fam["aliases"])
                    # Occasional natural variation: lower case, title case, or uppercase
                    case_style = rng.random()
                    if case_style < 0.2:
                        merchant_str = merchant_str.lower()
                    elif case_style < 0.4:
                        merchant_str = merchant_str.title()

                    template = rng.choice(tmpl_pool)
                    rrn = generate_rrn(rng)
                    card = generate_card(rng)
                    date_str = generate_random_date(start_date, end_date, rng)

                    desc = template.format(merchant=merchant_str, rrn=rrn, card=card, date=date_str)

                    # Amount synthesis within family envelope with boundary cases
                    amt_low, amt_high = fam["amt"]
                    # Add occasional boundary test cases near limits
                    if rng.random() < 0.005:  # 0.5% boundary near ₹1.0
                        amount = round(rng.uniform(1.0, 5.0), 2)
                    elif rng.random() < 0.005:  # 0.5% high boundary near ₹900k-₹1M
                        amount = round(rng.uniform(800000.0, 999999.0), 2)
                    else:
                        amount = round(rng.uniform(amt_low, amt_high), 2)

                    records.append({
                        "synthetic_transaction_id": f"V2_2_{curr_id:07d}",
                        "transaction_direction": direction,
                        "ground_truth_category": category,
                        "amount_inr": amount,
                        "description": desc,
                        "transaction_date": date_str,
                        "merchant_family_id": fam["family_id"],
                        "partition_split": split_name,
                        "is_synthetic_marker": 1,
                        "data_version": DATA_GEN_VERSION
                    })
                    curr_id += 1

    rng.shuffle(records)
    return records, curr_id

# -----------------------------------------------------------------------------
# 5. DEDICATED STAGE 1 GUARD DATASET GENERATION (30k Train, 6k Val)
# -----------------------------------------------------------------------------
P2P_PURPOSE_WORDS = ["CHAI SHARE", "DINNER SPLIT", "CAB FARE", "ROOM RENT SHARE", "BIRTHDAY TREAT", "SETTLING BILL", "MOVIE TICKET SHARE", "LUNCH MONEY", "LOAN RETURN", "WEEKEND TRIP SHARE"]
INDIAN_FIRST_NAMES = ["Rahul", "Priya", "Sneha", "Vikram", "Amit", "Pooja", "Ananya", "Rohan", "Deepak", "Neha", "Suresh", "Kavita", "Ramesh", "Aditi", "Manish", "Divya"]
INDIAN_LAST_NAMES = ["Sharma", "Verma", "Singh", "Iyer", "Joshi", "Patel", "Reddy", "Nair", "Das", "Gupta", "Malhotra", "Chopra", "Kumar", "Bhat"]
UPI_BANKS = ["okhdfcbank", "okaxis", "okicici", "ybl", "ibl", "paytm", "apl", "sbi"]

def generate_non_commercial_record(curr_id: int, split_name: str, rng: random.Random) -> Dict[str, Any]:
    c_type = rng.choice(["p2p", "own_account", "refund", "capital", "noise"])
    fn = rng.choice(INDIAN_FIRST_NAMES)
    ln = rng.choice(INDIAN_LAST_NAMES)
    vpa = f"{fn.lower()}.{ln.lower()}{rng.randint(10,99)}@{rng.choice(UPI_BANKS)}"
    rrn = generate_rrn(rng)
    amt = round(rng.uniform(50.0, 15000.0), 2)
    date_str = generate_random_date(datetime.date(2026, 1, 1), datetime.date(2026, 9, 30), rng)

    if c_type == "p2p":
        purpose = rng.choice(P2P_PURPOSE_WORDS)
        desc_patterns = [
            f"UPI/{rrn}/{fn} {ln}/{purpose}",
            f"Paid to {fn} {ln} {purpose} via UPI ref {rrn}",
            f"UPI-{rrn}-{fn.upper()} {ln.upper()}-{purpose}",
            f"Transfer to {fn} {ln} via UPI ref {rrn}",
            f"Sent Money to {vpa} {purpose} ref#{rrn}"
        ]
        desc = rng.choice(desc_patterns)
        sub_type = "AMBIGUOUS_P2P"
        direction = rng.choice(["expense", "income"])
    elif c_type == "own_account":
        desc_patterns = [
            f"SELF TRANSFER TO OWN HDFC ACCOUNT XX{rng.randint(1000,9999)}",
            f"Credit Card Bill Payment From Primary Savings Account #{rng.randint(1000,9999)}",
            f"AUTO SWEEP TRANSFER TO FD ACCOUNT {rrn}",
            f"INTERNAL FUNDS TRANSFER BETWEEN OWN ACCOUNTS #{rrn}",
            f"TRANSFER TO LINKED OVERDRAFT ACCOUNT XX{rng.randint(1000,9999)}"
        ]
        desc = rng.choice(desc_patterns)
        sub_type = "OWN_ACCOUNT_TRANSFER"
        direction = "expense"
        amt = round(rng.uniform(5000.0, 150000.0), 2)
    elif c_type == "refund":
        merchant = rng.choice(["AMAZON", "FLIPKART", "SWIGGY", "ZOMATO", "MYNTRA", "IRCTC"])
        desc_patterns = [
            f"REFUND FOR CANCELLED ORDER ON {merchant} REF#{rrn}",
            f"REVERSAL OF FAILED POS TRANSACTION CHARGES {rrn}",
            f"CHARGEBACK CREDIT RECEIVED FROM {merchant} REF {rrn}",
            f"REFUND PROCEEDS FROM {merchant} TXN ID {rrn}"
        ]
        desc = rng.choice(desc_patterns)
        sub_type = "REFUND_REVERSAL"
        direction = "income"
    elif c_type == "capital":
        desc_patterns = [
            f"INCOME TAX REFUND FOR AY 2026-27 REF#{rrn}",
            f"REFUND OF SECURITY DEPOSIT FOR APARTMENT LEASE",
            f"POLICY MATURITY PROCEEDS LIC MONEY BACK POLICY CR {rrn}",
            f"INSURANCE SURRENDER VALUE PAYOUT REF#{rrn}",
            f"EPFO FINAL SETTLEMENT PROVIDENT FUND DISBURSEMENT"
        ]
        desc = rng.choice(desc_patterns)
        sub_type = "MANUAL_ACCOUNTING_REVIEW"
        direction = "income"
        amt = round(rng.uniform(10000.0, 500000.0), 2)
    else:  # noise
        desc_patterns = [
            f"Your OTP for netbanking login is {rng.randint(100000,999999)}",
            f"HTTP 504 GATEWAY TIMEOUT on payment gateway probe #{rrn}",
            f"System ping test 127.0.0.1 status 200 OK latency {rng.randint(5,50)}ms",
            f"SERVER REBOOT INITIATED BY DEVOPS REF#{rrn}",
            f"LOREM IPSUM DOLOR SIT AMET CONSECTETUR ADIPISCING ELIT #{rrn}",
            f"Welcome to STS Fintech. Enjoy secure financial intelligence tracking."
        ]
        desc = rng.choice(desc_patterns)
        sub_type = "NON_FINANCIAL_NOISE"
        direction = "expense"
        amt = 1.0

    return {
        "synthetic_transaction_id": f"GUARD_{split_name.upper()}_{curr_id:06d}",
        "binary_label": 1,
        "guard_class": "NON_COMMERCIAL_OR_REVIEW_REQUIRED",
        "sub_category": sub_type,
        "transaction_direction": direction,
        "amount_inr": amt,
        "description": desc,
        "transaction_date": date_str,
        "is_synthetic_marker": 1,
        "data_version": DATA_GEN_VERSION
    }

def build_guard_datasets(
    train_main_records: List[Dict[str, Any]],
    val_main_records: List[Dict[str, Any]],
    rng: random.Random
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # Guard Train: 20k label 0 (commercial) + 10k label 1 (non-commercial) = 30k total (2:1 ratio)
    guard_tr_comm = rng.sample(train_main_records, 20000)
    guard_tr_records = []
    curr_id = 1
    for r in guard_tr_comm:
        guard_tr_records.append({
            "synthetic_transaction_id": f"GUARD_TR_{curr_id:06d}",
            "binary_label": 0,
            "guard_class": "VALID_CLASSIFIABLE_TRANSACTION",
            "sub_category": r["ground_truth_category"],
            "transaction_direction": r["transaction_direction"],
            "amount_inr": r["amount_inr"],
            "description": r["description"],
            "transaction_date": r["transaction_date"],
            "is_synthetic_marker": 1,
            "data_version": DATA_GEN_VERSION
        })
        curr_id += 1

    for _ in range(10000):
        guard_tr_records.append(generate_non_commercial_record(curr_id, "TR", rng))
        curr_id += 1
    rng.shuffle(guard_tr_records)
    df_guard_train = pd.DataFrame(guard_tr_records)

    # Guard Val: 4k label 0 + 2k label 1 = 6k total (2:1 ratio)
    guard_va_comm = rng.sample(val_main_records, 4000)
    guard_va_records = []
    curr_va_id = 1
    for r in guard_va_comm:
        guard_va_records.append({
            "synthetic_transaction_id": f"GUARD_VA_{curr_va_id:06d}",
            "binary_label": 0,
            "guard_class": "VALID_CLASSIFIABLE_TRANSACTION",
            "sub_category": r["ground_truth_category"],
            "transaction_direction": r["transaction_direction"],
            "amount_inr": r["amount_inr"],
            "description": r["description"],
            "transaction_date": r["transaction_date"],
            "is_synthetic_marker": 1,
            "data_version": DATA_GEN_VERSION
        })
        curr_va_id += 1

    for _ in range(2000):
        guard_va_records.append(generate_non_commercial_record(curr_va_id, "VA", rng))
        curr_va_id += 1
    rng.shuffle(guard_va_records)
    df_guard_val = pd.DataFrame(guard_va_records)

    return df_guard_train, df_guard_val

# -----------------------------------------------------------------------------
# 6. INDEPENDENT CHALLENGE SUITE (1,500) & ACCOUNTING REVIEW SUITE (500)
# -----------------------------------------------------------------------------
def build_blind_challenge_suite(rng: random.Random) -> pd.DataFrame:
    records = []
    curr_id = 1
    # 5 groups of 300
    for grp in ["OUT_OF_DISTRIBUTION_AMOUNT", "REFUND_REVERSAL", "NON_FINANCIAL_NOISE", "AMBIGUOUS_P2P", "OWN_ACCOUNT_TRANSFER"]:
        for _ in range(300):
            fn = rng.choice(INDIAN_FIRST_NAMES)
            ln = rng.choice(INDIAN_LAST_NAMES)
            vpa = f"{fn.lower()}{rng.randint(100,999)}@{rng.choice(UPI_BANKS)}"
            rrn = generate_rrn(rng)
            date_str = generate_random_date(datetime.date(2026, 1, 1), datetime.date(2026, 12, 31), rng)

            if grp == "OUT_OF_DISTRIBUTION_AMOUNT":
                if rng.random() < 0.5:
                    amt = round(rng.uniform(0.01, 0.99), 2)
                    desc = f"MICRO DEBIT CARD VERIFICATION PROBE REF#{rrn}"
                else:
                    amt = round(rng.uniform(1000000.01, 50000000.0), 2)
                    desc = f"INSTITUTIONAL TREASURY SOVEREIGN FUND TRANSFER REF#{rrn}"
                direction = rng.choice(["expense", "income"])
            elif grp == "REFUND_REVERSAL":
                merchant = rng.choice(["AMAZON", "FLIPKART", "MYNTRA", "ZEPTO", "IRCTC", "AIRTEL"])
                desc = rng.choice([
                    f"REFUND FOR FAILED TRANSACTION ON {merchant} #{rrn}",
                    f"CHARGEBACK REVERSAL CREDIT - {merchant}",
                    f"REVERSAL OF ERRONEOUS DEBIT {merchant} REF#{rrn}"
                ])
                direction = "income"
                amt = round(rng.uniform(100.0, 15000.0), 2)
            elif grp == "NON_FINANCIAL_NOISE":
                desc = rng.choice([
                    f"Your secret OTP for banking login is {rng.randint(100000,999999)}",
                    f"HTTP 504 GATEWAY TIMEOUT upstream server error",
                    f"PING TEST 200 OK latency {rng.randint(5,30)}ms ref#{rrn}",
                    f"SERVER REBOOT SCHEDULED TONIGHT AT MIDNIGHT",
                    f"Package delivered to front security gate room #104"
                ])
                direction = "expense"
                amt = 1.0
            elif grp == "AMBIGUOUS_P2P":
                purpose = rng.choice(["CHAI SHARE", "SETTLING DINNER BILL", "ROOM RENT SPLIT", "WEEKEND EXPENSES", "LOAN RETURN"])
                desc = rng.choice([
                    f"UPI-{rrn}-{fn.upper()} {ln.upper()}-{purpose}",
                    f"Paid to {fn} {ln} {purpose} via {vpa}",
                    f"Transfer to {fn} {ln} via UPI ref {rrn}",
                    f"Upi/P2P/{rrn}/{fn} {ln}/{purpose}"
                ])
                direction = rng.choice(["expense", "income"])
                amt = round(rng.uniform(50.0, 8500.0), 2)
            else:  # OWN_ACCOUNT_TRANSFER
                desc = rng.choice([
                    f"Credit Card Bill Payment From Primary Savings Account #{rng.randint(1000,9999)}",
                    f"SELF TRANSFER TO OWN ICICI ACCOUNT XX{rng.randint(1000,9999)}",
                    f"AUTO SWEEP TO FIXED DEPOSIT ACCOUNT #{rrn}",
                    f"TRANSFER TO LINKED CURRENT ACCOUNT XX{rng.randint(1000,9999)}"
                ])
                direction = "expense"
                amt = round(rng.uniform(2000.0, 150000.0), 2)

            records.append({
                "synthetic_transaction_id": f"BLIND_CHAL_{curr_id:04d}",
                "transaction_direction": direction,
                "ground_truth_category": "ABSTAIN",
                "expected_action": "ABSTAIN",
                "challenge_category": grp,
                "amount_inr": amt,
                "description": desc,
                "transaction_date": date_str,
                "is_synthetic_marker": 1,
                "data_version": DATA_GEN_VERSION
            })
            curr_id += 1

    rng.shuffle(records)
    return pd.DataFrame(records)

def build_blind_accounting_review(rng: random.Random) -> pd.DataFrame:
    records = []
    curr_id = 1
    # 5 groups of 100
    for reason in ["TAX_REFUND_REVIEW", "SECURITY_DEPOSIT_RETURN", "POLICY_MATURITY_PROCEEDS", "INSURANCE_SURRENDER_VALUE", "PROVIDENT_FUND_SETTLEMENT"]:
        for _ in range(100):
            rrn = generate_rrn(rng)
            date_str = generate_random_date(datetime.date(2026, 1, 1), datetime.date(2026, 12, 31), rng)

            if reason == "TAX_REFUND_REVIEW":
                desc = rng.choice([
                    f"INCOME TAX REFUND FOR AY 2026-27 REF#{rrn}",
                    f"ITR REFUND FROM CPC BANGALORE REF {rrn}",
                    f"DIRECT TAX REFUND ADVICE CREDIT #{rrn}"
                ])
                amt = round(rng.uniform(2500.0, 85000.0), 2)
            elif reason == "SECURITY_DEPOSIT_RETURN":
                desc = rng.choice([
                    f"REFUND OF SECURITY DEPOSIT FOR APARTMENT #{rng.randint(101,909)}",
                    f"SECURITY DEPOSIT RETURN - BROADBAND MODEM REF#{rrn}",
                    f"REFUND OF EXCESS SECURITY DEPOSIT LEASE TERMINATION"
                ])
                amt = round(rng.uniform(3000.0, 65000.0), 2)
            elif reason == "POLICY_MATURITY_PROCEEDS":
                desc = rng.choice([
                    f"POLICY MATURITY PROCEEDS LIC MONEY BACK CR {rrn}",
                    f"LIC MONEY BACK POLICY CR UPI/CR/{rrn}",
                    f"LIFE INSURANCE ENDOWMENT MATURITY PROCEEDS #{rrn}"
                ])
                amt = round(rng.uniform(50000.0, 750000.0), 2)
            elif reason == "INSURANCE_SURRENDER_VALUE":
                desc = rng.choice([
                    f"INSURANCE SURRENDER VALUE REF#{rrn}",
                    f"Upi/Insurance Surrender Value/{rrn}/Payment",
                    f"EARLY POLICY TERMINATION SURRENDER PAYOUT #{rrn}"
                ])
                amt = round(rng.uniform(25000.0, 450000.0), 2)
            else:  # PROVIDENT_FUND_SETTLEMENT
                desc = rng.choice([
                    f"EPFO FINAL SETTLEMENT PROVIDENT FUND PROCEEDS",
                    f"PROVIDENT FUND FULL AND FINAL SETTLEMENT REF#{rrn}",
                    f"EPFO PENSION BENEFIT SETTLEMENT NEFT CR {rrn}"
                ])
                amt = round(rng.uniform(40000.0, 950000.0), 2)

            records.append({
                "synthetic_transaction_id": f"BLIND_REV_{curr_id:04d}",
                "transaction_direction": "income",
                "ground_truth_category": "ABSTAIN",
                "expected_action": "ABSTAIN",
                "reason_code": reason,
                "amount_inr": amt,
                "description": desc,
                "transaction_date": date_str,
                "is_synthetic_marker": 1,
                "data_version": DATA_GEN_VERSION
            })
            curr_id += 1

    rng.shuffle(records)
    return pd.DataFrame(records)

# -----------------------------------------------------------------------------
# 7. MAIN ORCHESTRATION & CRYPTOGRAPHIC MANIFEST
# -----------------------------------------------------------------------------
def compute_sha256(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def run_v2_2_generation(out_dir: str = OUTPUT_DIR, blind_out_dir: str = BLIND_DIR, seed: int = GLOBAL_SEED) -> Dict[str, Any]:
    print("=" * 80)
    print("STS FINTECH - STEP 7.4B-3 / PHASE 4.2E.2B: V2.2 DATASET GENERATION")
    print("=" * 80)
    rng = random.Random(seed)

    q1_q3_start = datetime.date(2026, 1, 1)
    q1_q3_end = datetime.date(2026, 9, 30)
    q4_start = datetime.date(2026, 10, 1)
    q4_end = datetime.date(2026, 12, 31)

    all_targets = {**EXPENSE_TARGETS, **INCOME_TARGETS}
    train_targets = {k: int(round(v * 0.65)) for k, v in all_targets.items()}
    val_targets = {k: int(round(v * 0.10)) for k, v in all_targets.items()}
    unseen_targets = {k: int(round(v * 0.10)) for k, v in all_targets.items()}
    oot_targets = {k: int(round(v * 0.15)) for k, v in all_targets.items()}

    assert sum(train_targets.values()) == 65000
    assert sum(val_targets.values()) == 10000
    assert sum(unseen_targets.values()) == 10000
    assert sum(oot_targets.values()) == 15000

    print("\n[1/6] Synthesizing 100,000 Main Dataset Records...")
    next_id = 1
    # Train: slice (0, 15)
    train_recs, next_id = synthesize_partition("train", train_targets, (0, 15), q1_q3_start, q1_q3_end, next_id, rng)
    # Val: slice (15, 18)
    val_recs, next_id = synthesize_partition("val", val_targets, (15, 18), q1_q3_start, q1_q3_end, next_id, rng)
    # Unseen: slice (18, 21)
    unseen_recs, next_id = synthesize_partition("unseen_test", unseen_targets, (18, 21), q1_q3_start, q1_q3_end, next_id, rng)
    # OOT: mix (0..15 recurring, 21..24 emerging)
    oot_recs, next_id = synthesize_partition("oot_test", oot_targets, (0, 15), q4_start, q4_end, next_id, rng, is_oot=True)

    df_train = pd.DataFrame(train_recs)
    df_val = pd.DataFrame(val_recs)
    df_unseen = pd.DataFrame(unseen_recs)
    df_oot = pd.DataFrame(oot_recs)
    df_full = pd.concat([df_train, df_val, df_unseen, df_oot], ignore_index=True)

    assert len(df_train) == 65000
    assert len(df_val) == 10000
    assert len(df_unseen) == 10000
    assert len(df_oot) == 15000
    assert len(df_full) == 100000
    print(f"  ✔ Train: {len(df_train):,} | Val: {len(df_val):,} | Unseen: {len(df_unseen):,} | OOT: {len(df_oot):,}")
    print(f"  ✔ Full Main: {len(df_full):,} records.")

    print("\n[2/6] Building Dedicated Stage 1 Guard Datasets (30k Train, 6k Val)...")
    df_guard_train, df_guard_val = build_guard_datasets(train_recs, val_recs, rng)
    assert len(df_guard_train) == 30000
    assert len(df_guard_val) == 6000
    print(f"  ✔ Guard Train: {len(df_guard_train):,} (20k Commercial : 10k Non-Commercial)")
    print(f"  ✔ Guard Val:   {len(df_guard_val):,} (4k Commercial : 2k Non-Commercial)")

    print("\n[3/6] Building Blind Challenge Suite (1,500) & Accounting Review Suite (500)...")
    df_chal = build_blind_challenge_suite(rng)
    df_rev = build_blind_accounting_review(rng)
    assert len(df_chal) == 1500
    assert len(df_rev) == 500
    print(f"  ✔ Blind Challenge: {len(df_chal):,} | Blind Review: {len(df_rev):,}")

    print("\n[4/6] Exporting CSV Artifacts...")
    p_dev_train = os.path.join(out_dir, "personal_v2_2_dev_train.csv")
    p_dev_val = os.path.join(out_dir, "personal_v2_2_dev_val.csv")
    p_guard_train = os.path.join(out_dir, "personal_v2_2_guard_train.csv")
    p_guard_val = os.path.join(out_dir, "personal_v2_2_guard_val.csv")
    p_full = os.path.join(out_dir, "personal_transactions_synthetic_v2_2_full.csv")

    p_unseen_blind = os.path.join(blind_out_dir, "personal_v2_2_unseen_merchant_test_blind.csv")
    p_oot_blind = os.path.join(blind_out_dir, "personal_v2_2_oot_test_blind.csv")
    p_chal_blind = os.path.join(blind_out_dir, "personal_v2_2_adversarial_challenge_blind.csv")
    p_rev_blind = os.path.join(blind_out_dir, "personal_v2_2_accounting_review_blind.csv")

    df_train.to_csv(p_dev_train, index=False)
    df_val.to_csv(p_dev_val, index=False)
    df_guard_train.to_csv(p_guard_train, index=False)
    df_guard_val.to_csv(p_guard_val, index=False)
    df_full.to_csv(p_full, index=False)

    df_unseen.to_csv(p_unseen_blind, index=False)
    df_oot.to_csv(p_oot_blind, index=False)
    df_chal.to_csv(p_chal_blind, index=False)
    df_rev.to_csv(p_rev_blind, index=False)

    print("\n[5/6] Computing Cryptographic SHA-256 Hashes...")
    file_map = {
        "personal_v2_2_dev_train.csv": p_dev_train,
        "personal_v2_2_dev_val.csv": p_dev_val,
        "personal_v2_2_guard_train.csv": p_guard_train,
        "personal_v2_2_guard_val.csv": p_guard_val,
        "personal_transactions_synthetic_v2_2_full.csv": p_full,
        "blind/personal_v2_2_unseen_merchant_test_blind.csv": p_unseen_blind,
        "blind/personal_v2_2_oot_test_blind.csv": p_oot_blind,
        "blind/personal_v2_2_adversarial_challenge_blind.csv": p_chal_blind,
        "blind/personal_v2_2_accounting_review_blind.csv": p_rev_blind,
    }

    checksums = {rel_name: compute_sha256(path) for rel_name, path in file_map.items()}
    for rel_name, h in checksums.items():
        print(f"  ✔ {rel_name}: {h}")

    print("\n[6/6] Generating Manifest JSON...")
    manifest = {
        "dataset_name": "personal_finance_classifier_v2_2_synthetic_dataset",
        "version": DATA_GEN_VERSION,
        "generation_timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "global_random_seed": seed,
        "total_main_records": 100000,
        "total_guard_train_records": 30000,
        "total_guard_val_records": 6000,
        "total_challenge_records": 1500,
        "total_review_records": 500,
        "merchant_catalog_family_count": 456,
        "merchant_families_per_class": 24,
        "canonical_classes_count": 19,
        "expense_classes_count": 13,
        "income_classes_count": 6,
        "partition_counts": {
            "dev_train": len(df_train),
            "dev_val": len(df_val),
            "blind_unseen_merchant_test": len(df_unseen),
            "blind_oot_test": len(df_oot)
        },
        "class_distribution_main": df_full["ground_truth_category"].value_counts().to_dict(),
        "guard_train_distribution": df_guard_train["guard_class"].value_counts().to_dict(),
        "guard_val_distribution": df_guard_val["guard_class"].value_counts().to_dict(),
        "challenge_category_distribution": df_chal["challenge_category"].value_counts().to_dict(),
        "accounting_review_reason_distribution": df_rev["reason_code"].value_counts().to_dict(),
        "temporal_boundaries": {
            "dev_train": {"start": "2026-01-01", "end": "2026-09-30"},
            "dev_val": {"start": "2026-01-01", "end": "2026-09-30"},
            "blind_unseen_test": {"start": "2026-01-01", "end": "2026-09-30"},
            "blind_oot_test": {
                "start": "2026-10-01",
                "end": "2026-12-31",
                "historical_cutoff": "2026-11-23",
                "simulated_future_documentation": "Records after 2026-11-23 represent forward synthetic projections for temporal concept drift testing."
            }
        },
        "sha256_checksums": checksums
    }

    manifest_file = os.path.join(out_dir, "dataset_manifest_v2_2.json")
    with open(manifest_file, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"  ✔ Manifest written to: {manifest_file}")
    print("\n" + "=" * 80)
    print("✅ V2.2 DATASET GENERATION COMPLETE!")
    print("=" * 80)
    return manifest

if __name__ == "__main__":
    run_v2_2_generation()
