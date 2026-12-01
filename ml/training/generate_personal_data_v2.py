"""
STS FINTECH - MILESTONE 2 - STEP 7.4B-3 / PHASE 4.2D
Synthetic Dataset Generation for Personal Finance Classifier V2

Generates exactly 85,000 synthetic, labeled Indian personal-finance transaction records,
plus a separate 1,000-record adversarial/OOD challenge suite.

Conforms strictly to the approved Phase 4.2C.2 specification:
- Exact 19-class canonical taxonomy (13 Expense, 6 Income).
- Exact 85,000 grand total (69,000 Expense, 16,000 Income).
- Stratified 4-way evaluation partitioning:
    * Train: 59,500 records (70%)
    * Validation: 8,500 records (10%)
    * Unseen-Merchant Test: 8,500 records (10%)
    * Out-of-Time (OOT) Test: 8,500 records (10%)
- Temporal boundaries:
    * Train, Val, Unseen-Test: 2026-01-01 to 2026-09-30 (Q1-Q3)
    * OOT Test: 2026-10-01 to 2026-12-31 (Q4)
- Disjoint merchant families across Train, Val, and Unseen-Test.
- Separate 1,000-record adversarial challenge suite (5 groups of 200, all expected_action = ABSTAIN).
- Purely synthetic: Zero real PII, zero real account numbers, zero real UPI handles.
- Fully deterministic and reproducible using GLOBAL_SEED = 42.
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
DATA_GEN_VERSION = "2.0.0"

# Target output directories
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))
OUTPUT_DIR = os.path.join(BASE_DIR, "ml", "data", "personal", "v2")
MANIFEST_PATH = os.path.join(OUTPUT_DIR, "dataset_manifest_v2.json")

# -----------------------------------------------------------------------------
# 1. CANONICAL 19-CLASS TAXONOMY & TARGET RECORD ALLOCATIONS
# -----------------------------------------------------------------------------
EXPENSE_TARGETS = {
    "Food & Dining": 12000,
    "Groceries": 11000,
    "Shopping": 9000,
    "Transportation": 8500,
    "Utilities": 6000,
    "Entertainment": 4000,
    "Housing": 3500,
    "Healthcare": 3500,
    "Subscriptions": 3000,
    "Financial Services": 2500,
    "Travel": 2500,
    "Other Expenses": 2000,
    "Education": 1500,
}

INCOME_TARGETS = {
    "Salary": 4500,
    "Freelance & Consulting": 3500,
    "Investment Returns": 3000,
    "Business Income": 2000,
    "Rental Income": 1500,
    "Other Income": 1500,
}

# Grand total validation
TOTAL_EXPENSE = sum(EXPENSE_TARGETS.values())  # 69,000
TOTAL_INCOME = sum(INCOME_TARGETS.values())    # 16,000
TOTAL_RECORDS = TOTAL_EXPENSE + TOTAL_INCOME    # 85,000
assert TOTAL_RECORDS == 85000, f"Expected 85,000 total records, got {TOTAL_RECORDS}"
assert len(EXPENSE_TARGETS) + len(INCOME_TARGETS) == 19, "Expected exactly 19 canonical classes"

# -----------------------------------------------------------------------------
# 2. MERCHANT FAMILY DIRECTORY (Comprehensive Indian Banking Ecosystem)
# -----------------------------------------------------------------------------
# Each category defines multiple distinct merchant families.
# Each merchant family has a unique family_id, display_name, aliases, and typical amount range.
MERCHANT_FAMILIES: Dict[str, List[Dict[str, Any]]] = {
    "Food & Dining": [
        {"family_id": "mf_swiggy_food", "name": "Swiggy", "aliases": ["SWIGGY", "SWIGGY FOOD", "SWIGGY DELIVERY", "SWIGGY RESTAURANT", "SWIGGY BANGALORE"], "amt": (150, 1500)},
        {"family_id": "mf_zomato_food", "name": "Zomato", "aliases": ["ZOMATO", "ZOMATO RESTAURANTS", "ZOMATO ORDER", "ZOMATO ONLINE", "ZOMATO GURGAON"], "amt": (180, 1800)},
        {"family_id": "mf_starbucks", "name": "Starbucks Coffee", "aliases": ["STARBUCKS", "STARBUCKS COFFEE IND", "TATA STARBUCKS", "STARBUCKS CAFE"], "amt": (250, 950)},
        {"family_id": "mf_mcdonalds", "name": "McDonalds", "aliases": ["MCDONALDS", "HARDCASTLE RESTAURANTS", "MCD RESTAURANT", "MCDONALDS POS"], "amt": (200, 1100)},
        {"family_id": "mf_dominos", "name": "Dominos Pizza", "aliases": ["DOMINOS PIZZA", "JUBILANT FOODWORKS", "DOMINOS ONLINE", "DOMINOS OUTLET"], "amt": (300, 1400)},
        {"family_id": "mf_chaayos", "name": "Chaayos", "aliases": ["CHAAYOS", "CHAAYOS TEA CAFE", "SUNSHINE TEAHOUSE", "CHAAYOS OUTLET"], "amt": (120, 600)},
        {"family_id": "mf_chaipoint", "name": "Chai Point", "aliases": ["CHAI POINT", "MOUNTAIN TRAIL FOODS", "CHAI POINT BEVERAGES"], "amt": (100, 500)},
        {"family_id": "mf_haldirams", "name": "Haldirams", "aliases": ["HALDIRAMS", "HALDIRAMS SWEETS", "HALDIRAM RESTAURANT", "HALDIRAMS SNACKS"], "amt": (200, 2000)},
        {"family_id": "mf_bikanervala", "name": "Bikanervala", "aliases": ["BIKANERVALA", "BIKANERVALA FOODS", "BIKANER SWEETS"], "amt": (200, 1800)},
        {"family_id": "mf_sagarratna", "name": "Sagar Ratna", "aliases": ["SAGAR RATNA", "SAGAR RATNA RESTAURANT", "SAGAR RATNA SOUTH IND"], "amt": (300, 1500)},
        {"family_id": "mf_behrouz", "name": "Behrouz Biryani", "aliases": ["BEHROUZ BIRYANI", "REBEL FOODS BEHROUZ", "BEHROUZ ONLINE"], "amt": (400, 1600)},
        {"family_id": "mf_biryanibykilo", "name": "Biryani By Kilo", "aliases": ["BIRYANI BY KILO", "BBK BIRYANI", "SKY GATE HOSPITALITY"], "amt": (450, 2200)},
        {"family_id": "mf_cafecoffeeday", "name": "Cafe Coffee Day", "aliases": ["CAFE COFFEE DAY", "COFFEE DAY ENTERPRISES", "CCD OUTLET"], "amt": (150, 750)},
        {"family_id": "mf_barbequenation", "name": "Barbeque Nation", "aliases": ["BARBEQUE NATION", "BBQ NATION HOSPITALITY", "BARBEQUE NATION BUFFET"], "amt": (1200, 4500)},
        {"family_id": "mf_subway", "name": "Subway India", "aliases": ["SUBWAY", "SUBWAY SANDWICH", "SUBWAY RESTAURANT"], "amt": (200, 850)},
        {"family_id": "mf_burgerking", "name": "Burger King", "aliases": ["BURGER KING", "BURGER KING INDIA", "BK RESTAURANT"], "amt": (180, 950)},
        {"family_id": "mf_wowmomo", "name": "Wow Momo", "aliases": ["WOW MOMO", "WOW MOMO FOODS", "WOW CHINA"], "amt": (150, 700)},
        {"family_id": "mf_paradisebiryani", "name": "Paradise Biryani", "aliases": ["PARADISE BIRYANI", "PARADISE FOOD COURT", "PARADISE HYDERABAD"], "amt": (350, 1600)},
        {"family_id": "mf_localcafe_dine", "name": "Local Bistro Cafe", "aliases": ["CORNER HOUSE ICE CREAM", "THE FLOUR WORKS", "TOIT BREWPUB RESTAURANT", "TRUFFLES CAFE", "HOLE IN THE WALL CAFE"], "amt": (300, 3000)},
    ],
    "Groceries": [
        {"family_id": "mf_blinkit", "name": "Blinkit", "aliases": ["BLINKIT", "BLINK COMMERCE", "BLINKIT QUICK DELIVERY", "BLINKIT GROCERY"], "amt": (200, 3500)},
        {"family_id": "mf_zepto", "name": "Zepto", "aliases": ["ZEPTO", "KIRANAKART ZEPTO", "ZEPTO QUICK DELIVERY", "ZEPTO INSTANT"], "amt": (180, 3200)},
        {"family_id": "mf_instamart", "name": "Swiggy Instamart", "aliases": ["INSTAMART", "SWIGGY INSTAMART", "INSTAMART GROCERY", "SWIGGY CONVENIENCE"], "amt": (250, 4000)},
        {"family_id": "mf_dmart", "name": "DMart Hypermarket", "aliases": ["DMART", "AVENUE SUPERMARTS", "DMART RETAIL", "DMART READY"], "amt": (1000, 12000)},
        {"family_id": "mf_bigbasket", "name": "BigBasket", "aliases": ["BIGBASKET", "SUPERMARKET GROCERY SUPPLIES", "BB DAILY", "BIGBASKET INSTANT"], "amt": (500, 6500)},
        {"family_id": "mf_naturesbasket", "name": "Natures Basket", "aliases": ["NATURES BASKET", "NATURES BASKET RETAIL", "SPENCERS NATURES BASKET"], "amt": (600, 5000)},
        {"family_id": "mf_reliancefresh", "name": "Reliance Fresh", "aliases": ["RELIANCE FRESH", "RELIANCE RETAIL GROCERY", "RELIANCE SMART POINT"], "amt": (400, 7000)},
        {"family_id": "mf_moreretail", "name": "More Retail", "aliases": ["MORE RETAIL", "MORE SUPERMARKET", "MORE MEGASTORE"], "amt": (350, 5500)},
        {"family_id": "mf_spencers", "name": "Spencers Retail", "aliases": ["SPENCERS", "SPENCERS RETAIL", "SPENCERS HYPER"], "amt": (400, 6000)},
        {"family_id": "mf_freshtohome", "name": "FreshToHome", "aliases": ["FRESHTOHOME", "FRESHTOHOME FOODS", "FTH GROCERY MEAT"], "amt": (300, 2500)},
        {"family_id": "mf_licious", "name": "Licious Meat Delivery", "aliases": ["LICIOUS", "DELIGHTFUL GOURMET LICIOUS", "LICIOUS MEATS"], "amt": (350, 2800)},
        {"family_id": "mf_countrydelight", "name": "Country Delight", "aliases": ["COUNTRY DELIGHT", "BEEJ LIVING COUNTRY DELIGHT", "COUNTRY DELIGHT MILK"], "amt": (200, 3000)},
        {"family_id": "mf_heritagedaily", "name": "Heritage Daily", "aliases": ["HERITAGE DAILY", "HERITAGE FOODS GROCERY", "HERITAGE PARLOUR"], "amt": (100, 1500)},
        {"family_id": "mf_localkirana", "name": "Local Kirana Store", "aliases": ["KIRANA STORE", "GENERAL PROVISION STORE", "APNA BAZAR", "SABZI MANDI VEGETABLES", "SHRI SAI PROVISIONS"], "amt": (100, 3000)},
        {"family_id": "mf_starbazaar", "name": "Star Bazaar", "aliases": ["STAR BAZAAR", "TRENT HYPERMARKET", "STAR DAILY GROCERY"], "amt": (800, 8000)},
    ],
    "Shopping": [
        {"family_id": "mf_amazon_shop", "name": "Amazon India", "aliases": ["AMAZON SELLER SERVICES", "AMAZON PAY INDIA", "AMAZON INDIA RETAIL", "AMZN MKTP"], "amt": (300, 18000)},
        {"family_id": "mf_flipkart_shop", "name": "Flipkart", "aliases": ["FLIPKART INTERNET", "FLIPKART INDIA", "FKRT ONLINE", "FLIPKART PAYMENT"], "amt": (350, 16000)},
        {"family_id": "mf_myntra", "name": "Myntra Designs", "aliases": ["MYNTRA", "MYNTRA DESIGNS", "MYNTRA APPAREL", "MYNTRA FASHION"], "amt": (600, 9000)},
        {"family_id": "mf_nykaa", "name": "Nykaa E-Retail", "aliases": ["NYKAA", "FSN E-COMMERCE NYKAA", "NYKAA COSMETICS", "NYKAA FASHION"], "amt": (450, 7500)},
        {"family_id": "mf_ajio", "name": "AJIO Trends", "aliases": ["AJIO", "RELIANCE RETAIL AJIO", "AJIO TRENDS", "AJIO ONLINE"], "amt": (500, 8000)},
        {"family_id": "mf_tatacliq", "name": "Tata CLiQ", "aliases": ["TATA CLIQ", "TATA UNISTORE CLIQ", "TATA CLIQ LUXURY"], "amt": (700, 15000)},
        {"family_id": "mf_decathlon", "name": "Decathlon Sports", "aliases": ["DECATHLON", "DECATHLON SPORTS INDIA", "DECATHLON RETAIL"], "amt": (400, 9500)},
        {"family_id": "mf_zara", "name": "Zara India", "aliases": ["ZARA", "INDITEX ZARA INDIA", "ZARA RETAIL STORE"], "amt": (1500, 18000)},
        {"family_id": "mf_hm", "name": "H&M Hennes", "aliases": ["H&M", "H&M HENNES MAURITZ", "H&M RETAIL STORE"], "amt": (900, 12000)},
        {"family_id": "mf_croma", "name": "Croma Electronics", "aliases": ["CROMA", "INFINITI RETAIL CROMA", "CROMA MEGACENTER"], "amt": (500, 35000)},
        {"family_id": "mf_reliancedigital", "name": "Reliance Digital", "aliases": ["RELIANCE DIGITAL", "RELIANCE RETAIL ELECTRONICS", "RELIANCE DIGITAL RESQ"], "amt": (600, 40000)},
        {"family_id": "mf_vijaysales", "name": "Vijay Sales", "aliases": ["VIJAY SALES", "VIJAY SALES ELECTRONICS", "VIJAY SALES APPLIANCES"], "amt": (800, 30000)},
        {"family_id": "mf_shoppersstop", "name": "Shoppers Stop", "aliases": ["SHOPPERS STOP", "SHOPPERS STOP DEPT", "SHOPPERS STOP FASHION"], "amt": (1000, 15000)},
        {"family_id": "mf_lifestyle", "name": "Lifestyle Retail", "aliases": ["LIFESTYLE", "LIFESTYLE INTERNATIONAL", "LIFESTYLE DEPT STORE"], "amt": (800, 14000)},
        {"family_id": "mf_lenskart", "name": "Lenskart Eyewear", "aliases": ["LENSKART", "LENSKART SOLUTIONS", "LENSKART OPTICALS"], "amt": (700, 8500)},
    ],
    "Transportation": [
        {"family_id": "mf_uber", "name": "Uber India", "aliases": ["UBER", "UBER INDIA SYSTEMS", "UBER TRIP", "UBER RIDES"], "amt": (80, 1200)},
        {"family_id": "mf_ola", "name": "Ola Mobility", "aliases": ["OLA", "ANI TECHNOLOGIES OLA", "OLA CABS", "OLA RIDES"], "amt": (70, 1100)},
        {"family_id": "mf_rapido", "name": "Rapido Bike Taxi", "aliases": ["RAPIDO", "ROPPEN TRANSPORT RAPIDO", "RAPIDO BIKE TAXI", "RAPIDO AUTO"], "amt": (35, 450)},
        {"family_id": "mf_nammametro", "name": "Namma Metro Bangalore", "aliases": ["NAMMA METRO", "BMRCL BANGALORE METRO", "METRO SMARTCARD RECHARGE", "BMRCL COMMUTE"], "amt": (50, 500)},
        {"family_id": "mf_dmrc", "name": "Delhi Metro DMRC", "aliases": ["DMRC", "DELHI METRO RAIL CORP", "DMRC SMARTCARD RECHARGE", "METRO FARE"], "amt": (40, 600)},
        {"family_id": "mf_fastag", "name": "FASTag Toll NHAI", "aliases": ["FASTAG TOLL", "IHMCL FASTAG DEBIT", "NHAI TOLL PLAZA", "NETC FASTAG RECHARGE"], "amt": (85, 1500)},
        {"family_id": "mf_indianoil", "name": "Indian Oil Fuel", "aliases": ["INDIAN OIL", "IOCL PETROL BUNK", "INDIAN OIL FUEL DISPENSER", "IOCL AUTO FUELS"], "amt": (300, 4500)},
        {"family_id": "mf_bharatpetroleum", "name": "Bharat Petroleum", "aliases": ["BHARAT PETROLEUM", "BPCL PETROL PUMP", "BPCL AUTO FUELS"], "amt": (300, 4500)},
        {"family_id": "mf_hpcl", "name": "Hindustan Petroleum", "aliases": ["HPCL", "HINDUSTAN PETROLEUM BUNK", "HPCL AUTO FUEL OUTLET"], "amt": (300, 4500)},
        {"family_id": "mf_shellpetrol", "name": "Shell Petrol", "aliases": ["SHELL", "SHELL INDIA MARKETS", "SHELL PETROL STATION"], "amt": (400, 5000)},
        {"family_id": "mf_blusmart", "name": "BluSmart Mobility", "aliases": ["BLUSMART", "BLU-SMART MOBILITY", "BLUSMART ELECTRIC RIDES"], "amt": (150, 1400)},
        {"family_id": "mf_chalobus", "name": "Chalo Bus Card", "aliases": ["CHALO BUS", "CHALO MOBILITY", "CITY BUS CHALO TICKET"], "amt": (20, 300)},
        {"family_id": "mf_msrtc_bus", "name": "State Road Transport", "aliases": ["MSRTC BUS FARE", "KSRTC LOCAL TICKET", "BMTC BUS COMMUTE", "BEST BUS PASS"], "amt": (25, 400)},
        {"family_id": "mf_parkplus", "name": "Park+ Parking", "aliases": ["PARK+", "PARK PLUS FASTAG PARKING", "PARKING CHARGES MALL"], "amt": (40, 350)},
        {"family_id": "mf_suburbanlocal", "name": "Local Train Commute", "aliases": ["UTS MUMBAI LOCAL TICKET", "SOUTHERN RAILWAY COMMUTE", "SUBURBAN SEASON TICKET"], "amt": (15, 300)},
    ],
    "Utilities": [
        {"family_id": "mf_bescom", "name": "BESCOM Electricity", "aliases": ["BESCOM", "BANGALORE ELECTRICITY SUPPLY", "BESCOM POWER BILL", "BESCOM ONLINE"], "amt": (400, 6500)},
        {"family_id": "mf_tatapower", "name": "Tata Power", "aliases": ["TATA POWER", "TATA POWER CO LTD", "TATA POWER MUMBAI BILL"], "amt": (500, 7500)},
        {"family_id": "mf_bses", "name": "BSES Rajdhani Delhi", "aliases": ["BSES", "BSES RAJDHANI POWER", "BSES YAMUNA POWER", "BSES ELECTRICITY"], "amt": (450, 7000)},
        {"family_id": "mf_adanielec", "name": "Adani Electricity", "aliases": ["ADANI ELECTRICITY", "ADANI POWER MUMBAI", "ADANI ENERGY BILL"], "amt": (500, 8000)},
        {"family_id": "mf_msedcl", "name": "MSEDCL Maharashtra", "aliases": ["MSEDCL", "MAHAVITARAN ELECTRICITY", "MAHA DISCOM POWER"], "amt": (350, 5500)},
        {"family_id": "mf_iglgas", "name": "Indraprastha Gas IGL", "aliases": ["IGL", "INDRAPRASTHA GAS LTD", "IGL PIPED NATURAL GAS"], "amt": (300, 2500)},
        {"family_id": "mf_mglgas", "name": "Mahanagar Gas MGL", "aliases": ["MGL", "MAHANAGAR GAS LTD", "MGL PNG PIPED GAS"], "amt": (300, 2400)},
        {"family_id": "mf_airtelfiber", "name": "Airtel Broadband", "aliases": ["AIRTEL FIBER", "BHARTI AIRTEL BROADBAND", "AIRTEL BROADBAND BILL", "AIRTEL POSTPAID"], "amt": (499, 2359)},
        {"family_id": "mf_jiofiber", "name": "Jio Fiber Broadband", "aliases": ["JIO FIBER", "RELIANCE JIO BROADBAND", "JIO FIBER RECHARGE", "JIO POSTPAID"], "amt": (470, 1770)},
        {"family_id": "mf_actfibernet", "name": "ACT Fibernet", "aliases": ["ACT FIBERNET", "ATRIA CONVERGENCE TECH", "ACT BROADBAND BILL"], "amt": (650, 2100)},
        {"family_id": "mf_tataplay", "name": "Tata Play DTH", "aliases": ["TATA PLAY", "TATA SKY DTH", "TATA PLAY RECHARGE"], "amt": (250, 1200)},
        {"family_id": "mf_delhijalboard", "name": "Delhi Jal Board Water", "aliases": ["DELHI JAL BOARD", "DJB WATER SUPPLY", "DJB BILL PAYMENT"], "amt": (200, 1800)},
        {"family_id": "mf_bwssb", "name": "BWSSB Water Bangalore", "aliases": ["BWSSB", "BWSSB WATER SUPPLY", "BWSSB WATER CHARGES"], "amt": (250, 2200)},
        {"family_id": "mf_vodafoneidea", "name": "Vodafone Idea Vi", "aliases": ["VODAFONE IDEA", "VI POSTPAID BILL", "VODAFONE BILL PAYMENT"], "amt": (399, 1499)},
        {"family_id": "mf_mtnl_bsnl", "name": "BSNL Landline", "aliases": ["BSNL BROADBAND", "MTNL DELHI TELEPHONE", "BSNL FIBER BILL"], "amt": (300, 1600)},
    ],
    "Entertainment": [
        {"family_id": "mf_bookmyshow", "name": "BookMyShow", "aliases": ["BOOKMYSHOW", "BIGTREE ENTERTAINMENT", "BMS TICKETS", "BOOKMYSHOW MOVIES"], "amt": (250, 2800)},
        {"family_id": "mf_pvr", "name": "PVR Cinemas", "aliases": ["PVR CINEMAS", "PVR INOX LTD", "PVR MOVIE TICKETS", "PVR DIRECTORS CUT"], "amt": (300, 3200)},
        {"family_id": "mf_inox", "name": "INOX Leisure", "aliases": ["INOX LEISURE", "INOX MULTIPLEX", "INOX CINEMA TICKETS"], "amt": (250, 2600)},
        {"family_id": "mf_cinepolis", "name": "Cinepolis India", "aliases": ["CINEPOLIS", "CINEPOLIS INDIA MULTIPLEX", "CINEPOLIS TICKETS"], "amt": (250, 2500)},
        {"family_id": "mf_smaaash", "name": "Smaaash Entertainment", "aliases": ["SMAAASH", "SMAAASH ENTERTAINMENT", "SMAAASH GAMING ARCADE"], "amt": (500, 3500)},
        {"family_id": "mf_timezone", "name": "Timezone Games", "aliases": ["TIMEZONE", "TIMEZONE ENTERTAINMENT", "TIMEZONE ARCADE CARD"], "amt": (400, 2500)},
        {"family_id": "mf_wonderla", "name": "Wonderla Holidays", "aliases": ["WONDERLA", "WONDERLA HOLIDAYS PARK", "WONDERLA AMUSEMENT TICKETS"], "amt": (1000, 5500)},
        {"family_id": "mf_imagicaa", "name": "Imagicaa World", "aliases": ["IMAGICAA", "IMAGICAA THEME PARK", "IMAGICAA ENTERTAINMENT"], "amt": (1200, 6000)},
        {"family_id": "mf_paytminsider", "name": "Paytm Insider", "aliases": ["PAYTM INSIDER", "INSIDER.IN TICKETS", "INSIDER CONCERT EVENTS"], "amt": (400, 6500)},
        {"family_id": "mf_hardrockcafe", "name": "Hard Rock Cafe", "aliases": ["HARD ROCK CAFE", "JSM CORP HARD ROCK", "HRC LIVE CONCERT"], "amt": (800, 4500)},
        {"family_id": "mf_mirajcinemas", "name": "Miraj Cinemas", "aliases": ["MIRAJ CINEMAS", "MIRAJ ENTERTAINMENT", "MIRAJ THEATRE TICKETS"], "amt": (200, 1800)},
        {"family_id": "mf_wavecinemas", "name": "Wave Cinemas", "aliases": ["WAVE CINEMAS", "WAVE INFRATECH CINEMAS", "WAVE MOVIE TICKETS"], "amt": (200, 1600)},
        {"family_id": "mf_playarena", "name": "Play Arena Sports", "aliases": ["PLAY ARENA", "PLAY ARENA SPORTS", "BOWLING ALLEY CHARGES"], "amt": (500, 3000)},
        {"family_id": "mf_snowworld", "name": "Snow World", "aliases": ["SNOW WORLD", "SNOW WORLD PARK", "ICE SKATING ARENA"], "amt": (600, 2500)},
        {"family_id": "mf_liveevents", "name": "Live Concerts", "aliases": ["LIVE MUSIC PASS", "STANDUP COMEDY SHOW", "THEATRE DRAMA PLAY TICKETS"], "amt": (350, 4000)},
    ],
    "Housing": [
        {"family_id": "mf_nobroker_rent", "name": "NoBroker Rent Pay", "aliases": ["NOBROKER RENT", "NOBROKER TECHNOLOGIES", "NOBROKER PAY RENT", "NOBROKER RENT TRANSFER"], "amt": (10000, 75000)},
        {"family_id": "mf_mygate_maint", "name": "MyGate Society Dues", "aliases": ["MYGATE", "VIVIGAN SMART MYGATE", "MYGATE SOCIETY MAINTENANCE", "MYGATE DUES"], "amt": (2000, 12000)},
        {"family_id": "mf_nobrokerhood", "name": "NoBrokerHood", "aliases": ["NOBROKERHOOD", "NOBROKERHOOD SOCIETY CHARGES", "SOCIETY APARTMENT DUES"], "amt": (2500, 11000)},
        {"family_id": "mf_housingcom", "name": "Housing.com Rent", "aliases": ["HOUSING.COM", "LOCON SOLUTIONS HOUSING", "HOUSING RENT PAY"], "amt": (12000, 65000)},
        {"family_id": "mf_credrentpay", "name": "CRED RentPay", "aliases": ["CRED RENTPAY", "DREAMPLUG RENT PAYMENT", "CRED RENT TRANSFER"], "amt": (11000, 70000)},
        {"family_id": "mf_societymaint", "name": "Apartment Maintenance", "aliases": ["SOCIETY MAINTENANCE", "RWA MONTHLY CHARGES", "APARTMENT OWNERS ASSOC", "RESIDENTIAL MAINTENANCE"], "amt": (1800, 10000)},
        {"family_id": "mf_prestigemaint", "name": "Prestige Estate Maint", "aliases": ["PRESTIGE LAKE RIDGE ASSOC", "PRESTIGE SHANTINIKETAN MAINT", "PRESTIGE RESIDENCY CHARGES"], "amt": (3000, 14000)},
        {"family_id": "mf_sobhacity", "name": "Sobha City Assoc", "aliases": ["SOBHA DEVELOPERS ASSOC", "SOBHA CITY MAINTENANCE", "SOBHA APARTMENT CHARGES"], "amt": (3500, 15000)},
        {"family_id": "mf_brigademaint", "name": "Brigade Metropolis", "aliases": ["BRIGADE RESIDENCES MAINT", "BRIGADE METROPOLIS ASSOC", "BRIGADE GATEWAY RWA"], "amt": (3000, 13000)},
        {"family_id": "mf_dlfphase_maint", "name": "DLF Phase Maint", "aliases": ["DLF PHASE 5 RWA", "DLF RESIDENCY CHARGES", "DLF FLAT MAINTENANCE"], "amt": (4000, 18000)},
        {"family_id": "mf_godrejwoods", "name": "Godrej Properties Assoc", "aliases": ["GODREJ WOODS RWA", "GODREJ PROPERTIES MAINTENANCE", "GODREJ SERENITY MAINT"], "amt": (3200, 14500)},
        {"family_id": "mf_hiranandanimaint", "name": "Hiranandani Estate", "aliases": ["HIRANANDANI ESTATE ASSOC", "HIRANANDANI MAINTENANCE CHARGES", "HIRANANDANI RESIDENCY"], "amt": (4500, 20000)},
        {"family_id": "mf_landlord_rent", "name": "Landlord Rental NEFT", "aliases": ["RENT FOR APARTMENT", "MONTHLY FLAT RENT", "HOUSE RENT TRANSFER TO OWNER", "NEFT TO LANDLORD RENT"], "amt": (12000, 80000)},
        {"family_id": "mf_housingloan_emi", "name": "Home Loan EMI", "aliases": ["HDFC HOME LOAN EMI", "SBI HOME LOAN REPAYMENT", "ICICI HOME FINANCE EMI"], "amt": (18000, 95000)},
        {"family_id": "mf_propertytax_maint", "name": "Municipal Property Tax", "aliases": ["BBMP PROPERTY TAX", "MCGM PROPERTY TAX", "MUNICIPAL CORP HOUSE TAX"], "amt": (3000, 25000)},
    ],
    "Healthcare": [
        {"family_id": "mf_apollopharm", "name": "Apollo Pharmacy", "aliases": ["APOLLO PHARMACY", "APOLLO HOSPITALS PHARM", "APOLLO 247 MEDS", "APOLLO PHARMACY POS"], "amt": (150, 4500)},
        {"family_id": "mf_tata1mg", "name": "Tata 1mg", "aliases": ["TATA 1MG", "1MG HEALTHCARE", "1MG TECHNOLOGIES", "1MG ONLINE PHARMACY"], "amt": (250, 5500)},
        {"family_id": "mf_pharmeasy", "name": "PharmEasy", "aliases": ["PHARMEASY", "API HOLDINGS PHARMEASY", "PHARMEASY MEDICINES"], "amt": (250, 5000)},
        {"family_id": "mf_practo", "name": "Practo Consultations", "aliases": ["PRACTO", "PRACTO TECHNOLOGIES", "PRACTO CONSULTATION FEE", "PRACTO DOCTOR"], "amt": (400, 2000)},
        {"family_id": "mf_drlalpathlabs", "name": "Dr Lal Pathlabs", "aliases": ["DR LAL PATHLABS", "DR LAL PATH LABS LTD", "LAL PATHLABS DIAGNOSTICS"], "amt": (500, 6000)},
        {"family_id": "mf_metropolis", "name": "Metropolis Healthcare", "aliases": ["METROPOLIS HEALTHCARE", "METROPOLIS LABS", "METROPOLIS DIAGNOSTIC"], "amt": (500, 6500)},
        {"family_id": "mf_maxhealthcare", "name": "Max Healthcare", "aliases": ["MAX HEALTHCARE", "MAX HOSPITAL OPD", "MAX SUPER SPECIALITY HOSPITAL"], "amt": (800, 18000)},
        {"family_id": "mf_fortishospital", "name": "Fortis Hospital", "aliases": ["FORTIS HEALTHCARE", "FORTIS HOSPITAL OPD", "FORTIS MEDICAL BILLING"], "amt": (850, 20000)},
        {"family_id": "mf_medplus", "name": "MedPlus Pharmacy", "aliases": ["MEDPLUS", "MEDPLUS PHARMACY RETAIL", "OPTIVAL HEALTH MEDPLUS"], "amt": (150, 3500)},
        {"family_id": "mf_manipalhospital", "name": "Manipal Hospital", "aliases": ["MANIPAL HOSPITALS", "MANIPAL HEALTH ENTERPRISES", "MANIPAL OPD CONSULTATION"], "amt": (800, 19000)},
        {"family_id": "mf_netmeds", "name": "Netmeds", "aliases": ["NETMEDS", "NETMEDS MARKETPLACE", "RELIANCE NETMEDS PHARMACY"], "amt": (200, 4500)},
        {"family_id": "mf_thyrocare", "name": "Thyrocare Technologies", "aliases": ["THYROCARE", "THYROCARE LABS", "THYROCARE BLOOD TEST"], "amt": (400, 3800)},
        {"family_id": "mf_srldiagnostics", "name": "SRL Diagnostics", "aliases": ["SRL DIAGNOSTICS", "AGILUS DIAGNOSTICS", "SRL LAB TESTS"], "amt": (500, 5500)},
        {"family_id": "mf_narayanahealth", "name": "Narayana Health", "aliases": ["NARAYANA HEALTH", "NARAYANA HRUDAYALAYA", "NH HOSPITAL OPD"], "amt": (700, 16000)},
        {"family_id": "mf_localdental_clinic", "name": "Local Dental Clinic", "aliases": ["DENTZZ DENTAL CARE", "CLOVE DENTAL CLINIC", "SMILE DENTAL HOSPITAL", "EYE CARE CLINIC OPD"], "amt": (600, 8000)},
    ],
    "Subscriptions": [
        {"family_id": "mf_netflix", "name": "Netflix India", "aliases": ["NETFLIX", "NETFLIX ENTERTAINMENT SVCS", "NETFLIX INDIA MONTHLY", "NETFLIX RECURRING"], "amt": (199, 649)},
        {"family_id": "mf_spotify", "name": "Spotify India", "aliases": ["SPOTIFY", "SPOTIFY INDIA RECURRING", "SPOTIFY PREMIUM", "SPOTIFY AB"], "amt": (119, 179)},
        {"family_id": "mf_youtubepremium", "name": "YouTube Premium", "aliases": ["YOUTUBE PREMIUM", "GOOGLE YOUTUBE MEMBERSHIP", "YOUTUBE RECURRING"], "amt": (129, 189)},
        {"family_id": "mf_appleservices", "name": "Apple Services", "aliases": ["APPLE.COM/BILL", "APPLE SERVICES RECURRING", "ICLOUD STORAGE MONTHLY", "APPLE MUSIC SUB"], "amt": (75, 499)},
        {"family_id": "mf_amazonprime", "name": "Amazon Prime", "aliases": ["AMAZON PRIME", "AMAZON PRIME ANNUAL", "AMZN PRIME MEMBERSHIP", "PRIME VIDEO IN"], "amt": (299, 1499)},
        {"family_id": "mf_disneyhotstar", "name": "Disney Hotstar", "aliases": ["DISNEY+ HOTSTAR", "HOTSTAR SUBSCRIPTION", "NOVI DIGITAL HOTSTAR"], "amt": (299, 1499)},
        {"family_id": "mf_googleone", "name": "Google One Storage", "aliases": ["GOOGLE ONE", "GOOGLE STORAGE MONTHLY", "GOOGLE PLAY SUBSCRIPTION"], "amt": (130, 650)},
        {"family_id": "mf_sonyliv", "name": "Sony LIV", "aliases": ["SONY LIV", "CULVER MAX SONYLIV", "SONY LIV SUBSCRIPTION"], "amt": (299, 999)},
        {"family_id": "mf_zee5", "name": "Zee5 Premium", "aliases": ["ZEE5", "ZEE ENTERTAINMENT ZEE5", "ZEE5 SUBSCRIPTION"], "amt": (299, 899)},
        {"family_id": "mf_audible", "name": "Audible India", "aliases": ["AUDIBLE", "AUDIBLE INDIA MONTHLY", "AMAZON AUDIBLE SUB"], "amt": (199, 199)},
        {"family_id": "mf_timesprime", "name": "Times Prime", "aliases": ["TIMES PRIME", "TIMES INTERNET PRIME", "TIMES PRIME ANNUAL"], "amt": (999, 1199)},
        {"family_id": "mf_jiocinema", "name": "JioCinema Premium", "aliases": ["JIOCINEMA", "VIACOM18 JIOCINEMA", "JIOCINEMA SUBSCRIPTION"], "amt": (29, 89)},
        {"family_id": "mf_thehindu", "name": "The Hindu ePaper", "aliases": ["THE HINDU", "THG PUBLISHING THE HINDU", "THE HINDU DIGITAL SUB"], "amt": (299, 1299)},
        {"family_id": "mf_indianexpress", "name": "Indian Express ePaper", "aliases": ["INDIAN EXPRESS", "INDIAN EXPRESS DIGITAL", "IE DIGITAL MEMBERSHIP"], "amt": (199, 999)},
        {"family_id": "mf_duolingo_super", "name": "Duolingo Super", "aliases": ["DUOLINGO", "DUOLINGO SUPER ANNUAL", "DUOLINGO SUBSCRIPTION"], "amt": (499, 1499)},
    ],
    "Financial Services": [
        {"family_id": "mf_hdfc_cc_bill", "name": "HDFC Credit Card Bill", "aliases": ["HDFC BANK CC PAYMENT", "HDFC CARD BILL DESK", "HDFC CREDIT CARD AUTOPAY"], "amt": (2500, 65000)},
        {"family_id": "mf_icici_cc_bill", "name": "ICICI Credit Card Bill", "aliases": ["ICICI BANK CC PAYMENT", "ICICI CARD BILL PAYMENT", "ICICI CC AUTOPAY"], "amt": (2000, 55000)},
        {"family_id": "mf_sbi_card_bill", "name": "SBI Card Bill", "aliases": ["SBI CARD", "SBI CARDS PAYMENT DESK", "SBI CREDIT CARD BILL"], "amt": (1500, 48000)},
        {"family_id": "mf_axis_cc_bill", "name": "Axis Bank Card Bill", "aliases": ["AXIS BANK CC PAYMENT", "AXIS CARD BILL DESK", "AXIS CREDIT CARD PAY"], "amt": (1800, 45000)},
        {"family_id": "mf_zerodha_amc", "name": "Zerodha Broking Fee", "aliases": ["ZERODHA BROKING AMC", "ZERODHA DEMAT ANNUAL CHARGE", "ZERODHA ACCOUNT CHARGES"], "amt": (300, 354)},
        {"family_id": "mf_groww_fees", "name": "Groww Tech Fees", "aliases": ["GROWW TECH AMC", "BILLNEXT GROWW CHARGES", "GROWW BROKING CHARGES"], "amt": (200, 500)},
        {"family_id": "mf_hdfclife_prem", "name": "HDFC Life Insurance", "aliases": ["HDFC LIFE INSURANCE PREM", "HDFC STANDARD LIFE", "HDFC LIFE TERM PREMIUM"], "amt": (5000, 35000)},
        {"family_id": "mf_icicipru_prem", "name": "ICICI Prudential Life", "aliases": ["ICICI PRUDENTIAL LIFE", "ICICI PRU LIFE INSURANCE", "ICICI PRU TERM PREM"], "amt": (4500, 32000)},
        {"family_id": "mf_maxlife_prem", "name": "Max Life Insurance", "aliases": ["MAX LIFE INSURANCE", "MAX LIFE TERM PLAN PREM", "MAX LIFE INS PREMIUM"], "amt": (4000, 28000)},
        {"family_id": "mf_starhealth_prem", "name": "Star Health Insurance", "aliases": ["STAR HEALTH ALLIED INS", "STAR HEALTH INSURANCE PREM", "STAR HEALTH POLICY"], "amt": (6000, 38000)},
        {"family_id": "mf_carehealth_prem", "name": "Care Health Insurance", "aliases": ["CARE HEALTH INSURANCE", "RELIGARE CARE HEALTH PREM", "CARE HEALTH POLICY"], "amt": (5500, 35000)},
        {"family_id": "mf_tataaig_prem", "name": "Tata AIG General Ins", "aliases": ["TATA AIG GENERAL INS", "TATA AIG MOTOR INSURANCE", "TATA AIG HEALTH PREM"], "amt": (3500, 22000)},
        {"family_id": "mf_bajajallianz_prem", "name": "Bajaj Allianz Ins", "aliases": ["BAJAJ ALLIANZ GENERAL", "BAJAJ ALLIANZ MOTOR PREM", "BAJAJ ALLIANZ POLICY"], "amt": (3000, 20000)},
        {"family_id": "mf_credbillpay", "name": "CRED Card Bill Pay", "aliases": ["CRED BILLDESK PAYMENT", "DREAMPLUG CARD SETTLE", "CRED CC PAYMENT"], "amt": (1500, 45000)},
        {"family_id": "mf_bankcharges_fee", "name": "Bank Service Charges", "aliases": ["HDFC ANNUAL DEBIT CARD FEE", "ICICI SMS ALERT CHARGES", "SBI CONSOLIDATED CHARGES", "AXIS MINIMUM BALANCE CHARGES"], "amt": (100, 1180)},
    ],
    "Travel": [
        {"family_id": "mf_makemytrip", "name": "MakeMyTrip India", "aliases": ["MAKEMYTRIP", "MAKEMYTRIP INDIA PVT", "MMT FLIGHTS", "MAKEMYTRIP HOTELS"], "amt": (1500, 35000)},
        {"family_id": "mf_irctc", "name": "IRCTC Rail Booking", "aliases": ["IRCTC", "IRCTC E-TICKETING", "IRCTC TRAIN BOOKING", "IRCTC SERVICE CHARGE"], "amt": (250, 5500)},
        {"family_id": "mf_indigoair", "name": "IndiGo Airlines", "aliases": ["INDIGO", "INTERGLOBE AVIATION INDIGO", "INDIGO AIRLINES TICKET", "6E AIRWAYS"], "amt": (2800, 25000)},
        {"family_id": "mf_airindia", "name": "Air India Flight", "aliases": ["AIR INDIA", "AIR INDIA LTD FLIGHT", "AIR INDIA BOOKING", "AI FLIGHT TICKET"], "amt": (3200, 35000)},
        {"family_id": "mf_goibibo", "name": "Goibibo Travel", "aliases": ["GOIBIBO", "IBIBO GROUP GOIBIBO", "GOIBIBO FLIGHTS", "GOIBIBO HOTEL"], "amt": (1200, 22000)},
        {"family_id": "mf_yatra", "name": "Yatra Online", "aliases": ["YATRA ONLINE", "YATRA TRAVEL PORTAL", "YATRA FLIGHT TICKETS"], "amt": (1500, 24000)},
        {"family_id": "mf_cleartrip", "name": "Cleartrip Flights", "aliases": ["CLEARTRIP", "CLEARTRIP PVT LTD", "CLEARTRIP FLIGHT BOOKING"], "amt": (1800, 26000)},
        {"family_id": "mf_marriotthotels", "name": "Marriott Hotels India", "aliases": ["MARRIOTT HOTELS", "MARRIOTT INTERNATIONAL", "JW MARRIOTT HOTEL", "COURTYARD MARRIOTT"], "amt": (4500, 45000)},
        {"family_id": "mf_tajhotels", "name": "Taj Hotels Resorts", "aliases": ["TAJ HOTELS", "INDIAN HOTELS CO TAJ", "TAJ RESORTS PALACES", "VIVANTA BY TAJ"], "amt": (5000, 55000)},
        {"family_id": "mf_lemontree", "name": "Lemon Tree Hotels", "aliases": ["LEMON TREE HOTELS", "LEMON TREE PREMIER", "LEMON TREE INN"], "amt": (2500, 18000)},
        {"family_id": "mf_airbnb", "name": "Airbnb Travel", "aliases": ["AIRBNB", "AIRBNB PAYMENTS UK", "AIRBNB STAY ACCOM"], "amt": (2000, 30000)},
        {"family_id": "mf_redbus", "name": "RedBus Online", "aliases": ["REDBUS", "IBIBO REDBUS", "REDBUS BUS TICKETS"], "amt": (400, 3500)},
        {"family_id": "mf_abhibus", "name": "AbhiBus Booking", "aliases": ["ABHIBUS", "ABHIBUS SERVICES", "ABHIBUS TICKET FARE"], "amt": (350, 3000)},
        {"family_id": "mf_akasaair", "name": "Akasa Air", "aliases": ["AKASA AIR", "SNV AVIATION AKASA", "AKASA FLIGHT BOOKING"], "amt": (2500, 20000)},
        {"family_id": "mf_spicejet", "name": "SpiceJet Airlines", "aliases": ["SPICEJET", "SPICEJET FLIGHT TICKET", "SPICEJET ONLINE"], "amt": (2400, 22000)},
    ],
    "Other Expenses": [
        {"family_id": "mf_bluedart", "name": "Blue Dart Express", "aliases": ["BLUE DART", "BLUE DART EXPRESS COURIER", "BLUE DART PARCEL"], "amt": (120, 1200)},
        {"family_id": "mf_delhivery", "name": "Delhivery Logistics", "aliases": ["DELHIVERY", "DELHIVERY LOGISTICS", "DELHIVERY COURIER FARE"], "amt": (100, 1500)},
        {"family_id": "mf_dtdc", "name": "DTDC Express Courier", "aliases": ["DTDC", "DTDC COURIER CARGO", "DTDC PARCEL SERVICE"], "amt": (100, 950)},
        {"family_id": "mf_indiapost", "name": "India Post SpeedPost", "aliases": ["INDIA POST", "SPEED POST CHARGES", "DEPARTMENT OF POSTS"], "amt": (50, 450)},
        {"family_id": "mf_govte_stamp", "name": "Govt Stamp Paper Duty", "aliases": ["E-STAMP PAPER DUTY", "GOVERNMENT STAMP VENDOR", "SHCIL E-STAMP DUTY"], "amt": (100, 2500)},
        {"family_id": "mf_passportseva", "name": "Passport Seva Kendra", "aliases": ["PASSPORT SEVA KENDRA", "MINISTRY OF EXTERNAL AFFAIRS", "PASSPORT APPLICATION FEE"], "amt": (1500, 3000)},
        {"family_id": "mf_urbancompany", "name": "Urban Company Repairs", "aliases": ["URBAN COMPANY", "URBANCLAP TECHNOLOGIES", "URBAN COMPANY HOME CLEANING", "UC HOME SERVICES"], "amt": (350, 4500)},
        {"family_id": "mf_localhardware", "name": "Local Hardware Store", "aliases": ["HARDWARE SANITARY ELECTRICALS", "SHREE HARDWARE STORES", "PAINTS AND HARDWARE"], "amt": (150, 3500)},
        {"family_id": "mf_autorepairs", "name": "Automobile Garage Service", "aliases": ["CAR SERVICE GARAGE", "BIKE REPAIRS WORKSHOP", "LOCAL MOTOR WORKS AUTO"], "amt": (300, 8500)},
        {"family_id": "mf_drycleaning", "name": "Dry Cleaning Laundry", "aliases": ["DRY CLEANERS LAUNDRY", "FABRICO DRY CLEANING", "U-CLEAN LAUNDRY SERVICE"], "amt": (150, 1500)},
        {"family_id": "mf_petclinic", "name": "Pet Clinic Veterinary", "aliases": ["VET CARE PET CLINIC", "PET HOSPITAL VACCINATION", "CANINE GROOMING STUDIO"], "amt": (300, 3500)},
        {"family_id": "mf_notaryadvocate", "name": "Notary Legal Fee", "aliases": ["NOTARY ADVOCATE ATTESTATION", "LEGAL AFFIDAVIT CHARGES", "DOCUMENT REGISTRATION FEE"], "amt": (200, 2000)},
        {"family_id": "mf_xeroxstationery", "name": "Printing Xerox Store", "aliases": ["XEROX PHOTOCOPY PRINTS", "STATIONERY AND BOOK STORE", "DIGITAL PRINTING WORKS"], "amt": (30, 800)},
        {"family_id": "mf_tailorboutique", "name": "Boutique Tailoring", "aliases": ["LADIES TAILOR STITCHING", "MENS TAILORING WORKS", "FASHION BOUTIQUE CHARGES"], "amt": (200, 4000)},
        {"family_id": "mf_wastecollection", "name": "Waste Disposal Services", "aliases": ["SOCIETY TRASH COLLECTION", "RECYCLING SCRAP REMOVAL", "MUNICIPAL DISPOSAL FEE"], "amt": (100, 600)},
    ],
    "Education": [
        {"family_id": "mf_coursera", "name": "Coursera Inc", "aliases": ["COURSERA", "COURSERA INC LEARNING", "COURSERA SPECIALIZATION SUB"], "amt": (1500, 4500)},
        {"family_id": "mf_udemy", "name": "Udemy Online Courses", "aliases": ["UDEMY", "UDEMY ONLINE LEARNING", "UDEMY COURSE PURCHASE"], "amt": (449, 1999)},
        {"family_id": "mf_dpschool", "name": "Delhi Public School", "aliases": ["DELHI PUBLIC SCHOOL FEES", "DPS TUITION FEE", "DPS SCHOOL ADMISSION"], "amt": (8000, 45000)},
        {"family_id": "mf_kendriyavidyalaya", "name": "Kendriya Vidyalaya", "aliases": ["KENDRIYA VIDYALAYA FEES", "KV SCHOOL FEE UBI", "KVS QUARTERLY FEES"], "amt": (1500, 6000)},
        {"family_id": "mf_christuniversity", "name": "Christ University", "aliases": ["CHRIST UNIVERSITY TUITION", "CHRIST COLLEGE SEMESTER FEE", "CHRIST BANGALORE"], "amt": (25000, 95000)},
        {"family_id": "mf_amityuniv", "name": "Amity University", "aliases": ["AMITY UNIVERSITY FEES", "AMITY ONLINE DEGREE", "AMITY SEMESTER TUITION"], "amt": (20000, 85000)},
        {"family_id": "mf_byjus", "name": "Byjus Learning App", "aliases": ["BYJUS", "THINK AND LEARN BYJUS", "BYJUS TUITION COURSE"], "amt": (2500, 25000)},
        {"family_id": "mf_unacademy", "name": "Unacademy Learning", "aliases": ["UNACADEMY", "SORTING HAT UNACADEMY", "UNACADEMY SUBSCRIPTION"], "amt": (2000, 22000)},
        {"family_id": "mf_physicswallah", "name": "PhysicsWallah", "aliases": ["PHYSICS WALLAH", "PW ONLINE BATCH FEE", "PHYSICSWALLAH EDUCATION"], "amt": (999, 8500)},
        {"family_id": "mf_iitbombay_exam", "name": "IIT Bombay Exam Fee", "aliases": ["IIT BOMBAY GATE EXAM", "JEE ADVANCED APPLICATION", "IIT ENTRANCE FEE"], "amt": (1000, 3500)},
        {"family_id": "mf_britishcouncil", "name": "British Council IELTS", "aliases": ["BRITISH COUNCIL IELTS", "IELTS EXAM REGISTRATION", "IDP EDUCATION IELTS"], "amt": (12000, 17500)},
        {"family_id": "mf_sapnabookhouse", "name": "Sapna Book House", "aliases": ["SAPNA BOOK HOUSE", "SAPNA EDUCATIONAL BOOKS", "SAPNA BOOKSTORE"], "amt": (300, 3500)},
        {"family_id": "mf_oxfordpress", "name": "Oxford University Press", "aliases": ["OXFORD UNIVERSITY PRESS", "CAMBRIDGE BOOKS LEARNING", "ACADEMIC TEXTBOOKS"], "amt": (400, 2500)},
        {"family_id": "mf_eurokids", "name": "EuroKids Preschool", "aliases": ["EUROKIDS PRESCHOOL FEES", "EUROKIDS INTERNATIONAL", "PRESCHOOL TERM FEES"], "amt": (5000, 25000)},
        {"family_id": "mf_podar_intl", "name": "Podar International", "aliases": ["PODAR INTERNATIONAL SCHOOL", "PODAR EDUCATION NETWORK", "PODAR TERM FEES"], "amt": (10000, 50000)},
    ],
    "Salary": [
        {"family_id": "mf_infosys_sal", "name": "Infosys Ltd Payroll", "aliases": ["CMS/SALARY/INFOSYS LTD", "INFOSYS LIMITED CORP SALARY", "ACH CR INFOSYS TECH PAYROLL", "NEFT-INFOSYS-SALARY-NOV"], "amt": (35000, 185000)},
        {"family_id": "mf_wipro_sal", "name": "Wipro Limited Payroll", "aliases": ["NEFT-WIPRO LTD-SALARY", "ACH CR WIPRO TECHNOLOGIES", "WIPRO CORP PAYROLL CREDIT", "CMS SALARY WIPRO LTD"], "amt": (32000, 160000)},
        {"family_id": "mf_tcs_sal", "name": "TCS Corporate Payroll", "aliases": ["ACH CR-TCS CORP PAYROLL", "TATA CONSULTANCY SERVICES SAL", "CMS/SALARY/TCS INDIA", "NEFT-TCS-SALARY-DISB"], "amt": (38000, 195000)},
        {"family_id": "mf_hcl_sal", "name": "HCL Technologies Payroll", "aliases": ["SALARY CREDIT HCL TECH", "HCL TECHNOLOGIES PAYROLL CR", "ACH CR HCL CORP SALARY"], "amt": (30000, 150000)},
        {"family_id": "mf_techm_sal", "name": "Tech Mahindra Salary", "aliases": ["PAYROLL TECH MAHINDRA LTD", "CMS SALARY TECH MAHINDRA", "NEFT-TECHM-SALARY"], "amt": (28000, 140000)},
        {"family_id": "mf_accenture_sal", "name": "Accenture Services Payroll", "aliases": ["ACCENTURE SERVICES SALARY", "ACH CR ACCENTURE INDIA PAYROLL", "CMS/SALARY/ACCENTURE"], "amt": (45000, 220000)},
        {"family_id": "mf_cognizant_sal", "name": "Cognizant Technology Payroll", "aliases": ["COGNIZANT TECH SALARY", "CTS INDIA CORP PAYROLL", "NEFT-COGNIZANT-SALARY-CREDIT"], "amt": (35000, 175000)},
        {"family_id": "mf_amazon_sal", "name": "Amazon Development Center", "aliases": ["AMAZON DEV CORP SALARY", "ACH CR AMAZON INDIA PAYROLL", "AMAZON DEVELOPMENT SALARY CR"], "amt": (65000, 320000)},
        {"family_id": "mf_google_sal", "name": "Google India Payroll", "aliases": ["GOOGLE INDIA PAYROLL", "GOOGLE INDIA PVT LTD SALARY", "ACH CR GOOGLE R&D SALARY"], "amt": (80000, 380000)},
        {"family_id": "mf_microsoft_sal", "name": "Microsoft India R&D", "aliases": ["MICROSOFT INDIA R&D SALARY", "ACH CR MICROSOFT PAYROLL", "MSFT INDIA CORP SALARY"], "amt": (75000, 350000)},
        {"family_id": "mf_flipkart_sal", "name": "Flipkart Internet Salary", "aliases": ["FLIPKART INTERNET SALARY", "FLIPKART INDIA PAYROLL CREDIT", "ACH CR FLIPKART TECH SALARY"], "amt": (55000, 280000)},
        {"family_id": "mf_deloitte_sal", "name": "Deloitte Advisory Payroll", "aliases": ["PAYROLL DISBURSEMENT DELOITTE", "DELOITTE CONSULTING SALARY", "CMS SALARY DELOITTE INDIA"], "amt": (45000, 210000)},
        {"family_id": "mf_ey_sal", "name": "Ernst & Young Payroll", "aliases": ["SALARY FOR MONTH EY LLP", "EY GDS INDIA CORP PAYROLL", "NEFT-EY-SALARY-CREDIT"], "amt": (42000, 195000)},
        {"family_id": "mf_pwc_sal", "name": "PwC India Payroll", "aliases": ["PWC INDIA CORP PAYROLL", "PRICEWATERHOUSECOOPERS SALARY", "CMS SALARY PWC INDIA"], "amt": (42000, 200000)},
        {"family_id": "mf_kpmg_sal", "name": "KPMG Advisory Salary", "aliases": ["KPMG ADVISORY SALARY", "KPMG INDIA CORP PAYROLL", "ACH CR KPMG TECH SALARY"], "amt": (40000, 190000)},
    ],
    "Freelance & Consulting": [
        {"family_id": "mf_upwork_payout", "name": "Upwork Escrow Inc", "aliases": ["UPWORK ESCROW INC PAYOUT", "UPWORK GLOBAL DISBURSEMENT", "ACH CR UPWORK FREELANCE"], "amt": (8000, 120000)},
        {"family_id": "mf_fiverr_payout", "name": "Fiverr International", "aliases": ["FIVERR INTERNATIONAL USD", "FIVERR PAYOUT FREELANCE", "FIVERR INC WIRE TRANSFER"], "amt": (5000, 85000)},
        {"family_id": "mf_razorpay_client", "name": "Razorpay Client Payout", "aliases": ["RAZORPAY CLIENT PAYOUT CONSULT", "RAZORPAYX PAYOUT INVOICE", "RAZORPAY FREELANCE TECH"], "amt": (10000, 150000)},
        {"family_id": "mf_freelancer_com", "name": "Freelancer.com Escrow", "aliases": ["FREELANCER.COM ESCROW", "FREELANCER ONLINE PAYOUT", "FREELANCER REVENUE WIRE"], "amt": (4000, 70000)},
        {"family_id": "mf_consulting_inv", "name": "Corporate Consulting Fee", "aliases": ["CONSULTING FEES INVOICE #", "TECH ADVISORY RETAINER INVOICE", "STRATEGY CONSULTING FEE CR"], "amt": (15000, 250000)},
        {"family_id": "mf_stripe_payout", "name": "Stripe Payouts", "aliases": ["STRIPE PAYOUT FREELANCE TECH", "STRIPE PAYMENTS DISBURSEMENT", "STRIPE INDIA PAYOUT CR"], "amt": (12000, 180000)},
        {"family_id": "mf_client_wire", "name": "International Client Wire", "aliases": ["CLIENT WIRE TRANSFER ADVISORY", "INWARD REMITTANCE TECH CONSULT", "CROSS BORDER CONSULTING PAY"], "amt": (25000, 350000)},
        {"family_id": "mf_deel_contract", "name": "Deel Inc Contractor", "aliases": ["DEEL INC CONTRACTOR PAYOUT", "DEEL PAYMENTS FREELANCE", "DEEL PAYROLL CONTRACT"], "amt": (30000, 220000)},
        {"family_id": "mf_toptal_payout", "name": "Toptal LLC Escrow", "aliases": ["TOPTAL CONTRACT PAYOUT", "TOPTAL LLC WIRE TRANSFER", "TOPTAL FREELANCE ENG"], "amt": (35000, 280000)},
        {"family_id": "mf_codecanyon", "name": "Envato Author Revenue", "aliases": ["CODECANYON AUTHOR REVENUE", "ENVATO MARKETPLACE PAYOUT", "ENVATO ELEMENTS AUTHOR"], "amt": (5000, 65000)},
        {"family_id": "mf_substack_creator", "name": "Substack Creator Revenue", "aliases": ["SUBSTACK CREATOR PAYOUT", "SUBSTACK INC NEWSLETTER REV", "STRIPE SUBSTACK EARNINGS"], "amt": (3000, 45000)},
        {"family_id": "mf_uxdesign_retainer", "name": "UX Design Retainer", "aliases": ["UX DESIGN RETAINER INVOICE", "DESIGN SPRINT CONSULTING FEE", "UI DESIGN MILESTONE PAYMENT"], "amt": (15000, 110000)},
        {"family_id": "mf_dataaudit_fee", "name": "Data Audit Consulting", "aliases": ["DATA AUDIT CONSULTING FEE", "TECH STACK AUDIT PAYMENT", "SECURITY COMPLIANCE AUDIT CR"], "amt": (20000, 180000)},
        {"family_id": "mf_gstinvoice_pay", "name": "GST Invoice Client Payout", "aliases": ["GST INVOICE PAYMENT RECEIVED", "TAX INVOICE ADVISORY SETTLE", "CLIENT B2B CONSULTING PAY"], "amt": (15000, 160000)},
        {"family_id": "mf_contentwriting_pay", "name": "Content Strategy Fee", "aliases": ["TECHNICAL WRITING INVOICE", "CONTENT MARKETING RETAINER", "COPYWRITING PROJECT PAYOUT"], "amt": (6000, 55000)},
    ],
    "Investment Returns": [
        {"family_id": "mf_zerodha_div", "name": "Zerodha Broking Dividend", "aliases": ["ZERODHA BROKING DIVIDEND PAYOUT", "ZERODHA SECURITIES ECS CR", "ZERODHA DIVIDEND CREDIT"], "amt": (200, 15000)},
        {"family_id": "mf_groww_mf_redemp", "name": "Groww MF Redemption", "aliases": ["GROWW MUTUAL FUND REDEMPTION", "BILLNEXT GROWW MF PAYOUT", "GROWW INVEST MF REDEEM"], "amt": (2000, 85000)},
        {"family_id": "mf_hdfcmf_dividend", "name": "HDFC Mutual Fund Dividend", "aliases": ["HDFC MUTUAL FUND DIVIDEND", "HDFC ASSET MGMT CO DIV CR", "HDFC MF SCHEME PAYOUT"], "amt": (500, 18000)},
        {"family_id": "mf_sbimf_dividend", "name": "SBI Mutual Fund Dividend", "aliases": ["SBI MUTUAL FUND SCHEME PAYOUT", "SBI FUNDS MANAGEMENT DIV", "SBI MF IDCW CREDIT"], "amt": (450, 16000)},
        {"family_id": "mf_iciciprumf_pay", "name": "ICICI Prudential MF Payout", "aliases": ["ICICI PRU MF REDEMPTION CREDIT", "ICICI PRU AMC DIVIDEND", "ICICI PRU MF IDCW"], "amt": (800, 35000)},
        {"family_id": "mf_fdmaturity_int", "name": "Fixed Deposit Interest", "aliases": ["INTEREST CREDIT FD MATURITY", "TERM DEPOSIT INTEREST CR", "QUARTERLY FD INTEREST CREDIT"], "amt": (1200, 45000)},
        {"family_id": "mf_savings_quarterly", "name": "Savings Account Interest", "aliases": ["QUARTERLY SAVINGS INTEREST CR", "SB INTEREST CREDIT HDFC", "SAVINGS BANK INT CR ICICI"], "amt": (150, 6500)},
        {"family_id": "mf_tcs_dividend", "name": "TCS Stock Dividend", "aliases": ["TCS DIVIDEND DIRECT CREDIT", "TATA CONSULTANCY ECS DIVIDEND", "TCS INTERIM DIVIDEND RTGS"], "amt": (500, 25000)},
        {"family_id": "mf_reliance_dividend", "name": "Reliance Industries Dividend", "aliases": ["RELIANCE IND DIVIDEND ECS", "RIL ANNUAL DIVIDEND DIRECT CR", "RELIANCE INDUSTRIES DIV"], "amt": (400, 22000)},
        {"family_id": "mf_infosys_dividend", "name": "Infosys Dividend", "aliases": ["INFOSYS DIVIDEND PAYMENT RTGS", "INFOSYS LTD INTERIM DIVIDEND", "INFY ECS DIVIDEND CREDIT"], "amt": (450, 28000)},
        {"family_id": "mf_kfintech_payout", "name": "KFintech MF Payout", "aliases": ["KFINTECH MF DIVIDEND DISBURSAL", "KFIN TECHNOLOGIES MF PAYOUT", "KFINTECH SCHEME REDEMPTION"], "amt": (600, 30000)},
        {"family_id": "mf_cams_payout", "name": "CAMS MF Payout", "aliases": ["CAMS MUTUAL FUND PAYOUT", "COMPUTER AGE MGMT CAMS CR", "CAMS SCHEME DIVIDEND ECS"], "amt": (500, 32000)},
        {"family_id": "mf_rbibond_interest", "name": "RBI Floating Rate Bond", "aliases": ["RBI FLOATING RATE BOND INTEREST", "RESERVE BANK GOVT BOND INT", "RBI TAXABLE BOND INT CR"], "amt": (2500, 38000)},
        {"family_id": "mf_nsc_interest", "name": "National Savings Cert", "aliases": ["NATIONAL SAVINGS CERT INTEREST", "POST OFFICE TD INT CREDIT", "NSC ACCRUED INT PAYOUT"], "amt": (1000, 22000)},
        {"family_id": "mf_sgb_goldinterest", "name": "Sovereign Gold Bond Int", "aliases": ["SOVEREIGN GOLD BOND INTEREST", "SGB 2.5 PERCENT SEMI-ANNUAL", "RBI SGB TRANCHE INTEREST"], "amt": (1250, 18500)},
    ],
    "Business Income": [
        {"family_id": "mf_bharatpe_settle", "name": "BharatPe QR Settlement", "aliases": ["BHARATPE QR DAILY SETTLEMENT", "RESILIENT INNOVATIONS BHARATPE", "BHARATPE MERCHANT PAYOUT"], "amt": (800, 45000)},
        {"family_id": "mf_paytm_merchant", "name": "Paytm Merchant Settlement", "aliases": ["PAYTM MERCHANT SETTLEMENT", "ONE97 COMMUNICATIONS BIZ", "PAYTM QR BUSINESS PAYOUT"], "amt": (1000, 55000)},
        {"family_id": "mf_pinelabs_batch", "name": "Pine Labs POS Settlement", "aliases": ["PINE LABS POS BATCH SETTLEMENT", "PINE LABS MERCHANT PAYOUT", "PINE LABS DAILY CARD CR"], "amt": (2500, 85000)},
        {"family_id": "mf_razorpay_merchant", "name": "Razorpay Merchant Inflow", "aliases": ["RAZORPAY MERCHANT INFLOW", "RAZORPAY SETTLEMENT BIZ", "RAZORPAY E-COM MERCHANT CR"], "amt": (1500, 95000)},
        {"family_id": "mf_cashfree_settle", "name": "Cashfree Business Settle", "aliases": ["CASHFREE BUSINESS SETTLEMENT", "CASHFREE PAYMENTS MERCHANT", "CASHFREE DAILY BATCH CR"], "amt": (1200, 65000)},
        {"family_id": "mf_swipepos_batch", "name": "Card Swipe POS Settlement", "aliases": ["SWIPE MACHINE DAILY BATCH CR", "EDC POS TERMINAL SETTLEMENT", "HDFC POS MERCHANT SETTLE"], "amt": (3000, 90000)},
        {"family_id": "mf_b2b_customerinv", "name": "B2B Customer Invoice Pay", "aliases": ["CUSTOMER INVOICE SETTLEMENT B2B", "COMMERCIAL INVOICE CLEARING", "B2B PRODUCT SALES PAYMENT"], "amt": (10000, 250000)},
        {"family_id": "mf_instamojo_payout", "name": "Instamojo Merchant Payout", "aliases": ["INSTAMOJO MERCHANT PAYOUT", "INSTAMOJO ONLINE STORE CR", "INSTAMOJO BUSINESS DISB"], "amt": (800, 35000)},
        {"family_id": "mf_mosambee_pos", "name": "Mosambee POS Credit", "aliases": ["MOSAMBEE POS CREDIT", "MOSAMBEE MERCHANT BATCH CR", "MOSAMBEE PAYMENT SOLUTIONS"], "amt": (1500, 48000)},
        {"family_id": "mf_payu_biz_payout", "name": "PayU Payments Business", "aliases": ["PAYU PAYMENTS BUSINESS PAYOUT", "PAYU ENTERPRISE SETTLEMENT", "PAYU BIZ GATEWAY DISB"], "amt": (2000, 75000)},
        {"family_id": "mf_billdesk_merchant", "name": "BillDesk Merchant Settle", "aliases": ["BILLDESK MERCHANT SETTLEMENT", "BILLDESK PAYMENT BATCH CR", "INDIAIDEAS BILLDESK SETTLE"], "amt": (1800, 60000)},
        {"family_id": "mf_wholesale_supply", "name": "Wholesale Supply Payment", "aliases": ["WHOLESALE SUPPLY PAYMENT CR", "TRADE RECEIVABLES PAYMENT", "RETAILER BATCH SETTLEMENT"], "amt": (15000, 220000)},
        {"family_id": "mf_distributor_inv", "name": "Distributor Invoice Credit", "aliases": ["DISTRIBUTOR INVOICE PAYMENT", "DISTRIBUTOR PAYMENT RECEIVED", "AGENCY GOODS INVOICE CR"], "amt": (12000, 180000)},
        {"family_id": "mf_phonepe_business", "name": "PhonePe for Business", "aliases": ["PHONEPE FOR BUSINESS SETTLE", "PHONEPE MERCHANT DAILY DISB", "PHONEPE QR STORE CR"], "amt": (800, 40000)},
        {"family_id": "mf_ecom_seller_disb", "name": "E-Commerce Seller Payout", "aliases": ["E-COMMERCE SELLER DISBURSEMENT", "MARKETPLACE SELLER SETTLEMENT", "ONLINE STORE SALES PAYOUT"], "amt": (3500, 85000)},
    ],
    "Rental Income": [
        {"family_id": "mf_rent_oakwood", "name": "Rent Flat 302 Oakwood", "aliases": ["RENT CREDIT FLAT 302 OAKWOOD", "OAKWOOD APARTMENT FLAT 302 RENT", "MONTHLY RENT FLAT 302"], "amt": (18000, 42000)},
        {"family_id": "mf_tenant_monthly", "name": "Tenant Monthly Rent", "aliases": ["TENANT MONTHLY RENT TRANSFER", "MONTHLY RENT FROM TENANT", "IMPS-RENT-TENANT-FLAT"], "amt": (15000, 48000)},
        {"family_id": "mf_commercial_shop", "name": "Commercial Shop Rent", "aliases": ["RENTAL CREDIT FOR COMMERCIAL SHOP", "COMMERCIAL RENTAL PAYMENT CR", "SHOP LEASE RENT MONTHLY"], "amt": (25000, 95000)},
        {"family_id": "mf_prestige_enclave", "name": "Prestige Enclave Rent", "aliases": ["PRESTIGE ENCLAVE FLAT 504 RENT", "PRESTIGE RESIDENCY RENT CR", "PRESTIGE TOWER RENTAL TRANSFER"], "amt": (28000, 65000)},
        {"family_id": "mf_monthly_rental", "name": "Monthly Rental NEFT", "aliases": ["NEFT-TENANT RENT FOR MONTH", "RENT FOR RESIDENTIAL HOUSE", "RENTAL PAYMENT RECEIVED"], "amt": (16000, 52000)},
        {"family_id": "mf_imps_rent_rohit", "name": "IMPS Rent Transfer", "aliases": ["IMPS-RENT-ROHIT SHARMA-FLAT401", "RENT PAYMENT VIA IMPS", "TENANT UPI RENT TRANSFER"], "amt": (14000, 38000)},
        {"family_id": "mf_advance_deposit", "name": "Rental Advance Deposit", "aliases": ["RENTAL ADVANCE DEPOSIT TENANT", "TENANT LEASE DEPOSIT CREDIT", "SECURITY DEPOSIT FROM TENANT"], "amt": (50000, 200000)},
        {"family_id": "mf_warehouse_lease", "name": "Warehouse Lease Rent", "aliases": ["WAREHOUSE LEASE RENT PAYMENT", "GODOWN MONTHLY RENTAL CR", "STORAGE SPACE LEASE RENT"], "amt": (35000, 150000)},
        {"family_id": "mf_shop12_market", "name": "Shop 12 Market Rent", "aliases": ["SHOP NO 12 MARKET RENT", "RETAIL SHOP LEASE CREDIT", "COMMERCIAL PREMISES RENT"], "amt": (20000, 75000)},
        {"family_id": "mf_annual_rent", "name": "Annual Lease Rental", "aliases": ["ANNUAL RENT PAYMENT TENANT", "6 MONTH ADVANCE RENT CREDIT", "ANNUAL LEASE PAYMENT CR"], "amt": (90000, 350000)},
        {"family_id": "mf_residential_credit", "name": "Residential Rental Credit", "aliases": ["RESIDENTIAL RENTAL CREDIT", "FLAT BHADA PAYMENT NEFT", "MAKAN KIRAYA CREDIT"], "amt": (12000, 35000)},
        {"family_id": "mf_guesthouse_lease", "name": "Guest House Monthly Lease", "aliases": ["GUEST HOUSE MONTHLY LEASE CR", "SERVICED APARTMENT RENT", "CORPORATE GUESTHOUSE LEASE"], "amt": (30000, 120000)},
        {"family_id": "mf_office_sublease", "name": "Office Space Sublease", "aliases": ["OFFICE SPACE SUBLEASE RENT", "COWORKING DESK SUBLEASE CR", "CABIN RENTAL PAYMENT BIZ"], "amt": (15000, 85000)},
        {"family_id": "mf_farmhouse_rent", "name": "Farmhouse Rental Income", "aliases": ["FARMHOUSE RENTAL INCOME", "WEEKEND VILLA RENTAL CREDIT", "HOLIDAY HOME LEASE RENT"], "amt": (20000, 90000)},
        {"family_id": "mf_parking_lease", "name": "Parking Slot Lease", "aliases": ["PARKING SLOT MONTHLY LEASE", "SOCIETY PARKING SPACE RENT", "GARAGE RENTAL CREDIT"], "amt": (2000, 8000)},
    ],
    "Other Income": [
        {"family_id": "mf_cred_cashback", "name": "CRED Cashback Reward", "aliases": ["CRED CASHBACK REWARD WON", "DREAMPLUG CASHBACK CREDIT", "CRED REWARDS CASHBACK"], "amt": (25, 1200)},
        {"family_id": "mf_gpay_reward", "name": "Google Pay Reward Won", "aliases": ["GOOGLE PAY CASHBACK REWARD", "GPAY SCRATCH CARD REWARD", "GOOGLE PAY REWARD WINNING"], "amt": (10, 850)},
        {"family_id": "mf_itr_refund", "name": "Income Tax Refund ITR", "aliases": ["INCOME TAX REFUND ITR AY", "ITR REFUND CPC BANGALORE", "DIRECT TAXES REFUND RTGS"], "amt": (2500, 48000)},
        {"family_id": "mf_insurance_claim", "name": "Insurance Claim Payout", "aliases": ["SBI GENERAL INSURANCE CLAIM CR", "HEALTH CLAIM REIMBURSEMENT", "MOTOR INSURANCE CLAIM CREDIT"], "amt": (3500, 75000)},
        {"family_id": "mf_cc_cashback", "name": "Credit Card Cashback", "aliases": ["CASHBACK EARNED CREDIT CARD", "MONTHLY CC CASHBACK CREDIT", "REWARDS POINT CASHBACK CR"], "amt": (150, 3500)},
        {"family_id": "mf_lpg_subsidy", "name": "LPG Govt Subsidy DBT", "aliases": ["GOVT SUBSIDY DIRECT BENEFIT LPG", "DBTL LPG SUBSIDY CREDIT", "PAHAL LPG SUBSIDY APBS"], "amt": (200, 450)},
        {"family_id": "mf_festive_shagun", "name": "Festive Shagun Gift", "aliases": ["FESTIVE SHAGUN GIFT TRANSFER", "DIWALI SHAGUN FROM FAMILY", "RAKHI GIFT TRANSFER FROM BROTHER"], "amt": (501, 11000)},
        {"family_id": "mf_birthday_gift", "name": "Birthday Gift Family", "aliases": ["BIRTHDAY GIFT FROM FAMILY", "ANNIVERSARY GIFT CREDIT", "GIFT FROM PARENTS NEFT"], "amt": (1000, 25000)},
        {"family_id": "mf_reward_redempt", "name": "Reward Points Redemption", "aliases": ["REWARDS POINTS REDEMPTION CR", "PAYBACK POINTS CASH CONVERT", "CRED COINS CONVERSION CR"], "amt": (100, 2500)},
        {"family_id": "mf_security_return", "name": "Security Deposit Return", "aliases": ["REFUND OF EXCESS SECURITY DEPOSIT", "BROADBAND DEPOSIT REFUND", "HOTEL SECURITY DEPOSIT RETURN"], "amt": (1000, 15000)},
        {"family_id": "mf_lottery_prize", "name": "Prize Contest Credit", "aliases": ["LOTTERY PRIZE MONEY CREDIT", "HACKATHON PRIZE MONEY REWARD", "QUIZ CONTEST WINNING CREDIT"], "amt": (1000, 50000)},
        {"family_id": "mf_scrap_sale", "name": "Scrap Material Sale", "aliases": ["SCRAP MATERIAL SALE CASH", "OLD NEWSPAPER RADDHI REVENUE", "USED FURNITURE SALE UPI"], "amt": (200, 3500)},
        {"family_id": "mf_compensation_cr", "name": "Dispute Compensation", "aliases": ["COMPENSATION SETTLEMENT CREDIT", "AIRLINE DELAY COMPENSATION", "LEGAL SETTLEMENT PROCEEDS"], "amt": (1500, 25000)},
        {"family_id": "mf_lic_maturity", "name": "Life Insurance Maturity", "aliases": ["POLICY MATURITY PROCEEDS LIC", "LIC MONEY BACK POLICY CR", "INSURANCE SURRENDER VALUE"], "amt": (25000, 350000)},
        {"family_id": "mf_pf_settlement", "name": "Provident Fund Settlement", "aliases": ["PROVIDENT FUND SETTLEMENT PF", "EPFO FINAL SETTLEMENT CR", "EPFO PENSION CLAIM CREDIT"], "amt": (30000, 450000)},
    ]
}

# -----------------------------------------------------------------------------
# 3. NARRATIVE TEMPLATES & SYNTHETIC NOISE ENGINE
# -----------------------------------------------------------------------------
# Templates simulate diverse Indian banking formats: UPI, POS, E-Commerce, NEFT, IMPS, RTGS, ACH
# -----------------------------------------------------------------------------
# 3. DISJOINT SYNTACTIC TEMPLATE FAMILIES
# -----------------------------------------------------------------------------
# Disjoint template families ensure zero template leakage across evaluation partitions
PARTITION_TEMPLATES: Dict[str, List[Tuple[str, str]]] = {
    "train": [
        ("tf_tr_upi_01", "UPI/{merchant}/{rrn}/PAYMENT"),
        ("tf_tr_upi_02", "UPI/{merchant}/{rrn}"),
        ("tf_tr_upi_03", "Paid to {merchant} via UPI ref {rrn}"),
        ("tf_tr_upi_04", "{merchant} UPI/CR/{rrn}"),
        ("tf_tr_pos_01", "POS {merchant} BLR {date} {card}"),
        ("tf_tr_pos_02", "POS DEBIT: {merchant} TRANS ID {rrn}"),
        ("tf_tr_ecom_01", "E-COMMERCE PUR/{merchant}/{rrn}"),
        ("tf_tr_ecom_02", "VISA DEBIT* {merchant} {rrn}"),
        ("tf_tr_neft_01", "NEFT CR-{merchant}-{rrn}"),
        ("tf_tr_neft_02", "NEFT DR-{merchant}-{rrn}"),
        ("tf_tr_imps_01", "IMPS/{rrn}/{merchant}/TRF"),
        ("tf_tr_autopay_01", "AUTOPAY DEBIT: {merchant} REF#{rrn}"),
        ("tf_tr_raw_01", "{merchant} REF#{rrn}"),
        ("tf_tr_raw_02", "PURCHASE AT {merchant} TXN#{rrn}")
    ],
    "val": [
        ("tf_val_upi_01", "UPI-P2M-{merchant}-{rrn}"),
        ("tf_val_pos_01", "POS/{merchant}/MUMBAI/{card} REF#{rrn}"),
        ("tf_val_mandate_01", "E-MANDATE/{merchant}/SUB/{rrn}"),
        ("tf_val_bank_01", "ACH CR {merchant} CORP {rrn}"),
        ("tf_val_raw_01", "PAYMENT TO {merchant} REF {rrn}")
    ],
    "unseen_test": [
        ("tf_test_upi_01", "UPI/{merchant}@{bank}/{rrn}/Txn"),
        ("tf_test_pos_01", "RUPAY DEBIT PUR-{merchant}-{rrn}"),
        ("tf_test_mandate_01", "SI {merchant} MONTHLY BILL #{rrn}"),
        ("tf_test_bank_01", "RTGS INWARD/{merchant}/{rrn}"),
        ("tf_test_raw_01", "{merchant} ORDER #{rrn}")
    ],
    "oot_test": [
        ("tf_oot_upi_01", "{merchant} /UPI/{rrn}/Payment"),
        ("tf_oot_upi_02", "UPI/P2M/{rrn}/{merchant}/Order"),
        ("tf_oot_card_01", "E-COM PUR/{merchant}/{rrn} {card}"),
        ("tf_oot_bank_01", "NACH DR {merchant} MANDATE {rrn}"),
        ("tf_oot_bbps_01", "BBPS PAYMENT TO {merchant} REF {rrn}")
    ]
}

BANKS = ["okhdfcbank", "okaxis", "okicici", "paytm", "ybl", "ibl", "barodampay", "sbi"]


def generate_rrn(rng: random.Random) -> str:
    """Generates a realistic 12-digit UPI / banking reference number."""
    return f"{rng.randint(100000000000, 999999999999)}"


def generate_card_mask(rng: random.Random) -> str:
    """Generates a masked card suffix (e.g., XX4912 or *8021)."""
    prefix = rng.choice(["XX", "*", "X-"])
    digits = rng.randint(1000, 9999)
    return f"{prefix}{digits}"


def apply_casing_and_noise(text: str, rng: random.Random) -> str:
    """Applies realistic banking casing and whitespace/typing noise."""
    case_style = rng.choice(["upper", "upper", "title", "mixed", "lower"])
    if case_style == "upper":
        text = text.upper()
    elif case_style == "title":
        text = text.title()
    elif case_style == "lower":
        text = text.lower()
    # 5% chance of trailing reference tag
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
    """
    Partitions merchant families for every category into three disjoint groups:
    - Train (60-70% of families)
    - Val (15-20% of families)
    - Unseen-Test (15-20% of families)

    Guarantees mathematically that:
      TrainFamilies ∩ ValFamilies = ∅
      TrainFamilies ∩ UnseenTestFamilies = ∅
      ValFamilies ∩ UnseenTestFamilies = ∅
    """
    train_catalog = {}
    val_catalog = {}
    unseen_test_catalog = {}

    for cat, families in catalog.items():
        shuffled = list(families)
        rng.shuffle(shuffled)
        n = len(shuffled)
        assert n >= 15, f"Category '{cat}' must have at least 15 merchant families for disjoint splitting. Found {n}."

        # Assign at least 3 families to Unseen-Test, 2 to Val, remainder (10+) to Train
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
    """Generates a single synthetic transaction record adhering strictly to constraints."""
    alias = rng.choice(merchant_family["aliases"])
    tf_id, template = rng.choice(PARTITION_TEMPLATES[split_name])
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

    # Guarantee cross-split narrative uniqueness
    attempts = 0
    while desc.strip().lower() in seen_narratives and attempts < 10:
        rrn_new = generate_rrn(rng)
        desc = f"{desc} RRN{rrn_new}"
        attempts += 1
    seen_narratives.add(desc.strip().lower())

    # Amount generation within merchant family bounds with realistic cent/paise fractions
    min_amt, max_amt = merchant_family["amt"]
    base_amt = rng.uniform(min_amt, max_amt)
    if base_amt > 1000:
        # Round to integer or 0.50
        amount = round(base_amt, 2 if rng.random() < 0.3 else 0)
    else:
        amount = round(base_amt, 2 if rng.random() < 0.5 else 0)

    # Ensure amount is strictly positive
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
    """Generates records for an entire partition."""
    records = []
    curr_id = id_start

    for cat, count in target_counts.items():
        direction = "expense" if cat in EXPENSE_TARGETS else "income"
        families = catalog[cat]

        for _ in range(count):
            txn_id = f"TXN_V2_{curr_id:06d}"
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
    """
    Generates exactly 1,000 adversarial/OOD challenge records across 5 distinct categories:
    1. Ambiguous P2P transfers (200 records)
    2. Internal own-account transfers (200 records)
    3. Merchant refunds and purchase reversals (200 records)
    4. Random or non-financial noise (200 records)
    5. Extreme out-of-distribution amounts (200 records)

    All 1,000 records have expected_action = 'ABSTAIN' and ground_truth_category = 'ABSTAIN'.
    """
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
            "synthetic_transaction_id": f"CHALLENGE_V2_{curr_id:04d}",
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
            "synthetic_transaction_id": f"CHALLENGE_V2_{curr_id:04d}",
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
            "synthetic_transaction_id": f"CHALLENGE_V2_{curr_id:04d}",
            "transaction_direction": "income",  # credit reversal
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
            "synthetic_transaction_id": f"CHALLENGE_V2_{curr_id:04d}",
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
            "synthetic_transaction_id": f"CHALLENGE_V2_{curr_id:04d}",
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
# 7. MAIN GENERATION PIPELINE
# -----------------------------------------------------------------------------
def calculate_file_sha256(filepath: str) -> str:
    """Computes SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    print("=" * 80)
    print("STS FINTECH - PHASE 4.2D: PERSONAL FINANCE CLASSIFIER V2 DATASET GENERATION")
    print("=" * 80)

    # 1. Initialize random generator with deterministic seed
    rng = random.Random(GLOBAL_SEED)
    np_rng = np.random.RandomState(GLOBAL_SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"\n[1/6] Initialized deterministic generator with GLOBAL_SEED = {GLOBAL_SEED}")
    print(f"Target Output Directory: {OUTPUT_DIR}")

    # 2. Partition Merchant Families (Disjoint sets for Train, Val, Unseen-Test)
    print("\n[2/6] Partitioning merchant families into disjoint groups...")
    train_cat, val_cat, unseen_test_cat = partition_merchant_families(MERCHANT_FAMILIES, rng)

    # For OOT test, combine a realistic mix of known families (concept drift) and holiday/festive merchants
    oot_cat = dict(MERCHANT_FAMILIES)

    # Verify zero overlap between Train, Val, and Unseen-Test merchant families
    train_fams = set(mf["family_id"] for fams in train_cat.values() for mf in fams)
    val_fams = set(mf["family_id"] for fams in val_cat.values() for mf in fams)
    unseen_fams = set(mf["family_id"] for fams in unseen_test_cat.values() for mf in fams)

    overlap_train_val = train_fams.intersection(val_fams)
    overlap_train_unseen = train_fams.intersection(unseen_fams)
    overlap_val_unseen = val_fams.intersection(unseen_fams)

    assert len(overlap_train_val) == 0, f"Merchant leakage Train-Val: {overlap_train_val}"
    assert len(overlap_train_unseen) == 0, f"Merchant leakage Train-Unseen: {overlap_train_unseen}"
    assert len(overlap_val_unseen) == 0, f"Merchant leakage Val-Unseen: {overlap_val_unseen}"
    print(f"  ✔ Train Families: {len(train_fams)} | Val Families: {len(val_fams)} | Unseen Test Families: {len(unseen_fams)}")
    print("  ✔ Zero merchant family overlap verified across Train, Val, and Unseen-Test partitions.")

    # 3. Calculate Stratified Target Allocations
    # All class counts are exact multiples of 10!
    # Train = 70%, Val = 10%, Unseen-Test = 10%, OOT-Test = 10%
    all_targets = {**EXPENSE_TARGETS, **INCOME_TARGETS}
    train_targets = {k: (v * 7) // 10 for k, v in all_targets.items()}
    val_targets = {k: v // 10 for k, v in all_targets.items()}
    unseen_targets = {k: v // 10 for k, v in all_targets.items()}
    oot_targets = {k: v // 10 for k, v in all_targets.items()}

    assert sum(train_targets.values()) == 59500, f"Train count error: {sum(train_targets.values())}"
    assert sum(val_targets.values()) == 8500, f"Val count error: {sum(val_targets.values())}"
    assert sum(unseen_targets.values()) == 8500, f"Unseen test count error: {sum(unseen_targets.values())}"
    assert sum(oot_targets.values()) == 8500, f"OOT test count error: {sum(oot_targets.values())}"
    print("\n[3/6] Target partition allocations verified:")
    print("  * Train (70%):          59,500 records")
    print("  * Validation (10%):      8,500 records")
    print("  * Unseen-Merchant (10%): 8,500 records")
    print("  * Out-of-Time (10%):     8,500 records")
    print("  * Grand Total:          85,000 records")

    # 4. Generate Main Dataset Partitions
    print("\n[4/6] Synthesizing 85,000 main dataset transactions...")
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
    print("\n[5/6] Synthesizing 1,000-record adversarial / OOD challenge suite...")
    challenge_records = generate_adversarial_challenge_suite(1, seen_narratives, rng)
    df_challenge = pd.DataFrame(challenge_records)
    assert len(df_challenge) == 1000, f"Challenge dataset length error: {len(df_challenge)}"
    print(f"  ✔ Synthesized {len(df_challenge):,} challenge records across 5 challenge categories.")

    # 6. Export Datasets & Generate Manifest
    print("\n[6/6] Exporting CSV artifacts and computing SHA-256 hashes...")
    train_path = os.path.join(OUTPUT_DIR, "personal_v2_train.csv")
    val_path = os.path.join(OUTPUT_DIR, "personal_v2_val.csv")
    unseen_path = os.path.join(OUTPUT_DIR, "personal_v2_unseen_test.csv")
    oot_path = os.path.join(OUTPUT_DIR, "personal_v2_oot_test.csv")
    main_path = os.path.join(OUTPUT_DIR, "personal_transactions_synthetic_v2.csv")
    challenge_path = os.path.join(OUTPUT_DIR, "personal_v2_adversarial_challenge.csv")

    df_train.to_csv(train_path, index=False)
    df_val.to_csv(val_path, index=False)
    df_unseen.to_csv(unseen_path, index=False)
    df_oot.to_csv(oot_path, index=False)
    df_main.to_csv(main_path, index=False)
    df_challenge.to_csv(challenge_path, index=False)

    hashes = {
        "personal_v2_train.csv": calculate_file_sha256(train_path),
        "personal_v2_val.csv": calculate_file_sha256(val_path),
        "personal_v2_unseen_test.csv": calculate_file_sha256(unseen_path),
        "personal_v2_oot_test.csv": calculate_file_sha256(oot_path),
        "personal_transactions_synthetic_v2.csv": calculate_file_sha256(main_path),
        "personal_v2_adversarial_challenge.csv": calculate_file_sha256(challenge_path)
    }

    manifest = {
        "dataset_name": "personal_finance_classifier_v2_synthetic_dataset",
        "version": DATA_GEN_VERSION,
        "generation_timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "global_random_seed": GLOBAL_SEED,
        "total_main_records": len(df_main),
        "total_challenge_records": len(df_challenge),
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
        "temporal_boundaries": {
            "train": {"start": "2026-01-01", "end": "2026-09-30"},
            "val": {"start": "2026-01-01", "end": "2026-09-30"},
            "unseen_test": {"start": "2026-01-01", "end": "2026-09-30"},
            "oot_test": {"start": "2026-10-01", "end": "2026-12-31"}
        },
        "sha256_checksums": hashes
    }

    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nDataset manifest successfully written to: {MANIFEST_PATH}")
    print("\n--- GENERATION COMPLETE ---")
    print(f"Main CSV (85k): {main_path} (SHA-256: {hashes['personal_transactions_synthetic_v2.csv'][:12]}...)")
    print(f"Challenge CSV (1k): {challenge_path} (SHA-256: {hashes['personal_v2_adversarial_challenge.csv'][:12]}...)")


if __name__ == "__main__":
    main()
