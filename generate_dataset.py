import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

np.random.seed(42)
random.seed(42)

# ─── Reference Data ─────────────────────────────────────────────────────────────

CROPS = {
    "Rice":       {"category": "Cereals",    "base_price": 2200, "season": "Kharif",  "peak_month": 11},
    "Wheat":      {"category": "Cereals",    "base_price": 2100, "season": "Rabi",    "peak_month": 4},
    "Maize":      {"category": "Cereals",    "base_price": 1900, "season": "Kharif",  "peak_month": 10},
    "Soybean":    {"category": "Oilseeds",   "base_price": 4400, "season": "Kharif",  "peak_month": 11},
    "Mustard":    {"category": "Oilseeds",   "base_price": 5200, "season": "Rabi",    "peak_month": 3},
    "Groundnut":  {"category": "Oilseeds",   "base_price": 5500, "season": "Kharif",  "peak_month": 11},
    "Cotton":     {"category": "Cash Crops", "base_price": 6200, "season": "Kharif",  "peak_month": 12},
    "Sugarcane":  {"category": "Cash Crops", "base_price": 3150, "season": "Annual",  "peak_month": 2},
    "Tomato":     {"category": "Vegetables", "base_price": 1800, "season": "Rabi",    "peak_month": 1},
    "Onion":      {"category": "Vegetables", "base_price": 1500, "season": "Rabi",    "peak_month": 12},
    "Potato":     {"category": "Vegetables", "base_price": 1200, "season": "Rabi",    "peak_month": 3},
    "Chickpea":   {"category": "Pulses",     "base_price": 5100, "season": "Rabi",    "peak_month": 4},
    "Lentil":     {"category": "Pulses",     "base_price": 5800, "season": "Rabi",    "peak_month": 5},
    "Turmeric":   {"category": "Spices",     "base_price": 7500, "season": "Kharif",  "peak_month": 3},
    "Chilli":     {"category": "Spices",     "base_price": 8500, "season": "Rabi",    "peak_month": 2},
}

STATES = {
    "Punjab":        "North",
    "Haryana":       "North",
    "Uttar Pradesh": "North",
    "Rajasthan":     "North",
    "Maharashtra":   "West",
    "Gujarat":       "West",
    "Madhya Pradesh":"Central",
    "Chhattisgarh":  "Central",
    "Andhra Pradesh":"South",
    "Tamil Nadu":    "South",
    "Karnataka":     "South",
    "Telangana":     "South",
    "West Bengal":   "East",
    "Bihar":         "East",
    "Odisha":        "East",
}

MARKETS = {
    "Punjab":        ["Amritsar Mandi", "Ludhiana Mandi", "Jalandhar Mandi"],
    "Haryana":       ["Karnal Mandi", "Hisar Mandi"],
    "Uttar Pradesh": ["Lucknow Mandi", "Agra Mandi", "Kanpur Mandi"],
    "Rajasthan":     ["Jaipur Mandi", "Jodhpur Mandi"],
    "Maharashtra":   ["Pune APMC", "Nashik APMC", "Mumbai APMC"],
    "Gujarat":       ["Ahmedabad Mandi", "Rajkot Mandi"],
    "Madhya Pradesh":["Indore Mandi", "Bhopal Mandi"],
    "Chhattisgarh":  ["Raipur Mandi"],
    "Andhra Pradesh":["Guntur Mandi", "Kurnool Mandi"],
    "Tamil Nadu":    ["Coimbatore Mandi", "Chennai Mandi"],
    "Karnataka":     ["Bengaluru APMC", "Hubli Mandi"],
    "Telangana":     ["Hyderabad Mandi", "Warangal Mandi"],
    "West Bengal":   ["Kolkata Mandi", "Siliguri Mandi"],
    "Bihar":         ["Patna Mandi", "Muzaffarpur Mandi"],
    "Odisha":        ["Bhubaneswar Mandi"],
}

# Seasonal rainfall by month (relative index)
RAINFALL_BY_MONTH = {1:5, 2:8, 3:12, 4:18, 5:30, 6:110, 7:200, 8:210, 9:150, 10:60, 11:20, 12:8}
TEMP_BY_MONTH     = {1:15, 2:18, 3:24, 4:32, 5:38, 6:36, 7:30, 8:29, 9:29, 10:27, 11:22, 12:16}

# ─── Disturbance Events ──────────────────────────────────────────────────────────
# (year, month, state_or_ALL, crop_or_ALL, price_multiplier, supply_multiplier)
DISTURBANCES = [
    (2019, 7,  "Maharashtra",   "Onion",    2.8,  0.4),   # Maharashtra floods → onion shortage
    (2020, 4,  "ALL",           "ALL",      1.3,  0.6),   # COVID lockdown → supply chain disruption
    (2020, 5,  "ALL",           "ALL",      1.4,  0.5),
    (2020, 6,  "ALL",           "ALL",      1.2,  0.7),
    (2021, 6,  "Rajasthan",     "ALL",      0.85, 1.2),   # Good monsoon surplus
    (2021, 9,  "Punjab",        "Rice",     0.9,  1.3),   # Bumper kharif crop
    (2022, 3,  "ALL",           "Wheat",    1.35, 0.75),  # Russia-Ukraine war → wheat shock
    (2022, 4,  "ALL",           "Wheat",    1.45, 0.7),
    (2022, 5,  "ALL",           "Wheat",    1.5,  0.65),
    (2022, 6,  "ALL",           "Wheat",    1.3,  0.75),
    (2022, 5,  "ALL",           "ALL",      1.1,  0.85),  # Fuel price surge
    (2023, 7,  "Andhra Pradesh","Tomato",   4.5,  0.2),   # Extreme heat → tomato crop failure
    (2023, 8,  "Andhra Pradesh","Tomato",   3.2,  0.3),
    (2023, 6,  "ALL",           "Cotton",   0.88, 1.15),  # Oversupply cotton
    (2024, 2,  "ALL",           "Mustard",  0.82, 1.25),  # Record mustard harvest
    (2024, 8,  "Bihar",         "ALL",      1.25, 0.7),   # Bihar floods
    (2024, 9,  "Odisha",        "Rice",     1.3,  0.65),  # Cyclone impact
]

# ─── Government MSP annual hike (~4–6% per year from 2018 base) ──────────────────
def get_msp(crop, year):
    base = CROPS[crop]["base_price"]
    hike = 1 + 0.05 * (year - 2018)
    return round(base * hike, 0)

# ─── Seasonal price multiplier ───────────────────────────────────────────────────
def seasonal_multiplier(crop, month):
    peak = CROPS[crop]["peak_month"]
    dist = min(abs(month - peak), 12 - abs(month - peak))
    # Prices highest ~6 months away from harvest peak (lean season), lowest at peak
    lean_factor = dist / 6.0
    return 0.88 + 0.28 * lean_factor

# ─── Build disturbance lookup ────────────────────────────────────────────────────
def get_disturbance(year, month, state, crop):
    price_mult = 1.0
    supply_mult = 1.0
    for dy, dm, dstate, dcrop, pm, sm in DISTURBANCES:
        if dy == year and dm == month:
            state_match = (dstate == "ALL" or dstate == state)
            crop_match  = (dcrop  == "ALL" or dcrop  == crop)
            if state_match and crop_match:
                price_mult  *= pm
                supply_mult *= sm
    return price_mult, supply_mult

# ─── Main generation ─────────────────────────────────────────────────────────────

rows = []
target = 10000

crop_list  = list(CROPS.keys())
state_list = list(STATES.keys())

# Generate dates spread from Jan 2018 to Dec 2024
date_range = pd.date_range("2018-01-01", "2024-12-31", freq="D")

while len(rows) < target:
    date   = random.choice(date_range)
    year   = date.year
    month  = date.month
    crop   = random.choice(crop_list)
    state  = random.choice(state_list)
    region = STATES[state]
    market = random.choice(MARKETS[state])

    crop_info = CROPS[crop]
    category  = crop_info["category"]
    season_name = crop_info["season"]

    # ── Season label ──
    if month in [6, 7, 8, 9, 10]:
        current_season = "Kharif"
    elif month in [11, 12, 1, 2, 3]:
        current_season = "Rabi"
    else:
        current_season = "Zaid"

    # ── MSP ──
    msp = get_msp(crop, year)

    # ── Base price with inflation trend ──
    inflation_factor = 1 + 0.055 * (year - 2018) + np.random.normal(0, 0.01)
    seasonal_factor  = seasonal_multiplier(crop, month)
    dist_price_mult, dist_supply_mult = get_disturbance(year, month, state, crop)

    # Regional price variation
    region_premium = {"North": 0.97, "South": 1.03, "East": 0.95, "West": 1.05, "Central": 0.98}[region]

    base_price = crop_info["base_price"] * inflation_factor * seasonal_factor * region_premium

    # ── Weather ──
    rainfall   = max(0, RAINFALL_BY_MONTH[month] * np.random.uniform(0.5, 1.8))
    temperature= TEMP_BY_MONTH[month] + np.random.normal(0, 2.5)
    humidity   = np.clip(30 + rainfall * 0.25 + np.random.normal(0, 8), 20, 95)
    soil_moist = np.clip(rainfall * 0.35 + np.random.normal(10, 5), 5, 80)

    # ── Supply dynamics ──
    base_arrival = np.random.lognormal(mean=8.5, sigma=0.7)          # tonnes
    supply_shock = dist_supply_mult * np.random.uniform(0.85, 1.15)
    arrival_qty  = round(base_arrival * supply_shock, 1)
    stock_level  = round(arrival_qty * np.random.uniform(0.4, 2.2), 1)

    supply_index = round(np.clip(100 - (arrival_qty / 12000) * 100 + np.random.normal(0, 5), 10, 100), 1)

    # ── Demand dynamics ──
    # Demand up during festivals, lean seasons, urban months
    festival_flag = 1 if month in [10, 11, 3, 4] else 0
    demand_index  = round(np.clip(
        55 + festival_flag * 12 + seasonal_factor * 15 + np.random.normal(0, 8), 20, 100
    ), 1)

    # ── Cost factors ──
    fuel_price       = round(85 + 0.8 * (year - 2018) * 12 + np.random.normal(0, 4), 1)
    transport_cost   = round(arrival_qty * 0.012 * fuel_price / 90 * np.random.uniform(0.9, 1.1), 2)
    fertilizer_cost  = round(3200 + 180 * (year - 2018) + np.random.normal(0, 200), 0)
    labor_cost       = round(8000 + 400 * (year - 2018) + np.random.normal(0, 500), 0)

    # ── Trade ──
    export_qty = round(max(0, np.random.lognormal(5.5, 1.2) if crop in ["Rice","Wheat","Cotton","Sugarcane","Spices"] else np.random.lognormal(3.0, 1.5)), 1)
    import_qty = round(max(0, np.random.lognormal(3.0, 1.5) if demand_index > 75 else np.random.lognormal(1.5, 1.2)), 1)

    # ── Indices ──
    wpi = round(100 + 3.5 * (year - 2018) + seasonal_factor * 5 + np.random.normal(0, 2), 2)
    cpi = round(100 + 4.2 * (year - 2018) + np.random.normal(0, 1.5), 2)
    inflation_rate = round(4.5 + np.random.normal(0, 1.2), 2)

    # ── Agri metrics ──
    crop_yield = round(np.clip(
        2.5 + rainfall * 0.003 - abs(temperature - 25) * 0.05 + np.random.normal(0, 0.3), 0.5, 6.5
    ), 2)
    area_cult  = round(np.random.lognormal(10.5, 0.6), 1)
    irrigation = round(np.clip(20 + np.random.normal(40, 20), 5, 99), 1)

    # ── Disturbance flags ──
    pest_index      = round(np.clip(np.random.exponential(8) + (humidity - 60) * 0.3, 0, 100), 1)
    disaster_flag   = 1 if dist_supply_mult < 0.75 else 0
    gov_flag        = 1 if dist_price_mult > 1.2 or dist_supply_mult < 0.75 else 0
    market_days     = random.choice([5, 6, 7])

    # ── Final price calculation ──
    price = base_price * dist_price_mult
    price += (demand_index - supply_index) * 5           # demand-supply gap premium
    price += (pest_index / 100) * base_price * 0.12      # pest impact on price
    price += (100 - irrigation) * 1.2                    # poor irrigation → scarcity premium
    price += transport_cost * 0.5
    price = max(price, msp * 0.92)                        # floor near MSP
    price = round(price + np.random.normal(0, price * 0.025), 0)   # small noise

    # ── Previous month price (approximation) ──
    prev_month_price = round(price * np.random.uniform(0.92, 1.08), 0)
    price_change_pct = round(((price - prev_month_price) / prev_month_price) * 100, 2)

    # ── Market sentiment ──
    if price_change_pct > 3:
        sentiment = "Bullish"
    elif price_change_pct < -3:
        sentiment = "Bearish"
    else:
        sentiment = "Neutral"

    rows.append({
        "Date":                       date.strftime("%Y-%m-%d"),
        "Year":                       year,
        "Month":                      month,
        "Season":                     current_season,
        "Crop_Name":                  crop,
        "Crop_Category":              category,
        "Crop_Season":                season_name,
        "State":                      state,
        "Region":                     region,
        "Market_Name":                market,
        "MSP_Price_Per_Quintal":      msp,
        "Arrival_Quantity_Tonnes":    arrival_qty,
        "Stock_Level_Tonnes":         stock_level,
        "Demand_Index":               demand_index,
        "Supply_Index":               supply_index,
        "Export_Quantity_Tonnes":     export_qty,
        "Import_Quantity_Tonnes":     import_qty,
        "Rainfall_mm":                round(rainfall, 1),
        "Temperature_Celsius":        round(temperature, 1),
        "Humidity_Percent":           round(humidity, 1),
        "Soil_Moisture_Index":        round(soil_moist, 1),
        "Crop_Yield_Tonnes_Per_Ha":   crop_yield,
        "Area_Under_Cultivation_Ha":  area_cult,
        "Irrigation_Coverage_Pct":    irrigation,
        "Fertilizer_Cost_Per_Acre":   fertilizer_cost,
        "Labor_Cost_Per_Acre":        labor_cost,
        "Fuel_Price_Per_Liter":       fuel_price,
        "Transportation_Cost":        transport_cost,
        "Wholesale_Price_Index":      wpi,
        "Consumer_Price_Index":       cpi,
        "Inflation_Rate_Pct":         inflation_rate,
        "Pest_Disease_Index":         pest_index,
        "Natural_Disaster_Flag":      disaster_flag,
        "Government_Intervention_Flag": gov_flag,
        "Festival_Season_Flag":       festival_flag,
        "Market_Days_Per_Week":       market_days,
        "Market_Sentiment":           sentiment,
        "Previous_Month_Price":       prev_month_price,
        "Price_Change_Pct":           price_change_pct,
        "Price_Per_Quintal":          price,          # TARGET VARIABLE
    })

df = pd.DataFrame(rows)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)   # shuffle

# ─── Save to Excel ───────────────────────────────────────────────────────────────
output_path = r"c:\Users\Raj singh senger\Downloads\Extra 2 projects\Agriculture Crop Price Prediction Using market Demand, Supply Trends, and Seasonal Data\dataset\agriculture_crop_price_dataset.xlsx"

with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
    df.to_excel(writer, index=False, sheet_name="Crop_Price_Data")

    # ── Summary sheet ──
    summary_data = {
        "Metric": [
            "Total Records", "Date Range", "Crops Covered", "States Covered",
            "Avg Price Per Quintal", "Min Price", "Max Price",
            "Disturbance Events Injected", "Columns"
        ],
        "Value": [
            len(df),
            f"{df['Date'].min()}  to  {df['Date'].max()}",
            df["Crop_Name"].nunique(),
            df["State"].nunique(),
            round(df["Price_Per_Quintal"].mean(), 2),
            df["Price_Per_Quintal"].min(),
            df["Price_Per_Quintal"].max(),
            len(DISTURBANCES),
            len(df.columns)
        ]
    }
    pd.DataFrame(summary_data).to_excel(writer, index=False, sheet_name="Summary")

    # ── Crop stats sheet ──
    crop_stats = df.groupby("Crop_Name")["Price_Per_Quintal"].agg(
        Count="count", Mean="mean", Std="std", Min="min", Max="max"
    ).round(2).reset_index()
    crop_stats.to_excel(writer, index=False, sheet_name="Crop_Statistics")

print(f"Dataset generated successfully!")
print(f"Total rows : {len(df)}")
print(f"Total cols : {len(df.columns)}")
print(f"Columns    : {list(df.columns)}")
