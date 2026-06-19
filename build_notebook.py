"""
Generates and executes the Agriculture Crop Price Prediction notebook.
"""
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

nb = new_notebook()
cells = []

def mc(text): return new_markdown_cell(text)
def cc(code): return new_code_cell(code)

# ── TITLE ─────────────────────────────────────────────────────────────────────
cells.append(mc("""# 🌾 Agriculture Crop Price Prediction
## Market Demand, Supply Trends & Seasonal Data
**Dataset:** 10,000 records | 40 features | Period: 2018–2024

**Target Variable:** `Price_Per_Quintal` (₹ per Quintal)

**Sections:**
1. Load Dataset
2. Data Exploration
3. Data Cleaning
4. Outlier Detection & Removal
5. Trend Analysis
6. Univariate Analysis
7. Bivariate Analysis
8. Multivariate Analysis
9. Feature Engineering & Preprocessing
10. Model Training (7+ ML Models)
11. Results Evaluation & Comparison
12. Best Model Saving (Pickle)
13. Predictions Using Pickle
"""))

# ── IMPORTS ───────────────────────────────────────────────────────────────────
cells.append(mc("## 0. Imports & Setup"))
cells.append(cc("""\
%matplotlib inline
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import warnings
import pickle
import os
from scipy import stats

warnings.filterwarnings('ignore')
plt.rcParams['figure.dpi'] = 100
plt.rcParams['font.size'] = 10
sns.set_theme(style='whitegrid', palette='husl')
pd.set_option('display.max_columns', 60)
pd.set_option('display.float_format', '{:.2f}'.format)

from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor,
                               ExtraTreesRegressor)
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
from xgboost import XGBRegressor
import lightgbm as lgb
from lightgbm import LGBMRegressor

# Create output directories
os.makedirs('plots',  exist_ok=True)
os.makedirs('models', exist_ok=True)

print("✅ All imports successful")
print(f"   pandas  {pd.__version__}  |  numpy {np.__version__}")
print(f"   sklearn | xgboost {xgb.__version__}  |  lightgbm {lgb.__version__}")
"""))

# ── LOAD DATA ─────────────────────────────────────────────────────────────────
cells.append(mc("## 1. Load Dataset"))
cells.append(cc("""\
DATA_PATH = r"dataset/agriculture_crop_price_dataset.xlsx"
df = pd.read_excel(DATA_PATH, sheet_name='Crop_Price_Data')
print(f"✅ Dataset loaded  →  {df.shape[0]:,} rows  ×  {df.shape[1]} columns")
df.head(5)
"""))

# ── EXPLORATION ───────────────────────────────────────────────────────────────
cells.append(mc("## 2. Data Exploration"))

cells.append(mc("### 2.1 Shape, Columns & Data Types"))
cells.append(cc("""\
print(f"Shape  : {df.shape[0]:,} rows  ×  {df.shape[1]} columns")
print()
print("Column overview:")
col_info = pd.DataFrame({
    'dtype':    df.dtypes,
    'non_null': df.notnull().sum(),
    'unique':   df.nunique(),
    'sample':   [str(df[c].iloc[0]) for c in df.columns]
})
print(col_info.to_string())
"""))

cells.append(mc("### 2.2 First & Last Rows"))
cells.append(cc("""\
print("──── First 5 rows ────")
display(df.head(5))
print("\\n──── Last 5 rows ────")
display(df.tail(5))
"""))

cells.append(mc("### 2.3 Statistical Summary"))
cells.append(cc("""\
desc = df.describe().T
desc['skew']  = df.describe().T.index.map(lambda c: df[c].skew()  if c in df.select_dtypes(include='number').columns else np.nan)
desc['kurt']  = df.describe().T.index.map(lambda c: df[c].kurtosis() if c in df.select_dtypes(include='number').columns else np.nan)
print("Statistical Summary (numerical columns):")
display(desc.style.background_gradient(cmap='YlOrRd', subset=['mean','std']))
"""))

cells.append(mc("### 2.4 Target Variable Distribution"))
cells.append(cc("""\
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Histogram + KDE
axes[0].hist(df['Price_Per_Quintal'], bins=50, color='steelblue', edgecolor='white', linewidth=0.4, alpha=0.85, density=True)
df['Price_Per_Quintal'].plot.kde(ax=axes[0], color='red', linewidth=2)
axes[0].set_title('Price Distribution (KDE)', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Price (₹/Quintal)')

# By crop category  (use seaborn to support ordering)
cat_order = df.groupby('Crop_Category')['Price_Per_Quintal'].median().sort_values().index.tolist()
sns.boxplot(data=df, x='Crop_Category', y='Price_Per_Quintal', order=cat_order,
            palette='husl', ax=axes[1])
axes[1].set_title('Price by Crop Category', fontsize=12, fontweight='bold')
axes[1].set_xlabel('')
axes[1].tick_params(axis='x', rotation=30)

# By Year (seaborn)
sns.boxplot(data=df, x='Year', y='Price_Per_Quintal', palette='husl', ax=axes[2])
axes[2].set_title('Price by Year', fontsize=12, fontweight='bold')
axes[2].set_xlabel('Year')

plt.suptitle('Target Variable: Price_Per_Quintal', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/00_target_distribution.png', dpi=100, bbox_inches='tight')
plt.show()
print(f"Target stats → Mean: ₹{df['Price_Per_Quintal'].mean():.0f}  |  Median: ₹{df['Price_Per_Quintal'].median():.0f}  |  Std: ₹{df['Price_Per_Quintal'].std():.0f}")
"""))

cells.append(mc("### 2.5 Missing Values"))
cells.append(cc("""\
missing = df.isnull().sum()
miss_df = pd.DataFrame({
    'Missing Count': missing,
    'Missing %':    (missing / len(df) * 100).round(2)
}).sort_values('Missing Count', ascending=False)

total_miss = missing.sum()
if total_miss == 0:
    print("✅ No missing values found in the dataset!")
else:
    print("Missing value report:")
    print(miss_df[miss_df['Missing Count'] > 0].to_string())

# Visual heatmap
fig, ax = plt.subplots(figsize=(14, 4))
sns.heatmap(df.isnull(), yticklabels=False, cbar=True, cmap='viridis', ax=ax)
ax.set_title('Missing Values Heatmap', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/01_missing_heatmap.png', dpi=100, bbox_inches='tight')
plt.show()
"""))

# ── DATA CLEANING ─────────────────────────────────────────────────────────────
cells.append(mc("## 3. Data Cleaning"))
cells.append(cc("""\
df_clean = df.copy()

# 1) Parse Date column
df_clean['Date'] = pd.to_datetime(df_clean['Date'])

# 2) Fill missing numericals with column median
num_cols = df_clean.select_dtypes(include=np.number).columns.tolist()
fixed_num = 0
for col in num_cols:
    n = df_clean[col].isnull().sum()
    if n > 0:
        df_clean[col].fillna(df_clean[col].median(), inplace=True)
        print(f"  Filled {n} missing in '{col}' with median")
        fixed_num += n

# 3) Fill missing categoricals with mode
cat_cols = df_clean.select_dtypes(include='object').columns.tolist()
fixed_cat = 0
for col in cat_cols:
    n = df_clean[col].isnull().sum()
    if n > 0:
        df_clean[col].fillna(df_clean[col].mode()[0], inplace=True)
        print(f"  Filled {n} missing in '{col}' with mode")
        fixed_cat += n

print(f"\\n{'='*50}")
print(f"  Fixed numerical nulls : {fixed_num}")
print(f"  Fixed categorical nulls: {fixed_cat}")
print(f"  Remaining nulls       : {df_clean.isnull().sum().sum()}")
print(f"{'='*50}")
"""))

cells.append(mc("### 3.1 Duplicates"))
cells.append(cc("""\
dups = df_clean.duplicated().sum()
print(f"Duplicate rows found: {dups}")
if dups > 0:
    df_clean.drop_duplicates(inplace=True)
    df_clean.reset_index(drop=True, inplace=True)
    print(f"  Removed {dups} duplicates. New shape: {df_clean.shape}")
else:
    print("✅ No duplicates found.")
"""))

cells.append(mc("### 3.2 Verify Data Types"))
cells.append(cc("""\
print("Data types after cleaning:")
print(df_clean.dtypes.to_string())
print(f"\\nFinal clean shape: {df_clean.shape[0]:,} rows × {df_clean.shape[1]} columns")
"""))

# ── OUTLIERS ──────────────────────────────────────────────────────────────────
cells.append(mc("## 4. Outlier Detection & Removal"))

cells.append(mc("### 4.1 Box Plots — Before"))
cells.append(cc("""\
key_num = ['Price_Per_Quintal','Arrival_Quantity_Tonnes','Stock_Level_Tonnes',
           'Demand_Index','Supply_Index','Rainfall_mm','Temperature_Celsius',
           'Crop_Yield_Tonnes_Per_Ha','Fertilizer_Cost_Per_Acre','Labor_Cost_Per_Acre']

fig, axes = plt.subplots(2, 5, figsize=(22, 9))
axes = axes.flatten()
for i, col in enumerate(key_num):
    Q1  = df_clean[col].quantile(0.25)
    Q3  = df_clean[col].quantile(0.75)
    IQR = Q3 - Q1
    n_out = ((df_clean[col] < Q1-1.5*IQR) | (df_clean[col] > Q3+1.5*IQR)).sum()
    bp = axes[i].boxplot(df_clean[col].dropna(), patch_artist=True,
                         boxprops=dict(facecolor='#4A90D9', alpha=0.7),
                         medianprops=dict(color='red', linewidth=2),
                         whiskerprops=dict(linewidth=1.2),
                         flierprops=dict(marker='o', markersize=2, alpha=0.4, color='gray'))
    axes[i].set_title(col.replace('_',' '), fontsize=8, fontweight='bold')
    axes[i].set_xlabel(f'Outliers: {n_out}', fontsize=8, color='crimson')

plt.suptitle('Box Plots — Before Outlier Removal', fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('plots/02_boxplots_before.png', dpi=100, bbox_inches='tight')
plt.show()
"""))

cells.append(mc("### 4.2 IQR-Based Outlier Removal"))
cells.append(cc("""\
df_no_out = df_clean.copy()
rows_before = len(df_no_out)

# Apply IQR on continuous target-related columns only
outlier_target_cols = ['Price_Per_Quintal','Arrival_Quantity_Tonnes',
                       'Stock_Level_Tonnes','Crop_Yield_Tonnes_Per_Ha','Rainfall_mm']

print(f"{'Column':<35} {'Removed':>8}   {'Bounds'}")
print('─'*65)
for col in outlier_target_cols:
    Q1, Q3 = df_no_out[col].quantile([0.25, 0.75])
    IQR    = Q3 - Q1
    lo, hi = Q1 - 1.5*IQR, Q3 + 1.5*IQR
    before = len(df_no_out)
    df_no_out = df_no_out[(df_no_out[col] >= lo) & (df_no_out[col] <= hi)]
    print(f"  {col:<33} {before - len(df_no_out):>6}    [{lo:.1f},  {hi:.1f}]")

df_no_out.reset_index(drop=True, inplace=True)
print(f"\\nRows before : {rows_before:,}")
print(f"Rows after  : {len(df_no_out):,}")
print(f"Removed     : {rows_before - len(df_no_out):,}  ({(rows_before-len(df_no_out))/rows_before*100:.1f}%)")
"""))

cells.append(mc("### 4.3 Box Plots — After"))
cells.append(cc("""\
fig, axes = plt.subplots(1, 5, figsize=(22, 4))
for i, col in enumerate(outlier_target_cols):
    axes[i].boxplot(df_no_out[col], patch_artist=True,
                    boxprops=dict(facecolor='seagreen', alpha=0.7),
                    medianprops=dict(color='red', linewidth=2))
    axes[i].set_title(col.replace('_',' '), fontsize=8, fontweight='bold')

plt.suptitle('Box Plots — After IQR Outlier Removal', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/03_boxplots_after.png', dpi=100, bbox_inches='tight')
plt.show()
"""))

# ── TREND ANALYSIS ────────────────────────────────────────────────────────────
cells.append(mc("## 5. Trend Analysis"))

cells.append(mc("### 5.1 Year-on-Year Price Trend"))
cells.append(cc("""\
fig, axes = plt.subplots(1, 2, figsize=(17, 5))

yearly = df_no_out.groupby('Year')['Price_Per_Quintal'].mean().reset_index()
axes[0].plot(yearly['Year'], yearly['Price_Per_Quintal'], marker='o', linewidth=2.5,
             color='steelblue', markersize=9)
axes[0].fill_between(yearly['Year'], yearly['Price_Per_Quintal'], alpha=0.15, color='steelblue')
for x, y in zip(yearly['Year'], yearly['Price_Per_Quintal']):
    axes[0].annotate(f'₹{y:.0f}', (x, y), textcoords="offset points", xytext=(0,9),
                     ha='center', fontsize=9, color='navy')
axes[0].set_title('Avg Crop Price by Year (Inflation Trend)', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Year'); axes[0].set_ylabel('Avg Price ₹/Quintal')
axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda v,_: f'₹{v:,.0f}'))

yr_seas = df_no_out.groupby(['Year','Season'])['Price_Per_Quintal'].mean().reset_index()
for s in yr_seas['Season'].unique():
    d = yr_seas[yr_seas['Season']==s]
    axes[1].plot(d['Year'], d['Price_Per_Quintal'], marker='s', linewidth=2, label=s)
axes[1].set_title('Price Trend by Season & Year', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Year'); axes[1].set_ylabel('Avg Price ₹/Quintal')
axes[1].legend(); axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda v,_: f'₹{v:,.0f}'))

plt.suptitle('Year-on-Year Price Trends', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/04_yearly_trend.png', dpi=100, bbox_inches='tight')
plt.show()
"""))

cells.append(mc("### 5.2 Monthly Seasonal Cycle"))
cells.append(cc("""\
fig, axes = plt.subplots(1, 2, figsize=(17, 5))
MONTHS = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']

monthly = df_no_out.groupby('Month')['Price_Per_Quintal'].mean().reset_index()
colors  = sns.color_palette('husl', 12)
axes[0].bar(MONTHS, monthly['Price_Per_Quintal'], color=colors, edgecolor='black', linewidth=0.5)
axes[0].set_title('Monthly Seasonal Price Cycle', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Month'); axes[0].set_ylabel('Avg Price ₹/Quintal')
axes[0].tick_params(axis='x', rotation=30)
axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda v,_: f'₹{v:,.0f}'))

pivot = df_no_out.groupby(['Month','Crop_Name'])['Price_Per_Quintal'].mean().unstack()
pivot.index = MONTHS
sns.heatmap(pivot, ax=axes[1], cmap='RdYlGn_r', linewidths=0.3,
            cbar_kws={'label':'₹/Quintal'}, fmt='.0f')
axes[1].set_title('Price Heatmap: Month × Crop', fontsize=12, fontweight='bold')
axes[1].tick_params(axis='x', rotation=45)

plt.suptitle('Seasonal Analysis', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/05_monthly_seasonal.png', dpi=100, bbox_inches='tight')
plt.show()
"""))

cells.append(mc("### 5.3 Crop-wise Price Trend Over Years"))
cells.append(cc("""\
crop_year = df_no_out.groupby(['Crop_Name','Year'])['Price_Per_Quintal'].mean().reset_index()
crops = sorted(df_no_out['Crop_Name'].unique())
ncols, nrows = 5, -(-len(crops)//5)

fig, axes = plt.subplots(nrows, ncols, figsize=(20, nrows*3.2))
axes = axes.flatten()
palette = sns.color_palette('tab20', len(crops))

for i, crop in enumerate(crops):
    d = crop_year[crop_year['Crop_Name']==crop]
    axes[i].plot(d['Year'], d['Price_Per_Quintal'], marker='o', linewidth=2.2, color=palette[i])
    axes[i].set_title(crop, fontsize=9, fontweight='bold')
    axes[i].set_xlabel('Year', fontsize=8)
    axes[i].set_ylabel('₹/Q', fontsize=8)
    axes[i].tick_params(labelsize=7)

for j in range(len(crops), len(axes)):
    axes[j].set_visible(False)

plt.suptitle('Year-wise Price Trend per Crop', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/06_crop_trend.png', dpi=100, bbox_inches='tight')
plt.show()
"""))

cells.append(mc("### 5.4 Disturbance Event Impact"))
cells.append(cc("""\
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# COVID impact on overall prices
covid = df_no_out[df_no_out['Year'].isin([2019,2020,2021])]
cov_monthly = covid.groupby(['Year','Month'])['Price_Per_Quintal'].mean().reset_index()
for yr in [2019,2020,2021]:
    d = cov_monthly[cov_monthly['Year']==yr]
    axes[0].plot(d['Month'], d['Price_Per_Quintal'], marker='o', linewidth=2, label=str(yr))
axes[0].axvspan(3.5, 6.5, alpha=0.15, color='red', label='COVID Lockdown')
axes[0].set_title('COVID-19 Price Disruption (2019–2021)', fontsize=11, fontweight='bold')
axes[0].set_xlabel('Month'); axes[0].set_ylabel('Avg Price ₹/Quintal')
axes[0].legend(fontsize=9)

# Ukraine war wheat shock
wheat_df = df_no_out[df_no_out['Crop_Name']=='Wheat']
wheat_yr  = wheat_df.groupby(['Year','Month'])['Price_Per_Quintal'].mean().reset_index()
wheat_yr['period'] = wheat_yr['Year'].astype(str)+'-'+wheat_yr['Month'].astype(str).str.zfill(2)
axes[1].plot(range(len(wheat_yr)), wheat_yr['Price_Per_Quintal'], linewidth=2, color='goldenrod')
war_idx = wheat_yr[(wheat_yr['Year']==2022)&(wheat_yr['Month'].between(3,6))].index
if len(war_idx):
    axes[1].axvspan(war_idx[0]-wheat_yr.index[0]-1, war_idx[-1]-wheat_yr.index[0]+1,
                    alpha=0.2, color='red', label='Russia-Ukraine War Shock')
axes[1].set_title('Wheat Price — Russia-Ukraine War Shock', fontsize=11, fontweight='bold')
axes[1].set_xlabel('Time Period Index'); axes[1].set_ylabel('Avg Price ₹/Quintal')
axes[1].legend(fontsize=9)

# Tomato crisis Andhra Pradesh
tom = df_no_out[(df_no_out['Crop_Name']=='Tomato')&(df_no_out['State']=='Andhra Pradesh')]
tom_yr = tom.groupby(['Year','Month'])['Price_Per_Quintal'].mean().reset_index()
axes[2].bar(range(len(tom_yr)), tom_yr['Price_Per_Quintal'],
            color=['crimson' if (r['Year']==2023 and 7<=r['Month']<=8) else 'steelblue'
                   for _,r in tom_yr.iterrows()])
axes[2].set_title('Tomato Price — AP Heat Crisis (2023 Jul–Aug)', fontsize=11, fontweight='bold')
axes[2].set_xlabel('Period'); axes[2].set_ylabel('Avg Price ₹/Quintal')

plt.suptitle('Injected Disturbance Events in Data', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/07_disturbance_events.png', dpi=100, bbox_inches='tight')
plt.show()
"""))

# ── UNIVARIATE ────────────────────────────────────────────────────────────────
cells.append(mc("## 6. Univariate Analysis"))

cells.append(mc("### 6.1 Numerical Features — Distributions"))
cells.append(cc("""\
num_feats = ['Price_Per_Quintal','Arrival_Quantity_Tonnes','Stock_Level_Tonnes',
             'Demand_Index','Supply_Index','Rainfall_mm','Temperature_Celsius',
             'Humidity_Percent','Crop_Yield_Tonnes_Per_Ha',
             'Fertilizer_Cost_Per_Acre','Wholesale_Price_Index','Inflation_Rate_Pct']
num_feats = [c for c in num_feats if c in df_no_out.columns]

fig, axes = plt.subplots(3, 4, figsize=(20, 13))
axes = axes.flatten()
for i, col in enumerate(num_feats):
    mean_v = df_no_out[col].mean()
    med_v  = df_no_out[col].median()
    skew_v = df_no_out[col].skew()
    axes[i].hist(df_no_out[col], bins=45, color=f'C{i}', edgecolor='white',
                 linewidth=0.3, alpha=0.85, density=True)
    df_no_out[col].plot.kde(ax=axes[i], color='black', linewidth=1.5)
    axes[i].axvline(mean_v, color='red',    ls='--', lw=1.5, label=f'Mean {mean_v:.1f}')
    axes[i].axvline(med_v,  color='orange', ls='--', lw=1.5, label=f'Med  {med_v:.1f}')
    axes[i].set_title(f'{col.replace("_"," ")}  (skew={skew_v:.2f})', fontsize=9, fontweight='bold')
    axes[i].legend(fontsize=7)
for j in range(len(num_feats), len(axes)):
    axes[j].set_visible(False)
plt.suptitle('Univariate — Numerical Feature Distributions', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/08_univariate_num.png', dpi=100, bbox_inches='tight')
plt.show()
"""))

cells.append(mc("### 6.2 Categorical Features — Count Plots"))
cells.append(cc("""\
cat_feats = ['Crop_Name','Crop_Category','Season','Region','Market_Sentiment','State']

fig, axes = plt.subplots(2, 3, figsize=(20, 10))
axes = axes.flatten()
for i, col in enumerate(cat_feats):
    vc = df_no_out[col].value_counts()
    bars = axes[i].bar(vc.index, vc.values,
                       color=sns.color_palette('husl', len(vc)), edgecolor='black', linewidth=0.4)
    axes[i].set_title(f'Distribution of {col.replace("_"," ")}', fontsize=11, fontweight='bold')
    axes[i].set_ylabel('Count')
    axes[i].tick_params(axis='x', rotation=40)
    for bar, v in zip(bars, vc.values):
        axes[i].text(bar.get_x()+bar.get_width()/2, bar.get_height()+5,
                     str(v), ha='center', fontsize=7)
plt.suptitle('Univariate — Categorical Feature Distributions', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/09_univariate_cat.png', dpi=100, bbox_inches='tight')
plt.show()
"""))

# ── BIVARIATE ─────────────────────────────────────────────────────────────────
cells.append(mc("## 7. Bivariate Analysis"))

cells.append(mc("### 7.1 Pearson Correlation with Target"))
cells.append(cc("""\
nc = df_no_out.select_dtypes(include=np.number).columns.tolist()
nc = [c for c in nc if c != 'Price_Per_Quintal']
corrs = df_no_out[nc + ['Price_Per_Quintal']].corr()['Price_Per_Quintal'].drop('Price_Per_Quintal')
corrs = corrs.sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(12, 9))
colors = ['seagreen' if v > 0 else 'tomato' for v in corrs.values]
bars = ax.barh(corrs.index, corrs.values, color=colors, edgecolor='black', linewidth=0.4)
ax.axvline(0, color='black', linewidth=1)
ax.set_title('Feature Pearson Correlation with Price_Per_Quintal', fontsize=13, fontweight='bold')
ax.set_xlabel('Correlation Coefficient')
for bar, val in zip(bars, corrs.values):
    ax.text(val + (0.004 if val>=0 else -0.004), bar.get_y()+bar.get_height()/2,
            f'{val:.3f}', va='center', ha='left' if val>=0 else 'right', fontsize=8)
plt.tight_layout()
plt.savefig('plots/10_feature_correlation.png', dpi=100, bbox_inches='tight')
plt.show()

print("Top 10 positive correlations:")
print(corrs.head(10).to_string())
print("\\nTop 10 negative correlations:")
print(corrs.tail(10).to_string())
"""))

cells.append(mc("### 7.2 Scatter Plots — Top Correlated Features vs Price"))
cells.append(cc("""\
top6 = corrs.abs().sort_values(ascending=False).head(6).index.tolist()

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()
for i, col in enumerate(top6):
    axes[i].scatter(df_no_out[col], df_no_out['Price_Per_Quintal'],
                    alpha=0.2, s=6, color=f'C{i}')
    z = np.polyfit(df_no_out[col], df_no_out['Price_Per_Quintal'], 1)
    xline = np.linspace(df_no_out[col].min(), df_no_out[col].max(), 200)
    axes[i].plot(xline, np.poly1d(z)(xline), 'r--', linewidth=2)
    axes[i].set_xlabel(col.replace('_',' '), fontsize=9)
    axes[i].set_ylabel('Price ₹/Quintal', fontsize=9)
    axes[i].set_title(f'{col.replace("_"," ")} vs Price  (r={corrs[col]:.3f})',
                      fontsize=9, fontweight='bold')
plt.suptitle('Bivariate Scatter Plots — Top Correlated Features', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/11_scatter_bivariate.png', dpi=100, bbox_inches='tight')
plt.show()
"""))

cells.append(mc("### 7.3 Box Plots — Price by Key Categories"))
cells.append(cc("""\
fig, axes = plt.subplots(1, 3, figsize=(20, 6))

# By Crop Category
cat_ord = df_no_out.groupby('Crop_Category')['Price_Per_Quintal'].median().sort_values().index
sns.boxplot(data=df_no_out, x='Crop_Category', y='Price_Per_Quintal',
            order=cat_ord, palette='husl', ax=axes[0])
axes[0].set_title('Price by Crop Category', fontsize=12, fontweight='bold')
axes[0].tick_params(axis='x', rotation=30)

# By Season
sns.boxplot(data=df_no_out, x='Season', y='Price_Per_Quintal',
            palette=['#2196F3','#4CAF50','#FF9800'], ax=axes[1])
axes[1].set_title('Price by Season', fontsize=12, fontweight='bold')

# By Region
reg_ord = df_no_out.groupby('Region')['Price_Per_Quintal'].median().sort_values().index
sns.boxplot(data=df_no_out, x='Region', y='Price_Per_Quintal',
            order=reg_ord, palette='Set2', ax=axes[2])
axes[2].set_title('Price by Region', fontsize=12, fontweight='bold')

for ax in axes:
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v,_: f'₹{v:,.0f}'))
plt.suptitle('Bivariate — Price Distribution by Categories', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/12_boxplot_categories.png', dpi=100, bbox_inches='tight')
plt.show()
"""))

# ── MULTIVARIATE ──────────────────────────────────────────────────────────────
cells.append(mc("## 8. Multivariate Analysis"))

cells.append(mc("### 8.1 Full Correlation Heatmap"))
cells.append(cc("""\
drop_for_corr = ['Year','Month','Natural_Disaster_Flag','Government_Intervention_Flag',
                 'Festival_Season_Flag','Market_Days_Per_Week']
num_df = df_no_out.select_dtypes(include=np.number).drop(
         columns=[c for c in drop_for_corr if c in df_no_out.columns])

corr_mat = num_df.corr()
mask = np.triu(np.ones_like(corr_mat, dtype=bool))

fig, ax = plt.subplots(figsize=(18, 14))
sns.heatmap(corr_mat, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
            linewidths=0.3, ax=ax, annot_kws={'size':7},
            vmin=-1, vmax=1, center=0,
            cbar_kws={'shrink':.8, 'label':'Pearson r'})
ax.set_title('Multivariate Correlation Heatmap', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/13_corr_heatmap.png', dpi=100, bbox_inches='tight')
plt.show()
"""))

cells.append(mc("### 8.2 Region × Season Pivot Heatmap"))
cells.append(cc("""\
pivot_rs = df_no_out.groupby(['Region','Season'])['Price_Per_Quintal'].mean().unstack()
fig, ax = plt.subplots(figsize=(10, 5))
sns.heatmap(pivot_rs, annot=True, fmt='.0f', cmap='YlOrRd', linewidths=0.5,
            ax=ax, cbar_kws={'label':'Avg ₹/Quintal'})
ax.set_title('Average Price: Region × Season', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/14_region_season_heatmap.png', dpi=100, bbox_inches='tight')
plt.show()
"""))

cells.append(mc("### 8.3 Pair Plot — Key Features (colored by Season)"))
cells.append(cc("""\
pair_cols = ['Price_Per_Quintal','Demand_Index','Supply_Index',
             'Rainfall_mm','Crop_Yield_Tonnes_Per_Ha','Fertilizer_Cost_Per_Acre']
sample_pp = df_no_out[pair_cols + ['Season']].sample(1500, random_state=42)

g = sns.pairplot(sample_pp, hue='Season', diag_kind='kde',
                 plot_kws={'alpha':0.35, 's':12},
                 palette={'Kharif':'#1565C0','Rabi':'#2E7D32','Zaid':'#E65100'})
g.fig.suptitle('Pair Plot — Key Features (Season-colored)', y=1.02,
               fontsize=13, fontweight='bold')
plt.savefig('plots/15_pairplot.png', dpi=100, bbox_inches='tight')
plt.show()
"""))

cells.append(mc("### 8.4 3-Variable Interaction: Demand vs Supply vs Price"))
cells.append(cc("""\
fig, ax = plt.subplots(figsize=(10, 7))
samp = df_no_out.sample(2000, random_state=7)
sc = ax.scatter(samp['Demand_Index'], samp['Supply_Index'],
                c=samp['Price_Per_Quintal'], cmap='RdYlGn_r',
                alpha=0.6, s=18, edgecolors='none')
plt.colorbar(sc, ax=ax, label='Price ₹/Quintal')
ax.set_xlabel('Demand Index', fontsize=12)
ax.set_ylabel('Supply Index', fontsize=12)
ax.set_title('Demand vs Supply vs Price (color-coded)', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/16_3var_interaction.png', dpi=100, bbox_inches='tight')
plt.show()
"""))

# ── FEATURE ENGINEERING ───────────────────────────────────────────────────────
cells.append(mc("## 9. Feature Engineering & Preprocessing"))

cells.append(cc("""\
df_model = df_no_out.copy()

# Drop low-value columns
drop_cols = ['Date','Market_Name','Previous_Month_Price','Price_Change_Pct']
df_model.drop(columns=[c for c in drop_cols if c in df_model.columns], inplace=True)

# Label-encode categorical columns
le_dict = {}
for col in df_model.select_dtypes(include='object').columns:
    le = LabelEncoder()
    df_model[col] = le.fit_transform(df_model[col].astype(str))
    le_dict[col]  = le

print(f"Encoded columns: {list(le_dict.keys())}")
print(f"Model-ready shape: {df_model.shape}")
df_model.head(3)
"""))

cells.append(mc("### 9.1 Feature Importance (Extra Trees — Quick)"))
cells.append(cc("""\
X_all = df_model.drop('Price_Per_Quintal', axis=1)
y_all = df_model['Price_Per_Quintal']

et_fi = ExtraTreesRegressor(n_estimators=120, random_state=42, n_jobs=-1)
et_fi.fit(X_all, y_all)
fi = pd.Series(et_fi.feature_importances_, index=X_all.columns).sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(12, 7))
fi.head(20).plot(kind='bar', ax=ax,
                 color=sns.color_palette('husl', 20), edgecolor='black', linewidth=0.4)
ax.set_title('Feature Importance — Extra Trees (Top 20)', fontsize=13, fontweight='bold')
ax.set_ylabel('Importance Score')
ax.tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig('plots/17_feature_importance.png', dpi=100, bbox_inches='tight')
plt.show()

print("Top 15 features:")
print(fi.head(15).to_string())
"""))

cells.append(mc("### 9.2 Train-Test Split & Scaling"))
cells.append(cc("""\
X = df_model.drop('Price_Per_Quintal', axis=1)
y = df_model['Price_Per_Quintal']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42)

scaler = RobustScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

print(f"Training   : {X_train.shape[0]:,} samples")
print(f"Test       : {X_test.shape[0]:,} samples")
print(f"Features   : {X_train.shape[1]}")
print(f"Price range: ₹{y_train.min():.0f}  –  ₹{y_train.max():.0f}/Quintal")
"""))

# ── MODEL TRAINING ────────────────────────────────────────────────────────────
cells.append(mc("## 10. Model Training"))

cells.append(cc("""\
def evaluate(model, Xtr, Xte, ytr, yte, name):
    model.fit(Xtr, ytr)
    yp   = model.predict(Xte)
    mae  = mean_absolute_error(yte, yp)
    rmse = np.sqrt(mean_squared_error(yte, yp))
    r2   = r2_score(yte, yp)
    cv   = cross_val_score(model, Xtr, ytr, cv=5, scoring='r2', n_jobs=-1)
    print(f"  ✅ {name:<28}  R²={r2:.4f}  RMSE=₹{rmse:,.1f}  MAE=₹{mae:,.1f}  CV_R²={cv.mean():.4f}±{cv.std():.4f}")
    return dict(Model=name, MAE=round(mae,2), RMSE=round(rmse,2),
                R2=round(r2,4), CV_R2=round(cv.mean(),4), CV_Std=round(cv.std(),4),
                Preds=yp, Obj=model)

results = []
print("Training models…\\n")
"""))

cells.append(mc("### 10.1 Linear Models (use scaled data)"))
cells.append(cc("""\
results.append(evaluate(LinearRegression(),         X_train_s, X_test_s, y_train, y_test, 'Linear Regression'))
results.append(evaluate(Ridge(alpha=10),             X_train_s, X_test_s, y_train, y_test, 'Ridge Regression'))
results.append(evaluate(Lasso(alpha=0.5, max_iter=8000), X_train_s, X_test_s, y_train, y_test, 'Lasso Regression'))
"""))

cells.append(mc("### 10.2 Tree-Based Models (use raw data)"))
cells.append(cc("""\
results.append(evaluate(DecisionTreeRegressor(max_depth=12, min_samples_leaf=5, random_state=42),
                         X_train, X_test, y_train, y_test, 'Decision Tree'))
results.append(evaluate(RandomForestRegressor(n_estimators=250, max_depth=15, random_state=42, n_jobs=-1),
                         X_train, X_test, y_train, y_test, 'Random Forest'))
results.append(evaluate(ExtraTreesRegressor(n_estimators=250, max_depth=15, random_state=42, n_jobs=-1),
                         X_train, X_test, y_train, y_test, 'Extra Trees'))
"""))

cells.append(mc("### 10.3 Boosting Models"))
cells.append(cc("""\
results.append(evaluate(GradientBoostingRegressor(n_estimators=250, learning_rate=0.08,
                          max_depth=5, subsample=0.8, random_state=42),
                         X_train, X_test, y_train, y_test, 'Gradient Boosting'))
results.append(evaluate(XGBRegressor(n_estimators=300, learning_rate=0.07, max_depth=6,
                          subsample=0.8, colsample_bytree=0.8,
                          random_state=42, n_jobs=-1, verbosity=0),
                         X_train, X_test, y_train, y_test, 'XGBoost'))
results.append(evaluate(LGBMRegressor(n_estimators=300, learning_rate=0.07, max_depth=6,
                          num_leaves=50, subsample=0.8,
                          random_state=42, n_jobs=-1, verbose=-1),
                         X_train, X_test, y_train, y_test, 'LightGBM'))
"""))

# ── RESULTS ───────────────────────────────────────────────────────────────────
cells.append(mc("## 11. Results Evaluation & Comparison"))

cells.append(cc("""\
res_df = pd.DataFrame([{k:v for k,v in r.items() if k not in ('Preds','Obj')}
                        for r in results])
res_df = res_df.sort_values('R2', ascending=False).reset_index(drop=True)
print("\\n" + "="*70)
print(f"{'MODEL PERFORMANCE COMPARISON (sorted by R²)':^70}")
print("="*70)
display(res_df.style
        .background_gradient(cmap='RdYlGn',   subset=['R2','CV_R2'])
        .background_gradient(cmap='RdYlGn_r', subset=['MAE','RMSE'])
        .format({'MAE':'₹{:.2f}','RMSE':'₹{:.2f}','R2':'{:.4f}','CV_R2':'{:.4f}','CV_Std':'{:.4f}'}))
"""))

cells.append(mc("### 11.1 Performance Bar Charts"))
cells.append(cc("""\
fig, axes = plt.subplots(2, 2, figsize=(18, 12))
metrics = [('R2','R² Score (Higher = Better)','YlGn',False),
           ('RMSE','RMSE — ₹/Quintal (Lower = Better)','YlOrRd_r',True),
           ('MAE','MAE — ₹/Quintal (Lower = Better)','YlOrRd_r',True),
           ('CV_R2','Cross-Val R² (Higher = Better)','BuGn',False)]

for ax, (m, title, cmap, asc) in zip(axes.flatten(), metrics):
    d = res_df.sort_values(m, ascending=asc)
    clrs = plt.cm.get_cmap(cmap)(np.linspace(0.25, 0.85, len(d)))
    bars = ax.barh(d['Model'], d[m], color=clrs, edgecolor='black', linewidth=0.5)
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_xlabel(m)
    for bar, val in zip(bars, d[m]):
        ax.text(bar.get_width()+bar.get_width()*0.01, bar.get_y()+bar.get_height()/2,
                f'{val:.4f}', va='center', fontsize=9)

plt.suptitle('Model Performance Comparison', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/18_model_comparison.png', dpi=100, bbox_inches='tight')
plt.show()
"""))

cells.append(mc("### 11.2 Actual vs Predicted — Top 3 Models"))
cells.append(cc("""\
top3_names = res_df.head(3)['Model'].tolist()
top3 = sorted([r for r in results if r['Model'] in top3_names], key=lambda x: x['R2'], reverse=True)

fig, axes = plt.subplots(1, 3, figsize=(20, 6))
for ax, res in zip(axes, top3):
    mn = min(y_test.min(), res['Preds'].min())
    mx = max(y_test.max(), res['Preds'].max())
    ax.scatter(y_test, res['Preds'], alpha=0.3, s=8, color='steelblue')
    ax.plot([mn,mx],[mn,mx],'r--', lw=2, label='Perfect')
    ax.set_xlabel('Actual Price ₹/Quintal', fontsize=10)
    ax.set_ylabel('Predicted Price ₹/Quintal', fontsize=10)
    ax.set_title(f"{res['Model']}\\nR²={res['R2']:.4f}  RMSE=₹{res['RMSE']:.0f}",
                 fontsize=10, fontweight='bold')
    ax.legend(fontsize=9)
plt.suptitle('Actual vs Predicted — Top 3 Models', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/19_actual_vs_predicted.png', dpi=100, bbox_inches='tight')
plt.show()
"""))

cells.append(mc("### 11.3 Residual Analysis — Best Model"))
cells.append(cc("""\
best_r = [r for r in results if r['Model'] == res_df.iloc[0]['Model']][0]
resid  = y_test.values - best_r['Preds']

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
axes[0].scatter(best_r['Preds'], resid, alpha=0.3, s=7, color='purple')
axes[0].axhline(0, color='red', lw=2, ls='--')
axes[0].set_xlabel('Predicted'); axes[0].set_ylabel('Residuals')
axes[0].set_title(f'Residual Plot — {best_r["Model"]}', fontsize=11, fontweight='bold')

axes[1].hist(resid, bins=50, color='purple', edgecolor='white', linewidth=0.3, alpha=0.85)
axes[1].axvline(0, color='red', lw=2, ls='--')
axes[1].set_title('Residual Distribution', fontsize=11, fontweight='bold')
axes[1].set_xlabel('Residual')

stats.probplot(resid, dist='norm', plot=axes[2])
axes[2].set_title('Q-Q Plot of Residuals', fontsize=11, fontweight='bold')

plt.suptitle(f'Residual Analysis — {best_r["Model"]}', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/20_residuals.png', dpi=100, bbox_inches='tight')
plt.show()

print(f"Residual stats → Mean={resid.mean():.2f}  Std={resid.std():.2f}  Skew={pd.Series(resid).skew():.3f}")
"""))

# ── BEST MODEL SAVING ─────────────────────────────────────────────────────────
cells.append(mc("## 12. Best Model Saving"))
cells.append(cc("""\
best_name   = res_df.iloc[0]['Model']
best_obj    = [r['Obj'] for r in results if r['Model']==best_name][0]
best_stats  = res_df.iloc[0].to_dict()

MODEL_FILE   = f"models/best_model_{best_name.replace(' ','_')}.pkl"
SCALER_FILE  = "models/robust_scaler.pkl"
ENCODER_FILE = "models/label_encoders.pkl"
FEATURES_FILE= "models/feature_columns.pkl"
ALL_MODELS   = "models/all_models.pkl"

with open(MODEL_FILE,   'wb') as f: pickle.dump(best_obj,  f)
with open(SCALER_FILE,  'wb') as f: pickle.dump(scaler,    f)
with open(ENCODER_FILE, 'wb') as f: pickle.dump(le_dict,   f)
with open(FEATURES_FILE,'wb') as f: pickle.dump(list(X.columns), f)
with open(ALL_MODELS,   'wb') as f: pickle.dump({r['Model']:r['Obj'] for r in results}, f)

res_df.to_csv('models/results_comparison.csv', index=False)

print(f"✅ Best Model  : {best_name}")
print(f"   R²          : {best_stats['R2']}")
print(f"   RMSE        : ₹{best_stats['RMSE']:,.2f}/Quintal")
print(f"   MAE         : ₹{best_stats['MAE']:,.2f}/Quintal")
print(f"   CV R²       : {best_stats['CV_R2']}")
print()
print(f"✅ Saved → {MODEL_FILE}")
print(f"✅ Saved → {SCALER_FILE}")
print(f"✅ Saved → {ENCODER_FILE}")
print(f"✅ Saved → {FEATURES_FILE}")
print(f"✅ Saved → {ALL_MODELS}")
print(f"✅ Saved → models/results_comparison.csv")
"""))

# ── PREDICTIONS ───────────────────────────────────────────────────────────────
cells.append(mc("## 13. Predictions Using Pickle File"))

cells.append(cc("""\
# ── Reload everything from disk ──────────────────────────────────────────────
with open(MODEL_FILE,    'rb') as f: loaded_model    = pickle.load(f)
with open(ENCODER_FILE,  'rb') as f: loaded_encoders = pickle.load(f)
with open(FEATURES_FILE, 'rb') as f: feature_cols    = pickle.load(f)

print(f"✅ Loaded model    : {loaded_model.__class__.__name__}")
print(f"✅ Loaded encoders : {list(loaded_encoders.keys())}")
print(f"✅ Feature count   : {len(feature_cols)}")
"""))

cells.append(cc("""\
def predict_crop_price(input_dict: dict) -> float:
    \"\"\"Predict crop price from a raw input dictionary.\"\"\"
    inp = pd.DataFrame([input_dict])
    for col, le in loaded_encoders.items():
        if col in inp.columns:
            val = str(inp[col].iloc[0])
            inp[col] = le.transform([val if val in le.classes_ else le.classes_[0]])
    for col in feature_cols:
        if col not in inp.columns:
            inp[col] = 0
    inp = inp[feature_cols]
    return round(float(loaded_model.predict(inp)[0]), 2)

print("predict_crop_price() ready ✓")
"""))

cells.append(mc("### 13.1 Custom Sample Predictions"))
cells.append(cc("""\
scenarios = [
    dict(label="Rice — Punjab (Kharif harvest, normal)",
         data=dict(Year=2024, Month=10, Season='Kharif', Crop_Name='Rice',
                   Crop_Category='Cereals', Crop_Season='Kharif',
                   State='Punjab', Region='North',
                   MSP_Price_Per_Quintal=2300, Arrival_Quantity_Tonnes=4200,
                   Stock_Level_Tonnes=6000, Demand_Index=72, Supply_Index=58,
                   Export_Quantity_Tonnes=1200, Import_Quantity_Tonnes=50,
                   Rainfall_mm=175, Temperature_Celsius=27, Humidity_Percent=72,
                   Soil_Moisture_Index=58, Crop_Yield_Tonnes_Per_Ha=3.8,
                   Area_Under_Cultivation_Ha=45000, Irrigation_Coverage_Pct=85,
                   Fertilizer_Cost_Per_Acre=4200, Labor_Cost_Per_Acre=10000,
                   Fuel_Price_Per_Liter=105, Transportation_Cost=580,
                   Wholesale_Price_Index=118, Consumer_Price_Index=120,
                   Inflation_Rate_Pct=5.2, Pest_Disease_Index=12,
                   Natural_Disaster_Flag=0, Government_Intervention_Flag=0,
                   Festival_Season_Flag=1, Market_Days_Per_Week=6,
                   Market_Sentiment='Bullish')),
    dict(label="Wheat — Haryana (Rabi, bumper harvest)",
         data=dict(Year=2024, Month=4, Season='Rabi', Crop_Name='Wheat',
                   Crop_Category='Cereals', Crop_Season='Rabi',
                   State='Haryana', Region='North',
                   MSP_Price_Per_Quintal=2275, Arrival_Quantity_Tonnes=5800,
                   Stock_Level_Tonnes=9000, Demand_Index=60, Supply_Index=80,
                   Export_Quantity_Tonnes=2000, Import_Quantity_Tonnes=10,
                   Rainfall_mm=12, Temperature_Celsius=31, Humidity_Percent=38,
                   Soil_Moisture_Index=18, Crop_Yield_Tonnes_Per_Ha=4.5,
                   Area_Under_Cultivation_Ha=65000, Irrigation_Coverage_Pct=92,
                   Fertilizer_Cost_Per_Acre=3900, Labor_Cost_Per_Acre=9500,
                   Fuel_Price_Per_Liter=104, Transportation_Cost=610,
                   Wholesale_Price_Index=115, Consumer_Price_Index=117,
                   Inflation_Rate_Pct=4.7, Pest_Disease_Index=4,
                   Natural_Disaster_Flag=0, Government_Intervention_Flag=0,
                   Festival_Season_Flag=0, Market_Days_Per_Week=6,
                   Market_Sentiment='Neutral')),
    dict(label="Tomato — Andhra Pradesh (CRISIS: heat + disaster)",
         data=dict(Year=2023, Month=7, Season='Kharif', Crop_Name='Tomato',
                   Crop_Category='Vegetables', Crop_Season='Rabi',
                   State='Andhra Pradesh', Region='South',
                   MSP_Price_Per_Quintal=1800, Arrival_Quantity_Tonnes=700,
                   Stock_Level_Tonnes=350, Demand_Index=92, Supply_Index=22,
                   Export_Quantity_Tonnes=30, Import_Quantity_Tonnes=5,
                   Rainfall_mm=4, Temperature_Celsius=43, Humidity_Percent=32,
                   Soil_Moisture_Index=6, Crop_Yield_Tonnes_Per_Ha=0.9,
                   Area_Under_Cultivation_Ha=7500, Irrigation_Coverage_Pct=38,
                   Fertilizer_Cost_Per_Acre=5000, Labor_Cost_Per_Acre=11500,
                   Fuel_Price_Per_Liter=109, Transportation_Cost=980,
                   Wholesale_Price_Index=128, Consumer_Price_Index=134,
                   Inflation_Rate_Pct=7.5, Pest_Disease_Index=62,
                   Natural_Disaster_Flag=1, Government_Intervention_Flag=1,
                   Festival_Season_Flag=0, Market_Days_Per_Week=5,
                   Market_Sentiment='Bullish')),
    dict(label="Mustard — Rajasthan (bumper harvest 2024)",
         data=dict(Year=2024, Month=2, Season='Rabi', Crop_Name='Mustard',
                   Crop_Category='Oilseeds', Crop_Season='Rabi',
                   State='Rajasthan', Region='North',
                   MSP_Price_Per_Quintal=5450, Arrival_Quantity_Tonnes=6200,
                   Stock_Level_Tonnes=10000, Demand_Index=55, Supply_Index=88,
                   Export_Quantity_Tonnes=900, Import_Quantity_Tonnes=30,
                   Rainfall_mm=10, Temperature_Celsius=20, Humidity_Percent=42,
                   Soil_Moisture_Index=22, Crop_Yield_Tonnes_Per_Ha=3.2,
                   Area_Under_Cultivation_Ha=55000, Irrigation_Coverage_Pct=60,
                   Fertilizer_Cost_Per_Acre=3800, Labor_Cost_Per_Acre=8500,
                   Fuel_Price_Per_Liter=103, Transportation_Cost=520,
                   Wholesale_Price_Index=112, Consumer_Price_Index=116,
                   Inflation_Rate_Pct=4.3, Pest_Disease_Index=6,
                   Natural_Disaster_Flag=0, Government_Intervention_Flag=0,
                   Festival_Season_Flag=0, Market_Days_Per_Week=6,
                   Market_Sentiment='Bearish')),
]

print("="*65)
print(f"{'SCENARIO PREDICTIONS':^65}")
print("="*65)
for s in scenarios:
    p = predict_crop_price(s['data'])
    msp = s['data']['MSP_Price_Per_Quintal']
    print(f"\\n  Scenario : {s['label']}")
    print(f"  MSP Floor: ₹{msp:,}/Quintal")
    print(f"  PREDICTED: ₹{p:,}/Quintal")
    print(f"  vs MSP   : {'▲' if p>msp else '▼'} {abs(p-msp)/msp*100:.1f}% {'above' if p>msp else 'below'}")
"""))

cells.append(mc("### 13.2 Batch Predictions on 15 Actual Test Samples"))
cells.append(cc("""\
samp15 = X_test.sample(15, random_state=77)
actual15 = y_test.loc[samp15.index].values
pred15   = loaded_model.predict(samp15)

batch_df = pd.DataFrame({
    'Actual ₹/Q':    actual15.round(0),
    'Predicted ₹/Q': pred15.round(0),
    'Error ₹':       (pred15 - actual15).round(0),
    'Error %':       ((pred15 - actual15) / actual15 * 100).round(2)
})

print("Batch Prediction Results (15 Test Samples):")
display(batch_df.style
        .applymap(lambda v: 'color:green' if isinstance(v, float) and v < 0 else
                             'color:red'   if isinstance(v, float) and v > 0 else '',
                  subset=['Error ₹','Error %'])
        .format({'Actual ₹/Q': '₹{:.0f}', 'Predicted ₹/Q': '₹{:.0f}',
                 'Error ₹': '₹{:.0f}', 'Error %': '{:.2f}%'}))
print(f"\\nMAE on these 15 samples : ₹{np.abs(batch_df['Error ₹']).mean():.2f}")
print(f"MAPE                    : {batch_df['Error %'].abs().mean():.2f}%")
"""))

cells.append(mc("### 13.3 Final Project Summary"))
cells.append(cc("""\
print("="*68)
print(f"{'FINAL PROJECT SUMMARY':^68}")
print("="*68)
print(f"  Dataset   : {len(df_no_out):,} records  |  {X.shape[1]} features  |  2018–2024")
print(f"  Crops     : {df_no_out['Crop_Name'].nunique()}  |  States: {df_no_out['State'].nunique()}  |  Regions: {df_no_out['Region'].nunique()}")
print(f"  Models    : {len(results)} trained")
print("─"*68)
print(f"{'Model':<28}  {'R²':>8}  {'RMSE ₹':>10}  {'MAE ₹':>10}  {'CV R²':>8}")
print("─"*68)
for _, row in res_df.iterrows():
    marker = '  ★ BEST' if row['Model'] == best_name else ''
    print(f"  {row['Model']:<26}  {row['R2']:>8.4f}  {row['RMSE']:>10,.2f}  {row['MAE']:>10,.2f}  {row['CV_R2']:>8.4f}{marker}")
print("─"*68)
print(f"  Best Model : {best_name}")
print(f"  Best R²    : {res_df.iloc[0]['R2']}")
print(f"  Best RMSE  : ₹{res_df.iloc[0]['RMSE']:,.2f}/Quintal")
print(f"  Saved to   : {MODEL_FILE}")
print(f"  Plots      : plots/  ({len(os.listdir('plots'))} files)")
print("="*68)
"""))

# ── WRITE NOTEBOOK ────────────────────────────────────────────────────────────
nb.cells = cells
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.10.0"}
}

NOTEBOOK_PATH = (r"c:\Users\Raj singh senger\Downloads\Extra 2 projects"
                 r"\Agriculture Crop Price Prediction Using market Demand, Supply Trends, and Seasonal Data"
                 r"\agriculture_crop_price_prediction.ipynb")

with open(NOTEBOOK_PATH, 'w', encoding='utf-8') as f:
    nbformat.write(nb, f)

print(f"Notebook written -> {NOTEBOOK_PATH}")
print(f"   Cells: {len(nb.cells)}")
