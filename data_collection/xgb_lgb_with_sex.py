import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

# 1. データの読み込み
df_main = pd.read_csv('../data/uma_full_data_with_aptitude.csv')
df_sex = pd.read_csv('../data/uma_sex_data.csv', header=None, names=['Name', 'Sex'])
df_sex['Name'] = df_sex['Name'].str.strip()
df_sex['Name'] = df_sex['Name'].replace('ウォッカ', 'ウオッカ')

df = pd.merge(df_main, df_sex, on='Name', how='left')

body_metrics = ["Bust", "Waist", "Hip", "Height"]
aptitudes = ["Short", "Mile", "Middle", "Long", "Turf", "Dirt"]
df_clean = df.dropna(subset=body_metrics + aptitudes + ["Mean-Weight"]).copy()

df_clean['IsMale'] = df_clean['Sex'].apply(lambda x: 0 if pd.notnull(x) and 'Female' in str(x) else 1)
aptitude_map = {"S": 8, "A": 7, "B": 6, "C": 5, "D": 4, "E": 3, "F": 2, "G": 1}
for apt in aptitudes:
    df_clean[apt] = df_clean[apt].map(aptitude_map)

features_with_sex = ["Hip", "Height"] + aptitudes + ["IsMale"]
X = df_clean[features_with_sex].values
y = df_clean['Mean-Weight'].values

cv = KFold(n_splits=5, shuffle=True, random_state=42)

def evaluate_model(model, X, y, name):
    preds = cross_val_predict(model, X, y, cv=cv)
    r2 = r2_score(y, preds)
    mae = mean_absolute_error(y, preds)
    print(f"--- {name} ---")
    print(f"R2 (一括): {r2:.4f}")
    print(f"MAE: {mae:.4f}")
    return r2, mae

print("【性別データ追加後の他モデル比較】")

# 1. チューニング済みランダムフォレスト (比較基準)
rf_tuned = RandomForestRegressor(max_depth=7, max_features=1.0, min_samples_leaf=2, min_samples_split=10, n_estimators=100, random_state=42)
evaluate_model(rf_tuned, X, y, "Random Forest Tuned")

# 2. XGBoost (小規模データ向けのパラメータ設定例)
xgb = XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42)
evaluate_model(xgb, X, y, "XGBoost (Tuned)")

# 3. LightGBM (小規模データ向けのパラメータ設定例)
lgb = LGBMRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, num_leaves=7, subsample=0.8, random_state=42, verbose=-1)
evaluate_model(lgb, X, y, "LightGBM (Tuned)")
