import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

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

y = df_clean['Mean-Weight'].values
cv = KFold(n_splits=5, shuffle=True, random_state=42)

def evaluate_model(model, X, y, name):
    preds = cross_val_predict(model, X, y, cv=cv)
    r2 = r2_score(y, preds)
    mae = mean_absolute_error(y, preds)
    rmse = np.sqrt(mean_squared_error(y, preds))
    print(f"| {name} | {r2:.4f} | {mae:.2f} | {rmse:.2f} |")
    return r2, mae, rmse

# 特徴量の定義
# 1. 全特徴量 (ベースライン)
features_all = body_metrics + aptitudes + ["IsMale"]
X_all = df_clean[features_all].values

# 2. 厳選特徴量 (エンジニアリング後)
features_selected = ["Hip", "Height"] + aptitudes + ["IsMale"]
X_sel = df_clean[features_selected].values

lr = LinearRegression()
rf = RandomForestRegressor(random_state=42)
rf_tuned = RandomForestRegressor(max_depth=7, max_features=1.0, min_samples_leaf=2, min_samples_split=10, n_estimators=100, random_state=42)

print("| フェーズ | モデル | 特徴量 | $R^2$ (一括) | MAE (kg) | RMSE (kg) |")
print("| :--- | :--- | :--- | :--- | :--- | :--- |")
print("| **初期ベースライン** | 重回帰分析 (Linear Regression) | 全特徴量＋性別 | ", end="")
evaluate_model(lr, X_all, y, "")
print("| | ランダムフォレスト (Random Forest) | 全特徴量＋性別 | ", end="")
evaluate_model(rf, X_all, y, "")

print("| **特徴量エンジニアリング後** | 重回帰分析 (Linear Regression) | 厳選した特徴量＋性別 | ", end="")
evaluate_model(lr, X_sel, y, "")
print("| | ランダムフォレスト (Random Forest) | 厳選した特徴量＋性別 | ", end="")
evaluate_model(rf, X_sel, y, "")

print("| **チューニング後** | **ランダムフォレスト (Tuned)** | 厳選した特徴量＋性別 | ", end="")
evaluate_model(rf_tuned, X_sel, y, "")
