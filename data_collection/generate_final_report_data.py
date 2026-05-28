import pandas as pd
import numpy as np
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

df = pd.read_csv('../data/uma_full_data_with_aptitude.csv')

body_metrics = ["Bust", "Waist", "Hip", "Height"]
aptitudes = ["Short", "Mile", "Middle", "Long", "Turf", "Dirt"]
df_clean = df.dropna(subset=body_metrics + aptitudes + ["Mean-Weight"]).copy()

aptitude_map = {"S": 8, "A": 7, "B": 6, "C": 5, "D": 4, "E": 3, "F": 2, "G": 1}
for apt in aptitudes:
    df_clean[apt] = df_clean[apt].map(aptitude_map)

# 特徴量の定義
all_features = body_metrics + aptitudes
engineered_features = ["Hip", "Height"] + aptitudes # BustとWaistを削除

X_all = df_clean[all_features].values
X_eng = df_clean[engineered_features].values
y = df_clean['Mean-Weight'].values

# K-Foldの設定
kf = KFold(n_splits=5, shuffle=True, random_state=42)

# 評価関数
def evaluate_model(model, X, y, name):
    pred = cross_val_predict(model, X, y, cv=kf, n_jobs=-1)
    r2 = r2_score(y, pred)
    mae = mean_absolute_error(y, pred)
    rmse = np.sqrt(mean_squared_error(y, pred))
    
    print(f"--- {name} ---")
    print(f"R2: {r2:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")

print("Generating final report metrics with cross_val_predict...")
# 1. 全特徴量を入れた重回帰分析
model1 = LinearRegression()
evaluate_model(model1, X_all, y, "1. Linear Regression (All Features)")

# 2. 全特徴量を入れたランダムフォレスト
model2 = RandomForestRegressor(random_state=42)
evaluate_model(model2, X_all, y, "2. Random Forest (All Features)")

# 3. 特徴量エンジニアリング後の重回帰分析 (Bust, Waist除外)
model3 = LinearRegression()
evaluate_model(model3, X_eng, y, "3. Linear Regression (Engineered Features)")

# 4. 特徴量エンジニアリング後のランダムフォレスト (Bust, Waist除外)
model4 = RandomForestRegressor(random_state=42)
evaluate_model(model4, X_eng, y, "4. Random Forest (Engineered Features)")

# 5. チューニングをしたランダムフォレスト
model5 = RandomForestRegressor(
    max_depth=7, max_features=1.0, min_samples_leaf=2,
    min_samples_split=10, n_estimators=100, random_state=42
)
evaluate_model(model5, X_eng, y, "5. Tuned Random Forest (Engineered Features)")
