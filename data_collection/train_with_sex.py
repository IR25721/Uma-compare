import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# 1. データの読み込み
df_main = pd.read_csv('../data/uma_full_data_with_aptitude.csv')

# ユーザーが手入力した牝馬リスト（ヘッダーなし）
df_sex = pd.read_csv('../data/uma_sex_data.csv', header=None, names=['Name', 'Sex'])
# 余分な空白の削除
df_sex['Name'] = df_sex['Name'].str.strip()
# ウォッカの表記ゆれ対応 (データセット側は「ウオッカ」)
df_sex['Name'] = df_sex['Name'].replace('ウォッカ', 'ウオッカ')

# 結合
df = pd.merge(df_main, df_sex, on='Name', how='left')

body_metrics = ["Bust", "Waist", "Hip", "Height"]
aptitudes = ["Short", "Mile", "Middle", "Long", "Turf", "Dirt"]
df_clean = df.dropna(subset=body_metrics + aptitudes + ["Mean-Weight"]).copy()

# 手入力リストにあるものは Female (0)、それ以外はすべて Male (1) とする
df_clean['IsMale'] = df_clean['Sex'].apply(lambda x: 0 if pd.notnull(x) and 'Female' in str(x) else 1)

# 適性の数値化
aptitude_map = {"S": 8, "A": 7, "B": 6, "C": 5, "D": 4, "E": 3, "F": 2, "G": 1}
for apt in aptitudes:
    df_clean[apt] = df_clean[apt].map(aptitude_map)

# 特徴量の定義
engineered_features = ["Hip", "Height"] + aptitudes
features_with_sex = engineered_features + ["IsMale"]

X_engineered = df_clean[engineered_features].values
X_with_sex = df_clean[features_with_sex].values
y = df_clean['Mean-Weight'].values

print(f"データ件数: {len(df_clean)}件 (うち牝馬: {len(df_clean[df_clean['IsMale'] == 0])}件, 牡馬: {len(df_clean[df_clean['IsMale'] == 1])}件)")

# 評価関数
cv = KFold(n_splits=5, shuffle=True, random_state=42)

def evaluate_model(model, X, y, name):
    preds = cross_val_predict(model, X, y, cv=cv)
    r2 = r2_score(y, preds)
    mae = mean_absolute_error(y, preds)
    rmse = np.sqrt(mean_squared_error(y, preds))
    print(f"--- {name} ---")
    print(f"R2 (一括): {r2:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    return r2, mae, rmse

# モデルの定義
lr = LinearRegression()
rf = RandomForestRegressor(random_state=42)
rf_tuned = RandomForestRegressor(max_depth=7, max_features=1.0, min_samples_leaf=2, min_samples_split=10, n_estimators=100, random_state=42)

# 評価
evaluate_model(rf_tuned, X_engineered, y, "Random Forest Tuned (性別なしベースライン)")
evaluate_model(lr, X_with_sex, y, "Linear Regression (手入力・性別あり)")
evaluate_model(rf, X_with_sex, y, "Random Forest (手入力・性別あり)")
evaluate_model(rf_tuned, X_with_sex, y, "Random Forest Tuned (手入力・性別あり)")

# Feature Importance
rf_tuned.fit(X_with_sex, y)
importance = rf_tuned.feature_importances_
print("\n--- Feature Importance (Tuned RF) ---")
for f, imp in zip(features_with_sex, importance):
    print(f"{f}: {imp:.4f}")
