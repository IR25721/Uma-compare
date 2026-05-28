import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor

# 1. データの準備
df = pd.read_csv('../data/uma_full_data_with_aptitude.csv')

body_metrics = ["Bust", "Waist", "Hip", "Height"]
aptitudes = ["Short", "Mile", "Middle", "Long", "Turf", "Dirt"]
df_clean = df.dropna(subset=body_metrics + aptitudes + ["Mean-Weight"]).copy()

aptitude_map = {"S": 8, "A": 7, "B": 6, "C": 5, "D": 4, "E": 3, "F": 2, "G": 1}
for apt in aptitudes:
    df_clean[apt] = df_clean[apt].map(aptitude_map)

engineered_features = ["Hip", "Height"] + aptitudes
X = df_clean[engineered_features].values
y = df_clean['Mean-Weight'].values

# 2. モデルの学習 (Tuned Random Forest)
model = RandomForestRegressor(
    max_depth=7, max_features=1.0, min_samples_leaf=2,
    min_samples_split=10, n_estimators=100, random_state=42
)
model.fit(X, y)

# 3. アーモンドアイの予測
# 画像より:
# 短距離: G (1), マイル: A (7), 中距離: A (7), 長距離: F (2)
# 芝: A (7), ダート: G (1)
# 身長: 163.0, ヒップ: 81.0 (データより)

almond_eye_features = np.array([[
    81.0,  # Hip
    163.0, # Height
    1,     # Short (G)
    7,     # Mile (A)
    7,     # Middle (A)
    2,     # Long (F)
    7,     # Turf (A)
    1      # Dirt (G)
]])

prediction = model.predict(almond_eye_features)[0]

print(f"アーモンドアイの予測体重: {prediction:.2f} kg")
print(f"実際の平均体重: 477.0 kg")
print(f"誤差: {prediction - 477.0:.2f} kg")
