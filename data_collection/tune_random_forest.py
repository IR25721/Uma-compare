import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.abspath(os.path.join(current_dir, ".."))
    
    # 1. データの読み込みと前処理
    df_main = pd.read_csv(os.path.join(base_dir, "data", "uma_full_data_with_aptitude.csv"))
    df_sex = pd.read_csv(os.path.join(base_dir, "data", "uma_sex_data.csv"), header=None, names=['Name', 'Sex'])
    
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
        
    y = df_clean["Mean-Weight"]
    
    # ベスト特徴量: Hip, Height, 適性, IsMale (Bust, Waistは削除)
    best_features = ["Hip", "Height"] + aptitudes + ["IsMale"]
    X = df_clean[best_features].values
    
    # 2. 新たな最適パラメータを用いたランダムフォレスト
    print("Evaluating Fine-Tuned Random Forest Model...")
    best_rf = RandomForestRegressor(
        max_depth=5, 
        max_features=0.8, 
        min_samples_leaf=2, 
        min_samples_split=10, 
        n_estimators=100, 
        random_state=42
    )
    
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    # 3. 予測と評価
    y_pred_cv = cross_val_predict(best_rf, X, y, cv=kf)
    final_cv_r2 = r2_score(y, y_pred_cv)
    
    print(f"\nFinal Validated CV R2 (using refined params): {final_cv_r2:.4f}")
    
    # 4. 可視化 (Scatter plot)
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    plt.figure(figsize=(10, 8))
    
    plt.scatter(y, y_pred_cv, alpha=0.7, color='dodgerblue', edgecolor='k')
    
    min_val = min(y.min(), y_pred_cv.min()) - 1
    max_val = max(y.max(), y_pred_cv.max()) + 1
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
    
    z = np.polyfit(y, y_pred_cv, 1)
    p = np.poly1d(z)
    plt.plot(y, p(y), "g-", alpha=0.6, label='Actual Trend')
    
    plt.title(f"Fine-Tuned Random Forest Predictions (CV R2 = {final_cv_r2:.3f})", fontsize=16, fontweight='bold')
    plt.xlabel("Actual Mean-Weight (kg)", fontsize=12)
    plt.ylabel("Predicted Mean-Weight (kg)", fontsize=12)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    output_plot = os.path.join(base_dir, "plots", "tuned_rf_predictions.png")
    plt.savefig(output_plot, dpi=150)
    plt.close()
    
    print(f"\nPrediction scatter plot updated: {output_plot}")

if __name__ == "__main__":
    main()
