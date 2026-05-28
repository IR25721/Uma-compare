import os
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

def evaluate_kfold():
    # 自身のファイル場所から1つ上の親ディレクトリ（プロジェクトルート）を取得
    current_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.abspath(os.path.join(current_dir, ".."))
    input_csv = os.path.join(base_dir, "data", "uma_full_data_with_aptitude.csv")

    if not os.path.exists(input_csv):
        print(f"File not found: {input_csv}")
        return

    # Load data
    df = pd.read_csv(input_csv)
    if "BaseName" in df.columns:
        df = df.drop(columns=["BaseName"])

    # Encode Aptitudes
    aptitude_map = {"S": 8, "A": 7, "B": 6, "C": 5, "D": 4, "E": 3, "F": 2, "G": 1}
    aptitudes = ["Short", "Mile", "Middle", "Long", "Turf", "Dirt"]
    for apt in aptitudes:
        df[apt] = df[apt].map(aptitude_map)

    body_metrics = ["Bust", "Waist", "Hip", "Height"]
    target = "Mean-Weight"
    features = body_metrics + aptitudes

    df_clean = df.dropna(subset=features + [target]).copy()
    print(f"Data points for CV: {len(df_clean)}")

    X = df_clean[features]
    y = df_clean[target]

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    # Initialize results dict
    models = {
        "Multiple Regression": {"r2": [], "rmse": []},
        "Log-Log Regression": {"r2": [], "rmse": []},
        "Decision Tree (depth=4)": {"r2": [], "rmse": []},
        "Random Forest": {"r2": [], "rmse": []},
        "Hybrid Model": {"r2": [], "rmse": []}
    }

    for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        # 1. Multiple Regression
        mr = LinearRegression()
        mr.fit(X_train, y_train)
        pred_mr = mr.predict(X_val)
        models["Multiple Regression"]["r2"].append(r2_score(y_val, pred_mr))
        models["Multiple Regression"]["rmse"].append(np.sqrt(mean_squared_error(y_val, pred_mr)))

        # 2. Log-Log Regression
        X_train_log = X_train.copy()
        X_val_log = X_val.copy()
        for col in body_metrics:
            X_train_log[f"log_{col}"] = np.log(X_train[col])
            X_val_log[f"log_{col}"] = np.log(X_val[col])
        log_cols = [f"log_{c}" for c in body_metrics] + aptitudes
        
        lr_log = LinearRegression()
        lr_log.fit(X_train_log[log_cols], np.log(y_train))
        pred_log = lr_log.predict(X_val_log[log_cols])
        pred_lr = np.exp(pred_log)
        models["Log-Log Regression"]["r2"].append(r2_score(y_val, pred_lr))
        models["Log-Log Regression"]["rmse"].append(np.sqrt(mean_squared_error(y_val, pred_lr)))

        # 3. Decision Tree
        dt = DecisionTreeRegressor(max_depth=4, random_state=42)
        dt.fit(X_train, y_train)
        pred_dt = dt.predict(X_val)
        models["Decision Tree (depth=4)"]["r2"].append(r2_score(y_val, pred_dt))
        models["Decision Tree (depth=4)"]["rmse"].append(np.sqrt(mean_squared_error(y_val, pred_dt)))

        # 4. Random Forest
        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(X_train, y_train)
        pred_rf = rf.predict(X_val)
        models["Random Forest"]["r2"].append(r2_score(y_val, pred_rf))
        models["Random Forest"]["rmse"].append(np.sqrt(mean_squared_error(y_val, pred_rf)))

        # 5. Hybrid Model
        # Base: Ridge on physical metrics
        base = Ridge(alpha=1.0)
        base.fit(X_train[body_metrics], y_train)
        pred_train_base = base.predict(X_train[body_metrics])
        residuals = y_train - pred_train_base

        # Correction: RF on all features for residuals
        corr = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)
        corr.fit(X_train, residuals)

        # Predict
        pred_val_base = base.predict(X_val[body_metrics])
        pred_val_corr = corr.predict(X_val)
        pred_hybrid = pred_val_base + pred_val_corr
        
        models["Hybrid Model"]["r2"].append(r2_score(y_val, pred_hybrid))
        models["Hybrid Model"]["rmse"].append(np.sqrt(mean_squared_error(y_val, pred_hybrid)))

    # Output results
    print("\n--- 5-Fold Cross Validation Results (Out-of-Sample Performance) ---")
    for name, metrics in models.items():
        avg_r2 = np.mean(metrics["r2"])
        std_r2 = np.std(metrics["r2"])
        avg_rmse = np.mean(metrics["rmse"])
        std_rmse = np.std(metrics["rmse"])
        print(f"\n[{name}]")
        print(f"  R2:   {avg_r2:.4f} (std: {std_r2:.4f})")
        print(f"  RMSE: {avg_rmse:.2f} kg (std: {std_rmse:.2f} kg)")
        for fold in range(5):
            print(f"    Fold {fold+1} - R2: {metrics['r2'][fold]:.4f}, RMSE: {metrics['rmse'][fold]:.2f} kg")

if __name__ == "__main__":
    evaluate_kfold()
