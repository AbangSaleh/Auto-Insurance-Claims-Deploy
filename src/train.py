import os
import joblib
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

from preprocess import load_raw_data, preprocess_for_training

DATA_PATH = "data/Auto_Insurance_Claims_amount.csv"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "auto_claim_model.joblib")


def main():
    print("🔹 Load data...")
    df = load_raw_data(DATA_PATH)

    print("🔹 Preprocessing data (training)...")
    X, y = preprocess_for_training(df)
    feature_columns = X.columns.tolist()

    print(f"Shape fitur: {X.shape}, jumlah target: {y.shape[0]}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=1
    )

    print("🔹 Training model RandomForestRegressor...")
    model = RandomForestRegressor(
        n_estimators=50,
        max_depth=10,
        random_state=1,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    print("🔹 Evaluasi di test set...")
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print(f"RMSE: {rmse:.2f}")
    print(f"R²  : {r2:.4f}")

    print("🔹 Simpan model ke disk...")
    os.makedirs(MODEL_DIR, exist_ok=True)
    artifacts = {
        "model": model,
        "feature_columns": feature_columns,
        "rmse": rmse,
        "r2": r2,
    }
    joblib.dump(artifacts, MODEL_PATH)
    print(f"Model tersimpan di: {MODEL_PATH}")


if __name__ == "__main__":
    main()
