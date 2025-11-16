import os
import sys
import joblib
import pandas as pd
import streamlit as st

# Tambah root project ke sys.path supaya 'src' bisa di-import
ROOT_DIR = os.path.dirname(os.path.dirname(__file__))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from src.preprocess import preprocess_for_inference

MODEL_PATH = os.path.join("models", "auto_claim_model.joblib")


@st.cache_resource
def load_model():
    artifacts = joblib.load(MODEL_PATH)
    model = artifacts["model"]
    feature_columns = artifacts["feature_columns"]
    rmse = artifacts.get("rmse")
    r2 = artifacts.get("r2")
    return model, feature_columns, rmse, r2


def main():
    st.title("🚗 Prediksi Klaim Asuransi Mobil")
    st.write(
        """
        Aplikasi ini memprediksi **besar klaim asuransi mobil (Claim Amount)** 
        berdasarkan data pelanggan, polis, dan kendaraan.

        **Cara pakai:**
        1. Siapkan file CSV dengan struktur kolom seperti dataset asli.
        2. Upload file tersebut.
        3. Aplikasi akan mengembalikan nilai prediksi klaim.
        """
    )

    if not os.path.exists(MODEL_PATH):
        st.error(
            "Model belum ditemukan. Jalankan dulu `python src/train.py` untuk melatih dan menyimpan model."
        )
        return

    model, feature_columns, rmse, r2 = load_model()

    if rmse is not None and r2 is not None:
        st.info(f"Performa model (test set) — RMSE: {rmse:.2f}, R²: {r2:.4f}")

    uploaded_file = st.file_uploader("Upload file CSV data klaim:", type=["csv"])

    if uploaded_file is not None:
        try:
            df_raw = pd.read_csv(uploaded_file)
        except Exception as e:
            st.error(f"Gagal membaca file: {e}")
            return

        st.write("### Contoh data yang diupload:")
        st.dataframe(df_raw.head())

        try:
            X = preprocess_for_inference(df_raw, feature_columns)
            preds = model.predict(X)
        except Exception as e:
            st.error(f"Terjadi error saat preprocessing/prediksi: {e}")
            return

        df_result = df_raw.copy()
        df_result["Predicted Claim Amount"] = preds

        st.write("### Hasil Prediksi:")
        st.dataframe(df_result.head())

        csv_out = df_result.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download hasil prediksi (CSV)",
            data=csv_out,
            file_name="predicted_claims.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
