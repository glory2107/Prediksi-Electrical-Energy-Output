import os
import pickle
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Daya Listrik CCPP (ANN Regression)",
    page_icon="⚡",
    layout="centered",
)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")


@st.cache_resource
def load_model_package(path: str):
    """Memuat bundle model ANN, scaler, dan daftar fitur dari model.pkl."""
    with open(path, "rb") as file:
        return pickle.load(file)


st.title("⚡ Prediksi Electrical Energy Output (PE)")
st.write(
    "Aplikasi berbasis **Artificial Neural Network (ANN) Regression** untuk memprediksi "
    "energi listrik bersih per jam (**PE**) pada **Combined Cycle Power Plant (CCPP)** "
    "berdasarkan 4 parameter input."
)

if not os.path.exists(MODEL_PATH):
    st.error(
        "File `model.pkl` belum ditemukan di folder aplikasi. "
        "Salin file `model.pkl` hasil unduhan dari Google Colab ke folder yang sama dengan `app.py`, "
        "lalu muat ulang halaman ini."
    )
    st.stop()

package = load_model_package(MODEL_PATH)
model = package["model"]
scaler = package["scaler"]
features = package["features"]

st.subheader("Masukkan 4 Parameter Input")

col1, col2 = st.columns(2)
with col1:
    at = st.number_input(
        "Ambient Temperature — AT (°C)",
        min_value=0.0,
        max_value=50.0,
        value=14.96,
        step=0.1,
        format="%.2f",
    )
    ap = st.number_input(
        "Ambient Pressure — AP (milibar)",
        min_value=950.0,
        max_value=1050.0,
        value=1024.07,
        step=0.1,
        format="%.2f",
    )

with col2:
    v = st.number_input(
        "Exhaust Vacuum — V (cm Hg)",
        min_value=20.0,
        max_value=90.0,
        value=41.76,
        step=0.1,
        format="%.2f",
    )
    rh = st.number_input(
        "Relative Humidity — RH (%)",
        min_value=0.0,
        max_value=100.0,
        value=73.17,
        step=0.1,
        format="%.2f",
    )

if st.button("Prediksi Electrical Energy Output (PE)", type="primary"):
    input_df = pd.DataFrame(
        [{"AT": at, "V": v, "AP": ap, "RH": rh}],
        columns=features,
    )

    # Melakukan standardisasi menggunakan scaler yang tersimpan di model.pkl
    input_scaled = scaler.transform(input_df)

    # Melakukan prediksi menggunakan model ANN yang tersimpan di model.pkl
    prediksi_pe = float(model.predict(input_scaled, verbose=0).flatten()[0])

    st.success("Prediksi berhasil dihitung!")
    st.metric(
        label="Prediksi Electrical Energy Output (PE)",
        value=f"{prediksi_pe:.2f} MW",
    )

    with st.expander("Lihat Detail Data Input"):
        st.dataframe(input_df, use_container_width=True)
