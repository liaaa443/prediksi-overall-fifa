import streamlit as st
import pandas as pd
import joblib

# Konfigurasi halaman
st.set_page_config(
    page_title="Prediksi Overall Pemain FIFA",
    page_icon="⚽",
    layout="centered"
)

# Lokasi model
MODEL_PATH = "model_fifa_pipeline.pkl"

# Nama fitur
FITUR = [
    "Potential",
    "Reactions",
    "BallControl",
    "Dribbling",
    "ShortPassing"
]

# Rentang nilai berdasarkan data training
RENTANG = {
    "Potential": (48, 95),
    "Reactions": (30, 96),
    "BallControl": (8, 95),
    "Dribbling": (4, 96),
    "ShortPassing": (7, 93)
}

# Memuat model
@st.cache_resource
def muat_model():
    return joblib.load(MODEL_PATH)

try:
    model = muat_model()
except FileNotFoundError:
    st.error(
        "File model_fifa_pipeline.pkl tidak ditemukan. "
        "Pastikan file berada satu folder dengan aplikasi."
    )
    st.stop()
except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()

# Tampilan aplikasi
st.title("⚽ Prediksi Overall Pemain FIFA")
st.write(
    "Masukkan atribut kemampuan pemain untuk "
    "memperoleh estimasi nilai Overall."
)

st.subheader("Input Kemampuan Pemain")

potential = st.number_input("Potential", 0, 100, 80)
reactions = st.number_input("Reactions", 0, 100, 75)
ball_control = st.number_input("Ball Control", 0, 100, 75)
dribbling = st.number_input("Dribbling", 0, 100, 75)
short_passing = st.number_input("Short Passing", 0, 100, 75)

if st.button("Prediksi Overall"):

    nilai = {
        "Potential": potential,
        "Reactions": reactions,
        "BallControl": ball_control,
        "Dribbling": dribbling,
        "ShortPassing": short_passing
    }

    # Validasi rentang input
    kesalahan = []

    for fitur, nilai_input in nilai.items():
        minimum, maksimum = RENTANG[fitur]

        if nilai_input < minimum or nilai_input > maksimum:
            kesalahan.append(
                f"{fitur} harus berada antara {minimum} sampai {maksimum}."
            )

    if kesalahan:
        for pesan in kesalahan:
            st.error(pesan)

    else:
        try:
            data = pd.DataFrame([nilai], columns=FITUR)
            hasil = float(model.predict(data)[0])

            hasil = min(max(hasil, 0.0), 100.0)

            st.subheader("Hasil Prediksi")
            st.metric("Prediksi Overall", f"{hasil:.2f}")

            grafik = pd.DataFrame(
                {"Nilai": list(nilai.values())},
                index=list(nilai.keys())
            )

            st.subheader("Visualisasi Atribut Pemain")
            st.bar_chart(grafik)

        except Exception as e:
            st.error(f"Prediksi gagal dilakukan: {e}")