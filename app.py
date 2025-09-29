import streamlit as st
import joblib
import numpy as np


@st.cache_resource
def load_model():
    model = joblib.load('model_decision_tree_diabetes_prediction.joblib')
    return model


model = load_model()

st.set_page_config(layout="wide")

# Judul Aplikasi
st.title('🤖 Aplikasi Prediksi Diabetes')
st.write('Aplikasi ini menggunakan model Decision Tree untuk memprediksi hasil berdasarkan input fitur.')
st.divider()

form_col, result_col = st.columns([1.5, 1])

# === FORM INPUT ===
with form_col:
    with st.form("prediction_form"):
        st.header('Formulir Data Pasien')

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Informasi Pribadi")
            gender = st.radio("Gender", ('Pria', 'Wanita'), horizontal=True)
            age = st.number_input(
                'Usia (Tahun)', min_value=0, max_value=120, value=50, step=1)

            st.subheader("Pengukuran Medis")
            bmi = st.number_input('Body Mass Index (BMI)', min_value=10.0,
                                  max_value=70.0, value=25.0, step=0.1, format="%.1f")
            hba1c_level = st.number_input(
                'Kadar HbA1c', min_value=3.0, max_value=15.0, value=6.0, step=0.1, format="%.1f")
            blood_glucose_level = st.number_input(
                'Kadar Gula Darah (mg/dL)', min_value=50, max_value=500, value=100, step=1)

        with col2:
            st.subheader("Riwayat Kesehatan")
            hypertension = st.toggle(
                'Memiliki Hipertensi', help="Aktifkan jika pernah didiagnosis hipertensi.")
            heart_disease = st.toggle(
                'Memiliki Penyakit Jantung', help="Aktifkan jika pernah didiagnosis penyakit jantung.")
            smoking_status = st.selectbox(
                'Status Merokok',
                ('Tidak Pernah Merokok', 'Mantan Perokok',
                 'Perokok Saat Ini', 'Info Tidak Tersedia')
            )

        st.divider()
        submitted = st.form_submit_button(
            '✨ Prediksi Risiko Diabetes', use_container_width=True)


# === HASIL PREDIKSI ===
with result_col:
    st.header("Hasil Analisis")

    if submitted:
        gender_encoded = 0 if gender == 'Pria' else 1
        hypertension_encoded = 1 if hypertension else 0
        heart_disease_encoded = 1 if heart_disease else 0

        smoking_categories = [
            'smoking_is_current', 'smoking_is_ever', 'smoking_is_former',
            'smoking_is_never', 'smoking_is_no_info', 'smoking_is_not_current'
        ]
        smoking_encoded_array = np.zeros(len(smoking_categories))

        if smoking_status == 'Perokok Saat Ini':
            smoking_encoded_array[smoking_categories.index(
                'smoking_is_current')] = 1
        elif smoking_status == 'Mantan Perokok':
            smoking_encoded_array[smoking_categories.index(
                'smoking_is_former')] = 1
        elif smoking_status == 'Tidak Pernah Merokok':
            smoking_encoded_array[smoking_categories.index(
                'smoking_is_never')] = 1
        elif smoking_status == 'Info Tidak Tersedia':
            smoking_encoded_array[smoking_categories.index(
                'smoking_is_no_info')] = 1

        input_features_part1 = np.array(
            [gender_encoded, age, hypertension_encoded, heart_disease_encoded])
        input_features_part2 = np.array(
            [bmi, hba1c_level, blood_glucose_level])
        input_data = np.concatenate([
            input_features_part1,
            smoking_encoded_array,
            input_features_part2
        ]).reshape(1, -1)

        with st.spinner('Menganalisis data...'):
            prediction = model.predict(input_data)
            prediction_proba = model.predict_proba(input_data)

        st.subheader('Hasil Prediksi:')
        if prediction[0] == 1:
            st.error('**Risiko Tinggi Terkena Diabetes**', icon="⚠️")
            st.write(
                f"Model memprediksi ada **{prediction_proba[0][1]*100:.2f}%** kemungkinan Anda berisiko terkena diabetes.")
            st.warning(
                "Disarankan untuk berkonsultasi dengan dokter untuk pemeriksaan lebih lanjut.")
        else:
            st.success('**Risiko Rendah Terkena Diabetes**', icon="✅")
            st.write(
                f"Model memprediksi ada **{prediction_proba[0][0]*100:.2f}%** kemungkinan Anda tidak berisiko terkena diabetes.")
            st.info(
                "Tetap jaga pola hidup sehat untuk mempertahankan kondisi baik Anda.")
    else:

        st.info(
            "Silakan isi formulir di samping dan tekan tombol 'Prediksi' untuk melihat hasilnya.")
