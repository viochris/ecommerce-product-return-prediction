import os
import joblib
import pandas as pd
import streamlit as st

# Konfigurasi halaman utama Streamlit
st.set_page_config(
    page_title="Prediksi Retur Pesanan E-Commerce",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model_terbaik_retur.joblib")


@st.cache_resource
def load_model(path: str):
    """Memuat 1 file inference pipeline terbaik (ColumnTransformer + SimpleImputer + StandardScaler + Classifier)."""
    return joblib.load(path)


# Sidebar informasi proyek
with st.sidebar:
    st.header("ℹ️ Informasi Proyek")
    st.markdown(
        """
        **Capstone Project Bimbingan Karir — Data Science**  
        Aplikasi ini memprediksi apakah suatu pesanan e-commerce berpotensi diajukan retur (`return_requested`) oleh pelanggan.

        - **Dataset:** [BK DS Ecommerce Return (Kaggle)](https://www.kaggle.com/datasets/muhaldo/bk-ds-ecommerce-return)
        - **Model Terbaik:** `RandomForestClassifier` (*Tuned*, F1-Score Uji: `0.7108`)
        - **Pipeline:** 1 file `sklearn` Pipeline (`ColumnTransformer` + `SimpleImputer` + `StandardScaler` + `RandomForestClassifier`)
        - **Target:** `1` (Berpotensi Retur) / `0` (Tidak Retur)
        """
    )
    st.divider()
    st.caption("Pastikan file `model_terbaik_retur.joblib` hasil notebook sudah berada di folder `streamlit_app/`.")


# Header utama
st.title("📦 Prediksi Pengajuan Retur Pesanan E-Commerce")
st.markdown(
    "Masukkan detail pesanan, pengiriman, dan interaksi pelanggan di bawah ini untuk memprediksi risiko pengajuan retur."
)

if not os.path.exists(MODEL_PATH):
    st.error(
        "File model `model_terbaik_retur.joblib` belum ditemukan di folder `streamlit_app/`. "
        "Silakan jalankan notebook `ecommerce-product-return-prediction-full.ipynb` hingga selesai, "
        "unduh `model_terbaik_retur.joblib`, lalu letakkan di folder yang sama dengan `app.py`."
    )
    st.stop()

model = load_model(MODEL_PATH)

# Form input fitur pesanan (23 fitur sesuai X_clean pada notebook)
with st.form("form_prediksi_retur"):
    tab1, tab2, tab3, tab4 = st.tabs([
        "👤 Pelanggan & Pesanan",
        "📦 Produk & Nilai",
        "🚚 Pengiriman & Gudang",
        "💬 Layanan & Kepuasan"
    ])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            customer_city = st.text_input("Kota Pelanggan (`customer_city`)", value="Singapore")
            customer_segment = st.selectbox(
                "Segmen Pelanggan (`customer_segment`)",
                ["Consumer", "Small Business", "Enterprise", "Premium"]
            )
            account_age_months = st.number_input(
                "Usia Akun (bulan) (`account_age_months`)",
                min_value=0.5, max_value=120.0, value=6.0, step=0.5
            )
            preferred_contact_channel = st.selectbox(
                "Saluran Kontak Pilihan (`preferred_contact_channel`)",
                ["App Push", "Email", "Phone", "SMS"]
            )
        with col2:
            order_priority = st.selectbox(
                "Prioritas Pesanan (`order_priority`)",
                ["Low", "Normal", "High", "Urgent"]
            )
            payment_method = st.selectbox(
                "Metode Pembayaran (`payment_method`)",
                ["Credit Card", "Debit Card", "PayPal", "Digital Wallet", "Bank Transfer", "Cash on Delivery"]
            )
            order_month = st.slider("Bulan Pemesanan (`order_month`)", min_value=1, max_value=12, value=6)
            order_dayofweek = st.slider(
                "Hari Pemesanan (0=Senin, 6=Minggu) (`order_dayofweek`)",
                min_value=0, max_value=6, value=2
            )

    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            product_category = st.selectbox(
                "Kategori Produk (`product_category`)",
                [
                    "Electronics", "Fashion", "Home & Kitchen", "Grocery",
                    "Beauty", "Sports & Fitness", "Books", "Toys",
                    "Health & Personal Care", "Office Supplies", "Automotive", "Pet Supplies"
                ]
            )
            product_weight_kg = st.number_input(
                "Berat Produk (kg) (`product_weight_kg`)",
                min_value=0.05, max_value=100.0, value=1.5, step=0.1
            )
            package_size = st.selectbox(
                "Ukuran Paket (`package_size`)",
                ["Small", "Medium", "Large", "Oversized"]
            )
        with col2:
            order_value_band = st.selectbox(
                "Rentang Nilai Pesanan (`order_value_band`)",
                ["10-49", "50-99", "100-499", "500-999", "1000+"]
            )
            order_amount_hike_pct = st.number_input(
                "Persentase Kenaikan Nilai Pesanan (%) (`order_amount_hike_pct`)",
                min_value=0.0, max_value=100.0, value=16.0, step=0.5
            )
            estimated_monthly_spend_usd = st.number_input(
                "Estimasi Belanja Bulanan (USD) (`estimated_monthly_spend_usd`)",
                min_value=1.0, max_value=5000.0, value=300.0, step=10.0
            )

    with tab3:
        col1, col2 = st.columns(2)
        with col1:
            shipping_method = st.selectbox(
                "Metode Pengiriman (`shipping_method`)",
                ["Standard", "International", "Express", "Economy", "Same Day"]
            )
            delivery_status = st.selectbox(
                "Status Pengiriman (`delivery_status`)",
                ["Delivered", "In Transit", "Delayed", "Failed Delivery"]
            )
            promised_delivery_days = st.number_input(
                "Estimasi Pengiriman Dijanjikan (hari) (`promised_delivery_days`)",
                min_value=1, max_value=60, value=5, step=1
            )
        with col2:
            warehouse_processing_hours = st.number_input(
                "Lama Pemrosesan Gudang (jam) (`warehouse_processing_hours`)",
                min_value=0.0, max_value=500.0, value=12.0, step=0.5
            )
            delivery_attempts = st.number_input(
                "Jumlah Percobaan Pengiriman (`delivery_attempts`)",
                min_value=1, max_value=10, value=1, step=1
            )
            locker_distance_km = st.number_input(
                "Jarak ke Loker Pengambilan (km) (`locker_distance_km`)",
                min_value=0.1, max_value=50.0, value=3.3, step=0.1
            )

    with tab4:
        col1, col2, col3 = st.columns(3)
        with col1:
            support_contact_count = st.number_input(
                "Jumlah Kontak ke Support (`support_contact_count`)",
                min_value=0, max_value=20, value=1, step=1
            )
        with col2:
            survey_satisfaction_score = st.slider(
                "Skor Kepuasan Survei (1–10) (`survey_satisfaction_score`)",
                min_value=1.0, max_value=10.0, value=6.5, step=0.1
            )
        with col3:
            customer_rating = st.slider(
                "Rating Pelanggan (1–5) (`customer_rating`)",
                min_value=1.0, max_value=5.0, value=4.0, step=0.5
            )

    submitted = st.form_submit_button("🔍 Prediksi Risiko Retur", use_container_width=True, type="primary")

# Proses prediksi setelah tombol ditekan
if submitted:
    input_df = pd.DataFrame([{
        "customer_city": customer_city.strip().title(),
        "product_weight_kg": float(product_weight_kg),
        "customer_segment": customer_segment,
        "order_priority": order_priority,
        "delivery_status": delivery_status,
        "package_size": package_size,
        "product_category": product_category,
        "account_age_months": float(account_age_months),
        "order_value_band": order_value_band,
        "payment_method": payment_method,
        "promised_delivery_days": float(promised_delivery_days),
        "warehouse_processing_hours": float(warehouse_processing_hours),
        "shipping_method": shipping_method,
        "customer_rating": float(customer_rating),
        "delivery_attempts": float(delivery_attempts),
        "survey_satisfaction_score": float(survey_satisfaction_score),
        "order_amount_hike_pct": float(order_amount_hike_pct),
        "support_contact_count": int(support_contact_count),
        "locker_distance_km": float(locker_distance_km),
        "preferred_contact_channel": preferred_contact_channel,
        "estimated_monthly_spend_usd": float(estimated_monthly_spend_usd),
        "order_month": int(order_month),
        "order_dayofweek": int(order_dayofweek)
    }])

    prediksi = int(model.predict(input_df)[0])
    prob_retur = None
    if hasattr(model, "predict_proba"):
        prob_retur = float(model.predict_proba(input_df)[0][1])

    st.divider()
    st.subheader("📊 Hasil Prediksi")

    res_col1, res_col2 = st.columns([2, 1])
    with res_col1:
        if prediksi == 1:
            st.error("⚠️ **Pesanan Berpotensi Diajukan Retur (Kelas 1)**")
            st.markdown(
                "**Rekomendasi Tindakan:** Lakukan pemeriksaan kualitas (*quality control*) ekstra sebelum pengiriman, "
                "pastikan pengemasan aman, dan prioritaskan tindak lanjut tim layanan pelanggan."
            )
        else:
            st.success("✅ **Pesanan Tidak Berpotensi Retur (Kelas 0)**")
            st.markdown(
                "**Rekomendasi Tindakan:** Pesanan dapat diproses sesuai alur pengiriman standar."
            )

    with res_col2:
        if prob_retur is not None:
            st.metric("Probabilitas Retur", f"{prob_retur * 100:.2f}%")
            st.progress(min(max(prob_retur, 0.0), 1.0))
        else:
            st.metric("Prediksi Kelas", "Retur (1)" if prediksi == 1 else "Tidak Retur (0)")

    with st.expander("Lihat Ringkasan Data Input"):
        st.dataframe(input_df, use_container_width=True)

st.divider()
with st.expander("📈 Visualisasi Top 10 Faktor Penentu Retur & Penjelasan Fitur Utama", expanded=False):
    st.markdown(
        """
        Grafik berikut menampilkan **10 fitur paling berpengaruh** (*Feature Importance*) yang diekstrak langsung dari pipeline `RandomForestClassifier` terbaik:
        - **`support_contact_count`**: Frekuensi pelanggan menghubungi layanan bantuan (indikator utama adanya kendala pesanan).
        - **`order_amount_hike_pct`**: Persentase kenaikan nilai pesanan dibanding histori belanja pelanggan.
        - **`survey_satisfaction_score` & `customer_rating`**: Tingkat kepuasan dan penilaian pelanggan terhadap pengalaman belanja.
        - **`estimated_monthly_spend_usd` & `warehouse_processing_hours`**: Profil nilai belanja bulanan pelanggan serta kecepatan pemrosesan barang di gudang.
        """
    )
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    if hasattr(classifier, "feature_importances_"):
        feat_names = [name.split("__", 1)[-1] for name in preprocessor.get_feature_names_out()]
        fi_df = (
            pd.DataFrame({"Fitur": feat_names, "Importance": classifier.feature_importances_})
            .sort_values("Importance", ascending=False)
            .head(10)
            .set_index("Fitur")
        )
        st.bar_chart(fi_df)
