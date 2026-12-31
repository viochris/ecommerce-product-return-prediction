# Aplikasi Web Prediksi Retur Pesanan E-Commerce (Streamlit)

Folder ini berisi aplikasi web Streamlit untuk **Tahap 6: Deployment** pada Capstone Project Bimbingan Karir Data Science.

## Struktur Folder
- `app.py` : Aplikasi utama Streamlit.
- `requirements.txt` : Daftar dependensi untuk menjalankan aplikasi di lokal maupun Streamlit Cloud.
- `model_terbaik_retur.joblib` : File pipeline model terbaik hasil ekspor dari `ecommerce-product-return-prediction-full.ipynb`.

## Cara Menjalankan di Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Cara Deploy ke Streamlit Cloud
1. Unggah isi folder `streamlit_app` (`app.py`, `requirements.txt`, dan `model_terbaik_retur.joblib`) ke repositori GitHub.
2. Buka [share.streamlit.io](https://share.streamlit.io), hubungkan repositori GitHub tersebut, dan arahkan *Main file path* ke `app.py`.
3. Klik **Deploy** dan pastikan aplikasi dapat diakses secara publik.
