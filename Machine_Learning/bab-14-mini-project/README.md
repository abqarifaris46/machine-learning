# Bab 14 — Mini Project End-to-End: Prediksi Churn Pelanggan Telekomunikasi

Proyek machine learning end-to-end mengikuti tahapan **CRISP-DM**: EDA, preprocessing, feature engineering, perbandingan 4 algoritma dengan GridSearchCV, evaluasi, dan deployment dengan Streamlit.

- **Dataset:** Telco Customer Churn (IBM / Kaggle), 7.043 pelanggan, ±26,5% churn
- **Model:** Logistic Regression, Decision Tree, Random Forest, Gradient Boosting
- **Metrik utama:** ROC-AUC (pemilihan model), recall/F2 (penentuan threshold)

## Hasil ringkas (data uji, threshold 0,5)
| Model | Recall | Precision | F1 | ROC-AUC |
|-------|-------:|----------:|---:|--------:|
| Logistic Regression | 0,782 | 0,503 | 0,612 | 0,840 |
| Decision Tree | 0,809 | 0,503 | 0,620 | 0,825 |
| **Random Forest** | 0,774 | 0,536 | 0,634 | **0,844** |
| Gradient Boosting | 0,500 | 0,662 | 0,570 | 0,841 |

Random Forest dengan threshold 0,36 (dioptimalkan dengan F2 pada data latih) menangkap ±89% pelanggan yang churn (precision ±46%).
Faktor terpenting: jenis kontrak, lama berlangganan (tenure), jenis layanan internet.

## Isi folder
| Berkas | Keterangan |
|--------|-----------|
| `Bab14_Mini_Project_Churn.ipynb` | Notebook lengkap (bisa dijalankan di Google Colab) |
| `train.py` | Pelatihan, tuning, evaluasi; menyimpan model ke `models/` |
| `features.py` | Fungsi feature engineering (dipakai training dan aplikasi) |
| `app.py` | Aplikasi Streamlit |
| `data/` | Dataset |
| `figures/`, `models/` | Grafik dan model hasil pelatihan |
| `dokumen/` | Laporan ilmiah dan slide presentasi |

## Cara menjalankan
```bash
pip install -r requirements.txt
python train.py
python -m streamlit run app.py
```
Atau buka notebook di Google Colab lalu **Runtime → Run all**.

## Keterbatasan
Satu snapshot data, satu kali pembagian latih-uji, selisih antar model kecil, dan tidak ada data biaya riil untuk optimasi threshold.
