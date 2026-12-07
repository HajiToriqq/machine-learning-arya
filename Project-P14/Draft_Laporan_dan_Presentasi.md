# Prediksi Customer Churn pada Perusahaan Telekomunikasi Menggunakan Machine Learning

**Nama / NIM:** ........  |  **Mata Kuliah:** Machine Learning  |  **Dosen:** ........

## Abstrak
Churn pelanggan menurunkan pendapatan perusahaan telekomunikasi. Penelitian ini membangun model klasifikasi untuk memprediksi churn menggunakan dataset Telco Customer Churn (7.043 pelanggan, 20 fitur) dengan kerangka CRISP-DM. Tiga algoritma dibandingkan (Logistic Regression, Random Forest, Gradient Boosting) dengan tuning GridSearchCV/RandomizedSearchCV dan Stratified 5-Fold CV. Gradient Boosting memberikan ROC-AUC tertinggi (0,846) dengan Recall churn 0,80. Model di-deploy sebagai aplikasi Streamlit.

**Kata kunci:** churn, klasifikasi, imbalance, Gradient Boosting, CRISP-DM

## 1. Pendahuluan
### 1.1 Latar Belakang
(Jelaskan: persaingan industri telekomunikasi, biaya akuisisi pelanggan baru lebih mahal daripada retensi, perlunya prediksi dini pelanggan berisiko churn. Tambahkan 2-3 sitasi jurnal.)
### 1.2 Rumusan Masalah
1. Faktor apa yang berhubungan dengan churn pelanggan?
2. Algoritma mana yang paling baik memprediksi churn?
3. Bagaimana model dapat diimplementasikan agar mudah dipakai tim retensi?
### 1.3 Tujuan dan Manfaat
Membangun, membandingkan, dan men-deploy model prediksi churn; hasilnya membantu menargetkan program retensi.

## 2. Tinjauan Pustaka
Ringkas teori: klasifikasi biner, Logistic Regression, Random Forest, Gradient Boosting, penanganan data imbalance, metrik (precision, recall, F1, ROC-AUC), CRISP-DM. (Ambil dari Bab 5-14 modul + 3-5 jurnal.)

## 3. Metodologi (CRISP-DM)
1. **Business Understanding:** kerugian akibat churn; FN lebih mahal daripada FP.
2. **Data Understanding:** 7.043 baris, 21 kolom; target Churn (26,5% Yes).
3. **Data Preparation:** `TotalCharges` dikonversi ke numerik (11 nilai kosong pada pelanggan tenure=0, diimputasi median); tidak ada outlier menurut IQR; One-Hot Encoding; StandardScaler; feature engineering `NumServices`, `AvgChargePerMonth`, `TenureGroup`; split 80:20 stratified.
4. **Modeling:** tiga algoritma dalam Pipeline sklearn; imbalance ditangani dengan class_weight/sample_weight; tuning dengan CV 5-fold, skor F1.
5. **Evaluation:** metrik pada data uji (1.409 sampel).
6. **Deployment:** pipeline disimpan (joblib) dan dilayani lewat Streamlit.

## 4. Hasil dan Pembahasan
### 4.1 EDA
(Tempel grafik dari notebook.) Churn lebih tinggi pada kontrak month-to-month, internet fiber optic, pembayaran electronic check, tanpa TechSupport/OnlineSecurity, dan tenure rendah.
### 4.2 Hyperparameter terbaik
| Model | Parameter terbaik | CV F1 |
|---|---|---|
| Logistic Regression | C=10, penalty=l2 | 0,631 |
| Random Forest | n_estimators=200, max_depth=None, min_samples_leaf=5, max_features=sqrt | 0,635 |
| Gradient Boosting | n_estimators=100, learning_rate=0,05, max_depth=3, subsample=1,0 | 0,632 |
### 4.3 Perbandingan pada data uji
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0,739 | 0,505 | 0,786 | 0,615 | 0,846 |
| Random Forest | 0,764 | 0,538 | 0,775 | 0,635 | 0,840 |
| Gradient Boosting | 0,747 | 0,515 | 0,805 | 0,628 | 0,846 |

(Catatan: jika kamu menjalankan ulang notebook, angka bisa sedikit berbeda; selalu pakai angka dari run terakhirmu.)
### 4.4 Pemilihan model terbaik
Gradient Boosting dipilih karena ROC-AUC tertinggi (0,8464) dan Recall churn tertinggi (0,805), yaitu mendeteksi sekitar 8 dari 10 pelanggan yang akan churn. Akurasi bukan acuan utama karena baseline "selalu tidak churn" sudah ~73%. Selisih antar model kecil, sehingga Logistic Regression layak dipertimbangkan bila interpretabilitas diutamakan. Trade-off: precision 0,52 artinya sekitar separuh pelanggan yang ditandai sebenarnya tidak churn; ini dapat diterima karena biaya tawaran retensi lebih kecil daripada kehilangan pelanggan.
### 4.5 Analisis threshold
Menurunkan threshold ke 0,30 menaikkan recall menjadi 0,917 dengan precision turun ke 0,437. Threshold dapat disesuaikan dengan anggaran kampanye retensi.
### 4.6 Feature importance
(Tempel grafik top-15 fitur dan bahas.)
### 4.7 Deployment
Tangkapan layar aplikasi Streamlit + penjelasan alur input -> pipeline -> probabilitas churn.

## 5. Kesimpulan dan Saran
**Kesimpulan:** (1) faktor utama churn ... (2) Gradient Boosting terbaik dengan ROC-AUC 0,846, Recall 0,805; (3) model berhasil di-deploy.
**Saran:** coba SMOTE, XGBoost/LightGBM, tuning lebih luas, data perilaku penggunaan, monitoring drift.
**Keterbatasan:** dataset statis, tidak ada data biaya bisnis nyata.

## Daftar Pustaka
(Format APA/IEEE: dataset Telco Customer Churn (IBM/Kaggle), dokumentasi scikit-learn, buku modul Machine Learning, jurnal churn prediction.)

---
# Kerangka Slide Presentasi (10-15 menit, ~10 slide)
1. **Judul** - judul, nama, NIM, dosen
2. **Latar belakang & masalah** (1 mnt) - kenapa churn mahal
3. **Tujuan & dataset** (1 mnt) - 7.043 pelanggan, 20 fitur, target churn
4. **CRISP-DM** (0,5 mnt) - diagram alur
5. **EDA** (2 mnt) - distribusi target + 2-3 grafik churn rate terbaik
6. **Preprocessing & feature engineering** (1,5 mnt) - missing, outlier, imbalance, fitur baru
7. **Modeling & tuning** (1,5 mnt) - 3 model, GridSearch/RandomizedSearch, CV
8. **Hasil & pemilihan model** (2 mnt) - tabel metrik, ROC, confusion matrix, justifikasi
9. **Demo aplikasi Streamlit** (2 mnt) - input contoh, hasil
10. **Kesimpulan & saran** (1 mnt) - tanya jawab

**Kemungkinan pertanyaan dosen:** Kenapa tidak pakai akurasi? Kenapa class_weight, bukan SMOTE? Kenapa outlier tidak dibuang? Kenapa pilih Gradient Boosting padahal selisihnya tipis? Bagaimana mencegah data leakage? (jawab: semua preprocessing di dalam Pipeline, split dilakukan sebelum fitting).
