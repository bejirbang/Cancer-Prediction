# Cancer Prediction & Data Mining Dashboard 🚀

Repositori ini berisi proyek analisis data mining dan dashboard interaktif untuk memprediksi jenis kanker berdasarkan riwayat kesehatan dan gaya hidup pasien menggunakan model **Random Forest Classifier** dan **K-Means Clustering**.

---

## 📊 Hasil Exploratory Data Analysis (EDA) & Data Mining

Berikut adalah temuan utama hasil analisis data eksploratif (EDA) pada dataset:

### 1. Karakteristik & Kualitas Dataset
* **Dimensi Data**: Dataset memiliki **3.000 baris** dan **24 kolom**.
* **Nilai Hilang (Missing Values)**: Tidak ditemukan nilai kosong (`NaN`) pada dataset awal, sehingga kualitas data sangat bersih.
* **Duplikasi**: Tidak ada baris data yang duplikat.
* **Sebaran Kelas Kanker (`Cancer_Type`)**:
  Dari 3.000 pasien, terdapat **924 pasien (30.8%)** yang terdiagnosis kanker dengan rincian kelas sebagai berikut:
  * **Lung (Kanker Paru-paru)**: 423 kasus (45.8% dari total kanker)
  * **Other (Lainnya)**: 175 kasus (18.9% dari total kanker)
  * **Mouth (Kanker Mulut)**: 166 kasus (18.0% dari total kanker)
  * **Throat (Kanker Tenggorokan)**: 160 kasus (17.3% dari total kanker)
  * *Catatan: 2.076 pasien lainnya tidak memiliki diagnosis tipe kanker spesifik.*

### 2. Analisis Hubungan Gaya Hidup & Kanker
Berdasarkan visualisasi dan statistik deskriptif, beberapa pola menarik ditemukan:
* **Distribusi Umur Diagnosis**: Rata-rata usia saat didiagnosis berkisar antara **52 hingga 54 tahun** untuk seluruh jenis kanker.
* **Konsumsi Rokok harian & Durasi Merokok**:
  * Rata-rata konsumsi rokok berkisar di **4.6 - 5.2 batang per hari** lintas semua tipe kanker.
  * Rata-rata durasi merokok pasien kanker adalah **12.2 - 13.0 tahun**.
* **Distribusi Status Merokok**:
  Secara mengejutkan, distribusi tipe kanker cukup merata baik pada pasien yang berstatus *Current*, *Former*, maupun *Never Smokers*. Hal ini menunjukkan adanya keterbatasan korelasi linier langsung antara fitur gaya hidup yang tersedia dengan jenis kanker tertentu dalam dataset ini (indikasi karakteristik dataset sintetis).

### 3. Analisis Klasterisasi (K-Means Clustering)
Dilakukan klasterisasi menggunakan **K-Means** (dengan nilai optimal $k=2$ setelah diuji menggunakan *Silhouette Score* dan *Elbow Method*) pada variabel gaya hidup:
* **Cluster 0 ("Non-Smokers")**: Diisi 100% oleh pasien dengan status `Never Smoking` (tidak pernah merokok), dengan rata-rata konsumsi rokok dan durasi merokok sebesar 0.
* **Cluster 1 ("Smokers / Former Smokers")**: Diisi oleh pasien aktif merokok atau mantan perokok, dengan rata-rata konsumsi rokok **10.15 batang per hari** dan durasi merokok **25.05 tahun**.

### 4. Performa Model Klasifikasi (Random Forest)
* Model dilatih untuk memprediksi tipe kanker menggunakan 10 fitur gaya hidup utama.
* Dataset diseimbangkan (*undersampling*) sehingga masing-masing kelas kanker memiliki **160 sampel** (total 640 sampel).
* Hasil evaluasi menunjukkan akurasi model sebesar **~25%** dengan **ROC-AUC Score sebesar 0.4870**.
* **Kesimpulan Analisis**: Akurasi sebesar 25% pada 4 kelas seimbang setara dengan tebakan acak (*random guessing*). Hal ini membuktikan bahwa fitur gaya hidup saja tidak cukup kuat atau tidak memiliki pola pembeda yang signifikan untuk menentukan lokasi spesifik kanker (paru-paru, mulut, tenggorokan, dll.) pada dataset ini.

---

## 🖥️ Dashboard Prediksi (Streamlit App)

Untuk mempermudah penggunaan model, sebuah dashboard interaktif telah dibuat menggunakan **Streamlit**. Dashboard ini memungkinkan pengguna menginput data pasien untuk mendapatkan prediksi tipe kanker beserta probabilitas masing-masing kelas.

### Fitur Utama:
* Input parameter gaya hidup (Status Merokok, Jumlah Rokok/Hari, BMI, Alkohol, dll.).
* Prediksi jenis kanker secara instan.
* Tabel probabilitas prediksi untuk setiap kelas kanker.

---

## 🛠️ Cara Menjalankan Project

### 1. Prasyarat (Prerequisites)
Pastikan Anda memiliki Python (versi 3.8 ke atas) dan jalankan instalasi *library* yang dibutuhkan:
```bash
pip install streamlit pandas numpy scikit-learn joblib matplotlib seaborn
```

### 2. Jalankan Dashboard Streamlit
Gunakan perintah berikut di terminal Anda untuk menjalankan aplikasi:
```bash
streamlit run tubes_coy.py
```
Aplikasi akan otomatis terbuka pada browser default Anda di alamat `http://localhost:8501`.

---

## 📁 Struktur Berkas

* 📄 `tubes.ipynb` - Jupyter Notebook berisi proses EDA, Clustering, dan training Model.
* 📄 `tubes_coy.py` - Script aplikasi Dashboard Streamlit.
* 📊 `smoking_cancer_dataset.csv` - Dataset utama.
* 💾 `random_forest_model.pkl` - Model ML dan pendukung yang telah diekspor untuk kebutuhan *deployment*.
