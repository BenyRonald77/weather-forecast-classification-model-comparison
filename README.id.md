<div align="center">

# Weather Model Observatory

**Perbandingan model klasifikasi cuaca multi-kelas yang bertanggung jawab dengan Streamlit**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.49-DF6C53?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-F2B134?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

[English](README.md)

</div>

![Kondisi cuaca pada header observatorium](assets/weather-observatory-header.png)

## Gambaran Umum

Weather Model Observatory adalah proyek machine learning end-to-end untuk mengklasifikasikan pengamatan harian di Seattle menjadi **drizzle, fog, rain, snow, atau sun**. Empat algoritma dibandingkan menggunakan data train/test yang sama, stratified cross-validation, hyperparameter tuning, dan pemilihan berdasarkan macro F1.

Repository ini sudah berisi kode training yang reproducible, dua notebook latihan, model tersimpan, automated test, prediksi batch, diagnostik model, dan aplikasi Streamlit yang siap di-deploy.

> **Batasan cakupan:** proyek ini mengklasifikasikan kondisi cuaca dari pengukuran pada suatu hari. Proyek ini bukan layanan prakiraan operasional, tidak mengambil data atmosfer live, dan tidak memprediksi cuaca masa depan.

## Fitur Aplikasi

- **Single observation:** masukkan tanggal, curah hujan, suhu, dan kecepatan angin.
- **Batch station:** unggah CSV, tinjau hasil, lalu unduh prediksi.
- **Model lab:** bandingkan metrik, confusion matrix, hyperparameter, dan permutation importance.
- **Data story:** pelajari ketimpangan kelas, hubungan fitur, dan catatan pemrosesan.
- **Indikator ketidakpastian:** lihat semua probabilitas kelas dan selisih dua kelas teratas.
- **Konteks penggunaan:** UI membedakan keyakinan model dari peluang prakiraan dunia nyata.

## Dataset

Proyek menggunakan [Seattle Weather dari Vega Datasets](https://vega.github.io/vega-datasets/datapackage.html) yang disimpan secara lokal. Dataset berisi 1.461 pengamatan harian tahun 2012-2015 dalam satuan metrik. Dokumentasi Vega menyatakan bahwa data ditransformasikan dari field NOAA dan ditujukan untuk pembelajaran.

| Kolom | Keterangan | Satuan / tipe |
|---|---|---|
| `date` | Tanggal pengamatan | `YYYY-MM-DD` |
| `precipitation` | Curah hujan harian | milimeter |
| `temp_max` | Suhu maksimum harian | derajat Celsius |
| `temp_min` | Suhu minimum harian | derajat Celsius |
| `wind` | Kecepatan angin | kilometer per jam |
| `weather` | Label kondisi hasil sintesis | 5 kelas |

Distribusi target tidak seimbang. Data `rain` dan `sun` jauh lebih banyak, sedangkan `snow` dan `drizzle` jarang ditemukan. Karena itu, model deployment dipilih berdasarkan **macro F1**, bukan hanya accuracy.

## Alur Machine Learning

1. Memvalidasi schema CSV dan label target.
2. Menghapus target kosong dan baris duplikat persis.
3. Memproses tanggal serta membuat fitur rentang suhu dan bulan siklikal.
4. Mengubah label target menggunakan `LabelEncoder`.
5. Membagi data 80/20 secara stratified.
6. Menghitung batas IQR hanya dari data training.
7. Menghapus outlier suhu dan angin dari training; curah hujan ekstrem dipertahankan karena valid secara domain.
8. Mengisi nilai numerik kosong menggunakan median di dalam pipeline.
9. Menjalankan feature selection dengan `SelectKBest` atau `SelectPercentile`.
10. Melakukan tuning empat model memakai `GridSearchCV` dan 5-fold `StratifiedKFold`.
11. Memilih model berdasarkan cross-validated macro F1.
12. Mengevaluasi satu kali pada holdout set dan menyimpan seluruh artefak.

## Model yang Dibandingkan

| Model | Preprocessing | Feature selection |
|---|---|---|
| Random Forest | Median imputation | `SelectKBest` |
| Logistic Regression | Median imputation + standardization | `SelectPercentile` |
| Gradient Boosting | Median imputation | `SelectKBest` |
| Support Vector Machine | Median imputation + standardization | `SelectPercentile` |

Pada split dan random seed yang disimpan, Random Forest terpilih berdasarkan cross-validated macro F1. Accuracy terlihat lebih tinggi daripada macro F1 karena model lebih mudah mengenali kelas mayoritas. UI menampilkan keduanya agar hasil tidak menyesatkan.

## Struktur Proyek

```text
weather-forecast-classification-model-comparison/
|-- .streamlit/config.toml
|-- app.py
|-- train_model.py
|-- requirements.txt
|-- requirements-dev.txt
|-- runtime.txt
|-- data/
|-- artifacts/
|-- notebooks/
|-- src/
`-- tests/
```

## Menjalankan Aplikasi

Gunakan Python 3.12. Jalankan dari PowerShell di folder proyek:

```powershell
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Buka `http://localhost:8501`. Model hasil training sudah tersedia, sehingga aplikasi dapat dijalankan tanpa training ulang.

## Training Ulang

```powershell
python train_model.py
```

Perintah tersebut membuat ulang model, tabel perbandingan, metadata metrik, permutation importance, hasil test set, dan template batch.

## Pengujian

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest
```

Test mencakup schema dataset, pembersihan, feature engineering, validasi input, filter IQR, daftar model, artefak, label prediksi, dan jumlah probabilitas.

## Deploy ke Streamlit Community Cloud

1. Push seluruh isi folder proyek ke repository GitHub.
2. Buka [Streamlit Community Cloud](https://share.streamlit.io/).
3. Pilih repository dan branch `main`.
4. Isi main file path dengan `app.py`.
5. Gunakan Python 3.12 pada advanced settings jika opsi tersedia.
6. Deploy. Proyek tidak membutuhkan API key atau secret.

Dataset dan model sudah disimpan di repository agar server tidak melakukan training saat startup.

## Keterbatasan dan Penggunaan Bertanggung Jawab

- Label target disintesis dari field cuaca historis yang berkaitan erat dengan fitur input. Nilai evaluasi bukan bukti kemampuan prakiraan independen di dunia nyata.
- Dataset hanya mencakup satu kota dan periode terbatas.
- Performa kelas langka masih tidak stabil walaupun split dibuat stratified dan beberapa model memakai class weighting.
- Model tidak memakai radar, kelembapan, tekanan atmosfer, satelit, atau feed cuaca live.
- Prediksi tidak boleh digunakan untuk peringatan darurat, keselamatan transportasi, pertanian, maupun perencanaan operasional.

Klaim portofolio yang tepat adalah: **perbandingan pipeline klasifikasi multi-kelas yang reproducible pada dataset cuaca untuk pembelajaran**.

## Streamlit
- https://weatherclassification1.streamlit.app/

## Metadata Repository

**Nama repository**

```text
weather-forecast-classification-model-comparison
```

**Deskripsi GitHub**

```text
An end-to-end weather classification project comparing four machine learning models with tuned pipelines, diagnostics, batch prediction, and Streamlit deployment.
```

