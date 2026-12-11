# Deteksi Fraud Transaksi Keuangan dengan Apache Spark

Tugas Besar mata kuliah **Artificial Intelligence dan Big Data**, studi kasus 3: *Analisis Fraud pada Transaksi Keuangan*.

Proyek ini membangun pipeline machine learning end-to-end dengan **PySpark (Spark MLlib)** untuk mendeteksi transaksi fraud pada dataset **PaySim** (6.362.620 transaksi, ±494 MB). Tiga model dibandingkan: Logistic Regression, Random Forest, dan Gradient-Boosted Trees.

## Struktur folder

```
Tugas-Ahkir-Big-Data-AI/
├── fraud_detection_pyspark.ipynb   # notebook utama (sudah berisi output hasil eksekusi)
├── fraud_detection_pyspark.py      # versi skrip dari notebook yang sama
├── requirements.txt                # daftar library Python
├── README.md                       # dokumen ini
├── data/                           # taruh file CSV PaySim di sini (tidak ikut di-upload)
├── figures/                        # grafik yang dihasilkan notebook (PNG)
└── results/                        # metrik model, analisis threshold, feature importance (CSV/JSON)
```

## Dataset

- Nama: *Synthetic Financial Datasets For Fraud Detection* (PaySim)
- Sumber: https://www.kaggle.com/datasets/ealaxi/paysim1
- File: `PS_20174392719_1491204439457_log.csv`

Sel setup di notebook mengunduhnya otomatis. Untuk unduh manual: ambil dari Kaggle, lalu simpan sebagai `data/paysim.csv`. File ini terlalu besar untuk GitHub (batas 100 MB), jadi **jangan di-commit**; cukup cantumkan link Kaggle di atas.

## Cara menjalankan

### Opsi A — Google Colab (paling mudah, tidak perlu instal apa pun)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Schweinz/Tugas-Ahkir-Big-Data-AI/blob/main/fraud_detection_pyspark.ipynb)

1. Klik tombol **Open in Colab** di atas (atau buka https://colab.research.google.com → tab *GitHub* → tempel URL repo ini → pilih `fraud_detection_pyspark.ipynb`).
2. Pilih **Runtime → Run all**.

Sel *0. Setup Lingkungan* otomatis menginstal PySpark dan memastikan Java tersedia; sel *2. Memuat Data* otomatis mengunduh dataset PaySim ke `data/paysim.csv` bila belum ada — dari Kaggle, atau dari salinan file yang sama di GitHub bila Kaggle meminta login (checksum SHA-256 dicek agar identik dengan file asli). Tidak perlu upload apa pun.

Seluruh notebook selesai dalam ±25–30 menit di Colab gratis; bagian paling lama adalah pelatihan Random Forest dan GBT. Grafik dan hasil tersimpan di folder `figures/` dan `results/` pada panel *Files* Colab. Sel terakhir (*11. Unduh Semua Hasil*) membungkus keduanya menjadi `hasil_fraud_detection.zip` dan langsung mengunduhnya ke komputer (izinkan download jika browser bertanya). File di Colab hilang saat runtime dimatikan.

### Opsi B — Komputer lokal

Prasyarat: **Python 3.9+** dan **Java 8/11/17** (Spark membutuhkan Java; cek dengan `java -version`).

```bash
git clone https://github.com/Schweinz/Tugas-Ahkir-Big-Data-AI.git
cd Tugas-Ahkir-Big-Data-AI
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# letakkan CSV PaySim di data/paysim.csv
jupyter notebook fraud_detection_pyspark.ipynb
```

Atau jalankan versi skrip: `python fraud_detection_pyspark.py`.

Notebook memakai `spark.driver.memory = 5g`. Jika RAM komputer Anda kurang dari 8 GB, turunkan nilai itu di sel *Setup Spark Session* (misalnya `"3g"`).

### Opsi C — Klaster Spark / Databricks

Ganti `.master("local[*]")` pada sel setup dengan alamat klaster (atau hapus baris itu di Databricks), dan arahkan `DATA_CSV` ke lokasi data di HDFS/S3/DBFS. Kode lainnya tidak perlu diubah.

## Alur notebook

| Bagian | Isi |
| --- | --- |
| 1. Setup | Membuat SparkSession |
| 2. Load data | CSV → Spark DataFrame dengan skema eksplisit → disimpan sebagai Parquet (dipartisi per `type`) |
| 3. Kualitas data | Cek null, duplikat, nilai negatif, statistik deskriptif |
| 4. EDA | Distribusi kelas, fraud per jenis transaksi, nominal, pola jam, anomali saldo, evaluasi aturan `isFlaggedFraud` |
| 5. Preprocessing | Filter TRANSFER & CASH_OUT, feature engineering (errorBalance, hour, rasio, flag), log transform, one-hot, standardisasi |
| 6. Pelatihan | Split 80/20, class weighting, Logistic Regression / Random Forest / GBT dalam Spark ML Pipeline |
| 7. Evaluasi | AUC-ROC, AUC-PR, precision, recall, F1, confusion matrix, kurva ROC & PR, analisis threshold |
| 8. Interpretasi | Feature importance, koefisien LR, perbandingan dengan/tanpa feature engineering |
| 9. Simpan | Metrik ke `results/`, model terbaik ke `results/best_model` |

## Output

- `figures/01_…png` s.d. `figures/10_…png` — semua grafik untuk laporan.
- `results/model_metrics.csv` — metrik semua model.
- `results/threshold_analysis.csv` — precision/recall model terbaik di berbagai threshold.
- `results/feature_importance.csv`, `results/lr_coefficients.csv` — interpretasi model.
- `results/summary.json` — ringkasan angka penting dari EDA dan pemodelan.
- `results/best_model/` — Spark PipelineModel yang bisa dimuat ulang:

  ```python
  from pyspark.ml import PipelineModel
  model = PipelineModel.load("results/best_model")
  ```

## Teknologi

Apache Spark 3.5 (PySpark, Spark SQL, MLlib), Parquet, pandas, Matplotlib, Seaborn, scikit-learn (hanya untuk menggambar kurva ROC/PR).
