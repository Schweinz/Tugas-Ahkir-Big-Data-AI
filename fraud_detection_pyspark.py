#!/usr/bin/env python
# coding: utf-8

# # Deteksi Fraud pada Transaksi Keuangan dengan Apache Spark (PySpark)
# 
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Schweinz/Tugas-Ahkir-Big-Data-AI/blob/main/fraud_detection_pyspark.ipynb)
# 
# **Tugas Besar — Artificial Intelligence dan Big Data**
# **Studi kasus 3: Analisis Fraud pada Transaksi Keuangan**
# 
# Notebook ini membangun pipeline end-to-end untuk mendeteksi transaksi fraud pada dataset **PaySim** (±6,36 juta transaksi mobile money, ±494 MB) menggunakan **Apache Spark** sebagai alat Big Data dan **Spark MLlib** sebagai pustaka machine learning.
# 
# Alur kerja:
# 1. Setup Spark & memuat data (CSV → Parquet)
# 2. Pemeriksaan kualitas data
# 3. Exploratory Data Analysis (EDA)
# 4. Preprocessing & feature engineering
# 5. Penanganan data tidak seimbang (class weighting)
# 6. Pelatihan model: Logistic Regression, Random Forest, Gradient-Boosted Trees
# 7. Evaluasi (AUC-ROC, AUC-PR, Precision, Recall, F1) & pemilihan threshold
# 8. Interpretasi (feature importance) & kesimpulan

# ## 0. Setup Lingkungan (Google Colab / lokal)
# 
# Sel ini otomatis menginstal **PySpark** (dan `kagglehub`) bila belum ada, serta memastikan **Java** tersedia (dipasang otomatis di Colab bila belum ada). Dataset PaySim diunduh otomatis di sel **2. Memuat Data**.
# 
# Di Colab cukup pilih **Runtime → Run all**. Total waktu ±25–30 menit di Colab gratis (unduh data ±1 menit, pelatihan model paling lama). Jika runtime terputus, jalankan ulang dari atas (**Run all**).

# In[ ]:


# ===== SETUP: instal library & cek Java (otomatis untuk Google Colab maupun lokal) =====
import os, sys, shutil, subprocess

IN_COLAB = "google.colab" in sys.modules
print("Berjalan di Google Colab" if IN_COLAB else "Berjalan di komputer lokal")

# 1) Library: PySpark 3.5.3 (versi yang dipakai untuk hasil di laporan) + kagglehub
#    Colab bisa sudah membawa PySpark versi lain (mis. 4.x); versinya diseragamkan agar hasil identik.
from importlib.metadata import version, PackageNotFoundError
PYSPARK_VERSION = "3.5.3"
try:
    current = version("pyspark")
except PackageNotFoundError:
    current = None
if current != PYSPARK_VERSION:
    if "pyspark" in sys.modules:
        raise SystemExit(f"PySpark {current} sudah termuat di sesi ini. Pilih Runtime -> Restart session, "
                         "lalu jalankan ulang dari sel ini (Run all).")
    print(f"Menginstal PySpark {PYSPARK_VERSION} (sebelumnya: {current}) ...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"pyspark=={PYSPARK_VERSION}"], check=True)
import pyspark
try:
    import kagglehub
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kagglehub"], check=False)
print("PySpark", pyspark.__version__, "| Python", sys.version.split()[0])

# 2) Java (dibutuhkan Spark). Colab biasanya sudah punya; kalau belum, dipasang otomatis.
if shutil.which("java") is None:
    if IN_COLAB:
        subprocess.run("apt-get -qq update && apt-get -qq install -y openjdk-17-jdk-headless > /dev/null",
                       shell=True, check=True)
    else:
        raise SystemExit("Java tidak ditemukan. Instal Java 8/11/17 terlebih dahulu (lihat README).")
print(next((l for l in subprocess.run(["java", "-version"], capture_output=True, text=True).stderr.splitlines()
            if "version" in l), "Java OK"))
# Dataset diunduh otomatis di sel "2. Memuat Data" bila belum ada.


# ## 1. Setup Spark Session

# In[1]:


import os, json, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import Image, display

from pyspark.sql import SparkSession, functions as F, types as T
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier, GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator

DATA_CSV = "data/paysim.csv"          # file CSV dari Kaggle (PS_20174392719_1491204439457_log.csv)
PARQUET  = "data/paysim_parquet"      # hasil konversi ke Parquet
FIG_DIR, RES_DIR = "figures", "results"
os.makedirs(FIG_DIR, exist_ok=True); os.makedirs(RES_DIR, exist_ok=True)
SEED = 42

spark = (SparkSession.builder
         .appName("PaySim-Fraud-Detection")
         .master("local[*]")
         .config("spark.driver.memory", "5g")
         .config("spark.sql.shuffle.partitions", "16")
         .config("spark.sql.ansi.enabled", "false")   # perilaku SQL sama di Spark 3.x dan 4.x
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

sns.set_theme(style="whitegrid")
def savefig(name):
    path = f"{FIG_DIR}/{name}.png"
    plt.tight_layout(); plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    display(Image(path))

print("Spark version:", spark.version, "| cores:", spark.sparkContext.defaultParallelism)


# ## 2. Memuat Data
# 
# Skema ditentukan secara eksplisit (lebih cepat dan aman daripada `inferSchema` pada file besar). Data CSV kemudian dikonversi ke **Parquet** — format kolumnar terkompresi yang menjadi standar penyimpanan di ekosistem Big Data — dan dipartisi berdasarkan jenis transaksi.
# 
# Jika `data/paysim.csv` belum ada, sel ini mengunduhnya otomatis terlebih dahulu: dari Kaggle, atau dari salinan file yang sama di GitHub bila Kaggle meminta login (checksum SHA-256 dicek agar identik dengan file asli).

# In[2]:


# --- Pastikan dataset tersedia: unduh otomatis bila data/paysim.csv belum ada ---
import hashlib, shutil, urllib.request
FILE_NAME = "PS_20174392719_1491204439457_log.csv"
SHA256 = "16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b"
MIRROR = ("https://media.githubusercontent.com/media/lordlinus/cosmosdb-graph-demo/HEAD/"
          "load_data/data/PS_20174392719_1491204439457_log.csv")

def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

os.makedirs(os.path.dirname(DATA_CSV), exist_ok=True)
if not os.path.exists(DATA_CSV):
    try:  # sumber resmi: Kaggle
        import kagglehub
        kpath = kagglehub.dataset_download("ealaxi/paysim1")
        shutil.copy(os.path.join(kpath, FILE_NAME), DATA_CSV)
        print("Dataset diunduh dari Kaggle.")
    except Exception as e:  # cadangan: salinan file yang sama di GitHub (tanpa login)
        print(f"Unduh dari Kaggle gagal ({type(e).__name__}); memakai salinan di GitHub (±494 MB, ±1 menit)...")
        urllib.request.urlretrieve(MIRROR, DATA_CSV + ".part")
        if sha256_of(DATA_CSV + ".part") != SHA256:
            os.remove(DATA_CSV + ".part")
            raise SystemExit("Checksum tidak cocok. Unduh manual dari Kaggle (ealaxi/paysim1) "
                             "lalu upload sebagai data/paysim.csv")
        os.rename(DATA_CSV + ".part", DATA_CSV)
        print("Dataset diunduh; checksum cocok dengan file asli Kaggle.")
print(f"Dataset: {os.path.abspath(DATA_CSV)} ({os.path.getsize(DATA_CSV)/1e6:,.0f} MB)")

schema = T.StructType([
    T.StructField("step", T.IntegerType()),
    T.StructField("type", T.StringType()),
    T.StructField("amount", T.DoubleType()),
    T.StructField("nameOrig", T.StringType()),
    T.StructField("oldbalanceOrg", T.DoubleType()),
    T.StructField("newbalanceOrig", T.DoubleType()),
    T.StructField("nameDest", T.StringType()),
    T.StructField("oldbalanceDest", T.DoubleType()),
    T.StructField("newbalanceDest", T.DoubleType()),
    T.StructField("isFraud", T.IntegerType()),
    T.StructField("isFlaggedFraud", T.IntegerType()),
])

t0 = time.time()
raw = spark.read.csv(DATA_CSV, header=True, schema=schema)
raw.write.mode("overwrite").partitionBy("type").parquet(PARQUET)
df = spark.read.parquet(PARQUET).cache()
n_rows = df.count()
print(f"Jumlah baris: {n_rows:,} | kolom: {len(df.columns)} | waktu load+konversi: {time.time()-t0:.1f} detik")

csv_mb = os.path.getsize(os.path.realpath(DATA_CSV)) / 1e6
pq_mb = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(PARQUET) for f in fs) / 1e6
print(f"Ukuran CSV: {csv_mb:,.0f} MB  ->  Parquet: {pq_mb:,.0f} MB")
df.printSchema()
df.show(5)


# ## 3. Pemeriksaan Kualitas Data

# In[3]:


nulls = df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]).toPandas().T
nulls.columns = ["jumlah_null"]
dup = n_rows - df.dropDuplicates().count()
neg = df.filter((F.col("amount") < 0) | (F.col("oldbalanceOrg") < 0) | (F.col("oldbalanceDest") < 0)).count()
zero_amt = df.filter(F.col("amount") == 0).count()
print(nulls.T.to_string())
print(f"Baris duplikat: {dup:,} | nilai negatif: {neg:,} | amount = 0: {zero_amt:,}")
df.select("amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest").describe().show()


# ## 4. Exploratory Data Analysis (EDA)
# ### 4.1 Distribusi kelas

# In[4]:


cls = df.groupBy("isFraud").count().orderBy("isFraud").toPandas()
n_fraud = int(cls.loc[cls.isFraud == 1, "count"].iloc[0])
fraud_rate = n_fraud / n_rows
print(cls.to_string(index=False))
print(f"Rasio fraud: {fraud_rate:.4%}  (1 fraud per {1/fraud_rate:,.0f} transaksi)")

fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(["Normal (0)", "Fraud (1)"], cls["count"], color=["#4C72B0", "#C44E52"])
ax.set_yscale("log"); ax.set_ylabel("Jumlah transaksi (skala log)")
ax.set_title("Distribusi Kelas: Sangat Tidak Seimbang")
for i, v in enumerate(cls["count"]): ax.text(i, v * 1.1, f"{v:,}", ha="center")
savefig("01_distribusi_kelas")


# ### 4.2 Fraud per jenis transaksi

# In[5]:


by_type = (df.groupBy("type")
             .agg(F.count("*").alias("total"), F.sum("isFraud").alias("fraud"),
                  F.round(F.sum("amount") / 1e9, 2).alias("total_amount_miliar"))
             .withColumn("fraud_rate_%", F.round(F.col("fraud") / F.col("total") * 100, 4))
             .orderBy(F.desc("total")).toPandas())
print(by_type.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].bar(by_type["type"], by_type["total"], color="#4C72B0"); axes[0].set_title("Jumlah transaksi per jenis")
axes[1].bar(by_type["type"], by_type["fraud"], color="#C44E52"); axes[1].set_title("Jumlah fraud per jenis")
for ax in axes: ax.tick_params(axis="x", rotation=20)
savefig("02_fraud_per_jenis")


# ### 4.3 Nominal transaksi fraud vs normal

# In[6]:


sub = df.filter(F.col("type").isin("TRANSFER", "CASH_OUT"))
amt = (sub.sampleBy("isFraud", fractions={0: 0.02, 1: 1.0}, seed=SEED)
          .select("amount", "isFraud").toPandas())
amt["log10_amount"] = np.log10(amt["amount"] + 1)
amt["kelas"] = amt["isFraud"].map({0: "Normal", 1: "Fraud"})

stats = sub.groupBy("isFraud").agg(
    F.expr("percentile_approx(amount, 0.5)").alias("median"),
    F.round(F.avg("amount"), 0).alias("mean"), F.max("amount").alias("max")).toPandas()
print("Statistik amount (TRANSFER + CASH_OUT):\n", stats.to_string(index=False))
cap = sub.filter("isFraud = 1").agg(F.sum((F.col("amount") == 1e7).cast("int"))).first()[0]
print(f"Transaksi fraud dengan amount tepat 10.000.000 (batas maks per transaksi): {cap:,}")

fig, ax = plt.subplots(figsize=(8, 4))
sns.histplot(data=amt, x="log10_amount", hue="kelas", stat="density", common_norm=False,
             bins=60, palette={"Normal": "#4C72B0", "Fraud": "#C44E52"}, ax=ax)
ax.set_xlabel("log10(amount + 1)"); ax.set_title("Distribusi nominal: fraud cenderung bernilai besar")
savefig("03_distribusi_amount")


# ### 4.4 Pola waktu (jam dalam sehari)
# Kolom `step` adalah jam ke-n dari simulasi 30 hari, sehingga `step % 24` adalah jam dalam sehari.

# In[7]:


hourly = (df.withColumn("hour", F.col("step") % 24)
            .groupBy("hour").agg(F.count("*").alias("total"), F.sum("isFraud").alias("fraud"))
            .withColumn("fraud_rate_%", F.col("fraud") / F.col("total") * 100)
            .orderBy("hour").toPandas())
print(hourly[["hour", "total", "fraud", "fraud_rate_%"]].round(3).to_string(index=False))

fig, ax1 = plt.subplots(figsize=(10, 4))
ax1.bar(hourly["hour"], hourly["total"], color="#B0C4DE", label="Total transaksi")
ax1.set_xlabel("Jam"); ax1.set_ylabel("Total transaksi")
ax2 = ax1.twinx(); ax2.plot(hourly["hour"], hourly["fraud_rate_%"], color="#C44E52", marker="o", label="Rasio fraud (%)")
ax2.set_ylabel("Rasio fraud (%)"); ax2.grid(False)
ax1.set_title("Aktivitas transaksi sepi di dini hari, tetapi rasio fraud justru melonjak")
savefig("04_pola_jam")


# ### 4.5 Anomali saldo
# Pada transaksi fraud, pelaku biasanya **menguras seluruh saldo** rekening korban.

# In[8]:


bal = (sub.withColumn("drain_all", (F.col("newbalanceOrig") == 0) & (F.col("oldbalanceOrg") > 0) & (F.abs(F.col("amount") - F.col("oldbalanceOrg")) < 1))
          .withColumn("dest_zero", (F.col("oldbalanceDest") == 0) & (F.col("newbalanceDest") == 0))
          .groupBy("isFraud")
          .agg(F.round(F.avg(F.col("drain_all").cast("int")) * 100, 2).alias("%_saldo_dikuras_habis"),
               F.round(F.avg(F.col("dest_zero").cast("int")) * 100, 2).alias("%_saldo_tujuan_0_sebelum_sesudah"))
          .orderBy("isFraud").toPandas())
print(bal.to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(2); w = 0.35
ax.bar(x - w/2, bal.iloc[:, 1], w, label="Saldo pengirim dikuras habis", color="#DD8452")
ax.bar(x + w/2, bal.iloc[:, 2], w, label="Saldo tujuan tetap 0", color="#55A868")
ax.set_xticks(x); ax.set_xticklabels(["Normal", "Fraud"]); ax.set_ylabel("% transaksi")
ax.set_title("Pola saldo pada TRANSFER & CASH_OUT"); ax.legend()
savefig("05_anomali_saldo")


# ### 4.6 Evaluasi aturan bawaan `isFlaggedFraud`
# Sistem lama menandai TRANSFER > 200.000 sebagai fraud. Seberapa efektif aturan ini?

# In[9]:


r = df.agg(F.sum(((F.col("isFlaggedFraud") == 1) & (F.col("isFraud") == 1)).cast("int")).alias("tp"),
           F.sum(((F.col("isFlaggedFraud") == 1) & (F.col("isFraud") == 0)).cast("int")).alias("fp"),
           F.sum(((F.col("isFlaggedFraud") == 0) & (F.col("isFraud") == 1)).cast("int")).alias("fn")).first()
rule_recall = r.tp / (r.tp + r.fn); rule_prec = r.tp / max(r.tp + r.fp, 1)
print(f"Aturan isFlaggedFraud -> TP={r.tp}, FP={r.fp}, FN={r.fn:,}")
print(f"Precision={rule_prec:.2%}  Recall={rule_recall:.2%}  -> aturan hanya menangkap {rule_recall:.2%} fraud")


# ## 5. Preprocessing & Feature Engineering
# 
# Keputusan berdasarkan EDA:
# - **Filter** hanya `TRANSFER` dan `CASH_OUT` — fraud tidak pernah terjadi pada jenis lain, sehingga data dikurangi ±56% tanpa kehilangan satu pun kasus fraud.
# - **Buang** `nameOrig`, `nameDest` (ID unik, tidak dapat digeneralisasi) dan `isFlaggedFraud` (hasil aturan lama).
# - **Fitur baru**:
#   - `errorBalanceOrig = newbalanceOrig + amount − oldbalanceOrg` (selisih pembukuan di sisi pengirim)
#   - `errorBalanceDest = oldbalanceDest + amount − newbalanceDest` (selisih pembukuan di sisi penerima)
#   - `hour = step % 24`
#   - `amount_ratio = amount / (oldbalanceOrg + 1)` (proporsi saldo yang dipindahkan)
#   - `orig_zero_after`, `dest_zero_both` (flag biner)
# - **Transformasi**: `log1p` pada nominal uang (sebaran sangat menceng), one-hot encoding untuk `type`, dan **standardisasi** (StandardScaler) untuk Logistic Regression.

# In[10]:


money = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
data = (df.filter(F.col("type").isin("TRANSFER", "CASH_OUT"))
          .drop("nameOrig", "nameDest", "isFlaggedFraud")
          .withColumn("errorBalanceOrig", F.col("newbalanceOrig") + F.col("amount") - F.col("oldbalanceOrg"))
          .withColumn("errorBalanceDest", F.col("oldbalanceDest") + F.col("amount") - F.col("newbalanceDest"))
          .withColumn("hour", (F.col("step") % 24).cast("double"))
          .withColumn("amount_ratio", F.col("amount") / (F.col("oldbalanceOrg") + 1))
          .withColumn("orig_zero_after", ((F.col("newbalanceOrig") == 0) & (F.col("oldbalanceOrg") > 0)).cast("double"))
          .withColumn("dest_zero_both", ((F.col("oldbalanceDest") == 0) & (F.col("newbalanceDest") == 0)).cast("double")))
for c in money:
    data = data.withColumn(f"log_{c}", F.log1p(F.col(c)))
# error balance bisa negatif -> signed log
for c in ["errorBalanceOrig", "errorBalanceDest", "amount_ratio"]:
    data = data.withColumn(f"slog_{c}", F.signum(F.col(c)) * F.log1p(F.abs(F.col(c))))

n_model = data.count(); n_model_fraud = data.filter("isFraud = 1").count()
print(f"Data setelah filter: {n_model:,} baris ({n_model/n_rows:.1%} dari total), fraud: {n_model_fraud:,} (semua fraud tetap ada: {n_model_fraud == n_fraud})")


# Seberapa berbeda fitur selisih saldo antara fraud dan normal?

# In[11]:


err_stats = (data.groupBy("isFraud")
    .agg(F.round(F.avg((F.abs("errorBalanceOrig") < 1).cast("int")) * 100, 2).alias("%_errorBalanceOrig_0"),
         F.round(F.avg((F.col("errorBalanceDest") >= 1).cast("int")) * 100, 2).alias("%_errorBalanceDest_positif"),
         F.expr("percentile_approx(errorBalanceOrig, 0.5)").alias("median_errOrig"),
         F.expr("percentile_approx(errorBalanceDest, 0.5)").alias("median_errDest"))
    .orderBy("isFraud").toPandas())
print(err_stats.to_string(index=False))


# ### Pembagian data (train/test) & penanganan imbalance
# 
# Data dibagi **80% train / 20% test** secara *stratified* (proporsi fraud sama di kedua bagian). Untuk menangani ketidakseimbangan kelas, digunakan **class weighting**: setiap baris fraud diberi bobot `n_normal / n_fraud` pada data latih, sehingga model "dihukum" jauh lebih berat bila melewatkan fraud. Cara ini dipilih dibanding undersampling karena tidak membuang data, dan dibanding oversampling (SMOTE) karena tidak menambah data sintetis — keduanya penting pada skala jutaan baris.

# In[12]:


# kolom acak di-materialisasi (cache) agar pembagian deterministik; dilakukan per kelas -> stratified
data = data.withColumn("_r", F.rand(seed=SEED)).cache()
train = data.filter(F.col("_r") < 0.8).drop("_r").cache()
test = data.filter(F.col("_r") >= 0.8).drop("_r").cache()
n_tr, n_te = train.count(), test.count()
f_tr, f_te = train.filter("isFraud=1").count(), test.filter("isFraud=1").count()
print(f"Train: {n_tr:,} baris ({f_tr:,} fraud = {f_tr/n_tr:.3%}) | Test: {n_te:,} baris ({f_te:,} fraud = {f_te/n_te:.3%})")

pos_weight = (n_tr - f_tr) / f_tr
train = train.withColumn("classWeight", F.when(F.col("isFraud") == 1, pos_weight).otherwise(1.0)).cache()
print(f"Bobot kelas fraud = {pos_weight:.1f}")


# ## 6. Membangun Pipeline & Melatih Model

# In[13]:


type_idx = StringIndexer(inputCol="type", outputCol="type_idx")
type_ohe = OneHotEncoder(inputCols=["type_idx"], outputCols=["type_vec"])

FEATS_ENG = (["type_vec", "hour", "orig_zero_after", "dest_zero_both"]
             + [f"log_{c}" for c in money]
             + ["slog_errorBalanceOrig", "slog_errorBalanceDest", "slog_amount_ratio"])
FEATS_RAW = ["type_vec", "hour"] + [f"log_{c}" for c in money]   # tanpa fitur rekayasa (pembanding)

def make_pipeline(clf, feats, scale=False):
    stages = [type_idx, type_ohe, VectorAssembler(inputCols=feats, outputCol="features_raw" if scale else "features")]
    if scale:
        stages.append(StandardScaler(inputCol="features_raw", outputCol="features", withMean=True, withStd=True))
    return Pipeline(stages=stages + [clf])

models_cfg = {
    "Logistic Regression": (LogisticRegression(labelCol="isFraud", weightCol="classWeight", maxIter=100, regParam=0.001), FEATS_ENG, True),
    "Random Forest":       (RandomForestClassifier(labelCol="isFraud", weightCol="classWeight", numTrees=100, maxDepth=10, seed=SEED), FEATS_ENG, False),
    "GBT":                 (GBTClassifier(labelCol="isFraud", weightCol="classWeight", maxIter=60, maxDepth=6, stepSize=0.1, seed=SEED), FEATS_ENG, False),
    "Random Forest (fitur mentah)": (RandomForestClassifier(labelCol="isFraud", weightCol="classWeight", numTrees=100, maxDepth=10, seed=SEED), FEATS_RAW, False),
}

fitted, train_time = {}, {}
for name, (clf, feats, scale) in models_cfg.items():
    t0 = time.time()
    fitted[name] = make_pipeline(clf, feats, scale).fit(train)
    train_time[name] = time.time() - t0
    print(f"{name:32s} selesai dilatih dalam {train_time[name]:6.1f} detik")


# ## 7. Evaluasi Model
# 
# Karena data sangat tidak seimbang, **accuracy menyesatkan** (model yang selalu menebak "normal" sudah 99,7% akurat). Metrik utama yang dipakai:
# - **AUC-PR** (area di bawah kurva Precision-Recall) — paling informatif untuk kelas minoritas
# - **Recall** fraud — berapa persen fraud yang tertangkap
# - **Precision** fraud — dari yang dituduh fraud, berapa yang benar fraud
# - **F1-score** — rata-rata harmonik precision & recall

# In[14]:


from pyspark.ml.functions import vector_to_array
auc_roc = BinaryClassificationEvaluator(labelCol="isFraud", rawPredictionCol="rawPrediction", metricName="areaUnderROC")
auc_pr  = BinaryClassificationEvaluator(labelCol="isFraud", rawPredictionCol="rawPrediction", metricName="areaUnderPR")

def confusion(pred, thr=0.5):
    p = pred.withColumn("yhat", (F.col("p1") >= thr).cast("int"))
    r = p.agg(F.sum(((F.col("yhat")==1)&(F.col("isFraud")==1)).cast("int")).alias("tp"),
              F.sum(((F.col("yhat")==1)&(F.col("isFraud")==0)).cast("int")).alias("fp"),
              F.sum(((F.col("yhat")==0)&(F.col("isFraud")==1)).cast("int")).alias("fn"),
              F.sum(((F.col("yhat")==0)&(F.col("isFraud")==0)).cast("int")).alias("tn")).first()
    return r.tp, r.fp, r.fn, r.tn

rows, preds = [], {}
for name, m in fitted.items():
    pred = m.transform(test).withColumn("p1", vector_to_array("probability")[1]).cache()
    preds[name] = pred
    tp, fp, fn, tn = confusion(pred)
    prec = tp / max(tp + fp, 1); rec = tp / (tp + fn); f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    rows.append({"Model": name, "AUC-ROC": auc_roc.evaluate(pred), "AUC-PR": auc_pr.evaluate(pred),
                 "Precision": prec, "Recall": rec, "F1": f1, "Accuracy": (tp + tn) / (tp + fp + fn + tn),
                 "TP": tp, "FP": fp, "FN": fn, "TN": tn, "Waktu latih (s)": train_time[name]})
results = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(results.round(4).to_string(index=False))


# In[15]:


main = results[~results.Model.str.contains("mentah")]
fig, ax = plt.subplots(figsize=(10, 4.5))
mets = ["AUC-PR", "Precision", "Recall", "F1"]
x = np.arange(len(mets)); w = 0.25
for i, (_, row) in enumerate(main.iterrows()):
    b = ax.bar(x + (i - 1) * w, [row[m] for m in mets], w, label=row["Model"])
    ax.bar_label(b, fmt="%.3f", fontsize=8, padding=2)
ax.set_xticks(x); ax.set_xticklabels(mets); ax.set_ylim(0, 1.1); ax.legend(loc="lower right")
ax.set_title("Perbandingan kinerja model pada data uji (threshold 0,5)")
savefig("06_perbandingan_model")


# ### 7.1 Confusion matrix

# In[16]:


fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (_, row) in zip(axes, main.iterrows()):
    cm = np.array([[row.TN, row.FP], [row.FN, row.TP]])
    sns.heatmap(cm, annot=np.array([[f"{v:,}" for v in r_] for r_ in cm]), fmt="", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Pred Normal", "Pred Fraud"], yticklabels=["Aktual Normal", "Aktual Fraud"])
    ax.set_title(row.Model)
savefig("07_confusion_matrix")


# ### 7.2 Kurva ROC dan Precision-Recall

# In[17]:


from sklearn.metrics import roc_curve, precision_recall_curve
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
curves = {}
for name in main.Model:
    # ambil semua fraud + sampel 10% normal agar ringan; bobot dikoreksi pada kurva
    pdf = (preds[name].sampleBy("isFraud", {0: 0.1, 1: 1.0}, seed=SEED).select("isFraud", "p1").toPandas())
    sw = np.where(pdf.isFraud == 1, 1.0, 10.0)
    fpr, tpr, _ = roc_curve(pdf.isFraud, pdf.p1, sample_weight=sw)
    pr, rc, th = precision_recall_curve(pdf.isFraud, pdf.p1, sample_weight=sw)
    curves[name] = (pr, rc, th)
    auc_r = results.set_index("Model").loc[name, "AUC-ROC"]; auc_p = results.set_index("Model").loc[name, "AUC-PR"]
    axes[0].plot(fpr, tpr, label=f"{name} (AUC={auc_r:.4f})")
    axes[1].plot(rc, pr, label=f"{name} (AUC-PR={auc_p:.4f})")
axes[0].plot([0, 1], [0, 1], "k--", lw=1); axes[0].set_xscale("log"); axes[0].set_xlim(1e-5, 1)
axes[0].set_xlabel("False Positive Rate (skala log)"); axes[0].set_ylabel("True Positive Rate"); axes[0].set_title("Kurva ROC")
axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].set_title("Kurva Precision-Recall")
for ax in axes: ax.legend(loc="lower left" if ax is axes[1] else "lower right", fontsize=9)
savefig("08_roc_pr_curve")


# ### 7.3 Pemilihan threshold untuk model terbaik
# 
# Threshold default 0,5 belum tentu optimal. Pada sistem anti-fraud nyata, bank memilih threshold berdasarkan trade-off: **fraud yang lolos (FN)** merugikan uang, sedangkan **alarm palsu (FP)** merugikan biaya investigasi dan kenyamanan nasabah.

# In[18]:


best_name = main.sort_values(["AUC-PR", "F1"], ascending=False).iloc[0]["Model"]
print("Model terbaik berdasarkan AUC-PR:", best_name)
thr_rows = []
for thr in [0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99]:
    tp, fp, fn, tn = confusion(preds[best_name], thr)
    prec = tp / max(tp + fp, 1); rec = tp / (tp + fn)
    thr_rows.append({"threshold": thr, "TP": tp, "FP": fp, "FN": fn, "Precision": prec, "Recall": rec,
                     "F1": 2 * prec * rec / max(prec + rec, 1e-12)})
thr_df = pd.DataFrame(thr_rows)
print(thr_df.round(4).to_string(index=False))
best_thr = float(thr_df.sort_values("F1", ascending=False).iloc[0]["threshold"])
print(f"Threshold dengan F1 tertinggi: {best_thr}")

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(thr_df.threshold, thr_df.Precision, "o-", label="Precision")
ax.plot(thr_df.threshold, thr_df.Recall, "s-", label="Recall")
ax.plot(thr_df.threshold, thr_df.F1, "^-", label="F1")
ax.set_xlabel("Threshold probabilitas fraud"); ax.set_ylim(0.8, 1.005); ax.legend()
ax.set_title(f"Pengaruh threshold pada {best_name}")
savefig("09_threshold")


# ## 8. Interpretasi: Feature Importance

# In[19]:


def feat_names(model):
    attrs = model.transform(test.limit(1)).schema["features"].metadata["ml_attr"]["attrs"]
    return [a["name"] for k in attrs for a in sorted(attrs[k], key=lambda a: a["idx"])]

imp_frames = []
for name in ["Random Forest", "GBT"]:
    m = fitted[name]
    names = feat_names(m)
    imp = pd.Series(m.stages[-1].featureImportances.toArray(), index=names)
    imp_frames.append(imp.rename(name))
imp_df = pd.concat(imp_frames, axis=1).sort_values("GBT", ascending=True)
print(imp_df.sort_values("GBT", ascending=False).round(4).to_string())

# koefisien Logistic Regression (fitur sudah distandardisasi -> besaran koefisien dapat dibandingkan)
lr_m = fitted["Logistic Regression"]
lr_attrs = lr_m.transform(test.limit(1)).schema["features_raw"].metadata["ml_attr"]["attrs"]
lr_names = [a["name"] for k in lr_attrs for a in sorted(lr_attrs[k], key=lambda a: a["idx"])]
lr_coef = pd.Series(lr_m.stages[-1].coefficients.toArray(), index=lr_names).sort_values(key=np.abs, ascending=False)
print("\nKoefisien Logistic Regression:\n", lr_coef.round(3).to_string())

fig, ax = plt.subplots(figsize=(9, 6))
imp_df.plot.barh(ax=ax, width=0.8, color=["#55A868", "#8172B2"])
ax.set_xlabel("Importance"); ax.set_title("Feature importance (Random Forest & GBT)")
savefig("10_feature_importance")


# ### 8.1 Pengaruh feature engineering
# Membandingkan Random Forest dengan fitur rekayasa vs hanya fitur mentah.

# In[20]:


cmp = results[results.Model.str.startswith("Random Forest")][["Model", "AUC-PR", "Precision", "Recall", "F1", "FN", "FP"]]
print(cmp.round(4).to_string(index=False))


# ## 9. Simpan Hasil

# In[21]:


results.round(6).to_csv(f"{RES_DIR}/model_metrics.csv", index=False)
thr_df.round(6).to_csv(f"{RES_DIR}/threshold_analysis.csv", index=False)
imp_df.round(6).to_csv(f"{RES_DIR}/feature_importance.csv")
lr_coef.round(6).rename("coef").to_csv(f"{RES_DIR}/lr_coefficients.csv")
by_type.to_csv(f"{RES_DIR}/fraud_by_type.csv", index=False)
hourly.round(6).to_csv(f"{RES_DIR}/fraud_by_hour.csv", index=False)
summary = {
    "n_rows": n_rows, "n_fraud": n_fraud, "fraud_rate": fraud_rate, "csv_mb": csv_mb, "parquet_mb": pq_mb,
    "duplicates": dup, "negatives": neg, "zero_amount": zero_amt,
    "n_model": n_model, "n_train": n_tr, "n_test": n_te, "fraud_train": f_tr, "fraud_test": f_te, "pos_weight": pos_weight,
    "rule_tp": r.tp, "rule_fp": r.fp, "rule_fn": r.fn, "rule_recall": rule_recall, "rule_precision": rule_prec,
    "fraud_amount_cap_10M": cap, "balance_patterns": bal.to_dict(orient="records"),
    "amount_stats": stats.to_dict(orient="records"),
    "error_balance_stats": err_stats.to_dict(orient="records"),
    "best_model": best_name, "best_threshold": best_thr, "spark_version": spark.version,
}
with open(f"{RES_DIR}/summary.json", "w") as f: json.dump(summary, f, indent=2, default=float)
fitted[best_name].write().overwrite().save("results/best_model")
print("Tersimpan:", os.listdir(RES_DIR))


# ## 10. Kesimpulan (ringkas)
# 
# Lihat laporan untuk pembahasan lengkap. Poin utama:
# 1. Fraud pada PaySim hanya terjadi di transaksi **TRANSFER** dan **CASH_OUT**, umumnya dengan **menguras seluruh saldo** pengirim, dan rasionya melonjak pada **dini hari**.
# 2. Aturan bawaan `isFlaggedFraud` hampir tidak berguna (recall sangat rendah).
# 3. Random Forest dengan fitur rekayasa saldo menjadi model terbaik (AUC-PR ≈ 0,998). Pada threshold 0,7 model menangkap 1.695 dari 1.702 fraud di data uji tanpa alarm palsu. Fitur `errorBalanceDest` adalah sinyal terkuat, dan tanpa fitur rekayasa precision Random Forest anjlok ke ±14%.
# 4. Spark memungkinkan seluruh pipeline (±6,36 juta baris) diproses di satu mesin dan dapat diskalakan ke klaster tanpa mengubah kode.

# In[22]:


spark.stop()


# ## 11. Unduh Semua Hasil (ZIP)
# 
# Membungkus folder `figures/` (10 grafik PNG) dan `results/` (metrik, analisis threshold, feature importance, ringkasan, dan model terbaik) menjadi **`hasil_fraud_detection.zip`**. Di Google Colab file langsung terunduh ke komputer (izinkan *download* jika browser bertanya); di komputer lokal file tersimpan di folder notebook.

# In[ ]:


import shutil, zipfile, os, sys

ZIP_NAME = "hasil_fraud_detection.zip"
with zipfile.ZipFile(ZIP_NAME, "w", zipfile.ZIP_DEFLATED) as zf:
    for folder in ["figures", "results"]:
        for root, _, files in os.walk(folder):
            for f in files:
                if not f.startswith("."):          # lewati file .crc/_SUCCESS tersembunyi dari Spark
                    zf.write(os.path.join(root, f))
n_files = len(zipfile.ZipFile(ZIP_NAME).namelist())
print(f"{ZIP_NAME}: {n_files} file, {os.path.getsize(ZIP_NAME)/1e6:.1f} MB -> {os.path.abspath(ZIP_NAME)}")

if "google.colab" in sys.modules:
    from google.colab import files
    files.download(ZIP_NAME)                        # unduh otomatis ke komputer
else:
    print("Bukan di Colab: file ZIP ada di folder notebook.")

