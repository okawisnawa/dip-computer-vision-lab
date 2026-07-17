# Digital Image Processing & Computer Vision Laboratory
## `dip-computer-vision-lab`

[![Platform Linux](https://img.shields.io/badge/Platform-RHEL_10-red.svg?logo=redhat&logoColor=white)](https://www.redhat.com/)
[![Python Version](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green.svg?logo=opencv&logoColor=white)](https://opencv.org/)
[![Framework](https://img.shields.io/badge/Framework-TensorFlow%20%7C%20PyTorch-orange.svg)](https://pytorch.org/)

Repository ini dirancang sebagai panduan praktikum, media eksperimen mandiri, dan basis pembelajaran untuk mata kuliah **Digital Image Processing (DIP) / Pengolahan Citra Digital (PCD)** serta **Computer Vision (CV)**. Kode di dalam repositori ini disusun secara modular untuk melatih pemahaman konsep pemrograman terstruktur dalam riset kecerdasan buatan.

---

## Struktur Proyek

Repositori ini memisahkan secara jelas antara eksperimen cepat (*script-based experiments*) dengan arsitektur deep learning modular (*structured software engineering*).

```text
dip-computer-vision-lab/
├── .gitignore             # Pengabaian otomatis cache, data lokal, dan bobot model
├── README.md              # Dokumentasi utama laboratorium
├── requirements.txt       # Daftar dependensi modul Python
├── run.sh                 # Skrip automasi penyiapan/eksekusi
│
├── data/
│   ├── dataset/           # Tempat penyimpanan dataset (diabaikan oleh git)
│   ├── samples/           # Citra contoh untuk pengujian cepat (format png, jpg, webp)
│   └── weights/           # Folder penyimpanan bobot hasil latih model (checkpoint .pth/.h5)
│
├── experiments/           # Kumpulan skrip latihan & praktikum mandiri
│   ├── dip01-arithmetic_logic.py
│   ├── dip02-point_operations.py
│   ├── dip03-geometric_transformations.py
│   ├── dip04-neighborhood_operations.py
│   ├── dip05-image_morphology.py
│   ├── dip06-image_segmentation_watershed.py
│   ├── dip07-image_segmentation_adaptif.py
│   ├── dip08-glcm.py
│   ├── dip08-glcm_2.py
│   ├── latihan0101-cornerdetection-harris-live.py
│   ├── latihan0102-cornerdetection-shitomashi.py
│   ├── latihan0103-cornerdetection-fast.py
│   ├── latihan0104-cornerdetection-agast.py
│   ├── latihan0201-obejct-tracking.py
│   ├── latihan0301-segmentation-watersheed.py
│   └── latihan0501-cnn-tensorflow.py
│
├── scripts/               # Skrip eksekusi workflow Deep Learning (CLI-based)
│   ├── train_cnn.py       # Melatih model CNN modular
│   └── evaluate_cnn.py    # Mengevaluasi performa model terlatih
│
└── src/                   # Source code utama untuk pipeline Deep Learning
    ├── __init__.py
    ├── datasets/          # Custom Dataset Loader
    │   └── intel_dataset.py
    ├── engine/            # reusable training & evaluation loop
    │   ├── evaluator.py
    │   └── trainer.py
    └── models/            # Deklarasi arsitektur jaringan saraf
        ├── classic_cnn.py
        └── criterion.py
```

## Panduan Memulai & Persiapan Environment

Ikuti langkah-langkah di bawah ini untuk menyiapkan lingkungan kerja Anda:

### 1. Kloning Repositori
```
git clone git@github.com:okawisnawa/dip-computer-vision-lab.git
cd dip-computer-vision-lab
```
### 2. Konfigurasi Virtual Environment

Disarankan menggunakan `virtualenv` untuk mengisolasi paket pustaka:
```
# Membuat virtual environment
python3 -m venv .venv

# Mengaktifkan virtual environment
source .venv/bin/activate
```

### 3. Pemasangan Pustaka (Requirements)
```
pip install --upgrade pip
pip install -r requirements.txt
```

## Cara Menjalankan Praktikum
### Kategori A: Eksperimen PCD Klasik

Eksperimen klasik berjalan menggunakan pustaka OpenCV dan Matplotlib secara interaktif.
- Menjalankan Deteksi Sudut Real-time (Harris Corner):
	```
	python experiments/latihan0101-cornerdetection-harris-live.py
	```
- Ekstraksi Fitur Tekstur (GLCM):
	```
	python experiments/dip08-glcm.py
	```
### Kategori B: Pelatihan Model Deep Learning (Modular CNN)

Proses eksekusi dikendalikan secara modular menggunakan skrip di dalam folder `scripts/`.
**Melatih Model Classic CNN:**
```
python scripts/train_cnn.py --data_dir data/dataset/your_dataset --epochs 15 --batch_size 32
```
**Mengevaluasi Performa Model:**
```
python scripts/evaluate_cnn.py --weights data/weights/classic_cnn_best.pth --test_dir data/dataset/your_dataset/test
```

## Panduan Kontribusi & Kebijakan Repositori
Untuk menjaga kerapian dan keamanan repositori:
1. Proteksi Data Sensitif: Jangan pernah melakukan commit pada dataset mentah berskala besar maupun file bobot model (.pth, .onnx, .h5). Gunakan direktori yang sudah terdaftar di .gitignore (data/dataset/ dan data/weights/).
2. Modularisasi: Eksperimen cepat silakan diletakkan pada folder experiments/. Jika Anda menambahkan model baru, deklarasikan arsitekturnya di dalam folder src/models/.

## Lisensi
Proyek ini dilisensikan di bawah MIT License, bebas digunakan untuk keperluan akademik, pengajaran, dan riset non-komersial.

Maintained by I Putu Oka Wisnawa.