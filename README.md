# ML-GarbageClassification

Proyek klasifikasi gambar sampah dengan model 10 kelas sumber dan pemetaan
hasil prediksi ke 5 kategori pemilahan.

## Alur Proyek

1. Dataset gabungan dibersihkan dan dibagi menjadi train, validation, dan test.
2. Model dilatih untuk 10 kelas sumber:
   - biological
   - battery
   - glass
   - cardboard
   - paper
   - plastic
   - metal
   - clothes
   - shoes
   - trash
3. Prediksi 10 kelas dipetakan ke:
   - organik
   - B3
   - anorganik_daur_ulang
   - anorganik_lainnya
   - residu
4. Aplikasi Streamlit menampilkan kategori akhir beserta rekomendasi pemilahan.

## Struktur Utama

```text
ML-GarbageClassification/
├── 03_super_resolution.ipynb
├── app.py
├── requirements.txt
├── configs/
│   └── class_mapping_10_to_5.json
├── datasets/
│   ├── raw/
│   └── processed/
│       ├── cleaned_original/
│       ├── images_224/
│       ├── train_224.csv
│       ├── val_224.csv
│       └── test_224.csv
├── models/
│   ├── 10_classes/
│   ├── sr/
│   ├── garbage_classifier_10.keras
│   ├── garbage_classifier_10_fp16.tflite
│   ├── garbage_classifier_10_fp32.tflite
│   ├── labels_10.json
│   └── PREPROCESSING_NOTES_10.md
├── reports/
│   ├── figures/
│   ├── models/10_classes/
│   ├── sr/
│   └── class_weights_10_summary.csv
└── scripts/
    ├── calculate_class_weight_10.py
    ├── train_10_classes.py
    └── validate_resize.py
```

Folder `datasets/raw/`, `cleaned_original/`, dan `images_224/` bersifat lokal
dan tidak perlu disimpan ke Git.

## Environment

Gunakan Python 3.10 atau lebih baru:

```bash
python -m pip install -r requirements.txt
```

## Menghitung Class Weight

```bash
python scripts/calculate_class_weight_10.py
```

Script membaca `datasets/processed/train_224.csv` dan menyimpan hasil ke:

- `datasets/processed/class_weights_10.json`
- `reports/class_weights_10_summary.csv`

## Training

```bash
python scripts/train_10_classes.py
```

Untuk pemeriksaan cepat dengan subset kecil:

```bash
python scripts/train_10_classes.py --quick-test
```

Training membandingkan MobileNetV2, EfficientNetB0, dan ResNet50V2.
Artefak final deployment adalah MobileNetV2:

- `models/garbage_classifier_10.keras`
- `models/garbage_classifier_10_fp32.tflite`
- `models/garbage_classifier_10_fp16.tflite`

Laporan perbandingan tersedia pada `reports/models/10_classes/`.

## Aplikasi Streamlit

```bash
streamlit run app.py
```

Aplikasi memuat:

- `models/garbage_classifier_10_fp16.tflite`
- `models/labels_10.json`
- `configs/class_mapping_10_to_5.json`

Model harus memiliki output softmax 10 kelas dengan urutan yang sama seperti
`models/labels_10.json`.

## Super-Resolution

Notebook `03_super_resolution.ipynb` berisi eksperimen SR dan evaluasi
PSNR/SSIM. Model SR yang dipakai aplikasi berada pada `models/sr/`.

## Dataset

Dataset sumber berasal dari:

- Mostafa Abla — Garbage Classification
- Suman Kunwar — Garbage Classification V2

Dataset gambar mentah dan hasil olahan tidak boleh diunggah ulang tanpa
memastikan izin lisensi dan hak penggunaan.
