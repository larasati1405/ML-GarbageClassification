# Catatan preprocessing model 10 kelas

Model terbaik: mobilenetv2
- Input: RGB 224x224, float32 0..255.
- Jangan bagi 255 atau normalisasi ulang.
- Resize: pertahankan rasio dan padding putih.
- Output: softmax 10 kelas sesuai models/labels_10.json.
- Pemetaan 10 ke 5: configs/class_mapping_10_to_5.json.
