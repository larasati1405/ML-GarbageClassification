# Catatan Super Resolution untuk aplikasi

QUICK_TEST: False
Pilihan SR per skala (dipilih dengan data VAL): {2: 'fsrcnn', 3: 'fsrcnn', 4: 'espcn'}
None = tanpa SR untuk skala itu (pakai padding LANCZOS biasa), karena di val SR tidak lebih baik dari bicubic.

## Kapan SR bekerja
- SR hanya dipakai bila sisi pendek gambar < 224 piksel. Frame webcam biasa (mis. 640x480) sisi pendeknya
  sudah >= 224, jadi `enhance()` mengembalikan gambar apa adanya dan toggle SR tidak mengubah hasil.
  SR baru berpengaruh pada foto unggahan yang kecil atau crop objek yang kecil.
- Skala dipilih otomatis: yang terkecil yang membuat sisi pendek >= 224 (maksimal x4).

## Waktu SR per gambar (CPU Colab, 2 thread, input 112/75/56 px)
- espcn x2: 10.1 ms
- espcn x3: 5.6 ms
- espcn x4: 2.9 ms
- fsrcnn x2: 10.6 ms
- fsrcnn x3: 7.0 ms
- fsrcnn x4: 3.3 ms

## Cara pakai (butuh `opencv-contrib-python-headless<5`; OpenCV 5 tidak bisa membaca file .pb ini)
```python
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageOps

SR_MODEL_DIR = Path(__file__).parent / "models" / "sr"   # folder berisi file .pb; sesuaikan
CHOSEN_SR = {2: 'fsrcnn', 3: 'fsrcnn', 4: 'espcn'}
SR_CACHE = {}

def get_sr(method, s):
    if (method, s) not in SR_CACHE:
        sr = cv2.dnn_superres.DnnSuperResImpl_create()
        sr.readModel(str(SR_MODEL_DIR / f"{method.upper()}_x{s}.pb"))
        sr.setModel(method, s)
        SR_CACHE[(method, s)] = sr
    return SR_CACHE[(method, s)]

def enhance(img: Image.Image) -> Image.Image:
    short = min(img.size)
    if short >= 224:
        return img
    s = next((k for k in (2, 3, 4) if short * k >= 224), 4)
    method = CHOSEN_SR.get(s)
    if method is None:
        return img
    bgr = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR)
    out = get_sr(method, s).upsample(bgr)
    return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))

# urutan: enhance DULU, baru padding putih 224 seperti biasa
img = ImageOps.pad(enhance(Image.open(path).convert("RGB")), (224, 224),
                   method=Image.Resampling.LANCZOS, color=(255, 255, 255))
x = np.asarray(img, dtype=np.float32)[None]   # 0..255, langsung ke model
```
