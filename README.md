# yolo_training_husky

Custom YOLOv8 training pipeline untuk environment lab BRIN.  
Digunakan bersama project `yolo_evaluation_husky` dan `rtabmap_allinone`.

---

## Tujuan

Fine-tune YOLOv8 dari checkpoint COCO untuk mengenali objek spesifik di lab BRIN:
- `dall-e` — robot service putih besar
- `kursi` — berbagai jenis kursi lab
- `pintu` — pintu kaca dan besi
- `rak` — rak dan shelving
- *(tambahkan sesuai kebutuhan)*

Model hasil training akan menggantikan model COCO di pipeline `rtabmap_allinone`.

---

## Struktur Project

```
yolo_training_husky/
├── collect/
│   └── extract_frames_video.py   # ekstrak frame dari video ponsel
├── data/
│   ├── raw_videos/               # video mentah per objek (gitignore)
│   ├── frames/                   # hasil ekstraksi frame (gitignore)
│   └── dataset/                  # export dari Roboflow (gitignore)
├── models/
│   └── best.pt                   # hasil training (gitignore)
├── runs/                         # log training Ultralytics (gitignore)
├── train.py                      # script training utama
├── .gitignore
└── README.md
```

---

## Dependencies

```bash
pip install ultralytics opencv-python matplotlib
```

| Package | Versi minimum | Keterangan |
|---|---|---|
| ultralytics | 8.0.0 | YOLOv8 training & inference |
| opencv-python | 4.5.0 | baca video, manipulasi frame |
| matplotlib | 3.5.0 | visualisasi hasil training |
| torch | 2.0.0 | otomatis terinstall bersama ultralytics |

> **Catatan:** Untuk training, disarankan menggunakan GPU.  
> CPU (Ryzen 6600H) cukup untuk inference dan evaluasi, tapi lambat untuk training.  
> Pertimbangkan Google Colab atau Kaggle Notebooks untuk proses training.

---

## Alur Kerja

### 1. Rekam video per objek

- 1 video per objek, durasi 1–2 menit
- Gerak pelan, cover semua angle
- Simpan ke `data/raw_videos/<nama_objek>.mp4`

### 2. Ekstrak frame

```bash
python3 collect/extract_frames_video.py \
    --video data/raw_videos/dall-e.mp4 \
    --preview
```

Output: `data/frames/dall-e/` berisi PNG yang sudah difilter blur.

Parameter opsional:
- `--every 10` — ambil 1 frame setiap N frame (default: 10)
- `--blur 60` — threshold sharpness, turunkan kalau terlalu banyak yang dibuang

### 3. Anotasi di Roboflow

1. Upload folder `data/frames/<nama_objek>/` ke [Roboflow](https://roboflow.com)
2. Anotasi dengan bounding box per class
3. Export format **YOLOv8** ke `data/dataset/`

Struktur export Roboflow yang diharapkan:
```
data/dataset/
├── data.yaml
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

### 4. Training

```bash
python3 train.py
```

Atau dengan argumen custom:

```bash
python3 train.py \
    --data data/dataset/data.yaml \
    --epochs 100 \
    --batch 16 \
    --model yolov8n-seg.pt
```

Hasil training tersimpan di `runs/segment/train_<timestamp>/`.  
Model terbaik: `runs/segment/train_<timestamp>/weights/best.pt`

### 5. Deploy ke pipeline

Salin `best.pt` ke `models/best.pt`, lalu update path model di `rtabmap_allinone/run_semantic.sh`.

---

## Catatan Training

- Base model: `yolov8n-seg.pt` (nano, cepat) — ganti ke `yolov8s-seg.pt` kalau akurasi kurang
- Fine-tune dari COCO checkpoint, bukan dari scratch — tidak perlu dataset besar
- Target minimal per class: 200 gambar dengan variasi angle, jarak, dan pencahayaan
- Untuk class dengan 2 variasi (misal 2 jenis kursi), buat 2 video tapi label tetap 1 class
