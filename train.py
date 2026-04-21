"""
train.py
--------
Fine-tune YOLOv8 dari checkpoint COCO untuk environment lab BRIN.

Cara pakai:
    python3 train.py
    python3 train.py --data data/dataset/data.yaml --epochs 100 --batch 16
    python3 train.py --model yolov8s-seg.pt --epochs 150 --batch 8

Hasil training tersimpan di:
    runs/segment/train_<timestamp>/weights/best.pt
"""

import argparse
import os
from datetime import datetime
from ultralytics import YOLO


# ── Default parameter ─────────────────────────────────────────────────────────
DEFAULT_DATA    = "data/dataset/data.yaml"
DEFAULT_MODEL   = "yolov8n-seg.pt"   # ganti ke yolov8s-seg.pt untuk akurasi lebih tinggi
DEFAULT_EPOCHS  = 100
DEFAULT_BATCH   = 16                  # turunkan ke 8 kalau RAM tidak cukup
DEFAULT_IMGSZ   = 640
DEFAULT_DEVICE  = "0" if os.path.exists("/dev/nvidia0") else "cpu"


def train(data, model_path, epochs, batch, imgsz, device, resume):
    # Validasi dataset
    if not os.path.isfile(data):
        print(f"[ERROR] File dataset tidak ditemukan: {data}")
        print("Pastikan sudah export dataset dari Roboflow ke data/dataset/")
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name  = f"train_{timestamp}"

    print("═" * 55)
    print("  YOLOv8 Custom Training — Lab BRIN")
    print("═" * 55)
    print(f"  Dataset  : {data}")
    print(f"  Model    : {model_path}")
    print(f"  Epochs   : {epochs}")
    print(f"  Batch    : {batch}")
    print(f"  Img size : {imgsz}")
    print(f"  Device   : {device}")
    print(f"  Run name : {run_name}")
    print("═" * 55)
    print()

    model = YOLO(model_path)

    results = model.train(
        data        = data,
        epochs      = epochs,
        batch       = batch,
        imgsz       = imgsz,
        device      = device,
        name        = run_name,
        resume      = resume,

        # Augmentasi — default Ultralytics sudah bagus untuk indoor
        hsv_h       = 0.015,   # variasi hue
        hsv_s       = 0.7,     # variasi saturation
        hsv_v       = 0.4,     # variasi brightness
        fliplr      = 0.5,     # horizontal flip
        mosaic      = 1.0,     # mosaic augmentation
        mixup       = 0.1,     # mixup augmentation

        # Optimasi
        optimizer   = "AdamW",
        lr0         = 0.001,
        lrf         = 0.01,
        warmup_epochs = 3,

        # Simpan
        save        = True,
        save_period = 10,      # simpan checkpoint setiap 10 epoch
        plots       = True,    # simpan grafik training

        # Validasi
        val         = True,
        patience    = 20,      # early stopping kalau tidak ada improvement 20 epoch
    )

    # Lokasi model terbaik
    best_path = os.path.join("runs", "segment", run_name, "weights", "best.pt")

    print()
    print("═" * 55)
    print("  Training selesai.")
    print(f"  Model terbaik : {best_path}")
    print()
    print("  Next step:")
    print("  1. Salin best.pt ke models/best.pt")
    print("  2. Update MODEL_PATH di rtabmap_allinone/run_semantic.sh")
    print("  3. Jalankan evaluate_yolo.ipynb untuk bandingkan vs COCO")
    print("═" * 55)

    # Otomatis salin ke models/
    if os.path.isfile(best_path):
        os.makedirs("models", exist_ok=True)
        import shutil
        dest = "models/best.pt"
        shutil.copy2(best_path, dest)
        print(f"\n  best.pt sudah disalin ke: {dest}")


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune YOLOv8 untuk environment lab BRIN."
    )
    parser.add_argument("--data",    type=str,   default=DEFAULT_DATA,   help=f"Path ke data.yaml (default: {DEFAULT_DATA})")
    parser.add_argument("--model",   type=str,   default=DEFAULT_MODEL,  help=f"Base model (default: {DEFAULT_MODEL})")
    parser.add_argument("--epochs",  type=int,   default=DEFAULT_EPOCHS, help=f"Jumlah epoch (default: {DEFAULT_EPOCHS})")
    parser.add_argument("--batch",   type=int,   default=DEFAULT_BATCH,  help=f"Batch size (default: {DEFAULT_BATCH})")
    parser.add_argument("--imgsz",   type=int,   default=DEFAULT_IMGSZ,  help=f"Ukuran gambar (default: {DEFAULT_IMGSZ})")
    parser.add_argument("--device",  type=str,   default=DEFAULT_DEVICE, help=f"Device: 0 (GPU) atau cpu (default: {DEFAULT_DEVICE})")
    parser.add_argument("--resume",  action="store_true",                help="Lanjutkan training yang terhenti")
    args = parser.parse_args()

    train(
        data        = args.data,
        model_path  = args.model,
        epochs      = args.epochs,
        batch       = args.batch,
        imgsz       = args.imgsz,
        device      = args.device,
        resume      = args.resume,
    )


if __name__ == "__main__":
    main()
