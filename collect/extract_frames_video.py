"""
extract_frames_video.py
-----------------------
Ekstrak frame dari video biasa (MP4, MOV, AVI) untuk keperluan dataset training.
Fitur:
    - Filter frame blur otomatis (Laplacian variance)
    - Sampling setiap N frame untuk buang yang redundan
    - Output ke folder terpisah per objek

Cara pakai:
    python3 collect/extract_frames_video.py --video data/raw_videos/dall-e.mp4
    python3 collect/extract_frames_video.py --video data/raw_videos/kursi.mp4 --every 8 --blur 80

Argumen:
    --video     : path ke file video
    --every     : ambil 1 frame setiap N frame (default: 10)
    --blur      : threshold blur — frame di bawah nilai ini dibuang (default: 60)
    --out       : folder output (default: data/frames/<nama_video>/)
    --preview   : tampilkan contoh frame yang lolos (default: False)
"""

import argparse
import os
import cv2
import numpy as np


# ── Default parameter ─────────────────────────────────────────────────────────
DEFAULT_EVERY     = 10    # ambil 1 frame setiap 10 frame (~3fps dari video 30fps)
DEFAULT_BLUR      = 60    # threshold Laplacian variance — makin tinggi makin ketat
PREVIEW_COUNT     = 9     # jumlah frame yang ditampilkan saat --preview


def laplacian_variance(gray: np.ndarray) -> float:
    """Hitung sharpness frame. Nilai kecil = blur."""
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def extract(video_path: str, every: int, blur_thresh: float, out_dir: str, preview: bool, prefix: str = None):
    if not os.path.isfile(video_path):
        print(f"[ERROR] File tidak ditemukan: {video_path}")
        return

    # Tentukan output folder
    if out_dir is None:
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        out_dir = os.path.join("data", "frames", video_name)

    os.makedirs(out_dir, exist_ok=True)

    # Prefix otomatis dari nama folder output kalau tidak diset
    if prefix is None:
        prefix = os.path.basename(out_dir.rstrip("/"))

    cap = cv2.VideoCapture(video_path)
    total_frames   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_video      = cap.get(cv2.CAP_PROP_FPS)
    width          = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height         = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_sec   = total_frames / fps_video if fps_video > 0 else 0

    print(f"Video       : {video_path}")
    print(f"Resolusi    : {width}×{height}")
    print(f"FPS         : {fps_video:.1f}")
    print(f"Durasi      : {duration_sec:.1f} detik ({total_frames} frame)")
    print(f"Sample every: setiap {every} frame")
    print(f"Blur thresh : {blur_thresh}")
    print(f"Prefix      : {prefix}")
    print(f"Output      : {out_dir}/")
    print()

    frame_idx       = 0   # counter frame video
    saved_count     = 0   # counter frame yang disimpan
    skipped_blur    = 0   # counter frame yang dibuang karena blur
    preview_frames  = []  # untuk --preview

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Sampling — skip frame yang tidak masuk interval
        if frame_idx % every != 0:
            frame_idx += 1
            continue

        # Filter blur
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        score = laplacian_variance(gray)

        if score < blur_thresh:
            skipped_blur += 1
            frame_idx += 1
            continue

        # Simpan frame
        out_filename = os.path.join(out_dir, f"{prefix}_{saved_count:05d}.png")
        cv2.imwrite(out_filename, frame)

        if preview and len(preview_frames) < PREVIEW_COUNT:
            preview_frames.append((frame.copy(), score))

        saved_count += 1
        frame_idx += 1

        if saved_count % 50 == 0:
            print(f"  {saved_count} frame disimpan... (diproses: {frame_idx})")

    cap.release()

    print()
    print(f"Selesai.")
    print(f"  Total frame video   : {total_frames}")
    print(f"  Kandidat (sampled)  : {total_frames // every}")
    print(f"  Dibuang (blur)      : {skipped_blur}")
    print(f"  Disimpan            : {saved_count}")
    print(f"  Output folder       : {out_dir}/")

    # Preview
    if preview and preview_frames:
        _show_preview(preview_frames, out_dir)


def _show_preview(frames_with_score: list, out_dir: str):
    """Tampilkan grid preview frame yang lolos filter."""
    try:
        import matplotlib
        matplotlib.use("Agg")   # non-interactive, tidak butuh display GUI
        import matplotlib.pyplot as plt

        n = len(frames_with_score)
        cols = 3
        rows = (n + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3))
        axes = np.array(axes).flatten()

        for i, (frame, score) in enumerate(frames_with_score):
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            axes[i].imshow(rgb)
            axes[i].set_title(f"sharpness: {score:.1f}", fontsize=8)
            axes[i].axis("off")

        for j in range(i + 1, len(axes)):
            axes[j].axis("off")

        plt.suptitle("Preview Frame (sample pertama yang lolos filter)", fontsize=12, fontweight="bold")
        plt.tight_layout()

        preview_path = os.path.join(out_dir, "preview.png")
        plt.savefig(preview_path, dpi=120)
        plt.show()
        print(f"\n  Preview disimpan ke: {preview_path}")

    except ImportError:
        print("\n  [INFO] matplotlib tidak tersedia, preview dilewati.")


def main():
    parser = argparse.ArgumentParser(
        description="Ekstrak frame dari video untuk dataset YOLOv8 training."
    )
    parser.add_argument("--video",   type=str,   required=True,              help="Path ke file video (.mp4, .mov, .avi)")
    parser.add_argument("--every",   type=int,   default=DEFAULT_EVERY,      help=f"Ambil 1 frame setiap N frame (default: {DEFAULT_EVERY})")
    parser.add_argument("--blur",    type=float, default=DEFAULT_BLUR,       help=f"Threshold blur Laplacian (default: {DEFAULT_BLUR})")
    parser.add_argument("--out",     type=str,   default=None,               help="Folder output (default: data/frames/<nama_video>/)")
    parser.add_argument("--prefix",  type=str,   default=None,               help="Prefix nama file (default: nama folder output)")
    parser.add_argument("--preview", action="store_true",                    help="Tampilkan preview frame yang lolos filter")
    args = parser.parse_args()

    extract(
        video_path  = args.video,
        every       = args.every,
        blur_thresh = args.blur,
        out_dir     = args.out,
        prefix      = args.prefix,
        preview     = args.preview,
    )


if __name__ == "__main__":
    main()
