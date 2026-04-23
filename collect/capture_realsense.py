"""
capture_realsense.py
--------------------
Capture stream RGB dari Intel RealSense D455 untuk keperluan dataset training.
Output: file .mp4 + folder frames/ PNG

Cara pakai:
    python3 collect/capture_realsense.py --name dall-e
    python3 collect/capture_realsense.py --name pintu --every 10
    python3 collect/capture_realsense.py --name dell-e --duration 120

Argumen:
    --name      : nama objek yang direkam (dipakai sebagai nama folder & file)
    --duration  : durasi rekam dalam detik (default: 0 = rekam sampai tekan Q)
    --every     : simpan 1 frame setiap N frame ke folder PNG (default: 15)
    --blur      : threshold blur Laplacian (default: 60)
    --width     : resolusi width (default: 1280)
    --height    : resolusi height (default: 720)
    --fps       : target FPS (default: 30)

Kontrol saat rekam:
    Q           : stop rekam
    SPACE       : pause / resume
"""

import argparse
import os
import time
import cv2
import numpy as np

try:
    import pyrealsense2 as rs
except ImportError:
    print("[ERROR] pyrealsense2 tidak ditemukan.")
    print("Install dengan: pip install pyrealsense2 --break-system-packages")
    exit(1)


# ── Default parameter ─────────────────────────────────────────────────────────
DEFAULT_EVERY    = 15
DEFAULT_BLUR     = 60
DEFAULT_WIDTH    = 1280
DEFAULT_HEIGHT   = 720
DEFAULT_FPS      = 30
OUTPUT_BASE      = "data"


def laplacian_variance(gray: np.ndarray) -> float:
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def capture(name: str, duration: int, every: int, blur_thresh: float,
            width: int, height: int, fps: int):

    # ── Setup folder output ───────────────────────────────────────────────────
    video_dir  = os.path.join(OUTPUT_BASE, "raw_videos")
    frames_dir = os.path.join(OUTPUT_BASE, "frames", name)
    os.makedirs(video_dir, exist_ok=True)
    os.makedirs(frames_dir, exist_ok=True)

    video_path = os.path.join(video_dir, f"{name}.mp4")

    # ── Setup RealSense pipeline ──────────────────────────────────────────────
    pipeline = rs.pipeline()
    config   = rs.config()
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)

    try:
        profile = pipeline.start(config)
    except Exception as e:
        print(f"[ERROR] Tidak bisa membuka RealSense: {e}")
        print("Pastikan D455 sudah tercolok dan tidak dipakai aplikasi lain.")
        return

    device = profile.get_device()
    print(f"Device  : {device.get_info(rs.camera_info.name)}")
    print(f"Serial  : {device.get_info(rs.camera_info.serial_number)}")
    print()

    # ── Setup VideoWriter ─────────────────────────────────────────────────────
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(video_path, fourcc, float(fps), (width, height))

    print(f"Objek       : {name}")
    print(f"Resolusi    : {width}×{height} @ {fps}fps")
    print(f"Sample every: setiap {every} frame")
    print(f"Blur thresh : {blur_thresh}")
    print(f"Output video: {video_path}")
    print(f"Output frame: {frames_dir}/")
    if duration > 0:
        print(f"Durasi      : {duration} detik")
    else:
        print(f"Durasi      : manual (tekan Q untuk stop)")
    print()
    print("Tekan SPACE untuk pause/resume, Q untuk stop.")
    print()

    # ── Loop rekam ────────────────────────────────────────────────────────────
    frame_idx    = 0
    saved_count  = 0
    skipped_blur = 0
    paused       = False
    start_time   = time.time()

    # Warmup — buang beberapa frame pertama (exposure adjustment)
    print("Warmup 30 frame...")
    for _ in range(30):
        pipeline.wait_for_frames()
    print("Mulai rekam!\n")

    try:
        while True:
            # Cek durasi
            if duration > 0 and (time.time() - start_time) >= duration:
                print("\nDurasi selesai.")
                break

            frames      = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue

            frame = np.asanyarray(color_frame.get_data())  # BGR

            # Tampilkan preview
            elapsed = time.time() - start_time
            status  = "PAUSE" if paused else "REC"
            overlay = frame.copy()
            cv2.putText(overlay, f"[{status}] {name} | frame: {frame_idx} | saved: {saved_count} | {elapsed:.0f}s",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 0) if not paused else (0, 165, 255), 2)
            cv2.imshow("RealSense Capture — Q: stop | SPACE: pause", overlay)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == ord('Q'):
                print("\nDihentikan oleh user.")
                break
            elif key == ord(' '):
                paused = not paused
                print(f"{'PAUSE' if paused else 'RESUME'}")

            if paused:
                continue

            # Tulis ke video
            writer.write(frame)

            # Sampling + filter blur
            if frame_idx % every == 0:
                gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                score = laplacian_variance(gray)

                if score >= blur_thresh:
                    out_path = os.path.join(frames_dir, f"frame_{saved_count:05d}.png")
                    cv2.imwrite(out_path, frame)
                    saved_count += 1
                else:
                    skipped_blur += 1

            frame_idx += 1

            if saved_count % 50 == 0 and saved_count > 0 and frame_idx % every == 1:
                print(f"  {saved_count} frame disimpan...")

    finally:
        pipeline.stop()
        writer.release()
        cv2.destroyAllWindows()

    # ── Ringkasan ─────────────────────────────────────────────────────────────
    print()
    print(f"Selesai.")
    print(f"  Total frame direkam : {frame_idx}")
    print(f"  Kandidat (sampled)  : {frame_idx // every}")
    print(f"  Dibuang (blur)      : {skipped_blur}")
    print(f"  Disimpan ke PNG     : {saved_count}")
    print(f"  Video               : {video_path}")
    print(f"  Frames              : {frames_dir}/")


def main():
    parser = argparse.ArgumentParser(
        description="Capture RGB dari RealSense D455 untuk dataset YOLOv8."
    )
    parser.add_argument("--name",     type=str,   required=True,           help="Nama objek (dipakai sebagai nama folder)")
    parser.add_argument("--duration", type=int,   default=0,               help="Durasi rekam detik (default: 0 = manual stop)")
    parser.add_argument("--every",    type=int,   default=DEFAULT_EVERY,   help=f"Simpan 1 frame setiap N frame (default: {DEFAULT_EVERY})")
    parser.add_argument("--blur",     type=float, default=DEFAULT_BLUR,    help=f"Threshold blur (default: {DEFAULT_BLUR})")
    parser.add_argument("--width",    type=int,   default=DEFAULT_WIDTH,   help=f"Resolusi width (default: {DEFAULT_WIDTH})")
    parser.add_argument("--height",   type=int,   default=DEFAULT_HEIGHT,  help=f"Resolusi height (default: {DEFAULT_HEIGHT})")
    parser.add_argument("--fps",      type=int,   default=DEFAULT_FPS,     help=f"Target FPS (default: {DEFAULT_FPS})")
    args = parser.parse_args()

    capture(
        name       = args.name,
        duration   = args.duration,
        every      = args.every,
        blur_thresh= args.blur,
        width      = args.width,
        height     = args.height,
        fps        = args.fps,
    )


if __name__ == "__main__":
    main()
