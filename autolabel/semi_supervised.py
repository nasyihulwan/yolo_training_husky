"""
semi_supervised.py
------------------
Semi-supervised learning pipeline dengan dua mode:

Mode 1: grounded — auto-label via Grounded SAM (untuk video objek baru/spesifik)
Mode 2: pseudo   — pseudo-label via model YOLOv8 + Grounded SAM sebagai fallback

Cara pakai:
    # Mode grounded (objek baru, misal robotic arm)
    python3 autolabel/semi_supervised.py \\
        --video data/raw_videos/robotic_arm.MOV \\
        --mode grounded

    # Mode pseudo (keliling lab, semua class)
    python3 autolabel/semi_supervised.py \\
        --video data/raw_videos/workshop_brin_v2.mp4 \\
        --mode pseudo \\
        --model models/best.pt

Argumen:
    --video         : path ke file video
    --mode          : grounded | pseudo
    --model         : path ke best.pt (wajib untuk mode pseudo)
    --out           : folder output (default: data/labels/<nama_video>)
    --every         : ambil 1 frame setiap N frame (default: 10)
    --blur          : threshold blur (default: 80)
    --conf_high     : confidence threshold untuk auto-accept pseudo-label (default: 0.7)
    --conf_low      : confidence threshold minimum, di bawah ini skip (default: 0.3)
    --preview_n     : jumlah frame preview yang disimpan (default: 30)
"""

import argparse
import os
import cv2
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm

# ── Class list ────────────────────────────────────────────────────────────────
CLASSES = [
    "dell-e robot",         # 0
    "door",                 # 1
    "fire extinguisher",    # 2
    "fire hydrant box",     # 3
    "i-seater robot",       # 4
    "metal cabinet",        # 5
    "o-seater robot",       # 6
    "robotic arm",          # 7
    "shelf",                # 8
    "shoe shelf",           # 9
    "staircase",            # 10
    "straight staircase",   # 11
    "trash can",            # 12
    "work desk",            # 13
]

PROMPT = " . ".join(CLASSES)

MODELS_DIR    = os.path.join(os.path.dirname(__file__), "models")
GDINO_WEIGHTS = os.path.join(MODELS_DIR, "groundingdino_swint_ogc.pth")
SAM_WEIGHTS   = os.path.join(MODELS_DIR, "sam_vit_b_01ec64.pth")

DEFAULT_EVERY     = 10
DEFAULT_BLUR      = 80
DEFAULT_CONF_HIGH = 0.70   # pseudo-label diterima otomatis
DEFAULT_CONF_LOW  = 0.30   # di bawah ini skip sama sekali
DEFAULT_PREVIEW_N = 30

COLORS = [
    (255,0,0),(0,255,0),(0,0,255),(255,255,0),(0,255,255),
    (255,0,255),(128,255,0),(255,128,0),(0,128,255),(128,0,255),
    (255,64,64),(64,255,64),(64,64,255),(255,200,0),
]


# ─────────────────────────────────────────────────────────────────────────────
# Utility
# ─────────────────────────────────────────────────────────────────────────────

def laplacian_variance(gray):
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def check_weights():
    missing = []
    if not os.path.isfile(GDINO_WEIGHTS):
        missing.append(GDINO_WEIGHTS)
    if not os.path.isfile(SAM_WEIGHTS):
        missing.append(SAM_WEIGHTS)
    if missing:
        print("[ERROR] Model weights tidak ditemukan:")
        for f in missing:
            print(f"  - {f}")
        exit(1)


def load_grounded_sam():
    print("Loading Grounding DINO...")
    from groundingdino.util.inference import load_model
    gdino_config = os.path.join(
        os.path.dirname(__import__("groundingdino").__file__),
        "config", "GroundingDINO_SwinT_OGC.py"
    )
    gdino_model = load_model(gdino_config, GDINO_WEIGHTS)
    gdino_model.eval()
    print("  ✓ Grounding DINO")

    print("Loading SAM...")
    from segment_anything import sam_model_registry, SamPredictor
    sam = sam_model_registry["vit_b"](checkpoint=SAM_WEIGHTS)
    sam_predictor = SamPredictor(sam)
    print("  ✓ SAM ViT-B")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gdino_model = gdino_model.to(device)
    sam.to(device)
    print(f"  Device: {device}")

    return gdino_model, sam_predictor, device


def load_yolo(model_path):
    from ultralytics import YOLO
    print(f"Loading YOLOv8 model: {model_path}")
    model = YOLO(model_path)
    print("  ✓ YOLOv8")
    return model


def match_class(phrase):
    phrase_lower = phrase.lower()
    best_idx, best_score = -1, 0
    for idx, cls in enumerate(CLASSES):
        overlap = len(set(cls.lower().split()) & set(phrase_lower.split()))
        if overlap > best_score:
            best_score, best_idx = overlap, idx
    return best_idx


def mask_to_polygon(mask, img_w, img_h):
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    epsilon = 0.005 * cv2.arcLength(contour, True)
    approx  = cv2.approxPolyDP(contour, epsilon, True)
    if len(approx) < 3:
        return None
    pts = []
    for pt in approx:
        pts.extend([
            max(0.0, min(1.0, pt[0][0] / img_w)),
            max(0.0, min(1.0, pt[0][1] / img_h)),
        ])
    return pts


def bbox_to_yolo(x1, y1, x2, y2, img_w, img_h):
    cx = (x1 + x2) / 2.0 / img_w
    cy = (y1 + y2) / 2.0 / img_h
    w  = (x2 - x1) / img_w
    h  = (y2 - y1) / img_h
    return cx, cy, w, h


def extract_frames(video_path, every, blur_thresh):
    """Ekstrak frame dari video dengan filter blur."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps   = cap.get(cv2.CAP_PROP_FPS)
    print(f"Video: {video_path}")
    print(f"Total frame: {total} | FPS: {fps:.1f} | Sample every: {every}")

    frames, idx = [], 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % every == 0:
            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            score = laplacian_variance(gray)
            if score >= blur_thresh:
                frames.append((frame, idx))
        idx += 1
    cap.release()

    print(f"Frame lolos filter: {len(frames)} dari {total // every} kandidat")
    return frames


def run_grounded_sam_on_frame(frame_bgr, gdino_model, sam_predictor, device, conf):
    """Jalankan Grounded SAM di satu frame, return list (class_idx, polygon/bbox)."""
    from groundingdino.util.inference import predict, load_image as gdino_load
    import tempfile

    img_h, img_w = frame_bgr.shape[:2]
    image_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    # Simpan frame sementara untuk gdino_load
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        cv2.imwrite(tmp.name, frame_bgr)
        tmp_path = tmp.name

    try:
        _, image_tensor = gdino_load(tmp_path)
        with torch.no_grad():
            boxes, logits, phrases = predict(
                model=gdino_model, image=image_tensor,
                caption=PROMPT,
                box_threshold=conf, text_threshold=conf,
                device=device,
            )
    finally:
        os.unlink(tmp_path)

    if boxes is None or len(boxes) == 0:
        return []

    sam_predictor.set_image(image_rgb)
    results = []

    for box, logit, phrase in zip(boxes, logits, phrases):
        class_idx = match_class(phrase)
        if class_idx == -1:
            continue

        cx, cy, w, h = box.tolist()
        x1 = int(max(0, (cx - w/2) * img_w))
        y1 = int(max(0, (cy - h/2) * img_h))
        x2 = int(min(img_w, (cx + w/2) * img_w))
        y2 = int(min(img_h, (cy + h/2) * img_h))

        masks, _, _ = sam_predictor.predict(
            box=np.array([x1, y1, x2, y2]),
            multimask_output=False,
        )
        polygon = mask_to_polygon(masks[0], img_w, img_h)

        if polygon:
            results.append((class_idx, polygon, float(logit), "grounded"))
        else:
            cx_n, cy_n, w_n, h_n = bbox_to_yolo(x1, y1, x2, y2, img_w, img_h)
            results.append((class_idx, [cx_n, cy_n, w_n, h_n], float(logit), "bbox"))

    return results


def draw_preview(frame_bgr, detections, source_tag):
    """Gambar bbox + mask overlay di frame untuk preview."""
    overlay = frame_bgr.copy()
    img_h, img_w = frame_bgr.shape[:2]

    for class_idx, data, conf, dtype in detections:
        color = COLORS[class_idx % len(COLORS)]
        label = f"{CLASSES[class_idx]} {conf:.2f} [{source_tag}]"

        if dtype == "grounded" and len(data) > 4:
            # Polygon mask
            pts = np.array(data, dtype=np.float32).reshape(-1, 2)
            pts[:, 0] *= img_w
            pts[:, 1] *= img_h
            pts = pts.astype(np.int32)
            mask_img = np.zeros_like(frame_bgr)
            cv2.fillPoly(mask_img, [pts], color)
            overlay = cv2.addWeighted(overlay, 1.0, mask_img, 0.35, 0)
            x, y = pts[:, 0].min(), pts[:, 1].min()
            cv2.polylines(overlay, [pts], True, color, 2)
        else:
            # Bbox
            cx, cy, w, h = data[:4]
            x1 = int((cx - w/2) * img_w)
            y1 = int((cy - h/2) * img_h)
            x2 = int((cx + w/2) * img_w)
            y2 = int((cy + h/2) * img_h)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
            x, y = x1, y1

        cv2.putText(overlay, label, (x, y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)

    return overlay


# ─────────────────────────────────────────────────────────────────────────────
# Mode: Grounded (supervised via Grounded SAM)
# ─────────────────────────────────────────────────────────────────────────────

def run_grounded_mode(frames, out_labels, out_preview, conf, preview_n):
    check_weights()
    gdino_model, sam_predictor, device = load_grounded_sam()

    saved, empty, preview_count = 0, 0, 0
    class_counts = {c: 0 for c in CLASSES}

    for frame_bgr, frame_idx in tqdm(frames, desc="[Grounded SAM]"):
        detections = run_grounded_sam_on_frame(
            frame_bgr, gdino_model, sam_predictor, device, conf
        )

        label_path = out_labels / f"frame_{frame_idx:06d}.txt"
        lines = []
        for class_idx, data, _, dtype in detections:
            pts_str = " ".join([f"{p:.6f}" for p in data])
            lines.append(f"{class_idx} {pts_str}")
            class_counts[CLASSES[class_idx]] += 1

        label_path.write_text("\n".join(lines))

        if not lines:
            empty += 1
        else:
            saved += 1

        if preview_count < preview_n and lines:
            prev = draw_preview(frame_bgr, detections, "grounded")
            cv2.imwrite(str(out_preview / f"frame_{frame_idx:06d}_preview.jpg"), prev)
            preview_count += 1

    return saved, empty, class_counts


# ─────────────────────────────────────────────────────────────────────────────
# Mode: Pseudo-label (YOLOv8 + Grounded SAM fallback)
# ─────────────────────────────────────────────────────────────────────────────

def run_pseudo_mode(frames, out_labels, out_preview, model_path,
                    conf_high, conf_low, preview_n):
    check_weights()
    yolo_model = load_yolo(model_path)
    gdino_model, sam_predictor, device = load_grounded_sam()

    stats = {"auto": 0, "fallback": 0, "skip": 0, "empty": 0}
    class_counts = {c: 0 for c in CLASSES}
    preview_count = 0

    for frame_bgr, frame_idx in tqdm(frames, desc="[Pseudo-label]"):
        img_h, img_w = frame_bgr.shape[:2]

        # ── Step 1: YOLOv8 inference ──────────────────────────────────────────
        results     = yolo_model(frame_bgr, verbose=False)[0]
        lines       = []
        detections  = []
        need_fallback = False

        if results.boxes is not None and len(results.boxes) > 0:
            for i, box in enumerate(results.boxes):
                conf  = float(box.conf.item())
                cls   = int(box.cls.item())

                if conf >= conf_high:
                    # Auto-accept — confidence tinggi
                    if results.masks is not None:
                        mask = results.masks.data[i].cpu().numpy()
                        mask = cv2.resize(mask, (img_w, img_h))
                        polygon = mask_to_polygon(mask > 0.5, img_w, img_h)
                        if polygon:
                            pts_str = " ".join([f"{p:.6f}" for p in polygon])
                            lines.append(f"{cls} {pts_str}")
                            detections.append((cls, polygon, conf, "grounded"))
                        else:
                            x1,y1,x2,y2 = box.xyxy[0].tolist()
                            cx,cy,w,h   = bbox_to_yolo(x1,y1,x2,y2,img_w,img_h)
                            lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
                            detections.append((cls,[cx,cy,w,h],conf,"bbox"))
                    class_counts[CLASSES[cls]] += 1
                    stats["auto"] += 1

                elif conf >= conf_low:
                    # Confidence menengah → fallback ke Grounded SAM
                    need_fallback = True

                else:
                    # Confidence terlalu rendah → skip
                    stats["skip"] += 1

        # ── Step 2: Grounded SAM fallback ────────────────────────────────────
        if need_fallback or (not lines):
            gdino_dets = run_grounded_sam_on_frame(
                frame_bgr, gdino_model, sam_predictor, device, conf_low
            )
            for class_idx, data, conf_g, dtype in gdino_dets:
                pts_str = " ".join([f"{p:.6f}" for p in data])
                lines.append(f"{class_idx} {pts_str}")
                detections.append((class_idx, data, conf_g, dtype))
                class_counts[CLASSES[class_idx]] += 1
                stats["fallback"] += 1

        # ── Tulis label ───────────────────────────────────────────────────────
        label_path = out_labels / f"frame_{frame_idx:06d}.txt"
        label_path.write_text("\n".join(lines))

        if not lines:
            stats["empty"] += 1

        if preview_count < preview_n and lines:
            tag  = "auto" if not need_fallback else "pseudo"
            prev = draw_preview(frame_bgr, detections, tag)
            cv2.imwrite(str(out_preview / f"frame_{frame_idx:06d}_preview.jpg"), prev)
            preview_count += 1

    return stats, class_counts


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Semi-supervised labeling: grounded SAM atau pseudo-label."
    )
    parser.add_argument("--video",      type=str, required=True)
    parser.add_argument("--mode",       type=str, required=True,
                        choices=["grounded", "pseudo"])
    parser.add_argument("--model",      type=str, default=None,
                        help="Path ke best.pt (wajib untuk mode pseudo)")
    parser.add_argument("--out",        type=str, default=None)
    parser.add_argument("--every",      type=int,   default=DEFAULT_EVERY)
    parser.add_argument("--blur",       type=float, default=DEFAULT_BLUR)
    parser.add_argument("--conf",       type=float, default=0.35,
                        help="Confidence untuk Grounded SAM (default: 0.35)")
    parser.add_argument("--conf_high",  type=float, default=DEFAULT_CONF_HIGH)
    parser.add_argument("--conf_low",   type=float, default=DEFAULT_CONF_LOW)
    parser.add_argument("--preview_n",  type=int,   default=DEFAULT_PREVIEW_N)
    args = parser.parse_args()

    if args.mode == "pseudo" and args.model is None:
        print("[ERROR] Mode pseudo butuh --model path/ke/best.pt")
        exit(1)

    # Setup output
    video_name = Path(args.video).stem
    out_base   = Path(args.out) if args.out else Path("data/labels") / f"{video_name}_{args.mode}"
    out_labels  = out_base / "labels"
    out_preview = out_base / "preview"
    out_labels.mkdir(parents=True, exist_ok=True)
    out_preview.mkdir(parents=True, exist_ok=True)

    # Simpan data.yaml
    yaml_path = out_base / "data.yaml"
    with open(yaml_path, "w") as f:
        f.write(f"nc: {len(CLASSES)}\nnames:\n")
        for c in CLASSES:
            f.write(f"  - {c}\n")

    print()
    print(f"Mode    : {args.mode}")
    print(f"Video   : {args.video}")
    print(f"Output  : {out_base}")
    print()

    # Ekstrak frame
    frames = extract_frames(args.video, args.every, args.blur)
    print()

    # Jalankan sesuai mode
    if args.mode == "grounded":
        saved, empty, class_counts = run_grounded_mode(
            frames, out_labels, out_preview, args.conf, args.preview_n
        )
        print()
        print("═" * 55)
        print("  SELESAI — Mode: Grounded SAM")
        print("═" * 55)
        print(f"  Frame dengan label : {saved}")
        print(f"  Frame kosong       : {empty}")

    else:
        stats, class_counts = run_pseudo_mode(
            frames, out_labels, out_preview,
            args.model, args.conf_high, args.conf_low, args.preview_n
        )
        print()
        print("═" * 55)
        print("  SELESAI — Mode: Pseudo-label")
        print("═" * 55)
        print(f"  Auto-accept (conf >{args.conf_high}) : {stats['auto']}")
        print(f"  Grounded SAM fallback               : {stats['fallback']}")
        print(f"  Skip (conf <{args.conf_low})         : {stats['skip']}")
        print(f"  Frame kosong                        : {stats['empty']}")

    print()
    print("  Deteksi per class:")
    for cls, count in class_counts.items():
        if count > 0:
            bar = "█" * min(count // 3, 25)
            print(f"    {cls:<25}: {count:>4}  {bar}")
    print()
    print(f"  Labels  : {out_labels}/")
    print(f"  Preview : {out_preview}/")
    print(f"  YAML    : {yaml_path}")
    print()
    print("  Next: upload ke Roboflow sebagai batch baru → generate v2 → retrain")
    print("═" * 55)


if __name__ == "__main__":
    main()
