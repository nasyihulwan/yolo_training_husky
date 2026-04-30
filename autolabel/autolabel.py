"""
autolabel.py
------------
Auto-labeling dataset menggunakan Grounded SAM (Grounding DINO + SAM).
Input  : folder frame PNG
Output : folder labels/ berisi .txt YOLO format per frame
         folder preview/ berisi frame dengan visualisasi mask + bbox

Cara pakai:
    python3 autolabel/autolabel.py --frames data/frames/workshop_brin_e10_b80

Argumen:
    --frames    : folder berisi frame PNG (wajib)
    --out       : folder output (default: data/labels/<nama_folder_frames>)
    --conf      : confidence threshold Grounding DINO (default: 0.35)
    --nms       : NMS threshold (default: 0.5)
    --preview   : simpan preview visualisasi (default: True)
    --preview_n : jumlah frame preview yang disimpan (default: 20)
"""

import argparse
import os
import cv2
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm

# ── Class list & prompt ───────────────────────────────────────────────────────
# Urutan ini menentukan class ID di file label YOLO
# Index 0 = class pertama, dst
CLASSES = [
    "dell-e robot",         # 0
    "door",                 # 1
    "fire-extinguisher",    # 2
    "fire-hydrant-box",     # 3
    "i-seater",             # 4
    "metal-cabinet",        # 5
    "o-seater",             # 6
    "robotic-arm",          # 7
    "shelf",                # 8
    "shoe-shelf",           # 9
    "staircase",            # 10
    "straight-staircase",   # 11
    "trash-can",            # 12
    "work-desk",            # 13
]

# Prompt untuk Grounding DINO — bahasa natural tanpa tanda - agar lebih akurat
PROMPTS = [
    "dell-e robot",
    "door",
    "fire extinguisher",
    "fire hydrant box",
    "i-seater",
    "metal cabinet",
    "o-seater",
    "robotic arm",
    "shelf",
    "shoe shelf",
    "staircase",
    "straight staircase",
    "trash can",
    "work desk",
]

# Prompt untuk Grounding DINO — semua class digabung dengan " . "
PROMPT = " . ".join(PROMPTS)

# ── Default parameter ─────────────────────────────────────────────────────────
DEFAULT_CONF      = 0.35
DEFAULT_NMS       = 0.50
DEFAULT_PREVIEW_N = 20
MODELS_DIR        = os.path.join(os.path.dirname(__file__), "models")
GDINO_WEIGHTS     = os.path.join(MODELS_DIR, "groundingdino_swint_ogc.pth")
SAM_WEIGHTS       = os.path.join(MODELS_DIR, "sam_vit_b_01ec64.pth")


def check_weights():
    """Pastikan model weights sudah ada."""
    missing = []
    if not os.path.isfile(GDINO_WEIGHTS):
        missing.append(GDINO_WEIGHTS)
    if not os.path.isfile(SAM_WEIGHTS):
        missing.append(SAM_WEIGHTS)
    if missing:
        print("[ERROR] Model weights tidak ditemukan:")
        for f in missing:
            print(f"  - {f}")
        print()
        print("Download dengan:")
        print("  cd autolabel/models")
        print("  wget https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth")
        print("  wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth")
        exit(1)


def load_models():
    """Load Grounding DINO + SAM."""
    print("Loading Grounding DINO...")
    from groundingdino.util.inference import load_model, predict
    from groundingdino.util.inference import load_image as gdino_load_image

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
    print(f"  Device: {device}")
    gdino_model = gdino_model.to(device)
    sam.to(device)

    return gdino_model, sam_predictor, device


def bbox_to_yolo(bbox_xyxy, img_w, img_h):
    """Convert bbox [x1,y1,x2,y2] ke format YOLO normalized [cx,cy,w,h]."""
    x1, y1, x2, y2 = bbox_xyxy
    cx = (x1 + x2) / 2.0 / img_w
    cy = (y1 + y2) / 2.0 / img_h
    w  = (x2 - x1) / img_w
    h  = (y2 - y1) / img_h
    return cx, cy, w, h


def mask_to_yolo_seg(mask, img_w, img_h):
    """
    Convert binary mask ke format YOLO segmentation polygon.
    Output: list of normalized [x, y] pairs flattened
    """
    contours, _ = cv2.findContours(
        mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None

    # Ambil contour terbesar
    contour = max(contours, key=cv2.contourArea)

    # Simplify contour
    epsilon = 0.005 * cv2.arcLength(contour, True)
    approx  = cv2.approxPolyDP(contour, epsilon, True)

    if len(approx) < 3:
        return None

    # Normalize ke [0,1]
    points = []
    for pt in approx:
        x = pt[0][0] / img_w
        y = pt[0][1] / img_h
        x = max(0.0, min(1.0, x))
        y = max(0.0, min(1.0, y))
        points.extend([x, y])

    return points


def match_class(phrase: str) -> int:
    phrase_lower = phrase.lower()
    best_idx   = -1
    best_score = 0

    for idx, cls in enumerate(CLASSES):
        # Normalize tanda - ke spasi untuk matching
        cls_normalized = cls.lower().replace("-", " ")
        cls_words      = set(cls_normalized.split())
        phrase_words   = set(phrase_lower.replace("-", " ").split())
        overlap = len(cls_words & phrase_words)
        if overlap > best_score:
            best_score = overlap
            best_idx   = idx

    return best_idx


def run_autolabel(frames_dir: str, out_dir: str, conf: float, nms: float,
                  preview: bool, preview_n: int, custom_prompt: str = None):

    # ── Validasi ──────────────────────────────────────────────────────────────
    check_weights()

    frames_path = Path(frames_dir)
    if not frames_path.exists():
        print(f"[ERROR] Folder tidak ditemukan: {frames_dir}")
        return

    frame_files = sorted(list(frames_path.glob("*.png")) +
                         list(frames_path.glob("*.jpg")))
    if not frame_files:
        print(f"[ERROR] Tidak ada frame PNG/JPG di: {frames_dir}")
        return

    # ── Setup output folder ───────────────────────────────────────────────────
    labels_dir  = Path(out_dir) / "labels"
    preview_dir = Path(out_dir) / "preview"
    labels_dir.mkdir(parents=True, exist_ok=True)
    if preview:
        preview_dir.mkdir(parents=True, exist_ok=True)

    # Simpan data.yaml
    yaml_path = Path(out_dir) / "data.yaml"
    with open(yaml_path, "w") as f:
        f.write(f"nc: {len(CLASSES)}\n")
        f.write("names:\n")
        for cls in CLASSES:
            f.write(f"  - {cls}\n")

    # ── Load models ───────────────────────────────────────────────────────────
    print()
    gdino_model, sam_predictor, device = load_models()

    from groundingdino.util.inference import predict, load_image as gdino_load
    import torchvision.transforms as T

    # Pakai custom prompt kalau ada, otherwise pakai PROMPT global
    active_prompt = custom_prompt if custom_prompt else PROMPT

    print()
    print(f"Frames     : {len(frame_files)}")
    print(f"Prompt     : {active_prompt}")
    print(f"Conf thresh: {conf}")
    print(f"NMS thresh : {nms}")
    print(f"Output     : {out_dir}")
    print()

    # ── Inference loop ────────────────────────────────────────────────────────
    total_detections = 0
    empty_frames     = 0
    class_counts     = {cls: 0 for cls in CLASSES}
    preview_saved    = 0

    for frame_path in tqdm(frame_files, desc="Auto-labeling"):
        # Load image
        image_bgr = cv2.imread(str(frame_path))
        if image_bgr is None:
            continue

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        img_h, img_w = image_bgr.shape[:2]

        # ── Grounding DINO predict ────────────────────────────────────────────
        _, image_tensor = gdino_load(str(frame_path))

        with torch.no_grad():
            boxes, logits, phrases = predict(
                model     = gdino_model,
                image     = image_tensor,
                caption   = active_prompt,
                box_threshold  = conf,
                text_threshold = conf,
                device    = device,
            )

        if boxes is None or len(boxes) == 0:
            empty_frames += 1
            # Tulis file label kosong
            label_path = labels_dir / (frame_path.stem + ".txt")
            label_path.write_text("")
            continue

        # Convert boxes dari normalized cxcywh ke xyxy pixel
        boxes_xyxy = []
        for box in boxes:
            cx, cy, w, h = box.tolist()
            x1 = int((cx - w / 2) * img_w)
            y1 = int((cy - h / 2) * img_h)
            x2 = int((cx + w / 2) * img_w)
            y2 = int((cy + h / 2) * img_h)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(img_w, x2), min(img_h, y2)
            boxes_xyxy.append([x1, y1, x2, y2])

        # ── SAM segmentasi ────────────────────────────────────────────────────
        sam_predictor.set_image(image_rgb)

        label_lines  = []
        preview_img  = image_bgr.copy() if preview and preview_saved < preview_n else None
        colors = [
            (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
            (0, 255, 255), (255, 0, 255), (128, 255, 0), (255, 128, 0),
            (0, 128, 255), (128, 0, 255),
        ]

        for i, (box_xyxy, phrase) in enumerate(zip(boxes_xyxy, phrases)):
            class_idx = match_class(phrase)
            if class_idx == -1:
                continue

            # SAM predict mask dari bbox
            input_box = np.array(box_xyxy)
            masks, scores, _ = sam_predictor.predict(
                box            = input_box,
                multimask_output = False,
            )
            mask = masks[0]  # ambil mask terbaik

            # Convert mask ke polygon YOLO
            polygon = mask_to_yolo_seg(mask, img_w, img_h)
            if polygon is None:
                # Fallback ke bbox kalau mask gagal
                cx, cy, w, h = bbox_to_yolo(box_xyxy, img_w, img_h)
                line = f"{class_idx} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
            else:
                pts_str = " ".join([f"{p:.6f}" for p in polygon])
                line = f"{class_idx} {pts_str}"

            label_lines.append(line)
            class_counts[CLASSES[class_idx]] += 1
            total_detections += 1

            # Preview visualisasi
            if preview_img is not None:
                color = colors[class_idx % len(colors)]
                x1, y1, x2, y2 = box_xyxy

                # Gambar mask
                mask_overlay = np.zeros_like(image_bgr)
                mask_overlay[mask] = color
                preview_img = cv2.addWeighted(preview_img, 1.0, mask_overlay, 0.4, 0)

                # Gambar bbox + label
                cv2.rectangle(preview_img, (x1, y1), (x2, y2), color, 2)
                label_text = f"{CLASSES[class_idx]} {logits[i]:.2f}"
                cv2.putText(preview_img, label_text, (x1, y1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Tulis label file
        label_path = labels_dir / (frame_path.stem + ".txt")
        label_path.write_text("\n".join(label_lines))

        # Simpan preview
        if preview_img is not None and label_lines:
            preview_path = preview_dir / (frame_path.stem + "_preview.jpg")
            cv2.imwrite(str(preview_path), preview_img)
            preview_saved += 1

    # ── Ringkasan ─────────────────────────────────────────────────────────────
    print()
    print("═" * 50)
    print("  AUTO-LABELING SELESAI")
    print("═" * 50)
    print(f"  Frame diproses   : {len(frame_files)}")
    print(f"  Frame kosong     : {empty_frames}")
    print(f"  Total deteksi    : {total_detections}")
    print()
    print("  Deteksi per class:")
    for cls, count in class_counts.items():
        bar = "█" * min(count // 2, 30)
        print(f"    {cls:<25}: {count:>4}  {bar}")
    print()
    print(f"  Labels   : {labels_dir}/")
    print(f"  Preview  : {preview_dir}/")
    print(f"  data.yaml: {yaml_path}")
    print()
    print("  Next: upload ke Roboflow → review anotasi → generate version")
    print("═" * 50)


def main():
    parser = argparse.ArgumentParser(
        description="Auto-labeling dengan Grounded SAM untuk dataset YOLOv8-seg."
    )
    parser.add_argument("--frames",    type=str, required=True,
                        help="Folder berisi frame PNG/JPG")
    parser.add_argument("--out",       type=str, default=None,
                        help="Folder output (default: data/labels/<nama_frames>)")
    parser.add_argument("--prompt",    type=str, default=None,
                        help="Custom prompt untuk Grounding DINO (default: semua class)")
    parser.add_argument("--conf",      type=float, default=DEFAULT_CONF,
                        help=f"Confidence threshold (default: {DEFAULT_CONF})")
    parser.add_argument("--nms",       type=float, default=DEFAULT_NMS,
                        help=f"NMS threshold (default: {DEFAULT_NMS})")
    parser.add_argument("--preview",   action="store_true", default=True,
                        help="Simpan preview visualisasi")
    parser.add_argument("--preview_n", type=int, default=DEFAULT_PREVIEW_N,
                        help=f"Jumlah frame preview (default: {DEFAULT_PREVIEW_N})")
    args = parser.parse_args()

    # Auto-generate output folder
    if args.out is None:
        frames_name = Path(args.frames).name
        args.out = os.path.join("data", "labels", frames_name)

    run_autolabel(
        frames_dir    = args.frames,
        out_dir       = args.out,
        conf          = args.conf,
        nms           = args.nms,
        preview       = args.preview,
        preview_n     = args.preview_n,
        custom_prompt = args.prompt,
    )


if __name__ == "__main__":
    main()
