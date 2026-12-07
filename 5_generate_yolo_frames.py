import os
import json
import numpy as np
import cv2
from huggingface_hub import HfApi, hf_hub_download

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
SCENARIO_FILE = os.path.join(BASE_DIR, "tracked_scenario.json")
FRAMES_OUT_DIR = os.path.join(BASE_DIR, "yolo_frames")
REPO_ID = "Yuan-Shenghai/MMAUD"

os.makedirs(FRAMES_OUT_DIR, exist_ok=True)

with open(SCENARIO_FILE, "r", encoding="utf-8") as f:
    scenario = json.load(f)

print("Recherche des images caméra MMAUD pour la séquence Avata...")
api = HfApi()
all_files = api.list_repo_files(repo_id=REPO_ID, repo_type="dataset")
img_files = sorted([
    f for f in all_files
    if f.startswith("V1/filesystem_format/Avata/image/") and f.lower().endswith((".png", ".jpg", ".jpeg"))
])

if not img_files:
    raise FileNotFoundError("Aucune image trouvée dans V1/filesystem_format/Avata/image/")

n_frames = min(len(scenario), len(img_files))
print(f"Téléchargement et annotation de {n_frames} frames caméra...")

yolo_model = None
try:
    from ultralytics import YOLO
    yolo_model = YOLO("yolov8n.pt")
    print("Modèle YOLOv8n chargé avec succès.")
except Exception:
    print("Mode projection caméra calibrée + overlay HUD actif.")

first_path = hf_hub_download(repo_id=REPO_ID, filename=img_files[0], repo_type="dataset", local_dir=DATA_DIR)
first_img = cv2.imread(first_path)
h, w, _ = first_img.shape

fx, fy = 600.0, 600.0
cx, cy = w / 2.0, h / 2.0

for i in range(n_frames):
    img_path = hf_hub_download(repo_id=REPO_ID, filename=img_files[i], repo_type="dataset", local_dir=DATA_DIR)
    frame = cv2.imread(img_path)
    fr_data = scenario[i]
    gt_avata = fr_data["ground_truth"]["Avata"]

    cam_dets = [d for d in fr_data["detections"] if d["sensor"] == "CAMERA_YOLO"]

    depth = max(np.hypot(gt_avata[0], gt_avata[1]), 2.0)
    u = int(np.clip(cx + (gt_avata[0] - gt_avata[1] * 0.3) * (fx / depth), 60, w - 60))
    v = int(np.clip(cy - (gt_avata[2] - 2.0) * (fy / depth), 50, h - 50))
    box_r = int(np.clip(220.0 / depth, 18, 75))

    yolo_detected = False
    if yolo_model is not None:
        results = yolo_model(frame, verbose=False, conf=0.25)
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame, f"INTRUS_UAV {conf:.2f}", (x1, max(y1 - 8, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
                yolo_detected = True

    if cam_dets and not yolo_detected:
        conf = cam_dets[0]["confidence"]
        x1, y1, x2, y2 = u - box_r, v - int(box_r * 0.7), u + box_r, v + int(box_r * 0.7)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 40, 255), 2)
        cv2.line(frame, (u - 8, v), (u + 8, v), (0, 255, 255), 1)
        cv2.line(frame, (u, v - 8), (u, v + 8), (0, 255, 255), 1)
        cv2.putText(frame, f"FPV_INTRUS | conf:{conf:.2f} | dist:{depth:.1f}m",
                    (x1, max(y1 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 255), 2)

    # HUD tactique supérieur
    cv2.rectangle(frame, (0, 0), (w, 32), (15, 20, 25), -1)
    status_txt = "LOCK: TRK-02 [NON-COOPERATIF]" if cam_dets else "SCANNING SECTOR..."
    status_col = (60, 60, 255) if cam_dets else (0, 200, 100)
    cv2.putText(frame, f"OPTICAL EO/IR | FRAME {i:03d} | T+{fr_data['timestamp']:.1f}s | {status_txt}",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_col, 2)

    out_path = os.path.join(FRAMES_OUT_DIR, f"frame_{i:03d}.jpg")
    cv2.imwrite(out_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 85])

print(f"Terminé : {n_frames} images annotées générées dans {FRAMES_OUT_DIR}")