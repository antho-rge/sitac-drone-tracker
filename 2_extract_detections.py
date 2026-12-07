import os
import glob
import json
import numpy as np

# Force les chemins relatifs à partir de l'emplacement exact de ce script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_FILE = os.path.join(BASE_DIR, "detections_scenario.json")


def load_sequence(drone_name, max_frames=150):
    pattern = os.path.join(DATA_DIR, "V1", "filesystem_format", drone_name, "ground_truth", "*.npy")
    files = sorted(glob.glob(pattern))[:max_frames]
    if not files:
        raise FileNotFoundError(f"Aucun fichier trouvé pour {drone_name} dans {pattern}")
    
    timestamps = []
    positions = []
    for f in files:
        ts = float(os.path.basename(f).replace(".npy", ""))
        pos = np.load(f, allow_pickle=True).astype(float)
        timestamps.append(ts)
        positions.append(pos)
    
    t0 = timestamps[0]
    rel_times = [round(t - t0, 2) for t in timestamps]
    return rel_times, np.array(positions)


print("Chargement des trajectoires réelles MMAUD...")
t_avata, pos_avata = load_sequence("Avata", 150)
t_m300, pos_m300 = load_sequence("M300", 150)

# Décalage spatial léger du M300 pour bien voir 2 pistes distinctes
pos_m300[:, 0] += 8.0
pos_m300[:, 1] -= 5.0

n_frames = min(len(t_avata), len(t_m300))
np.random.seed(42)

scenario = []

for i in range(n_frames):
    t = t_avata[i]
    gt_avata = pos_avata[i]
    gt_m300 = pos_m300[i]
    
    detections = []
    
    # 1. M300 (Coopératif) : émet Remote ID + vu par Radar
    if np.random.rand() < 0.95:
        noisy_rid = gt_m300 + np.random.normal(0, 0.3, 3)
        detections.append({
            "sensor": "REMOTE_ID",
            "x": round(float(noisy_rid[0]), 3),
            "y": round(float(noisy_rid[1]), 3),
            "z": round(float(noisy_rid[2]), 3),
            "drone_id": "M300-FRIENDLY-01",
            "cooperative": True,
            "confidence": 0.99
        })
    if np.random.rand() < 0.85:
        noisy_rad = gt_m300 + np.random.normal(0, 1.0, 3)
        detections.append({
            "sensor": "RADAR",
            "x": round(float(noisy_rad[0]), 3),
            "y": round(float(noisy_rad[1]), 3),
            "z": round(float(noisy_rad[2]), 3),
            "cooperative": None,
            "confidence": 0.85
        })

    # 2. Avata (Intrus non-coopératif) : pas de Remote ID, vu par Radar + Caméra YOLO + Analyseur Spectre RF
    if np.random.rand() < 0.85:
        noisy_rad_avata = gt_avata + np.random.normal(0, 1.2, 3)
        detections.append({
            "sensor": "RADAR",
            "x": round(float(noisy_rad_avata[0]), 3),
            "y": round(float(noisy_rad_avata[1]), 3),
            "z": round(float(noisy_rad_avata[2]), 3),
            "cooperative": None,
            "confidence": 0.82
        })
        
    if np.random.rand() < 0.75:
        noisy_cam = gt_avata + np.random.normal(0, 0.8, 3)
        detections.append({
            "sensor": "CAMERA_YOLO",
            "x": round(float(noisy_cam[0]), 3),
            "y": round(float(noisy_cam[1]), 3),
            "z": round(float(noisy_cam[2]), 3),
            "label": "FPV_Drone",
            "cooperative": False,
            "confidence": round(float(np.random.uniform(0.72, 0.94)), 2)
        })

    # Capteur RF (Analyseur de spectre) : fréquence + puissance RSSI selon la distance
    dist_avata = np.linalg.norm(gt_avata)
    rssi = round(-40.0 - 20.0 * np.log10(max(dist_avata, 1.0)) + np.random.normal(0, 1.5), 1)
    rf_alert = {
        "sensor": "SPECTRUM_ANALYZER",
        "freq_mhz": 5785.0,
        "bandwidth_mhz": 20.0,
        "rssi_dbm": rssi,
        "signature": "DJI_O3_FPV_LINK"
    }

    # 3. Fausses alarmes (oiseaux / bruit capteur) : 15 % de chance par frame
    if np.random.rand() < 0.15:
        detections.append({
            "sensor": "RADAR",
            "x": round(float(np.random.uniform(-15, 25)), 3),
            "y": round(float(np.random.uniform(-15, 25)), 3),
            "z": round(float(np.random.uniform(1, 15)), 3),
            "cooperative": None,
            "confidence": 0.45
        })

    scenario.append({
        "frame": i,
        "timestamp": t,
        "ground_truth": {
            "Avata": [round(float(v), 3) for v in gt_avata],
            "M300": [round(float(v), 3) for v in gt_m300]
        },
        "detections": detections,
        "rf_spectrum": rf_alert
    })

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(scenario, f, indent=2)

print(f"Scénario généré avec succès : {OUTPUT_FILE} ({len(scenario)} frames, {os.path.getsize(OUTPUT_FILE)//1024} Ko)")