import os
from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "Yuan-Shenghai/MMAUD"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(LOCAL_DIR, exist_ok=True)

api = HfApi()
all_files = api.list_repo_files(repo_id=REPO_ID, repo_type="dataset")
v1_files = [f for f in all_files if f.startswith("V1/filesystem_format/")]

target_drones = ["Avata", "M300"]
MAX_FRAMES = 450

print(f"Téléchargement de {MAX_FRAMES} frames (~90s de vol) pour {target_drones}...")

for drone in target_drones:
    gt_files = sorted([
        f for f in v1_files
        if f.startswith(f"V1/filesystem_format/{drone}/ground_truth/") and f.endswith(".npy")
    ])[:MAX_FRAMES]
    print(f"  -> {drone} : {len(gt_files)} fichiers")
    for f in gt_files:
        hf_hub_download(repo_id=REPO_ID, filename=f, repo_type="dataset", local_dir=LOCAL_DIR)

print("Téléchargement des 450 frames terminé.")