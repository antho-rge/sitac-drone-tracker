import os
import numpy as np
from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "Yuan-Shenghai/MMAUD"
LOCAL_DIR = "./data"
os.makedirs(LOCAL_DIR, exist_ok=True)

api = HfApi()
all_files = api.list_repo_files(repo_id=REPO_ID, repo_type="dataset")

# 1. Inspecte les séquences et capteurs disponibles dans V1/filesystem_format
v1_files = [f for f in all_files if f.startswith("V1/filesystem_format/")]
drones = sorted(list(set(f.split("/")[2] for f in v1_files if len(f.split("/")) > 3)))
sensors = sorted(list(set(f.split("/")[3] for f in v1_files if len(f.split("/")) > 4)))

print(f"Drones disponibles dans V1 : {drones}")
print(f"Capteurs disponibles dans V1 : {sensors}")

# 2. On sélectionne deux drones différents (ex: les 2 premiers de la liste)
target_drones = drones[:2]
print(f"\nTéléchargement de 150 frames (~30s de vol) pour : {target_drones}...")

downloaded_sample = None
for drone in target_drones:
    gt_files = sorted([
        f for f in v1_files 
        if f.startswith(f"V1/filesystem_format/{drone}/ground_truth/") and f.endswith(".npy")
    ])[:150]
    
    print(f"  -> {drone} : {len(gt_files)} fichiers")
    for f in gt_files:
        local_path = hf_hub_download(
            repo_id=REPO_ID,
            filename=f,
            repo_type="dataset",
            local_dir=LOCAL_DIR
        )
        if downloaded_sample is None:
            downloaded_sample = local_path

# 3. Inspecte la structure exacte d'un fichier .npy
if downloaded_sample:
    arr = np.load(downloaded_sample, allow_pickle=True)
    print(f"\nExemple de fichier ({os.path.basename(downloaded_sample)}) :")
    print(f"  Shape : {arr.shape} | Dtype : {arr.dtype}")
    print(f"  Contenu brut : {arr}")