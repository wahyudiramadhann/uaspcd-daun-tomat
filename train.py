"""
Pelatihan model YOLO untuk dataset penyakit daun tomat.
Jalankan dari terminal VS Code:
    python train.py

Sebelum menjalankan:
1. Install requirements.txt.
2. Atur ROBOFLOW_API_KEY sebagai environment variable.
3. Pastikan workspace, project, dan version dataset sesuai akun Roboflow.
"""

import os
from pathlib import Path

from roboflow import Roboflow
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "tomato-4"
DATA_YAML = DATASET_DIR / "data.yaml"
PROJECT_DIR = BASE_DIR / "runs" / "detect"
RUN_NAME = "tomato_yolo11"

API_KEY = os.getenv("ROBOFLOW_API_KEY")

def main():
    if not DATA_YAML.exists():
        if not API_KEY:
            raise SystemExit(
                "ROBOFLOW_API_KEY belum diatur. Atur environment variable "
                "ROBOFLOW_API_KEY, lalu jalankan kembali train.py."
            )

        print("Mengunduh dataset dari Roboflow...")
        rf = Roboflow(api_key=API_KEY)
        project = rf.workspace("tomato-leaf-diseases-0n4pp").project("tomato-n9beu")
        version = project.version(4)
        version.download("yolov8", location=str(DATASET_DIR))

    if not DATA_YAML.exists():
        raise FileNotFoundError(f"data.yaml tidak ditemukan: {DATA_YAML}")

    print("Memulai pelatihan YOLO11 Nano...")
    model = YOLO("yolo11n.pt")
    model.train(
        data=str(DATA_YAML),
        epochs=100,
        imgsz=640,
        batch=16,
        device="0" if __import__("torch").cuda.is_available() else "cpu",
        project=str(PROJECT_DIR),
        name=RUN_NAME,
        exist_ok=True,
        patience=20,
    )

    best_weights = PROJECT_DIR / RUN_NAME / "weights" / "best.pt"
    if best_weights.exists():
        destination = BASE_DIR / "best.pt"
        destination.write_bytes(best_weights.read_bytes())
        print(f"Model terbaik disalin ke: {destination}")
    else:
        print(f"Bobot best.pt tidak ditemukan di {best_weights}")

if __name__ == "__main__":
    main()
