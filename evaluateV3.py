
from pathlib import Path
from ultralytics import YOLO

# CNN_AVES - AVALIACAO FINAL DATASET V3

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR / "runsV3" / "modelo_v3" /
    "weights" / "best.pt"
)

DATA_YAML = BASE_DIR / "datasetV3" / "data.yaml"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Modelo não encontrado: {MODEL_PATH}")

print("=" * 55)
print("CNN_AVES - AVALIACAO DO DATASET V3")
print("=" * 55)

model = YOLO(str(MODEL_PATH))

results = model.val(
    data=str(DATA_YAML),
    split="test",
    imgsz=640,
    batch=4,
    device="cpu",
    plots=True,
    project=str(BASE_DIR / "runsV3"),
    name="avaliacao_teste",
    exist_ok=True
)

print("\nRESULTADOS DO TESTE")
print(f"Precision: {results.box.mp:.4f}")
print(f"Recall: {results.box.mr:.4f}")
print(f"mAP50: {results.box.map50:.4f}")
print(f"mAP50-95: {results.box.map:.4f}")

print("\nAvaliação concluída!")
