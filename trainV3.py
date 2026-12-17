
from pathlib import Path
from ultralytics import YOLO

# ==================================================
# CNN_AVES - TREINAMENTO V3
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_YAML = BASE_DIR / "datasetV3" / "data.yaml"

MODEL = "yolov8n.pt"

EPOCHS = 100
IMAGE_SIZE = 640
BATCH_SIZE = 4
PATIENCE = 20

PROJECT = BASE_DIR / "runsV3"

def main():

    print("=" * 55)
    print("CNN_AVES - TREINAMENTO DATASET V3")
    print("=" * 55)

    if not DATA_YAML.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {DATA_YAML}"
        )

    print(f"Dataset: {DATA_YAML}")
    print(f"Modelo inicial: {MODEL}")
    print(f"Épocas: {EPOCHS}")
    print(f"Resolução: {IMAGE_SIZE}")
    print(f"Batch: {BATCH_SIZE}")

    print("\nCarregando YOLOv8n...")

    model = YOLO(MODEL)

    print("\nIniciando treinamento...")

    results = model.train(
        data=str(DATA_YAML),
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        patience=PATIENCE,
        device="cpu",
        workers=2,
        project=str(PROJECT),
        name="modelo_v3",
        exist_ok=False,
        pretrained=True,
        optimizer="auto",
        seed=42,
        deterministic=True,
        plots=True,
        verbose=True
    )

    print("\n" + "=" * 55)
    print("TREINAMENTO V3 FINALIZADO")
    print("=" * 55)

    print(f"Resultados: {PROJECT / 'modelo_v3'}")

    print(
        "Melhores pesos:",
        PROJECT / "modelo_v3" / "weights" / "best.pt"
    )

if __name__ == "__main__":
    main()
