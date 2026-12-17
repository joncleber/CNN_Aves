
from pathlib import Path
from collections import Counter
import csv

import cv2
from ultralytics import YOLO


# ============================================================
# 1. CONFIGURAÇÃO
# ============================================================

MODEL_PATH = Path(
    "/Users/cleber/PycharmProjects/Projeto_Integrador/"
    "runsV3/modelo_v3/weights/best.pt"
)

IMAGE_PATH = Path(
    "/Users/cleber/PycharmProjects/Projeto_Integrador/"
    "Imagens_avulsa/V3/V3_1/2.jpeg"
)

OUTPUT_DIR = Path(
    "/Users/cleber/PycharmProjects/Projeto_Integrador/"
    "resultados_contagemV3_1"
)

IMAGE_SIZE = 640

# IoU utilizado na supressão de caixas duplicadas (NMS).
IOU_THRESHOLD = 0.50

# O DatasetV3 possui somente uma classe: Ave.
BIRD_CLASS_ID = 0


# ============================================================
# 2. MODO DE EXECUÇÃO
# ============================================================

# Comparar diferentes níveis de confiança.
RUN_COMPARISON = True

# Execução individual: ativar somente se RUN_COMPARISON=False.
RUN_SINGLE = False
SINGLE_CONFIDENCE = 0.25

# Limiares de confiança para comparação.
CONFIDENCE_LEVELS = [0.10, 0.25, 0.40]


# ============================================================
# 3. FUNÇÃO DE DETECÇÃO E CONTAGEM
# ============================================================

def process_image(model, image, confidence):

    print("\n" + "=" * 60)
    print(f"PROCESSANDO IMAGEM | CONF={confidence:.2f}")
    print("=" * 60)

    result = model.predict(
        source=image,
        imgsz=IMAGE_SIZE,
        conf=confidence,
        iou=IOU_THRESHOLD,
        agnostic_nms=True,
        classes=[BIRD_CLASS_ID],
        max_det=1000,
        verbose=False
    )[0]

    detections = []
    total = 0

    if result.boxes is not None:

        for box in result.boxes:

            class_id = int(box.cls.item())

            if class_id != BIRD_CLASS_ID:
                continue

            score = float(box.conf.item())

            coords = [
                round(float(value), 1)
                for value in box.xyxy[0].tolist()
            ]

            detections.append({
                "classe": "Ave",
                "confianca": score,
                "caixa": coords
            })

            total += 1

    # --------------------------------------------------------
    # RESULTADOS
    # --------------------------------------------------------

    print("\nCONTAGEM:")
    print(f"Total de aves detectadas: {total}")

    print("\nDETALHAMENTO DAS DETECÇÕES:")

    for index, detection in enumerate(detections, 1):

        print(
            f"{index:03d}. "
            f"Ave | "
            f"Confiança: {detection['confianca']:.3f} | "
            f"Caixa: {detection['caixa']}"
        )

    if total == 0:
        print("Nenhuma ave detectada.")

    # --------------------------------------------------------
    # SALVAR IMAGEM ANOTADA
    # --------------------------------------------------------

    annotated = result.plot()

    output_path = (
        OUTPUT_DIR /
        f"{IMAGE_PATH.stem}_conf_{confidence:.2f}.jpg"
    )

    success = cv2.imwrite(str(output_path), annotated)

    if success:
        print(f"\nImagem anotada salva: {output_path}")
    else:
        print(f"\nERRO ao salvar imagem: {output_path}")

    return {
        "imagem": IMAGE_PATH.name,
        "confianca_minima": confidence,
        "iou": IOU_THRESHOLD,
        "total_aves_detectadas": total,
        "arquivo_resultado": str(output_path)
    }


# ============================================================
# 4. EXECUÇÃO PRINCIPAL
# ============================================================

def main():

    print("=" * 60)
    print("CONTAGEM DE AVES — MODELO DATASET V3")
    print("=" * 60)

    # Verificar modelo.
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Modelo não encontrado:\n{MODEL_PATH}"
        )

    # Verificar imagem.
    if not IMAGE_PATH.is_file():
        raise FileNotFoundError(
            f"Imagem não encontrada:\n{IMAGE_PATH}"
        )

    # Carregar imagem.
    image = cv2.imread(str(IMAGE_PATH))

    if image is None:
        raise ValueError(
            f"Não foi possível abrir a imagem:\n{IMAGE_PATH}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Carregar modelo.
    print("\nCarregando modelo V3...")

    model = YOLO(str(MODEL_PATH))

    print("Classes do modelo:", model.names)

    # Validar classe.
    names = model.names

    if isinstance(names, dict):
        class_names = list(names.values())
    else:
        class_names = list(names)

    if BIRD_CLASS_ID >= len(class_names):
        raise ValueError(
            "A classe Ave não foi encontrada no modelo."
        )

    print(f"Classe utilizada: {class_names[BIRD_CLASS_ID]}")

    report = []

    # --------------------------------------------------------
    # MODO A — COMPARAÇÃO AUTOMÁTICA
    # --------------------------------------------------------

    if RUN_COMPARISON:

        print("\nComparação automática:")
        print(CONFIDENCE_LEVELS)

        for confidence in CONFIDENCE_LEVELS:

            result = process_image(
                model,
                image,
                confidence
            )

            report.append(result)

    # --------------------------------------------------------
    # MODO B — EXECUÇÃO INDIVIDUAL
    # --------------------------------------------------------

    if RUN_SINGLE:

        result = process_image(
            model,
            image,
            SINGLE_CONFIDENCE
        )

        report.append(result)

    # --------------------------------------------------------
    # VALIDAR MODO DE EXECUÇÃO
    # --------------------------------------------------------

    if not RUN_COMPARISON and not RUN_SINGLE:

        print(
            "\nNenhum modo ativo. "
            "Ative RUN_COMPARISON ou RUN_SINGLE."
        )

        return

    # --------------------------------------------------------
    # GERAR RELATÓRIO CSV
    # --------------------------------------------------------

    report_path = OUTPUT_DIR / "relatorio_contagemV3.csv"

    with report_path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        fields = [
            "imagem",
            "confianca_minima",
            "iou",
            "total_aves_detectadas",
            "arquivo_resultado"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(report)

    # --------------------------------------------------------
    # FINALIZAÇÃO
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("PROCESSAMENTO CONCLUÍDO")
    print("=" * 60)

    print(f"Pasta de resultados: {OUTPUT_DIR.resolve()}")
    print(f"Relatório CSV: {report_path.resolve()}")

    print(
        "\nIMPORTANTE: o total representa a quantidade de "
        "caixas detectadas pelo modelo. "
        "É necessário conferir visualmente as detecções."
    )


if __name__ == "__main__":
    main()
