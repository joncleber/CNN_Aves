
from pathlib import Path

base = Path("datasetV3")

problemas = []

for conjunto in ["train", "valid", "test"]:
    pasta = base / conjunto / "labels"

    for arquivo in pasta.glob("*.txt"):
        for numero, linha in enumerate(
            arquivo.read_text().splitlines(), start=1
        ):
            if not linha.strip():
                continue

            try:
                valores = linha.split()
                classe = int(valores[0])
                x, y, w, h = map(float, valores[1:])

                if classe != 0:
                    problemas.append(
                        f"{arquivo.name}: classe incorreta"
                    )

                if not all(0 <= v <= 1 for v in [x, y, w, h]):
                    problemas.append(
                        f"{arquivo.name}: coordenada fora do intervalo"
                    )

                if w <= 0 or h <= 0:
                    problemas.append(
                        f"{arquivo.name}: largura ou altura inválida"
                    )

                if x - w/2 < 0 or x + w/2 > 1:
                    problemas.append(
                        f"{arquivo.name}: caixa ultrapassa a imagem horizontalmente"
                    )

                if y - h/2 < 0 or y + h/2 > 1:
                    problemas.append(
                        f"{arquivo.name}: caixa ultrapassa a imagem verticalmente"
                    )

            except (ValueError, IndexError):
                problemas.append(
                    f"{arquivo.name}, linha {numero}: anotação inválida"
                )

print("\nVERIFICAÇÃO FINAL")
print("Problemas encontrados:", len(problemas))

for problema in problemas[:20]:
    print(problema)

if not problemas:
    print("Todas as coordenadas passaram na verificação!")
