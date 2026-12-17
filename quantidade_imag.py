
from pathlib import Path

base = Path("datasetV3")

for conjunto in ["train", "valid", "test"]:
    imagens = list((base / conjunto / "images").glob("*"))
    labels = list((base / conjunto / "labels").glob("*.txt"))

    print(f"\n{conjunto.upper()}")
    print(f"Imagens: {len(imagens)}")
    print(f"Anotações: {len(labels)}")
