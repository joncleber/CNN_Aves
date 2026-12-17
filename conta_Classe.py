
from pathlib import Path
from collections import Counter

base = Path("datasetV3")

for conjunto in ["train", "valid", "test"]:
    pasta = base / conjunto / "labels"

    classes = Counter()
    arquivos_vazios = 0
    linhas_invalidas = 0

    for arquivo in pasta.glob("*.txt"):
        conteudo = arquivo.read_text().strip()

        if not conteudo:
            arquivos_vazios += 1
            continue

        for linha in conteudo.splitlines():
            valores = linha.split()

            if len(valores) != 5:
                linhas_invalidas += 1
                continue

            classes[valores[0]] += 1

    print(f"\n{conjunto.upper()}")
    print("Classes encontradas:", dict(classes))
    print("Labels vazias:", arquivos_vazios)
    print("Linhas inválidas:", linhas_invalidas)
