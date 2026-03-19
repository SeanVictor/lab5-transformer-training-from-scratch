"""
Tarefa 1: Preparando o Dataset Real (Hugging Face)

- Carrega o dataset bentrevett/multi30k (en → de)
- Seleciona as primeiras 1.000 frases (subset de treino)
- Exibe exemplos e estatísticas do subset
"""

from datasets import load_dataset


def load_translation_dataset(num_samples: int = 1000):
    """
    Carrega o dataset multi30k e retorna um subset de treino.

    Retorna:
        pairs : list[dict]  — lista de dicionários {"en": str, "de": str}
    """
    print("=" * 60)
    print("  Tarefa 1 — Carregando Dataset (Hugging Face)")
    print("=" * 60)

    print("\n  Carregando bentrevett/multi30k ...")
    dataset = load_dataset("bentrevett/multi30k", split="train")

    # Subset das primeiras N frases
    subset = dataset.select(range(min(num_samples, len(dataset))))
    pairs  = [{"en": row["en"], "de": row["de"]} for row in subset]

    print(f"\n  Total de pares carregados : {len(pairs)}")
    print(f"\n  Exemplos:")
    for i in range(3):
        print(f"    [{i}] EN: {pairs[i]['en']}")
        print(f"         DE: {pairs[i]['de']}")
        print()

    # Estatísticas básicas
    en_lens = [len(p["en"].split()) for p in pairs]
    de_lens = [len(p["de"].split()) for p in pairs]
    print(f"  Comprimento médio (EN): {sum(en_lens)/len(en_lens):.1f} palavras")
    print(f"  Comprimento médio (DE): {sum(de_lens)/len(de_lens):.1f} palavras")
    print(f"  Comprimento máx  (EN): {max(en_lens)} palavras")
    print(f"  Comprimento máx  (DE): {max(de_lens)} palavras")
    print("=" * 60)

    return pairs


# ─────────────────────────────────────────────────────────────
# Execução direta
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    pairs = load_translation_dataset(num_samples=1000)
    print(f"\n  Dataset pronto: {len(pairs)} pares EN→DE")
