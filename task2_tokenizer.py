"""
Tarefa 2: Tokenização Básica

- Usa AutoTokenizer (bert-base-multilingual-cased) do Hugging Face
- Converte pares de frases em listas de IDs inteiros
- Adiciona tokens especiais <START> (BOS) e <EOS> nas frases destino
- Aplica padding para uniformizar o comprimento do batch
"""

import torch
from transformers import AutoTokenizer


# ─────────────────────────────────────────────────────────────
# Constantes
# ─────────────────────────────────────────────────────────────
TOKENIZER_NAME = "bert-base-multilingual-cased"
PAD_ID         = 0     # ID do token de padding
MAX_LEN        = 40    # comprimento máximo de sequência (trunca se maior)


def load_tokenizer():
    """Carrega e retorna o tokenizador multilingual do BERT."""
    print(f"\n  Carregando tokenizador: {TOKENIZER_NAME} ...")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    print(f"  Vocab size: {tokenizer.vocab_size:,}")
    print(f"  Token BOS (CLS): {tokenizer.cls_token} → id {tokenizer.cls_token_id}")
    print(f"  Token EOS (SEP): {tokenizer.sep_token} → id {tokenizer.sep_token_id}")
    return tokenizer


def tokenize_pairs(pairs: list, tokenizer, max_len: int = MAX_LEN):
    """
    Converte pares {"en": str, "de": str} em listas de IDs.

    Para as frases de DESTINO (DE → Decoder):
        [BOS] + tokens + [EOS] + [PAD, PAD, ...]

    Para as frases de ORIGEM (EN → Encoder):
        tokens + [PAD, PAD, ...]

    Retorna:
        enc_ids : list[list[int]]  — frases EN tokenizadas e padded
        dec_ids : list[list[int]]  — frases DE tokenizadas com BOS/EOS e padded
    """
    BOS_ID = tokenizer.cls_token_id   # [CLS] → usamos como <START>
    EOS_ID = tokenizer.sep_token_id   # [SEP] → usamos como <EOS>

    enc_ids = []
    dec_ids = []

    for pair in pairs:
        # ── Encoder (EN): tokeniza e trunca ───────────────────
        en_tokens = tokenizer.encode(
            pair["en"],
            add_special_tokens=False,
            max_length=max_len,
            truncation=True,
        )
        # Padding à direita
        en_padded = en_tokens + [PAD_ID] * (max_len - len(en_tokens))
        enc_ids.append(en_padded)

        # ── Decoder (DE): adiciona BOS + EOS + padding ────────
        de_tokens = tokenizer.encode(
            pair["de"],
            add_special_tokens=False,
            max_length=max_len - 2,   # reserva espaço para BOS e EOS
            truncation=True,
        )
        de_with_special = [BOS_ID] + de_tokens + [EOS_ID]
        de_padded = de_with_special + [PAD_ID] * (max_len - len(de_with_special))
        dec_ids.append(de_padded)

    return enc_ids, dec_ids


def ids_to_tensors(enc_ids: list, dec_ids: list):
    """
    Converte listas de IDs em tensores PyTorch.

    Retorna:
        enc_tensor : LongTensor (N, max_len)
        dec_tensor : LongTensor (N, max_len)
    """
    enc_tensor = torch.tensor(enc_ids, dtype=torch.long)
    dec_tensor = torch.tensor(dec_ids, dtype=torch.long)
    return enc_tensor, dec_tensor


def build_vocab_size(tokenizer) -> int:
    """Retorna o vocab_size do tokenizador."""
    return tokenizer.vocab_size


# ─────────────────────────────────────────────────────────────
# Execução direta
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from task1_dataset import load_translation_dataset

    print("=" * 60)
    print("  Tarefa 2 — Tokenização")
    print("=" * 60)

    pairs     = load_translation_dataset(num_samples=1000)
    tokenizer = load_tokenizer()

    enc_ids, dec_ids = tokenize_pairs(pairs, tokenizer, max_len=MAX_LEN)
    enc_t, dec_t     = ids_to_tensors(enc_ids, dec_ids)

    print(f"\n  enc_tensor shape : {enc_t.shape}  (N_amostras, max_len)")
    print(f"  dec_tensor shape : {dec_t.shape}")

    # Mostra exemplo de tokenização
    print(f"\n  Exemplo par [0]:")
    print(f"    EN  : {pairs[0]['en']}")
    print(f"    IDs : {enc_ids[0][:10]} ...")
    print(f"    DE  : {pairs[0]['de']}")
    print(f"    IDs : {dec_ids[0][:10]} ...")
    print(f"\n  ✓ Tarefa 2 OK — tensores prontos para o Training Loop")
    print("=" * 60)
