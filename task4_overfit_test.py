"""
Tarefa 4: A Prova de Fogo — Overfitting Test

Técnica clássica de debugging de redes neurais:
    - Pega apenas 8 pares do conjunto de treino
    - Treina por 50 épocas nesse mini-subset
    - O modelo deve "memorizar" e reproduzir a tradução exata
    - Prova que os gradientes estão fluindo corretamente

Depois usa o Loop Auto-regressivo (Lab 04) para gerar a tradução.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from transformer_model import Transformer, create_causal_mask


# ─────────────────────────────────────────────────────────────
# Hiperparâmetros (iguais à Tarefa 3)
# ─────────────────────────────────────────────────────────────
D_MODEL  = 128
H_HEADS  = 4
N_LAYERS = 2
PAD_ID   = 0
MAX_LEN  = 40
DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OVERFIT_SAMPLES = 8     # mini-subset para memorização
OVERFIT_EPOCHS  = 50    # épocas suficientes para convergir


def overfit_test(model: Transformer,
                 enc_tensor: torch.Tensor,
                 dec_tensor: torch.Tensor,
                 n_samples:  int = OVERFIT_SAMPLES,
                 epochs:     int = OVERFIT_EPOCHS,
                 lr:         float = 5e-4,
                 device=DEVICE):
    """
    Força o modelo a memorizar n_samples pares.
    Loss deve chegar próximo de 0 → gradientes fluem OK.
    """
    # Mini-subset
    src_mini = enc_tensor[:n_samples].to(device)
    tgt_mini = dec_tensor[:n_samples].to(device)

    model.to(device)
    model.train()

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    print("\n" + "=" * 60)
    print("  Tarefa 4 — Overfitting Test (Prova de Fogo)")
    print("=" * 60)
    print(f"\n  Amostras : {n_samples}  |  Épocas: {epochs}  |  Device: {device}")
    print(f"\n  {'Época':<10} {'Loss':<12} {'Status'}")
    print(f"  {'-'*40}")

    loss_history = []

    for epoch in range(1, epochs + 1):
        tgt_input  = tgt_mini[:, :-1]
        tgt_labels = tgt_mini[:, 1:]

        logits = model(src_mini, tgt_input)

        logits_flat = logits.reshape(-1, logits.size(-1))
        labels_flat = tgt_labels.reshape(-1)

        loss = criterion(logits_flat, labels_flat)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        loss_val = loss.item()
        loss_history.append(loss_val)

        # Imprime a cada 5 épocas
        if epoch % 5 == 0 or epoch == 1:
            if loss_val < 0.5:
                status = "✓ Memorizado!"
            elif loss_val < 2.0:
                status = "↓ Convergindo..."
            else:
                status = "⟳ Aprendendo..."
            print(f"  {epoch:<10} {loss_val:<12.4f} {status}")

    print(f"\n  Loss inicial : {loss_history[0]:.4f}")
    print(f"  Loss final   : {loss_history[-1]:.4f}")
    queda = ((loss_history[0] - loss_history[-1]) / loss_history[0]) * 100
    print(f"  Queda total  : {queda:.1f}%")

    if loss_history[-1] < 1.0:
        print("  ✓ PROVA DE FOGO APROVADA — modelo memorizou o mini-subset!")
    else:
        print("  ⚠ Loss ainda alto — tente mais épocas.")

    print("=" * 60)
    return model, loss_history


# ─────────────────────────────────────────────────────────────
# Loop Auto-Regressivo de Inferência
# ─────────────────────────────────────────────────────────────

def autoregressive_inference(model: Transformer,
                             src_ids:   list,
                             tokenizer,
                             max_steps: int = 30,
                             device=DEVICE):
    """
    Gera a tradução de src_ids token a token até <EOS>.

    src_ids   : list[int]  — IDs da frase de origem (Encoder)
    tokenizer : tokenizador Hugging Face
    """
    BOS_ID = tokenizer.cls_token_id   # <START>
    EOS_ID = tokenizer.sep_token_id   # <EOS>

    model.eval()
    model.to(device)

    src = torch.tensor([src_ids], dtype=torch.long, device=device)  # (1, seq_src)

    with torch.no_grad():
        # 1. Encoder → Z
        z = model.encode(src)

        # 2. Decoder começa com <START>
        dec_ids = [BOS_ID]

        for step in range(max_steps):
            tgt = torch.tensor([dec_ids], dtype=torch.long, device=device)

            # 3. Decodifica
            logits = model.decode(tgt, z)        # (1, seq_dec, vocab)
            next_logits = logits[0, -1, :]        # último token

            # 4. Argmax → próximo token
            next_id = next_logits.argmax().item()
            dec_ids.append(next_id)

            # 5. Para em <EOS>
            if next_id == EOS_ID:
                break

    # Decodifica IDs → texto (remove tokens especiais)
    output_ids = [i for i in dec_ids if i not in (BOS_ID, EOS_ID, PAD_ID)]
    translation = tokenizer.decode(output_ids, skip_special_tokens=True)
    return translation, dec_ids


# ─────────────────────────────────────────────────────────────
# Execução direta
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from task1_dataset   import load_translation_dataset
    from task2_tokenizer import load_tokenizer, tokenize_pairs, ids_to_tensors, build_vocab_size

    # 1. Dados
    pairs     = load_translation_dataset(num_samples=1000)
    tokenizer = load_tokenizer()
    VOCAB_SIZE = build_vocab_size(tokenizer)

    enc_ids, dec_ids = tokenize_pairs(pairs, tokenizer, max_len=MAX_LEN)
    enc_t, dec_t     = ids_to_tensors(enc_ids, dec_ids)

    # 2. Modelo fresco para o teste de overfitting
    model = Transformer(
        vocab_size=VOCAB_SIZE,
        d_model=D_MODEL,
        h=H_HEADS,
        n_layers=N_LAYERS,
        max_len=MAX_LEN + 10,
        pad_id=PAD_ID,
    )

    # 3. Overfitting test
    model, history = overfit_test(model, enc_t, dec_t,
                                  n_samples=OVERFIT_SAMPLES,
                                  epochs=OVERFIT_EPOCHS)

    # 4. Inferência na primeira frase do mini-subset
    frase_original = pairs[0]["en"]
    frase_esperada = pairs[0]["de"]

    print(f"\n  Frase original (EN) : '{frase_original}'")
    print(f"  Tradução esperada   : '{frase_esperada}'")

    src_sample = enc_t[0].tolist()
    src_sample = [i for i in src_sample if i != PAD_ID]   # remove padding

    traducao, _ = autoregressive_inference(model, src_sample, tokenizer)
    print(f"  Tradução gerada     : '{traducao}'")
    print("\n  ✓ Tarefa 4 — Prova de Fogo concluída!")
