"""
Tarefa 3: O Motor de Otimização — Training Loop

- Instancia o Transformer (d_model=128, h=4, N=2)
- CrossEntropyLoss com ignore_index=PAD_ID
- Otimizador Adam (mesmo do paper original)
- Loop de 15 épocas com impressão do Loss
- Técnica de teacher forcing: tgt_input = tgt[:,:-1], tgt_labels = tgt[:,1:]
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from transformer_model import Transformer


# ─────────────────────────────────────────────────────────────
# Hiperparâmetros de treinamento
# ─────────────────────────────────────────────────────────────
D_MODEL   = 128
H_HEADS   = 4
N_LAYERS  = 2
D_FF      = D_MODEL * 4
EPOCHS    = 15
BATCH     = 32
LR        = 1e-3
PAD_ID    = 0
MAX_LEN   = 40
DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_dataloader(enc_tensor: torch.Tensor, dec_tensor: torch.Tensor,
                     batch_size: int = BATCH, shuffle: bool = True):
    """
    Cria um DataLoader a partir dos tensores tokenizados.

    enc_tensor : (N, max_len)  — frases de origem (Encoder)
    dec_tensor : (N, max_len)  — frases de destino com BOS/EOS (Decoder)
    """
    dataset = TensorDataset(enc_tensor, dec_tensor)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def train(model: Transformer,
          dataloader: DataLoader,
          epochs: int = EPOCHS,
          lr: float = LR,
          device=DEVICE):
    """
    Loop de treinamento principal.

    Teacher Forcing:
        tgt_input  = tgt[:, :-1]  → entra no Decoder
        tgt_labels = tgt[:, 1:]   → comparação com a saída do modelo

    Isso desloca a sequência 1 posição para a direita, ensinando
    o modelo a prever o próximo token a cada passo.
    """
    model.to(device)
    model.train()

    # Função de perda: ignora tokens de padding
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)

    # Otimizador Adam (mesmo do paper "Attention Is All You Need")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.98), eps=1e-9)

    print("\n" + "=" * 60)
    print("  Tarefa 3 — Training Loop")
    print("=" * 60)
    print(f"\n  Device    : {device}")
    print(f"  Épocas    : {epochs}")
    print(f"  Batch     : {dataloader.batch_size}")
    print(f"  LR Adam   : {lr}")
    print(f"  Batches/época: {len(dataloader)}")
    print(f"\n  {'Época':<8} {'Loss':<12} {'Δ Loss'}")
    print(f"  {'-'*36}")

    loss_history = []
    prev_loss    = None

    for epoch in range(1, epochs + 1):
        total_loss  = 0.0
        total_tokens = 0

        for src, tgt in dataloader:
            src = src.to(device)
            tgt = tgt.to(device)

            # Teacher forcing: input sem o último token
            tgt_input  = tgt[:, :-1]   # (batch, seq-1)
            tgt_labels = tgt[:, 1:]    # (batch, seq-1) → rótulos deslocados

            # Forward pass
            logits = model(src, tgt_input)   # (batch, seq-1, vocab_size)

            # Reshape para CrossEntropyLoss: (N, C) e (N,)
            logits_flat = logits.reshape(-1, logits.size(-1))
            labels_flat = tgt_labels.reshape(-1)

            loss = criterion(logits_flat, labels_flat)

            # Backward + atualização dos pesos (WQ, WK, WV, etc.)
            optimizer.zero_grad()
            loss.backward()
            # Gradient clipping para estabilidade
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            # Acumula loss ponderado pelo número de tokens reais
            n_tokens    = (tgt_labels != PAD_ID).sum().item()
            total_loss  += loss.item() * n_tokens
            total_tokens += n_tokens

        avg_loss = total_loss / max(total_tokens, 1)
        loss_history.append(avg_loss)

        delta = f"{avg_loss - prev_loss:+.4f}" if prev_loss is not None else "   —"
        print(f"  {epoch:<8} {avg_loss:<12.4f} {delta}")
        prev_loss = avg_loss

    print(f"\n  Loss inicial : {loss_history[0]:.4f}")
    print(f"  Loss final   : {loss_history[-1]:.4f}")
    queda = ((loss_history[0] - loss_history[-1]) / loss_history[0]) * 100
    print(f"  Queda total  : {queda:.1f}%")

    if queda > 10:
        print("  ✓ Convergência confirmada — Loss caiu significativamente!")
    else:
        print("  ⚠ Loss caiu pouco — tente mais épocas ou ajuste o LR.")

    print("=" * 60)
    return loss_history


# ─────────────────────────────────────────────────────────────
# Execução direta
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from task1_dataset  import load_translation_dataset
    from task2_tokenizer import load_tokenizer, tokenize_pairs, ids_to_tensors, build_vocab_size

    pairs     = load_translation_dataset(num_samples=1000)
    tokenizer = load_tokenizer()
    VOCAB_SIZE = build_vocab_size(tokenizer)

    enc_ids, dec_ids = tokenize_pairs(pairs, tokenizer, max_len=MAX_LEN)
    enc_t, dec_t     = ids_to_tensors(enc_ids, dec_ids)

    loader = build_dataloader(enc_t, dec_t, batch_size=BATCH)

    model = Transformer(
        vocab_size=VOCAB_SIZE,
        d_model=D_MODEL,
        h=H_HEADS,
        n_layers=N_LAYERS,
        d_ff=D_FF,
        max_len=MAX_LEN + 10,
        pad_id=PAD_ID,
    )

    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n  Parâmetros do modelo: {total_params:,}")

    history = train(model, loader, epochs=EPOCHS)

    # Salva o modelo para uso na Tarefa 4
    torch.save(model.state_dict(), "trained_model.pt")
    print("\n  Modelo salvo em: trained_model.pt")
