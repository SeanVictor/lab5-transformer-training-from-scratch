"""
main.py  —  Laboratório 5: Treinamento Fim-a-Fim do Transformer
Disciplina : Tópicos em Inteligência Artificial – 2026.1
Professor  : Prof. Dimmy Magalhães
Instituição: iCEV - Instituto de Ensino Superior
Aluno      : Sean Victor Machado de Moraes
GitHub     : https://github.com/SeanVictor

Pipeline completo:
    Tarefa 1 → Dataset real (Hugging Face multi30k)
    Tarefa 2 → Tokenização com BERT multilingual + padding
    Tarefa 3 → Training Loop (Forward, Loss, Backward, Step)
    Tarefa 4 → Overfitting Test + Inferência Auto-Regressiva
"""

import torch

from task1_dataset    import load_translation_dataset
from task2_tokenizer  import (load_tokenizer, tokenize_pairs,
                               ids_to_tensors, build_vocab_size)
from task3_training_loop import (build_dataloader, train,
                                  D_MODEL, H_HEADS, N_LAYERS,
                                  D_FF, EPOCHS, BATCH, LR, PAD_ID, MAX_LEN)
from task4_overfit_test  import (overfit_test, autoregressive_inference,
                                  OVERFIT_SAMPLES, OVERFIT_EPOCHS)
from transformer_model   import Transformer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 60)
print("  Lab 05 — Treinamento Fim-a-Fim do Transformer")
print("  Aluno : Sean Victor Machado de Moraes")
print("  GitHub: SeanVictor")
print("=" * 60)
print(f"\n  Device     : {DEVICE}")
print(f"  d_model    : {D_MODEL}  |  heads: {H_HEADS}  |  layers: {N_LAYERS}")
print(f"  Épocas     : {EPOCHS}   |  batch: {BATCH}    |  LR: {LR}")


# ════════════════════════════════════════════════════════════
# TAREFA 1 — Dataset
# ════════════════════════════════════════════════════════════
pairs = load_translation_dataset(num_samples=1000)


# ════════════════════════════════════════════════════════════
# TAREFA 2 — Tokenização
# ════════════════════════════════════════════════════════════
print("\n" + "═" * 60)
print("  TAREFA 2 — Tokenização")
print("═" * 60)

tokenizer  = load_tokenizer()
VOCAB_SIZE = build_vocab_size(tokenizer)
print(f"\n  vocab_size : {VOCAB_SIZE:,}")

enc_ids, dec_ids = tokenize_pairs(pairs, tokenizer, max_len=MAX_LEN)
enc_t, dec_t     = ids_to_tensors(enc_ids, dec_ids)

print(f"  enc_tensor : {enc_t.shape}")
print(f"  dec_tensor : {dec_t.shape}")
print("  ✓ Tarefa 2 OK")


# ════════════════════════════════════════════════════════════
# TAREFA 3 — Training Loop
# ════════════════════════════════════════════════════════════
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
print(f"\n  Parâmetros totais do modelo: {total_params:,}")

history = train(model, loader, epochs=EPOCHS, lr=LR, device=DEVICE)

# Salva pesos treinados
torch.save(model.state_dict(), "trained_model.pt")
print("  Pesos salvos em: trained_model.pt")


# ════════════════════════════════════════════════════════════
# TAREFA 4 — Overfitting Test + Inferência
# ════════════════════════════════════════════════════════════
model_overfit = Transformer(
    vocab_size=VOCAB_SIZE,
    d_model=D_MODEL,
    h=H_HEADS,
    n_layers=N_LAYERS,
    max_len=MAX_LEN + 10,
    pad_id=PAD_ID,
)

model_overfit, ov_history = overfit_test(
    model_overfit, enc_t, dec_t,
    n_samples=OVERFIT_SAMPLES,
    epochs=OVERFIT_EPOCHS,
    device=DEVICE,
)

# Inferência na frase memorizada
frase_original = pairs[0]["en"]
frase_esperada = pairs[0]["de"]

src_sample = [i for i in enc_t[0].tolist() if i != PAD_ID]
traducao, _ = autoregressive_inference(model_overfit, src_sample, tokenizer, device=DEVICE)

print(f"\n  Frase original (EN) : '{frase_original}'")
print(f"  Tradução esperada   : '{frase_esperada}'")
print(f"  Tradução gerada     : '{traducao}'")

print("\n" + "=" * 60)
print("  ✓ Lab 05 — Pipeline completo executado com sucesso!")
print("  Aluno: Sean Victor Machado de Moraes | GitHub: SeanVictor")
print("=" * 60)
