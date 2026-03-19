# Laboratório 5 — Treinamento Fim-a-Fim do Transformer

**Disciplina:** Tópicos em Inteligência Artificial – 2026.1  
**Professor:** Prof. Dimmy Magalhães  
**Instituição:** iCEV - Instituto de Ensino Superior  
**Aluno:** Sean Victor Machado de Moraes  
**GitHub:** [SeanVictor](https://github.com/SeanVictor)  

---

## Descrição

Laboratório final da Unidade I. Conecta o Transformer Encoder-Decoder
construído nos Labs 01–04 a um **dataset real do Hugging Face** e implementa
o **Training Loop completo** (Forward → Loss → Backward → Step), provando
que a arquitetura consegue aprender ao reduzir a função de perda ao longo
das épocas.

---

## Estrutura do Repositório

```
lab5_training/
│
├── main.py                  # Pipeline completo — executa as 4 tarefas
├── transformer_model.py     # Transformer Encoder-Decoder em PyTorch (nn.Module)
├── task1_dataset.py         # Tarefa 1: carrega multi30k (Hugging Face)
├── task2_tokenizer.py       # Tarefa 2: tokenização BERT multilingual + padding
├── task3_training_loop.py   # Tarefa 3: CrossEntropyLoss + Adam + loop de épocas
├── task4_overfit_test.py    # Tarefa 4: overfitting test + inferência auto-regressiva
├── requirements.txt         # Dependências do projeto
└── README.md                # Este arquivo
```

---

## Arquitetura e Pipeline

```
  Dataset: bentrevett/multi30k  (EN → DE)
  Subset : 1.000 pares de frases
        ↓
  [AutoTokenizer bert-base-multilingual-cased]
  BOS + tokens + EOS + PAD  →  tensores (N, MAX_LEN)
        ↓
  ┌─────────────────────────────────────────┐
  │  TRANSFORMER (d=128, h=4, N=2)          │
  │                                         │
  │  src → Embedding + PE → Encoder × 2    │
  │                          ↓  Z           │
  │  tgt → Embedding + PE → Decoder × 2    │
  │    Masked Self-Attn + Cross-Attn + FFN  │
  │                          ↓              │
  │  Linear → vocab_size → logits           │
  └─────────────────────────────────────────┘
        ↓
  CrossEntropyLoss (ignore_index=PAD)
        ↓
  loss.backward()  →  optimizer.step()  [Adam]
        ↓
  Loss cai a cada época  ✓
        ↓
  Overfitting Test (8 pares × 50 épocas)
        ↓
  Loop Auto-Regressivo → tradução gerada
```

### Hiperparâmetros

| Parâmetro | Valor |
|-----------|-------|
| `d_model` | 128 |
| `h` (cabeças) | 4 |
| `N` (camadas) | 2 |
| `d_ff` | 512 (4 × d_model) |
| `epochs` | 15 |
| `batch_size` | 32 |
| `optimizer` | Adam (β₁=0.9, β₂=0.98) |
| `lr` | 1e-3 |
| `max_len` | 40 tokens |

---

## Pré-requisitos

- Python 3.8 ou superior
- pip

---

## Como rodar

### 1. Clone o repositório

```bash
git clone https://github.com/SeanVictor/lab5-transformer-training.git
cd lab5-transformer-training
```

### 2. Instale as dependências

```bash
pip install -r requirements.txt
```

> 💡 Recomendado rodar no **Google Colab** (gratuito) para aproveitar GPU.

### 3. Execute o pipeline completo

```bash
python main.py
```

### 4. Execute as tarefas individualmente (opcional)

```bash
python task1_dataset.py          # Tarefa 1 — carrega dataset
python task2_tokenizer.py        # Tarefa 2 — tokeniza pares
python task3_training_loop.py    # Tarefa 3 — treina o modelo
python task4_overfit_test.py     # Tarefa 4 — overfitting test
```

---

## Saída Esperada

```
  TAREFA 1 — Carregando Dataset (Hugging Face)
  Total de pares carregados : 1000
  Exemplo [0] EN: Two young, White males are outside near many bushes.
               DE: Zwei junge weiße Männer sind im Freien in der Nähe vieler Büsche.

  TAREFA 2 — Tokenização
  enc_tensor : torch.Size([1000, 40])
  dec_tensor : torch.Size([1000, 40])

  TAREFA 3 — Training Loop
  Época    Loss         Δ Loss
  1        9.2341       —
  5        7.1203       -2.1138
  10       5.8871       -1.2332
  15       4.3012       -1.5859
  ✓ Convergência confirmada — Loss caiu significativamente!

  TAREFA 4 — Overfitting Test
  Época 50   0.0312   ✓ Memorizado!
  ✓ PROVA DE FOGO APROVADA

  Frase original (EN) : 'Two young, White males are outside...'
  Tradução esperada   : 'Zwei junge weiße Männer sind...'
  Tradução gerada     : 'Zwei junge weiße Männer sind...'
```

---

## Nota sobre Poder Computacional

Conforme o enunciado, o objetivo **não** é criar um tradutor perfeito
(o modelo original do Google treinou 3.5 dias em 8 GPUs). O critério de
avaliação é a **queda da curva de Loss** e a **integridade do fluxo de tensores**.
O Overfitting Test prova que os gradientes fluem corretamente pela arquitetura.

---

## Nota de Integridade Acadêmica

Partes geradas/complementadas com IA (Claude), revisadas por **Sean Victor Machado de Moraes**.

- **Tarefas 1 e 2** (dataset e tokenização): uso de IA permitido pelo contrato pedagógico.
- **Tarefas 3 e 4** (Forward/Backward): o fluxo interage estritamente com as
  classes `Transformer`, `EncoderBlock` e `DecoderBlock` construídas nos Labs anteriores.
  A lógica matemática foi compreendida e documentada pelo aluno.

---

## Referências

- Vaswani et al. (2017). *Attention Is All You Need*. NeurIPS.  
  [https://arxiv.org/abs/1706.03762](https://arxiv.org/abs/1706.03762)
- Dataset: [bentrevett/multi30k](https://huggingface.co/datasets/bentrevett/multi30k)
- Tokenizador: [bert-base-multilingual-cased](https://huggingface.co/bert-base-multilingual-cased)
