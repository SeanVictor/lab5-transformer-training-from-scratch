"""
transformer_model.py — Transformer Encoder-Decoder em PyTorch

Reimplementação das classes dos Labs 02, 03 e 04 usando nn.Module
para que loss.backward() e optimizer.step() funcionem corretamente.

Mantém a lógica matemática idêntica aos labs anteriores:
    - Scaled Dot-Product Attention
    - Masked Self-Attention (causal mask)
    - Cross-Attention
    - FFN com ReLU
    - Add & Norm (LayerNorm)
    - Positional Encoding senoidal
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────
# Positional Encoding
# ─────────────────────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    """
    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        # Registra como buffer (não é parâmetro treinável)
        self.register_buffer("pe", pe.unsqueeze(0))   # (1, max_len, d_model)

    def forward(self, x):
        """x: (batch, seq, d_model)"""
        return x + self.pe[:, :x.size(1), :]


# ─────────────────────────────────────────────────────────────
# Scaled Dot-Product Attention
# ─────────────────────────────────────────────────────────────

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Attention(Q,K,V) = softmax( QK^T / sqrt(d_k) + mask ) V

    Q, K, V : (batch, heads, seq, d_k)
    mask    : (1, 1, seq_q, seq_k) ou None
    """
    d_k    = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

    if mask is not None:
        scores = scores + mask   # -inf nas posições mascaradas

    attn   = F.softmax(scores, dim=-1)
    output = torch.matmul(attn, V)
    return output, attn


# ─────────────────────────────────────────────────────────────
# Multi-Head Attention (h cabeças independentes)
# ─────────────────────────────────────────────────────────────

class MultiHeadAttention(nn.Module):
    """
    Divide d_model em h cabeças, aplica Scaled Dot-Product
    Attention em paralelo e concatena os resultados.
    """

    def __init__(self, d_model: int, h: int):
        super().__init__()
        assert d_model % h == 0, "d_model deve ser divisível por h"
        self.h    = h
        self.d_k  = d_model // h

        self.W_Q  = nn.Linear(d_model, d_model, bias=False)
        self.W_K  = nn.Linear(d_model, d_model, bias=False)
        self.W_V  = nn.Linear(d_model, d_model, bias=False)
        self.W_O  = nn.Linear(d_model, d_model, bias=False)

    def _split_heads(self, x):
        """(batch, seq, d_model) → (batch, h, seq, d_k)"""
        B, S, _ = x.size()
        return x.view(B, S, self.h, self.d_k).transpose(1, 2)

    def forward(self, query, key, value, mask=None):
        B = query.size(0)

        Q = self._split_heads(self.W_Q(query))
        K = self._split_heads(self.W_K(key))
        V = self._split_heads(self.W_V(value))

        out, _ = scaled_dot_product_attention(Q, K, V, mask)

        # Concatena cabeças: (batch, h, seq, d_k) → (batch, seq, d_model)
        out = out.transpose(1, 2).contiguous().view(B, -1, self.h * self.d_k)
        return self.W_O(out)


# ─────────────────────────────────────────────────────────────
# Feed-Forward Network
# ─────────────────────────────────────────────────────────────

class FeedForward(nn.Module):
    """FFN(x) = max(0, x·W1 + b1)·W2 + b2"""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.linear2(F.relu(self.linear1(x)))


# ─────────────────────────────────────────────────────────────
# Máscara Causal
# ─────────────────────────────────────────────────────────────

def create_causal_mask(seq_len: int, device):
    """
    Retorna máscara (1, 1, seq, seq) com -inf acima da diagonal.
    Compatível com broadcasting em MultiHeadAttention.
    """
    mask = torch.triu(torch.full((seq_len, seq_len), float("-inf"), device=device), diagonal=1)
    return mask.unsqueeze(0).unsqueeze(0)   # (1, 1, seq, seq)


# ─────────────────────────────────────────────────────────────
# Encoder Block
# ─────────────────────────────────────────────────────────────

class EncoderBlock(nn.Module):
    """
    Sub-camada 1: Self-Attention (sem máscara) + Add & Norm
    Sub-camada 2: FFN                          + Add & Norm
    """

    def __init__(self, d_model: int, h: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, h)
        self.ffn       = FeedForward(d_model, d_ff)
        self.norm1     = nn.LayerNorm(d_model)
        self.norm2     = nn.LayerNorm(d_model)
        self.dropout   = nn.Dropout(dropout)

    def forward(self, x, src_mask=None):
        # Self-Attention + residual
        attn_out = self.self_attn(x, x, x, src_mask)
        x = self.norm1(x + self.dropout(attn_out))
        # FFN + residual
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))
        return x


# ─────────────────────────────────────────────────────────────
# Decoder Block
# ─────────────────────────────────────────────────────────────

class DecoderBlock(nn.Module):
    """
    Sub-camada 1: Masked Self-Attention + Add & Norm
    Sub-camada 2: Cross-Attention       + Add & Norm
    Sub-camada 3: FFN                   + Add & Norm
    """

    def __init__(self, d_model: int, h: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.masked_attn = MultiHeadAttention(d_model, h)
        self.cross_attn  = MultiHeadAttention(d_model, h)
        self.ffn         = FeedForward(d_model, d_ff)
        self.norm1       = nn.LayerNorm(d_model)
        self.norm2       = nn.LayerNorm(d_model)
        self.norm3       = nn.LayerNorm(d_model)
        self.dropout     = nn.Dropout(dropout)

    def forward(self, y, z, tgt_mask=None, src_mask=None):
        # Masked Self-Attention
        attn1 = self.masked_attn(y, y, y, tgt_mask)
        y = self.norm1(y + self.dropout(attn1))
        # Cross-Attention (Q=decoder, K/V=encoder)
        attn2 = self.cross_attn(y, z, z, src_mask)
        y = self.norm2(y + self.dropout(attn2))
        # FFN
        ffn_out = self.ffn(y)
        y = self.norm3(y + self.dropout(ffn_out))
        return y


# ─────────────────────────────────────────────────────────────
# Transformer Completo
# ─────────────────────────────────────────────────────────────

class Transformer(nn.Module):
    """
    Arquitetura Encoder-Decoder completa.

    Parâmetros:
        vocab_size : tamanho do vocabulário compartilhado
        d_model    : dimensão dos embeddings (padrão: 128)
        h          : número de cabeças de atenção (padrão: 4)
        n_layers   : número de blocos Encoder e Decoder (padrão: 2)
        d_ff       : dimensão interna do FFN (padrão: 4 × d_model)
        max_len    : comprimento máximo de sequência
        dropout    : taxa de dropout
        pad_id     : ID do token de padding (ignorado no loss)
    """

    def __init__(
        self,
        vocab_size: int,
        d_model:    int   = 128,
        h:          int   = 4,
        n_layers:   int   = 2,
        d_ff:       int   = None,
        max_len:    int   = 512,
        dropout:    float = 0.1,
        pad_id:     int   = 0,
    ):
        super().__init__()
        d_ff = d_ff or d_model * 4

        self.d_model    = d_model
        self.pad_id     = pad_id

        # Embeddings
        self.src_embed  = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.tgt_embed  = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_enc    = PositionalEncoding(d_model, max_len)

        # Pilhas
        self.encoder    = nn.ModuleList([EncoderBlock(d_model, h, d_ff, dropout) for _ in range(n_layers)])
        self.decoder    = nn.ModuleList([DecoderBlock(d_model, h, d_ff, dropout) for _ in range(n_layers)])

        # Projeção final → vocabulário
        self.out_proj   = nn.Linear(d_model, vocab_size)

        # Inicialização Xavier
        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode(self, src):
        """
        src : (batch, seq_src)  LongTensor
        Retorna Z : (batch, seq_src, d_model)
        """
        x = self.pos_enc(self.src_embed(src) * math.sqrt(self.d_model))
        for block in self.encoder:
            x = block(x)
        return x

    def decode(self, tgt, z):
        """
        tgt : (batch, seq_tgt)  LongTensor
        z   : (batch, seq_src, d_model)
        Retorna logits : (batch, seq_tgt, vocab_size)
        """
        seq_tgt = tgt.size(1)
        causal  = create_causal_mask(seq_tgt, tgt.device)

        y = self.pos_enc(self.tgt_embed(tgt) * math.sqrt(self.d_model))
        for block in self.decoder:
            y = block(y, z, tgt_mask=causal)

        logits = self.out_proj(y)   # (batch, seq_tgt, vocab_size)
        return logits

    def forward(self, src, tgt):
        """
        Forward pass completo.
        src : (batch, seq_src)
        tgt : (batch, seq_tgt)  — deslocado em 1 posição para a direita
        Retorna logits : (batch, seq_tgt, vocab_size)
        """
        z      = self.encode(src)
        logits = self.decode(tgt, z)
        return logits


# ─────────────────────────────────────────────────────────────
# Smoke-test
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    VOCAB = 1000
    B, S  = 2, 20

    model  = Transformer(vocab_size=VOCAB, d_model=128, h=4, n_layers=2)
    src    = torch.randint(1, VOCAB, (B, S))
    tgt    = torch.randint(1, VOCAB, (B, S))
    logits = model(src, tgt)

    print(f"[Transformer] src: {src.shape}  tgt: {tgt.shape}  →  logits: {logits.shape}")
    total = sum(p.numel() for p in model.parameters())
    print(f"  Parâmetros totais: {total:,}")
    print("  ✓ transformer_model.py OK")
