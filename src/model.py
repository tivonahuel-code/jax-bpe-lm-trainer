"""
model.py — Transformer decoder en Flax.

Arquitectura:
  - Token embedding (Embed)
  - N capas de:
      RMSNorm -> Self-Attention con RoPE -> residual
      RMSNorm -> FFN (SwiGLU) -> residual
  - RMSNorm final
  - LM head (weight-tied con embedding)

Hiperparametros via Config dataclass.
"""
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import flax.linen as nn


# ============================================================================
# CONFIG
# ============================================================================
@dataclass
class ModelConfig:
    """Hiperparametros del modelo."""
    vocab_size:   int = 64000
    d_model:      int = 128
    n_layers:     int = 2
    n_heads:      int = 2
    ffn_hidden:   int = 512
    max_seq_len:  int = 64
    rope_theta:   float = 10_000.0
    rms_eps:      float = 1e-6


# ============================================================================
# ROPE (Rotary Position Embeddings)
# ============================================================================
def _build_rope_cache(seq_len: int, head_dim: int, theta: float):
    """Precomputa (cos, sin) para RoPE."""
    freqs = 1.0 / (theta ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim))
    positions = jnp.arange(seq_len, dtype=jnp.float32)
    angles = jnp.outer(positions, freqs)
    cos = jnp.concatenate([jnp.cos(angles), jnp.cos(angles)], axis=-1)
    sin = jnp.concatenate([jnp.sin(angles), jnp.sin(angles)], axis=-1)
    return cos, sin


def _rotate_half(x):
    """Helper de RoPE: rota la segunda mitad del vector y la niega."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return jnp.concatenate([-x2, x1], axis=-1)


def _apply_rope(q, k, cos, sin):
    """Aplica rotacion RoPE a Q y K."""
    seq_len = q.shape[2]
    cos = cos[None, None, :seq_len, :]
    sin = sin[None, None, :seq_len, :]
    q_rope = (q * cos) + (_rotate_half(q) * sin)
    k_rope = (k * cos) + (_rotate_half(k) * sin)
    return q_rope, k_rope


# ============================================================================
# SELF-ATTENTION
# ============================================================================
class SelfAttention(nn.Module):
    """Multi-head self-attention con RoPE y mascara causal."""
    config: ModelConfig

    @nn.compact
    def __call__(self, x):
        cfg = self.config
        B, S, D = x.shape
        head_dim = D // cfg.n_heads

        q = nn.Dense(D, use_bias=False, name='q_proj')(x)
        k = nn.Dense(D, use_bias=False, name='k_proj')(x)
        v = nn.Dense(D, use_bias=False, name='v_proj')(x)

        q = q.reshape(B, S, cfg.n_heads, head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, S, cfg.n_heads, head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, S, cfg.n_heads, head_dim).transpose(0, 2, 1, 3)

        cos, sin = _build_rope_cache(S, head_dim, cfg.rope_theta)
        q, k = _apply_rope(q, k, cos, sin)

        scale = head_dim ** -0.5
        attn = jnp.matmul(q, k.swapaxes(-2, -1)) * scale

        # Mascara causal
        causal = jnp.tril(jnp.ones((S, S), dtype=jnp.bool_))
        attn = jnp.where(causal[None, None], attn, -1e9)
        attn = jax.nn.softmax(attn, axis=-1)

        out = jnp.matmul(attn, v)
        out = out.transpose(0, 2, 1, 3).reshape(B, S, D)

        return nn.Dense(D, use_bias=False, name='o_proj')(out)


# ============================================================================
# FFN (SwiGLU)
# ============================================================================
class SwiGLU(nn.Module):
    """Feed-forward con activacion SwiGLU (Shazeer 2020, usado en Llama)."""
    config: ModelConfig

    @nn.compact
    def __call__(self, x):
        h = self.config.ffn_hidden
        gate = nn.Dense(h, use_bias=False, name='gate')(x)
        up   = nn.Dense(h, use_bias=False, name='up')(x)
        x    = nn.silu(gate) * up
        return nn.Dense(self.config.d_model, use_bias=False, name='down')(x)


# ============================================================================
# BLOCK
# ============================================================================
class TransformerBlock(nn.Module):
    """Bloque pre-norm: x -> norm -> attn -> add -> norm -> ffn -> add."""
    config: ModelConfig

    @nn.compact
    def __call__(self, x):
        x = x + SelfAttention(self.config, name='attn')(
            nn.RMSNorm(self.config.rms_eps, name='attn_norm')(x)
        )
        x = x + SwiGLU(self.config, name='ffn')(
            nn.RMSNorm(self.config.rms_eps, name='ffn_norm')(x)
        )
        return x


# ============================================================================
# MODELO COMPLETO
# ============================================================================
class TransformerLM(nn.Module):
    """
    Transformer language model con weight tying.

    Forward:
        ids -> embedding -> [N blocks] -> norm -> logits via embedding.T
    """
    config: ModelConfig = field(default_factory=ModelConfig)

    def setup(self):
        self.embedding = nn.Embed(self.config.vocab_size, self.config.d_model)
        self.blocks = [
            TransformerBlock(self.config, name=f'block_{i}')
            for i in range(self.config.n_layers)
        ]
        self.final_norm = nn.RMSNorm(self.config.rms_eps, name='final_norm')

    def __call__(self, ids):
        x = self.embedding(ids)
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        # Weight tying: logits = x @ embedding.T
        logits = jnp.dot(x, self.embedding.embedding.T)
        return logits


__all__ = ['ModelConfig', 'TransformerLM']
