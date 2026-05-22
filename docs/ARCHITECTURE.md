# Arquitectura del modelo

Transformer decoder estándar implementado en Flax. Diseño minimalista y
modular para facilitar experimentación.

## Diagrama de alto nivel

```
input_ids (B, S)
      │
      ▼
  Embedding (vocab → d_model)
      │
      ▼
  ┌─────────────────────────────┐
  │ N × TransformerBlock        │
  │                             │
  │   x ─ RMSNorm ─ Attention ─ + (residual)
  │   │                         │
  │   └ RMSNorm ─ SwiGLU ───── + (residual)
  └─────────────────────────────┘
      │
      ▼
  RMSNorm final
      │
      ▼
  Linear (weight-tied con embedding) → logits (B, S, vocab)
```

## Componentes

### `ModelConfig` (dataclass)

| Campo | Default | Descripción |
|-------|---------|-------------|
| `vocab_size` | 64000 | Tamaño del vocabulario BPE |
| `d_model` | 128 | Dimensión del embedding |
| `n_layers` | 2 | Número de bloques transformer |
| `n_heads` | 2 | Cabezas de atención |
| `ffn_hidden` | 512 | Dimensión hidden del FFN |
| `max_seq_len` | 64 | Longitud máxima de secuencia |
| `rope_theta` | 10000.0 | Base de RoPE (mayor = contexto más largo) |
| `rms_eps` | 1e-6 | Epsilon de RMSNorm |

### `SelfAttention`

Multi-head self-attention con:

- **RoPE** (Rotary Position Embeddings, Su et al. 2021): aplica rotaciones
  en el plano complejo a Q y K, codificando posición sin parámetros
  adicionales.
- **Máscara causal**: matriz triangular inferior para LM.
- **Proyecciones sin bias**: Q, K, V, O son `nn.Dense(d_model, use_bias=False)`.

```python
q, k, v = Wq(x), Wk(x), Wv(x)   # split en n_heads
q, k = apply_rope(q, k, cos, sin)
attn = softmax((q @ k.T) / sqrt(d_k))
out = Wo(attn @ v)
```

### `SwiGLU` (FFN)

Activación SwiGLU (Shazeer 2020, usada en LLaMA, PaLM):

```python
ffn(x) = down( silu(gate(x)) * up(x) )
```

Tres proyecciones lineales sin bias. La activación `silu(gate) * up` reemplaza
la GELU clásica.

### `TransformerBlock` (pre-norm)

```python
x = x + Attention(RMSNorm(x))
x = x + SwiGLU(RMSNorm(x))
```

Variante **pre-norm** (norm antes del bloque): más estable en training
profundo que post-norm.

### Weight tying

El LM head **no** es una capa Dense aparte. Reusa la matriz de embedding:

```python
logits = x_final @ embedding.embedding.T
```

Esto ahorra `vocab_size × d_model` parámetros y mejora la generalización
en modelos chicos.

## Detalles de implementación

### RoPE: precomputado por forward

Las frecuencias `(cos, sin)` se recomputan dentro de `SelfAttention` cada
forward porque la longitud de secuencia puede variar. En producción con
longitud fija, se puede cachear como parámetro estático.

### RMSNorm vs LayerNorm

RMSNorm (Zhang & Sennrich 2019) calcula `x / RMS(x) * gamma` sin centrar.
~25% más rápido que LayerNorm y empíricamente equivalente. Usado en
LLaMA, T5-v1.1.

### Sin dropout

El modelo no incluye dropout. Para modelos chicos con poco data, dropout
puede degradar más que regularizar (el modelo ya está sub-entrenado).
Para escalas mayores, agregar `nn.Dropout` después de attention y FFN.

### Sin bias

Ninguna capa lineal tiene bias. Convención de LLaMA y de la mayoría de
LLMs modernos: el bias del FFN/attention raramente mejora y simplifica
inicialización.

## Inicialización

Defaults de Flax:

- `nn.Dense`: `lecun_normal` para kernel (var=1/fan_in).
- `nn.Embed`: `normal(stddev=1.0)`.
- `nn.RMSNorm`: gamma init en 1.0.

Para inicialización más cuidadosa (escala con d_model), se puede usar
`nn.initializers.normal(stddev=0.02)` como en GPT-2.

## Conteo de parámetros (ejemplo: D=128, L=2, H=2)

| Componente | Parámetros |
|------------|------------|
| Embedding (64000 × 128) | ~8.2M |
| 2 × Attention (4 × 128²) | ~131k |
| 2 × SwiGLU (3 × 128 × 512) | ~393k |
| 2 × Norms | <1k |
| Final norm | <1k |
| **Total** | **~14M** |

El embedding domina el conteo (60%). Esto es típico en LMs pequeños con
vocab grande.

## Extensiones posibles

Para escalar a modelos más grandes, considerar:

- **Grouped Query Attention (GQA)**: comparte K/V entre cabezas Q.
- **Flash Attention**: tiled implementation O(N) en memoria.
- **KV cache**: para inferencia incremental sin recomputar.
- **Mixture of Experts**: routing top-k a sub-FFNs.
- **Quantización**: INT8 / 4-bit para inference.

Estas extensiones no están incluidas en este repositorio para mantener
el código pedagógico y enfocado.
