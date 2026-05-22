"""
data_pipeline.py — Tokenizacion y batching para training.

Funciones expuestas:
  - load_tokenizer(path) -> tokenizers.Tokenizer
  - tokenize_corpus(corpus_path, tokenizer, out_path) -> .npy con IDs
  - make_batch(tokens, step, batch_size, seq_len, random_sampling) -> dict
"""
import os
import numpy as np
import jax.numpy as jnp


# ============================================================================
# TOKENIZER LOADING
# ============================================================================
def load_tokenizer(path: str = "tokenizer/tokenizer.json"):
    """Carga un tokenizer HuggingFace desde JSON.

    Args:
        path: ruta al archivo tokenizer.json

    Returns:
        tokenizers.Tokenizer instance
    """
    try:
        from tokenizers import Tokenizer
    except ImportError as e:
        raise ImportError(
            "La libreria 'tokenizers' no esta instalada. "
            "Instala con: pip install tokenizers"
        ) from e

    if not os.path.exists(path):
        raise FileNotFoundError(f"No se encontro tokenizer en: {path}")

    return Tokenizer.from_file(path)


# ============================================================================
# CORPUS TOKENIZATION (opt-in helper)
# ============================================================================
def tokenize_corpus(corpus_path: str, tokenizer, out_path: str,
                    chunk_size: int = 100_000_000) -> str:
    """Tokeniza un archivo de texto grande y guarda como .npy.

    Procesa en chunks para no cargar todo en RAM.

    Args:
        corpus_path: archivo de texto plano (.txt)
        tokenizer: instance de tokenizers.Tokenizer
        out_path: archivo .npy de salida
        chunk_size: bytes por chunk al leer (default 100 MB)

    Returns:
        Path al .npy generado.
    """
    if not os.path.exists(corpus_path):
        raise FileNotFoundError(corpus_path)

    all_ids = []
    with open(corpus_path, "r", encoding="utf-8") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            ids = tokenizer.encode(chunk).ids
            all_ids.extend(ids)
            print(f"  Tokenizado: {len(all_ids):,} tokens...")

    arr = np.array(all_ids, dtype=np.int32)
    np.save(out_path, arr)
    print(f"  Guardado: {out_path} ({arr.nbytes / 1e9:.2f} GB)")
    return out_path


# ============================================================================
# BATCHING
# ============================================================================
def make_batch(tokens: np.ndarray, step: int, batch_size: int, seq_len: int,
               random_sampling: bool = True, seed: int = 42) -> dict:
    """Construye un batch para LM causal.

    Args:
        tokens: array 1-D de int32 (corpus completo tokenizado)
        step: paso actual (para seed determinista del sampling)
        batch_size: numero de secuencias por batch
        seq_len: longitud de cada secuencia
        random_sampling: True para sampling aleatorio (mas diversidad),
                         False para recorrer corpus secuencialmente
        seed: semilla base para reproducibilidad

    Returns:
        dict con 'input' (B, seq_len) y 'target' (B, seq_len) en JAX arrays.
    """
    N = len(tokens)
    window = seq_len + 1

    if random_sampling:
        rng = np.random.default_rng(seed + step)
        starts = rng.integers(0, N - window, size=batch_size)
        slab = np.stack([tokens[s:s + window] for s in starts])
    else:
        total = batch_size * window
        start = (step * total) % (N - total)
        slab = tokens[start:start + total].reshape(batch_size, window)

    return {
        'input':  jnp.asarray(slab[:, :-1], dtype=jnp.int32),
        'target': jnp.asarray(slab[:, 1:],  dtype=jnp.int32),
    }


__all__ = ['load_tokenizer', 'tokenize_corpus', 'make_batch']
