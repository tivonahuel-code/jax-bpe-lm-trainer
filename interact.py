"""
interact.py — REPL interactivo con un checkpoint entrenado.

Carga un checkpoint .pkl + el tokenizer y genera texto autoregresivamente
con sampling configurable (top-k + temperature).

Uso:
    python interact.py --ckpt checkpoints_local/step_00000020.pkl
    python interact.py --ckpt ... --temperature 1.0 --top_k 50 --max_tokens 30
"""
import os
import sys
import time
import pickle
import argparse

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS",
                      "--xla_cpu_multi_thread_eigen=false "
                      "--xla_cpu_enable_fast_math=false")
import warnings
warnings.filterwarnings("ignore")


# ============================================================================
# CLI
# ============================================================================
ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', type=str, required=True,
                help='Path al .pkl del checkpoint')
ap.add_argument('--tokenizer', type=str, default='tokenizer/tokenizer.json',
                help='Path al tokenizer (.json)')
ap.add_argument('--max_tokens', type=int, default=60)
ap.add_argument('--temperature', type=float, default=0.8)
ap.add_argument('--top_k', type=int, default=40,
                help='Top-k sampling. 0 = sin filtro')

# Modelo (debe matchear el del checkpoint)
ap.add_argument('--vocab_size', type=int, default=64000)
ap.add_argument('--d_model', type=int, default=128)
ap.add_argument('--n_layers', type=int, default=2)
ap.add_argument('--n_heads', type=int, default=2)
ap.add_argument('--ffn_hidden', type=int, default=512)
ap.add_argument('--seq_len', type=int, default=64)
ap.add_argument('--rope_theta', type=float, default=10000.0)

args = ap.parse_args()


# ============================================================================
# Imports pesados
# ============================================================================
import jax
import jax.numpy as jnp
import numpy as np

from src.model import TransformerLM, ModelConfig
from src.data_pipeline import load_tokenizer


# ============================================================================
# Cargar tokenizer
# ============================================================================
print("=" * 70)
print("  Interactive REPL con LM entrenado")
print("=" * 70)

print(f"\n[1/3] Cargando tokenizer desde '{args.tokenizer}'...")
tok = load_tokenizer(args.tokenizer)
vocab_size = tok.get_vocab_size()
print(f"      Vocab size: {vocab_size}")

def _try_id(*names):
    for n in names:
        try:
            tid = tok.token_to_id(n)
            if tid is not None:
                return tid
        except Exception:
            pass
    return None

bos_id = _try_id("<bos>", "<BOS>", "[BOS]") or 1
eos_id = _try_id("<eos>", "<EOS>", "[EOS]") or 2
pad_id = _try_id("<pad>", "<PAD>", "[PAD]") or 0
print(f"      BOS={bos_id} EOS={eos_id} PAD={pad_id}")


# ============================================================================
# Cargar checkpoint
# ============================================================================
print(f"\n[2/3] Cargando checkpoint: {args.ckpt}")
if not os.path.exists(args.ckpt):
    print(f"[ERROR] No existe: {args.ckpt}")
    sys.exit(1)

t0 = time.time()
with open(args.ckpt, 'rb') as f:
    ck = pickle.load(f)
params = ck['params']
step_trained = ck.get('step', '?')
print(f"      Step entrenado: {step_trained}")
print(f"      Carga: {time.time() - t0:.1f}s")


# ============================================================================
# Modelo + JIT warmup
# ============================================================================
print(f"\n[3/3] Instanciando modelo y compilando JIT (~30-60s en CPU)...")
config = ModelConfig(
    vocab_size=args.vocab_size, d_model=args.d_model,
    n_layers=args.n_layers, n_heads=args.n_heads,
    ffn_hidden=args.ffn_hidden, max_seq_len=args.seq_len,
    rope_theta=args.rope_theta,
)
model = TransformerLM(config=config)


@jax.jit
def forward_jit(params, ids_padded):
    return model.apply({'params': params}, ids_padded)


MAX_SEQ = args.seq_len
t0 = time.time()
dummy = jnp.full((1, MAX_SEQ), pad_id, dtype=jnp.int32)
_ = forward_jit(params, dummy).block_until_ready()
print(f"      JIT compilado en {time.time() - t0:.1f}s")


# ============================================================================
# Generacion
# ============================================================================
def generate(prompt: str, max_new_tokens=60, temperature=0.8, top_k=40):
    encoded = tok.encode(prompt)
    ids = list(encoded.ids)
    if not ids:
        ids = [bos_id]

    key = jax.random.PRNGKey(int(time.time() * 1000) % 2**31)
    new_tokens = []

    for _ in range(max_new_tokens):
        if len(ids) > MAX_SEQ:
            window = ids[-MAX_SEQ:]
            last_pos = MAX_SEQ - 1
        else:
            window = ids + [pad_id] * (MAX_SEQ - len(ids))
            last_pos = len(ids) - 1

        ids_arr = jnp.array([window], dtype=jnp.int32)
        logits_full = forward_jit(params, ids_arr)
        next_logits = logits_full[0, last_pos, :] / max(temperature, 0.01)

        if top_k and top_k > 0:
            top_vals, top_idx = jax.lax.top_k(next_logits, top_k)
            mask = jnp.full_like(next_logits, -1e9)
            mask = mask.at[top_idx].set(top_vals)
            next_logits = mask

        key, sub = jax.random.split(key)
        next_tok = int(jax.random.categorical(sub, next_logits))
        ids.append(next_tok)
        new_tokens.append(next_tok)

        if next_tok == eos_id:
            break

    return tok.decode(new_tokens), new_tokens


# ============================================================================
# REPL
# ============================================================================
print()
print("=" * 70)
print(f"  Listo. Checkpoint step={step_trained}, "
      f"temp={args.temperature}, top_k={args.top_k}, max={args.max_tokens}")
print()
print("  Comandos:")
print("    exit, salir, quit      salir")
print("    /temp 0.5              cambiar temperatura")
print("    /topk 50               cambiar top-k")
print("    /max 100               cambiar max_tokens")
print("=" * 70)

cur_temp = args.temperature
cur_topk = args.top_k
cur_max = args.max_tokens

while True:
    try:
        prompt = input("\n> ").strip()
        if not prompt:
            continue
        if prompt.lower() in ("exit", "salir", "quit"):
            print("[salir]")
            break

        if prompt.startswith("/temp "):
            cur_temp = float(prompt.split()[1])
            print(f"  temperatura = {cur_temp}")
            continue
        if prompt.startswith("/topk "):
            cur_topk = int(prompt.split()[1])
            print(f"  top_k = {cur_topk}")
            continue
        if prompt.startswith("/max "):
            cur_max = int(prompt.split()[1])
            print(f"  max_tokens = {cur_max}")
            continue

        t0 = time.time()
        text, new_tokens = generate(prompt, cur_max, cur_temp, cur_topk)
        elapsed = time.time() - t0
        n = len(new_tokens)

        print(f"\nLM: {text}")
        print(f"   [{n} tokens | {n/max(elapsed,1e-6):.1f} tok/s | {elapsed:.1f}s]")

    except KeyboardInterrupt:
        print("\n[salir]")
        break
    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()
