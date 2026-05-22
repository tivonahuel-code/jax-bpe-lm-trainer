"""
train.py — Training de un transformer LM en JAX/Flax.

Caracteristicas:
  - Gradient accumulation (batch efectivo grande sin mas RAM)
  - Checkpoint + resume automatico
  - Eval periodico sobre val split
  - EvidenceTracker (logs JSON estructurados)
  - NaN guard con checkpoint de fallo
  - Sampling aleatorio o secuencial del corpus

Uso:
    python train.py --corpus path/to/tokens.npy --steps 50 --accum_steps 32

Para resumir desde un checkpoint:
    python train.py --corpus ... --resume checkpoints/step_00000020.pkl
"""
import os
import sys
import time
import gc
import pickle
import argparse


# ============================================================================
# 1. ENV VARS (antes de importar JAX)
# ============================================================================
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
# Determinismo XLA en CPU
os.environ.setdefault("XLA_FLAGS",
                      "--xla_cpu_multi_thread_eigen=false "
                      "--xla_cpu_enable_fast_math=false")

import warnings
warnings.filterwarnings("ignore")


# ============================================================================
# 2. CLI
# ============================================================================
ap = argparse.ArgumentParser(description="JAX/Flax LM training")
ap.add_argument('--corpus', type=str, required=True,
                help='Path al .npy con tokens del corpus')
ap.add_argument('--steps', type=int, default=200,
                help='Numero de UPDATES reales (no micro-batches)')
ap.add_argument('--accum_steps', type=int, default=1,
                help='Gradient accumulation. batch_efectivo = batch*accum*seq')
ap.add_argument('--batch', type=int, default=1)
ap.add_argument('--seq', type=int, default=64)
ap.add_argument('--lr', type=float, default=3e-4)
ap.add_argument('--lr_min', type=float, default=3e-5)
ap.add_argument('--warmup_steps', type=int, default=5)
ap.add_argument('--clip', type=float, default=1.0,
                help='Max grad norm para gradient clipping')
ap.add_argument('--label_smoothing', type=float, default=0.1,
                help='Epsilon de label smoothing (0 = sin smoothing)')
ap.add_argument('--ckpt_dir', type=str, default='checkpoints_local')
ap.add_argument('--ckpt_interval', type=int, default=10)
ap.add_argument('--eval_interval', type=int, default=10)
ap.add_argument('--eval_batches', type=int, default=4)
ap.add_argument('--val_split', type=float, default=0.05)
ap.add_argument('--log_every', type=int, default=1)
ap.add_argument('--clear_cache_every', type=int, default=1,
                help='jax.clear_caches+gc cada N micro-steps')
ap.add_argument('--random_sampling', action='store_true', default=True,
                help='Sampling aleatorio del corpus (default True)')
ap.add_argument('--sequential', action='store_true',
                help='Sampling secuencial en vez de aleatorio')
ap.add_argument('--resume', type=str, default=None,
                help='Path a .pkl para resumir')
ap.add_argument('--run_name', type=str, default=None)

# Modelo
ap.add_argument('--vocab_size', type=int, default=64000)
ap.add_argument('--d_model', type=int, default=128)
ap.add_argument('--n_layers', type=int, default=2)
ap.add_argument('--n_heads', type=int, default=2)
ap.add_argument('--ffn_hidden', type=int, default=512)
ap.add_argument('--rope_theta', type=float, default=10000.0)

args = ap.parse_args()
random_sampling = args.random_sampling and not args.sequential


# ============================================================================
# 3. IMPORTS PESADOS
# ============================================================================
import jax
import jax.numpy as jnp
import numpy as np
import optax

from src.model import TransformerLM, ModelConfig
from src.data_pipeline import make_batch
from src.evidence_tracker import EvidenceTracker


# ============================================================================
# 4. HELPERS
# ============================================================================
def _rss_mb():
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024
    except Exception:
        return -1


def _count_params(p):
    return sum(x.size for x in jax.tree.leaves(p))


def save_checkpoint(params, opt_state, step, history, ckpt_dir):
    os.makedirs(ckpt_dir, exist_ok=True)
    path = os.path.join(ckpt_dir, f"step_{step:08d}.pkl")
    with open(path, "wb") as f:
        pickle.dump({
            'params': params,
            'opt_state': opt_state,
            'step': step,
            'history': history,
        }, f)
    size_mb = os.path.getsize(path) / 1e6
    print(f"  [CKPT] {path} ({size_mb:.1f} MB)", flush=True)
    return path


def load_checkpoint(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def build_optimizer(total_steps, warmup_steps, lr_peak, lr_min, clip_norm):
    """Optimizer chain: grad clipping -> AdamW con warmup-cosine schedule."""
    decay_steps = max(1, total_steps - warmup_steps)
    if warmup_steps > 0:
        schedule = optax.warmup_cosine_decay_schedule(
            init_value=0.0,
            peak_value=lr_peak,
            warmup_steps=warmup_steps,
            decay_steps=total_steps,
            end_value=lr_min,
        )
    else:
        schedule = optax.cosine_decay_schedule(lr_peak, decay_steps, alpha=lr_min/lr_peak)
    return optax.chain(
        optax.clip_by_global_norm(clip_norm),
        optax.adamw(schedule, b1=0.9, b2=0.95, weight_decay=0.01),
    )


# ============================================================================
# 5. MAIN
# ============================================================================
def main():
    run_name = args.run_name or f"run_b{args.batch}s{args.seq}_lr{args.lr:g}_a{args.accum_steps}"

    print("=" * 72)
    print("  JAX/Flax Language Model Training")
    print("=" * 72)

    # ---- Corpus ----
    if not os.path.exists(args.corpus):
        print(f"[ERROR] No existe corpus: {args.corpus}")
        sys.exit(1)

    tokens = np.load(args.corpus)
    n_total = len(tokens)
    n_val = int(n_total * args.val_split)
    train_tokens = tokens[:-n_val] if n_val > args.seq * 2 else tokens
    val_tokens = tokens[-n_val:] if n_val > args.seq * 2 else None

    print(f"  Corpus:    {args.corpus}")
    print(f"  Tokens:    {n_total:,} ({n_total/1e6:.2f}M)")
    print(f"  Train/Val: {len(train_tokens)/1e6:.2f}M / "
          f"{(len(val_tokens)/1e6 if val_tokens is not None else 0):.2f}M")
    print(f"  Vocab:     {args.vocab_size:,}")
    print(f"  Modelo:    D={args.d_model} L={args.n_layers} H={args.n_heads} "
          f"FFN={args.ffn_hidden}")
    print(f"  Sampling:  {'random' if random_sampling else 'sequential'}")
    print(f"  Batch:     {args.batch} x seq {args.seq} x accum {args.accum_steps} "
          f"= {args.batch*args.seq*args.accum_steps} tokens/update")
    print(f"  Steps:     {args.steps}")
    print(f"  LR:        {args.lr} -> {args.lr_min} (warmup {args.warmup_steps}, "
          f"clip {args.clip})")
    print(f"  RAM:       {_rss_mb():.0f} MB")
    print("=" * 72)

    # ---- Modelo ----
    config = ModelConfig(
        vocab_size=args.vocab_size, d_model=args.d_model,
        n_layers=args.n_layers, n_heads=args.n_heads,
        ffn_hidden=args.ffn_hidden, max_seq_len=args.seq,
        rope_theta=args.rope_theta,
    )
    model = TransformerLM(config=config)

    key = jax.random.PRNGKey(42)
    dummy = jnp.ones((args.batch, args.seq), dtype=jnp.int32)

    print(f"\n[INIT] model.init() ...")
    t0 = time.time()
    params = model.init(key, dummy)['params']
    t_init = time.time() - t0
    n_p = _count_params(params)
    print(f"[INIT] OK en {t_init:.1f}s | {n_p/1e6:.2f}M params | RAM: {_rss_mb():.0f} MB")

    # ---- Optimizer ----
    warmup = min(args.warmup_steps, max(1, args.steps - 1))
    optimizer = build_optimizer(args.steps, warmup, args.lr, args.lr_min, args.clip)
    opt_state = optimizer.init(params)
    print(f"[OPT]  AdamW + clip={args.clip} + cosine warmup={warmup}")

    # ---- Resume ----
    start_step = 0
    history = []
    if args.resume:
        print(f"[RESUME] cargando {args.resume}")
        ck = load_checkpoint(args.resume)
        params = ck['params']
        opt_state = ck['opt_state']
        start_step = ck['step']
        history = ck.get('history', [])
        print(f"[RESUME] desde step {start_step}")

    # ---- Loss y step ----
    def loss_fn(p, batch):
        logits = model.apply({'params': p}, batch['input'])
        if args.label_smoothing > 0:
            eps = args.label_smoothing
            V = logits.shape[-1]
            one_hot = jax.nn.one_hot(batch['target'], V)
            smoothed = one_hot * (1.0 - eps) + (eps / V)
            log_probs = jax.nn.log_softmax(logits)
            return -(smoothed * log_probs).sum(axis=-1).mean()
        return optax.softmax_cross_entropy_with_integer_labels(
            logits, batch['target']
        ).mean()

    def micro_grad_step(p, batch):
        loss, grads = jax.value_and_grad(loss_fn)(p, batch)
        return loss, grads

    def apply_update(p, opt_s, accum_grads, n_accum):
        avg_grads = jax.tree.map(lambda g: g / n_accum, accum_grads)
        updates, new_opt = optimizer.update(avg_grads, opt_s, p)
        new_p = optax.apply_updates(p, updates)
        gn = jnp.sqrt(sum(jnp.sum(g**2) for g in jax.tree.leaves(avg_grads)))
        return new_p, new_opt, gn

    def eval_step(p, batch):
        logits = model.apply({'params': p}, batch['input'])
        return optax.softmax_cross_entropy_with_integer_labels(
            logits, batch['target']
        ).mean()

    # ---- Tracker ----
    tracker = EvidenceTracker(run_name=run_name, evidence_dir="evidence")
    print(f"[EVIDENCE] dir=evidence/{run_name}")

    # ---- Loop ----
    accum = args.accum_steps
    tokens_per_update = args.batch * args.seq * accum
    print(f"\n[LOOP] {args.steps - start_step} updates | accum={accum} | "
          f"batch_efectivo={tokens_per_update} tokens")
    print("=" * 72)
    t_loop0 = time.time()
    best_val_loss = float('inf')
    global_micro = start_step * accum

    try:
        for step in range(start_step + 1, args.steps + 1):
            t_step = time.time()
            accum_grads = None
            accum_loss_sum = 0.0

            for _ in range(accum):
                global_micro += 1
                batch = make_batch(
                    train_tokens, global_micro, args.batch, args.seq,
                    random_sampling=random_sampling,
                )
                loss, grads = micro_grad_step(params, batch)
                accum_loss_sum += float(loss)

                if accum_grads is None:
                    accum_grads = grads
                else:
                    accum_grads = jax.tree.map(
                        lambda a, b: a + b, accum_grads, grads
                    )

                del batch, loss, grads
                if global_micro % args.clear_cache_every == 0:
                    jax.clear_caches()
                    gc.collect()

            params, opt_state, gn = apply_update(params, opt_state, accum_grads, accum)
            del accum_grads
            lv, gv = accum_loss_sum / accum, float(gn)
            t_step = time.time() - t_step

            history.append({'step': step, 'loss': lv, 'gn': gv, 't': t_step})
            tracker.log_step(step, lv, gv, t_step, args.batch * accum, args.seq)

            if not np.isfinite(lv) or not np.isfinite(gv):
                print(f"\n[FAIL] update {step}: NaN (loss={lv}, gn={gv})")
                tracker.save()
                save_checkpoint(params, opt_state, step, history,
                                args.ckpt_dir + "_FAIL")
                sys.exit(1)

            if step % 10 == 0:
                tracker.log_throughput(step)

            if step % args.log_every == 0 or step == start_step + 1:
                elapsed = time.time() - t_loop0
                steps_done = step - start_step
                tps = steps_done * tokens_per_update / elapsed
                eta_min = (args.steps - step) * t_step / 60
                print(f"  update {step:5d}/{args.steps} | loss={lv:.4f} "
                      f"gn={gv:.3f} | t={t_step:.1f}s | {tps:.0f} tok/s | "
                      f"RAM={_rss_mb():.0f} MB | ETA {eta_min:.0f}min",
                      flush=True)

            if step % args.eval_interval == 0 and val_tokens is not None:
                val_losses = []
                for vi in range(args.eval_batches):
                    vb = make_batch(val_tokens, step + vi * 7919,
                                    args.batch, args.seq,
                                    random_sampling=True)
                    val_losses.append(float(eval_step(params, vb)))
                val_loss = float(np.mean(val_losses))
                ppl = float(np.exp(min(val_loss, 20.0)))
                print(f"  [EVAL] update {step} | val_loss={val_loss:.4f} "
                      f"ppl={ppl:.1f}", flush=True)
                tracker.step_history[-1]['val_loss'] = val_loss
                tracker.step_history[-1]['perplexity'] = ppl
                if val_loss < best_val_loss:
                    best_val_loss = val_loss

            if step % 10 == 0:
                tracker.save()

            if step % args.ckpt_interval == 0 and step > start_step:
                save_checkpoint(params, opt_state, step, history, args.ckpt_dir)

    except KeyboardInterrupt:
        print("\n\n[PAUSED] Interrupcion del usuario.")
        tracker.save()
        save_checkpoint(params, opt_state, step, history, args.ckpt_dir)
        print("[PAUSED] Checkpoint y evidencia guardados; resume con --resume")
        sys.exit(0)

    # ---- Final ----
    save_checkpoint(params, opt_state, args.steps, history, args.ckpt_dir)
    tracker.save()
    summ = tracker.summary()

    losses = [h['loss'] for h in history]
    drop = (sum(losses[:3]) / 3) - (sum(losses[-3:]) / 3) if len(losses) >= 6 else 0
    print()
    print("=" * 72)
    print(f"  RESULTADO")
    print("=" * 72)
    print(f"  Steps:         {summ['steps_total']}")
    print(f"  Duracion:      {summ['duration_min']:.1f} min")
    print(f"  Loss inicial:  {summ['loss_first']:.4f}")
    print(f"  Loss final:    {summ['loss_last']:.4f}")
    print(f"  Loss min:      {min(losses):.4f}")
    print(f"  Drop (3v3):    {drop:+.4f}")
    if best_val_loss < float('inf'):
        print(f"  Best val:      {best_val_loss:.4f}")
    print(f"  Throughput:    {summ['avg_throughput_tok_s_chip']:.0f} tok/s (avg)")
    print("=" * 72)


if __name__ == "__main__":
    main()
