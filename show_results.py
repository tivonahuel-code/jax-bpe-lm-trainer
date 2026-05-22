"""
show_results.py — Snapshot del estado de un training run a RESULTADOS.txt.

Lee:
  evidence/<run>/training_log.json
  evidence/<run>/throughput.json
  evidence/<run>/hardware.json

Genera:
  RESULTADOS.txt con: hardware, progreso, curva de loss sparse, throughput,
                      ETA estimado y trend de la ventana reciente.
"""
import os
import json
import glob
from datetime import datetime

OUTPUT_FILE = "RESULTADOS.txt"
EVIDENCE_DIR = "evidence"


def find_latest_run(evidence_dir=EVIDENCE_DIR):
    if not os.path.isdir(evidence_dir):
        return None
    runs = sorted(
        [p for p in glob.glob(os.path.join(evidence_dir, "*")) if os.path.isdir(p)],
        key=os.path.getmtime,
    )
    return runs[-1] if runs else None


def load_json(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def fmt_duration(secs):
    if secs < 60:
        return f"{secs:.1f}s"
    if secs < 3600:
        return f"{secs/60:.1f}min"
    return f"{secs/3600:.1f}h"


def trend_indicator(values):
    if len(values) < 2:
        return "?"
    half = len(values) // 2
    first = sum(values[:half]) / half
    last = sum(values[half:]) / (len(values) - half)
    delta = first - last
    if delta > 0.01:
        return f"BAJANDO (-{delta:.3f})"
    if delta < -0.01:
        return f"SUBIENDO (+{-delta:.3f}) [warning]"
    return "PLATEAU"


def main():
    run_dir = find_latest_run()
    if run_dir is None:
        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            f.write("Sin runs en evidence/.\n")
            f.write(f"Generado: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        print(f"Sin datos. Estado en {OUTPUT_FILE}")
        return

    run_name = os.path.basename(run_dir)
    train_log = load_json(os.path.join(run_dir, "training_log.json"))
    throughput = load_json(os.path.join(run_dir, "throughput.json"))
    hw = load_json(os.path.join(run_dir, "hardware.json"))

    out = []
    out.append("=" * 72)
    out.append(f"  RESULTADOS — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    out.append(f"  Run: {run_name}")
    out.append("=" * 72)
    out.append("")

    if hw:
        out.append("HARDWARE")
        out.append(f"  Plataforma:  {hw.get('platform', '?')} x{hw.get('device_count', 1)}")
        out.append(f"  JAX:         {hw.get('jax_version', '?')}")
        out.append(f"  Python:      {hw.get('python_version', '?')}")
        out.append(f"  OS:          {hw.get('os', '?')}")
        out.append("")

    if train_log and train_log.get("history"):
        history = train_log["history"]
        n = len(history)
        first = history[0]
        last = history[-1]
        duration_s = train_log.get("duration_s", 0)

        recent_n = min(50, n)
        recent = history[-recent_n:]
        loss_recent = sum(h["loss"] for h in recent) / len(recent)
        gn_recent = sum(h["gn"] for h in recent) / len(recent)
        t_recent = sum(h["t"] for h in recent) / len(recent)
        trend = trend_indicator([h["loss"] for h in recent])

        evals = [h for h in history if "val_loss" in h]
        last_eval = evals[-1] if evals else None
        best_eval = min(evals, key=lambda h: h["val_loss"]) if evals else None

        out.append("PROGRESO")
        out.append(f"  Steps completados:  {n}")
        out.append(f"  Duracion total:     {fmt_duration(duration_s)}")
        out.append(f"  Loss inicial:       {first['loss']:.4f}")
        out.append(f"  Loss ultimo:        {last['loss']:.4f}")
        out.append(f"  Loss delta:         {first['loss'] - last['loss']:+.4f}")
        out.append(f"  Loss avg (ult {recent_n}): {loss_recent:.4f}")
        out.append(f"  Trend ult {recent_n}:     {trend}")
        out.append(f"  Grad norm avg:      {gn_recent:.3f}")
        out.append(f"  Tiempo/step avg:    {t_recent:.2f}s")
        if last_eval:
            out.append(f"  Val loss (ult):     {last_eval.get('val_loss', '?'):.4f}")
            out.append(f"  Perplexity:         {last_eval.get('perplexity', '?'):.1f}")
        if best_eval:
            out.append(f"  Best val loss:      {best_eval['val_loss']:.4f} "
                       f"(step {best_eval['step']})")
        out.append("")

        # ---- Curva sparse ----
        out.append("CURVA DE LOSS (10 puntos)")
        out.append("  Step      | Loss     | GradNorm | t_step")
        out.append("  ----------+----------+----------+--------")
        n_points = min(10, n)
        for i in range(n_points):
            idx = int((n - 1) * i / max(n_points - 1, 1))
            h = history[idx]
            out.append(
                f"  {h['step']:9d} | {h['loss']:8.4f} | "
                f"{h['gn']:8.3f} | {h['t']:5.2f}s"
            )
        out.append("")

    if throughput:
        avg = throughput.get("avg_tok_per_s_per_chip", 0)
        peak = throughput.get("peak_tok_per_s_per_chip", 0)
        out.append("THROUGHPUT")
        out.append(f"  Avg tok/s:   {avg:.0f}")
        out.append(f"  Peak tok/s:  {peak:.0f}")
        out.append("")

    out.append("=" * 72)
    out.append("Refrescar: python show_results.py")
    out.append("=" * 72)

    text = "\n".join(out)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"[OK] Estado escrito a {OUTPUT_FILE}")
    if train_log and train_log.get("history"):
        n = len(train_log["history"])
        last_loss = train_log["history"][-1]["loss"]
        print(f"     Run: {run_name}")
        print(f"     Steps: {n} | Loss: {last_loss:.4f}")


if __name__ == "__main__":
    main()
