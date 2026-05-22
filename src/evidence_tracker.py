"""
evidence_tracker.py — Logger estructurado de metricas durante el training.

Captura por run:
  - Hardware (platform, device count, jax/python version, OS)
  - Step history (loss, grad_norm, t_step)
  - Throughput rolling (tokens/sec, tokens/sec/chip)
  - Samples opcionales de generacion

Output (JSON):
  evidence/<run>/hardware.json
  evidence/<run>/training_log.json
  evidence/<run>/throughput.json
  evidence/<run>/samples.jsonl
"""
import os
import json
import time
import platform
from collections import deque


class EvidenceTracker:
    """Tracker liviano. Llamar log_step() en cada iteracion."""

    def __init__(self, run_name: str = "default", evidence_dir: str = "evidence"):
        self.run_name = run_name
        self.dir = os.path.join(evidence_dir, run_name) if "/" not in evidence_dir else evidence_dir
        os.makedirs(self.dir, exist_ok=True)

        self.start_time = time.time()
        self.step_history = []
        self.throughput_history = []
        self.recent_steps = deque(maxlen=100)

        self._capture_hardware()

    # ------------------------------------------------------------------
    # Hardware snapshot
    # ------------------------------------------------------------------
    def _capture_hardware(self):
        try:
            import jax
            devs = jax.devices()
            self.hardware = {
                'platform':       devs[0].platform.upper(),
                'device_count':   len(devs),
                'device_kind':    str(getattr(devs[0], 'device_kind', 'unknown')),
                'jax_version':    jax.__version__,
                'python_version': platform.python_version(),
                'os':             platform.system(),
            }
        except Exception as e:
            self.hardware = {'error': str(e)}

        with open(os.path.join(self.dir, 'hardware.json'), 'w') as f:
            json.dump(self.hardware, f, indent=2)

    # ------------------------------------------------------------------
    # Step logging
    # ------------------------------------------------------------------
    def log_step(self, step: int, loss: float, grad_norm: float,
                 t_step: float, batch_size: int, seq_len: int):
        """Registra un paso de training."""
        self.step_history.append({
            'step':       step,
            'loss':       float(loss),
            'grad_norm':  float(grad_norm),
            't_step_s':   float(t_step),
            'time_total': time.time() - self.start_time,
        })
        self.recent_steps.append({
            'step': step, 't': t_step, 'tokens': batch_size * seq_len,
        })

    def log_throughput(self, step: int):
        """Calcula tokens/sec en la ventana reciente."""
        if len(self.recent_steps) < 5:
            return
        n_chips = self.hardware.get('device_count', 1)
        total_tokens = sum(s['tokens'] for s in self.recent_steps)
        total_time = sum(s['t'] for s in self.recent_steps)
        tok_per_s = total_tokens / max(1e-6, total_time)
        tok_per_s_per_chip = tok_per_s / n_chips

        self.throughput_history.append({
            'step':                step,
            'tok_per_s':           tok_per_s,
            'tok_per_s_per_chip':  tok_per_s_per_chip,
            'window_steps':        len(self.recent_steps),
            'window_time_s':       total_time,
            'window_tokens':       total_tokens,
        })

    def log_sample(self, step: int, prompt: str, generated: str):
        """Registra una muestra de generacion (opcional)."""
        path = os.path.join(self.dir, 'samples.jsonl')
        with open(path, 'a', encoding='utf-8') as f:
            f.write(json.dumps({
                'step': step, 'prompt': prompt, 'generated': generated,
                'timestamp': time.time(),
            }, ensure_ascii=False) + '\n')

    # ------------------------------------------------------------------
    # Persistencia
    # ------------------------------------------------------------------
    def save(self):
        """Persiste todo a disco. Idempotente: se puede llamar varias veces."""
        with open(os.path.join(self.dir, 'training_log.json'), 'w') as f:
            json.dump({
                'run_name':    self.run_name,
                'start_time':  self.start_time,
                'duration_s':  time.time() - self.start_time,
                'steps_total': len(self.step_history),
                'hardware':    self.hardware,
                'history':     self.step_history,
            }, f, indent=2)

        if self.throughput_history:
            with open(os.path.join(self.dir, 'throughput.json'), 'w') as f:
                json.dump({
                    'run_name': self.run_name,
                    'hardware': self.hardware,
                    'throughput_history': self.throughput_history,
                    'avg_tok_per_s_per_chip':
                        sum(t['tok_per_s_per_chip'] for t in self.throughput_history) /
                        max(1, len(self.throughput_history)),
                    'peak_tok_per_s_per_chip':
                        max((t['tok_per_s_per_chip'] for t in self.throughput_history),
                            default=0.0),
                }, f, indent=2)

    def summary(self) -> dict:
        """Snapshot resumido para impresion final."""
        if not self.step_history:
            return {'status': 'no data'}
        first = self.step_history[0]['loss']
        last = self.step_history[-1]['loss']
        avg_tp = peak_tp = 0.0
        if self.throughput_history:
            avg_tp = sum(t['tok_per_s_per_chip'] for t in self.throughput_history) / \
                     len(self.throughput_history)
            peak_tp = max(t['tok_per_s_per_chip'] for t in self.throughput_history)
        return {
            'run_name':                  self.run_name,
            'steps_total':               len(self.step_history),
            'duration_min':              (time.time() - self.start_time) / 60,
            'loss_first':                first,
            'loss_last':                 last,
            'loss_drop':                 first - last,
            'avg_throughput_tok_s_chip': avg_tp,
            'peak_throughput_tok_s_chip': peak_tp,
            'hardware':                  self.hardware,
        }
