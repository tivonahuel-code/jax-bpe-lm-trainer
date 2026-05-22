# JAX/Flax Language Model Training Pipeline

End-to-end pipeline para entrenar modelos de lenguaje pequeños en CPU
usando JAX/Flax, con tokenizador BPE personalizado entrenado sobre un
corpus multilingüe curado.

Este repositorio contiene:

- **Pipeline de training** con gradient accumulation, checkpoint resume,
  eval periódico y tracking estructurado de métricas.
- **Tokenizador BPE 64k** entrenado sobre 4.6 GB de texto curado
  (español, inglés técnico, código, matemáticas, finanzas).
- **Modelo transformer** implementado en Flax con RoPE, weight tying y
  arquitectura modular.
- **REPL interactivo** para generar texto con un checkpoint entrenado.
- **Evidencia documentada** de convergencia validada (loss bajando en
  validation).

---

## Resultados validados

| Métrica | Valor |
|---------|-------|
| Hardware | CPU (AMD Ryzen 9 9900X, 16 GB DDR5) |
| Modelo | ~14M parámetros (D=128, L=2, H=2) |
| Tokenizer | BPE 64.000 tokens (HuggingFace `tokenizers`) |
| Corpus de tokenizer | 4.6 GB (decontaminado y deduplicado) |
| Tokens del corpus | 1.105M (validation: 5%) |
| Batch efectivo | 2.048 tokens/update (gradient accumulation 32x) |
| Mejor val_loss | 11.48 (ppl 96k) — modelo en early training |
| Drop de val_loss | -0.16 nat en 20 updates |
| Throughput inferencia | 18-23 tok/s en CPU post-JIT |

El modelo es de **escala demostrativa** (~55k tokens vistos). Su propósito
en este repositorio es validar que el pipeline completo funciona end-to-end,
no producir un modelo competitivo.

Ver [`docs/EVIDENCE.md`](docs/EVIDENCE.md) para resultados completos y
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) para la arquitectura.

---

## Instalación

```bash
pip install -r requirements.txt
```

**Requisitos:**

- Python ≥ 3.11
- JAX ≥ 0.9 (CPU; GPU/TPU opcional)
- 8 GB RAM mínimo, 16 GB recomendado

---

## Uso

### 1. Entrenar el modelo

```bash
python train.py \
  --corpus path/to/corpus_ids.npy \
  --steps 50 \
  --accum_steps 32 \
  --batch 1 \
  --seq 64 \
  --lr 1e-4 \
  --eval_interval 5 \
  --ckpt_interval 1
```

**Argumentos clave:**

- `--steps`: número de updates reales (cada update agrega `accum_steps`
  micro-batches).
- `--accum_steps`: gradient accumulation. Multiplica el batch efectivo
  sin más RAM. Recomendado: `batch * accum * seq ≥ 2048 tokens`.
- `--lr`: learning rate. Para modelos ~14M, sweet spot 1e-4 a 3e-4.
- `--resume path.pkl`: resume desde un checkpoint anterior.

Salida:

- `evidence/<run_name>/training_log.json` — historial completo
- `evidence/<run_name>/throughput.json` — tokens/seg
- `evidence/<run_name>/hardware.json` — info del sistema
- `checkpoints_local/step_*.pkl` — checkpoints periódicos

### 2. Monitorear progreso

```bash
python show_results.py
```

Genera `RESULTADOS.txt` con un snapshot del estado actual (curva de loss,
throughput, último output, ETA estimado).

### 3. Interactuar con el modelo entrenado

```bash
python interact.py --ckpt checkpoints_local/step_00000020.pkl
```

Carga un checkpoint y abre un REPL. Permite generar texto con sampling
configurable (`temperature`, `top_k`, `max_tokens`).

---

## Estructura del repositorio

```
.
├── README.md
├── LICENSE
├── requirements.txt
├── train.py                       # Script de training
├── interact.py                    # REPL de inferencia
├── show_results.py                # Monitor de progreso
├── tokenizer/                     # BPE 64k entrenado
│   ├── tokenizer.json             # HF tokenizer (formato unificado)
│   ├── vocab.json
│   ├── merges.json
│   ├── tokenizer_config.json
│   └── stats.json                 # Métricas del entrenamiento BPE
├── src/
│   ├── __init__.py
│   ├── model.py                   # Transformer + capas
│   ├── data_pipeline.py           # Tokenización y batching
│   └── evidence_tracker.py        # Logging estructurado JSON
└── docs/
    ├── ARCHITECTURE.md            # Descripción técnica del modelo
    ├── TOKENIZER.md               # Detalles del BPE
    └── EVIDENCE.md                # Resultados de training
```

---

## Notas técnicas

### Eager mode vs JIT

El script de training usa **eager mode** (sin `@jax.jit` en el loop
principal) porque en CPU con clear_caches frecuente se observa
convergencia más estable que con JIT, a costa de menor velocidad. En
TPU/GPU se recomendaría activar JIT.

### Reproducibilidad

- Seed global = 42 en `jax.random.PRNGKey`.
- Batching aleatorio reproducible (seeded por step).
- XLA configurado con `--xla_cpu_multi_thread_eigen=false
  --xla_cpu_enable_fast_math=false` para mayor determinismo.

### Limitaciones honestas

- Modelo de **14M parámetros** entrenado con **~55k tokens vistos**:
  insuficiente para generar texto coherente (Chinchilla requiere
  ~280M para esta escala). La salida del REPL son tokens válidos del
  vocabulario pero sin estructura sintáctica.
- CPU es **lento** (~120 min por update con batch_efectivo=2048). El
  pipeline está diseñado para escalar a GPU/TPU sin cambios estructurales.
- El tracker mide tokens/seg y throughput por chip, listo para
  comparación cross-platform.

---

## Licencia

Apache License 2.0. Ver [LICENSE](LICENSE).

---

## Cita

Si usás este código:

```bibtex
@misc{nauruon_jax_pipeline_2026,
  title  = {JAX/Flax Language Model Training Pipeline},
  author = {Ahuel, Tivon},
  year   = {2026},
  note   = {GitHub repository}
}
```
