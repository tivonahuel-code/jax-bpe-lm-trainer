# Tokenizer

BPE byte-level de 64.000 tokens entrenado sobre un corpus multilingüe
curado de 4.6 GB.

## Especificaciones

| Campo | Valor |
|-------|-------|
| **Algoritmo** | Byte-Pair Encoding (BPE) |
| **Backend** | HuggingFace `tokenizers` (Rust) |
| **Pre-tokenizer** | ByteLevel |
| **Vocabulario** | 64.000 tokens |
| **Tokens especiales** | `<pad>`, `<unk>`, `<bos>`, `<eos>`, `<sep>`, FIM tokens, `<code>`, `</code>` |
| **Corpus de entrenamiento** | 4.5 GB (`corpus_clean.txt`) |
| **Tiempo de entrenamiento** | 143 segundos |
| **Min frequency** | 2 (un par debe aparecer ≥ 2 veces para mergear) |

## Composición del corpus

El corpus es una mezcla curada de:

- **Arxiv + FineWeb-EDU + Wikipedia ES/EN + SEC filings + diálogo** (~2.7 GB)
- **OSCAR mc4-es** (~2.0 GB español multidominio)
- **Biblioteca personal de libros** (~309 MB tras deduplicación profunda):
  programación, matemáticas, finanzas, ciberseguridad, IA, gráficos GPU,
  Vulkan/OpenGL/CUDA, historia, etc.

**Decontaminación:** se filtraron explícitamente fuentes piratas
(libgen/z-lib/sci-hub/dokumen). Verificado: 0 contaminación residual.

**Limpieza profunda:**

- Eliminados 338 zero-width spaces (potenciales watermarks)
- Eliminados 47.963 caracteres invisibles (soft hyphen, ZWJ, BOMs)
- Eliminados 370.897 caracteres de control ASCII
- 92 párrafos con encoding roto removidos

## Calidad medida

Sobre un set de prueba con texto técnico mixto:

| Tipo de input | Tokens | Caracteres / token |
|---------------|--------|-------------------|
| Español técnico ("El análisis financiero...") | 12 | **5.42** |
| Código Python (`def fibonacci(...)`) | 33 | 2.18 |
| Inglés matemático ("The integral of x squared...") | 16 | 3.06 |
| Español con símbolos (∂f/∂x) | 21 | 2.81 |
| Código `import torch; model = ...` | 24 | 2.54 |
| **Promedio** | — | **~3.2 chars/token** |

Comparativa con tokenizers conocidos:

| Tokenizer | Vocab | Chars/token (español/inglés mix) |
|-----------|-------|----------------------------------|
| GPT-2 (50k) | 50.257 | ~4.0 |
| Llama 2 (32k) | 32.000 | ~3.8 |
| **Este (64k)** | 64.000 | **~3.2** |
| Llama 3 (128k) | 128.000 | ~3.0 |

Es competitivo. El vocab más grande compensa con mejor cobertura en
español + código (sin subwords largos rotos).

## Uso

### Cargar el tokenizer

```python
from tokenizers import Tokenizer

tok = Tokenizer.from_file("tokenizer/tokenizer.json")
print(tok.get_vocab_size())  # 64000
```

### Encode / Decode

```python
ids = tok.encode("Hola mundo, ¿cómo estás?").ids
print(ids)
# [3847, 1293, ...]

text = tok.decode(ids)
print(text)
# "Hola mundo, ¿cómo estás?"
```

### Tokens especiales

```python
tok.token_to_id("<bos>")   # 1
tok.token_to_id("<eos>")   # 2
tok.token_to_id("<pad>")   # 0
```

### Tokenizar un corpus completo a `.npy`

Ver `src/data_pipeline.py::tokenize_corpus`:

```python
from src.data_pipeline import load_tokenizer, tokenize_corpus

tok = load_tokenizer("tokenizer/tokenizer.json")
tokenize_corpus("corpus.txt", tok, "corpus_ids.npy")
```

El `.npy` resultante se usa directamente con `train.py`.

## Archivos en `tokenizer/`

| Archivo | Tamaño | Descripción |
|---------|--------|-------------|
| `tokenizer.json` | ~4.4 MB | Formato unificado HuggingFace (todo en un archivo) |
| `vocab.json` | — | Mapping token → id |
| `merges.json` | — | Lista ordenada de merges BPE |
| `tokenizer_config.json` | — | Config del wrapper |
| `stats.json` | — | Métricas del entrenamiento (chars/token, test cases) |

Para uso programático, **`tokenizer.json` es suficiente** (contiene todo
lo necesario).

## Notas sobre `stats.json`

Incluye los test cases con los que se validó el tokenizer al terminar el
training. Útil para reproducir las mediciones de compresión reportadas.

## Limitaciones

- **No es multilingüe completo**: aunque tiene cobertura razonable de
  ~30+ idiomas (gracias a OSCAR), está sesgado hacia español + inglés
  técnico. Otros idiomas (chino, árabe, hindi) tendrán compresión peor.
- **Sin tokens específicos de chat**: no hay `<|user|>`, `<|assistant|>`,
  etc. Para fine-tuning de chat conviene extender el vocab.
- **Byte-level**: garantiza cobertura universal (cualquier UTF-8 se puede
  codificar) pero hace tokens individuales menos interpretables.
