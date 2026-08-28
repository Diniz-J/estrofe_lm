# estrofe_lm

Small Language Model treinado do zero em corpus multi-artista de letras
de música em português brasileiro. Sucessor conceitual do
[toylm_music](https://github.com/Diniz-J/toylm_music), agora com
tokenização BPE (via `tiktoken`), corpus dezenas de vezes maior e modelo
uma ordem de grandeza acima em parâmetros.

Este README será expandido com metodologia, resultados quantitativos e
observações teóricas após a conclusão do treino. Por ora, contém apenas
descrição de escopo e instruções de uso.

## Evolução vs `toylm_music`

| Dimensão | `toylm_music` | `estrofe_lm` (este) |
|---|---|---|
| Tokenizador | Char-level (111 tokens) | BPE via `tiktoken` (~50k tokens) |
| Corpus | 194k chars, 1 artista | 6–10M chars, 30–50 artistas |
| Parâmetros | 1.82M | ~18M (estimativa) |
| `block_size` | 128 | 256–512 |
| Treino | ~91 min em CPU | GPU (Google Colab T4) |

## Estrutura

| Arquivo | Responsabilidade |
|---|---|
| `config.py` | `ModelConfig` e `TrainConfig` |
| `model.py` | Transformer decoder-only (LayerNorm, CausalSelfAttention, MLP, Block, GPT) |
| `prepare_data.py` | Tokenização BPE + split treino/validação |
| `train.py` | Loop de treino com cosine LR, resume, batch logging |
| `generate.py` | Inferência autoregressiva com temperature e top_k |
| `dataset/` | Corpus bruto e artefatos tokenizados (fora do repo) |
| `checkpoints/` | Pesos treinados (fora do repo) |

## Requisitos

- Python 3.10+
- PyTorch 2.0+
- NumPy 1.24+
- `tiktoken`
- `lyricsgenius` (apenas para coleta do corpus)

## Uso

### 1. Ambiente

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # PowerShell (Windows)
# source .venv/bin/activate    # bash/zsh
pip install -r requirements.txt
```

### 2. Coleta do corpus

Requer token da API do Genius em `GENIUS_TOKEN` (variável de ambiente).

```bash
python dataset/download_lyrics.py
```

### 3. Tokenização

```bash
python prepare_data.py
```

### 4. Treino

Recomendado em GPU. Localmente:

```bash
python train.py
```

Em Colab, ver `notebooks/train_colab.ipynb` (a ser adicionado).

### 5. Inferência

```bash
python generate.py --prompt "Eu tô" --temperature 0.8 --tokens 300
```

## Estado

Em desenvolvimento. Este README será substituído por versão acadêmica
completa após a conclusão do treino, seguindo o padrão estabelecido em
[toylm_music](https://github.com/Diniz-J/toylm_music).
