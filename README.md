# estrofe_lm

Small Language Model (SLM) implementado from-scratch em PyTorch, treinado
em corpus multi-artista de letras de música em português brasileiro dos
gêneros hip-hop, pop e rap. Segunda iteração da série iniciada em
[toylm_music](https://github.com/Diniz-J/toylm_music), agora com
tokenização BPE (via `tiktoken`), corpus 60× maior e modelo com uma
ordem de grandeza a mais em parâmetros.

O experimento tem finalidade didática e explora empiricamente
fenômenos que aparecem em treino de LLMs em pequena escala: convergência
via cosine schedule, saturação de val loss, memorização de identidades
específicas, colapso de sampling em loops, e a tensão entre métrica
objetiva (val loss) e percepção subjetiva de qualidade em gêneros com
estrutura estilística repetitiva.

## 1. Motivação

Continuação natural do `toylm_music`. Objetivo: sair do experimento
puramente didático (char-level, 1 artista, ~194k caracteres) para uma
configuração mais próxima de projetos ML de produção — BPE moderno,
corpus multi-fonte, modelo maior, treino em GPU.

O corpus e o gênero foram mantidos para permitir **comparação direta
entre as duas iterações**, isolando o impacto das mudanças técnicas
(tokenização, escala do corpus, tamanho do modelo) sem introduzir
variação de domínio.

## 2. Corpus

Corpus multi-artista com 50 artistas dos gêneros hip-hop, pop e rap
brasileiros, coletado via API do Genius.com com deduplicação global
por título.

### 2.1. Motivação metodológica

A escolha por corpus multi-artista tem três justificativas:

**a) Escala.** 50 artistas gera ~12 MB de texto (vs 194 KB do único
artista no `toylm_music`), passando o modelo de regime de "memorização
rápida" para regime intermediário onde a curva de aprendizado é mais
rica e prolongada.

**b) Diversidade estilística controlada.** Todos os artistas pertencem
ao mesmo ecossistema cultural (hip-hop, pop e rap brasileiros
contemporâneos + rap clássico como base). Isso preserva coesão temática
e vocabulário compartilhado, evitando o "ruído" que corpus totalmente
heterogêneo introduziria.

**c) Overfit sofisticado.** Modelos treinados em corpus multi-artista
tendem a produzir overfit "elegante" (padrões repetitivos naturais
ao gênero) em vez de cópia literal de refrões. Isso permite estudar
uma manifestação diferente do overfit, complementar à observada no
`toylm_music`.

### 2.2. Composição

Corpus composto por **50 artistas dos gêneros hip-hop, pop e rap
brasileiros**, cobrindo desde nomes contemporâneos até artistas
clássicos do rap nacional. A lista completa de artistas usada no
experimento está disponível diretamente no código-fonte, em
[`dataset/download_lyrics.py`](dataset/download_lyrics.py), para
reproducibilidade.

### 2.3. Estatísticas do corpus

| Métrica | Valor |
|---|---|
| Artistas | 50 |
| Letras únicas (após deduplicação global) | 5.362 |
| Caracteres | 11.89 M |
| Tokens BPE (`cl100k_base`) | 4.016.587 |
| Razão char/token | 2.96 |
| Tokens de treino (90%) | 3.614.928 |
| Tokens de validação (10%) | 401.659 |

### 2.4. Pré-processamento

O script `dataset/download_lyrics.py` implementa:

1. Autenticação via variável de ambiente `GENIUS_TOKEN`.
2. Iteração sobre lista de 50 artistas, com **cache automático por
   arquivo** — permite retomada em caso de falha.
3. Coleta com `include_features=True` para maximizar cobertura.
4. **Deduplicação global por título normalizado** — letras que aparecem
   em vários artistas (via features) são incluídas apenas na primeira
   ocorrência processada.
5. Limpeza automatizada de artefatos do Genius: tags de seção
   (`[Verso 1]`), cabeçalhos, rodapés (`Embed`), blocos promocionais.
6. Descarte de letras com menos de 50 caracteres úteis.
7. Concatenação em `dataset/lyrics.txt`, com separação tripla de linha
   em branco entre letras.

O corpus bruto e artefatos tokenizados não são distribuídos com o
repositório (`.gitignore` exclui `dataset/*.txt`, `*.bin`, `*.pkl`),
por razões de direito autoral e por não serem essenciais para
reproduzir a metodologia — qualquer corpus textual pode substituí-lo
com pequenos ajustes no script de coleta.

## 3. Arquitetura

Transformer decoder-only (arquitetura GPT), com tokenização BPE via
`tiktoken.cl100k_base`.

```
texto -> BPE encode -> embedding + positional encoding
      -> N blocos de (LayerNorm -> atenção causal multi-head -> residual
                      LayerNorm -> feed-forward GELU        -> residual)
      -> LayerNorm final -> projeção linear -> logits (100.277 tokens)
      -> softmax -> amostragem -> próximo token
```

### 3.1. Componentes

- **Tokenização BPE** via `tiktoken.cl100k_base` (vocab de 100.277 tokens
  — o mesmo do GPT-4). Cada token cobre em média ~3 caracteres em
  português, permitindo ao modelo enxergar aproximadamente 3× mais
  contexto que o char-level do `toylm_music` com o mesmo `block_size`.
- **Atenção causal fundida** (`F.scaled_dot_product_attention` com
  `is_causal=True`).
- **Positional encoding aprendido** (`nn.Embedding(block_size, n_embd)`).
- **Weight tying** entre embedding de entrada e projeção de saída.
- **Pré-normalização** (LayerNorm antes das sub-camadas).
- **Cosine learning rate schedule com warmup linear**.
- **Gradient clipping** em norma L2 = 1.0.
- **AdamW** como otimizador (betas 0.9/0.99, weight decay 0.1).
- **Resume from checkpoint** com sanity check de config.
- **Snapshots weights-only** em iterações didáticas para análise da
  evolução do modelo.

### 3.2. Comparação estrutural com `toylm_music`

| Dimensão | `toylm_music` | `estrofe_lm` (este) |
|---|---|---|
| Tokenizador | Char-level (111 tokens) | BPE via `tiktoken.cl100k_base` (100.277 tokens) |
| Corpus | 194k chars, 1 artista | 11.89M chars, 50 artistas |
| Tokens de treino | 174.690 | 3.614.928 |
| Parâmetros | 1.82M | 30.43M |
| `n_embd` | 192 | 256 |
| `n_layer` | 4 | 6 |
| `n_head` | 6 | 8 |
| `block_size` | 128 | 128 |
| `dropout` | 0.2 | 0.1 |
| `batch_size` | 64 | 16 |
| `max_iters` | 5000 | 20000 |
| Hardware | CPU | GPU (T4 free do Colab) |
| Tempo de treino | ~91 min | ~59 min |
| Val loss final | 1.71 | 3.74 |

## 4. Estrutura do projeto

| Arquivo | Responsabilidade |
|---|---|
| `config.py` | `ModelConfig`, `TrainConfig`, definições de `snapshot_iters` |
| `model.py` | `LayerNorm`, `CausalSelfAttention`, `MLP`, `Block`, `GPT` |
| `prepare_data.py` | Tokenização BPE + split treino/validação |
| `train.py` | Loop de treino com cosine LR, resume, batch logging, snapshots |
| `generate.py` | Inferência autoregressiva com `--ckpt`, `--temperature`, `--top_k` |
| `dataset/download_lyrics.py` | Coleta multi-artista via API do Genius, com dedup e cache |
| `dataset/` | Corpus bruto e artefatos tokenizados (fora do repo) |
| `checkpoints/` | Pesos treinados (fora do repo) |
| `notebooks/train_colab.ipynb` | Notebook de treino em Google Colab T4 |

## 5. Requisitos

- Python 3.10+
- PyTorch 2.0+
- NumPy 1.24+
- `tiktoken`
- `lyricsgenius` (apenas para coleta do corpus)
- GPU CUDA recomendada para treino (T4 free do Colab é suficiente)

## 6. Uso

### 6.1. Ambiente

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # PowerShell (Windows)
# source .venv/bin/activate    # bash/zsh
pip install -r requirements.txt
```

### 6.2. Coleta do corpus

Requer token da API do Genius em `GENIUS_TOKEN` (variável de ambiente).

```bash
python dataset/download_lyrics.py
```

### 6.3. Tokenização

```bash
python prepare_data.py
```

Gera `dataset/train.bin`, `dataset/val.bin` e `dataset/meta.pkl`.

### 6.4. Treino

**Localmente (CPU/GPU dedicada):**

```bash
python train.py
```

**Em Google Colab (recomendado):** abrir `notebooks/train_colab.ipynb`,
alocar GPU T4, fazer upload dos `.bin` gerados, executar.

Se `checkpoints/ckpt.pt` existir e for compatível com a config atual,
o script retoma automaticamente.

### 6.5. Inferência

```bash
python generate.py --prompt "Eu tô" --temperature 0.8 --tokens 300
```

Argumentos disponíveis:

| Flag | Padrão | Descrição |
|---|---|---|
| `--prompt` | `"\n"` | Texto inicial |
| `--tokens` | 300 | Quantos tokens gerar |
| `--temperature` | 0.8 | Escala dos logits |
| `--top_k` | 40 | Restringe amostragem aos K mais prováveis |
| `--n_samples` | 3 | Quantas variações gerar |
| `--ckpt` | `checkpoints/ckpt.pt` | Snapshot específico (para comparar estágios) |

## 7. Configuração experimental final

### 7.1. `ModelConfig`

| Parâmetro | Valor | Observação |
|---|---|---|
| `vocab_size` | 100.277 | Fixo pelo `tiktoken.cl100k_base` |
| `n_embd` | 256 | |
| `n_layer` | 6 | |
| `n_head` | 8 | 256/8 = 32 dim por head |
| `block_size` | 128 | Reduzido de 256 para caber em T4 free |
| `dropout` | 0.1 | Menor que o toy (0.2), por corpus 60× maior |
| `bias` | `False` | |

**Total de parâmetros: 30.43M** (dominados pela matriz de embedding
100k × 256 = 25.7M).

### 7.2. `TrainConfig`

| Parâmetro | Valor |
|---|---|
| `learning_rate` (máx) | 3e-4 |
| `min_lr` | 3e-5 |
| `warmup_iters` | 200 |
| `max_iters` | 20000 |
| `batch_size` | 16 |
| `weight_decay` | 0.1 |
| `eval_interval` | 500 |
| `log_interval` | 100 |
| `snapshot_iters` | `(500, 3000, 8000, 12000, 17000, 20000)` |

### 7.3. Justificativa de escolhas relevantes

- **`vocab_size = 100.277`**: uso direto do `cl100k_base` do GPT-4,
  sem necessidade de treinar tokenizador próprio. Cobertura excelente
  do português brasileiro, incluindo sufixos (`-ação`, `-ando`) e
  ad-libs frequentes do gênero (`kk`, `yeah`).
- **`block_size = 128` (não 256)**: escolha forçada por limitação de
  VRAM na T4 free (15 GB). Com vocab de 100k tokens, a matriz de logits
  do cross-entropy vira o gargalo: `batch × block_size × vocab` — em
  batch 32 e block 256, alocaria 6+ GB só nessa etapa. A redução para
  128 permitiu treino sem OOM, à custa de janela de contexto menor.
- **`batch_size = 16`**: mesmo motivo. Cada dobra em batch quadruplica
  memória necessária no forward, incluindo backward.
- **`snapshot_iters`**: pontos escolhidos empiricamente para cobrir
  estágios didáticos distintos — 500 (balbucio), 3000 (primeiras frases),
  8000 (sweet spot), 12000/17000/20000 (progressão do overfit).

## 8. Metodologia experimental

### 8.1. Pipeline de treino

1. Batch aleatório de `batch_size = 16` sequências de `block_size = 128`
   tokens, amostrado via `np.memmap` sobre `train.bin`.
2. Forward pass → cross-entropy loss.
3. Backward pass com `torch.autograd`.
4. Gradient clipping em norma L2 = 1.0.
5. AdamW step com LR calculado pelo cosine schedule.
6. Log de `batch loss` a cada 100 passos.
7. Eval a cada 500 passos: 50 batches em cada split (`train`, `val`)
   com `torch.no_grad()`, sem afetar pesos.
8. Salvamento de `ckpt.pt` (full checkpoint com optimizer state) apenas
   quando a val loss atinge novo mínimo.
9. Salvamento de snapshots weights-only nos passos definidos.

### 8.2. Ambiente de treino

- GPU: Nvidia T4 (Google Colab free tier, 15 GB VRAM)
- Framework: PyTorch 2.x sobre CUDA
- Precisão: `float32` (padrão do PyTorch, sem mixed precision)
- Duração: 3.552s ≈ 59 min para 20.000 iterações
- Throughput: ~5.6 iters/s

### 8.3. Critério de parada

O treino foi rodado até o `max_iters` configurado (20.000). Não foi
aplicado early stopping automático. O `ckpt.pt` guarda o melhor modelo
(menor val loss) atingido ao longo do treino inteiro, o que funciona
como "rollback automático" contra overfit — mesmo se a val loss subir
no fim, o arquivo em disco permanece no ponto ótimo.

## 9. Resultados quantitativos

### 9.1. Curva de loss (40 pontos de avaliação, a cada 500 passos)

| Passo | Loss treino | Loss val | Δ Val | Gap |
|---|---|---|---|---|
| 0 | 11.5719 | 11.5704 | — | 0.00 |
| 500 | 5.3062 | 5.3217 | −6.25 | 0.02 |
| 1000 | 4.7639 | 4.8890 | −0.43 | 0.13 |
| 1500 | 4.5012 | 4.6612 | −0.23 | 0.16 |
| 2000 | 4.3646 | 4.5439 | −0.12 | 0.18 |
| 2500 | 4.2082 | 4.3935 | −0.15 | 0.19 |
| 3000 | 4.1249 | 4.3000 | −0.09 | 0.18 |
| 3500 | 4.0605 | 4.2268 | −0.07 | 0.17 |
| 4000 | 3.9553 | 4.2187 | −0.01 | 0.26 |
| 4500 | 3.9379 | 4.1137 | −0.11 | 0.18 |
| 5000 | 3.8243 | 4.0925 | −0.02 | 0.27 |
| 5500 | 3.7620 | 4.0594 | −0.03 | 0.30 |
| 6000 | 3.6995 | 4.0351 | −0.02 | 0.34 |
| 6500 | 3.6843 | 3.9957 | −0.04 | 0.31 |
| 7000 | 3.6360 | 4.0227 | +0.03 | 0.39 |
| 7500 | 3.6094 | 3.9961 | −0.03 | 0.39 |
| 8000 | 3.5842 | 3.9797 | −0.02 | 0.40 |
| 8500 | 3.5437 | 3.8990 | −0.08 | 0.36 |
| 9000 | 3.5000 | 3.9465 | +0.05 | 0.45 |
| 9500 | 3.4584 | 3.8837 | −0.06 | 0.43 |
| 10000 | 3.4737 | 3.8887 | +0.01 | 0.42 |
| 10500 | 3.4212 | 3.8578 | −0.03 | 0.44 |
| 11000 | 3.3923 | 3.8537 | −0.00 | 0.46 |
| 11500 | 3.3870 | 3.8520 | −0.00 | 0.47 |
| 12000 | 3.3766 | 3.8551 | +0.00 | 0.48 |
| 12500 | 3.3338 | **3.7741** ← 1º mínimo | −0.08 | 0.44 |
| 13000 | 3.3329 | 3.8534 | +0.08 | 0.52 |
| 13500 | 3.3621 | 3.8079 | −0.05 | 0.45 |
| 14000 | 3.3286 | 3.7782 | −0.03 | 0.45 |
| 14500 | 3.2835 | 3.7996 | +0.02 | 0.52 |
| 15000 | 3.2786 | 3.7835 | −0.02 | 0.50 |
| 15500 | 3.3003 | 3.7813 | −0.00 | 0.48 |
| 16000 | 3.2713 | 3.7832 | +0.00 | 0.51 |
| 16500 | 3.2251 | 3.7796 | −0.00 | 0.55 |
| 17000 | 3.2061 | 3.7655 | −0.01 | 0.56 |
| 17500 | 3.2583 | 3.7883 | +0.02 | 0.53 |
| 18000 | 3.2469 | 3.8044 | +0.02 | 0.56 |
| 18500 | 3.2685 | 3.7475 | −0.06 | 0.48 |
| **19000** | **3.2626** | **3.7425** ← **mínimo global** | −0.01 | 0.48 |
| 19500 | 3.2399 | 3.7678 | +0.03 | 0.53 |
| 19999 | 3.2430 | 3.7539 | −0.01 | 0.51 |

**Melhor val loss: 3.7425 no passo 19.000** (`ckpt.pt`).

### 9.2. Interpretação da curva

Cinco regimes identificados:

1. **Descida abrupta (passos 0–500)**: val loss cai de 11.57 → 5.32.
   Reflete a queda de "distribuição uniforme sobre 100k tokens" para
   "modelo capturando frequências brutas do BPE" (tokens `yeah`, `min`,
   `ação`, espaços, pontuação). O baseline teórico do estado inicial
   é `ln(100.277) ≈ 11.51` — bate com o passo 0 observado.
2. **Descida moderada (passos 500–3000)**: val 5.32 → 4.30. Aprendizado
   de bigramas e trigramas em português — palavras curtas emergem.
3. **Descida lenta (passos 3000–8000)**: val 4.30 → 3.98. Aprendizado
   de estruturas de verso e sintaxe portuguesa completa.
4. **Descida com flutuação (passos 8000–12500)**: val 3.98 → 3.77. Gap
   train-val se abre (0.40 → 0.48), mas val ainda desce. Modelo
   aprendendo padrões estilísticos específicos do gênero.
5. **Saturação com flutuação (passos 12500–20000)**: val loss oscila
   em faixa estreita (3.74–3.85), com mínimos locais em 12.500 (3.77),
   17.000 (3.77) e 19.000 (3.74). Não caracteriza overfit clássico
   (subida monotônica) — configura **platô com refinamento pelo LR
   baixo do cosine schedule**.

### 9.3. Rodada 2 — mixed precision bfloat16

Após a rodada original em fp32, uma segunda rodada foi executada com
**mixed precision bfloat16** habilitada. Isso liberou VRAM suficiente
para restaurar a configuração original mais ambiciosa: `batch_size=32`,
`block_size=256`. Cada iteração passou a processar 4× mais tokens
(8.192 vs 2.048), então `max_iters` foi reduzido de 20.000 para 5.000
— mantendo o mesmo **orçamento total de tokens processados (~41M)**
que a rodada em fp32, para comparabilidade direta.

Snapshots redefinidos para `(500, 1500, 2500, 4000, 5000)`, cobrindo
os mesmos estágios didáticos em escala reduzida.

**Resumo comparativo:**

| Métrica | fp32 (20k iters) | bf16 (5k iters) |
|---|---|---|
| `batch_size` × `block_size` | 16 × 128 | 32 × 256 |
| Tokens por iteração | 2.048 | 8.192 |
| Tokens totais processados | ~41M | ~41M |
| Val loss final | **3.7425** | 3.8824 |
| Tempo de treino | 59 min | 98 min |
| Probabilidade média de acerto | 2.37% | 2.06% |

A rodada bf16 chegou a val loss **~0.14 acima** da rodada fp32, com
mesmo orçamento de tokens. Duas hipóteses complementares:

- **Menos passos de refinamento no cauda do cosine schedule**: 5.000
  iters concentram apenas ~100 passos no regime de LR mínimo, contra
  ~400 na rodada fp32.
- **Ruído numérico do bf16 no forward** introduz variância pequena mas
  não-desprezível na direção do gradiente médio, especialmente no
  cross-entropy sobre logits de 100k tokens.

Nenhum dos dois pontos invalida a rodada — o custo em val loss é modesto
frente ao ganho em janela de contexto (2× maior) e à liberação do path
para configurações maiores em trabalhos futuros.

### 9.4. Métricas derivadas

- **Loss inicial**: 11.57, próxima do baseline teórico `ln(100.277) = 11.51`.
- **Loss final (melhor checkpoint)**: 3.7425.
- **Probabilidade média de acerto do próximo token no melhor
  checkpoint**: `exp(-3.7425) ≈ 2.37%` (vs `1/100.277 ≈ 0.001%` de
  baseline aleatório — melhora de **~2.400×**).
- **Razão tokens/parâmetro**: 3.61M / 30.4M = **0.12 tokens/param**
  (aproximadamente 165× abaixo do ideal Chinchilla de 20).
- **Epochs efetivas**: 20.000 iters × 2.048 tokens/iter ÷ 3.61M tokens
  = **~11.4 epochs**.

## 10. Resultados qualitativos

Amostras geradas com prompts variados e `temperature=0.8` (padrão),
`top_k=40`, salvas via `python generate.py --ckpt <snapshot>` em cada
estágio didático.

### 10.1. Evolução por estágio — prompt `"Eu tô"`

**`ckpt_500.pt`** (val 5.32) — *balbucio estruturado*
```
Eu tô na minha vida pra gente eu me olhando você fima
Singuém
Aqueça, 'tamo
Mas não dudo que você é quem tá, eu sou o que não tenho
```
Tokens frequentes reconhecíveis (`Eu`, `vida`, `você`), mas sem
coerência sintática. Aparecem quase-palavras (`fima`, `Singuém`,
`Aqueça`) com fonotática portuguesa correta.

**`ckpt_3000.pt`** (val 4.30) — *primeiras frases inteiras*
```
Ela quer ser só fogo
Só que eu quero ver
Quer ir pra mim
```
Estrutura sujeito-verbo-objeto emerge. Padrões estilísticos do gênero
identificáveis (`Ela quer X`, `Só que eu quero`). Repetição ainda
significativa.

**`ckpt_8000.pt`** (val 3.98) — *sweet spot*
```
Eu tô só pra contar
Você nem me conhece
Já não tinha nada
O tempo passa e eu tô só pra ver bem

[amostra 2]
Cedo, eu devo a dor
Mas eu só quero uma dor
Eu tive que aprender acreditar em vão
Enquanto isso é tudo que eu quero
```
Coerência sintática completa, temática consistente (dor, tempo,
solidão), cadência do gênero correta. Modelo próximo do ótimo prático.

**`ckpt_12000.pt`** (val 3.86) — *loops começam*
```
Quero mais uma noite
Quero mais uma noite
Me beija, mais uma noite
Quero mais uma noite em outro ninguém
```
Frases individualmente coerentes, mas o modelo entra em padrões
repetitivos.

**`ckpt_17000.pt`** (val 3.77) — *loops severos + memorização de identidades*
```
Fazendo chover, é nós dois
Fazendo chover, é nós dois
Fazendo chover, é nós dois

[amostra 2]
Ligo o beat do [produtor mencionado no corpus]
Ligo o [artista mencionado no corpus] na régua
```
Loop cristalino em amostra 1. Amostra 2 revela **memorização de
identidades específicas do corpus** — nomes de artistas e produtores
mencionados em letras aparecem espontaneamente no meio da geração,
mesmo sem serem induzidos pelo prompt.

**`ckpt.pt`** (val 3.7425, passo 19.000) — *overfit elegante*
```
Eu sou o cara que hoje eu quero me perder
Eu sou o cara que hoje eu quero me perder
Eu sou o cara que hoje eu quero me perder
Eu sou o cara que hoje eu quero me perder
```
Frases individualmente perfeitas, mas o modelo está preso em padrão
autoreferente.

### 10.2. Efeito da temperature — prompt `"Eu tô"` no `ckpt_8000.pt`

**T=0.3** — *três amostras, três tipos de loop*

Loop temático:
```
Eu tô na minha mente, eu tô na minha mente
Eu tô na minha mente, eu tô na minha mente
[repetido por 20 iterações]
```

Loop recursivo (empilhamento de subordinação):
```
Ela quer saber que eu sou o que eu sou
Ela quer saber que eu sou o que eu sou o que eu sou
Ela quer saber que eu sou o que eu sou o que eu sou o que eu sou
[o loop empilha um "o que eu sou" a cada iteração]
```

Loop de ad-lib puro:
```
Ahn, ahn, ahn, ahn, ahn, ahn, ahn, ahn, ahn, ahn, ahn, ahn, ahn
```

**T=0.8** — *sweet spot da temperature*

```
Eu tô na estrada
Acho que eu quis me perder
Acho que não ia te amar
Eu quero me acostumar comigo
Tô comigo sem me arrependente
Não vou atrás de me perder

Noites sem me esforço
Me diz como eu não ia ser rico
Eu vou me ligar, eu vou me acordar pra meus irmãos
```
Reflexão + temática do gênero combinadas. Melhor amostra do experimento.

**T=1.2** — *criatividade linguística* (com prompt `"Dinheiro"`)

Amostra com memorização de nome de artista:
```
[artista do corpus]
Vem pro baque o grito, hoje você pode, 'tá o corte
```

Amostra com invenção morfológica:
```
Pois é diale que eu amo, você é um nível
Se não entende o mundo e não escondia
E noite se enversegação pra ser
```
- `diale` — palavra inexistente, sonoridade portuguesa correta
- `enversegação` — combinação `envergonhar` + sufixo `-ção`

### 10.3. Rodada 2 (bf16) — três regimes de temperature

Rodada dedicada a comparar a evolução dos snapshots `(500, 1500, 2500,
4000, 5000)` em três temperatures: **0.5** (conservador), **0.8**
(neutro), **1.2** (criativo). Mesmo prompt (`"Eu tô"`) para todos.

**T=0.8 — evolução consistente com a rodada fp32:**

- `500`: caos sintático, palavras soltas
- `1500`: frases curtas coerentes com ad-libs (`Yeah, oh`)
- `2500`: sintaxe fluida travada em loop semântico (`me diz`, `eu te
  amo`)
- `4000`: alterna vozes narrativas, temática ampliada
- `5000` (`ckpt.pt`): pega vocabulário de rap consistente (`corre`,
  `mano`, `bala`), voz mais firme

**T=0.5 — colapso progressivo nos snapshots maduros:**

O comportamento neste regime é **contra-intuitivo**: quanto mais treinado
o modelo, pior a geração em temperature baixa.

- `500`: enrola em muleta (`eu sou o que eu`)
- `1500`: preso em condicional negativo (`Se você não...`)
- `2500`: loop de identidade (`T na minha gang, gang, gang, gang` × 15)
- `4000`: colapso quase total (`Eu to comigo` × 20)
- `5000`: colapso total (`Aí, fui aí, fui aí`)

Efeito discutido em detalhe em **11.7**.

**T=1.2 — cauda longa e drift para fora do domínio:**

- `500`: caos vocabulário amplo (`vício`, `wow`)
- `1500`: **memorização literal exposta** — sequência do corpus emergiu
  espontaneamente
- `2500`: amostrou caractere cirílico (`е`) do vocabulário
  `cl100k_base`, causando `UnicodeEncodeError` na exibição do terminal.
  O token foi emitido corretamente pelo modelo — a distribuição
  suavizada por temperature alta expôs uma cauda de tokens de outras
  línguas presentes no vocabulário multilíngue do GPT-4, mas
  essencialmente inéditos no corpus.
- `4000`: prosa coerente com temática variada (`filho`, `amiga`,
  `verdade`)
- `5000`: balada romântica com boa cadência

**Síntese dos três regimes:**

| Temperature | Patologia dominante |
|---|---|
| 0.5 | Loop determinístico (absorção pelo argmax) |
| 0.8 | Sweet spot — coerência sintática + variação temática |
| 1.2 | Cauda longa, memorização exposta, drift para fora do domínio |

## 11. Observações teóricas

### 11.1. Ausência de overfit clássico

A curva de val loss **não apresentou subida monotônica** típica de
overfit. Em vez disso, observou-se **saturação com flutuação** — val
loss orbitando em faixa 3.74–3.85 entre os passos 12.500 e 20.000, com
mínimos globais atingidos tarde (passo 19.000).

Hipóteses para o comportamento:

- **Corpus significativamente maior** que o `toylm_music` reduziu a
  velocidade de memorização.
- **Cosine schedule com LR mínimo baixo (3e-5)** desacelerou a
  velocidade de ajuste no final do treino, favorecendo refinamento em
  vez de memorização.
- **Regularização apropriada** (dropout 0.1 + weight decay 0.1) sem ser
  excessiva.

O comportamento observado sugere que **calibração adequada de LR
schedule + regularização é suficiente para evitar overfit descarado
mesmo em regime de baixa razão tokens/parâmetro**.

### 11.2. Divergência entre métrica objetiva e qualidade percebida

**A observação mais relevante do experimento:** o modelo com **menor
val loss** (`ckpt.pt` do passo 19.000) **não é o modelo mais útil para
geração**.

Comparando `ckpt_8000.pt` (val 3.98) e `ckpt.pt` (val 3.74):

- **`ckpt_8000.pt`**: gera versos coerentes, criativos, com temática
  variada e sem loops severos.
- **`ckpt.pt`**: gera versos individualmente perfeitos, mas **preso em
  padrões repetitivos** que aparecem em quase todas as amostras.

A percepção humana pode ser enganosa em gênero com estrutura
naturalmente repetitiva. **Refrões repetitivos SÃO recurso legítimo
do gênero**. Um modelo overfittado que produz loops autênticos ao gênero
pode **soar mais convincente** que um modelo bem calibrado que produz
material variado.

Isso ilustra que:

- **Val loss mede probabilidade média token-a-token**, não qualidade
  criativa.
- **Gêneros estilisticamente repetitivos** confundem essa métrica com
  criatividade real.
- **Avaliação humana ou métricas complementares** (diversidade
  lexical, entropia da geração) seriam necessárias para capturar o
  trade-off.

### 11.3. Colapso de sampling — três tipos observados

O experimento produziu evidência de **três formas distintas de loop**
sob `temperature=0.3–0.5` com prompt `"Eu tô"`:

- **Loop temático fixo**: modelo trava em uma frase semântica ("Eu tô
  na minha mente" × 20+).
- **Loop recursivo (empilhamento)**: cada iteração empilha um novo
  bloco no mesmo padrão sintático ("o que eu sou o que eu sou o que eu
  sou..."). O modelo entra em um atrator gramatical recursivo do qual
  não escapa.
- **Loop de ad-lib puro**: modelo emite apenas interjeições ("Ahn, ahn,
  ahn...") sem palavras.

Cada tipo revela um mecanismo diferente do colapso — o primeiro é
**atrator semântico**, o segundo é **atrator estrutural**, o terceiro
é **atrator fonético**.

### 11.4. Memorização "sofisticada" de identidades

Diferente do `toylm_music`, onde o overfit se manifestava como cópia
literal de refrões inteiros (trechos de músicas do corpus reproduzidos
sem alteração), no `estrofe_lm` o overfit assume forma mais elaborada:
**memorização de identidades específicas do corpus**, integradas em
geração composicional nova.

Comportamento observado:

- Nomes de artistas específicos do corpus aparecem espontaneamente no
  meio da geração, mesmo sem serem induzidos pelo prompt.
- Nomes de produtores mencionados em letras (via créditos como
  "produção de X") também são reproduzidos.
- Referências numéricas usadas como assinaturas no gênero (`"333"`,
  `"30"`, códigos de bairros) aparecem em contextos plausíveis.

Modelo aprende quais tokens funcionam como **marcadores de identidade
autoral** no corpus e os reproduz em contextos sintaticamente
coerentes.

### 11.5. Invenção morfológica em `temperature` alta

Sob `temperature ≥ 1.0`, o modelo produz **palavras que não existem no
vocabulário do corpus**, mas com **fonotática portuguesa correta**:

- `diale`, `enversegação`, `sochado`, `urubário` (este último originado
  no `toylm_music`).

Isso demonstra que o modelo aprendeu **regras morfológicas gerais** do
português (sufixos `-ção`, `-ado`, `-ando`; prefixos), não apenas
memorizou tokens específicos. A criatividade emerge como composição
válida de morfemas conhecidos.

### 11.6. Efeito do BPE na estrutura de rima

Análise qualitativa das amostras revela **rima fraca** em comparação
com o esperado para o gênero. Três fatores contribuem:

- **Corpus multi-artista**: cada artista tem esquema rítmico próprio
  (AABB, ABAB, rima livre). O modelo aprende média de múltiplos
  esquemas conflitantes, sem dominar nenhum.
- **BPE oculta terminações fonéticas**: sufixos de rima (`-ão`,
  `-ente`, `-oso`) podem ficar embutidos em tokens compostos, diluindo
  o sinal estatístico. O `toylm_music` (char-level) capturava
  terminações mais nitidamente.
- **Geração autoregressiva sem "planejamento"**: modelo decide token a
  token sem antecipar o fim da linha, o que dificulta produção
  consistente de esquemas de rima estrutural.

### 11.7. Overfit acelerado por corpus pequeno — o regime pré-Chinchilla

O experimento vive num regime muito distante do ideal descrito no
trabalho de Hoffmann et al. (Chinchilla, 2022), que estabeleceu como
regra empírica **~20 tokens de treino por parâmetro** para uso ótimo
de compute em modelos de linguagem.

Números do `estrofe_lm`:

- Parâmetros: 30,4M
- Tokens de treino: 3,61M
- **Razão tokens/parâmetro: 0,12** — cerca de **165× abaixo** do ideal
- Para atingir Chinchilla-optimal seria necessário **~608M tokens de
  treino** (~50× o corpus atual)

Nesse regime, o modelo tem **capacidade folgada frente ao sinal
disponível**: existem mais graus de liberdade nos pesos do que
padrões estatísticos distintos no corpus para preenchê-los. O
comportamento previsto pela literatura é que o modelo **memorize
sequências** em vez de aprender a distribuição — e é exatamente isso
que se observa no experimento.

**Sintomas convergentes:**

- **Colapso em T=0.5 nos snapshots maduros (seção 10.3)**: a
  distribuição condicional do próximo token fica excessivamente
  concentrada (baixa entropia), porque o modelo aprendeu correlações
  muito específicas do corpus. Em temperature baixa, o argmax
  determinístico entra em atratores dos quais não escapa.
- **Memorização de identidades e trechos literais (seções 11.4 e 10.3)**:
  nomes de artistas e frases inteiras do corpus emergem espontaneamente
  na geração — o modelo tem "espaço" para gravar essas assinaturas.
- **Overfit elegante em vez de subida da val loss**: como o corpus tem
  estrutura repetitiva natural (refrões, ad-libs, esquemas rítmicos), a
  memorização "cabe" na distribuição real, então val loss não sobe —
  apenas satura. Em corpus com distribuição menos previsível, o mesmo
  regime pré-Chinchilla produziria subida clara da val loss.

**Por que isso vale documentar aqui:**

O `estrofe_lm` foi projetado como estudo — não como sistema de produção
— então operar em regime pré-Chinchilla é aceitável e informativo. A
questão relevante é reconhecer que **grande parte do que se observa
nos resultados é consequência direta dessa escolha de escala**, não do
tokenizador, da arquitetura ou dos hiperparâmetros de otimização.

Caminhos que aproximariam o experimento do regime saudável:

- **Aumentar o corpus** (natural, mas caro em coleta): 50 → 500 artistas,
  ou incluir corpus mais diversos (poesia, prosa, letras de outros
  gêneros). Impacto direto na razão tokens/parâmetro.
- **Reduzir o modelo**: metade das camadas (`n_layer=3`) e `n_embd=192`
  levaria os parâmetros de ~30M para ~10M, elevando a razão para ~0,36
  — ainda longe do ideal, mas 3× melhor.
- **Regularização mais agressiva**: `dropout=0.2–0.3` e `weight_decay`
  maior mitigam memorização mas não corrigem a causa raiz.
- **Data augmentation textual**: menos comum em NLP, mas técnicas como
  back-translation ou paraphrasing sintética podem inflar efetivamente
  o corpus.

O caminho tomado neste experimento foi **assumir o regime e observar
os sintomas com clareza** — a maioria das observações teóricas
documentadas nas seções 11.1–11.6 são manifestações previsíveis do
pré-Chinchilla operando sobre corpus estilisticamente repetitivo. O
projeto sucessor no roadmap pessoal do autor cobrirá outro paradigma
(RAG), deixando a exploração de treino em escala próxima ao Chinchilla
como trabalho futuro específico.

## 12. Limitações

- **Regime pré-Chinchilla**: razão tokens/parâmetro ≈ 0,12 (165× abaixo
  do ideal). Explica a maioria dos sintomas observados (loops,
  memorização, colapso em T baixa) — discutido em detalhe em 11.7.
- **Rima fraca**: como discutido em 11.6.
- **Sem análise quantitativa de diversidade**: métricas como distinct-N
  ou entropia condicional dariam medida objetiva do trade-off entre
  coerência e criatividade.
- **Ausência de KV-cache**: inferência recomputa toda a janela a cada
  token — O(T²) em vez de O(T) amortizado.
- **Último snapshot nunca salvo**: o loop de treino é `range(0,
  max_iters)`, portanto o passo `max_iters` nunca é atingido — vale
  tanto para `ckpt_20000.pt` da rodada fp32 quanto para `ckpt_5000.pt`
  da rodada bf16. Bug menor, sem impacto no `ckpt.pt` final. Correção
  trivial para próximas rodadas.

## 13. Trabalhos futuros

1. **Corpus significativamente maior** — caminho principal para sair
   do regime pré-Chinchilla e observar a curva de val loss numa faixa
   saudável de razão tokens/parâmetro.
2. **KV-cache na inferência** — reduz custo assintótico da geração.
3. **Adaptive eval schedule** — evals mais raras no início do treino
   (curva obviamente descendente) e mais densas próximo ao cotovelo,
   economizando compute.
4. **Early stopping automático** com patience — parar quando val loss
   estagnar por N evals seguidos.
5. **Análise quantitativa de diversidade lexical** nas amostras
   geradas em cada snapshot, para complementar a análise qualitativa.
6. **Ablations controladas**: mesmo pipeline com char-level vs BPE,
   corpus de 1 artista vs 50, para isolar contribuição de cada
   dimensão.
7. **Correção do bug do último snapshot**: substituir `range(0,
   max_iters)` por `range(0, max_iters + 1)` para incluir o final.

## 14. Licença

Sem licença explícita. Corpus bruto, checkpoints e artefatos
tokenizados ficam fora do repositório por serem derivados de material
de terceiros e por tamanho de arquivo. O código-fonte fica disponível
para leitura e estudo.
