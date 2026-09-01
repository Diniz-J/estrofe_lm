"""
config.py

Todos os hiperparâmetros num lugar só. Segundo ciclo da série SLM
(sucessor de toylm_music) — agora com tokenização BPE via tiktoken,
corpus multi-artista e modelo uma ordem de grandeza maior.

Comentários indicam a qual parte da teoria cada parâmetro se conecta.
"""

from dataclasses import dataclass


@dataclass
class ModelConfig:
    # --- Tamanho do vocabulário ---
    # Com tokenização BPE (tiktoken cl100k_base), o vocabulário fica
    # fixo em ~100k tokens — muito maior que o char-level (111) do toy.
    # Cada token carrega mais informação; em compensação, a matriz de
    # embedding fica maior.
    # Preenchido automaticamente pelo prepare_data.py.
    vocab_size: int = 0

    # --- d_model: dimensão do vetor de embedding de cada token ---
    # Modelos gigantes usam 4096, 8192... aqui usamos algo bem menor.
    # 256 é um bom ponto pra SLM: cabe em GPU modesta e ainda tem
    # espaço pra representar variações estilísticas do corpus.
    n_embd: int = 256

    # --- Número de camadas de Transformer empilhadas ---
    # 6 camadas dão profundidade suficiente pra composição sintática
    # sem estourar tempo de treino em GPU T4 free.
    n_layer: int = 6

    # --- Número de "heads" de atenção ---
    # n_embd precisa ser divisível por n_head. 256/8 = 32 dim por head.
    n_head: int = 8

    # --- Tamanho da janela de contexto (context window) ---
    # Com BPE, cada token cobre ~3-5 caracteres médios em português.
    # 256 tokens ≈ ~1000 caracteres = várias estrofes de contexto.
    # Atenção tem custo O(T²); dobrar block_size quadruplica o custo.
    # 256 foi possível novamente após adotar mixed precision (bfloat16)
    # no train.py — corta VRAM pela metade e cabe em T4 free.
    block_size: int = 256

    # --- Dropout ---
    # Zera aleatoriamente uma fração das ativações durante o treino,
    # pra evitar que o modelo decore o dataset em vez de generalizar.
    # Corpus maior tende a permitir dropout mais baixo.
    dropout: float = 0.1

    # --- Bias nas camadas lineares (Wx + b) ---
    bias: bool = False


@dataclass
class TrainConfig:
    # --- Taxa de aprendizado (η da fórmula W_novo = W_antigo - η·∇L) ---
    learning_rate: float = 3e-4
    min_lr: float = 3e-5  # o cosine schedule desce até aqui

    # --- Quantos passos de treino no total ---
    # Reduzido de 20000 pra 5000 apos batch/block dobrarem (batch=32,
    # block=256). Cada iter processa 4x mais tokens agora (8192 vs
    # 2048), entao 5000 iters equivale ao "orcamento de tokens" da
    # rodada anterior de 20k iters. Evita overfit excessivo.
    max_iters: int = 5000

    # --- A cada quantos passos avaliar a loss de validação ---
    # Reduzido pra 250 (era 500) pra manter granularidade da curva
    # com o max_iters menor — 20 evals no total.
    eval_interval: int = 250
    eval_iters: int = 50

    # --- A cada quantos passos imprimir a loss do batch atual (sem eval) ---
    log_interval: int = 50

    # --- Tamanho do batch ---
    # Com mixed precision bfloat16 no train.py, batch=32 volta a caber
    # em T4 free (era 16 antes da otimizacao). Cross_entropy logits em
    # bf16: (32 * 256 * 100k) ~= 800M floats * 2 bytes = 1.6 GB (era
    # 6+ GB em fp32 na mesma config).
    batch_size: int = 32

    # --- Warmup nos primeiros passos ---
    # Proporcional ao max_iters (~2% do total).
    warmup_iters: int = 100

    # --- Weight decay ---
    weight_decay: float = 1e-1

    # --- Device ---
    device: str = "cuda"  # detectado automaticamente no train.py

    # --- Mixed precision (bfloat16) ---
    # Se True e a GPU suportar bf16, o forward e a eval rodam com
    # torch.autocast(dtype=bfloat16). Reduz VRAM pela metade sem
    # precisar de GradScaler (bf16 tem o mesmo range de fp32).
    # Fallback automatico pra fp32 se GPU nao suportar bf16 ou se
    # device for CPU.
    use_bf16: bool = True

    # --- Encoding BPE ---
    # tiktoken vocab. cl100k_base é o do GPT-4 (~100k tokens), cobre
    # português brasileiro nativamente sem precisar retrainar tokenizer.
    tiktoken_encoding: str = "cl100k_base"

    # --- Onde salvar/ler checkpoints ---
    out_dir: str = "checkpoints"
    dataset_path: str = "dataset/lyrics.txt"

    # --- Snapshots weights-only pra comparar evolucao do modelo ---
    # Alem do ckpt.pt (melhor val loss + optimizer state pra resume),
    # o treino salva snapshots leves (so pesos) em pontos didaticos.
    # Cada snapshot pesa ~72 MB (vs 216 MB do full ckpt) e permite rodar
    # generate.py com --ckpt pra ver como o modelo estava em cada estagio.
    snapshot_iters: tuple = (500, 1500, 2500, 4000, 5000)
