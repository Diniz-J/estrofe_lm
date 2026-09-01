"""
train.py

O loop de treino de verdade: exatamente o ciclo que discutimos.

    forward (previsão) -> loss -> backward (gradiente) -> step (ajusta pesos)
    repete milhares de vezes

Rode depois de já ter executado prepare_data.py:
    python train.py
"""

import os
import time
import math
import pickle
from contextlib import nullcontext

import numpy as np
import torch

from config import ModelConfig, TrainConfig
from model import GPT

train_cfg = TrainConfig()

# Detecta GPU automaticamente, cai pra CPU se não tiver
device = train_cfg.device if torch.cuda.is_available() else "cpu"
print(f"usando device: {device}")

# --- Mixed precision (bfloat16) ---
# Ativa autocast bf16 se: cfg pede + device eh CUDA + GPU suporta bf16.
# Se qualquer condicao falhar, cai pra fp32 automaticamente (nullcontext).
use_bf16 = (
    train_cfg.use_bf16
    and device == "cuda"
    and torch.cuda.is_bf16_supported()
)
if use_bf16:
    autocast_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    print("mixed precision: bfloat16 ativo")
else:
    autocast_ctx = nullcontext()
    print("mixed precision: desativado (fp32)")


def get_batch(split, data_dir, block_size, batch_size, device):
    """
    Monta um batch aleatório de sequências pra treino.

    x = pedaço do texto (entrada)
    y = o MESMO pedaço, deslocado 1 posição pra frente (o "próximo
        caractere certo" que o modelo deveria prever em cada posição)
    """
    path = os.path.join(data_dir, f"{split}.bin")
    # dtype uint32 porque tiktoken.cl100k_base tem 100k+ tokens (nao cabe em uint16)
    data = np.memmap(path, dtype=np.uint32, mode="r")

    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])

    x, y = x.to(device), y.to(device)
    return x, y


def get_lr(it, cfg: TrainConfig):
    """
    Cosine learning rate schedule com warmup:

    - primeiros `warmup_iters` passos: LR sobe linearmente de 0 até o máximo
    - depois: desce suavemente (curva de cosseno) até `min_lr`

    Isso é uma prática padrão que estabiliza o início do treino
    (pesos ainda aleatórios, passos grandes de LR no início podem
    desestabilizar) e refina o ajuste no final.
    """
    if it < cfg.warmup_iters:
        return cfg.learning_rate * (it + 1) / cfg.warmup_iters

    decay_ratio = (it - cfg.warmup_iters) / max(1, cfg.max_iters - cfg.warmup_iters)
    decay_ratio = min(decay_ratio, 1.0)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return cfg.min_lr + coeff * (cfg.learning_rate - cfg.min_lr)


@torch.no_grad()
def estimate_loss(model, data_dir, model_cfg, train_cfg, device):
    """
    Roda alguns batches SEM calcular gradiente (@torch.no_grad),
    só pra medir a loss média — usado pra acompanhar o progresso
    sem gastar memória/tempo com backward.
    """
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(train_cfg.eval_iters)
        for k in range(train_cfg.eval_iters):
            x, y = get_batch(split, data_dir, model_cfg.block_size, train_cfg.batch_size, device)
            with autocast_ctx:
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def main():
    data_dir = os.path.dirname(train_cfg.dataset_path)

    # Carrega o vocabulário gerado pelo prepare_data.py
    with open(os.path.join(data_dir, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)

    model_cfg = ModelConfig(vocab_size=meta["vocab_size"])

    model = GPT(model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"modelo criado: {n_params / 1e6:.2f}M parâmetros")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.learning_rate,
        weight_decay=train_cfg.weight_decay,
        betas=(0.9, 0.99),
    )

    os.makedirs(train_cfg.out_dir, exist_ok=True)
    best_val_loss = float("inf")
    start_iter = 0

    # --- Resume from checkpoint ---
    # Se existe um ckpt.pt compativel com a config atual, carrega pesos,
    # estado do otimizador e retoma do passo seguinte. Permite treinar
    # aos poucos sem perder progresso.
    ckpt_path = os.path.join(train_cfg.out_dir, "ckpt.pt")
    if os.path.exists(ckpt_path):
        print(f"encontrei {ckpt_path}, tentando retomar...")
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
        saved_cfg = checkpoint["model_config"]
        # sanity check: config incompativel = shapes de tensor diferentes = crash
        incompat = (
            saved_cfg.block_size != model_cfg.block_size
            or saved_cfg.n_embd != model_cfg.n_embd
            or saved_cfg.n_layer != model_cfg.n_layer
            or saved_cfg.n_head != model_cfg.n_head
            or saved_cfg.vocab_size != model_cfg.vocab_size
        )
        if incompat:
            raise RuntimeError(
                f"config do checkpoint incompativel com config atual. "
                f"apague {ckpt_path} pra treinar do zero, ou reverta config.py."
            )
        model.load_state_dict(checkpoint["model_state"])
        if "optimizer_state" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_iter = checkpoint["iter"] + 1
        best_val_loss = checkpoint.get("val_loss", float("inf"))
        print(f"retomado do passo {start_iter} (melhor val_loss: {best_val_loss:.4f})")

    t0 = time.time()
    for it in range(start_iter, train_cfg.max_iters):
        # ajusta o learning rate desse passo (cosine schedule)
        lr = get_lr(it, train_cfg)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        # avalia periodicamente e salva checkpoint se melhorou
        if it % train_cfg.eval_interval == 0 or it == train_cfg.max_iters - 1:
            losses = estimate_loss(model, data_dir, model_cfg, train_cfg, device)
            elapsed = time.time() - t0
            print(
                f"passo {it}: loss treino {losses['train']:.4f}, "
                f"loss validação {losses['val']:.4f}, lr {lr:.2e}, "
                f"{elapsed:.1f}s decorridos"
            )

            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                checkpoint = {
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "model_config": model_cfg,
                    "iter": it,
                    "val_loss": best_val_loss,
                }
                torch.save(checkpoint, ckpt_path)
                print(f"  -> novo melhor checkpoint salvo em {ckpt_path}")

        # snapshot weights-only nos pontos didaticos (pra comparar evolucao depois)
        if it in train_cfg.snapshot_iters:
            snapshot = {
                "model_state": model.state_dict(),
                "model_config": model_cfg,
                "iter": it,
                "val_loss": losses["val"] if it % train_cfg.eval_interval == 0 else None,
            }
            snap_path = os.path.join(train_cfg.out_dir, f"ckpt_{it}.pt")
            torch.save(snapshot, snap_path)
            print(f"  -> snapshot salvo em {snap_path}")

        # --- o ciclo central: forward -> loss -> backward -> step ---
        x, y = get_batch("train", data_dir, model_cfg.block_size, train_cfg.batch_size, device)

        with autocast_ctx:
            logits, loss = model(x, y)          # forward: prevê e calcula a loss (bf16 se GPU suportar)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()                          # backward: calcula o gradiente (regra da cadeia)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # evita gradiente explodir
        optimizer.step()                         # step: W_novo = W_antigo - eta * gradiente (via Adam)

        # feedback visual barato entre as avaliacoes completas
        if it > 0 and it % train_cfg.log_interval == 0 and it % train_cfg.eval_interval != 0:
            print(f"passo {it}:  batch loss {loss.item():.4f}")

    print(f"\ntreino concluído. melhor loss de validação: {best_val_loss:.4f}")
    print(f"checkpoint final em: {os.path.join(train_cfg.out_dir, 'ckpt.pt')}")


if __name__ == "__main__":
    main()
