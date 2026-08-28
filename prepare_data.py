"""
prepare_data.py

Tokenizador BPE via tiktoken (cl100k_base — vocab do GPT-4, ~100k tokens
que já cobre português nativamente). Diferente do toylm_music, que
usava char-level (111 tokens), aqui cada token cobre em média 3-5
caracteres — o modelo passa a "ver" mais texto em cada posição.

Roda uma vez, antes do treino:
    python prepare_data.py
"""

import os
import pickle
import numpy as np
import tiktoken

from config import TrainConfig

cfg = TrainConfig()


def main():
    print(f"tokenizador: tiktoken.{cfg.tiktoken_encoding}")
    enc = tiktoken.get_encoding(cfg.tiktoken_encoding)
    vocab_size = enc.n_vocab
    print(f"vocab_size: {vocab_size:,}")

    with open(cfg.dataset_path, "r", encoding="utf-8") as f:
        data = f.read()
    print(f"tamanho do corpus: {len(data):,} caracteres ({len(data) / 1_000_000:.2f} MB)")

    # --- Encode todo o corpus ---
    # tiktoken retorna list[int]. Pra corpus grande vale usar encode_ordinary
    # (mais rapido, ignora special tokens).
    print("encoding com tiktoken...")
    ids = enc.encode_ordinary(data)
    n_tokens = len(ids)
    print(f"tokens gerados: {n_tokens:,} (razao caractere/token: {len(data) / n_tokens:.2f})")

    # --- Split treino/validacao ---
    # Split sequencial 90/10 (mesmo padrao do toy). A validacao ficando
    # no final ajuda a testar generalizacao pra material mais recente.
    n = n_tokens
    train_ids = ids[: int(n * 0.9)]
    val_ids = ids[int(n * 0.9):]
    print(f"treino: {len(train_ids):,} tokens")
    print(f"validacao: {len(val_ids):,} tokens")

    # --- Serializacao binaria ---
    # uint32 porque cl100k_base tem 100k+ tokens (nao cabe em uint16).
    train_arr = np.array(train_ids, dtype=np.uint32)
    val_arr = np.array(val_ids, dtype=np.uint32)

    out_dir = os.path.dirname(cfg.dataset_path)
    train_arr.tofile(os.path.join(out_dir, "train.bin"))
    val_arr.tofile(os.path.join(out_dir, "val.bin"))

    # --- Meta ---
    # Como o encoding e o do tiktoken, nao precisa salvar stoi/itos
    # (o generate.py reconstroi a partir do nome do encoding).
    meta = {
        "vocab_size": vocab_size,
        "tiktoken_encoding": cfg.tiktoken_encoding,
        "dtype": "uint32",
    }
    with open(os.path.join(out_dir, "meta.pkl"), "wb") as f:
        pickle.dump(meta, f)

    print(f"\npronto! arquivos gerados em {out_dir}/: train.bin, val.bin, meta.pkl")


if __name__ == "__main__":
    main()
