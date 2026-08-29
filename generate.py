"""
generate.py

Fase de INFERÊNCIA: carrega o checkpoint treinado (pesos congelados)
e gera texto novo a partir de um prompt inicial. Usa tiktoken pra
encode/decode (o mesmo tokenizador que foi usado no treino).

Uso:
    python generate.py --prompt "Eu tô" --temperature 0.8 --tokens 300
"""

import argparse
import os
import pickle

import tiktoken
import torch

from config import TrainConfig
from model import GPT

train_cfg = TrainConfig()


def load_model(ckpt_path, device):
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_cfg = checkpoint["model_config"]

    model = GPT(model_cfg)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()  # modo avaliacao: desliga dropout, etc.

    print(f"checkpoint carregado (passo {checkpoint['iter']}, "
          f"val_loss {checkpoint['val_loss']:.4f})")
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", type=str, default="\n", help="texto inicial (seed)")
    parser.add_argument("--tokens", type=int, default=300,
                         help="quantos tokens gerar (com BPE, ~3-5 chars por token)")
    parser.add_argument("--temperature", type=float, default=0.8,
                         help="0.1=conservador, 1.0=neutro, 1.5+=criativo/caotico")
    parser.add_argument("--top_k", type=int, default=40,
                         help="considera so os K tokens mais provaveis a cada passo")
    parser.add_argument("--n_samples", type=int, default=3,
                         help="quantas variacoes gerar com o mesmo prompt")
    parser.add_argument("--ckpt", type=str, default=None,
                         help="path para checkpoint especifico. Se omitido, usa checkpoints/ckpt.pt (melhor modelo).")
    args = parser.parse_args()

    device = train_cfg.device if torch.cuda.is_available() else "cpu"

    # Carrega meta pra descobrir qual encoding tiktoken foi usado
    data_dir = os.path.dirname(train_cfg.dataset_path)
    with open(os.path.join(data_dir, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    encoding_name = meta.get("tiktoken_encoding", train_cfg.tiktoken_encoding)
    enc = tiktoken.get_encoding(encoding_name)

    ckpt_path = args.ckpt if args.ckpt else os.path.join(train_cfg.out_dir, "ckpt.pt")
    model = load_model(ckpt_path, device)

    start_ids = enc.encode_ordinary(args.prompt)
    if not start_ids:
        # tiktoken pode retornar lista vazia pra prompts como "\n" — usa o
        # token de nova linha como seed manual
        start_ids = enc.encode_ordinary("\n") or [0]
    x = torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...]

    print(f"\n{'=' * 60}")
    print(f"prompt: {args.prompt!r} | temperature: {args.temperature} | top_k: {args.top_k}")
    print(f"{'=' * 60}\n")

    with torch.no_grad():
        for sample in range(args.n_samples):
            y = model.generate(x, args.tokens, temperature=args.temperature, top_k=args.top_k)
            text = enc.decode(y[0].tolist())
            print(f"--- amostra {sample + 1} ---")
            print(text)
            print()


if __name__ == "__main__":
    main()
