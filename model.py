"""
model.py

A arquitetura inteira do Transformer que discutimos, em código.
Cada classe abaixo corresponde a uma fórmula/conceito específico
da nossa conversa. Leia os comentários acompanhando o código —
essa é a parte mais importante pra você "ver" a teoria virando
implementação real.
"""

import math
import torch
import torch.nn as nn
from torch.nn import functional as F


class LayerNorm(nn.Module):
    """
    LN(x) = gamma * (x - mu) / sigma + beta

    Normaliza a média (mu) e o desvio padrão (sigma) de cada vetor,
    depois reescala com os parâmetros aprendidos gamma (weight) e
    beta (bias). Mantém os números "sob controle" entre as camadas.
    """

    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))   # gamma
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None  # beta

    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):
    """
    Attention(Q, K, V) = softmax(Q K^T / sqrt(d)) . V

    "Causal" quer dizer: cada token só pode olhar pra trás (tokens
    anteriores), nunca pra frente — faz sentido, já que na geração
    o modelo ainda não "viu" o futuro do texto que está criando.
    Isso é implementado com uma máscara que zera as posições futuras
    antes do softmax.
    """

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0

        # Uma única matriz de peso projeta x em Q, K e V simultaneamente
        # (mais eficiente que ter três matrizes separadas). É o W_Q, W_K,
        # W_V "empacotados" — na prática Wx+b aplicado uma vez, depois
        # dividido em três pedaços.
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)

        # Projeção de saída da atenção (mistura as heads de volta)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout

    def forward(self, x):
        B, T, C = x.size()  # batch, tokens (sequência), n_embd

        # Projeta x -> Q, K, V de uma vez, depois separa
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)

        # Reorganiza pra separar as "heads" -> cada head vê uma fatia
        # menor do vetor, e calcula sua própria atenção em paralelo
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        # softmax(Q K^T / sqrt(d)) . V, com máscara causal embutida
        # (a flag is_causal=True já faz o "zera o que é futuro" pra você)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None,
            dropout_p=self.dropout if self.training else 0,
            is_causal=True,
        )

        # Junta as heads de volta num único vetor
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # Projeção final de saída (mistura o resultado das heads)
        y = self.resid_dropout(self.c_proj(y))
        return y


class MLP(nn.Module):
    """
    O feed-forward de cada bloco: dois Wx+b com uma ativação no meio.

    W2 . GELU(W1.x + b1) + b2

    Expande a dimensão (geralmente 4x), aplica a não-linearidade
    (sem isso, empilhar camadas seria matematicamente equivalente
    a uma única camada linear), e projeta de volta pro tamanho original.
    """

    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):
    """
    Um bloco de Transformer completo:

    entrada -> LayerNorm -> Attention -> soma (residual) ->
            -> LayerNorm -> FeedForward -> soma (residual)

    As "somas residuais" (x = x + algo) são um detalhe importante que
    não entramos em detalhe na conversa: elas criam um "atalho" que
    ajuda o gradiente a fluir de volta em redes profundas sem sumir
    (vanishing gradient), especialmente relevante quando você empilha
    muitas camadas (n_layer alto).
    """

    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    """
    O modelo completo: embedding + positional encoding + N blocos
    + LayerNorm final + camada de saída (logits sobre o vocabulário).
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        # Matriz de embedding de token: token_id -> vetor
        # (é o "W_emb" da nossa conversa — um lookup implementado como
        # camada nn.Embedding)
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)

        # Embedding de POSIÇÃO — aqui usamos a versão "aprendida"
        # (em vez do seno/cosseno fixo do paper original), que é mais
        # simples de implementar e funciona bem nessa escala. Cada
        # posição (0, 1, 2... até block_size) tem seu próprio vetor
        # aprendido durante o treino.
        self.position_embedding = nn.Embedding(config.block_size, config.n_embd)

        self.drop = nn.Dropout(config.dropout)

        # As N camadas de Transformer empilhadas
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])

        self.ln_f = LayerNorm(config.n_embd, bias=config.bias)

        # Camada de saída: vetor final -> logits sobre o vocabulário
        # (antes do softmax — o softmax é aplicado depois, na loss
        # ou na geração)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying: a matriz de embedding de entrada e a de saída
        # compartilham os mesmos pesos (lembra da nossa discussão sobre
        # isso? é exatamente essa técnica)
        self.token_embedding.weight = self.lm_head.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        """
        idx: tensor (batch, tokens) com os IDs dos caracteres de entrada
        targets: mesma forma, mas deslocado 1 posição pra frente
                 (o "próximo caractere certo" pra cada posição)
        """
        device = idx.device
        b, t = idx.size()
        assert t <= self.config.block_size, (
            f"sequência de {t} tokens excede o block_size ({self.config.block_size})"
        )

        pos = torch.arange(0, t, dtype=torch.long, device=device)

        # embedding do token + embedding da posição, somados
        # (exatamente: entrada_final = E + PE(pos))
        tok_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(pos)
        x = self.drop(tok_emb + pos_emb)

        # passa pelas N camadas de Transformer
        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)

        if targets is not None:
            # Modo treino: calcula os logits pra TODAS as posições de
            # uma vez, e a loss de cross-entropy contra o alvo certo.
            logits = self.lm_head(x)
            # L = -sum(y_i * log(y_hat_i)) -> cross_entropy já faz
            # o softmax + log + soma internamente, de forma otimizada.
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1
            )
        else:
            # Modo geração: só precisamos do último token da sequência,
            # pra saber "qual o próximo caractere" — economiza cálculo
            # não gerando logits de posições que não vamos usar.
            logits = self.lm_head(x[:, [-1], :])
            loss = None

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Loop autoregressivo: gera um token, adiciona ao contexto,
        gera o próximo, repete. Exatamente o "passo 7" que discutimos.

        temperature: controla o quanto de aleatoriedade entra na escolha
            - baixo (ex: 0.3) -> mais "seguro"/repetitivo
            - alto (ex: 1.2)  -> mais criativo, mais chance de bagunça
        top_k: se definido, só considera os K tokens mais prováveis
            em cada passo (evita escolher algo muito improvável)
        """
        for _ in range(max_new_tokens):
            # corta o contexto pro tamanho máximo que o modelo aceita
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]

            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("Inf")

            # softmax(x_i) = e^(x_i) / sum(e^(x_j)) -> transforma
            # logits numa distribuição de probabilidade de verdade
            probs = F.softmax(logits, dim=-1)

            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)

        return idx
