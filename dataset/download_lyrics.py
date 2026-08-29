"""
download_lyrics.py

Baixa letras de multiplos artistas via API do Genius, limpa artefatos
comuns (tags de secao, footer, contribuidores), deduplica musicas que
aparecem em varios artistas (features), e gera o corpus concatenado em
dataset/lyrics.txt.

Cada artista tambem tem seu arquivo individual em dataset/raw/<slug>.txt.
Se o script for interrompido, na proxima execucao artistas ja baixados
sao pulados (retomada automatica).

O token do Genius e lido de GENIUS_TOKEN no ambiente — nao hardcodar.

Uso:
    python dataset/download_lyrics.py

Para forcar re-download de um artista, apague o arquivo dataset/raw/<slug>.txt
correspondente e rode de novo.
"""

import os
import re
import sys
import unicodedata
from pathlib import Path

import lyricsgenius


# --- Configuracao ---

ARTISTS = [
    # --- Primeira rodada (baixados em 2026-08-28 tarde) ---
    "Matuê",
    "Brandão",
    "Teto",
    "WIU",
    "Franco the sir",
    "Luccas Carlos",
    "BK",
    "2zdinizz",
    "Alee",
    "Maui",
    "Budah",
    "Delacruz",
    "L7NNON",
    "NOG",
    "Filipe Ret",
    "TZ da Coronel",
    "Dessiiik",
    "Pumapjl",
    "Veigh",
    "MD Chefe",
    "Nina",
    "Major RD",
    "LPT Zlatan",
    "Djonga",
    "JOTAPÊ",
    "Xamã",
    "Orochi",

    # --- Segunda rodada (ecossistema Matue + trap com peso) ---
    "Cabelinho",
    "Chris MC",
    "Sain",
    "MC Marechal",
    "Froid",

    # --- Old school do rap BR (adiciona portugues mais tradicional) ---
    "Racionais MC's",
    "Sabotage",
    "Emicida",
    "Criolo",
    "Rincon Sapiência",
    "Rashid",
    "MV Bill",
    "Rael",
    "Kamau",

    # --- Trap moderno com peso lirico ---
    "Vulgo FK",
    "Yunk Vino",
    "Sant",
    "KayBlack",

    # --- Adicoes ---
    "Tchelo",
    "Maru2D",
    "Ryu the Runner",
    "Cashley",
    "Pedro Qualy",
]

# Se True, inclui musicas em que o artista so faz feature.
# Isso multiplica a chance de duplicatas — a dedup por titulo cuida disso.
INCLUDE_FEATURES = True

# Limita numero de musicas por artista (None = todas).
MAX_SONGS_PER_ARTIST = None

# Diretorios de saida
BASE_DIR = Path(__file__).parent
RAW_DIR = BASE_DIR / "raw"
OUT_PATH = BASE_DIR / "lyrics.txt"


# --- Utilitarios ---


def slugify(name: str) -> str:
    """Normaliza nome de artista pra usar como filename."""
    nfkd = unicodedata.normalize("NFKD", name)
    ascii_name = "".join(c for c in nfkd if not unicodedata.combining(c))
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", ascii_name).strip("_").lower()
    return slug or "artist"


def normalize_title(title: str) -> str:
    """
    Normaliza titulo de musica pra dedup entre artistas.
    Remove parenteses de feature, remix tags, e caixa.
    """
    if not title:
        return ""
    t = title.lower()
    t = re.sub(r"\(feat\.?.*?\)", "", t)
    t = re.sub(r"\(ft\.?.*?\)", "", t)
    t = re.sub(r"\(with.*?\)", "", t)
    t = re.sub(r"\(prod\.?.*?\)", "", t)
    t = re.sub(r"\(remix\)", "", t)
    t = re.sub(r"\(live.*?\)", "", t)
    t = re.sub(r"[^\w\s]", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def clean_lyrics(text: str) -> str:
    """
    Remove ruidos comuns injetados pelo Genius:
    - Tags de secao entre colchetes: [Verso 1: X & Y], [Refrao]
    - Cabecalho "N Contributors ... Lyrics"
    - Rodape "Embed" e contadores tipo "50.4KEmbed"
    - "You might also like"
    - Blocos "See <artist> LiveGet tickets..."
    """
    if not text:
        return ""
    text = re.sub(r"^\d+\s*Contributors?.*?Lyrics", "", text, count=1, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"\[[^\]]*\]", "", text)
    text = re.sub(r"You might also like", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\d*\.?\d*K?Embed\s*$", "", text.strip(), flags=re.IGNORECASE)
    text = re.sub(r"See .*? LiveGet tickets.*$", "", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# --- Download por artista ---


def download_artist(name: str, genius: "lyricsgenius.Genius", seen_titles: set) -> list[tuple[str, str]]:
    """
    Baixa todas as letras do artista, limpa e retorna lista de
    (titulo_original, letra_limpa). Ja aplica a dedup global via
    seen_titles (mutado em lugar).
    """
    print(f"\n--- {name} ---")
    artist = genius.search_artist(
        name,
        max_songs=MAX_SONGS_PER_ARTIST,
        include_features=INCLUDE_FEATURES,
        sort="popularity",
    )
    if artist is None:
        print(f"  ! artista nao encontrado: {name}")
        return []

    songs = artist.songs or []
    kept: list[tuple[str, str]] = []
    duplicates = 0
    too_short = 0

    for song in songs:
        title = song.title or ""
        norm = normalize_title(title)
        if norm and norm in seen_titles:
            duplicates += 1
            continue

        cleaned = clean_lyrics(song.lyrics or "")
        if not cleaned or len(cleaned) < 50:
            too_short += 1
            continue

        if norm:
            seen_titles.add(norm)
        kept.append((title, cleaned))

    print(f"  {len(songs)} encontradas, {len(kept)} mantidas, {duplicates} duplicatas, {too_short} curtas")
    return kept


# --- Main ---


def main():
    token = os.environ.get("GENIUS_TOKEN")
    if not token:
        print("ERRO: variavel de ambiente GENIUS_TOKEN nao definida.", file=sys.stderr)
        sys.exit(1)

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    genius = lyricsgenius.Genius(
        token,
        excluded_terms=["(Remix)", "(Live)", "(Traducao)", "(Tradução)", "(Romanization)"],
        remove_section_headers=False,
        skip_non_songs=True,
        timeout=15,
        retries=3,
    )
    genius.verbose = True

    seen_titles: set[str] = set()
    per_artist_stats: list[tuple[str, int, int]] = []  # (name, n_songs, n_chars)

    for name in ARTISTS:
        slug = slugify(name)
        raw_path = RAW_DIR / f"{slug}.txt"

        # retomada: se ja tem arquivo raw, aproveita e adiciona ao dedup
        if raw_path.exists():
            existing = raw_path.read_text(encoding="utf-8")
            n_songs = existing.count("\n\n\n") + 1 if existing.strip() else 0
            # extrai titulos ja gravados do cabecalho pra popular seen_titles
            for m in re.finditer(r"^# TITLE: (.+)$", existing, flags=re.MULTILINE):
                norm = normalize_title(m.group(1))
                if norm:
                    seen_titles.add(norm)
            per_artist_stats.append((name, n_songs, len(existing)))
            print(f"[cache] {name}: {n_songs} letras, {len(existing):,} chars (pulando download)")
            continue

        kept = download_artist(name, genius, seen_titles)
        if not kept:
            per_artist_stats.append((name, 0, 0))
            continue

        # grava arquivo do artista com titulos como cabecalhos
        blocks = [f"# TITLE: {title}\n{lyrics}" for title, lyrics in kept]
        artist_text = "\n\n\n".join(blocks) + "\n"
        raw_path.write_text(artist_text, encoding="utf-8")
        per_artist_stats.append((name, len(kept), len(artist_text)))

    # --- Concatenacao final ---
    print("\n=== concatenando corpus final ===")
    all_parts: list[str] = []
    for name in ARTISTS:
        raw_path = RAW_DIR / f"{slugify(name)}.txt"
        if not raw_path.exists():
            continue
        text = raw_path.read_text(encoding="utf-8")
        # remove os cabecalhos "# TITLE:" — nao devem entrar no treino
        text = re.sub(r"^# TITLE: .+$\n", "", text, flags=re.MULTILINE)
        all_parts.append(text.strip())

    corpus = "\n\n\n".join(all_parts) + "\n"
    OUT_PATH.write_text(corpus, encoding="utf-8")

    # --- Sumario ---
    print("\n=== sumario ===")
    print(f"{'artista':<25} {'letras':>8} {'chars':>12}")
    print("-" * 50)
    total_songs = 0
    total_chars_raw = 0
    for name, n_songs, n_chars in per_artist_stats:
        print(f"{name:<25} {n_songs:>8} {n_chars:>12,}")
        total_songs += n_songs
        total_chars_raw += n_chars
    print("-" * 50)
    print(f"{'total':<25} {total_songs:>8} {total_chars_raw:>12,}")
    print()
    print(f"corpus final concatenado em {OUT_PATH}")
    print(f"tamanho: {len(corpus):,} caracteres ({len(corpus) / 1_000_000:.2f} MB)")
    print(f"titulos unicos vistos (dedup global): {len(seen_titles)}")


if __name__ == "__main__":
    main()
