"""
Embed recipe chunks with bge-base-en-v1.5 (a BERT model, run through Ollama) and write them in
the exact shape Pinecone's upsert expects.

Input:  chunk JSON from `extract_recipe.py --chunks`, or a recipe URL / .html file directly.
Output: <name>.vectors.json, a list of {"id", "values", "metadata"}.

Push it later with:
    index.upsert(vectors=json.load(open("soon_tofu.vectors.json")))
The Pinecone index must be dimension=768, metric="cosine".

Usage:
    python embed_chunks.py soon_tofu.json                 # -> soon_tofu.vectors.json
    python embed_chunks.py a.json b.json -o all.vectors.json
    python embed_chunks.py https://example.com/some-recipe/
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import ollama
import os

from dotenv import load_dotenv
from pinecone import Pinecone

from extract_recipe import estimate_tokens, load_all

# Same model as simple_rag.py. bge-base-en-v1.5: BERT architecture, 768-dim, 512-token context.
EMBEDDING_MODEL = "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf"
DIMENSION = 768
# Pinecone settings. Requests are capped at 2 MB / 1000 vectors; 100 x 768-dim + text stays well under.
DEFAULT_INDEX = "real-index"
UPSERT_BATCH = 100
ENV_PATH = Path(__file__).resolve().parent / "config" / ".env"
# bge is trained with this instruction on *queries* only; passages are embedded as-is.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Pinecone metadata values may be str, number, bool, or list of str. No nulls, no nested objects.
_SCALAR = (str, int, float, bool)


# --------------------------------------------------------------------------- #
# Embedding
# --------------------------------------------------------------------------- #


def _embed(texts: list[str]) -> list[list[float]]:
    """
    Batch-embed texts. truncate=False makes Ollama raise an error for input longer than the
    model's 512-token context instead of silently embedding only the start of it.
    """
    try:
        resp = ollama.embed(model=EMBEDDING_MODEL, input=texts, truncate=False)
    except ollama.ResponseError as e:
        raise RuntimeError(
            f"Ollama embedding failed ({e}). If this mentions context length, a chunk is over "
            f"the model's 512-token limit: re-chunk with a smaller to_chunks(max_tokens=...)."
        ) from e
    vectors = [list(v) for v in resp["embeddings"]]
    if len(vectors) != len(texts):
        raise RuntimeError(f"Expected {len(texts)} embeddings, got {len(vectors)}")
    for i, v in enumerate(vectors):
        if len(v) != DIMENSION:
            raise RuntimeError(f"Embedding {i} has {len(v)} dims, expected {DIMENSION}")
        if not all(math.isfinite(x) for x in v):
            raise RuntimeError(f"Embedding {i} contains NaN/inf")
    return vectors


def embed_query(text: str) -> list[float]:
    """Embed a search query for retrieval (adds bge's query instruction)."""
    return _embed([QUERY_PREFIX + text])[0]


# --------------------------------------------------------------------------- #
# Chunks -> Pinecone vectors
# --------------------------------------------------------------------------- #


def _clean_metadata(meta: dict, chunk_id: str) -> dict:
    """Keep only values Pinecone accepts; fail loudly on anything that would be rejected."""
    out = {}
    for key, value in meta.items():
        if value is None:
            continue
        if isinstance(value, _SCALAR):
            out[key] = value
        elif isinstance(value, list) and all(isinstance(x, str) for x in value):
            out[key] = value
        else:
            raise ValueError(f"Chunk {chunk_id!r}: metadata {key!r} has unsupported type {type(value).__name__}")
    return out


def chunks_to_vectors(chunks: list[dict]) -> list[dict]:
    """
    [{"id", "text", "metadata"}] -> [{"id", "values", "metadata"}], ready for index.upsert().
    metadata keeps "text" so retrieved matches carry their content.
    """
    ids = [c.get("id") for c in chunks]
    if missing := [i for i, c in enumerate(chunks) if not c.get("id") or not c.get("text")]:
        raise ValueError(f"Chunks at positions {missing} have no id or text")
    if dupes := sorted({i for i in ids if ids.count(i) > 1}):
        raise ValueError(f"Duplicate chunk ids would overwrite each other in Pinecone: {dupes}")
    if not chunks:
        return []

    texts = [c["text"] for c in chunks]
    # Early warning using the same estimate extract_recipe chunks with (Ollama has the final say).
    for c in chunks:
        if (t := estimate_tokens(c["text"])) > 512:
            print(f"warning: {c['id']} is ~{t} tokens, may exceed the 512-token limit", file=sys.stderr)

    vectors = _embed(texts)
    return [
        {
            "id": c["id"],
            "values": v,
            "metadata": _clean_metadata(
                {**c.get("metadata", {}), "text": c["text"], "embedding_model": EMBEDDING_MODEL}, c["id"]
            ),
        }
        for c, v in zip(chunks, vectors)
    ]


def load_chunks(source: str) -> list[dict]:
    """Chunk JSON file, or a URL / .html file run through extract_recipe."""
    if not re.match(r"https?://", source) and source.lower().endswith(".json"):
        data = json.loads(Path(source).read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"{source}: expected a JSON list of chunks")
        return data
    chunks = []
    for recipe in load_all(source):
        if problems := recipe.problems():
            print(f"skipping {recipe.title or source!r}: {'; '.join(problems)}", file=sys.stderr)
        chunks += recipe.to_chunks()
    return chunks


def _is_vectors_file(source: str) -> bool:
    return source.lower().endswith(".vectors.json")


def load_vectors(source: str) -> list[dict]:
    """An already-embedded <name>.vectors.json file."""
    data = json.loads(Path(source).read_text(encoding="utf-8"))
    if not isinstance(data, list) or any(len(v.get("values", [])) != DIMENSION for v in data):
        raise ValueError(f"{source}: expected a list of {{'id', 'values', 'metadata'}} with {DIMENSION}-dim values")
    return data


# --------------------------------------------------------------------------- #
# Pinecone
# --------------------------------------------------------------------------- #


def upsert_vectors(vectors: list[dict], index_name: str = DEFAULT_INDEX, namespace: str = "") -> int:
    """Upsert in batches. Same ids overwrite, so re-running on the same recipe is safe."""
    load_dotenv(ENV_PATH)
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        raise RuntimeError(f"PINECONE_API_KEY not set (looked in environment and {ENV_PATH})")
    index = Pinecone(api_key=api_key).Index(index_name)

    dim = index.describe_index_stats().get("dimension")
    if dim and dim != DIMENSION:
        raise RuntimeError(f"Index {index_name!r} is {dim}-dim, but vectors are {DIMENSION}-dim")

    total = 0
    for i in range(0, len(vectors), UPSERT_BATCH):
        resp = index.upsert(vectors=vectors[i : i + UPSERT_BATCH], namespace=namespace)
        total += resp.upserted_count
    return total


def _default_out(sources: list[str], chunks: list[dict]) -> Path:
    if len(sources) == 1 and sources[0].lower().endswith(".json"):
        p = Path(sources[0])
        return p.with_name(p.stem + ".vectors.json")
    if len(sources) == 1 and chunks:
        return Path(chunks[0]["id"].split("#")[0] + ".vectors.json")
    return Path("vectors.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="+", help="chunk .json files, recipe URLs, or .html files")
    ap.add_argument("-o", "--out", help="output path (default: <input>.vectors.json)")
    ap.add_argument("--upsert", action="store_true", help="upsert the vectors to Pinecone")
    ap.add_argument("--index", default=DEFAULT_INDEX, help=f"Pinecone index name (default: {DEFAULT_INDEX})")
    ap.add_argument("--namespace", default="", help="Pinecone namespace (default: the default namespace)")
    ap.add_argument("--no-save", action="store_true", help="don't write the .vectors.json file")
    args = ap.parse_args()

    # Already-embedded .vectors.json files are upserted as-is; everything else gets embedded.
    vectors = [v for s in args.sources if _is_vectors_file(s) for v in load_vectors(s)]
    to_embed = [s for s in args.sources if not _is_vectors_file(s)]
    chunks = [c for s in to_embed for c in load_chunks(s)]
    if not chunks and not vectors:
        sys.exit("No chunks to embed.")
    if chunks:
        new_vectors = chunks_to_vectors(chunks)
        vectors += new_vectors
        if not args.no_save:
            out = Path(args.out) if args.out else _default_out(to_embed, chunks)
            out.write_text(json.dumps(new_vectors, ensure_ascii=False), encoding="utf-8")
            print(f"Wrote {len(new_vectors)} vectors ({DIMENSION}-dim, {EMBEDDING_MODEL}) to {out}", file=sys.stderr)

    if args.upsert:
        n = upsert_vectors(vectors, args.index, args.namespace)
        print(f"Upserted {n} vectors to Pinecone index {args.index!r}", file=sys.stderr)
    elif not chunks:
        print("Nothing to do: pass --upsert to push .vectors.json files to Pinecone.", file=sys.stderr)


if __name__ == "__main__":
    main()
