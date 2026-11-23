import os
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

INDEX_PATH  = os.path.join(os.path.dirname(__file__), "index.faiss")
META_PATH   = os.path.join(os.path.dirname(__file__), "index_meta.json")
EMBED_MODEL = "all-MiniLM-L6-v2"   # must be the same model used in indexation.py


# ════════════════════════════════════════════════════════════════════
# Loading the index (done once, not on every query)
# ════════════════════════════════════════════════════════════════════

def load_index():
    """
    Loads the FAISS index and the metadata from disk.
    Returns (index, documents) where documents is the list of dicts
    saved by indexation.py: [{"source": ..., "text": ..., "chunk_num": ...}]
    """
    index = faiss.read_index(INDEX_PATH)
    with open(META_PATH, "r", encoding="utf-8") as f:
        documents = json.load(f)
    return index, documents


# ════════════════════════════════════════════════════════════════════
# Retrieval
# ════════════════════════════════════════════════════════════════════

def retrieve(query: str,pattern:str, index, documents: list, model, top_k: int = 3) -> list[dict]:
    """
    Given a query string, returns the top_k most relevant chunks.

    Steps:
    1. Embed the query using the same model as indexation.
    2. Search the FAISS index for the top_k nearest vectors.
    3. Use the returned indices to look up the matching chunks in `documents`.
    4. Return those chunks as a list of dicts.

    Hint: model.encode() takes a list, so pass [query] and take [0] to get one vector.
          Reshape to (1, dim) before passing to index.search().
          index.search(vector, k) returns (distances, indices) — you only need indices.
          indices is a 2D array: take indices[0] to get the flat list.
    """
    # TODO: embed the query
    pattern_aware_query = query + f", The pattren of this game is {pattern}" #Because the uer query might never contain the actual position which makes it hard to retrive relevant chuncks
    query_vector = model.encode(pattern_aware_query)

    # TODO: reshape to (1, dim) and cast to float32
    dim   = query_vector.shape[0]
    query_vector = query_vector.reshape(1,dim)
    query_vector = query_vector.astype("float32")

    # TODO: search the index — returns (distances, indices)
    distances, indices = index.search(query_vector, top_k)

    # TODO: use indices[0] to retrieve the matching dicts from documents
    results = []
    for idx in indices[0]:
        results.append(documents[idx]) #it has the same order, because first we did texts  = [doc["text"] for doc in documents]  so it keeps the same order, then we embedded textx, again same order

    return results


# ════════════════════════════════════════════════════════════════════
# Entry point for quick testing
# ════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    model = SentenceTransformer(EMBED_MODEL)
    index, documents = load_index()

    query = "how to win a Lucena position"
    results = retrieve(query,"lucena", index, documents, model, top_k=3)

    print(f"Top 3 chunks for: '{query}'\n")
    for i, r in enumerate(results):
        print(f"--- Chunk {i+1} (source: {r['source']}, chunk #{r['chunk_num']}) ---")
        print(r["text"])
        print()