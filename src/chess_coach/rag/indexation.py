import os
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

CORPUS_DIR = os.path.join(os.path.dirname(__file__), "corpus")
INDEX_PATH  = os.path.join(os.path.dirname(__file__), "index.faiss")
META_PATH   = os.path.join(os.path.dirname(__file__), "index_meta.json")

CHUNK_SIZE  = 300   # words per chunk
EMBED_MODEL = "all-MiniLM-L6-v2"   # small, fast, good enough


# ════════════════════════════════════════════════════════════════════
# Step 1 — Chunking
# ════════════════════════════════════════════════════════════════════

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE) -> list[str]:
    """
    Splits `text` into chunks of roughly `chunk_size` words.
    Returns a list of strings.

    Hint: split the text into words first (str.split()),
          then group them into slices of `chunk_size`.
          A slice of a list: words[i : i + chunk_size]
          Join the slice back into a string with ' '.join(...)
    """
    words = text.split() # TODO: split text into words

    chunks = []
    chunk_num = 1
    for i in range(0,len(words),chunk_size):  # TODO: step through words in chunk_size increments
        chunk = " ".join(words[i : i + chunk_size])      # TODO: slice + join
        chunks.append({"chunk_num":chunk_num,"chunk":chunk})
        chunk_num +=1
    return chunks


# ════════════════════════════════════════════════════════════════════
# Step 2 — Loading the corpus
# ════════════════════════════════════════════════════════════════════

def load_corpus(corpus_dir: str = CORPUS_DIR) -> list[dict]:
    """
    Reads every .txt file in corpus_dir.
    For each file, chunks the text and returns a list of dicts:
        {"source": "lucena", "text": "...chunk text..."}

    Hint: os.listdir(corpus_dir) gives you the filenames.
          source = filename without the .txt extension.
    """
    documents = []
    for filename in os.listdir(corpus_dir):
        if not filename.endswith(".txt"):
            continue
        source = filename.removesuffix(".txt")  # TODO: strip the .txt extension
        path   = os.path.join(corpus_dir, filename)
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        for chunk_dict in chunk_text(text):
            chunk_num = chunk_dict["chunk_num"]
            chunk = chunk_dict["chunk"]
            documents.append({"source":source,"text":chunk, "chunk_num":chunk_num })  # TODO: build the dict
    return documents


# ════════════════════════════════════════════════════════════════════
# Step 3 — Embedding + indexing
# ════════════════════════════════════════════════════════════════════

def build_index():
    """
    Loads corpus, embeds every chunk, builds a FAISS index, saves it.
    Also saves the metadata (source + text per chunk) as JSON
    so we can recover the original text at retrieval time.
    """
    print("Loading corpus...")
    documents = load_corpus()

    print(f"Embedding {len(documents)} chunks...")
    model  = SentenceTransformer(EMBED_MODEL)
    texts  = [doc["text"] for doc in documents]
    embeddings = model.encode(texts, show_progress_bar=True)
    # embeddings is a numpy array of shape (n_chunks, embedding_dim)

    print("Building FAISS index...")
    dim   = embeddings.shape[1]  # TODO: get the embedding dimension from embeddings.shape
    index = faiss.IndexFlatL2(dim)   # L2 = euclidean distance search
    index.add(embeddings.astype(np.float32))                  # TODO: add embeddings (must be float32)

    print(f"Saving index to {INDEX_PATH}")
    faiss.write_index(index, INDEX_PATH)

    print(f"Saving metadata to {META_PATH}")
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(documents, f, ensure_ascii=False, indent=2)

    print(f"Done. {index.ntotal} vectors indexed.")


if __name__ == "__main__":
    build_index()