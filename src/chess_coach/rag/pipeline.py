# Input : a fen
# passes the fen to pattren classifier and gets a patren (str)
# passes the patren to retriver and gets the chuncks
# finaly passes the pattern + chunks to generate_response and gets the response

# pipeline.py
# The final glue: takes a FEN string, runs it through the full RAG pipeline,
# and returns a natural language explanation of the endgame technique.
#
# Flow:
#   FEN → classify() → pattern name
#         pattern name → retrieve() → top-k chunks
#         pattern name + chunks → generate_response() → explanation

from sentence_transformers import SentenceTransformer

from chess_coach.engine.pattern_classifier import classify
from chess_coach.rag.retriever import load_index, retrieve
from chess_coach.rag.generate_response import generate_response


EMBED_MODEL = "all-MiniLM-L6-v2"


def build_pipeline():
    """
    Loads the embedding model and FAISS index once, returns them.
    Call this once at startup — not on every request (expensive).

    TODO: load the SentenceTransformer model (EMBED_MODEL)
    TODO: call load_index() to get index and documents
    TODO: return all three so the caller can pass them to explain()
    """

    model = SentenceTransformer("all-MiniLM-L6-v2") 
    index, documents = load_index()  # TODO
    return model, index, documents


def explain(query:str, fen: str, model, index, documents, top_k: int = 3) -> str:
    """
    Full pipeline: FEN string → natural language explanation.

    Steps:
      1. Classify the position → get the pattern name
      2. If pattern is "unknown", return a simple message (nothing to explain)
      3. Build a query string from the pattern  e.g. "how to win a lucena position"
      4. Retrieve top_k relevant chunks from the vector store
      5. Generate and return the explanation

    TODO: step 1 — call classify(fen)
    TODO: step 2 — handle the "unknown" case
    TODO: step 4 — call retrieve()
    TODO: step 5 — call generate_response() and return the result
    """
    pattern = classify(fen)  # TODO

    if pattern == "unknown":  # TODO
        chunks = [{"text":"No context available, because it's an unknown pattern"}]
    else :
        chunks = retrieve(query,pattern,index,documents,model,top_k) # TODO
    
    
    return generate_response(query,pattern,chunks)   # TODO


# ── Quick test ───────────────────────────────────────────────────────
if __name__ == "__main__":
    # A known Lucena position FEN — feel free to swap for another
    test_fen = "1K1k4/1P6/8/8/8/8/r7/2R5 w - - 0 1"

    model, index, documents = build_pipeline()
    explanation = explain("how to win this position",test_fen, model, index, documents) #The query now is independent, it doesn't depend on the pattrn
    print(explanation)