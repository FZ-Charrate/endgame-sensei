import os
from dotenv import load_dotenv
from google import genai

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

GEMINI_MODEL = "gemini-3.5-flash"


# ════════════════════════════════════════════════════════════════════
# Setup
# ════════════════════════════════════════════════════════════════════

def _init_model():
    """
    Reads the API key from the .env file and returns a configured
    Gemini GenerativeModel instance.

    Hint: os.getenv("GEMINI_API_KEY") reads the key from the environment.
          genai.configure(api_key=...) sets it globally.
          genai.GenerativeModel(GEMINI_MODEL) returns the model.
    """
    api_key = os.getenv("GEMINI_API_KEY") # TODO: read GEMINI_API_KEY from environment
    client = genai.Client(api_key=api_key)
    return client


# ════════════════════════════════════════════════════════════════════
# Prompt builder
# ════════════════════════════════════════════════════════════════════
def _build_prompt(query: str, pattern: str, chunks: list[dict]) -> str:
    context = "\n\n".join(chunk["text"] for chunk in chunks)

    if pattern == "unknown":
        position_note = "The user's current position is not recognized yet by our system."
    else:
        position_note = f"The user is currently facing a {pattern} endgame position."

    prompt = (
        f"You are a chess coach.\n\n"
        f"{position_note}\n\n"
        f"User query: {query}\n\n"
        f"Using only the context below, answer the user's query.\n\n"
        f"Context:\n{context}"
    )
    return prompt


# ════════════════════════════════════════════════════════════════════
# Generation
# ════════════════════════════════════════════════════════════════════

def generate_response(query:str, pattern: str, chunks: list[dict]) -> str:
    """
    Takes a pattern name and the retrieved chunks,
    builds a prompt, calls Gemini, and returns the explanation as a string.

    Hint: model.generate_content(prompt) returns a response object.
          The text is at response.text
    """
    client    = _init_model()
    prompt   = _build_prompt(query,pattern, chunks)
    
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt
    )  # TODO: call model.generate_content()
    return response.text     # TODO: return response.text


# ════════════════════════════════════════════════════════════════════
# Entry point for quick testing
# ════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    from chess_coach.rag.retriever import load_index, retrieve #run from src/
    from sentence_transformers import SentenceTransformer

    model_embed = SentenceTransformer("all-MiniLM-L6-v2")
    index, documents = load_index()

    pattern = "lucena"
    query   = f"how to win a this position"
    chunks  = retrieve(query,pattern, index, documents, model_embed, top_k=3)

    explanation = generate_response(query,pattern, chunks)
    print(explanation)