import os
from dotenv import load_dotenv
from google import genai

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

GEMINI_MODEL = "gemini-3.6-flash"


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

def _build_prompt(pattern: str, chunks: list[dict]) -> str:
    """
    Builds the prompt to send to Gemini.
    Combines the retrieved chunks into a context block, then asks
    Gemini to explain the pattern to a chess student.

    `pattern` is one of: "lucena", "philidor", "opposition", "queen_vs_king"
    `chunks`  is the list of dicts returned by retrieve(), each with a "text" key.

    Hint: join the chunk texts with "\n\n" to separate them.
          Then build a prompt like:
              "You are a chess coach. Using only the context below, explain
               the {pattern} endgame technique to a beginner chess student.
               Context: ..."
    """
    context = "\n\n".join(chunk["text"] for chunk in chunks)  # TODO: join chunk texts
    prompt  = f"You are a chess coach. Using only the context below, explain the {pattern} endgame technique to a beginner chess student, Context: {context}" 
    
    # TODO: build the full prompt string
    return prompt


# ════════════════════════════════════════════════════════════════════
# Generation
# ════════════════════════════════════════════════════════════════════

def generate_response(pattern: str, chunks: list[dict]) -> str:
    """
    Takes a pattern name and the retrieved chunks,
    builds a prompt, calls Gemini, and returns the explanation as a string.

    Hint: model.generate_content(prompt) returns a response object.
          The text is at response.text
    """
    client    = _init_model()
    prompt   = _build_prompt(pattern, chunks)
    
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
    query   = f"how to win a {pattern} position"
    chunks  = retrieve(query, index, documents, model_embed, top_k=3)

    explanation = generate_response(pattern, chunks)
    print(explanation)