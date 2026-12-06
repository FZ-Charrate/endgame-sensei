# How does FastApi work ?
# First we have THE app : app = FastAPI(), this is the main application, or server, it's a FastAPI() instance
# Second : endpoints, in order to acsess your fastapi interface, u acess it trough http://localhost:port, for endpoints, they are defined like so @app.get("/endpoint_name"), they are like functions of your app, s u acess them like so : http://localhost:port/endpoint_name
#How evrthng works together : browser/client → FastAPI endpoint → pipeline.py / queries.py → response, depends on what we want

"""
Full endpoint list:

Endpoint	What it does
POST /classify	FEN → pattern name
POST /explain	FEN + query → RAG explanation
GET /games	list games, filter by policy, we'll choose filters later
GET /eval	evaluation results over time
POST /game/start	start a new playable game
POST /game/{id}/move	send user move, get agent move back
GET /game/{id}/state	current board state

"""

#----------------------------------------------------------------------------------------------------------------
# api/main.py
# FastAPI backend — exposes the chess coach as an HTTP API.
#
# Run from src/ with:
#   uvicorn chess_coach.api.main:app --reload
#
# All heavy resources (RAG pipeline, actor weights) are loaded ONCE
# at startup and reused across requests — not reloaded per call.

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from pydantic import BaseModel
import uuid
import chess
import os

from chess_coach.engine.pattern_classifier import classify as classify_fen
from chess_coach.engine.chess_engine       import ChessEngine, random_policy
from chess_coach.rag.pipeline              import build_pipeline, explain
from chess_coach.db.queries                import get_games_by_policy, get_last_game_number
from chess_coach.db.connection             import get_connection
from chess_coach.rl.train_agent_random import generate_endgame_fen

app = FastAPI() # our main server
import os

static_dir = os.path.join(os.path.dirname(__file__), "static")
app.mount("/static", StaticFiles(directory=static_dir), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],      # fine for local dev
    allow_methods=["*"],
    allow_headers=["*"],
)

# ════════════════════════════════════════════════════════════════════
# Startup — load everything once
# ════════════════════════════════════════════════════════════════════

# RAG pipeline (SentenceTransformer + FAISS index) — expensive to load
rag_model, rag_index, rag_documents = build_pipeline()

# One Actor per policy — loaded from saved weights if they exist.
# Import Actor from any training file (they're identical classes).
from chess_coach.rl.train_agent_random import Actor

def _load_actor(weights_path: str) -> Actor:
    """
    TODO: create an Actor(), load weights if the file exists,
          return the actor.
          Hint: os.path.exists(weights_path) to check,
                actor.model.load_weights(weights_path) to load.
    """
    actor = Actor()
    if os.path.exists(weights_path) :
        actor.model.load_weights(weights_path)

    return actor

ACTORS = {
    "random":    _load_actor("actor_random.weights.h5"),
    "stockfish": _load_actor("actor_stockfish.weights.h5"),
    "rl":        _load_actor("actor_rl.weights.h5"),
} #This is a dict that stores ACTOR class objct, eg : ACTORS["random"], is an ACTOR class object (random policy trained)

# In-memory game sessions — maps game_id (str) to game state dict. because we might have multiple users running many games at the same time, so we need a temp dataset to save them
# Each session holds the live board and which color the agent plays.
# Sessions are lost when the server restarts (fine for a CV project).
game_sessions: dict = {} # We can add games to our postgerSQL database later


# ════════════════════════════════════════════════════════════════════
# Request / Response bodies  (Pydantic models)
# FastAPI uses these to validate incoming JSON automatically.
# ════════════════════════════════════════════════════════════════════

class FENRequest(BaseModel):
    fen: str

class ExplainRequest(BaseModel):
    fen:   str
    query: str

class StartGameRequest(BaseModel):
    policy:     str   # "random" | "stockfish" | "rl"
    user_color: str   # "white" | "black"

class MoveRequest(BaseModel):
    move: str   # UCI string e.g. "e2e4"


# ════════════════════════════════════════════════════════════════════
# Endpoints
# ════════════════════════════════════════════════════════════════════

@app.post("/classify")
def classify_position(req: FENRequest):
    """
    Returns the endgame pattern detected in the given FEN.

    TODO: call classify_fen(req.fen) and return {"pattern": result}
    """
    pattern = classify_fen(req.fen)
    return {"pattern": pattern}



@app.post("/explain")
def explain_position(req: ExplainRequest):
    """
    Runs the full RAG pipeline on a FEN + user query.

    TODO: call explain(req.query, req.fen, rag_model, rag_index, rag_documents)
          return {"explanation": result}
    """
    explanation = explain(req.query, req.fen , rag_model, rag_index, rag_documents, 3)
    return {"explanation": explanation}


@app.get("/games")
def get_games(policy: str):
    """
    Returns all logged games for a given policy.
    Called as: GET /games?policy=random

    TODO: call get_games_by_policy(policy)
          return {"games": results}
    """
    games=  get_games_by_policy(policy) #a list of tuples
    return {"games": games}


@app.get("/eval")
def get_eval_results(policy: str):
    """
    Returns evaluation checkpoints for a given policy.
    Called as: GET /eval?policy=random

    TODO: open a connection, SELECT * FROM eval_results WHERE policy = %s,
          fetchall(), close, return {"eval_results": results}
    """
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM eval_results WHERE policy = %s",(policy,))
    results= cur.fetchall()
    conn.close()
    return {"eval_results": results}


@app.post("/game/start")
def start_game(req: StartGameRequest):
    """
    Creates a new game session. Returns a game_id and the starting FEN.

    Steps:
    1. Validate that req.policy is in ACTORS, raise HTTPException 400 if not.
    2. Generate a starting FEN with generate_endgame_fen() — import it from train_agent_random.
    3. Create a chess.Board(fen) for the session.
    4. Determine agent_color from req.user_color (opposite of user).
    5. Generate a game_id with str(uuid.uuid4()).
    6. Store in game_sessions[game_id] = {"board": board, "actor": ACTORS[req.policy], "agent_color": agent_color}
    7. Return {"game_id": game_id, "fen": fen, "agent_color": req.user_color}

    TODO: implement the steps above.
    Hint: HTTPException(status_code=400, detail="...") raises a 400 error.
    """
    if req.policy not in ACTORS.keys():
        raise HTTPException(status_code=400, detail=f"This policy doesn't exist, \nPolicies: random, rl, stockfish \nYour Policy: {req.policy}")

    starting_fen = generate_endgame_fen()
    session_board = chess.Board(starting_fen)
    agent_color = chess.BLACK if req.user_color == "white" else chess.WHITE
    game_id = str(uuid.uuid4()) #make sure it's unique
    game_sessions[game_id] = {"board": session_board, "actor": ACTORS[req.policy], "agent_color": agent_color}
    return {"game_id": game_id, "fen": starting_fen, "agent_color": "black" if agent_color == chess.BLACK else "white"}




@app.post("/game/{game_id}/move")
def make_move(game_id: str, req: MoveRequest): #req.move : UCI string e.g. "e2e4"
    """
    User sends their move; server applies it, agent replies.
    Returns the new FEN and the agent's move.

    Steps:
    1. Look up game_sessions[game_id] — raise 404 if not found.
    2. Parse the user's move: chess.Move.from_uci(req.move)
    3. Check it's legal: if move not in board.legal_moves → raise 400.
    4. Push the user's move onto the board.
    5. If game is over: return result, no agent move.
    6. Agent picks a move: actor.select_move(board)
    7. Push the agent's move.
    8. Return {"fen": board.fen(), "agent_move": str(agent_move),
               "is_game_over": board.is_game_over(), "result": board.result()}

    TODO: implement the steps above.
    """
    try :
        game= game_sessions[game_id]
    except Exception as e:
        print("game not found")
        raise HTTPException(status_code=400, detail=f"Game not found")
    board = game["board"]
    move= chess.Move.from_uci(req.move) #user's move
    if move not in board.legal_moves :
        raise HTTPException(status_code=400, detail=f"Ileagal move")

    board.push(move)
    if board.is_game_over():
        return {"fen": board.fen(), "agent_move": None, "is_game_over": True, "result": board.result()}
    actor = game["actor"]
    agent_move = actor.select_move(board)
    board.push(agent_move)
    return {"fen": board.fen(), "agent_move": str(agent_move),
               "is_game_over": board.is_game_over(), "result": board.result()}



@app.get("/game/{game_id}/state")
def get_game_state(game_id: str):
    """
    Returns the current FEN of an ongoing game.

    TODO: look up game_sessions[game_id], raise 404 if missing,
          return {"fen": board.fen(), "is_game_over": board.is_game_over()}
    """
    try :
        game= game_sessions[game_id]
    except Exception as e:
        print("game not found")
        raise HTTPException(status_code=400, detail=f"Game not found")
    board = game["board"]

    return {"fen": board.fen(), "is_game_over": board.is_game_over()}