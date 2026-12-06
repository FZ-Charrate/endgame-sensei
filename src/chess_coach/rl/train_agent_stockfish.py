# Actor-critic agent for endgame play — opponent is Stockfish (UCI engine).
# Drop-in replacement for train_agent_random.py:
#   - random_policy()  →  Stockfish at low depth / short time limit
#   - everything else (Actor, Critic, training math) is identical.

import chess
import chess.engine   # <-- built into python-chess, no extra install needed
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
import random
from dotenv import load_dotenv
import os





import os
from chess_coach.db.connection import get_connection
from chess_coach.db.queries    import insert_game, get_last_game_number, insert_eval
from chess_coach.engine.pattern_classifier import classify

from ..engine.chess_engine import ChessEngine, stockfish_policy


ACTOR_WEIGHTS_PATH  = r"chess_coach/rl/weights/actor_stockfish.weights.h5"  
CRITIC_WEIGHTS_PATH = r"chess_coach/rl/weights/critic_stockfish.weights.h5"

# ════════════════════════════════════════════════════════════════════
# TODO : set the path to your Stockfish binary
# ════════════════════════════════════════════════════════════════════
# Windows example : STOCKFISH_PATH = r"C:\stockfish\stockfish.exe"
# Linux   example : STOCKFISH_PATH = "/usr/games/stockfish"
# Mac     example : STOCKFISH_PATH = "/opt/homebrew/bin/stockfish"



load_dotenv()
STOCKFISH_PATH = os.getenv("STOCKFISH_PATH")

# How long (in seconds) Stockfish is allowed to think per move.
# 0.01 → ~10 ms per move → fast training but still much stronger than random.
# Raise to 0.05 or 0.1 if you want a tougher opponent (slower training).
STOCKFISH_TIME_LIMIT = 0.01





# ════════════════════════════════════════════════════════════════════
# Actor  (unchanged from train_agent_random.py)
# ════════════════════════════════════════════════════════════════════

class Critic:
    NUM_SQUARES = 64
    NUM_PIECE_PLANES = 12
    BOARD_VECTOR_SIZE = NUM_SQUARES * NUM_PIECE_PLANES
    SIDE_TO_MOVE_SIZE = 1
    PROMOTION_CATEGORIES = 5
    MOVE_VECTOR_SIZE = NUM_SQUARES + NUM_SQUARES + PROMOTION_CATEGORIES

    INPUT_SIZE = BOARD_VECTOR_SIZE + SIDE_TO_MOVE_SIZE + MOVE_VECTOR_SIZE

    _PROMOTION_INDEX = {
        None: 0,
        chess.KNIGHT: 1,
        chess.BISHOP: 2,
        chess.ROOK: 3,
        chess.QUEEN: 4,
    }

    def __init__(self):
        self.model = self._build_model()

    def _build_model(self):
        inputs = layers.Input(shape=(self.INPUT_SIZE,))
        x = layers.Dense(256, activation="relu")(inputs)
        x = layers.Dense(128, activation="relu")(x)
        q_value = layers.Dense(1, activation="linear")(x)
        return Model(inputs=inputs, outputs=q_value)

    def encode_board(self, board):
        plane_index = {
            (chess.PAWN,   chess.WHITE): 0,
            (chess.KNIGHT, chess.WHITE): 1,
            (chess.BISHOP, chess.WHITE): 2,
            (chess.ROOK,   chess.WHITE): 3,
            (chess.QUEEN,  chess.WHITE): 4,
            (chess.KING,   chess.WHITE): 5,
            (chess.PAWN,   chess.BLACK): 6,
            (chess.KNIGHT, chess.BLACK): 7,
            (chess.BISHOP, chess.BLACK): 8,
            (chess.ROOK,   chess.BLACK): 9,
            (chess.QUEEN,  chess.BLACK): 10,
            (chess.KING,   chess.BLACK): 11,
        }
        board_vec = np.zeros(self.BOARD_VECTOR_SIZE, dtype=np.float32)
        for square, piece in board.piece_map().items():
            plane = plane_index[(piece.piece_type, piece.color)]
            board_vec[square * self.NUM_PIECE_PLANES + plane] = 1.0
        side_to_move = np.array([1.0 if board.turn == chess.WHITE else 0.0], dtype=np.float32)
        return np.concatenate([board_vec, side_to_move])

    def encode_move(self, move):
        from_vec  = np.zeros(self.NUM_SQUARES,           dtype=np.float32)
        to_vec    = np.zeros(self.NUM_SQUARES,           dtype=np.float32)
        promo_vec = np.zeros(self.PROMOTION_CATEGORIES,  dtype=np.float32)
        from_vec[move.from_square] = 1.0
        to_vec[move.to_square]     = 1.0
        promo_vec[self._PROMOTION_INDEX[move.promotion]] = 1.0
        return np.concatenate([from_vec, to_vec, promo_vec])

    def get_q_value(self, board, move):
        board_vec  = self.encode_board(board)
        move_vec   = self.encode_move(move)
        full_input = np.concatenate([board_vec, move_vec]).reshape(1, -1)
        q_value    = self.model(full_input, training=False)
        return float(q_value[0, 0])


class Actor:
    NUM_SQUARES = 64
    NUM_PIECE_PLANES = 12
    BOARD_VECTOR_SIZE = NUM_SQUARES * NUM_PIECE_PLANES
    SIDE_TO_MOVE_SIZE = 1
    PROMOTION_CATEGORIES = 5
    MOVE_VECTOR_SIZE = NUM_SQUARES + NUM_SQUARES + PROMOTION_CATEGORIES

    INPUT_SIZE = BOARD_VECTOR_SIZE + SIDE_TO_MOVE_SIZE + MOVE_VECTOR_SIZE

    _PROMOTION_INDEX = {
        None: 0,
        chess.KNIGHT: 1,
        chess.BISHOP: 2,
        chess.ROOK: 3,
        chess.QUEEN: 4,
    }

    def __init__(self):
        self.model = self._build_model()

    def _build_model(self):
        inputs = layers.Input(shape=(self.INPUT_SIZE,))
        x      = layers.Dense(256, activation="relu")(inputs)
        x      = layers.Dense(128, activation="relu")(x)
        score  = layers.Dense(1,   activation="linear")(x)
        return Model(inputs=inputs, outputs=score)

    def _encode_board(self, board):
        plane_index = {
            (chess.PAWN,   chess.WHITE): 0,
            (chess.KNIGHT, chess.WHITE): 1,
            (chess.BISHOP, chess.WHITE): 2,
            (chess.ROOK,   chess.WHITE): 3,
            (chess.QUEEN,  chess.WHITE): 4,
            (chess.KING,   chess.WHITE): 5,
            (chess.PAWN,   chess.BLACK): 6,
            (chess.KNIGHT, chess.BLACK): 7,
            (chess.BISHOP, chess.BLACK): 8,
            (chess.ROOK,   chess.BLACK): 9,
            (chess.QUEEN,  chess.BLACK): 10,
            (chess.KING,   chess.BLACK): 11,
        }
        board_vec = np.zeros(self.BOARD_VECTOR_SIZE, dtype=np.float32)
        for square, piece in board.piece_map().items():
            plane = plane_index[(piece.piece_type, piece.color)]
            board_vec[square * self.NUM_PIECE_PLANES + plane] = 1.0
        side_to_move = np.array([1.0 if board.turn == chess.WHITE else 0.0], dtype=np.float32)
        return np.concatenate([board_vec, side_to_move])

    def _encode_move(self, move):
        from_vec  = np.zeros(self.NUM_SQUARES,          dtype=np.float32)
        to_vec    = np.zeros(self.NUM_SQUARES,          dtype=np.float32)
        promo_vec = np.zeros(self.PROMOTION_CATEGORIES, dtype=np.float32)
        from_vec[move.from_square] = 1.0
        to_vec[move.to_square]     = 1.0
        promo_vec[self._PROMOTION_INDEX[move.promotion]] = 1.0
        return np.concatenate([from_vec, to_vec, promo_vec])

    def get_move_scores(self, board, legal_moves):
        board_vec = self._encode_board(board)
        scores = []
        for move in legal_moves:
            move_vec   = self._encode_move(move)
            full_input = np.concatenate([board_vec, move_vec]).reshape(1, -1)
            score      = self.model(full_input, training=False)
            scores.append(float(score[0, 0]))
        return np.array(scores, dtype=np.float32)

    def select_move(self, board):
        legal_moves = list(board.legal_moves)
        scores      = self.get_move_scores(board, legal_moves)
        shifted     = scores - np.max(scores)
        probs       = np.exp(shifted)
        probs      /= probs.sum()
        chosen_index = np.random.choice(len(legal_moves), p=probs)
        return legal_moves[chosen_index]


# ════════════════════════════════════════════════════════════════════
# endgame generator  (unchanged)
# ════════════════════════════════════════════════════════════════════

def generate_endgame_fen(max_attempts=1000) -> str:
    piece_pool = [chess.ROOK, chess.QUEEN, chess.BISHOP, chess.KNIGHT, chess.PAWN]

    for _ in range(max_attempts):
        board    = chess.Board()
        board.clear()
        occupied = set()

        white_king_square = random.choice(list(chess.SQUARES))
        black_king_square = random.choice(list(chess.SQUARES))
        while chess.square_distance(white_king_square, black_king_square) <= 1:
            black_king_square = random.choice(list(chess.SQUARES))
        board.set_piece_at(white_king_square, chess.Piece(chess.KING, chess.WHITE))
        board.set_piece_at(black_king_square, chess.Piece(chess.KING, chess.BLACK))
        occupied.add(white_king_square)
        occupied.add(black_king_square)

        pieces = random.choices(piece_pool, k=3)
        for i, piece_type in enumerate(pieces):
            color = chess.WHITE if i < 2 else random.choice([chess.WHITE, chess.BLACK])
            if piece_type == chess.PAWN:
                sq = random.choice([s for s in chess.SQUARES
                                    if s not in occupied and chess.square_rank(s) not in [0, 7]])
            else:
                sq = random.choice([s for s in chess.SQUARES if s not in occupied])
            board.set_piece_at(sq, chess.Piece(piece_type, color))
            occupied.add(sq)

        board.turn = random.choice([chess.WHITE, chess.BLACK])

        if not board.is_valid():  continue
        if board.is_check():      continue
        if board.is_game_over():  continue
        return board.fen()

    raise RuntimeError(f"Could not generate a valid position in {max_attempts} attempts")


# ════════════════════════════════════════════════════════════════════
# Evaluation
# ════════════════════════════════════════════════════════════════════

def evaluate(actor, num_games=50):
    wins, losses, draws = 0, 0, 0

    # TODO: open one Stockfish process for the whole evaluation
    #       sf_engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
    sf_engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)


    for i in range(num_games):
        move_count  = 0
        agent_color = chess.WHITE if i % 2 == 0 else chess.BLACK
        try:
            engine = ChessEngine(fen=generate_endgame_fen())
        except RuntimeError:
            continue

        while not engine.is_game_over() and move_count < 200:
            if engine.get_board().turn == agent_color:
                move = actor.select_move(engine.get_board())
            else:
                # TODO: replace the line below with a Stockfish move
                #       move = stockfish_move(sf_engine, engine.get_board())
                move = stockfish_policy(sf_engine, engine.get_board())

            engine.push(move)
            move_count += 1

        result = engine.get_board().result()
        if (result == "1-0" and agent_color == chess.WHITE) or \
           (result == "0-1" and agent_color == chess.BLACK):
            wins += 1
        elif result == "1/2-1/2":
            draws += 1
        else:
            losses += 1

    # TODO: always close the engine process when done
    #       sf_engine.quit()
    sf_engine.quit()

    print(f"  → Eval: W={wins} D={draws} L={losses} out of {num_games}")
    return wins, draws, losses


# ════════════════════════════════════════════════════════════════════
# Training loop
# ════════════════════════════════════════════════════════════════════

def run_training(
    actor:      Actor,
    critic:     Critic,
    num_games:  int   = 1000,
    gamma:      float = 0.99,
    actor_lr:   float = 1e-4,
    critic_lr:  float = 1e-3,
    db_conn=None,
    start_game: int = 0
) -> list:

    actor_optimizer  = tf.keras.optimizers.Adam(learning_rate=actor_lr)
    critic_optimizer = tf.keras.optimizers.Adam(learning_rate=critic_lr)
    evaluation_results = []

    # TODO: open ONE Stockfish process for the entire training run
    #       (opening a new process every game would be very slow)
    #       sf_engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
    sf_engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)

    for game_idx in range(num_games):
        agent_color    = chess.WHITE if game_idx % 2 == 0 else chess.BLACK
        opponent_color = not agent_color

        try:
            fen = generate_endgame_fen()
        except RuntimeError:
            continue

        pattern = classify(fen)   # TODO: classify the starting position
        moves_played = []         # TODO: empty list — will collect every move as a string
        engine = ChessEngine(fen=fen)

        while not engine.is_game_over():

            if engine.get_board().turn != agent_color:
                # TODO: replace the line below with a Stockfish move
                #       engine.push(stockfish_move(sf_engine, engine.get_board()))
                move = stockfish_policy(sf_engine,engine.get_board())
                engine.push(move)
                moves_played.append(str(move))  # TODO: append str(move) to moves_played
                continue

            s_board     = engine.get_board().copy()
            legal_moves = engine.legal_moves()
            if not legal_moves:
                break

            board_vec_actor = actor._encode_board(s_board)
            actor_inputs = np.stack([
                np.concatenate([board_vec_actor, actor._encode_move(m)])
                for m in legal_moves
            ])

            raw_scores  = actor.model(actor_inputs, training=False).numpy().flatten()
            shifted     = raw_scores - raw_scores.max()
            probs       = np.exp(shifted)
            probs      /= probs.sum()
            chosen_idx  = np.random.choice(len(legal_moves), p=probs)
            chosen_move = legal_moves[chosen_idx]

            q_sa = critic.get_q_value(s_board, chosen_move)

            engine.push(chosen_move)
            moves_played.append(str(chosen_move))
            board_after_agent = engine.get_board().copy()

            if engine.is_game_over():
                reward    = engine.get_reward(s_board, board_after_agent, None,
                                              agent_color, opponent_color)
                td_target = reward

            else:
                # TODO: replace the line below with a Stockfish move
                #       engine.push(stockfish_move(sf_engine, engine.get_board()))
                sf_move = stockfish_policy(sf_engine, engine.get_board())
                engine.push(sf_move)
                moves_played.append(str(sf_move))
                board_after_opp = engine.get_board().copy()

                reward = engine.get_reward(s_board, board_after_agent, board_after_opp,
                                           agent_color, opponent_color)

                if engine.is_game_over():
                    td_target = reward
                else:
                    next_legal    = engine.legal_moves()
                    board_vec_crt = critic.encode_board(engine.get_board())
                    next_inputs   = np.stack([
                        np.concatenate([board_vec_crt, critic.encode_move(m)])
                        for m in next_legal
                    ])
                    next_q_vals = critic.model(next_inputs, training=False).numpy().flatten()
                    q_next      = float(next_q_vals.max())
                    td_target   = reward + gamma * q_next

            advantage = td_target - q_sa

            # ── Critic update ────────────────────────────────────────────────
            board_vec_crt_s  = critic.encode_board(s_board)
            critic_input     = np.concatenate(
                [board_vec_crt_s, critic.encode_move(chosen_move)]
            ).reshape(1, -1)
            critic_input_tf  = tf.constant(critic_input,  dtype=tf.float32)
            td_target_tf     = tf.constant([[td_target]], dtype=tf.float32)

            with tf.GradientTape() as tape:
                q_pred      = critic.model(critic_input_tf, training=True)
                critic_loss = tf.reduce_mean(tf.square(q_pred - td_target_tf))
            critic_grads = tape.gradient(critic_loss, critic.model.trainable_variables)
            critic_optimizer.apply_gradients(zip(critic_grads, critic.model.trainable_variables))

            # ── Actor update ─────────────────────────────────────────────────
            board_vec_act_s = actor._encode_board(s_board)
            actor_inputs_s  = np.stack([
                np.concatenate([board_vec_act_s, actor._encode_move(m)])
                for m in legal_moves
            ])
            actor_inputs_tf = tf.constant(actor_inputs_s,       dtype=tf.float32)
            advantage_tf    = tf.constant(float(advantage),     dtype=tf.float32)

            with tf.GradientTape() as tape:
                all_scores      = actor.model(actor_inputs_tf, training=True)
                all_scores_flat = tf.squeeze(all_scores, axis=1)
                log_probs       = tf.nn.log_softmax(all_scores_flat)
                log_prob_chosen = log_probs[chosen_idx]
                actor_loss      = -log_prob_chosen * advantage_tf

            actor_grads = tape.gradient(actor_loss, actor.model.trainable_variables)
            actor_optimizer.apply_gradients(zip(actor_grads, actor.model.trainable_variables))

        result     = engine.get_board().result()
        color_name = "white" if agent_color == chess.WHITE else "black"
        print(f"Game {game_idx + 1:>5}/{num_games}  agent={color_name}  result={result}")

        if (game_idx + 1) % 100 == 0:
            wins, draws, losses = evaluate(actor)
            evaluation_results.append((wins, draws, losses))
            # TODO: build a hyperparams dict with gamma, actor_lr, critic_lr, num_games
            #       add frozen_update_freq for rl, stockfish_time_limit for stockfish
            hyperparams = {"gamma": gamma, "actor_lr": actor_lr, "critic_lr":critic_lr, "num_games": num_games, "stockfish_time_limit": STOCKFISH_TIME_LIMIT }  # TODO: fill it

            # TODO: call insert_eval(db_conn, policy, game_idx+1+start_game, wins, draws, losses, hyperparams)
            if db_conn is not None:
                insert_eval(db_conn, "stockfish", game_idx+1+start_game, wins, draws, losses, hyperparams)  # TODO


        #end of game loging:
        

        if db_conn is not None:
            insert_game(db_conn, start_game + game_idx + 1, "stockfish", fen,
                " ".join(moves_played), result, color_name, pattern)


    # TODO: close the Stockfish process when training is done
    #       sf_engine.quit()
    sf_engine.quit()

    #Finally save the weights
    actor.model.save_weights(ACTOR_WEIGHTS_PATH)
    critic.model.save_weights(CRITIC_WEIGHTS_PATH)

    return evaluation_results


def main():
    actor  = Actor()
    critic = Critic()

    # TODO: if ACTOR_WEIGHTS_PATH exists (use os.path.exists()),
    #       load weights: actor.model.load_weights(ACTOR_WEIGHTS_PATH)
    #       same for critic

    if os.path.exists(ACTOR_WEIGHTS_PATH) :
        actor.model.load_weights(ACTOR_WEIGHTS_PATH)

    if os.path.exists(CRITIC_WEIGHTS_PATH) :
        critic.model.load_weights(CRITIC_WEIGHTS_PATH)



    # TODO: open a DB connection with get_connection()
    db_conn = get_connection()
    # TODO: get last game number: start_game = get_last_game_number("random")

    start_game = get_last_game_number("stockfish")
    # TODO: print how many games were already played (so you know you're resuming)
    print(f"Games played for stockfish policy so far : {start_game}")

    run_training(actor, critic, num_games=1000,
                 db_conn=db_conn,        # TODO: pass the connection
                 start_game=start_game)     # TODO: pass start_game


    db_conn.close()

    # TODO: close the DB connection



if __name__ == "__main__":
    main()