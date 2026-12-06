# The model learns by playing against itself

# train_agent_rl.py
# Self-play: the agent trains by playing against a FROZEN copy of itself.
# Every FROZEN_UPDATE_FREQ games, the frozen copy is updated to match
# the current actor — giving the agent a progressively stronger opponent.

import chess
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
import random
import os

from chess_coach.db.connection import get_connection
from chess_coach.db.queries    import insert_game, get_last_game_number, insert_eval
from chess_coach.engine.pattern_classifier import classify
from ..engine.chess_engine import ChessEngine, random_policy
# random_policy  → used only in evaluate() as a fixed baseline
# actor_frozen.select_move() → the self-play opponent during training
# rl_policy is NOT imported — it's not used here for now

ACTOR_WEIGHTS_PATH  = r"chess_coach/rl/weights/actor_rl.weights.h5"
CRITIC_WEIGHTS_PATH = r"chess_coach/rl/weights/critic_rl.weights.h5"

# How often (in games) to update the frozen opponent to match the current actor.
# Too low  → opponent changes too fast, training becomes unstable.
# Too high → opponent is always too weak, agent stops improving.
FROZEN_UPDATE_FREQ = 100


# ════════════════════════════════════════════════════════════════════
# Critic  (identical to train_agent_random.py — copy it)
# ════════════════════════════════════════════════════════════════════
class Critic:
    """
    Estimates Q(state, action) for a given board position and a candidate
    move on that board. Built to match the existing `agent.get_q_value(board, move)`
    interface used by `rl_policy` in chess_engine.py - no changes needed there.
    """

    # ---- Encoding sizes (kept as constants so the network input size is
    # derived from them, not hardcoded twice) ----
    NUM_SQUARES = 64
    NUM_PIECE_PLANES = 12  # 6 piece types x 2 colors
    BOARD_VECTOR_SIZE = NUM_SQUARES * NUM_PIECE_PLANES  # 768, flattened
    SIDE_TO_MOVE_SIZE = 1
    PROMOTION_CATEGORIES = 5  # none, knight, bishop, rook, queen
    MOVE_VECTOR_SIZE = NUM_SQUARES + NUM_SQUARES + PROMOTION_CATEGORIES  # from + to + promo

    INPUT_SIZE = BOARD_VECTOR_SIZE + SIDE_TO_MOVE_SIZE + MOVE_VECTOR_SIZE

    # Maps python-chess promotion piece types to a fixed index.
    # move.promotion is None for non-promoting moves.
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
        """
        Plain feedforward network over the flattened board+move encoding.

        ASSUMPTION: starting with Dense layers on a flattened board, not a
        CNN over the 8x8 grid. A CNN would let the network exploit spatial
        structure (adjacency, ranks/files) more naturally, but Dense is
        simpler to trace by hand for a first version. Revisit if learning
        turns out to be too slow/poor once training starts.
        """
        inputs = layers.Input(shape=(self.INPUT_SIZE,))
        x = layers.Dense(256, activation="relu")(inputs)
        x = layers.Dense(128, activation="relu")(x)
        q_value = layers.Dense(1, activation="linear")(x)  # raw scalar, no activation - Q-values aren't bounded
        return Model(inputs=inputs, outputs=q_value)

    # ---- Encoding: board ----

    def encode_board(self, board):
        """
        Encodes `board` as a flat vector: for each of the 64 squares, a
        12-way one-hot over (piece type x color); empty squares are all
        zeros across their 12 slots (no explicit "empty" plane). Plus one
        extra value for side to move (1.0 = white to move, 0.0 = black).

        ASSUMPTION: no board flipping for color symmetry. A black-to-move
        position and the "mirrored" equivalent white-to-move position are
        encoded as genuinely different inputs right now - the network has
        to learn both orientations separately rather than getting that
        symmetry for free. Simpler to start with, but a known thing some
        chess RL setups handle by flipping the board for black instead.
        """
        plane_index = {
            (chess.PAWN, chess.WHITE): 0,
            (chess.KNIGHT, chess.WHITE): 1,
            (chess.BISHOP, chess.WHITE): 2,
            (chess.ROOK, chess.WHITE): 3,
            (chess.QUEEN, chess.WHITE): 4,
            (chess.KING, chess.WHITE): 5,
            (chess.PAWN, chess.BLACK): 6,
            (chess.KNIGHT, chess.BLACK): 7,
            (chess.BISHOP, chess.BLACK): 8,
            (chess.ROOK, chess.BLACK): 9,
            (chess.QUEEN, chess.BLACK): 10,
            (chess.KING, chess.BLACK): 11,
        }

        board_vec = np.zeros(self.BOARD_VECTOR_SIZE, dtype=np.float32)
        for square, piece in board.piece_map().items():
            plane = plane_index[(piece.piece_type, piece.color)]
            board_vec[square * self.NUM_PIECE_PLANES + plane] = 1.0

        side_to_move = np.array([1.0 if board.turn == chess.WHITE else 0.0], dtype=np.float32)

        return np.concatenate([board_vec, side_to_move])

    # ---- Encoding: move ----

    def encode_move(self, move):
        """
        Encodes a single chess.Move as: one-hot from-square (64) +
        one-hot to-square (64) + one-hot promotion piece (5).
        """
        from_vec = np.zeros(self.NUM_SQUARES, dtype=np.float32)
        to_vec = np.zeros(self.NUM_SQUARES, dtype=np.float32)
        promo_vec = np.zeros(self.PROMOTION_CATEGORIES, dtype=np.float32)

        from_vec[move.from_square] = 1.0
        to_vec[move.to_square] = 1.0
        promo_vec[self._PROMOTION_INDEX[move.promotion]] = 1.0

        return np.concatenate([from_vec, to_vec, promo_vec])

    # ---- Public interface used by rl_policy ----

    def get_q_value(self, board, move):  # noqa: keep for rl_policy compatibility
        """
        Returns a single scalar Q-value for playing `move` on `board`.

        ASSUMPTION: this is only ever called when it's the side-to-move's
        own turn being evaluated - i.e. `board.turn` IS the agent's color
        at call time. That's true for how `rl_policy` calls this today
        (it only scores the current side's own legal moves), so we don't
        require a separate `agent_color` argument and instead treat
        `board.turn` as a stand-in for it. If `get_q_value` is ever called
        to evaluate a position from the *other* side's perspective (e.g.
        scoring the opponent's reply for some future feature), this
        assumption breaks silently - there's no check here that would
        catch that.
        """
        board_vec = self.encode_board(board)
        move_vec = self.encode_move(move)
        full_input = np.concatenate([board_vec, move_vec]).reshape(1, -1)

        q_value = self.model(full_input, training=False)
        return float(q_value[0, 0])


class Actor:
    """
    The policy network. Given a board, scores every legal move individually
    (same board+move encoding as the Critic, one forward pass per move),
    then softmaxes those scores into a probability distribution and samples.

    Completely separate from the Critic — own weights, own optimizer, own
    training objective. They learn independently.

    Input per forward pass: board vector + move vector (902, same as Critic).
    Output per forward pass: one raw scalar score for that move.
    Final output of select_move(): one sampled legal chess.Move.
    """

    # Encoding constants — identical to Critic's, kept here so Actor is
    # self-contained and doesn't depend on Critic being instantiated.
    NUM_SQUARES = 64
    NUM_PIECE_PLANES = 12
    BOARD_VECTOR_SIZE = NUM_SQUARES * NUM_PIECE_PLANES  # 768
    SIDE_TO_MOVE_SIZE = 1
    PROMOTION_CATEGORIES = 5  # none, knight, bishop, rook, queen
    MOVE_VECTOR_SIZE = NUM_SQUARES + NUM_SQUARES + PROMOTION_CATEGORIES  # 133

    INPUT_SIZE = BOARD_VECTOR_SIZE + SIDE_TO_MOVE_SIZE + MOVE_VECTOR_SIZE  # 902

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
        """
        Same architecture as the Critic: board+move → one scalar score.
        The difference is how the score is used: the Critic treats it as a
        Q-value estimate, the Actor treats it as a logit to softmax over.
        Same shape, different meaning, different weights, different training.
        """
        inputs = layers.Input(shape=(self.INPUT_SIZE,))
        x = layers.Dense(256, activation="relu")(inputs)
        x = layers.Dense(128, activation="relu")(x)
        score = layers.Dense(1, activation="linear")(x)  # one raw scalar per move
        return Model(inputs=inputs, outputs=score)

    def _encode_board(self, board):
        """Same encoding as Critic.encode_board(). See that docstring for details."""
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
        """Same encoding as Critic.encode_move(). See that docstring for details."""
        from_vec = np.zeros(self.NUM_SQUARES, dtype=np.float32)
        to_vec   = np.zeros(self.NUM_SQUARES, dtype=np.float32)
        promo_vec = np.zeros(self.PROMOTION_CATEGORIES, dtype=np.float32)
        from_vec[move.from_square] = 1.0
        to_vec[move.to_square] = 1.0
        promo_vec[self._PROMOTION_INDEX[move.promotion]] = 1.0
        return np.concatenate([from_vec, to_vec, promo_vec])

    def get_move_scores(self, board, legal_moves):
        """
        Scores every move in `legal_moves` with one forward pass each.
        Returns a numpy array of raw scalars, one per move, in the same
        order as `legal_moves`.

        These are raw logits — not probabilities yet. Softmax happens in
        select_move() so that the training loop can also access the raw
        scores directly (needed to compute the policy gradient loss).

        ASSUMPTION: `legal_moves` is always board.legal_moves for the
        current position — i.e. all moves passed in are actually legal.
        The Actor has no way to verify this; passing illegal moves would
        silently produce scores for them and potentially sample them.
        """
        board_vec = self._encode_board(board)
        scores = []
        for move in legal_moves:
            move_vec = self._encode_move(move)
            full_input = np.concatenate([board_vec, move_vec]).reshape(1, -1)
            score = self.model(full_input, training=False)
            scores.append(float(score[0, 0]))
        return np.array(scores, dtype=np.float32)

    def select_move(self, board):
        """
        Main public method. Scores all legal moves, softmaxes into a
        probability distribution, samples one move.

        Steps:
        1. Collect legal moves from the board.
        2. Score each one with get_move_scores() — one forward pass per move.
        3. Softmax the scores → probability per move.
        4. Sample one move index from that distribution.
        5. Return the corresponding chess.Move.

        No masking needed here — unlike the fixed-output approach, we only
        ever score moves that are already legal, so every candidate in the
        distribution is valid by construction.
        """
        legal_moves = list(board.legal_moves)
        scores = self.get_move_scores(board, legal_moves)  # one scalar per legal move

        # Softmax: subtract max first for numerical stability
        shifted = scores - np.max(scores)
        probs = np.exp(shifted)
        probs /= probs.sum()

        # Sample one move from the distribution
        chosen_index = np.random.choice(len(legal_moves), p=probs)
        return legal_moves[chosen_index]


# ════════════════════════════════════════════════════════════════════
# Endgame generator  (identical — copy it)
# ════════════════════════════════════════════════════════════════════



def generate_endgame_fen(max_attempts=1000) -> str:
    """
    Generates a random legal 5-piece endgame position:
    - White king + 1 random piece
    - Black king + 1 random piece  
    - 1 extra random piece for a random side
    - Nobody in check, game not already over.
    Returns a FEN string for ChessEngine(fen=...).
    """
    piece_pool = [chess.ROOK, chess.QUEEN, chess.BISHOP, chess.KNIGHT, chess.PAWN]

    for _ in range(max_attempts):

        board = chess.Board()
        board.clear()   # start with an empty board

        occupied = set()

        # ── 1. Place the two kings ──────────────────────────────────────
        # Rules: each on a random square, kings must NOT be adjacent
        # (adjacent = any of the 8 surrounding squares).
        # Hint: chess.square_distance(sq1, sq2) returns the Chebyshev
        # distance — it's 1 if two squares are adjacent, >1 otherwise.

        # TODO: pick a random square for the white king,
        #       pick a random square for the black king,
        #       keep re-picking until they are not adjacent,
        #       place both with board.set_piece_at(),
        #       add both squares to `occupied`.

        white_king_square = random.choice(list(chess.SQUARES))
        black_king_square = random.choice(list(chess.SQUARES))

        while chess.square_distance(white_king_square, black_king_square) <= 1:
            black_king_square = random.choice(list(chess.SQUARES))

        board.set_piece_at(white_king_square, chess.Piece(chess.KING, chess.WHITE))
        board.set_piece_at(black_king_square, chess.Piece(chess.KING, chess.BLACK))

        occupied.add(white_king_square)
        occupied.add(black_king_square)

        # ── 2. Place the remaining 3 pieces ─────────────────────────────
        # Pick 3 random piece types from piece_pool.
        # Assign each to white or black at random (50/50).
        # For each piece:
        #   - pick a random square not in `occupied`
        #   - pawns must not go on rank 1 or rank 8
        #     (chess.square_rank(sq) returns 0–7; rank 0 = rank 1, rank 7 = rank 8)
        #   - place it with board.set_piece_at()
        #   - add the square to `occupied`

        pieces = random.choices(piece_pool, k=3)
        piece_1 = pieces[0]
        piece_2 = pieces[1]
        piece_3 = pieces[2]

        if piece_1 == chess.PAWN:
            piece_1_square = random.choice([sq for sq in chess.SQUARES if sq not in occupied and chess.square_rank(sq) not in [0, 7]])
        else : 
            piece_1_square = random.choice([sq for sq in chess.SQUARES if sq not in occupied])
        board.set_piece_at(piece_1_square, chess.Piece(piece_1, chess.WHITE))
        occupied.add(piece_1_square)


        if piece_2 == chess.PAWN:
            piece_2_square = random.choice([sq for sq in chess.SQUARES if sq not in occupied and chess.square_rank(sq) not in [0, 7]])
        else : 
            piece_2_square = random.choice([sq for sq in chess.SQUARES if sq not in occupied])
        board.set_piece_at(piece_2_square, chess.Piece(piece_2, chess.BLACK))
        occupied.add(piece_2_square)



        if piece_3 == chess.PAWN:
            piece_3_square = random.choice([sq for sq in chess.SQUARES if sq not in occupied and chess.square_rank(sq) not in [0, 7]])
        else : 
            piece_3_square = random.choice([sq for sq in chess.SQUARES if sq not in occupied])

        piece_3_color = random.choice([chess.WHITE, chess.BLACK])
        board.set_piece_at(piece_3_square, chess.Piece(piece_3, piece_3_color))
        occupied.add(piece_3_square)

        # TODO: implement the loop described above.

        # ── 3. Set side to move ──────────────────────────────────────────
        board.turn = random.choice([chess.WHITE, chess.BLACK])

        # ── 4. Validate ──────────────────────────────────────────────────
        # Reject the position if:
        #   - board.is_valid() returns False  (python-chess catches illegal states)
        #   - board.is_check() returns True   (we don't want to start in check)
        #   - board.is_game_over() returns True (not already finished)

        if not board.is_valid():
            continue
        if board.is_check():
            continue
        if board.is_game_over():
            continue
        return board.fen()

        # TODO: check the three conditions above.
        # If all pass: return board.fen()

    raise RuntimeError(f"Could not generate a valid position in {max_attempts} attempts")



# ════════════════════════════════════════════════════════════════════
# Evaluation  (against random — same as the random file,
#              so you can compare all 3 policies on the same scale)
# ════════════════════════════════════════════════════════════════════


def evaluate(actor, num_games=50):  # Evaluating against random since we have no medel yet 
    wins, losses, draws = 0, 0, 0
    for i in range(num_games):
        move_count = 0
        agent_color = chess.WHITE if i % 2 == 0 else chess.BLACK
        try:
            engine = ChessEngine(fen=generate_endgame_fen())
        except RuntimeError:
            continue
        while not engine.is_game_over() and move_count < 200:
            if engine.get_board().turn == agent_color:
                move = actor.select_move(engine.get_board())
            else:
                move = random_policy(engine.get_board()) # Opponent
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
    db_conn     = None,
    start_game: int   = 0,
) -> list:

    actor_optimizer  = tf.keras.optimizers.Adam(learning_rate=actor_lr)
    critic_optimizer = tf.keras.optimizers.Adam(learning_rate=critic_lr)
    evaluation_results = []

    # ── Frozen opponent ──────────────────────────────────────────────
    # TODO: create a second Actor() instance called actor_frozen
    actor_frozen = Actor() #This is the opponent, it's the same as our actor but it's frozen with the same weights, gets appdated every FROZEN_UPDATE_FREQ 
    # TODO: copy current weights into it:
    #       actor_frozen.model.set_weights(actor.model.get_weights())
    #       (set_weights takes a list of numpy arrays; get_weights() returns one)
    actor_frozen.model.set_weights(actor.model.get_weights())  # initialization

    for game_idx in range(num_games):
        agent_color    = chess.WHITE if game_idx % 2 == 0 else chess.BLACK
        opponent_color = chess.BLACK if agent_color == chess.WHITE else chess.WHITE

        try:
            fen = generate_endgame_fen()
        except RuntimeError:
            continue

        pattern      = classify(fen)
        moves_played = []
        engine       = ChessEngine(fen=fen)

        while not engine.is_game_over():

            if engine.get_board().turn != agent_color:
                # TODO: opponent move — use actor_frozen.select_move(engine.get_board())
                #       (not random_policy — that's the whole point of self-play)
                opp_move = actor_frozen.select_move(engine.get_board()) # TODO
                engine.push(opp_move)
                moves_played.append(str(opp_move))
                continue

            # ── s : snapshot of the board before the agent's move ────────────
            s_board     = engine.get_board().copy()
            legal_moves = engine.legal_moves()

            if not legal_moves:
                break  # shouldn't happen (is_game_over() catches this), but guard anyway

            # ── Actor: one batched forward pass over every legal move ─────────
            # Encode the board once; concatenate each move vector onto it.
            board_vec_actor = actor._encode_board(s_board)
            actor_inputs = np.stack([
                np.concatenate([board_vec_actor, actor._encode_move(m)])
                for m in legal_moves
            ])  # shape: (n_legal_moves, 902)

            raw_scores = actor.model(actor_inputs, training=False).numpy().flatten()

            # Numerically stable softmax → probability distribution over legal moves
            shifted = raw_scores - raw_scores.max()
            probs   = np.exp(shifted)
            probs  /= probs.sum()

            chosen_idx  = np.random.choice(len(legal_moves), p=probs)
            chosen_move = legal_moves[chosen_idx]

            # ── Critic: Q(s, a) — used to compute advantage after we see r ───
            q_sa = critic.get_q_value(s_board, chosen_move)

            # ── Apply the agent's move; capture the resulting board ──────────
            engine.push(chosen_move)
            moves_played.append(str(chosen_move))
            board_after_agent = engine.get_board().copy()

            # ── Opponent's reply (or game ends right here) ────────────────────
            if engine.is_game_over():
                # Agent delivered mate or created stalemate — no opponent reply.
                reward    = engine.get_reward(s_board, board_after_agent, None,
                                                agent_color, opponent_color)
                td_target = reward  # terminal: γ · V(s') = 0

            else:
                opp_move = actor_frozen.select_move(engine.get_board())
                engine.push(opp_move)
                moves_played.append(str(opp_move))

                board_after_opp = engine.get_board().copy()

                reward = engine.get_reward(s_board, board_after_agent, board_after_opp,
                                            agent_color, opponent_color)

                if engine.is_game_over():
                    # Opponent's reply ended the game (they got stalemated /
                    # we got mated / draw condition triggered).
                    td_target = reward
                else:
                    # Bootstrap: td_target = r + γ · max_a' Q(s', a')
                    # Batch all next-state moves through the critic in one pass.
                    next_legal    = engine.legal_moves()
                    board_vec_crt = critic.encode_board(engine.get_board())
                    next_inputs   = np.stack([
                        np.concatenate([board_vec_crt, critic.encode_move(m)])
                        for m in next_legal
                    ])  # shape: (n_next_legal, 902)
                    next_q_vals = critic.model(next_inputs, training=False).numpy().flatten()
                    q_next    = float(next_q_vals.max())
                    td_target = reward + gamma * q_next

            # δ — the TD error; treated as a constant scalar in both updates below.
            advantage = td_target - q_sa

            # ════════════════════════════════════════════════════════════════
            # CRITIC UPDATE      loss = (Q(s, a) − td_target)²
            #
            # td_target is a Python float → tf.constant → no gradient flows
            # through it, which is exactly what we want (semi-gradient TD).
            # ════════════════════════════════════════════════════════════════
            board_vec_crt_s = critic.encode_board(s_board)
            critic_input = np.concatenate(
                [board_vec_crt_s, critic.encode_move(chosen_move)]
            ).reshape(1, -1)
            critic_input_tf = tf.constant(critic_input,   dtype=tf.float32)
            td_target_tf    = tf.constant([[td_target]],  dtype=tf.float32)

            with tf.GradientTape() as tape:
                q_pred      = critic.model(critic_input_tf, training=True)
                critic_loss = tf.reduce_mean(tf.square(q_pred - td_target_tf))

            critic_grads = tape.gradient(critic_loss, critic.model.trainable_variables)
            critic_optimizer.apply_gradients(zip(critic_grads, critic.model.trainable_variables))

            # ════════════════════════════════════════════════════════════════
            # ACTOR UPDATE       loss = −log π(a | s) · advantage
            #
            # Re-run the batched forward pass inside GradientTape so gradients
            # flow through log_softmax → chosen score → actor weights.
            # advantage is a constant (tf.constant) — not differentiated.
            # ════════════════════════════════════════════════════════════════
            board_vec_act_s = actor._encode_board(s_board)
            actor_inputs_s  = np.stack([
                np.concatenate([board_vec_act_s, actor._encode_move(m)])
                for m in legal_moves
            ])
            actor_inputs_tf = tf.constant(actor_inputs_s, dtype=tf.float32)
            advantage_tf    = tf.constant(float(advantage), dtype=tf.float32)

            with tf.GradientTape() as tape:
                all_scores      = actor.model(actor_inputs_tf, training=True)  # (n_moves, 1)
                all_scores_flat = tf.squeeze(all_scores, axis=1)               # (n_moves,)
                log_probs       = tf.nn.log_softmax(all_scores_flat)           # log π(a|s) ∀a
                log_prob_chosen = log_probs[chosen_idx]                        # log π(chosen|s)
                # Negate because we want to maximise log π · advantage (gradient ascent),
                # and Keras optimizers minimize by convention.
                actor_loss = -log_prob_chosen * advantage_tf

            actor_grads = tape.gradient(actor_loss, actor.model.trainable_variables)
            actor_optimizer.apply_gradients(zip(actor_grads, actor.model.trainable_variables))


        # ── End-of-game ──────────────────────────────────────────────
        result     = engine.get_board().result()
        color_name = "white" if agent_color == chess.WHITE else "black"
        print(f"Game {game_idx + 1:>5}/{num_games}  agent={color_name}  result={result}")

        if db_conn is not None:
            insert_game(db_conn, start_game + game_idx + 1, "rl", fen,
                        " ".join(moves_played), result, color_name, pattern)

        # ── Periodic frozen update ────────────────────────────────────
        if (game_idx + 1) % FROZEN_UPDATE_FREQ == 0:
            # TODO: copy current actor weights into actor_frozen
            #       actor_frozen.model.set_weights(actor.model.get_weights())
            actor_frozen.model.set_weights(actor.model.get_weights())
            print(f"  → Frozen opponent updated at game {game_idx + 1}")

        if (game_idx + 1) % 100 == 0:
            wins, draws, losses = evaluate(actor)
            evaluation_results.append((wins, draws, losses))
            # TODO: build a hyperparams dict with gamma, actor_lr, critic_lr, num_games
            #       add frozen_update_freq for rl, stockfish_time_limit for stockfish
            hyperparams = {"gamma": gamma, "actor_lr": actor_lr, "critic_lr":critic_lr, "num_games": num_games,"frozen_update_freq": FROZEN_UPDATE_FREQ}  # TODO: fill it

            # TODO: call insert_eval(db_conn, policy, game_idx+1+start_game, wins, draws, losses, hyperparams)
            if db_conn is not None:
                insert_eval(db_conn, "rl", game_idx+1+start_game, wins, draws, losses, hyperparams)  # TODO

    actor.model.save_weights(ACTOR_WEIGHTS_PATH)
    critic.model.save_weights(CRITIC_WEIGHTS_PATH)
    return evaluation_results


# ════════════════════════════════════════════════════════════════════
# Entry point
# ════════════════════════════════════════════════════════════════════

def main():
    actor  = Actor()
    critic = Critic()

    # TODO: load weights if files exist (same pattern as the other two files)

    if os.path.exists(ACTOR_WEIGHTS_PATH) :
        actor.model.load_weights(ACTOR_WEIGHTS_PATH)

    if os.path.exists(CRITIC_WEIGHTS_PATH) :
        critic.model.load_weights(CRITIC_WEIGHTS_PATH)

    db_conn    = get_connection()
    start_game = get_last_game_number("rl")
    print(f"Games played for rl policy so far: {start_game}")

    run_training(actor, critic, num_games=1000,
                 db_conn=db_conn, start_game=start_game)

    db_conn.close()


if __name__ == "__main__":
    main()
