import chess
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from chess_coach.engine.chess_engine import ChessEngine, random_policy, stockfish_policy


class EndgameEnv(gym.Env):
    """
    Gymnasium wrapper around ChessEngine for endgame training.

    The standard Gym loop looks like this:
        obs, info = env.reset()
        while True:
            action = agent.select(obs)       # your Actor
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break

    'terminated' = game ended naturally (checkmate, stalemate, draw).
    'truncated'  = you cut it off early (e.g. move limit reached).
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, agent_color, policy, opponent_policy, max_moves=200):
        super().__init__()

        self.agent_color   = agent_color
        self.max_moves     = max_moves   # safety cap so games can't loop forever
        self.engine        = None        # will be created on reset()
        self.move_count    = 0
        self.opponent_policy = opponent_policy
        self.agent_policy = policy
        self.BOARD_VECTOR_SIZE = 768
        self.NUM_PIECE_PLANES  = 12
        if agent_color == chess.WHITE:
            self.opponent_color = chess.BLACK
        else:
            self.opponent_color = chess.WHITE

        # --- Observation space ---
        # The board state your networks see. We encode it as a flat float vector.
        # Size = 769 (768 piece planes + 1 side-to-move). Fill in the size below.
        # Hint: look at BOARD_VECTOR_SIZE + SIDE_TO_MOVE_SIZE in Critic/Actor.
        obs_size = 769  # TODO: fill in the correct number

        self.observation_space = spaces.Box(
            low=0.0, high=1.0,
            shape=(obs_size,),
            dtype=np.float32,
        )

        # --- Action space ---
        # Chess has variable legal moves, which Gym's Discrete space wasn't
        # designed for. For now we use Discrete(4096) = 64*64 (from-square *
        # to-square). Promotions are ignored here for simplicity; you can
        # extend this later.
        # We rely on the caller only passing *legal* move indices in step().
        self.action_space = spaces.Discrete(64 * 64)

    # -------------------------------------------------------------------------
    def get_move(self, policy_name, board):
        if policy_name == "random":
            return random_policy(board)
        elif policy_name == "stockfish":
            return stockfish_policy(board, engine_path="/usr/local/bin/stockfish", time_limit=0.1)
        else:
            raise ValueError(f"Unknown policy: {policy_name}")

        
    def reset(self, seed=None, options=None):
        """
        Start a new game. Returns (observation, info).
        Called once at the beginning of every episode.
        """
        super().reset(seed=seed)

        self.engine     = ChessEngine()
        self.move_count = 0

        # If the agent plays black, the opponent goes first.
        if self.engine.get_board().turn != self.agent_color:
            opp_move = self.get_move(self.opponent_policy, self.engine.get_board())
            self.engine.push(opp_move)

        obs  = self._get_observation()   # TODO: implement _get_observation below
        info = {}

        return obs, info

    # -------------------------------------------------------------------------

    def step(self, action):
        """
        Apply one agent move and let the opponent reply.
        Returns (observation, reward, terminated, truncated, info).

        `action` here is a chess.Move object.
        (We skip the integer encoding for now — your Actor already produces
        chess.Move directly, so there's no need to convert yet.)
        """

        s_board = self.engine.get_board().copy()   # board BEFORE agent moves
        # 1. Apply the agent's move.
        # TODO: push `action` onto the engine.
        self.engine.push(action)   

        board_after_agent = self.engine.get_board().copy()
        self.move_count += 1

        # 2. Check if the game ended right after the agent's move.
        if self.engine.is_game_over():
            reward     = self.engine.get_reward(board_before_agent_move = s_board, board_after_agent_move=board_after_agent, board_after_opponent_move=None, agent_color=self.agent_color, opponent_color=self.opponent_color)  # TODO: call engine.get_reward() with board_after_opponent=None
            terminated = True
            truncated  = False
            obs        = self._get_observation()
            return obs, reward, terminated, truncated, {}

        # 3. Opponent replies.
        opp_move = self.get_move(self.opponent_policy, self.engine.get_board())
         
        # TODO: push opponent's move onto the engine.
        self.engine.push(opp_move)

        board_after_opp = self.engine.get_board().copy()

        # 4. Compute reward.
        reward = self.engine.get_reward(board_before_agent_move = s_board, board_after_agent_move=board_after_agent, board_after_opponent_move=board_after_opp, agent_color=self.agent_color, opponent_color=self.opponent_color)  # TODO: call engine.get_reward() with all three board states

        # 5. Check termination conditions.
        terminated = self.engine.is_game_over()
        truncated  = self.move_count >= self.max_moves   # cut off very long games

        obs = self._get_observation()
        return obs, reward, terminated, truncated, {}

    # -------------------------------------------------------------------------

    def render(self):
        """Print the current board to the terminal. Optional but useful."""
        print(self.engine.get_board())

    def close(self):
        """Clean up any resources. Nothing to do here for now."""
        pass

    # -------------------------------------------------------------------------
    # Private helpers

    def _get_observation(self):
        """
        Encode the current board state as a flat numpy vector.
        This is what gets returned from reset() and step() as `obs`.

        Hint: you already wrote this encoding in Critic.encode_board().
              You can either copy that logic here, or import the Critic
              class and call critic.encode_board(board) — your choice.
        """
        # TODO: return a numpy float32 vector representing the current board.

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
        for square, piece in self.engine.get_board().piece_map().items():
            plane = plane_index[(piece.piece_type, piece.color)]
            board_vec[square * self.NUM_PIECE_PLANES + plane] = 1.0

        side_to_move = np.array([1.0 if self.engine.get_board().turn == chess.WHITE else 0.0], dtype=np.float32)

        return np.concatenate([board_vec, side_to_move])
        

    def move_to_action(self, move: chess.Move) -> int:
        """
        Converts a chess.Move to an integer index for self.action_space.
        Formula: from_square * 64 + to_square  (ignores promotions).
        """
        # TODO: implement this one-liner.
        return move.from_square * 64 + move.to_square

    def action_to_move(self, action: int) -> chess.Move:
        """
        Converts an integer action back to a chess.Move.
        Inverse of move_to_action.
        Hint: from_square = action // 64,  to_square = action % 64.
        """
        # TODO: implement this one-liner.
        return chess.Move(action // 64, action % 64)