import chess


# ════════════════════════════════════════════════════════════════════
# Pattern Classifier
# Input : a FEN string
# Output: one of "opposition", "lucena", "philidor", "queen_vs_king",
#         or "unknown" if none of the patterns match.
# ════════════════════════════════════════════════════════════════════

def classify(fen: str) -> str:
    """
    Classifies a chess endgame position into one of four known patterns.
    Returns "unknown" if none match.

    Order matters: check the most specific patterns first so a position
    that could match multiple rules only gets labelled once.
    """
    board = chess.Board(fen)

    if _is_queen_vs_king(board):
        return "queen_vs_king"

    if _is_lucena(board):
        return "lucena"

    if _is_philidor(board):
        return "philidor"

    if _is_opposition(board):
        return "opposition"

    return "unknown"


# ────────────────────────────────────────────────────────────────────
# Helper: piece inventory
# ────────────────────────────────────────────────────────────────────

def _pieces(board: chess.Board, color: bool) -> list:
    """
    Returns the list of piece types (chess.PAWN, chess.ROOK, …)
    that `color` has on the board, excluding the king.

    Example: if white has a rook and a pawn → [chess.ROOK, chess.PAWN]
    """
    pieces_list = []
    for square, piece in board.piece_map().items():
        piece_type = piece.piece_type
        piece_color = piece.color
        if piece_type != chess.KING and piece_color == color:
            pieces_list.append(piece_type)

    return pieces_list


# ────────────────────────────────────────────────────────────────────
# Pattern 1 — Queen vs King
# One side has only a queen (+ king), the other has only a king.
# ────────────────────────────────────────────────────────────────────

def _is_queen_vs_king(board: chess.Board) -> bool:
    """
    True when one side has exactly [QUEEN] and the other has [].
    """
    white_pieces = _pieces(board, chess.WHITE)
    black_pieces = _pieces(board, chess.BLACK)

    return (sorted(white_pieces) == [chess.QUEEN] and sorted(black_pieces) == []) or \
           (sorted(black_pieces) == [chess.QUEEN] and sorted(white_pieces) == [])


# ────────────────────────────────────────────────────────────────────
# Pattern 2 — Lucena position
# One side has Rook + Pawn (pawn on rank 7, one step from queening),
# the other has only a Rook.
# ────────────────────────────────────────────────────────────────────

def _is_lucena(board: chess.Board) -> bool:
    """
    True when:
      - one side has exactly [ROOK, PAWN]  (the attacking side)
      - the other has exactly [ROOK]       (the defending side)
      - the pawn is on rank 7 (index 6) for white, or rank 2 (index 1) for black.
    """
    white_pieces = _pieces(board, chess.WHITE)
    black_pieces = _pieces(board, chess.BLACK)

    rook_and_pawn = sorted([chess.ROOK, chess.PAWN])

    if not (
        (sorted(white_pieces) == rook_and_pawn and sorted(black_pieces) == [chess.ROOK]) or
        (sorted(black_pieces) == rook_and_pawn and sorted(white_pieces) == [chess.ROOK])
    ):
        return False

    # white_attacking is True if white has the pawn, False if black does
    white_attacking = sorted(white_pieces) == rook_and_pawn
    pawn_square = list(board.pieces(chess.PAWN, white_attacking))[0]
    pawn_rank = chess.square_rank(pawn_square)

    if white_attacking and pawn_rank == 6:
        return True
    if not white_attacking and pawn_rank == 1:
        return True

    return False


# ────────────────────────────────────────────────────────────────────
# Pattern 3 — Philidor position
# Same material as Lucena (R+P vs R) but the pawn hasn't reached
# the 7th rank yet — the defending side is trying to hold the draw.
# ────────────────────────────────────────────────────────────────────

def _is_philidor(board: chess.Board) -> bool:
    """
    True when:
      - one side has exactly [ROOK, PAWN]
      - the other has exactly [ROOK]
      - the pawn is NOT yet on the 7th rank (that would be Lucena).
    """
    white_pieces = _pieces(board, chess.WHITE)
    black_pieces = _pieces(board, chess.BLACK)

    rook_and_pawn = sorted([chess.ROOK, chess.PAWN])

    if not (
        (sorted(white_pieces) == rook_and_pawn and sorted(black_pieces) == [chess.ROOK]) or
        (sorted(black_pieces) == rook_and_pawn and sorted(white_pieces) == [chess.ROOK])
    ):
        return False

    white_attacking = sorted(white_pieces) == rook_and_pawn
    pawn_square = list(board.pieces(chess.PAWN, white_attacking))[0]
    pawn_rank = chess.square_rank(pawn_square)

    if white_attacking and pawn_rank != 6:
        return True
    if not white_attacking and pawn_rank != 1:
        return True

    return False


# ────────────────────────────────────────────────────────────────────
# Pattern 4 — Opposition
# King and pawn endgame where both kings are in direct opposition:
# same file or same rank, exactly 2 squares apart.
# ────────────────────────────────────────────────────────────────────

def _is_opposition(board: chess.Board) -> bool:
    """
    True when:
      - no pieces on the board except kings (and optionally pawns)
      - the two kings are in direct opposition:
          same file OR same rank, with exactly 2 squares between them.
    """
    white_pieces = _pieces(board, chess.WHITE)
    black_pieces = _pieces(board, chess.BLACK)

    for piece_type in white_pieces + black_pieces:
        if piece_type != chess.PAWN:
            return False

    white_king_sq = board.king(chess.WHITE)
    black_king_sq = board.king(chess.BLACK)

    white_king_file = chess.square_file(white_king_sq)
    black_king_file = chess.square_file(black_king_sq)

    white_king_rank = chess.square_rank(white_king_sq)
    black_king_rank = chess.square_rank(black_king_sq)

    file_diff = abs(white_king_file - black_king_file)
    rank_diff = abs(white_king_rank - black_king_rank)

    if (file_diff == 0 and rank_diff == 2) or (rank_diff == 0 and file_diff == 2):
        return True

    return False