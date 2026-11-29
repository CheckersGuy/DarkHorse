"""Small checkers helpers for game records (CheckerBoard PDN, Train --games_out).

Squares 1-32 (standard numbering), FEN as in PDN ("B:W18,K22:B1,2"), moves "a-b" or "axb"
(captures may also be written "a-b": a non-adjacent target square is a jump).
"""
import re


def rc(n):
    r = (n - 1) // 4
    return r, 2 * ((n - 1) % 4) + (1 if r % 2 == 0 else 0)


SQ = {rc(n): n for n in range(1, 33)}


def parse_fen(fen):
    side, *parts = fen.strip().split(":")
    board = {}
    for p in parts:
        col = p[0]
        for tok in p[1:].split(","):
            tok = tok.strip()
            if not tok:
                continue
            king = tok.startswith("K")
            board[int(tok.lstrip("K"))] = (col, king)
    return side, board


def to_fen(side, board):
    out = side
    for col in "WB":
        sq = sorted(s for s, (c, k) in board.items() if c == col)
        out += ":" + col + ",".join(("K" if board[s][1] else "") + str(s) for s in sq)
    return out


def dirs(col, king):
    if king:
        return [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    return [(1, 1), (1, -1)] if col == "B" else [(-1, 1), (-1, -1)]


def promotes(col, sq):
    return (col == "B" and rc(sq)[0] == 7) or (col == "W" and rc(sq)[0] == 0)


def jump_paths(board, sq, col, king, captured):
    """all jump sequences from sq: list of (end square, captured squares)"""
    res = []
    r, c = rc(sq)
    for dr, dc in dirs(col, king):
        mid, dst = SQ.get((r + dr, c + dc)), SQ.get((r + 2 * dr, c + 2 * dc))
        if mid and dst and mid in board and board[mid][0] != col and mid not in captured \
                and dst not in board:
            sub = [] if (not king and promotes(col, dst)) else jump_paths(board, dst, col, king, captured | {mid})
            res += sub if sub else [(dst, captured | {mid})]
    return res


def legal_moves(side, board):
    """legal moves as "a-b" strings (captures are mandatory); duplicates of the same
    from-to with different captured sets are merged"""
    caps, quiet = [], []
    for sq, (col, king) in board.items():
        if col != side:
            continue
        b = dict(board)
        del b[sq]
        for dst, _ in jump_paths(b, sq, col, king, frozenset()):
            caps.append(f"{sq}-{dst}")
        r, c = rc(sq)
        for dr, dc in dirs(col, king):
            dst = SQ.get((r + dr, c + dc))
            if dst and dst not in board:
                quiet.append(f"{sq}-{dst}")
    return sorted(set(caps)) if caps else quiet


def apply(side, board, mv):
    """play mv (a-b or axb) and return (side to move, board); raises ValueError if illegal"""
    sqs = [int(x) for x in re.split(r"[-x]", mv)]
    frm, to = sqs[0], sqs[-1]
    if frm not in board or board[frm][0] != side:
        raise ValueError(f"no own piece on {frm} ({mv})")
    b = dict(board)
    col, king = b.pop(frm)
    (fr, fc), (tr, tc) = rc(frm), rc(to)
    if abs(fr - tr) == 1 and abs(fc - tc) == 1:  # simple move
        if to in b:
            raise ValueError(f"target occupied ({mv})")
    else:  # a jump (possibly multiple)
        paths = [p for p in jump_paths(b, frm, col, king, frozenset()) if p[0] == to]
        if not paths:
            raise ValueError(f"illegal capture {mv}")
        for s in paths[0][1]:
            del b[s]
    b[to] = (col, king or promotes(col, to))
    return ("W" if side == "B" else "B"), b


def norm(m):
    return re.sub(r"[x-]", "-", m)


def parse_pdn(path):
    """CheckerBoard PDN -> list of dicts (event, black, white, result, fen, moves)"""
    text = open(path, errors="ignore").read()
    games = []
    for g in re.split(r"(?=\[Event )", text)[1:]:
        tag = lambda k: (re.search(r'\[' + k + r' "(.*?)"', g) or [None, ""])[1]
        body = re.sub(r"\{.*?\}", " ", g.split("]")[-1], flags=re.S)
        moves = [t for t in body.split() if re.fullmatch(r"\d+(x\d+)+|\d+-\d+", t)]
        games.append(dict(event=tag("Event"), black=tag("Black"), white=tag("White"), result=tag("Result"),
                          fen=tag("FEN") or "B:W21,22,23,24,25,26,27,28,29,30,31,32:B1,2,3,4,5,6,7,8,9,10,11,12",
                          moves=moves))
    return games
