"""A stand-in for ``mcts_demo --server`` that follows the QUARTZ request contract, API 1.1.

It knows the lane ``tictactoe`` and answers with the lowest legal cell shifted
by the seed, so its moves are legal and reproducible but not strong. The field
names and values of its responses are those of the real 1.3.0 binary.

``FAKE_QUARTZ_FAULT`` injects one fault into move requests:

garbage  a line that is not JSON
hang     no answer
exit     the process ends
illegal  an occupied cell
drift    a different move each time the same request arrives
api2     (handshake) the server claims API 2.0
nocuda   ``configure_prod`` with a GPU evaluator fails
flaky    with an evaluator attached, every third production request fails once
         with ``evaluator_call_failed`` and succeeds when asked again
broken   with an evaluator attached, every production request fails that way
"""

import json
import os
import sys
import time

FAULT = os.environ.get("FAKE_QUARTZ_FAULT", "")
LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]
attached = {}  # lane -> dict(gpu=bool, observer=bool)
calls = 0
production = 0


def error(code, message):
    return {"error": message, "error_code": code}


def move(req):
    global calls, production
    if "game" not in req:
        return error("missing_game", "game is required")
    if req["game"] != "tictactoe":
        return error("unknown_game", f"unknown game {req['game']!r}")
    board = [0] * 9
    if "board" in req:
        board = req["board"]
        if not isinstance(board, list):
            return error("invalid_board_type", "board must be an array")
        if len(board) != 9:
            return error("invalid_board_length", "tictactoe needs 9 cells")
        if any(c not in (-1, 0, 1) for c in board):
            return error("invalid_board_value", "cells are -1, 0 or 1")
        if "player" not in req:
            return error("missing_player", "a raw board needs player")
        board = list(board)
    side = 1 if sum(board) == 0 else -1
    if sum(board) not in (0, 1):
        return error("invalid_board_state", "stone counts do not alternate")
    if "board" in req and req["player"] != side:
        return error("player_parity_mismatch", "player disagrees with the board")
    for cell in req.get("moves", []):
        if not isinstance(cell, int) or not 0 <= cell < 9 or board[cell]:
            return error("invalid_moves_value", "bad move in history")
        board[cell], side = side, -side
    won = any(board[a] == board[b] == board[c] != 0 for a, b, c in LINES)
    legal = [i for i, c in enumerate(board) if c == 0]
    if won or not legal:
        return error("terminal_state", "position is already terminal; no legal move")
    mode = req.get("controller_mode", "baseline")
    if mode not in ("baseline", "legacy", "quartz_prod", "quartz_voi_lc174", "fixed"):
        return error("invalid_controller_mode", mode)
    state = attached.get("tictactoe", dict(gpu=False, observer=False))
    if mode not in ("baseline", "legacy") and req.get("require_evaluator") and not state["gpu"]:
        return error("evaluator_not_loaded", "production evaluator required for lane='tictactoe', but none loaded")
    if mode in ("baseline", "legacy") and ("budget_scope" in req or "budget_reserve_us" in req):
        return error("invalid_budget_scope", "the baseline controller is iteration-bounded")
    if mode not in ("baseline", "legacy") and state["gpu"]:
        production += 1
        if FAULT == "broken" or (FAULT == "flaky" and production % 3 == 1):
            return error("evaluator_call_failed", "root key missing from cache after eval")
    calls += 1
    if FAULT == "garbage":
        return "this is not json"
    if FAULT == "hang":
        time.sleep(60)
    if FAULT == "exit":
        sys.exit(3)
    pick = legal[(req.get("seed", 174) + (calls if FAULT == "drift" else 0)) % len(legal)]
    if FAULT == "illegal":
        pick = next(i for i, c in enumerate(board) if c != 0)
    iters = req.get("iters", 200)
    if mode in ("baseline", "legacy"):
        return {"controller_mode": "baseline", "evaluator_kind": "baseline_short_rollout", "evaluator_loaded": False,
                "hbar_eff": 0.0, "iters": iters, "move": pick, "move_str": f"({pick // 3},{pick % 3})", "p_flip": 0.0,
                "search_path": "mcts_server::baseline_isolated"}
    return {"api_version": "1.1", "clock": "virtual", "controller_mode": mode, "chosen_idx": legal.index(pick),
            "evaluator_loaded": state["gpu"], "evaluator_kind": "gpu_unix" if state["gpu"] else "none_seeded_rollout",
            "evaluator_sha256": "ab" * 32 if state["gpu"] else None, "gpu_blocks": 1 if state["gpu"] else 0,
            "observer_kind": "plastic_ctm" if state["observer"] else "stat",
            "observer_sha256": "cd" * 32 if state["observer"] else None, "iters": iters, "move": pick,
            "move_str": f"({pick // 3},{pick % 3})", "root_value": 0.0, "wall_ms": time.perf_counter() % 1,
            "search_path": "coevol166::run_coevol_search_ex", "weights_digest": 7 if state["gpu"] else 0}


def configure(req):
    lane = req.get("lane")
    if not isinstance(lane, str):
        return error("invalid_field_type", "lane must be a string")
    gpu = "gpu_spec" in req
    if gpu and FAULT == "nocuda":
        return error("configure_prod_failed", "cannot reach the GPU worker socket")
    attached[lane] = dict(gpu=gpu, observer="observer_path" in req)
    return {"ok": True, "lane": lane, "evaluator_loaded": gpu, "observer_loaded": "observer_path" in req}


def main():
    if "--server" not in sys.argv:
        print("mcts_demo 1.3.0 (quartz server api 1.1)")
        return
    for line in sys.stdin:
        try:
            req = json.loads(line)
            if not isinstance(req, dict):
                raise ValueError
        except ValueError:
            out = error("invalid_json", "expected one JSON object per line")
        else:
            cmd = req.get("cmd", "move")
            if cmd == "version":
                out = {"api_version": "2.0" if FAULT == "api2" else "1.1", "binary": "mcts_demo", "name": "quartz-mcts",
                       "version": "1.3.0"}
            elif cmd in ("move", "search"):
                out = move(req)
            elif cmd == "configure_prod":
                out = configure(req)
            elif cmd == "quit":
                return
            else:
                out = error("unknown_cmd", str(cmd))
        sys.stdout.write((out if isinstance(out, str) else json.dumps(out)) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
