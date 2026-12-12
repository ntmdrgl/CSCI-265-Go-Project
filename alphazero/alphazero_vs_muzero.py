import argparse
import random
from html import escape
from pathlib import Path
import textwrap

import torch

import train
from alphazero.search import alphazero_search
from compare_search import POSITIONS, act, build_muzero, compare, load_muzero, name, position_from
from mcts_visualize import board_svg
from muzero.encoding import encode_action, encode_observations
from muzero.game import DEFAULT_KOMI, load_go_game
from train_alphazero import build_network, load_alphazero

TEAL, ORANGE, GRAY, INK, MUTED, BLUE, VIOLET, RED = (
    "#007d79", "#d97706", "#98a2b3", "#243247", "#667085", "#2f6fd6", "#6a4ce2", "#c2410c")
PANEL = 440

def alphazero_line(network, states, actions):
    steps, line = [], list(states)
    for action in actions:
        state = line[-1]
        if state.is_terminal():                                              # RULE 3
            steps.append({"kind": "stopped", "action": action,
                          "why": "game already over: nothing left to search"})
            break
        if action not in state.legal_actions():                              # RULE 2
            steps.append({"kind": "never", "action": action,
                          "why": "not in OpenSpiel's legal moves: never in the tree"})
            break
        nxt = state.clone()
        nxt.apply_action(action)                                             # RULE 1
        line.append(nxt)
        if nxt.is_terminal():
            mover = state.current_player()
            steps.append({"kind": "terminal", "action": action, "state": nxt,
                          "value": nxt.returns()[1 - mover], "returns": nxt.returns()})
        else:
            with torch.inference_mode():
                network.eval()
                obs = encode_observations(line, len(line) - 1).unsqueeze(0)
                _, v = network(obs)
            steps.append({"kind": "board", "action": action, "state": nxt, "value": float(v),
                          "legal": len(nxt.legal_actions())})
    return steps


def muzero_line(networks, states, actions):
    steps = []
    with torch.inference_mode():
        for net in networks.values():
            net.eval()
        hidden = networks["representation"](encode_observations(states, len(states) - 1).unsqueeze(0))
        _, v0 = networks["prediction"](hidden)
        steps.append({"kind": "root", "hidden": hidden[0].mean(dim=0).tolist(), "value": float(v0)})
        for action in actions:
            hidden = networks["dynamics"](hidden, encode_action(action).unsqueeze(0))    # g
            _, v = networks["prediction"](hidden)                                          # f
            steps.append({"kind": "hidden", "action": action, "hidden": hidden[0].mean(dim=0).tolist(),
                          "value": float(v)})
    return steps


def reality(states, actions):
    verdicts, state = [], states[-1].clone()
    for action in actions:
        if state is None:
            verdicts.append("inside an impossible line")
        elif state.is_terminal():
            verdicts.append("after the real game ended")
            state = None
        elif action not in state.legal_actions():
            verdicts.append("illegal in real Go")
            state = None
        else:
            state.apply_action(action)
            verdicts.append("legal")
    return verdicts


class Observation:

    def __init__(self, tensor):
        self._tensor = tensor

    def observation_tensor(self, player=0):
        return self._tensor


class RealWorld:
    def __init__(self, state):
        self._state = state

    def observation_tensor(self, player=0):
        return self._state.observation_tensor(player)

    def legal_actions(self):
        return self._state.legal_actions()

    def is_terminal(self):
        return self._state.is_terminal()

    def current_player(self):
        return self._state.current_player()

    def clone(self):
        raise RuntimeError("the real world can't be copied: there is no simulator to imagine a move in")


def real_world_test(az_net, mz_nets, states, simulations, seed):
    history = [Observation(s.observation_tensor(0)) for s in states[:-1]] + [RealWorld(states[-1])]
    out = {}
    try:
        action, _ = alphazero_search(az_net, history, simulations, "cpu", random.Random(seed), explore=False)
        out["alphazero"] = f"chose {name(action)}"
    except RuntimeError as error:
        out["alphazero"] = f"fails: {error}"
    try:
        action, _ = train.search(mz_nets, history, simulations, "cpu", random.Random(seed), explore=False)
        out["muzero"] = f"chose {name(action)} after {simulations} imagined simulations"
    except RuntimeError as error:
        out["muzero"] = f"fails: {error}"
    return out

def hidden_svg(grid, color=VIOLET):
    values = [v for row in grid for v in row]
    lo, hi = min(values), max(values)
    parts = ['<rect x="80" y="72" width="250" height="250" rx="8" fill="#efeafd"/>']
    cell = 230 / 9
    for r, row in enumerate(grid):
        for c, v in enumerate(row):
            alpha = 0.1 + 0.85 * ((v - lo) / (hi - lo) if hi > lo else 0.5)
            parts.append(f'<rect x="{90 + c * cell:.1f}" y="{82 + (8 - r) * cell:.1f}" width="{cell - 2:.1f}" '
                         f'height="{cell - 2:.1f}" fill="{color}" fill-opacity="{alpha:.2f}" rx="2"/>')
    return "".join(parts)


def text(parts, x, y, value, size=13, color=INK, anchor="start", weight="normal"):
    parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" '
                 f'font-weight="{weight}">{escape(str(value))}</text>')


def lines(parts, x, y, block, size=12, color=INK, step=18):
    for i, line in enumerate(block):
        text(parts, x, y + i * step, line, size, color)
    return y + len(block) * step


def line_row(title, states, actions, az_steps, mz_steps, verdicts):
    panels = []
    start = [board_svg(states[-1], 9)]
    who = "Black" if states[-1].current_player() == 0 else "White"
    text(start, 20, 30, "The real position", 18, weight="bold")
    text(start, 20, 52, f"{who} to move", 13, MUTED)
    lines(start, 20, 350, ["AlphaZero starts from this board and",
                           "can copy it to try moves (OpenSpiel).",
                           "",
                           "Imagined line: " + " -> ".join(name(a) for a in actions)], 12)
    root = [hidden_svg(mz_steps[0]["hidden"])]
    text(root, 20, 30, "MuZero's starting point", 13, VIOLET, weight="bold")
    lines(root, 20, 350, ["s0 = h(observation): its ONE look at",
                          "the real game. Everything after this",
                          f"is imagined. f(s0) -> v = {mz_steps[0]['value']:+.3f}"], 12)
    panels.append(("".join(start), "".join(root)))
    mz_steps = mz_steps[1:]

    for k, action in enumerate(actions):
        az = az_steps[k] if k < len(az_steps) else None
        mz = mz_steps[k]
        top, bottom = [], []
        mover = "Black" if (states[-1].current_player() + k) % 2 == 0 else "White"
        # AlphaZero lane
        text(top, 20, 30, f"Step {k + 1}: {mover} {name(action)}", 18, weight="bold")
        text(top, 20, 52, "AlphaZero (rules)", 13, BLUE, weight="bold")
        if az is None:
            top.append('<rect x="80" y="72" width="250" height="250" rx="8" fill="#eef0f3"/>')
            text(top, 205, 200, "(line already ended)", 12, MUTED, "middle")
            lines(top, 20, 350, ["AlphaZero stopped earlier on this line."], 12, MUTED)
        elif az["kind"] in ("board", "terminal"):
            top.append(board_svg(az["state"], 9))
            if az["kind"] == "terminal":
                lines(top, 20, 350, ["OpenSpiel: the game is OVER.",
                                     f"Exact result {az['returns']} (Black, White).",
                                     f"Value used: {az['value']:+g} for the player to move.",
                                     "Nothing deeper is searched."], 12, ORANGE)
            else:
                lines(top, 20, 350, ["OpenSpiel made this exact board.",
                                     f"{az['legal']} legal replies listed by OpenSpiel.",
                                     f"Value network: v = {az['value']:+.3f}."], 12)
        else:
            top.append('<rect x="80" y="72" width="250" height="250" rx="8" fill="#fdecea"/>')
            text(top, 205, 190, "NOT SEARCHED", 18, RED, "middle", "bold")
            lines(top, 20, 350, textwrap.wrap(az["why"][0].upper() + az["why"][1:] + ".", 46), 12, RED)
        # MuZero lane
        text(bottom, 20, 30, "MuZero (learned model)", 13, VIOLET, weight="bold")
        bottom.append(hidden_svg(mz["hidden"]))
        verdict = verdicts[k]
        colour = INK if verdict == "legal" else RED
        lines(bottom, 20, 350, [f"s{k + 1} = g(s{k}, {name(action)})  (no board: hidden state)",
                                f"f(s{k + 1}) -> v = {mz['value']:+.3f}",
                                "No legal-move or game-over check here."], 12)
        lines(bottom, 20, 410, [f"Real Go says: {verdict}.", "(checked afterwards; MuZero can't)"], 12, colour)
        panels.append(("".join(top), "".join(bottom)))
    return {"title": title, "panels": panels}


def write_svg(path, header, rows, extra_blocks):
    width = PANEL * max(len(r["panels"]) for r in rows)
    wrapped = [p for line in header for p in (textwrap.wrap(line, width=min(150, (width - 40) // 9)) or [""])]
    top = len(wrapped) * 21 + 30
    body = []
    for row in rows:
        body.append(f'<text x="20" y="{top + 24}" font-size="20" font-weight="bold" fill="{INK}">'
                    f'{escape(row["title"][0])}</text>')
        body.append(f'<text x="20" y="{top + 48}" font-size="14" fill="{MUTED}">{escape(row["title"][1])}</text>')
        top += 60
        for i, (upper, lower) in enumerate(row["panels"]):
            body.append(f'<g transform="translate({i * PANEL},{top})">{upper}</g>')
            if lower:
                body.append(f'<g transform="translate({i * PANEL},{top + 470})">{lower}</g>')
        body.append(f'<path d="M20 {top + 465}H{width - 20}" stroke="#d0d5dd" stroke-dasharray="4 4"/>')
        top += 470 + 470 + 30
    for block in extra_blocks:
        body.append(f'<g transform="translate(0,{top})">{block["svg"]}</g>')
        top += block["height"]
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{top + 20}" '
           f'viewBox="0 0 {width} {top + 20}" font-family="monospace">',
           '<rect width="100%" height="100%" fill="#f5f7fa"/>']
    for i, line in enumerate(wrapped):
        weight = "bold" if i == 0 or line.isupper() else "normal"
        svg.append(f'<text x="20" y="{26 + i * 21}" font-size="{18 if i == 0 else 14}" '
                   f'font-weight="{weight}">{escape(line)}</text>')
    Path(path).write_text("".join(svg + body) + "</svg>", encoding="utf-8")


def counts_block(result, width):
    parts = []
    text(parts, 20, 30, "3. FULL SEARCHES ON THE SAME POSITION, EVERY CALL COUNTED", 18, weight="bold")
    text(parts, 20, 54, f"{result['label']} ({result['to_play']} to move). Same PUCT search code; only the "
                        "source of imagined positions differs.", 13, MUTED)
    rows = [("", "next position", "legal moves", "game over / result", "network calls", "inside the tree")]
    for key, label in (("alphazero", "AlphaZero"), ("muzero", "MuZero")):
        c, f = result[key]["calls"], result[key].get("facts", {})
        net = sum(v for k, v in c.items() if k.startswith("network"))
        if key == "alphazero":
            tree = "all moves legal" + ("; game end scored exactly" if f.get("game over (exact result used)") else "")
        else:
            tree = (f"{f.get('illegal in real Go', 0)} illegal, {f.get('after the real game was over', 0)} "
                    f"after the end, of {f.get('moves imagined', 0)} imagined")
        rows.append((label, f"{c.get('rules: next position', 0):,}", f"{c.get('rules: legal moves', 0):,}",
                     f"{c.get('rules: game over?', 0) + c.get('rules: final result', 0):,}", f"{net:,}", tree))
    xs = [20, 190, 380, 560, 780, 960]
    for r, row in enumerate(rows):
        y = 92 + r * 30
        if r == 2:
            parts.append(f'<rect x="10" y="{y - 20}" width="{width - 20}" height="30" fill="#eef0f3"/>')
        for x, cell in zip(xs, row):
            colour = BLUE if cell == "AlphaZero" else VIOLET if cell == "MuZero" else MUTED if r == 0 else INK
            text(parts, x, y, cell, 13, colour, weight="bold" if r == 0 or x == 20 else "normal")
    text(parts, 20, 200, "AlphaZero pays one exact OpenSpiel call per imagined move. MuZero pays one network call "
                         "instead, and never asks the rules after the root.", 13)
    return {"svg": "".join(parts), "height": 230}


def why_block(world, width):
    parts = []
    text(parts, 20, 30, "4. WHY MOVE FROM ALPHAZERO TO MUZERO", 18, weight="bold")
    text(parts, 20, 56, "Test: the same position handed over as a 'real world'. You can look at it and act, but "
                        "you can't copy it to try moves in private.", 13, MUTED)
    text(parts, 20, 86, f"AlphaZero: {world['alphazero']}", 14, RED if "fails" in world["alphazero"] else INK)
    text(parts, 20, 110, f"MuZero:    {world['muzero']}", 14, TEAL if "fails" not in world["muzero"] else RED)
    left = ["WHAT ALPHAZERO NEEDS",
            "A perfect simulator you can copy and rewind,",
            "thousands of times per move. Go, chess and",
            "shogi have one: the rules. Most problems don't:",
            "Atari without emulator access, robots,",
            "factories, any real-world system."]
    middle = ["WHAT MUZERO CHANGES",
              "It learns its own model: h, g and f. It predicts",
              "only what the search needs (move, value,",
              "reward), never the whole board. The same",
              "search then runs inside that model, so it needs",
              "nothing but observations and the moves now."]
    right = ["WHAT IT COSTS, AND WHAT THE PAPER FOUND",
             "The model can be wrong (parts 1 and 2), and must",
             "be trained by unrolling K=5 real moves. In Go",
             "MuZero still matched AlphaZero, and slightly",
             "beat it with less computation per node; in Atari",
             "it set a new state of the art."]
    for x, block in zip((20, width / 3 + 10, 2 * width / 3), (left, middle, right)):
        text(parts, x, 150, block[0], 13, INK, weight="bold")
        lines(parts, x, 172, block[1:], 12.5, INK, 19)
    text(parts, 20, 300, "If you KNOW the rules, AlphaZero's answers are exact, so use them. MuZero is the step "
                         "that makes the same planning work when you DON'T.", 14, weight="bold")
    return {"svg": "".join(parts), "height": 330}


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--simulations", type=int, default=128)
    parser.add_argument("--muzero-checkpoint")
    parser.add_argument("--alphazero-checkpoint")
    parser.add_argument("--blocks", type=int, default=2, help="fresh network size if no checkpoint")
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--komi", type=float, default=DEFAULT_KOMI)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="alphazero_vs_muzero.svg")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    az_net = (load_alphazero(args.alphazero_checkpoint, "cpu")[0] if args.alphazero_checkpoint
              else build_network(args.blocks, args.channels, "cpu"))
    mz_nets = (load_muzero(args.muzero_checkpoint, "cpu") if args.muzero_checkpoint
               else build_muzero(args.blocks, args.channels, "cpu"))
    weights = (f"AlphaZero {Path(args.alphazero_checkpoint).name if args.alphazero_checkpoint else 'untrained'}, "
               f"MuZero {Path(args.muzero_checkpoint).name if args.muzero_checkpoint else 'untrained'}")
    game = load_go_game(args.komi)
    label, moves = POSITIONS[1]                     # White has just passed; a Black pass ends the game
    states = position_from(moves, game)

    print(__doc__.split("The script")[0])
    rows = []
    demos = [
        (("1. AN IMAGINED LINE THROUGH THE END OF THE GAME",
          "White has passed. If Black passes too, the game is over. Then White plays e3."),
         [81, act("e3")]),
        (("2. AN IMAGINED LINE WITH AN IMPOSSIBLE MOVE",
          "Black plays e3, then White plays e3 as well: a point that is already occupied."),
         [act("e3"), act("e3")]),
    ]
    for title, actions in demos:
        az = alphazero_line(az_net, states, actions)
        mz = muzero_line(mz_nets, states, actions)
        verdicts = reality(states, actions)
        rows.append(line_row(title, states, actions, az, mz, verdicts))
        print(title[0])
        for k, a in enumerate(actions):
            a_step = az[k] if k < len(az) else {"kind": "stopped"}
            a_text = {"board": f"exact board, v = {a_step.get('value', 0):+.3f}",
                      "terminal": f"GAME OVER, exact result {a_step.get('returns')}",
                      "never": "never searched: illegal", "stopped": "line already ended"}[a_step["kind"]]
            print(f"  {name(a):5s} AlphaZero: {a_text:42s} | MuZero: g -> hidden state, v = "
                  f"{mz[k + 1]['value']:+.3f}  (real Go: {verdicts[k]})")
        print()

    result = compare(label, moves, game, az_net, mz_nets, args.simulations, "cpu", args.seed)
    print("3. FULL SEARCHES ON THE SAME POSITION")
    for key in ("alphazero", "muzero"):
        print(f"  {key:9s} calls: {dict(sorted(result[key]['calls'].items()))}")
        print(f"  {'':9s} tree:  {result[key].get('facts')}")
    world = real_world_test(az_net, mz_nets, states, args.simulations, args.seed)
    print("\n4. A WORLD WITHOUT A SIMULATOR")
    print(f"  AlphaZero: {world['alphazero']}")
    print(f"  MuZero:    {world['muzero']}")
    print("\nIf you know the rules, AlphaZero's answers are exact. MuZero is what makes the same "
          "planning work when you don't.")

    width = PANEL * 3
    header = [f"AlphaZero vs MuZero | 9 x 9 Go, komi {args.komi:g} | {args.simulations} simulations in part 3 | "
              f"networks: {weights}", "",
              "WHAT IS THE SAME",
              "Both use a policy/value network, the same PUCT search (train.select_child), and self-play training "
              "on pi (search visits) and z (final result).", "",
              "WHAT IS DIFFERENT: HOW THE SEARCH IMAGINES THE FUTURE",
              "AlphaZero copies the real game and asks the rules (OpenSpiel) for every imagined position, every "
              "legal-move list and every game end. Exact, but it needs a simulator.",
              "MuZero looks at the real game once, s0 = h(observation), then imagines with its own learned model: "
              "s' = g(s, move), (p, v) = f(s). It needs no simulator, but it can be wrong.", "",
              "HOW TO READ THIS IMAGE",
              "Parts 1 and 2: each column is one step of an imagined line. Top lane: AlphaZero's real board from "
              "OpenSpiel. Bottom lane: MuZero's hidden state",
              "(a 9 x 9 average over its channels: not a board, just numbers g found useful). "
              "'Real Go says' is checked afterwards by us; MuZero itself never can.",
              "Part 3 counts every call in full searches. Part 4 shows why the field moved on."]
    if "untrained" in weights:
        header += ["", "Networks are untrained here: values are near 0. Pass --muzero-checkpoint to see how much "
                       "of the rules your trained MuZero has learned."]
    write_svg(args.output, header, rows, [counts_block(result, width), why_block(world, width)])
    print(f"\nSaved {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
