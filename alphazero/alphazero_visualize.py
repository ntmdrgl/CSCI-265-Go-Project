import argparse
from html import escape
from pathlib import Path
import random
import textwrap

import torch

from alphazero.search import AlphaZeroNode, alphazero_search, puct_score
from mcts_visualize import board_svg
from muzero.game import DEFAULT_KOMI, load_go_game
from train_alphazero import build_network, load_alphazero

BOARD_SIZE = 9
TEAL, ORANGE, GRAY, INK, MUTED, BLUE = "#007d79", "#d97706", "#98a2b3", "#243247", "#667085", "#2f6fd6"


def mover_view(node):
    """Node values are stored for the player to move there; show them, like
    mcts_visualize.py, for the player who made the move into the node."""
    return -node.value_sum, -node.value()


def visualize(network, iterations=4, seed=0, output="alphazero_visualize.svg", moves=1,
              simulations=800, komi=DEFAULT_KOMI, weights="untrained"):
    if simulations < 1 or iterations < 1:
        raise ValueError("simulations and iterations must be positive")
    shown = min(iterations, simulations)
    game = load_go_game(komi)
    states = [game.new_initial_state()]
    rows = []
    rng = random.Random(seed)
    panel_width = max(440, (shown + 1) * 100)
    selection_scores = {}

    def record_selection(parent, action, child):
        if final_stats.get("iterations", 0) >= shown:
            return
        selection_scores.update((id(c), puct_score(parent, c)) for c in parent.children.values())

    def score(parent, child):
        return selection_scores.get(id(child), puct_score(parent, child))

    def initialization(root, value, priors_before):
        state = states[-1]
        parts = [board_svg(state, BOARD_SIZE)]

        def text(y, value, size=13, x=20, anchor="start", color=INK):
            parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                         f'text-anchor="{anchor}">{escape(str(value))}</text>')

        who = "Black" if state.current_player() == 0 else "White"
        text(30, f"Move {move + 1} / Initialization", 22)
        text(55, "Before iteration 1: the network evaluates the root")
        text(355, f"Value network: v = {value:+.3f} for {who} (to move)", color=BLUE)
        top = sorted(priors_before, key=priors_before.get, reverse=True)[:3]
        text(375, "Policy network, top priors: " + ", ".join(
            f"{state.action_to_string(state.current_player(), a).split()[-1]} {priors_before[a]:.3f}"
            for a in top), color=BLUE)
        text(395, f"Rules: {len(root.children)} legal moves (OpenSpiel)", color=MUTED)
        x = panel_width / 2
        for cx in (x - 105, x + 105):
            parts.append(f'<path d="M{x} 450L{cx} 585" stroke="#c5cbd3"/>')
        parts.append(f'<circle cx="{x}" cy="450" r="32" fill="white" stroke="{GRAY}" stroke-width="2"/>')
        text(407, "Root", 11, x, "middle")
        for offset, label in zip((-17, -5, 7, 19), (f"N {root.visit_count}", f"W {root.value_sum:+.2f}",
                                                     f"Q {root.value():+.2f}", "PUCT n/a")):
            text(450 + offset, label, 8, x, "middle")
        before_nodes = [AlphaZeroNode(prior=p) for p in priors_before.values()]
        before = [puct_score(root, n) for n in before_nodes]
        priors = [c.prior for c in root.children.values()]
        after = [puct_score(root, c) for c in root.children.values()]
        groups = ((x - 105, "Network priors", list(priors_before.values()), before, GRAY),
                  (x + 105, "After noise", priors, after, ORANGE))
        for cx, label, preferences, values, color in groups:
            parts.append(f'<circle cx="{cx}" cy="585" r="48" fill="white" stroke="{color}" '
                         'stroke-width="2" stroke-dasharray="3 3"/>')
            text(524, label, 11, cx, "middle")
            for offset, value in zip((-29, -15, -2, 12, 25),
                                     (f"+{len(root.children)}", "prior",
                                      f"{min(preferences):.3f}..{max(preferences):.3f}",
                                      "PUCT", f"{min(values):.3f}..{max(values):.3f}")):
                text(585 + offset, value, 9, cx, "middle")
        panels.append("".join(parts))
        heights.append(660)

    def snapshot(iteration, root, path, value, terminal):
        final_stats.update(root=root, iterations=iteration)
        if iteration > shown:
            return
        parts = []

        def text(x, y, value, size=13, color=INK, anchor="start"):
            parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                         f'text-anchor="{anchor}">{escape(str(value))}</text>')

        leaf = path[-1]
        text(20, 30, f"Move {move + 1} / Iteration {iteration}", 22)
        text(20, 55, "1. Select a leaf; 2. Expand legal moves with network priors")
        parts.append(board_svg(leaf.state, BOARD_SIZE))       # a REAL board, made by the rules

        labels = []
        for parent, child in zip(path, path[1:]):
            action = next(a for a, c in parent.children.items() if c is child)
            labels.append(parent.state.action_to_string(parent.state.current_player(), action))
        text(20, 350, "Selected path (each board made by OpenSpiel):")
        for line, label in enumerate(labels):
            text(35, 372 + line * 19, label)
        y = 385 + len(labels) * 19
        to_move = "Black" if leaf.state.current_player() == 0 else "White"
        if terminal:
            text(20, y, f"3. Game over: OpenSpiel result {value:+g} for the player to move", color=ORANGE)
        else:
            text(20, y, f"3. Value network: v = {value:+.3f} for {to_move} (no rollout)", color=BLUE)
            text(35, y + 19, f"   rules: {len(leaf.children)} legal replies get network priors", 11, MUTED)
            y += 19
        text(20, y + 24, "4. Back up v along the selected path, flipping sign each ply")
        y += 55
        text(20, y, "Tree after this iteration", 15)
        y += 16

        nodes, edges = [], []
        leaf_count = 0
        tree_top = y + 45

        def tree(node, depth=0, label="Root", puct="n/a"):
            nonlocal leaf_count
            children = []
            for action, child in node.children.items():
                if child.visit_count:
                    name = node.state.action_to_string(node.state.current_player(), action)
                    children.append(tree(child, depth + 1, name, f"{score(node, child):.3f}"))
            unvisited = [c for c in node.children.values() if c.visit_count == 0]
            if unvisited:
                scores = [score(node, c) for c in unvisited]
                priors = [c.prior for c in unvisited]
                group = (leaf_count, depth + 1, None, str(len(unvisited)), node is path[-1],
                         f"{min(scores):.3f}..{max(scores):.3f}", f"{min(priors):.3f}..{max(priors):.3f}")
                leaf_count += 1
                nodes.append(group)
                children.append(group)
            x = (children[0][0] + children[-1][0]) / 2 if children else leaf_count
            if not children:
                leaf_count += 1
            item = (x, depth, node, label, False, puct, None)
            nodes.append(item)
            edges.extend((item, child) for child in children)
            return item

        tree(root)

        def xy(item):
            return (50 + item[0] * (panel_width - 100) / max(1, leaf_count - 1), tree_top + item[1] * 125)

        selected = {id(n) for n in path}
        for parent, child in edges:
            x1, y1 = xy(parent)
            x2, y2 = xy(child)
            on_path = child[2] is not None and id(child[2]) in selected
            parts.append(f'<path d="M{x1} {y1}L{x2} {y2}" stroke="{TEAL if on_path else "#c5cbd3"}" '
                         f'stroke-width="{3 if on_path else 1}"/>')
        for item in nodes:
            x, cy = xy(item)
            _, _, node, label, new_children, puct, prior_range = item
            on_path = node is not None and id(node) in selected
            new = node is path[-1] and node.visit_count == 1
            color = ORANGE if new or new_children else TEAL if on_path else GRAY
            dash = ' stroke-dasharray="3 3"' if node is None else ""
            parts.append(f'<circle cx="{x}" cy="{cy}" r="34" fill="white" stroke="{color}" '
                         f'stroke-width="2"{dash}/>')
            if node is None:
                text(x, cy - 16, f"+{label}", size=12, anchor="middle")
                text(x, cy - 3, f"P {prior_range}", size=7, anchor="middle")
                text(x, cy + 9, "PUCT", size=8, anchor="middle")
                text(x, cy + 19, puct, size=7, anchor="middle")
                text(x, cy + 51, "new replies" if new_children else "unvisited", size=10, color=color,
                     anchor="middle")
            else:
                if node is root:
                    w, q = node.value_sum, node.value()
                else:
                    w, q = mover_view(node)
                text(x, cy - 45, label, size=11, color=color, anchor="middle")
                for offset, value in zip((-20, -9, 2, 13, 24),
                                         (f"N {node.visit_count}", f"W {w:+.2f}", f"Q {q:+.2f}",
                                          "P n/a" if node is root else f"P {node.prior:.3f}", f"PUCT {puct}")):
                    text(x, cy + offset, value, size=8, anchor="middle")
                if new:
                    text(x, cy + 51, "GAME OVER" if terminal else "NEW", size=10, color=color, anchor="middle")
        y = tree_top + max(item[1] for item in nodes) * 125 + 65
        selection_scores.clear()
        panels.append("".join(parts))
        heights.append(y + 20)

    for move in range(moves):
        state = states[-1]
        if state.is_terminal():
            break
        panels, heights = [], []
        final_stats = {}
        temperature = 1.0 if len(states) - 1 < 30 else 0.0
        action, policy, root = alphazero_search(
            network, states, simulations, "cpu", rng, explore=True, return_root=True,
            on_initialization=initialization, on_selection=record_selection, on_iteration=snapshot)
        player = state.current_player()
        chosen = state.action_to_string(player, action)
        nxt = state.clone()
        nxt.apply_action(action)
        states.append(nxt)
        caption = f"Selected: {chosen} | {final_stats['iterations']} iterations"
        parts = [f'<text x="20" y="30" font-size="22">Move {move + 1}: played</text>'
                 f'<text x="20" y="55" font-size="14">{escape(caption)}</text>' + board_svg(nxt, BOARD_SIZE)]

        def result_text(y, value, size=13, color=INK):
            parts.append(f'<text x="20" y="{y}" font-size="{size}" fill="{color}">{escape(str(value))}</text>')

        result_text(355, f"Final move probabilities (T={temperature:g})", 15)
        result_text(379, "P(move) = visits / total visits" if temperature else "P(most visited) = 100%")
        y = 405
        visited = sorted(((a, c) for a, c in root.children.items() if c.visit_count),
                         key=lambda ac: -ac[1].visit_count)
        for candidate, child in visited[:24]:
            probability = float(policy[candidate])
            label = state.action_to_string(player, candidate)
            is_chosen = candidate == action
            color = ORANGE if is_chosen else TEAL
            result_text(y, f"{label}: N={child.visit_count}, P={child.prior:.3f}, {probability:.1%}"
                        f"{' *' if is_chosen else ''}", color=color)
            parts.append(f'<rect x="330" y="{y - 11}" width="{100 * probability}" height="12" '
                         f'fill="{color}" rx="2"/>')
            y += 22
        if len(visited) > 24:
            result_text(y, f"... {len(visited) - 24} more visited moves", color=MUTED)
            y += 22
        result_text(y, "All unvisited moves: 0%", color=MUTED)
        result_text(y + 22, f"Root value: {root.value():+.3f} (network + search)")
        result_text(y + 44, "* Selected action", color=ORANGE)
        if nxt.is_terminal():
            y += 24
            result_text(y + 44, f"Game over: {nxt.returns()}")
        panels.append("".join(parts))
        rows.append((panels, max(heights + [y + 72])))

    width = panel_width * (shown + 2)
    title = (f"AlphaZero | {BOARD_SIZE} x {BOARD_SIZE} Go, komi {komi:g} | {len(rows)} played moves | "
             f"{simulations} simulations per move; first {shown} shown | network: {weights}")
    header = [title, "",
              "How to read this image (same layout as mcts_visualize.svg)",
              "Read each row from left to right: the network's first look at the position, practice searches, "
              "then the move actually played.",
              "Search boards are real future positions: OpenSpiel applies every move, removes captured stones "
              "and lists the legal replies.",
              "Teal marks the selected path. Orange marks a newly explored move or new replies; a board ring marks "
              "the last move.",
              "Dashed circles group moves that have not been tried. Their labels show the range of priors and "
              "PUCT scores.", "",
              "What changed from mcts_visualize.svg (pure MCTS)",
              "Priors: uniform there; here the POLICY NETWORK gives each legal move its own starting preference P.",
              "Leaf value: a random rollout to the end of the game there; here the VALUE NETWORK judges the leaf "
              "in one call.",
              "Rules: unchanged. OpenSpiel still makes every board, decides what is legal, and scores a real "
              "game end.",
              "That is all AlphaZero is: pure MCTS with the rollout and the uniform prior replaced by one trained "
              "network.", "",
              "What the numbers mean",
              "N = visits. W = total value, Q = W / N, both counted for the player who made the move "
              "(the root: for the player to move).",
              "Values are network estimates in [-1, +1], or the exact OpenSpiel result when a searched line "
              "really ends the game.",
              "P = prior from the policy network (after root noise for the root's moves). PUCT scores are "
              "shown before results are added.", "",
              "PUCT formula (train.select_child, reused unchanged)",
              "PUCT = V + exploration; V = (1 - Q_child) / 2 for tried moves, otherwise 0.5.",
              "exploration = [ln((Np + 19653) / 19652) + 1.25] * sqrt(Np) / (Nc + 1) * prior",
              "Np = parent visits; Nc = child visits. Higher-prior, less-visited moves are tried first.",
              "Root noise: prior = 0.75 * network prior + 0.25 * Dirichlet(0.13), added once per played move."]
    if weights == "untrained":
        header += ["", "Note: this image uses an UNTRAINED network, so priors are nearly uniform and values "
                   "near 0. Train with train_alphazero.py and pass --checkpoint to see a trained network's "
                   "preferences."]
    header = [part for line in header
              for part in (textwrap.wrap(line, width=min(120, max(30, (width - 40) // 9))) or [""])]
    top = len(header) * 21 + 25
    height = sum(h for _, h in rows) + top
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}" font-family="monospace">',
           '<rect width="100%" height="100%" fill="#f5f7fa"/>']
    for i, line in enumerate(header):
        svg.append(f'<text x="20" y="{24 + i * 21}" font-size="14">{escape(line)}</text>')
    for panels, row_height in rows:
        for i, panel in enumerate(panels):
            svg.append(f'<g transform="translate({i * panel_width},{top})">{panel}</g>')
        top += row_height
    Path(output).write_text("".join(svg) + "</svg>", encoding="utf-8")
    print(f"Saved {Path(output).resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--iteration", "--iterations", dest="iterations", type=int, default=4,
                        help="show the first N search iterations per played move")
    parser.add_argument("--simulations", type=int, default=800,
                        help="total search simulations per played move (default: 800)")
    parser.add_argument("--moves", type=int, default=1, help="number of actual moves to play")
    parser.add_argument("--checkpoint", help="an AlphaZero checkpoint from train_alphazero.py")
    parser.add_argument("--blocks", type=int, default=2, help="fresh network size if no checkpoint")
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--komi", type=float, default=DEFAULT_KOMI)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="alphazero_visualize.svg")
    args = parser.parse_args()
    if not 1 <= args.iterations <= 12:
        parser.error("iterations must be 1..12")
    if args.moves < 1 or args.simulations < 1:
        parser.error("moves and simulations must be positive")
    torch.manual_seed(args.seed)
    if args.checkpoint:
        net, weights = load_alphazero(args.checkpoint, "cpu")[0], Path(args.checkpoint).name
    else:
        net, weights = build_network(args.blocks, args.channels, "cpu"), "untrained"
    visualize(net, args.iterations, args.seed, args.output, args.moves, args.simulations, args.komi, weights)
