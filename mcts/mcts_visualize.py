"""Run mcts.py and save search iterations and played moves as a single SVG image.

python -m mcts.mcts_visualize --moves 3 --simulations 800 --iteration 4
Requires only open_spiel; SVG images open in any browser.
"""

import argparse
from html import escape
import math
from pathlib import Path
import random
import sys
import textwrap

# Support both direct script execution and python -m from the project root.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pyspiel
from mcts.mcts import Node, mcts, ucb_score

DEFAULT_OUTPUT = Path(__file__).with_suffix(".svg")


def puct_histogram(scores, labels, selected, width, title):
    """Show all sibling scores at selection time, with one highlighted choice."""
    height, left, top, bottom = 265, 55, 70, 205
    plot_width = width - left - 25
    upper = max(scores.values(), default=1) * 1.1 or 1
    parts = []

    def text(x, y, value, size=11, attrs=""):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" {attrs}>{escape(str(value))}</text>')

    text(20, 23, title, 14)
    chosen = f"{labels[selected]} ({scores[selected]:.3f})" if selected in scores else "none"
    text(20, 44, f"Orange = selected: {chosen}")
    for step in range(4):
        value = upper * step / 3
        y = bottom - value / upper * (bottom - top)
        parts.append(f'<path d="M{left} {y}h{plot_width}" stroke="#d0d5dd"/>')
        text(left - 7, y + 4, f"{value:.2f}", 10, 'text-anchor="end"')
    ordered = sorted(scores, key=lambda a: (-scores[a], a))
    slot = plot_width / max(1, len(ordered))
    for i, action in enumerate(ordered):
        value = scores[action]
        x = left + i * slot
        y = bottom - value / upper * (bottom - top)
        color = "#d97706" if action == selected else "#98a2b3"
        parts.append(f'<rect x="{x + slot * .1}" y="{y}" width="{slot * .8}" '
                     f'height="{bottom - y}" fill="{color}" data-action="{action}" '
                     f'data-score="{value}" data-selected="{str(action == selected).lower()}">'
                     f'<title>{escape(labels[action])}: PUCT {value:.6f}</title></rect>')
        # Label only the selected move; other candidates retain hover details.
        if action == selected:
            tx = x + slot / 2
            text(tx, bottom + 8, labels[action], 8,
                 f'fill="{color}" transform="rotate(90 {tx} {bottom + 8})"')
    text(20, height - 8, "PUCT score | highest to lowest | hover for move and score", 10)
    return "".join(parts), height


def policy_histograms(before, noisy, after, labels, width, selected):
    """Compare policies on identical axes; zero probabilities have no bar."""
    positive = [float(p) for policy in (before, noisy, after) for p in policy.values() if p > 0]
    maximum = max(positive, default=1.0)
    logarithmic = bool(positive) and maximum / min(positive) > 100
    upper = min(1.0, 10 ** math.ceil(math.log10(maximum)))
    lower = 10 ** (math.floor(math.log10(min(positive))) - 1) if logarithmic else 0
    chart_height, plot_height = 340, 190
    parts = []

    def text(x, y, value, size=11, **attributes):
        attrs = " ".join(f'{k.replace("_", "-")}="{escape(str(v), quote=True)}"'
                         for k, v in attributes.items())
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" {attrs}>{escape(str(value))}</text>')

    for index, (title, policy) in enumerate((("Prediction network policy (before noise)", before),
                                           ("Policy after root noise", noisy),
                                           ("After MCTS: visits / total visits", after))):
        offset = index * width / 3
        left, top = offset + 75, 75
        plot_width = width / 3 - 100
        baseline = top + plot_height

        def y(probability):
            if logarithmic:
                fraction = (math.log10(probability) - math.log10(lower)) / (math.log10(upper) - math.log10(lower))
            else:
                fraction = probability / upper
            return baseline - fraction * plot_height

        text(offset + 20, 26, title, 12)
        text(offset + 20, 47, "Probability (log scale; zero = no bar)" if logarithmic else
             "Probability (linear scale)")
        if logarithmic:
            ticks = [10 ** exponent for exponent in range(round(math.log10(lower)), round(math.log10(upper)) + 1)]
        else:
            ticks = [upper * step / 4 for step in range(5)]
        for tick in ticks:
            ty = y(tick)
            parts.append(f'<path d="M{left} {ty}h{plot_width}" stroke="#d0d5dd"/>')
            text(left - 8, ty + 4, f"{tick * 100:.4g}%", 10, text_anchor="end")
        slot = plot_width / len(labels)
        for i, (action, label) in enumerate(labels.items()):
            probability = float(policy.get(action, 0))
            x = left + i * slot
            color = "#d97706" if action == selected else "#007d79" if index else "#2563eb"
            if probability > 0:
                ty = y(probability)
                parts.append(f'<rect x="{x + slot * .1}" y="{ty}" width="{slot * .8}" '
                             f'height="{baseline - ty}" fill="{color}" data-action="{action}" '
                             f'data-probability="{probability}"><title>'
                             f'{escape(label)}: {probability:.6%}</title></rect>')
            tx = x + slot / 2
            text(tx, baseline + 8, label, 8, fill=color,
                 transform=f"rotate(90 {tx} {baseline + 8})")
        parts.append(f'<path d="M{left} {top}V{baseline}h{plot_width}" stroke="#344054" fill="none"/>')
        text(offset + 20, chart_height - 12, "Action; orange = played move", 10)
    return "".join(parts), chart_height


def board_svg(position, board_size):
    parts = []

    def text(x, y, value, size=13, anchor="start"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" '
                     f'text-anchor="{anchor}">{escape(str(value))}</text>')

    # Observation planes are Black, White, empty, and side to play.
    cells = list(position.observation_tensor(0))
    count = board_size * board_size
    spacing = 210 / (board_size - 1)
    parts.append('<rect x="80" y="72" width="250" height="250" '
                 'rx="8" fill="#e7c995"/>')
    for row in range(board_size):
        v = 100 + row * spacing
        parts.append(f'<path d="M100 {v}H310 M{v} 100V310" '
                     'stroke="#846b45" fill="none"/>')
        text(v, 87, "ABCDEFGHJKLMNOPQRST"[row], size=11, anchor="middle")
        text(67, v + 4, board_size - row, size=11, anchor="middle")
    for index in range(count):
        if cells[index] or cells[count + index]:
            color = "#17212e" if cells[index] else "#ffffff"
            x = 100 + (index % board_size) * spacing
            # OpenSpiel indexes from A1 at the bottom left.
            y = 310 - (index // board_size) * spacing
            parts.append(f'<circle cx="{x}" cy="{y}" r="{spacing * .38}" '
                         f'fill="{color}" stroke="#344054"/>')
    if position.history() and position.history()[-1] < count:
        last = position.history()[-1]
        x = 100 + (last % board_size) * spacing
        y = 310 - (last // board_size) * spacing
        parts.append(f'<circle cx="{x}" cy="{y}" r="{spacing * .14}" '
                     'fill="none" stroke="#d97706" stroke-width="2"/>')
    return "".join(parts)


def visualize(board_size=5, iterations=4, seed=0, output=DEFAULT_OUTPUT, moves=1,
              simulations=800, *, search_runner=None, game=None, neural=False,
              description="", score_fn=ucb_score, initial_state=None, rng=None):
    if simulations < 1 or iterations < 1:
        raise ValueError("simulations and iterations must be positive")
    shown = min(iterations, simulations)
    state = (initial_state.clone() if initial_state is not None else
             (game or pyspiel.load_game("go", {"board_size": board_size})).new_initial_state())
    rows = []
    rng = rng if rng is not None else random.Random(seed)
    panel_width = max(440, (shown + 1) * 100)

    selection_scores = {}
    selection_steps = []

    def record_selection(parent, action, child):
        if final_stats.get("iterations", 0) >= shown:
            return
        selection_scores.update((id(c), score_fn(parent, c))
                                for c in parent.children.values())
        if not selection_steps:
            # The first decision compares the real root's legal moves.
            selection_steps.append((
                {a: score_fn(parent, c) for a, c in parent.children.items()},
                {a: state.action_to_string(state.current_player(), a)
                 for a in parent.children}, action))

    def score(parent, child):
        return selection_scores.get(id(child), score_fn(parent, child))

    def initialization(root, returns):
        if neural:
            final_stats['before_policy'] = dict(returns['priors'])
            final_stats['noisy_policy'] = {a: child.prior for a, child in root.children.items()}
        parts = [board_svg(state, board_size)]

        def text(y, value, size=13, x=20, anchor="start"):
            parts.append(f'<text x="{x}" y="{y}" font-size="{size}" '
                         f'text-anchor="{anchor}">'
                         f'{escape(str(value))}</text>')

        text(30, f"Move {move + 1} / Initialization", 22)
        text(55, "Before iteration 1: evaluate the root")
        text(355, f"Network root value: {returns['value']:+.3f}" if neural else
             f"Random rollout: Black {returns[0]:+g}, White {returns[1]:+g}")
        x = panel_width / 2
        for cx in (x - 105, x + 105):
            parts.append(f'<path d="M{x} 430L{cx} 565" stroke="#c5cbd3"/>')
        parts.append(f'<circle cx="{x}" cy="430" r="32" fill="white" '
                     'stroke="#98a2b3" stroke-width="2"/>')
        text(387, "Root", 11, x, "middle")
        for offset, label in zip((-17, -5, 7, 19),
                                 (f"N {root.visit_count}", f"W {root.value_sum:+g}",
                                  f"Q {root.value():+.1f}", "PUCT n/a")):
            text(430 + offset, label, 8, x, "middle")
        prior = 1 / len(root.children)
        before = score_fn(root, Node(0, prior=prior))
        priors = [child.prior for child in root.children.values()]
        scores = [score_fn(root, child) for child in root.children.values()]
        before_priors = list(returns['priors'].values()) if neural else [prior]
        before_scores = [score_fn(root, Node(0, prior=p)) for p in before_priors] if neural else [before]
        groups = ((x - 105, "Before noise", before_priors, before_scores, "#98a2b3"),
                  (x + 105, "After noise", priors, scores, "#d97706"))
        for cx, label, preferences, values, color in groups:
            parts.append(f'<rect x="{cx - 48}" y="517" width="96" height="96" fill="white" '
                         f'stroke="{color}" stroke-width="2" stroke-dasharray="3 3"/>')
            text(504, label, 11, cx, "middle")
            for offset, value in zip((-29, -15, -2, 12, 25),
                                     (f"+{len(root.children)}", "prior",
                                      f"{min(preferences):.3f}..{max(preferences):.3f}",
                                      "PUCT", f"{min(values):.3f}..{max(values):.3f}")):
                text(565 + offset, value, 9, cx, "middle")
        panels.append("".join(parts))
        heights.append(640)

    def snapshot(iteration, root, position, path, returns):
        final_stats.update(root=root, iterations=iteration)
        if iteration > shown:
            return
        parts = []

        def text(x, y, value, size=13, color="#243247", anchor="start"):
            parts.append(f'<text x="{x}" y="{y}" font-size="{size}" '
                         f'fill="{color}" text-anchor="{anchor}">{escape(str(value))}</text>')

        text(20, 30, f"Move {move + 1} / Iteration {iteration}", 22)
        text(20, 55, "1. Select; 2. Dynamics + prediction" if neural else
             "1. Select a leaf; 2. Expand its legal moves")
        parts.append(board_svg(position, board_size))
        if neural:
            text(20, 337, "Legal path prefix (not a decoded hidden state)", size=11)

        labels = []
        replay = state.clone()
        for depth, (parent, child) in enumerate(zip(path, path[1:])):
            action = next(a for a, c in parent.children.items() if c is child)
            player = (state.current_player() + depth) % 2
            labels.append(replay.action_to_string(player, action))
            if not neural:
                replay.apply_action(action)
        text(20, 350, "Selected path:")
        for line, label in enumerate(labels):
            text(35, 372 + line * 19, label)
        y = 385 + len(labels) * 19
        if neural:
            text(20, y, f"3. Network leaf value: {returns['value']:+.3f} (leaf player)")
            if returns['invalid']:
                text(20, y + 24, "Path includes an illegal/terminal continuation", size=11, color="#d97706")
                y += 24
        else:
            text(20, y, f"3. Random rollout: Black {returns[0]:+g}, White {returns[1]:+g}")
        text(20, y + 24, "4. Back up results along the selected path")
        y += 55
        text(20, y, "Tree after this iteration", 15)
        y += 16

        # Lay out the visible tree by assigning equal space to each leaf.
        nodes, edges = [], []
        leaf = 0
        tree_top = y + 45

        def tree(node, board, depth=0, label="Root", puct="n/a"):
            nonlocal leaf
            children = []
            for action, child in node.children.items():
                if child.visit_count:
                    next_board = board.clone()
                    if not neural:
                        next_board.apply_action(action)
                    name = board.action_to_string((state.current_player() + depth) % 2, action)
                    children.append(tree(child, next_board, depth + 1, name, f"{score(node, child):.3f}"))
            unvisited = sum(c.visit_count == 0 for c in node.children.values())
            if unvisited:
                scores = [score(node, c) for c in node.children.values() if not c.visit_count]
                group = (leaf, depth + 1, None, str(unvisited), node is path[-1],
                         f"{min(scores):.3f}..{max(scores):.3f}")
                leaf += 1
                nodes.append(group)
                children.append(group)
            x = (children[0][0] + children[-1][0]) / 2 if children else leaf
            if not children:
                leaf += 1
            item = (x, depth, node, label, False, puct)
            nodes.append(item)
            edges.extend((item, child) for child in children)
            return item

        tree(root, state)

        def xy(item):
            return (50 + item[0] * (panel_width - 100) / max(1, leaf - 1),
                    tree_top + item[1] * 125)

        selected_ids = {id(node) for node in path}
        for parent, child in edges:
            x1, y1 = xy(parent)
            x2, y2 = xy(child)
            selected = child[2] is not None and id(child[2]) in selected_ids
            color = "#007d79" if selected else "#c5cbd3"
            parts.append(f'<path d="M{x1} {y1}L{x2} {y2}" stroke="{color}" '
                         f'stroke-width="{3 if selected else 1}"/>')
        for item in nodes:
            x, cy = xy(item)
            _, _, node, label, new_children, puct = item
            selected = node is not None and id(node) in selected_ids
            new = node is path[-1] and node.visit_count == 1
            color = "#d97706" if new or new_children else "#007d79" if selected else "#98a2b3"
            if node is None:
                parts.append(f'<rect x="{x - 32}" y="{cy - 32}" width="64" height="64" fill="white" '
                             f'stroke="{color}" stroke-width="2" stroke-dasharray="3 3"/>')
            else:
                parts.append(f'<circle cx="{x}" cy="{cy}" r="32" fill="white" '
                             f'stroke="{color}" stroke-width="2"/>')
            if node is None:
                text(x, cy - 12, f"+{label}", size=12, anchor="middle")
                text(x, cy + 1, "PUCT", size=9, anchor="middle")
                text(x, cy + 14, puct, size=8, anchor="middle")
                text(x, cy + 49, "new replies" if new_children else "unvisited",
                     size=10, color=color, anchor="middle")
            else:
                text(x, cy - 43, label, size=11, color=color, anchor="middle")
                for offset, value in zip((-17, -5, 7, 19),
                                         (f"N {node.visit_count}", f"W {node.value_sum:+g}",
                                          f"Q {node.value():+.1f}", f"PUCT {puct}")):
                    text(x, cy + offset, value, size=8, anchor="middle")
                if new:
                    text(x, cy + 49, "NEW", size=10, color=color, anchor="middle")
        y = tree_top + max(item[1] for item in nodes) * 125 + 65
        if selection_steps:
            scores, action_labels, selected_action = selection_steps[0]
            chart, chart_height = puct_histogram(
                scores, action_labels, selected_action, panel_width,
                "PUCT / selectable moves")
            parts.append(f'<g transform="translate(0,{y})">{chart}</g>')
            y += chart_height
            if iteration == 1:
                # Initialization leads to this first choice. These scores were
                # captured before expansion and backup, without resampling ties.
                chart, chart_height = puct_histogram(
                    scores, action_labels, selected_action, panel_width,
                    "Initial PUCT / first selected move")
                panels[0] += f'<g transform="translate(0,{heights[0]})">{chart}</g>'
                heights[0] += chart_height
        selection_steps.clear()
        selection_scores.clear()
        panels.append("".join(parts))
        heights.append(y + 20)

    for _ in range(moves):
        if state.is_terminal():
            break
        move = len(state.history())
        panels, heights = [], []
        final_stats = {}
        temperature = 1.0 if len(state.history()) < 30 else 0.0
        root_player = state.current_player()
        action, visit_distribution, root_value = (search_runner or mcts)(state, simulations=simulations, rng=rng,
                      on_iteration=snapshot, temperature=temperature,
                      on_selection=record_selection, on_initialization=initialization)
        chosen = state.action_to_string(state.current_player(), action)
        state.apply_action(action)
        # The final column is the real board after applying the sampled action.
        caption = f"Selected: {chosen} | {final_stats['iterations']} iterations"
        result = (f'<text x="20" y="30" font-size="22">Move {move + 1}: played</text>'
                  f'<text x="20" y="55" font-size="14">{escape(caption)}</text>'
                  + board_svg(state, board_size))
        parts = [result]

        def result_text(y, value, size=13, color="#243247"):
            parts.append(f'<text x="20" y="{y}" font-size="{size}" '
                         f'fill="{color}">{escape(str(value))}</text>')

        result_text(355, f"Final move probabilities (T={temperature:g})", 15)
        result_text(379, "P(move) = visits / total visits" if temperature
                    else "P(most visited) = 100%")
        root = final_stats["root"]
        y = 405
        for candidate, child in root.children.items():
            if child.visit_count:
                probability = (visit_distribution[candidate] if temperature
                               else float(candidate == action))
                label = state.action_to_string(root_player, candidate)
                selected = candidate == action
                color = "#d97706" if selected else "#007d79"
                marker = " *" if selected else ""
                result_text(y, f"{label}: N={child.visit_count}, {probability:.1%}{marker}",
                            color=color)
                parts.append(f'<rect x="310" y="{y - 11}" width="{100 * probability}" '
                             f'height="12" fill="{color}" rx="2"/>')
                y += 22
        result_text(y, "All unvisited moves: 0%", color="#667085")
        result_text(y + 22, f"Root value: {root_value:+.3f}")
        result_text(y + 44, "* Selected action", color="#d97706")
        if state.is_terminal():
            y += 24
            result_text(y + 44, f"Game over: {state.returns()}")
        panels.append("".join(parts))
        row_height = max(heights + [y + 72])
        if neural:
            labels = {a: state.action_to_string(root_player, a)
                      for a in range(board_size * board_size + 1)}
            after = {a: float(visit_distribution[a]) for a in labels}
            histograms, histogram_height = policy_histograms(
                final_stats['before_policy'], final_stats['noisy_policy'], after,
                labels, panel_width * (shown + 2), action)
            panels[0] += f'<g transform="translate(0,{row_height})">{histograms}</g>'
            row_height += histogram_height
        rows.append((panels, row_height))

    width = panel_width * (shown + 2)
    title = (f"{board_size} x {board_size} Go | {len(rows)} played moves | "
             f"{simulations} simulations per move; first {shown} shown")
    header = [title, "",
              "How to read this image",
              "Read each row from left to right: starting evaluation, practice searches, then the move actually played.",
              "Search boards show possible future positions. A rollout plays random legal moves to the end to estimate a result.",
              "Teal marks the selected path. Orange marks a newly explored move or new replies; a board ring marks the last move.",
              "Dashed squares group moves that have not been tried. Their PUCT label shows the lowest and highest scores.", "",
              "What the numbers mean",
              "N = number of visits. W = total result (+1 for a win, -1 for a loss). Q = average result, W / N.",
              "Each move's results are counted for the player who made it. The root starts with one visit from its first rollout.",
              "PUCT scores explain selection before results are added; N, W and Q show the updated totals afterward.",
              "New replies show their current scores. The root has no PUCT score because it has no parent.", "",
              "How the search chooses moves",
              "Higher PUCT scores balance good past results with trying less-explored moves.",
              "A prior is a move's starting preference. All legal moves start equally; noise randomly adjusts root preferences.",
              "Noise is added once per played move and stays fixed throughout its search: prior = 0.75 * uniform + 0.25 * noise.",
              "The played board and final probabilities use every simulation, including those not shown.", "",
              "PUCT formula",
              "PUCT = V + exploration; V = (Q + 1) / 2 for tried moves, otherwise 0.",
              "exploration = [ln((Np + 19653) / 19652) + 1.25] * sqrt(Np) / (Nc + 1) * prior",
              "Np = parent visits; Nc = child visits. Exploration favors higher-prior, less-visited moves."]
    if neural:
        header = [title, description, "", "How to read this image",
                  "Read each row left to right: network initialization, search iterations, then the actual self-play move.",
                  "Representation encodes the real observation history; prediction gives a legal-masked root policy and value.",
                  "Root noise: prior = 0.75 * network prior + 0.25 * Dirichlet(alpha=0.13), sampled once per move.",
                  "Each iteration selects by PUCT, predicts a hidden state with dynamics, then predicts policy and leaf value.",
                  "Only root actions are legality-masked. Deeper nodes contain all 82 actions, even beyond terminal positions.",
                  "Boards replay the legal prefix only; MuZero does not decode hidden states into boards.",
                  "Teal marks the selected path. Orange marks newly expanded nodes; dashed squares group unvisited actions.",
                  "N = visits; W = value sum; Q = W / N, from the player to move at each node. Backup alternates signs.",
                  "The root starts at N=1 with its network value. There are no random rollouts or reward predictions.",
                  "PUCT = (1 - child Q) / 2 + exploration; unvisited value term = 0.5.",
                  "exploration = [ln((Np + 19653) / 19652) + 1.25] * sqrt(Np) / (Nc + 1) * prior.",
                  "PUCT shows scores at selection; N, W and Q show totals after backup. New replies use current scores.",
                  "All simulations determine the played move. T=1 for the first 30 moves; T=0 samples maximum-visit ties."]
        header += ["Each row includes three histograms: prediction network policy, policy after root noise, and policy after MCTS.",
                   "All three share action order and probability axes. A log scale is used when positive probabilities span over 100x.",
                   "Illegal or zero-probability actions have no bar. After-search bars show the search policy before temperature."]
    header += ["Each tree has one PUCT chart comparing the root's legal moves, sorted highest to lowest.",
               "Only the selected move is labeled, in orange. Scores are captured before backup; hover for exact scores."]
    header = [part for line in header
              for part in (textwrap.wrap(line, width=min(120, max(30, (width - 40) // 9))) or [""])]
    top = len(header) * 21 + 25
    height = sum(height for _, height in rows) + top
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board-size", type=int, default=5)
    parser.add_argument("--iteration", "--iterations", dest="iterations", type=int, default=4,
                        help="show the first N search iterations per played move")
    parser.add_argument("--simulations", type=int, default=800,
                        help="total MCTS simulations per played move (default: 800)")
    parser.add_argument("--moves", type=int, default=1, help="number of actual moves to play")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    if not 2 <= args.board_size <= 19 or not 1 <= args.iterations <= 12:
        parser.error("board-size must be 2..19 and iterations must be 1..12")
    if args.moves < 1:
        parser.error("moves must be positive")
    if args.simulations < 1:
        parser.error("simulations must be positive")
    visualize(args.board_size, args.iterations, args.seed, args.output, args.moves,
              args.simulations)
