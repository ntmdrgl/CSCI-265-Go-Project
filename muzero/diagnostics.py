"""Read-only checks for replay bias, BatchNorm drift, and dynamics errors."""

from collections import Counter
import json
import random
import time

import torch
from torch import nn

from muzero.encoding import encode_action, encode_observations


def replay_summary(buffer):
    """Exact expected sampling weights, without drawing from the training RNG."""
    lengths = Counter(len(game.actions) for game in buffer.games)
    games = len(buffer)
    positions = sum(length * count for length, count in lengths.items())
    short_games = sum(count for length, count in lengths.items() if length < 5)
    short_positions = sum(length * count for length, count in lengths.items() if length < 5)
    unroll = buffer.num_unroll_steps
    padding = sum(
        count * sum(max(0, unroll - remaining) for remaining in range(1, min(length, unroll) + 1))
        / max(1, length * unroll)
        for length, count in lengths.items()
    ) / games
    return {
        "games": games,
        "positions": positions,
        "mean_moves": positions / games,
        "two_pass_game_fraction": sum(game.actions == [81, 81] for game in buffer.games) / games,
        "short_game_max_moves": 4,
        "expected_short_game_sample_fraction": short_games / games,
        "short_game_position_fraction": short_positions / positions,
        "short_game_sampling_multiplier": (short_games / games) / (short_positions / positions) if short_positions else 0,
        "expected_sampled_pass_action_fraction": sum(game.actions.count(81) / len(game.actions) for game in buffer.games) / games,
        "stored_pass_action_fraction": sum(game.actions.count(81) for game in buffer.games) / positions,
        "expected_padding_fraction": padding,
        "lengths": [
            {"moves": length, "games": count, "sample_share": count / games,
             "position_share": length * count / positions,
             "per_position_sampling_multiplier": positions / (games * length)}
            for length, count in sorted(lengths.items())
        ],
    }


def legal_policy(logits, states):
    mask = torch.zeros(logits.shape, dtype=torch.bool)
    for i, state in enumerate(states):
        mask[i, state.legal_actions()] = True
    return logits.masked_fill(~mask.to(logits.device), -torch.inf).softmax(dim=-1)


@torch.inference_mode()
def prediction_diagnostics(networks, buffer, device, samples, seed=0):
    """Use fixed openings plus replay roots; restore all module/BatchNorm modes.

    Batch-stat mode changes only BatchNorm behavior, without updating buffers.
    Dynamics comparisons are one legal move deep, in the next player's value
    perspective. Terminal children use the exact outcome as the value reference.
    """
    rng = random.Random(seed)
    game = buffer.games[0].states[0].get_game()
    probes = []
    for name, opening in (
        ("empty_black", []), ("after_opening_pass_white", [81]),
        ("after_stone_white", [0]), ("after_stone_pass_black", [0, 81]),
        ("two_stones_black", [0, 80]), ("two_stones_pass_white", [0, 80, 81]),
    ):
        state = game.new_initial_state()
        states = [state.clone()]
        for action in opening:
            state.apply_action(action)
            states.append(state.clone())
        probes.append((name, states))
    games = list(buffer.games)
    for _ in range(samples):
        history = rng.choice(games)
        position = rng.randrange(len(history.actions))
        probes.append(("replay", history.states[:position + 1]))
    states = [history[-1] for _, history in probes]
    observations = torch.stack([encode_observations(history, len(history) - 1)
                                for _, history in probes]).to(device)
    modes = [(module, module.training) for module in networks.modules()]
    batchnorm = [(module, module.track_running_stats) for module in networks.modules()
                 if isinstance(module, nn.modules.batchnorm._BatchNorm)]
    try:
        networks.eval()
        hidden = networks["representation"](observations)
        logits, values = networks["prediction"](hidden)
        policy = legal_policy(logits, states)

        # Use current-batch statistics, leaving running means/variances untouched.
        for module, _ in batchnorm:
            module.training = True
            module.track_running_stats = False
        batch_hidden = networks["representation"](observations)
        batch_logits, batch_values = networks["prediction"](batch_hidden)
        batch_policy = legal_policy(batch_logits, states)
        networks.eval()
        bn_report = {
            "roots": len(probes),
            "mean_abs_value_gap": (values - batch_values).abs().mean().item(),
            "mean_policy_tv": ((policy - batch_policy).abs().sum(dim=-1) / 2).mean().item(),
            "top_action_changed_fraction": (policy.argmax(-1) != batch_policy.argmax(-1)).float().mean().item(),
            "fixed_probes": [
                {"name": name, "eval_pass_probability": policy[i, 81].item(),
                 "batch_stats_pass_probability": batch_policy[i, 81].item(),
                 "eval_value": values[i].item(), "batch_stats_value": batch_values[i].item()}
                for i, (name, _) in enumerate(probes[:6])
            ],
        }

        # Probe pass and a random legal stone, even if self-play rarely places one.
        branches, parents, actions, children, next_observations = [], [], [], [], []
        for i, (name, history) in enumerate(probes):
            legal = history[-1].legal_actions()
            moves = [("pass", 81)] if 81 in legal else []
            stones = [action for action in legal if action != 81]
            if stones:
                moves.append(("stone", rng.choice(stones)))
            for kind, action in moves:
                child = history[-1].clone()
                child.apply_action(action)
                branches.append({"probe": name, "kind": kind, "action": action,
                                 "next_player": 1 - history[-1].current_player(),
                                 "terminal": child.is_terminal()})
                parents.append(hidden[i:i + 1])
                actions.append(encode_action(action))
                children.append(child)
                next_observations.append(encode_observations([*history, child], len(history)))
        imagined = networks["dynamics"](torch.cat(parents), torch.stack(actions).to(device))
        imagined_logits, imagined_values = networks["prediction"](imagined)
        real = networks["representation"](torch.stack(next_observations).to(device))
        real_logits, real_values = networks["prediction"](real)
        nonterminal = [i for i, child in enumerate(children) if not child.is_terminal()]
        real_policy = legal_policy(real_logits[nonterminal], [children[i] for i in nonterminal])
        imagined_policy = legal_policy(imagined_logits[nonterminal], [children[i] for i in nonterminal])
        for i, branch in enumerate(branches):
            reference = (children[i].returns()[branch["next_player"]]
                         if branch["terminal"] else real_values[i].item())
            branch.update(imagined_value=imagined_values[i].item(), reference_value=reference,
                          abs_value_gap=abs(imagined_values[i].item() - reference))
        for row, i in enumerate(nonterminal):
            branches[i].update(
                policy_tv=(imagined_policy[row] - real_policy[row]).abs().sum().item() / 2,
                imagined_pass_probability=imagined_policy[row, 81].item(),
                real_pass_probability=real_policy[row, 81].item(),
            )
        dynamics_report = {}
        for kind in ("pass", "stone"):
            selected = [branch for branch in branches if branch["kind"] == kind]
            live = [branch for branch in selected if not branch["terminal"]]
            terminal = [branch for branch in selected if branch["terminal"]]
            dynamics_report[kind] = {
                "nonterminal_branches": len(live), "terminal_branches": len(terminal),
                "mean_abs_value_gap": sum(b["abs_value_gap"] for b in live) / len(live) if live else None,
                "mean_policy_tv": sum(b["policy_tv"] for b in live) / len(live) if live else None,
                "terminal_mean_abs_value_error": sum(b["abs_value_gap"] for b in terminal) / len(terminal) if terminal else None,
            }
        dynamics_report["branches"] = branches
        return bn_report, dynamics_report
    finally:
        for module, tracking in batchnorm:
            module.track_running_stats = tracking
        for module, training in modes:
            module.training = training


def write_diagnostics(run_dir, networks, buffer, device, games_played, training_steps,
                      samples=32, seed=0):
    """Append a small report at warm-up/resume and each new checkpoint."""
    if not samples or not len(buffer):
        return
    started = time.perf_counter()
    bn, dynamics = prediction_diagnostics(networks, buffer, device, samples, seed)
    report = {"games_played": games_played, "training_steps": training_steps,
              "replay": replay_summary(buffer), "batchnorm": bn, "dynamics": dynamics,
              "seconds": time.perf_counter() - started}
    with (run_dir / "diagnostics.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(report, allow_nan=False) + "\n")
    replay = report["replay"]
    print(f"Diagnostics: short-game sample share={replay['expected_short_game_sample_fraction']:.1%}, "
          f"position share={replay['short_game_position_fraction']:.1%}, "
          f"BN value gap={bn['mean_abs_value_gap']:.3f}, policy TV={bn['mean_policy_tv']:.3f}; "
          f"saved to {run_dir / 'diagnostics.jsonl'}", flush=True)
