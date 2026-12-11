""" 
Gives implementations for encode_board, encode_turn, encode_observations, and
encode_action. This takes open_spiel API and converts to torch tensors in MuZero
format for use in future models.
"""

import pyspiel
import torch

def encode_board(state):
    """Return float32 (2, 9, 9) stone planes: Black, then White.
    Each channel is 1 where that color has a stone and 0 elsewhere."""

    planes = torch.tensor(state.observation_tensor(0), dtype=torch.float32)
    return planes.reshape(4, 9, 9)[:2]

def encode_turn(state):
    """Return float32 (1, 9, 9) turn plane.
    Plane is all 0s for Black to move or all 1s for White to move."""

    planes = torch.tensor(state.observation_tensor(0), dtype=torch.float32)
    return planes.reshape(4, 9, 9)[3:4]

def encode_observations(history, t, obs_length=8):
    """Returns float32 observation planes of shape (obs_lengths * 2 + 1, 9, 9)
    Ex. for obs_length=8, returns (17, 9, 9)

    history: list of states
    t: index of starting state
    obs_length: how many observations

    Planes are the concatenation of: encoded prior obs_length-1 states,
    encoded starting state, and encoded starting state turn
    """

    if t < 0 or t >= len(history):
        raise IndexError("Index t is out of bounds")

    if obs_length < 1:
        raise ValueError("obs_length must be positive")

    boards = [encode_board(s) for s in history[max(0, t - obs_length + 1):t + 1]]
    padding = torch.zeros((obs_length - len(boards)) * 2, 9, 9)
    return torch.cat([padding, *boards, encode_turn(history[t])], dim=0)

def encode_action(action):
    """Return a float32 (1, 9, 9) move plane.
    Singular 1 at move location, all 0s for pass"""

    plane = torch.zeros(1, 9, 9, dtype=torch.float32)
    if action != 81:
        plane[0, action // 9, action % 9] = 1
    return plane


if __name__ == "__main__":
    def print_board(state):
        lines = []
        for line in str(state).splitlines():
            if line[:3].strip().isdigit() or line.strip() == "ABCDEFGHJ":
                line = line[:3] + " ".join(line[3:])
            lines.append(line)
        print("\n" + "\n".join(lines) + "\n")

    game = pyspiel.load_game("go", {"board_size": 9, "komi": 7.0})
    state = game.new_initial_state()
    history = [state.clone()]
    print("\n9x9 Go, komi 7.0. Enter a coordinate (A1-J9, skipping I), pass, or quit.")
    print("Both players enter moves on the same terminal.")

    while not state.is_terminal():
        print_board(state)
        player = state.current_player()
        color = "Black" if player == 0 else "White"
        move = input(f"{color} to move: ").strip().lower()
        if move == "quit":
            break
        legal_moves = {
            state.action_to_string(player, action).split()[-1].lower(): action
            for action in state.legal_actions()
        }
        if move not in legal_moves:
            print("\nIllegal move. Enter a legal coordinate or pass.")
            continue
        state.apply_action(legal_moves[move])
        history.append(state.clone())

    if state.is_terminal():
        print_board(state)
        returns = state.returns()
        winner = "Black wins" if returns[0] > 0 else "White wins" if returns[0] < 0 else "Draw"
        print(f"{winner}. Returns [Black, White]: {returns}\n")
