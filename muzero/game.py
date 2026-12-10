"""Shared Go settings for training and checkpoint evaluation."""

import pyspiel


DEFAULT_KOMI = 7.0


def load_go_game(komi=DEFAULT_KOMI, board_size=9):
    return pyspiel.load_game("go", {"board_size": board_size, "komi": komi})
