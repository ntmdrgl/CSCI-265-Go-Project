import torch
from torch import nn
import torch.nn.functional as F


def scale_hidden_state(x):
    """Scale each sample to [0, 1], including constant hidden states."""
    minimum = x.amin(dim=(1, 2, 3), keepdim=True)
    maximum = x.amax(dim=(1, 2, 3), keepdim=True)
    span = (maximum - minimum).clamp_min(torch.finfo(x.dtype).eps)
    return (x - minimum) / span


class ResidualBlock(nn.Module):
    def __init__(self, num_channels=256):
        super().__init__()

        self.body = nn.Sequential(
            nn.Conv2d(num_channels, num_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=num_channels),
            nn.ReLU(),
            nn.Conv2d(num_channels, num_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=num_channels),
        )

    def forward(self, x):
        out = self.body(x)
        out = out + x
        return F.relu(out)


class RepresentationNetwork(nn.Module):
    """
    Input: observation history (Bx17x9x9)
    Output: hidden state (Bx256x9x9)
    """

    def __init__(self, observation_size=17, num_blocks=16, num_channels=256):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(observation_size, num_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_channels),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(
            *[ResidualBlock(num_channels) for _ in range(num_blocks)]
        )

    def forward(self, x):
        h = self.stem(x)
        h = self.blocks(h)
        return scale_hidden_state(h)


class DynamicsNetwork(nn.Module):
    """
    Input: hidden state (Bx256x9x9), action plane (Bx1x9x9)
    Output: next hidden state (Bx256x9x9)

    Omits reward prediction; Go uses final-outcome value targets.
    Actions use a one-hot stone plane, or an all-zero plane for pass.
    """

    def __init__(self, num_blocks=16, num_channels=256):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(num_channels + 1, num_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_channels),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(
            *[ResidualBlock(num_channels) for _ in range(num_blocks)]
        )

    def forward(self, h, a):
        x = torch.cat([h, a], dim=1) # (Bx257x9x9)
        h = self.stem(x)
        h = self.blocks(h)
        return scale_hidden_state(h)


class PredictionNetwork(nn.Module):
    """
    Input: hidden state (Bx256x9x9)
    Output: policy logits (Bx82), value (Bx1) in [-1, 1].
    For 9x9 Go, 82 possible actions.
    """

    def __init__(self, board_size=9):
        super().__init__()

        self.policy_head = nn.Sequential(
            nn.LazyConv2d(out_channels=2, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(num_features=2),
            nn.ReLU(),
            nn.Flatten(start_dim=1),
            nn.LazyLinear(board_size**2 + 1) # 82 for board_size=9
        )

        self.value_head = nn.Sequential(
            nn.LazyConv2d(out_channels=1, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(num_features=1),
            nn.ReLU(),
            nn.Flatten(start_dim=1),
            nn.LazyLinear(256),
            nn.ReLU(),
            nn.LazyLinear(1)
        )

    def forward(self, x):
        p = self.policy_head(x)
        v = self.value_head(x)
        v = torch.tanh(v)
        return p, v
