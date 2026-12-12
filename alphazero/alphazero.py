from torch import nn

from models.muzero import PredictionNetwork, ResidualBlock


class AlphaZeroNetwork(nn.Module):
    def __init__(self, observation_size=17, num_blocks=16, num_channels=256, board_size=9):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(observation_size, num_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_channels),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(
            *[ResidualBlock(num_channels) for _ in range(num_blocks)]
        )
        self.prediction = PredictionNetwork(board_size)

    def forward(self, x):
        h = self.stem(x)
        h = self.blocks(h)
        return self.prediction(h)
