import torch
import torch.nn as nn
import torch.nn.functional as F
from enum import IntEnum


D_in = 12
D_out = 1
METRICS_LABEL_NDX = 0
METRICS_PRED_NDX = 1
METRICS_LOSS_NDX = 2


class Diff(IntEnum):
    NEG = 0
    ZERO = 1
    POS = 2


class Model(nn.Module):
    def __init__(self, input_size, output_size, dropout_rate=0.5) -> None:
        super(Model, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, 16),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(8, 4),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(4, output_size),
        )

    def forward(self, x):
        return self.layers(x)
