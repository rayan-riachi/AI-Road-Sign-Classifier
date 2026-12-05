# Learning script: my first model, a fully connected network (MLP), before the CNN.
# Not used by train.py anymore.
#
# Shapes for 4 images:
#   input [4, 3, 128, 128] -> Flatten [4, 49152] -> Linear [4, 128] -> ReLU -> Linear [4, 2]
# 6,291,842 parameters, about 3x more than the CNN.
#
# Why I moved to a CNN: flattening at the start loses which pixels are neighbours,
# so it would have to learn the sign separately at every position. A CNN reuses the
# same small filters everywhere and uses the 2-D shape of the image.

import torch
from torch import nn


class RoadSignModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.flatten = nn.Flatten()   # [4, 3, 128, 128] -> [4, 49152]

        self.network = nn.Sequential(
            nn.Linear(3 * 128 * 128, 128),  # [4, 49152] -> [4, 128]
            nn.ReLU(),
            nn.Linear(128, 2)               # [4, 128] -> [4, 2]
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.network(x)
        return logits
