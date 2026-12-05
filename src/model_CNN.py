# Step 3: the CNN used by train.py and predict_one_image.py
#
# Shapes (B = batch size):
#   input                        [B, 3, 128, 128]
#   Conv2d(3->16, 3x3, pad 1)    [B, 16, 128, 128]
#   MaxPool2d(2)                 [B, 16, 64, 64]
#   Conv2d(16->32, 3x3, pad 1)   [B, 32, 64, 64]
#   MaxPool2d(2)                 [B, 32, 32, 32]
#   Flatten                      [B, 32768]
#   Linear(32768->64)            [B, 64]
#   Linear(64->2)                [B, 2]   raw scores (logits)
# 2,102,434 parameters, almost all of them in the first Linear layer.
#
# Only 2 small conv blocks because there are only 118 images (bigger = more overfitting).
# padding=1 keeps the size the same after each conv, only the pooling halves it.
# No softmax at the end: CrossEntropyLoss already does it.

import torch
from torch import nn


class RoadSignModel(nn.Module):

    def __init__(self):
        super().__init__()   # sets up nn.Module, needed before adding layers

        # feature part: finds edges, colours, simple shapes
        # (nn.Sequential runs the layers one after the other)
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),   # [B,3,128,128] -> [B,16,128,128]
            nn.ReLU(),
            nn.MaxPool2d(2),                              # -> [B,16,64,64]

            nn.Conv2d(16, 32, kernel_size=3, padding=1),  # -> [B,32,64,64]
            nn.ReLU(),
            nn.MaxPool2d(2)                               # -> [B,32,32,32]
        )

        # classifier part: features -> 2 class scores
        self.classifier = nn.Sequential(
            nn.Flatten(),                  # [B, 32, 32, 32] -> [B, 32768]
            nn.Linear(32 * 32 * 32, 64),   # 32*32*32 only works for 128x128 inputs
            nn.ReLU(),
            nn.Linear(64, 2)               # [B, 64] -> [B, 2] (stop, traffic_light)
        )

    # forward() is what runs when you write model(x)
    def forward(self, x):
        x = self.features(x)          # -> [B, 32, 32, 32]
        logits = self.classifier(x)   # -> [B, 2]
        return logits
