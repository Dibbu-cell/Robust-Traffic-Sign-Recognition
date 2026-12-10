
import torch
import torch.nn as nn


class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True),

            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            )
        )

    def forward(self, x):

        return self.block(x)


class BaselineCNN(nn.Module):

    def __init__(
        self,
        num_classes=43,
        dropout=0.2
    ):

        super().__init__()

        self.block1 = ConvBlock(3, 32)
        self.block2 = ConvBlock(32, 64)
        self.block3 = ConvBlock(64, 128)

        self.gap = nn.AdaptiveAvgPool2d(
            output_size=(1, 1)
        )

        self.flatten = nn.Flatten()

        self.dropout = nn.Dropout(
            p=dropout
        )

        self.classifier = nn.Linear(
            in_features=128,
            out_features=num_classes
        )

    def forward(self, x):

        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)

        x = self.gap(x)
        x = self.flatten(x)
        x = self.dropout(x)

        logits = self.classifier(x)

        return logits


def initialize_weights(module):

    if isinstance(module, nn.Conv2d):

        nn.init.kaiming_normal_(
            module.weight,
            mode="fan_in",
            nonlinearity="relu"
        )

        if module.bias is not None:

            nn.init.zeros_(module.bias)

    elif isinstance(module, nn.BatchNorm2d):

        if module.weight is not None:

            nn.init.ones_(module.weight)

        if module.bias is not None:

            nn.init.zeros_(module.bias)

    elif isinstance(module, nn.Linear):

        nn.init.xavier_uniform_(
            module.weight
        )

        if module.bias is not None:

            nn.init.zeros_(module.bias)
