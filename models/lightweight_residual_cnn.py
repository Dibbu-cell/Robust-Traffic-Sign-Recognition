
import torch
import torch.nn as nn


def normalization(channels, use_bn):

    if use_bn:
        return nn.BatchNorm2d(channels)

    return nn.Identity()


class ResidualBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        stride=1,
        use_residual=True,
        use_bn=True
    ):

        super().__init__()

        self.use_residual = use_residual

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=not use_bn
        )

        self.bn1 = normalization(
            out_channels,
            use_bn
        )

        self.relu1 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=not use_bn
        )

        self.bn2 = normalization(
            out_channels,
            use_bn
        )

        self.relu2 = nn.ReLU(inplace=True)

        if not use_residual:

            self.shortcut = None

        elif (
            stride != 1
            or in_channels != out_channels
        ):

            self.shortcut = nn.Sequential(

                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=not use_bn
                ),

                normalization(
                    out_channels,
                    use_bn
                )
            )

        else:

            self.shortcut = nn.Identity()


    def forward(self, x):

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.use_residual:

            out = out + self.shortcut(x)

        out = self.relu2(out)

        return out


class LightweightResidualCNN(nn.Module):

    def __init__(
        self,
        num_classes=43,
        dropout=0.2,
        use_residual=True,
        use_bn=True,
        use_gap=True
    ):

        super().__init__()

        self.use_residual = use_residual
        self.use_bn = use_bn
        self.use_gap = use_gap

        self.stem = nn.Sequential(

            nn.Conv2d(
                3,
                32,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=not use_bn
            ),

            normalization(32, use_bn),

            nn.ReLU(inplace=True)
        )

        self.stage1 = ResidualBlock(
            32,
            32,
            stride=1,
            use_residual=use_residual,
            use_bn=use_bn
        )

        self.stage2 = ResidualBlock(
            32,
            64,
            stride=2,
            use_residual=use_residual,
            use_bn=use_bn
        )

        self.stage3 = ResidualBlock(
            64,
            128,
            stride=2,
            use_residual=use_residual,
            use_bn=use_bn
        )

        if use_gap:

            self.pool = nn.AdaptiveAvgPool2d(
                (1, 1)
            )

            classifier_features = 128

        else:

            self.pool = nn.Identity()

            classifier_features = 128 * 8 * 8

        self.flatten = nn.Flatten()

        self.dropout = nn.Dropout(dropout)

        self.classifier = nn.Linear(
            classifier_features,
            num_classes
        )


    def forward_features(self, x):

        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)

        return x


    def forward(self, x):

        x = self.forward_features(x)

        x = self.pool(x)
        x = self.flatten(x)
        x = self.dropout(x)

        return self.classifier(x)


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

        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)

    elif isinstance(module, nn.Linear):

        nn.init.xavier_uniform_(module.weight)

        if module.bias is not None:
            nn.init.zeros_(module.bias)
