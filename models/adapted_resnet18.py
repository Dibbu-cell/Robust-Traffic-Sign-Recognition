
import torch
import torch.nn as nn

from torchvision.models import resnet18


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


def AdaptedResNet18(
    num_classes=43,
    dropout=0.2
):

    # No pretrained ImageNet weights.

    model = resnet18(weights=None)

    # Adapt stem for 32 x 32 images.

    model.conv1 = nn.Conv2d(
        3,
        64,
        kernel_size=3,
        stride=1,
        padding=1,
        bias=False
    )

    # Avoid aggressive early downsampling.

    model.maxpool = nn.Identity()

    # Compact classification head.

    in_features = model.fc.in_features

    model.fc = nn.Sequential(

        nn.Dropout(dropout),

        nn.Linear(
            in_features,
            num_classes
        )
    )

    # Same initialization convention
    # as baseline and proposed model.

    model.apply(initialize_weights)

    return model
