# Copyright (c) Microsoft Corporation. Licensed under the MIT License.
"""ResNet-50 with a 15-channel heatmap head."""

from torch import nn
from .affine import ChannelAffine


class Bottleneck(nn.Module):
    def __init__(self, inputs, width, stride):
        super().__init__()
        outputs = width * 4
        self.conv1 = nn.Conv2d(inputs, width, 1, bias=False)
        self.bn1 = ChannelAffine(width)
        self.conv2 = nn.Conv2d(width, width, 3, stride=stride, padding=1, bias=False)
        self.bn2 = ChannelAffine(width)
        self.conv3 = nn.Conv2d(width, outputs, 1, bias=False)
        self.bn3 = ChannelAffine(outputs)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = nn.Identity()
        if stride != 1 or inputs != outputs:
            self.downsample = nn.Sequential(
                nn.Conv2d(inputs, outputs, 1, stride=stride, bias=False),
                ChannelAffine(outputs),
            )

    def forward(self, x):
        y = self.relu(self.bn1(self.conv1(x)))
        y = self.relu(self.bn2(self.conv2(y)))
        return self.relu(self.bn3(self.conv3(y)) + self.downsample(x))


def stage(inputs, width, count, stride):
    return nn.Sequential(
        Bottleneck(inputs, width, stride),
        *(Bottleneck(width * 4, width, 1) for _ in range(count - 1)),
    )


class PoseResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = ChannelAffine(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.layer1 = stage(64, 64, 3, 1)
        self.layer2 = stage(256, 128, 4, 2)
        self.layer3 = stage(512, 256, 6, 2)
        self.layer4 = stage(1024, 512, 3, 2)
        layers = []
        for inputs in (2048, 256, 256):
            layers.extend(
                [
                    nn.ConvTranspose2d(inputs, 256, 4, stride=2, padding=1, bias=False),
                    ChannelAffine(256),
                    nn.ReLU(inplace=True),
                ]
            )
        self.deconv_layers = nn.Sequential(*layers)
        self.final_layer = nn.Conv2d(256, 15, 1)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer2(self.layer1(x))
        x = self.layer4(self.layer3(x))
        return self.final_layer(self.deconv_layers(x))
