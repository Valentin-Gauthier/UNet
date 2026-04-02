import torch.nn as nn

class SqueezeExcitation(nn.Module):

    def __init__(self, in_channels:int, reduction_ratio:int=16):
        super().__init__()

        # resize image to 1 pixel
        self.squeeze = nn.AdaptiveAvgPool2d(1)

        reduced_channels = max(1, in_channels // reduction_ratio)

        self.excitation = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=reduced_channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=reduced_channels, out_channels=in_channels, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        channels_mean = self.squeeze(x)
        channels_weight = self.excitation(channels_mean)

        return x * channels_weight
