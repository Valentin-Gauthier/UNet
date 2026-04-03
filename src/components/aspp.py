import torch
import torch.nn as nn
import torch.nn.functional as F


class ASPP(nn.Module):
    """
    ASPP (Atrous Spacial Pyramid Pooling)
    """

    def __init__(self, in_channels:int, mid_channels:int, context_layers:int=[3, 6, 9], dropout:list[float]=None):
        super().__init__()

        self.branches = nn.ModuleList()

        # context size = 1 pixel
        self.branches.append(
            nn.Conv2d(in_channels=in_channels, out_channels=mid_channels, kernel_size=1)
        )

        for context_size in context_layers:
            self.branches.append(
                nn.Conv2d(in_channels=in_channels, out_channels=mid_channels, kernel_size=3, stride=1, padding=context_size, dilation=context_size)
            )
        # context size = full
        self.full_context = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), # resize image to 1 pixel
            nn.Conv2d(in_channels=in_channels, out_channels=mid_channels, kernel_size=1)
        )

        nb_channels = (len(context_layers) + 2) * mid_channels

        merge_layers = [
            nn.Conv2d(in_channels=nb_channels, out_channels=in_channels, kernel_size=1)
        ]

        if dropout is not None and dropout > 0.0:
            merge_layers.append(nn.Dropout2d(p=dropout))

        self.merging_conv = nn.Sequential(*merge_layers)


    def forward(self, x):
        res = []
        for branch in self.branches:
            res.append(branch(x))

        global_context = self.full_context(x)

        # unpooling full_context
        _, _, H, W = x.shape
        global_context = F.interpolate(global_context, size=(H, W), mode="bilinear", align_corners=True)
        res.append(global_context)

        x_cat = torch.cat(res, dim=1)

        return self.merging_conv(x_cat)
            