import torch.nn as nn
from collections import OrderedDict


class AttentionGate(nn.Module):

    _fn_activation_type = {
        "ReLU" : nn.ReLU,
        "Sigmoid": nn.Sigmoid
    }

    def __init__(self, skip_channels:int, up_channels:int, compute_channels:int=16, fn_activation_type:str="ReLU"):
        super().__init__()

        # resize images
        self.skip_conv = nn.Conv2d(skip_channels, compute_channels, kernel_size=1)
        self.up_conv = nn.Conv2d(up_channels, compute_channels, kernel_size=1)

        if fn_activation_type in self._fn_activation_type.keys():
            fn_activation_layer = self._fn_activation_type[fn_activation_type]

        self.activation = fn_activation_layer()

        # merge both image
        layers = []
        layers.append(("MergeConv", nn.Conv2d(
            in_channels=compute_channels,
            out_channels=1,
            kernel_size=1
        )))
        layers.append(("Sigmoid2", nn.Sigmoid()))

        self.block = nn.Sequential(OrderedDict(layers))

    def forward(self, up, skip):
        up_trans = self.up_conv(up)
        skip_trans = self.skip_conv(skip)
        
        fusion = self.activation(skip_trans + up_trans)

        heatmap = self.block(fusion)

        return skip * heatmap

