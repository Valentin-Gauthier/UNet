import torch
import torch.nn as nn
from collections import OrderedDict

class DoubleConv(nn.Module):
    """
    (conv -> batchnorm -> ReLu) * 2 + dropout (optional)
    """

    def __init__(self, 
                 in_channels:int,
                 out_channels:int,
                 hidden_channels:int=None,
                 kernel_size:int=3,
                 padding:int=1,
                 padding_mode:str="zeros", # 'zeros', 'reflect', 'replicate', 'circular'
                 dilation:int=1,
                 stride:int=1,
                 batchnorm:bool=True,
                 dropout:float=False
                 ):
        super().__init__()

        if hidden_channels is None:
            hidden_channels = out_channels

        # doesnt need to add bias if we compute BatchNorm
        use_bias = not batchnorm

        layers = []

        layers.append(("conv1",nn.Conv2d(
            in_channels=in_channels,
            out_channels=hidden_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=use_bias,
            padding_mode=padding_mode
        )))

        if batchnorm:
            layers.append(("batchnorm1", nn.BatchNorm2d(hidden_channels)))

        layers.append(("ReLu1", nn.ReLU()))

        layers.append(("conv2",nn.Conv2d(
            in_channels=hidden_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=use_bias,
            padding_mode=padding_mode
        )))

        if batchnorm:
            layers.append(("batchnorm2", nn.BatchNorm2d(out_channels)))

        layers.append(("ReLu1", nn.ReLU()))

        if dropout is not None:
            layers.append(("dropout", nn.Dropout(dropout)))

        self.block = nn.Sequential(OrderedDict(layers))

    def forward(self, x):
        return self.block(x)