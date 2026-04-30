import torch
import torch.nn as nn
from collections import OrderedDict

from unet.components.doubleconv import DoubleConv

class DownBlock(nn.Module):
    """
    ((maxPool | conv2d) -> DoubleConv)
    """

    _pooling_mode = {
        "Conv" : nn.Conv2d,
        "MaxPool" : nn.MaxPool2d,
        "AvgPool" : nn.AvgPool2d,
        # "frac" : nn.FractionalMaxPool2d, # help to prevent overfitting
        # "lp" : nn.LPPool2d,
    }

    def __init__(self, 
                 in_channels:int,
                 out_channels:int,
                 hidden_channels:int=None,
                 kernel_size:int=3,
                 fn_activation_type:str="ReLu",
                 padding:int=1,
                 padding_mode:str="zeros",
                 dilation:int=1,
                 stride:int=1,
                 pooling_mode:str="MaxPool",
                 batchnorm:bool=True,
                 dropout:list[float]=False,
                 use_se:bool=False,
                 se_reduction:int=16,
                 ):
        super().__init__()
        
        use_bias = not batchnorm

        if hidden_channels is None:
            hidden_channels = out_channels

        layers = []

        if pooling_mode in self._pooling_mode.keys():
            pooling_layer = self._pooling_mode[pooling_mode]
        else:
            raise ValueError(f"The provided pooling : '{pooling_mode}',  method isn't recognized."
                             f"Supported pooling methods : {list(self._pooling_mode.keys())}.")
        
        if pooling_mode == "Conv":
            layers.append((pooling_mode, pooling_layer(
                in_channels=in_channels,
                out_channels=in_channels,
                kernel_size=2,
                stride=2,
                bias=use_bias,
            )))
        else:
            layers.append((pooling_mode, pooling_layer(
                kernel_size=2, 
                stride=2,
                )))

        layers.append(("DoubleConv", DoubleConv(
            in_channels=in_channels,
            out_channels=out_channels,
            hidden_channels=hidden_channels,
            kernel_size=kernel_size,
            fn_activation_type=fn_activation_type,
            padding=padding,
            padding_mode=padding_mode,
            dilation=dilation,
            stride=stride,
            batchnorm=batchnorm,
            dropout=dropout,
            use_se=use_se,
            se_reduction=se_reduction
        )))

        self.block = nn.Sequential(OrderedDict(layers))

    def forward(self, x):
        return self.block(x)
        
