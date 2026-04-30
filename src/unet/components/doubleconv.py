import torch.nn as nn
from collections import OrderedDict

from unet.components.squeezeexcitation import SqueezeExcitation

class DoubleConv(nn.Module):
    """
    (conv -> batchnorm -> ReLu) * 2 + dropout (optional)
    """

    _fn_activation_type = {
        "ReLU" : nn.ReLU,
        "Sigmoid" : nn.Sigmoid,
    }

    def __init__(self, 
                 in_channels:int,
                 out_channels:int,
                 hidden_channels:int=None,
                 kernel_size:int=3,
                 fn_activation_type:str="ReLu",
                 padding:int=1,
                 padding_mode:str="zeros", # 'zeros', 'reflect', 'replicate', 'circular'
                 dilation:int=1,
                 stride:int=1,
                 batchnorm:bool=True,
                 dropout:list[float]=None,
                 use_se:bool=False,
                 se_reduction:int=16,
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
        
        if fn_activation_type in self._fn_activation_type.keys():
            fn_activation_layer = self._fn_activation_type[fn_activation_type]
        else:
            raise ValueError(f"The provided activation fonction : '{fn_activation_type}', isn't recognized."
                             f"Supported fonctions : {list(self._fn_activation_type.keys())}.")
        layers.append((f"{fn_activation_type}1", fn_activation_layer()))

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

        layers.append((f"{fn_activation_type}2", fn_activation_layer()))

        if use_se:
            layers.append(("SqueezeExcitation", SqueezeExcitation(
                in_channels=out_channels,
                reduction_ratio=se_reduction
            )))

        if dropout is not None and dropout > 0.0:
            layers.append(("dropout", nn.Dropout2d(dropout)))

        self.block = nn.Sequential(OrderedDict(layers))

    def forward(self, x):
        return self.block(x)