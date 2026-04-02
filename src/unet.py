import torch
import torch.nn as nn
from collections import OrderedDict

from src.components.doubleconv import DoubleConv
from src.components.downblock import DownBlock
from src.components.upblock import UpBlock
from src.components.outconv import OutConv

from src.components.aspp import ASPP

class UNet(nn.Module):
    """
    Implementing a UNet
    """
    def __init__(self,
                 input_channels:int=1,
                 output_channels:int=1,
                 hidden_channels:list[int]=[64, 128, 256, 512, 1024],
                 kernel_size:int=3,
                 fn_activation_type:str="ReLU", 
                 padding:int=1,
                 padding_mode:str="zeros",
                 pooling_mode:str="MaxPool",
                 unpooling_method:str="Upsample",
                 unpooling_mode:str="bilinear",
                 dilation:int=1,
                 stride:int=1,
                 dropout:float=None,
                 batchnorm:bool=False,
                 sigmoid_at_end:bool=False,
                 use_se:bool=False,
                 se_reduction:bool=16,
                 use_ag:bool=False,
                 ag_channels:int=16,
                 use_aspp:bool=False,
                 aspp_context_layers_size:list[int]=[3, 6, 9],
                 aspp_context_channels_reduction:int=4,
                 ):
        super().__init__()
        
        # check if there is pb between padding and kernel_size (we want to keep image size)
        if padding != kernel_size // 2:
            raise ValueError(f"Dimensional conflict between kernel_size and padding."
                             f"Padding must be equal to {kernel_size // 2} for kernel_size of {kernel_size}."
                             f"Padding provided : {padding}")
        
        # first DoubleConv
        self.conv = DoubleConv(
            in_channels=input_channels,
            out_channels=hidden_channels[0],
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
        )

        # block downs
        self.downs = nn.ModuleList([
            DownBlock(
                in_channels=hidden_channels[i],
                out_channels=hidden_channels[i+1],
                kernel_size=kernel_size,
                fn_activation_type=fn_activation_type,
                padding=padding,
                padding_mode=padding_mode,
                dilation=dilation,
                stride=stride,
                pooling_mode=pooling_mode,
                batchnorm=batchnorm,
                dropout=dropout,
                use_se=use_se,
                se_reduction=se_reduction
            ) for i in range(len(hidden_channels) - 1)
        ])

        if use_aspp:
            self.contextblock = ASPP(
                in_channels=hidden_channels[-1], 
                mid_channels=hidden_channels[-1] // aspp_context_channels_reduction, 
                context_layers=aspp_context_layers_size
                )
        else:
            self.contextblock = nn.Identity()

        self.ups = nn.ModuleList([
            UpBlock(
                in_channels=hidden_channels[i],
                out_channels=hidden_channels[i-1],
                hidden_channels=None,
                unpooling_method=unpooling_method,
                unpooling_mode=unpooling_mode,
                fn_activation_type=fn_activation_type,
                padding=padding,
                padding_mode=padding_mode,
                dilation=dilation,
                stride=stride,
                batchnorm=batchnorm,
                dropout=dropout,
                use_ag=use_ag,
                compute_channels=ag_channels,
                use_se=use_se,
                se_reduction=se_reduction
            ) for i in range(len(hidden_channels) -1, 0, -1)
        ])

        # out conv
        out_layers = []
        out_layers.append(("OutConv", OutConv(in_channels=hidden_channels[0], out_channels=output_channels)))
        if sigmoid_at_end:
            out_layers.append(("Final Sigmoid", nn.Sigmoid()))

        self.outblock = nn.Sequential(OrderedDict(out_layers))


    def forward(self, x):
        skip_connections = []

        x = self.conv(x)
        skip_connections.append(x)

        # downs blocks
        for down in self.downs:
            x = down(x)
            skip_connections.append(x)

        # x = last skip_connection
        skip_connections.pop()

        # aspp
        x = self.contextblock(x)
        
        # ups blocks
        for up in self.ups:
            skip = skip_connections.pop()
            x = up(x, skip)

        # out conv
        return self.outblock(x)
            
        
        





