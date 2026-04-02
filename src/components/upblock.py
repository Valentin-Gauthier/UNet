import torch
import torch.nn as nn
from collections import OrderedDict

from src.components.doubleconv import DoubleConv
from src.components.attentiongate import AttentionGate

class UpBlock(nn.Module):
    """
    
    """

    _unpooling_method = {
        "Upsample" : nn.Upsample,
        "ConvTranspose" : nn.ConvTranspose2d,
    }

    def __init__(self, 
                 in_channels:int,
                 out_channels:int,
                 hidden_channels:int=None,
                 kernel_size:int=3,
                 unpooling_method:str="Upsample",
                 unpooling_mode:str="bilinear", # nearest, linear, bilinear, bicubic, trilinear
                 fn_activation_type:str="ReLu",
                 padding:int=1,
                 padding_mode:str="zeros", # 'zeros', 'reflect', 'replicate', 'circular'
                 dilation:int=1,
                 stride:int=1,
                 batchnorm:bool=True,
                 dropout:float=None,
                 use_ag:bool=False,
                 compute_channels:int=16,
                 use_se:bool=False,
                 se_reduction:int=16,
                 ):
        super().__init__()

        if unpooling_method in self._unpooling_method.keys():
            unpooling_layer = self._unpooling_method[unpooling_method]
        else:
            raise ValueError(f"The provided unpooling method : '{unpooling_method}', isn't recognized."
                             f"Supported methods : {list(self._unpooling_method.keys())}.")
        
        use_bias = not batchnorm

        # unpooling
        if unpooling_method == "Upsample":
            self.unpooling = unpooling_layer(scale_factor=2, mode=unpooling_mode, align_corners=True) # resize HxW to skip connection size (x2)
            self.conv = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=1, stride=1) # resise Channels to skip connection count (/2)

        elif unpooling_method == "ConvTranspose":
            self.unpooling = unpooling_layer(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=2,
                stride=2,
                padding=0,
                bias=use_bias,
                dilation=dilation,
                padding_mode=padding_mode
            ) # resize HxW to skip connection size (x2) AND channels to skip connection count (/2)
            self.conv = nn.Identity()

        self.use_ag = use_ag
        if use_ag:
            self.att_gate = AttentionGate(
                skip_channels=out_channels,
                up_channels=out_channels,
                compute_channels=compute_channels,
                fn_activation_type=fn_activation_type
            )
            

        self.block = DoubleConv(
            in_channels=out_channels*2, # take the concatenation of both image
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
        )
            
    def forward(self, x1, x2):
        # resize image
        x1 = self.unpooling(x1)
        x1 = self.conv(x1)

        # attention gate module
        if self.use_ag:
            x2 = self.att_gate(x1, x2)

        # merge image with skip connection
        x = torch.cat((x1, x2), dim=1)

        return self.block(x)


