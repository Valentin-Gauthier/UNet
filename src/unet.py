import torch
import torch.nn as nn
from collections import OrderedDict

from src.components.doubleconv import DoubleConv
from src.components.downblock import DownBlock
from src.components.upblock import UpBlock
from src.components.outconv import OutConv

from src.components.aspp import ASPP

class UNet(nn.Module):
    """Attention-SE-ASPP-UNet configurable model.

    Examples:

    >>> from src.unet import UNet
    >>> unet = UNet(**config['model'])

    Args:
        - input_channels (int): 
                Number of input channels. Default to 1.
        - output_channels (int): 
                Number of output channels. Default to 1.
        - hidden_channels (list[int]): 
                Number of channels for every hidden layer. Default to [64, 128, 256, 512, 1024].
        - kernel_size (int):
                Size of the convolutional kernels. Default to 3.
        - fn_activation_type (str):
                Activation function used in the convolutions.
                Supported values are 'ReLU' or 'Sigmoid'. Default to 'ReLU'.
        - padding (int):
                Padding size added to all four sides of the input. Default to 1.
        - padding_mode (str):
                Mode of the padding.
                Supported values are 'zeros', 'reflect', 'replicate', 'circular'. Default to 'zeros'.
        - pooling_mode (str):
                Method used to decrease the spatial dimensions of the image in the encoding path.
                Supported values are 'Conv' for Conv2d, 'MaxPool' or 'AvgPool'. Default to 'MaxPool'.
        - unpooling_method (str):
                Method used to increase the spatial dimensions in the decoding path.
                Supported values are 'Upsample' or 'ConvTranspose'. Default to 'Upsample'.
        - unpooling_mode (str):
                Interpolation mode for the unpooling layer (if Upsample is used).
                Supported values are 'nearest', 'linear', 'bilinear', 'bicubic', 'trilinear'. Default to 'bilinear'.
        - dilation (int):
                Spacing between kernel elements for the standard convolutions. Default to 1.
        - stride (int):
                Stride of the convolutions. Default to 1.
        - dropout (list[float]): 
                Dropout probabilities applied after the double convolutions at each depth level. 
                Must match the length of hidden_channels if it's a list. 
                Set to None or 0.0 to disable. Default to 0.0.
        - batchnorm (bool):
                If True, applies Batch Normalization after each convolution. Default to False.
        - sigmoid_at_end (bool):
                If True, applies a Sigmoid activation to the final output (useful for binary segmentation). Default to False.
        - use_se (bool):
                If True, integrates Squeeze-and-Excitation (SE) blocks for channel attention. Default to False.
        - se_reduction (int):
                Reduction ratio for the Squeeze-and-Excitation blocks. Default to 16.
        - use_ag (bool):
                If True, integrates Attention Gates (AG) in the decoding path for spatial attention. Default to False.
        - ag_channels (int):
                Number of intermediate compute channels inside the Attention Gates. Default to 16.
        - use_aspp (bool):
                If True, inserts an Atrous Spatial Pyramid Pooling (ASPP) module at the bottleneck. Default to False.
        - aspp_context_layers_size (list[int]):
                List of dilation rates for the parallel branches of the ASPP module. Default to [3, 6, 9].
        - aspp_context_channels_reduction (int):
                Reduction factor applied to the intermediate channels inside the ASPP module to save memory. Default to 4.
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
                 dropout:list[float]=0.0,
                 batchnorm:bool=False,
                 sigmoid_at_end:bool=False,
                 use_se:bool=False,
                 se_reduction:int=16,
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
        
        # dropout
        if isinstance(dropout, float):
            dropout = [dropout] * len(hidden_channels)
        elif dropout is None:
            dropout = [0.0] * len(hidden_channels)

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
            dropout=dropout[0],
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
                dropout=dropout[i+1],
                use_se=use_se,
                se_reduction=se_reduction
            ) for i in range(len(hidden_channels) - 1)
        ])

        if use_aspp:
            self.contextblock = ASPP(
                in_channels=hidden_channels[-1], 
                mid_channels=hidden_channels[-1] // aspp_context_channels_reduction, 
                context_layers=aspp_context_layers_size,
                dropout=dropout[-1]
                )
        else:
            self.contextblock = nn.Identity()

        self.ups = nn.ModuleList([
            UpBlock(
                in_channels=hidden_channels[i],
                out_channels=hidden_channels[i-1],
                unpooling_method=unpooling_method,
                unpooling_mode=unpooling_mode,
                fn_activation_type=fn_activation_type,
                padding=padding,
                padding_mode=padding_mode,
                dilation=dilation,
                stride=stride,
                batchnorm=batchnorm,
                dropout=dropout[i-1],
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
            
        
        





