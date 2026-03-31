import torch
import torch.nn as nn
from collections import OrderedDict

from src.components.doubleconv import DoubleConv

class UNet(nn.Module):
    """
    Implementing a UNet
    """
    def __init__(self,
                 input_channels:int=1,
                 output_channels:int=1,
                 hidden_channels:list[int]=[64, 128, 256, 512, 1024],
                 kernel_size:int=3, 
                 padding:int=1,
                 padding_mode:str="zeros",
                 dilation:int=1,
                 stride:int=1,
                 dropout:bool=False,
                 batchnorm:bool=False,
                 use_se:bool=False,
                 use_ag:bool=False,
                 use_aspp:bool=False
                 ):
        super().__init__()
        
        # check if there is pb between padding and kernel_size (we want to keep image size)
        if padding != kernel_size // 2:
            raise ValueError(f"Dimensional conflict between kernel_size and padding."
                             f"Padding must be equal to {kernel_size // 2} for kernel_size of {kernel_size}."
                             f"Padding provided : {padding}")
        
        self.conv = DoubleConv(input_channels, output_channels, hidden_channels[0], kernel_size, padding, padding_mode, dilation, stride, batchnorm, dropout)


    def forward(self, x):

        x = self.conv(x)
        downblock_outputs = []





