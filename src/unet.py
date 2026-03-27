
import torch
import torch.nn.functional as nn

class UNet:
    """
    Implementing a UNet
    """
    def __init__(self,
                 input_channels:int=1,
                 output_channels:int=1,
                 hidden_channels:list[int]=[64, 128, 256],
                 kernel_size:int=3, 
                 padding:int=1,
                 stride:int=1,
                 dropout:bool=False,
                 batchnorm:bool=False,
                 ):
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.hidden_channels = hidden_channels
        


