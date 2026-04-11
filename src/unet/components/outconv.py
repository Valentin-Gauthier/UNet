import torch.nn as nn

class OutConv(nn.Module):
    """
    (conv 1x1) 
    """
    def __init__(self, in_channels:int, out_channels:int):
        super().__init__()

        self.block = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            )

    def forward(self, x):
        return self.block(x)