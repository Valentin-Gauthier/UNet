import torch.nn as nn
import torch.nn.functional as F

class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight:float=0.5, dice_weight:float=0.5, smooth:float=1e-6):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth

    def forward(self, preds, targets):
        preds_flat = preds.view(-1)
        targets_flat = targets.view(-1)

        bce = F.binary_cross_entropy(preds_flat, targets_flat)

        intersection = (preds_flat * targets_flat).sum()
        dice_loss = 1 - (2.0 * intersection + self.smooth) / (preds_flat.sum() + targets_flat.sum() + self.smooth)

        return self.bce_weight * bce + self.dice_weight * dice_loss


def get_criterion(config:dict):
    """
    """
    criterion_config = config["training"]["criterion"]
    name = criterion_config["name"]

    if name == "BCE":
        return nn.BCELoss()
    
    elif name == "BCEWithLogitsLoss":
        return nn.BCEWithLogitsLoss()
    
    elif name == "BCEDiceLoss":
        return BCEDiceLoss(
            bce_weight=criterion_config["bce_weight"],
            dice_weight=criterion_config["dice_weight"],
            smooth=criterion_config["smooth"]
        )
    
    elif name == "FocalLoss":
        pass # TODO : focal loss

    else:
        raise ValueError(f"Provided criterion ({name}) isn't recognied")
