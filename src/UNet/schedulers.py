import torch
from torch.optim.lr_scheduler import LRScheduler

def get_scheduler(
        config:dict,
        optimizer:torch.optim.Optimizer,
        steps_per_epoch:int=None
) -> LRScheduler | None:
    """
    """
    scheduler_config = config["training"].get("scheduler", {})
    name = scheduler_config.get("name", None)

    if name == "ReduceLROnPlateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=scheduler_config["factor"],
            patience=scheduler_config["patience"],
            min_lr=float(scheduler_config["min_lr"])
        )
    elif name == "OneCycleLR":
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=config["training"]["optimizer"]["learning_rate"],
            steps_per_epoch=steps_per_epoch,
            epochs=config["training"]["epochs"]
        )    
    elif name == "CosineAnnealingLR":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config["training"]["epochs"],
            eta_min=float(scheduler_config["min_lr"])
        )
    elif name == "CosineAnnealingWarmRestarts":
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=scheduler_config["T_0"],
            T_mult=scheduler_config["T_mult"],
            eta_min=float(scheduler_config["min_lr"])
        )
    elif name in ["None", None]:
        return None
    else:
        raise ValueError(f"Provided scheduler ({name}) isn't recognized.")