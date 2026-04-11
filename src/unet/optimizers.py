import torch

def get_optimizer(
        config:dict,
        model_parameters,
) -> torch.optim.Optimizer:
    """
    """
    optimizer_config = config["training"]["optimizer"]
    name = optimizer_config["name"]

    if name == "Adam":
        return torch.optim.Adam(
            model_parameters, 
            lr=optimizer_config["learning_rate"],
            weight_decay=optimizer_config["weight_decay"]
            )
    elif name == "SGD":
        return torch.optim.SGD(
            model_parameters, 
            lr=optimizer_config["learning_rate"],
            weight_decay=optimizer_config["weight_decay"]
            )
    elif name == "RMSProp":
        return torch.optim.RMSprop(
            model_parameters, 
            lr=optimizer_config["learning_rate"],
            weight_decay=optimizer_config["weight_decay"]
            )
    elif name == "Adagrad":
        return torch.optim.Adagrad(
            model_parameters, 
            lr=optimizer_config["learning_rate"],
            weight_decay=optimizer_config["weight_decay"]
            )
    elif name == "AdamW":
        return torch.optim.AdamW(
            model_parameters, 
            lr=optimizer_config["learning_rate"], 
            weight_decay=optimizer_config["weight_decay"]
            )
    else:
        raise ValueError(f"Provided optimizer ({name}) isn't recognized.")