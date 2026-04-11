import yaml
import argparse
from src.unet.unet import UNet

def main(
        config_path:str,
):
    """
    Train the U-Net model.

    Args:
        - config_path (str):
                Path of the yaml unet config file.
    """

    # load UNet config
    with open(config_path, 'r', encoding="utf-8") as f:
        config = yaml.safe_load(f)





    model = UNet(**config["model"])
    print(model)






if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Training U-Net model.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/unet_config.yaml",
        help="Path for the unet yaml config file."
    )

    args = parser.parse_args()

    main(config_path=args.config)