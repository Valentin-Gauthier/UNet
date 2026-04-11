[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?logo=PyTorch&logoColor=white)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/python-3.12+-green.svg)](https://www.python.org/downloads/)

# Attention-SE-ASPP-UNet

A highly configurable U-Net architecture built with PyTorch. 

---

## Architecture

This model integrates several advanced mechanisms to improve standard U-Net performance:
* **Attention Gates (AG):** Spatial attention in the decoding path to focus on target structures.
* **Squeeze-and-Excitation (SE):** Channel attention to highlight important feature maps.
* **ASPP (Atrous Spatial Pyramid Pooling):** Multi-scale contextual understanding at the bottleneck.

![Schéma de l'architecture Attention-SE-ASPP-UNet](assets/unet_architecture.jpg)

---

## Installation

```bash
git clone https://github.com/Valentin-Gauthier/Attention-SE-ASPP-UNet.git
cd Attention-SE-ASPP-UNet

# Create and activate your virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate

# Install the requirements
pip install -r requirements.txt
```

---

## Quick Start

Instantiating the model is straightforward and fully configurable via the YAML configuration file:

```python
import torch
import yaml
from src.unet import UNet

# Load configuration
with open("configs/unet_config.yaml", 'r', encoding="utf-8") as f:
    config = yaml.safe_load(f)

# Initialize the model
unet = UNet(**config["model"])
```

---

## Training (Distributed Data Parallel)
This project is optimized for multi-GPU training using PyTorch's ```torchrun```. Even if you only have 1 GPU, ```torchrun``` is the standard and recommended way to launch the training script. Ensure your paths and hyperparameters are correctly set in your configuration file, then run from the root directory:

```python
# For a single node with 1 GPU:
torchrun --standalone --nproc_per_node=1 -m src.unet.train

# For a single node with multiple GPUs (e.g., 4):
torchrun --standalone --nproc_per_node=4 -m src.unet.train
```
Note for Windows users: DDP is natively optimized for Linux/WSL using the nccl backend. If you need to run tests on native Windows, you can override the backend by adding the --backend gloo argument.

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
