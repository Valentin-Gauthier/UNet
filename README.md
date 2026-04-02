[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?logo=PyTorch&logoColor=white)](https://pytorch.org/)

# Attention-SE-ASPP-UNet

A highly configurable U-Net architecture built with PyTorch. 

[À COMPLÉTER : Rédige ici 2 ou 3 phrases expliquant le but de ton projet. Par exemple : "Ce modèle a été conçu pour la segmentation sémantique d'images médicales..."]

---

## Architecture

This model integrates several advanced mechanisms to improve standard U-Net performance:
* **Attention Gates (AG):** Spatial attention in the decoding path to focus on target structures.
* **Squeeze-and-Excitation (SE):** Channel attention to highlight important feature maps.
* **ASPP (Atrous Spatial Pyramid Pooling):** Multi-scale contextual understanding at the bottleneck.

![Schéma de l'architecture Attention-SE-ASPP-UNet](assets/unet_architecture.jpg)

---

## Installation

[À COMPLÉTER : Explique comment installer ton projet et ses dépendances]

```bash
git clone [https://github.com/TonPseudo/TonProjet.git](https://github.com/TonPseudo/TonProjet.git)
cd TonProjet
pip install -r requirements.txt
```

---

## Quick Start

Instantiating the model is straightforward and fully configurable:

```python
import torch
import yaml

from src.unet import UNet

with open("src/unet_config.yaml", 'r', encoding="utf-8") as f:
    config = yaml.safe_load(f)

unet = UNet(**config["model"])
```

---

## Dataset & Training

[À COMPLÉTER : Décris ici le jeu de données que tu utilises, son format, et comment lancer le script d'entraînement (ex: `python train.py`)]

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.