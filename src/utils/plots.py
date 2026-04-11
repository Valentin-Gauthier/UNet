import os
import matplotlib.pyplot as plt
import torch
import torchvision



def save_learning_curves(train_losses, val_losses, save_dir):
    """
    """
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train Loss', color='blue')
    plt.plot(val_losses, label='Validation Loss', color='orange')

    plt.title('Learning Curves', fontsize=14, fontweight='bold')
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(f"{save_dir}/learning_curves.png", bbox_inches='tight', dpi=300)


def save_prediction_image(model, image, true_mask, epoch, save_dir, local_rank, writer=None):
    """
    Sauvegarde une prediction du model.
    """
    model.eval()
    
    with torch.no_grad():
        image = image.to(local_rank)
        pred_mask = model(image)
    
        image_cpu = image.cpu().squeeze().numpy()
        true_mask_cpu = true_mask.cpu().squeeze().numpy()
        pred_probs_cpu = pred_mask.cpu().squeeze().numpy()
        pred_bin_cpu = (pred_probs_cpu > 0.5).astype(float)

    plt.figure(figsize=(20, 5))
    
    plt.subplot(1, 4, 1)
    plt.title("Image")
    plt.imshow(image_cpu)
    plt.axis('off')
    
    plt.subplot(1, 4, 2)
    plt.title("Mask")
    plt.imshow(true_mask_cpu)
    plt.axis('off')
    
    plt.subplot(1, 4, 3)
    plt.title(f"Proba (Epoch {epoch})")
    plt.imshow(pred_probs_cpu, cmap='viridis', vmin=0, vmax=1) 
    plt.axis('off')

    plt.subplot(1, 4, 4)
    plt.title(f"Mask pred")
    plt.imshow(pred_bin_cpu, cmap='viridis') 
    plt.axis('off')
    
    os.makedirs(f"{save_dir}/predictions", exist_ok=True)
    plt.savefig(f"{save_dir}/predictions/pred_epoch_{epoch:03d}.png", bbox_inches='tight')
    plt.close()

    # envoie de l'image sur tensorboard
    if writer is not None:
        # recuperer les tenseurs sans la dimension du Batch
        img_tensor = image[0].cpu()
        mask_tensor = true_mask[0].cpu()
        prob_tensor = pred_mask[0].cpu()
        bin_tensor = (pred_mask[0] > 0.5).float().cpu()

        # normaliser pour l'affichage
        img_min, img_max = img_tensor.min(), img_tensor.max()
        img_norm = (img_tensor - img_min) / (img_max - img_min + 1e-8)

        grid = torchvision.utils.make_grid([img_norm, mask_tensor, prob_tensor, bin_tensor], nrow=4)
        writer.add_image('Evolution/Image_vs_Mask_vs_PredProba_vs_PredBin', grid, epoch)
    
    model.train()