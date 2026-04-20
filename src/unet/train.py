import os
import glob
import yaml
import torch
import shutil
import argparse
import torch.distributed as dist
from torch.utils.tensorboard import SummaryWriter
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from src.unet import UNet, get_optimizer, get_criterion, get_scheduler, train_one_epoch, validate_one_epoch
from src.dataset import get_dataframes
from src.utils import save_learning_curves, save_prediction_image



def setup_ddp(nvidia_protocol:str="nccl"):
    dist.init_process_group(backend=nvidia_protocol)
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank

def cleanup_ddp():
    dist.destroy_process_group()


def build_dataloaders(config:dict):
    """
    """
    train_df, val_df, test_df, DatasetClass = get_dataframes(
        data_path=config["paths"]["images"],
        masks_path=config["paths"]["masks"],
        mode=config["dataset"]["mode"],
        window_size=config["dataset"]["window_size"],
        stride=config["dataset"]["stride"],
        train_val_test=(config["dataset"]["train_size"], config["dataset"]["val_size"], config["dataset"]["test_size"]),
    )

    train_dataset = DatasetClass(
        data_df=train_df.reset_index(drop=True),
        data_path=config["paths"]["images"],
        masks_path=config["paths"]["masks"],
        window_size=config["dataset"]["window_size"],
        data_augmentation=True
    )

    val_dataset = DatasetClass(
        data_df=val_df.reset_index(drop=True),
        data_path=config["paths"]["images"],
        masks_path=config["paths"]["masks"],
        window_size=config["dataset"]["window_size"],
        data_augmentation=True
    )

    test_dataset = DatasetClass(
        data_df=test_df.reset_index(drop=True),
        data_path=config["paths"]["images"],
        masks_path=config["paths"]["masks"],
        window_size=config["dataset"]["window_size"],
        data_augmentation=True
    )

    # Sampler & Loaders
    bs = config["training"]["batch_size"]
    nw = config["training"]["num_workers"]

    train_sampler = DistributedSampler(train_dataset, shuffle=True, drop_last=True)
    val_sampler = DistributedSampler(val_dataset, shuffle=False, drop_last=False)
    test_sampler = DistributedSampler(test_dataset, shuffle=False, drop_last=False)

    train_loader = DataLoader(train_dataset, batch_size=bs, sampler=train_sampler, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=bs, sampler=val_sampler, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=bs, sampler=test_sampler, pin_memory=True)

    return (train_loader, val_loader, test_loader), (train_sampler, val_sampler, test_sampler), len(test_df)


def build_model(config, local_rank, step_per_epoch):
    model = UNet(**config["model"]).to(local_rank)
    if config["model"]["batchnorm"]:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    
    model = DDP(model, device_ids=[local_rank])
    params_to_optimize = filter(lambda p: p.requires_grad, model.parameters())

    optimizer = get_optimizer(config, params_to_optimize)
    criterion = get_criterion(config)
    scheduler = get_scheduler(config, optimizer=optimizer, steps_per_epoch=step_per_epoch)

    return model, optimizer, criterion, scheduler

def main(config_path:str, nvidia_protocol:str):
    """
    Train the U-Net model.

    Args:
        - config_path (str):
                Path of the yaml unet config file.
    """
    local_rank = setup_ddp(nvidia_protocol)
    is_master = (local_rank == 0)
    
    # load UNet config
    with open(config_path, 'r', encoding="utf-8") as f:
        config = yaml.safe_load(f)

    save_dir = f'{config["paths"]["save_dir"]}/{config["paths"]["folder_name"]}'
    writer = None

    if is_master:
        print(f"Start training on {dist.get_world_size()} GPUs.")
        os.makedirs(save_dir, exist_ok=True)
        shutil.copy(config_path, f"{save_dir}/config.yaml")
        writer = SummaryWriter(log_dir=save_dir)

    # init data
    loaders, samplers, test_size = build_dataloaders(config)
    train_loader, val_loader, test_loader = loaders
    train_sampler, val_sampler, test_sampler = samplers

    # init model
    model, optimizer, criterion, scheduler = build_model(config, local_rank, len(train_loader))

    epochs = config["training"]["epochs"]
    patience = config["training"]["early_stopping"]
    save_step = config["training"]["save_step"]
    best_val_loss = float("inf")
    epochs_no_improve = 0
    train_loss_history, val_loss_history = [], []

    if is_master:
        batch_images, batch_masks = next(iter(val_loader))
        fixed_image, fixed_mask = batch_images[0:1], batch_masks[0:1]
    
    # training loop
    for epoch in range(1, epochs + 1):
        train_sampler.set_epoch(epoch)
        val_sampler.set_epoch(epoch)

        # train 1 epoch
        current_train_loss = train_one_epoch(
            model=model,
            data_loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            local_rank=local_rank,
            is_master=is_master,
            epoch=epoch,
            scheduler=scheduler,
        )

        # validate 1 epoch
        current_val_loss, val_acc, val_iou, val_rec = validate_one_epoch(
            model=model,
            data_loader=val_loader,
            criterion=criterion,
            local_rank=local_rank,
            is_master=is_master,
            epoch=epoch,
            threshold=config["training"]["validation"]["threshold"]
        )

        if is_master:
            train_loss_history.append(current_train_loss)
            val_loss_history.append(current_val_loss)
            print(f"Epoch {epoch:03d} | Train : {current_train_loss:.4f} | Val : {current_val_loss:.4f} | Accuracy : {val_acc:.2f} | IoU : {val_iou:.2f} | Recall : {val_rec:.2f}")

            writer.add_scalar("Loss/Train", current_train_loss, epoch)
            writer.add_scalar("Loss/Validation", current_val_loss, epoch)
            writer.add_scalar("Hyperparameters/LearningRate", optimizer.param_groups[0]["lr"], epoch)
            writer.add_scalar('Metrics/Accuracy', val_acc, epoch)
            writer.add_scalar('Metrics/IoU', val_iou, epoch)
            writer.add_scalar('Metrics/Recall', val_rec, epoch)

            if current_val_loss < best_val_loss:
                best_val_loss = current_val_loss
                epochs_no_improve = 0
                torch.save(model.module.state_dict(), f"{save_dir}/best_model.pth")
            else:
                epochs_no_improve += 1

            if (epoch % save_step == 0) or (epoch == epochs):
                torch.save(model.module.state_dict(), f"{save_dir}/checkpoint_{epoch:03d}.pth")
                checkpoints = glob.glob(f"{save_dir}/checkpoint_*.pth")
                checkpoints.sort()

                while len(checkpoints) > config["training"]["save_n_checkpoints"]:
                    oldest = checkpoints.pop()
                    os.remove(oldest)

                save_prediction_image(
                    model=model,
                    image=fixed_image,
                    true_mask=fixed_mask,
                    epoch=epoch,
                    save_dir=save_dir,
                    local_rank=local_rank,
                    writer=writer
                )

        # Update Scheduler
        if scheduler:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(current_val_loss)
            elif not isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR):
                scheduler.step()

        # Early Stopping
        stop_training = torch.tensor(1 if epochs_no_improve >= patience else 0).to(local_rank)
        dist.broadcast(stop_training, src=0)
        if stop_training.item() == 1:
            if is_master:
                print(f"EARLY STOPPING")
                break

    if is_master:
        save_learning_curves(
            train_losses=train_loss_history,
            val_losses=val_loss_history,
            save_dir=save_dir
        )

    dist.barrier()

    # Test
    if test_size > 0:
        if is_master:
            print(f"Starting Test on {test_size} images.")
        
        best_model_path = f"{save_dir}/best_model.pth"
        model.module.load_state_dict(torch.load(best_model_path, map_location={"cuda:%d" % 0: "cuda:%d" % local_rank}))

        test_loss, test_acc, test_iou, test_rec = validate_one_epoch(
            model=model,
            data_loader=test_loader,
            criterion=criterion,
            local_rank=local_rank,
            is_master=is_master,
            epoch=0,
            threshold=config["training"]["validation"]["threshold"]
        )

        if is_master:
            train_size = len(train_loader.dataset)
            val_size = len(val_loader.dataset)

            print(f"Final results from best model : \n")
            print(f"Test Loss               : {test_loss:.4f}") 
            print(f"Test Accuracy           : {test_acc:.2f}")   
            print(f"Test IoU                : {test_iou:.2f}")   
            print(f"Test Recall             : {test_rec:.2f}")        

            writer.add_scalar("Test/Loss", test_loss, 0)
            writer.add_scalar('Test/Accuracy', test_acc, 0)
            writer.add_scalar('Test/Quality', test_iou, 0)
            writer.add_scalar('Test/Recall', test_rec, 0)

            with open(f"{save_dir}/results.txt", 'w', encoding="utf-8") as f:
                f.write(f"Training on {train_size} images.\n")
                f.write(f"Evaluate on {val_size} images.\n")
                f.write(f"Test on {test_size} images.\n")
                f.write(f"Test Loss: {test_loss:.4f}\nAccuracy: {test_acc:.2f}\nIoU: {test_iou:.2f}\nRecall: {test_rec:.2f}\n")

            writer.flush()
            writer.close()

    cleanup_ddp()




if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Training U-Net model.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/unet_config.yaml",
        help="Path for the unet yaml config file."
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="nccl",
        help="nvidia protocol (nccl for Linux/WLS | gloo for Windows)"
    )

    args = parser.parse_args()

    if args.backend == "gloo":
        os.environ["USE_LIBUV"] = "0"

    main(config_path=args.config, nvidia_protocol=args.backend)

