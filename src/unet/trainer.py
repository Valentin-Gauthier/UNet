import torch
import torch.distributed as dist
from tqdm import tqdm

from src.dataset import compute_metrics

def train_one_epoch(
        model,
        data_loader, 
        optimizer,
        criterion,
        local_rank:int,
        is_master:bool,
        epoch:int,
        scheduler=None,
) -> float:
    """
    """
    model.train()
    running_loss = 0.0

    if is_master:
        iterator = tqdm(data_loader, desc=f"Training epoch : {epoch}")
    else:
        iterator = data_loader

    for image, mask in iterator:
        
        # send data on GPU
        image = image.to(local_rank, dtype=torch.float32)
        mask = mask.to(local_rank, dtype=torch.float32)

        # prediction
        pred = model(image)
        loss = criterion(pred, mask)

        # backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        if scheduler is not None and isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR):
            scheduler.step()

    return running_loss / len(data_loader)



def validate_one_epoch(
        model,
        data_loader,
        criterion,
        local_rank:int,
        is_master:bool,
        epoch:int,
        threshold:float=0.5,
) -> tuple[float, float, float, float]:
    model.eval()

    running_loss = 0.0
    running_acc = 0.0
    running_qual = 0.0
    running_rec = 0.0

    if is_master:
        iterator = tqdm(data_loader, desc=f"Validating epoch {epoch}")
    else:
        iterator = data_loader

    with torch.no_grad():
        for image, mask in iterator:
            # send data on GPU
            image = image.to(local_rank, dtype=torch.float32)
            mask = mask.to(local_rank, dtype=torch.float32)

            pred = model(image)
            loss = criterion(pred, mask)
            running_loss += loss.item()

            pred_bin = (pred > threshold).float()
            target = mask

            acc, qual, rec = compute_metrics(pred_bin, target)
            running_acc += acc
            running_qual += qual
            running_rec += rec

        num_batchs = len(data_loader)
        local_metrics = torch.tensor([
            running_loss / num_batchs,
            running_acc / num_batchs,
            running_qual / num_batchs,
            running_rec / num_batchs
        ], device=local_rank)

        # sum tensors of all GPUs
        dist.all_reduce(local_metrics, op=dist.ReduceOp.SUM)
        metrics = local_metrics / dist.get_world_size()

        return metrics[0].item(), metrics[1].item(), metrics[2].item(), metrics[3].item()

            