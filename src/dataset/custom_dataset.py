import pandas as pd
import os
from glob import glob
import torch
import torch.nn as nn
from torchvision import tv_tensors
from torchvision.transforms import v2
import rasterio
from rasterio.windows import Window
import numpy as np

from sklearn.model_selection import train_test_split


def remove_nan(image):
    image[np.isnan(image)] = np.nanmean(image)
    return image

def clean_mask(mask):
    mask[mask == -9999] = 0
    return mask

def normalize_data(data):
    return (data - np.min(data)) / (np.max(data) - np.min(data))


def compute_metrics(pred, target, epsilon=1e-6):
    """
    Compute : 
        - Accuracy
        - Intersection over Union :
        - Recall 
    """
    # convert image/mask to boolean
    pred = pred.bool()
    target = target.bool()

    TP = (pred & target).sum().float()
    FP = (pred & ~target).sum().float()
    TN = (~pred & ~target).sum().float()
    FN = (~pred & target).sum().float()

    accuracy = 100 * (TP + TN) / (TP + FP + TN + FN + epsilon)
    iou = 100 * TP / (TP + FP + FN + epsilon)
    recall = 100 * TP / (TP + FN + epsilon)

    return accuracy.item(), iou.item(), recall.item()



def open_rasterio_dataset(df:pd.DataFrame, 
                          data_path:str, 
                          masks_path:str, 
                          window_size:tuple[int]=(256, 256),
                          stride:tuple[int]=(128, 128)
                          ) -> pd.DataFrame:
    """
    """
    crops_list = []

    h_size, w_size = window_size
    h_stride, w_stride = stride

    for idx, row in df.iterrows():
        img_path = os.path.join(data_path, row["filename"])
        with rasterio.open(img_path) as f:
            H = f.height
            W = f.width

        for y in range(0, (H - h_size + 1), h_stride):
            for x in range(0, (W - w_size + 1), w_stride):
                crops_list.append({
                    "filename" : row["filename"],
                    "y_origin" : y,
                    "x_origin": x
                })

    crops_df = pd.DataFrame(crops_list)
    return crops_df


def split_dataset(df:pd.DataFrame, train_val_test:tuple[int]=(0.8, 0.1, 0.1), random_seed:int=42): 
    """
    Split dataframe into training | validation | test.
    """

    train_df, temp_df = train_test_split(df, train_size=train_val_test[0], random_state=random_seed)
    if train_val_test[2] > 0:
        relative_test_ratio = train_val_test[2] / (train_val_test[1] + train_val_test[2])
        
        val_df, test_df = train_test_split(temp_df, test_size=relative_test_ratio, random_state=random_seed)
    else:
        val_df = temp_df
        test_df = pd.DataFrame(columns=df.columns)
    print(f"Dataset split into (Train {len(train_df)} | Validation {len(val_df)} | Test {len(test_df)})")
    return train_df, val_df, test_df



def get_dataframes(
        data_path:str,
        masks_path:str,
        mode:str="default",
        window_size:tuple=(256, 256),
        stride:tuple=(128, 128),
        train_val_test:tuple=(0.8, 0.1, 0.1),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, torch.utils.data.Dataset]:
    # lister les images present dans le dossier
    data_set = set(f for f in os.listdir(data_path))
    masks_set = set(f for f in os.listdir(masks_path))

    ignored_images = data_set - masks_set
    ignored_masks = masks_set - data_set

    for img in ignored_images:
        print(f"Image {img} removed : mask not found")
    for mask in ignored_masks:
        print(f"Mask {mask} removed : image not found")

    valid_files = list(data_set & masks_set)
    valid_files.sort()

    if len(valid_files) == 0:
        raise ValueError(f"Empty Dataset : Files not founds.")
    
    df = pd.DataFrame({"filename": valid_files})

    if mode == "rasterio":
        df = open_rasterio_dataset(df, data_path, masks_path, window_size, stride)
        TargetDatasetClass = RasterioDataset
    elif mode == "numpy":
        # TargetDatasetClass = NumpyDataset
        pass
    elif mode == "default":
        TargetDatasetClass = CustomDataset
    else:
        raise ValueError(f"Privided mode : {mode} isnt recognized.")
    
    train_df, val_df, test_df = split_dataset(df, train_val_test)

    return train_df, val_df, test_df, TargetDatasetClass


class CustomDataset(torch.utils.data.Dataset):

    def __init__(self,
                 data_df:pd.DataFrame,
                 data_path:str,
                 masks_path:str,
                 window_size:tuple[int]=(256, 256),
                 data_augmentation:bool=False,
                 ):
        super().__init__()
        self.data_df = data_df
        self.data_path = data_path
        self.masks_path = masks_path
        self.window_size = window_size
        self.data_augmentation = data_augmentation

        self.length = len(self.data_df)


    def __len__(self):
        return self.length
    
    def _load_files(self, idx:int):
        raise NotImplementedError(f"Need to be implemented in the child function")

    def __getitem__(self, idx):
        image, mask = self._load_files(idx)

        if self.data_augmentation:
            transformations_list = [
                v2.RandomResizedCrop(size=(self.window_size), antialias=True),
                v2.RandomPhotometricDistort(p=2),
                v2.RandomHorizontalFlip(p=1),
                v2.RandomRotation(180),
            ]
            transformations = v2.RandomApply(transformations_list, p=0.7)
            image, mask = transformations(image, mask)

        return image, mask


class RasterioDataset(CustomDataset):
    def _load_files(self, idx):

        row = self.data_df.iloc[idx]
        filename = row["filename"]
        x_origin = row["x_origin"]        
        y_origin = row["y_origin"]  

        img_path = os.path.join(self.data_path, filename)
        mask_path = os.path.join(self.masks_path, filename)

        w = Window(col_off=x_origin, row_off=y_origin, width=self.window_size[1], height=self.window_size[0])

        with rasterio.open(img_path) as src:
            image = src.read([1], window=w)
            image = remove_nan(image)
            image = normalize_data(image)
            image = torch.from_numpy(image)
            image = tv_tensors.Image(image)

        with rasterio.open(mask_path) as src:
            mask = src.read([1], window=w)
            mask = clean_mask(mask)
            mask = torch.from_numpy(mask)
            mask = tv_tensors.Mask(mask)

        return image, mask