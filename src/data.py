import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from .config import Config

def get_data_transforms():
    # Data augmentation for training
    # Normalization for validation
    return {
        'train': transforms.Compose([
            transforms.RandomResizedCrop(Config.IMG_SIZE),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(Config.IMG_SIZE),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

def get_dataloaders():
    data_transforms = get_data_transforms()
    data_dir = os.path.join(Config.DATA_DIR, 'hymenoptera_data')
    
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Data not found at {data_dir}. Please run 'python -m src.download_data' to download the dataset.")
    
    image_datasets = {x: datasets.ImageFolder(os.path.join(data_dir, x),
                                              data_transforms[x])
                      for x in ['train', 'val']}
    
    dataloaders = {x: DataLoader(image_datasets[x], batch_size=Config.BATCH_SIZE,
                                 shuffle=True, num_workers=4)
                   for x in ['train', 'val']}
    
    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
    class_names = image_datasets['train'].classes
    
    return dataloaders, dataset_sizes, class_names
