"""
Dataset and data loading module for OrthoAI.
"""
import os
import logging
from typing import Tuple, List, Optional
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2

from src import CLASS_NAMES, IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD

logger = logging.getLogger(__name__)

def apply_clahe(image_bgr: np.ndarray) -> np.ndarray:
    """
    Apply CLAHE contrast enhancement via cv2.
    Converts to LAB, applies CLAHE to L channel with clipLimit=2.0 and tileGridSize=(8,8),
    and converts back to BGR.
    
    Args:
        image_bgr (np.ndarray): Input image in BGR format.
        
    Returns:
        np.ndarray: Enhanced image in BGR format.
    """
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    
    limg = cv2.merge((cl, a, b))
    enhanced_bgr = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    return enhanced_bgr

def get_train_transforms() -> A.Compose:
    """
    Get albumentations composition for training with aspect-ratio preservation.
    
    Returns:
        A.Compose: Training transforms.
    """
    return A.Compose([
        A.LongestMaxSize(max_size=IMG_SIZE),
        A.PadIfNeeded(min_height=IMG_SIZE, min_width=IMG_SIZE, border_mode=cv2.BORDER_REFLECT),
        A.HorizontalFlip(p=0.5),
        A.Affine(translate_percent=(-0.05, 0.05), scale=(0.9, 1.1), rotate=(-15, 15), p=0.5),
        A.RandomBrightnessContrast(p=0.3),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])

def get_val_transforms() -> A.Compose:
    """
    Get albumentations composition for validation with aspect-ratio preservation.
    
    Returns:
        A.Compose: Validation transforms.
    """
    return A.Compose([
        A.LongestMaxSize(max_size=IMG_SIZE),
        A.PadIfNeeded(min_height=IMG_SIZE, min_width=IMG_SIZE, border_mode=cv2.BORDER_REFLECT),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])

class BoneXRayDataset(Dataset):
    """
    Custom Dataset for Bone X-Rays.
    """
    def __init__(self, root_dir: str, transform: Optional[A.Compose] = None):
        """
        Initialize the dataset.
        
        Args:
            root_dir (str): Directory containing subfolders for each class.
            transform (A.Compose, optional): Transforms to apply. Defaults to None.
        """
        self.root_dir = root_dir
        self.transform = transform
        self.samples: List[Tuple[str, int]] = []
        
        counts = {cls: 0 for cls in CLASS_NAMES}
        
        for idx, class_name in enumerate(CLASS_NAMES):
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_dir):
                logger.warning(f"Directory not found for class {class_name}: {class_dir}")
                continue
                
            for fname in os.listdir(class_dir):
                if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.samples.append((os.path.join(class_dir, fname), idx))
                    counts[class_name] += 1
                    
        logger.info(f"Loaded dataset from {root_dir}")
        for cls, count in counts.items():
            logger.info(f"Class {cls}: {count} samples")
            
    def __len__(self) -> int:
        return len(self.samples)
        
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        
        # Read image using cv2
        image_bgr = cv2.imread(img_path)
        if image_bgr is None:
            raise RuntimeError(f"Could not read image: {img_path}")
            
        # Pre-resize if image is excessively large to avoid CPU bottleneck in CLAHE
        h, w = image_bgr.shape[:2]
        if max(h, w) > 512:
            scale = 512.0 / max(h, w)
            image_bgr = cv2.resize(image_bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)

        # Apply CLAHE
        enhanced_bgr = apply_clahe(image_bgr)
        
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)
        
        if self.transform is not None:
            augmented = self.transform(image=image_rgb)
            image_tensor = augmented['image']
        else:
            # Fallback if no transform is provided
            image_tensor = torch.from_numpy(np.ascontiguousarray(image_rgb.transpose(2, 0, 1))).float() / 255.0
            
        return image_tensor, label

def get_dataloaders(data_dir: str, batch_size: int = 32, num_workers: int = 0) -> Tuple[DataLoader, DataLoader]:
    """
    Create DataLoaders for training and validation datasets.
    
    Args:
        data_dir (str): Root directory containing 'train' and 'val' subdirectories.
        batch_size (int): Batch size for DataLoaders. Defaults to 32.
        num_workers (int): Number of workers for data loading. Defaults to 0.
        
    Returns:
        Tuple[DataLoader, DataLoader]: Train and validation DataLoaders.
    """
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'val')
    
    train_transform = get_train_transforms()
    val_transform = get_val_transforms()
    
    train_dataset = BoneXRayDataset(train_dir, transform=train_transform)
    val_dataset = BoneXRayDataset(val_dir, transform=val_transform)
    
    cuda_avail = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers,
        pin_memory=cuda_avail
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=cuda_avail
    )
    
    return train_loader, val_loader
