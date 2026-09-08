import pytest
import numpy as np
import torch
from src.dataset import apply_clahe, get_train_transforms, get_val_transforms, BoneXRayDataset, CLASS_NAMES

def test_clahe_output_shape():
    dummy_bgr = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
    out = apply_clahe(dummy_bgr)
    assert out.shape == dummy_bgr.shape

def test_train_transforms():
    dummy_np = np.full((300, 300, 3), 128, dtype=np.uint8)
    transform = get_train_transforms()
    out = transform(image=dummy_np)['image']
    assert isinstance(out, torch.Tensor)
    assert out.shape == (3, 224, 224)

def test_val_transforms():
    dummy_np = np.full((300, 300, 3), 128, dtype=np.uint8)
    transform = get_val_transforms()
    out = transform(image=dummy_np)['image']
    assert isinstance(out, torch.Tensor)
    assert out.shape == (3, 224, 224)

def test_dataset_empty_dir(tmp_path):
    for cls in CLASS_NAMES:
        (tmp_path / cls).mkdir(parents=True, exist_ok=True)
    dataset = BoneXRayDataset(str(tmp_path), transform=get_val_transforms())
    assert len(dataset) == 0

def test_normalization_range():
    dummy_np = np.full((300, 300, 3), 255, dtype=np.uint8)
    transform = get_val_transforms()
    out = transform(image=dummy_np)['image']
    # ImageNet normalization: (pixel/255 - mean) / std
    # For all-white (255): (1.0 - 0.485) / 0.229 ≈ 2.25 (positive, > 1.0)
    assert out.max() > 1.0
    
    # Test with dark pixels - should produce negative values after normalization
    dark_np = np.zeros((300, 300, 3), dtype=np.uint8)
    out_dark = transform(image=dark_np)['image']
    assert out_dark.min() < 0.0  # (0 - mean) / std is negative

