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
    assert out.max() > 1.0  
    assert out.min() > 0.0
