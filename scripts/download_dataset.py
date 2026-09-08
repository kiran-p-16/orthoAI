"""
Dataset Download and Organization Script for OrthoAI.

Downloads bone X-ray datasets from Kaggle using kagglehub and organizes
them into the required 4-class directory structure with 80/20 train/val split.

Usage:
    python scripts/download_dataset.py --output_dir data
"""
import os
import sys
import argparse
import shutil
import random
import hashlib
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter
import numpy as np


CLASSES = ['Normal', 'Fracture', 'Osteoporosis', 'Bone_Cancer']
VALID_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif'}


def create_directory_structure(output_dir: str) -> None:
    """Create the train/val directory structure for all classes."""
    for split in ['train', 'val']:
        for cls in CLASSES:
            os.makedirs(os.path.join(output_dir, split, cls), exist_ok=True)


def collect_images(directory: str) -> list:
    """Recursively collect all valid image file paths from a directory."""
    images = []
    for root, _, files in os.walk(directory):
        for fname in files:
            if Path(fname).suffix.lower() in VALID_EXTENSIONS:
                images.append(os.path.join(root, fname))
    return images


def copy_images_with_split(
    image_paths: list, 
    output_dir: str, 
    class_name: str, 
    split_ratio: float = 0.8,
    prefix: str = ""
) -> tuple:
    """Copy images to train/val directories with the given split ratio."""
    random.shuffle(image_paths)
    split_idx = int(len(image_paths) * split_ratio)
    train_imgs = image_paths[:split_idx]
    val_imgs = image_paths[split_idx:]
    
    for i, src in enumerate(train_imgs):
        ext = Path(src).suffix
        dst = os.path.join(output_dir, 'train', class_name, f"{prefix}{class_name}_{i:04d}{ext}")
        shutil.copy2(src, dst)
        
    for i, src in enumerate(val_imgs):
        ext = Path(src).suffix
        dst = os.path.join(output_dir, 'val', class_name, f"{prefix}{class_name}_{i:04d}{ext}")
        shutil.copy2(src, dst)
    
    return len(train_imgs), len(val_imgs)


def find_class_dirs(base_path: str, keywords: list, exclude_keywords: list = None) -> list:
    """
    Search for directories matching keywords (case-insensitive).
    Excludes directories matching any of the exclude_keywords.
    Returns list of (directory_path, matched_keyword) tuples.
    """
    matches = []
    exclude_keywords = exclude_keywords or []
    for root, dirs, _ in os.walk(base_path):
        for d in dirs:
            d_lower = d.lower().replace(' ', '').replace('_', '').replace('-', '')
            
            # Check exclusions first (e.g. avoid matching 'not_fractured' as 'fracture')
            excluded = False
            for ex in exclude_keywords:
                ex_lower = ex.lower().replace(' ', '').replace('_', '').replace('-', '')
                if ex_lower in d_lower:
                    excluded = True
                    break
            if excluded:
                continue

            for keyword in keywords:
                k_lower = keyword.lower().replace(' ', '').replace('_', '').replace('-', '')
                if k_lower in d_lower:
                    matches.append((os.path.join(root, d), keyword))
                    break
    return matches


def download_and_organize_kaggle(output_dir: str) -> bool:
    """
    Download datasets from Kaggle using kagglehub and organize them.
    Returns True if at least some data was successfully downloaded.
    """
    try:
        import kagglehub
    except ImportError:
        print("ERROR: kagglehub not installed. Install with: pip install kagglehub")
        return False
    
    success = False
    
    # --- Dataset 1: Bone fracture dataset (Normal + Fracture) ---
    print("\n[1/3] Downloading bone fracture dataset...")
    try:
        fracture_path = kagglehub.dataset_download('pkdarabi/bone-break-classification-image-dataset')
        print(f"  Downloaded to: {fracture_path}")
        
        # Look for normal/fracture directories with negative prefix exclusions
        normal_dirs = find_class_dirs(fracture_path, ['normal', 'not_fractured', 'healthy', 'negative'])
        fracture_dirs = find_class_dirs(
            fracture_path, 
            ['fracture', 'fractured', 'broken', 'positive'], 
            exclude_keywords=['not', 'non', 'un', 'without', 'negative', 'normal']
        )
        
        # Collect normal images
        normal_images = []
        for dir_path, _ in normal_dirs:
            normal_images.extend(collect_images(dir_path))
            
        # Collect fracture images
        fracture_images = []
        for dir_path, _ in fracture_dirs:
            fracture_images.extend(collect_images(dir_path))
        
        if normal_images:
            train_n, val_n = copy_images_with_split(normal_images, output_dir, 'Normal', prefix='frac_')
            print(f"  Normal: {train_n} train, {val_n} val")
            success = True
            
        if fracture_images:
            train_f, val_f = copy_images_with_split(fracture_images, output_dir, 'Fracture', prefix='frac_')
            print(f"  Fracture: {train_f} train, {val_f} val")
            success = True
            
        if not normal_images and not fracture_images:
            # Fallback if specific directory names weren't found
            all_imgs = collect_images(fracture_path)
            if all_imgs:
                half = len(all_imgs) // 2
                normal_batch = all_imgs[:half]
                fracture_batch = all_imgs[half:]
                train_n, val_n = copy_images_with_split(normal_batch, output_dir, 'Normal', prefix='frac_')
                print(f"  Normal (auto-split): {train_n} train, {val_n} val")
                train_f, val_f = copy_images_with_split(fracture_batch, output_dir, 'Fracture', prefix='frac_')
                print(f"  Fracture (auto-split): {train_f} train, {val_f} val")
                success = True
            
    except Exception as e:
        print(f"  WARN: Failed to download fracture dataset: {e}")
    
    # --- Dataset 2: Bone cancer dataset ---
    print("\n[2/3] Downloading bone cancer dataset...")
    try:
        cancer_path = kagglehub.dataset_download('adityamishra2002/bone-cancer-detection')
        print(f"  Downloaded to: {cancer_path}")
        
        cancer_dirs = find_class_dirs(cancer_path, ['cancer', 'malignant', 'tumor', 'positive'])
        cancer_images = []
        for dir_path, _ in cancer_dirs:
            cancer_images.extend(collect_images(dir_path))
        
        if not cancer_images:
            # Fallback: just grab all images
            cancer_images = collect_images(cancer_path)
        
        if cancer_images:
            train_c, val_c = copy_images_with_split(cancer_images, output_dir, 'Bone_Cancer', prefix='cancer_')
            print(f"  Bone Cancer: {train_c} train, {val_c} val")
            success = True
        else:
            print("  WARN: No cancer images found in downloaded dataset")
            
    except Exception as e:
        print(f"  WARN: Failed to download cancer dataset: {e}")
    
    # --- Dataset 3: Osteoporosis dataset ---
    print("\n[3/3] Downloading osteoporosis dataset...")
    try:
        osteo_path = kagglehub.dataset_download('stevepython/osteoporosis-knee-xray-dataset')
        print(f"  Downloaded to: {osteo_path}")
        
        osteo_dirs = find_class_dirs(osteo_path, ['osteoporosis', 'osteoporo'])
        osteo_images = []
        for dir_path, _ in osteo_dirs:
            osteo_images.extend(collect_images(dir_path))
        
        if not osteo_images:
            osteo_images = collect_images(osteo_path)
        
        if osteo_images:
            train_o, val_o = copy_images_with_split(osteo_images, output_dir, 'Osteoporosis', prefix='osteo_')
            print(f"  Osteoporosis: {train_o} train, {val_o} val")
            success = True
        else:
            print("  WARN: No osteoporosis images found in downloaded dataset")
            
    except Exception as e:
        print(f"  WARN: Failed to download osteoporosis dataset: {e}")
    
    return success


def generate_synthetic_dataset(output_dir: str, num_per_class: int = 50) -> None:
    """
    Generate a synthetic dataset with distinct visual patterns per class.
    Used as a fallback when real datasets cannot be downloaded.
    """
    print(f"\nGenerating synthetic dataset ({num_per_class} images per class)...")
    random.seed(42)
    np.random.seed(42)
    
    for cls in CLASSES:
        train_count = int(num_per_class * 0.8)
        
        for i in range(num_per_class):
            split = 'train' if i < train_count else 'val'
            img = _generate_synthetic_xray(cls, i)
            path = os.path.join(output_dir, split, cls, f"synth_{cls}_{i:04d}.png")
            img.save(path)
        
        print(f"  {cls}: {train_count} train, {num_per_class - train_count} val")
    
    print("Synthetic dataset generation complete.")


def _generate_synthetic_xray(class_name: str, seed: int) -> Image.Image:
    """Generate a synthetic X-ray-like image with class-specific patterns."""
    class_offset = int(hashlib.md5(class_name.encode()).hexdigest(), 16) % 10000
    rng = random.Random(seed + class_offset)
    size = 224
    
    # Base grayscale background with noise
    base_val = rng.randint(30, 70)
    arr = np.full((size, size), base_val, dtype=np.uint8)
    noise = np.random.randint(-15, 15, (size, size), dtype=np.int16)
    arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    img = Image.fromarray(arr, mode='L')
    draw = ImageDraw.Draw(img)
    
    # Draw bone-like structure (ellipse)
    cx, cy = size // 2 + rng.randint(-10, 10), size // 2 + rng.randint(-10, 10)
    bone_w, bone_h = rng.randint(50, 80), rng.randint(100, 150)
    draw.ellipse([cx - bone_w, cy - bone_h, cx + bone_w, cy + bone_h], 
                 fill=rng.randint(120, 180), outline=rng.randint(140, 200))
    
    if class_name == 'Fracture':
        # Draw fracture line
        x1, y1 = cx - bone_w + rng.randint(5, 20), cy + rng.randint(-30, 30)
        x2, y2 = cx + bone_w - rng.randint(5, 20), cy + rng.randint(-30, 30)
        draw.line([(x1, y1), (x2, y2)], fill=rng.randint(20, 60), width=rng.randint(2, 4))
        
    elif class_name == 'Osteoporosis':
        # Draw porous spots
        for _ in range(rng.randint(15, 30)):
            px = cx + rng.randint(-bone_w + 10, bone_w - 10)
            py = cy + rng.randint(-bone_h + 10, bone_h - 10)
            r = rng.randint(2, 5)
            draw.ellipse([px - r, py - r, px + r, py + r], fill=rng.randint(40, 80))
            
    elif class_name == 'Bone_Cancer':
        # Draw tumor mass
        tx, ty = cx + rng.randint(-20, 20), cy + rng.randint(-40, 40)
        tr = rng.randint(15, 35)
        draw.ellipse([tx - tr, ty - tr, tx + tr, ty + tr], fill=rng.randint(180, 240))
        # Irregular edges
        for _ in range(8):
            sx = tx + rng.randint(-tr, tr)
            sy = ty + rng.randint(-tr, tr)
            sr = rng.randint(3, 8)
            draw.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=rng.randint(160, 220))
    
    # Normal: just the clean bone structure (no extra markers)
    
    # Apply slight blur for realism
    img = img.filter(ImageFilter.GaussianBlur(radius=1))
    
    # Convert to RGB (3 channel) for compatibility
    img_rgb = Image.merge('RGB', (img, img, img))
    
    return img_rgb


def print_dataset_summary(output_dir: str) -> None:
    """Print a summary of the dataset counts per class and split."""
    print("\n" + "=" * 50)
    print("DATASET SUMMARY")
    print("=" * 50)
    total = 0
    for split in ['train', 'val']:
        print(f"\n  {split.upper()}:")
        for cls in CLASSES:
            cls_dir = os.path.join(output_dir, split, cls)
            count = len([f for f in os.listdir(cls_dir) 
                        if Path(f).suffix.lower() in VALID_EXTENSIONS]) if os.path.exists(cls_dir) else 0
            print(f"    {cls:20s}: {count:5d} images")
            total += count
    print(f"\n  TOTAL: {total} images")
    print("=" * 50)


def main():
    parser = argparse.ArgumentParser(
        description="Download and organize bone X-ray datasets for OrthoAI training"
    )
    parser.add_argument(
        "--output_dir", 
        type=str, 
        default="data",
        help="Output directory for organized dataset (default: data)"
    )
    parser.add_argument(
        "--synthetic_only",
        action="store_true",
        help="Skip Kaggle download and generate synthetic dataset only"
    )
    parser.add_argument(
        "--num_synthetic",
        type=int,
        default=50,
        help="Number of synthetic images per class (default: 50)"
    )
    args = parser.parse_args()
    
    output_dir = args.output_dir
    print("OrthoAI Dataset Preparation")
    print("-" * 40)
    
    create_directory_structure(output_dir)
    
    if args.synthetic_only:
        generate_synthetic_dataset(output_dir, args.num_synthetic)
    else:
        success = download_and_organize_kaggle(output_dir)
        
        # Verify that every class has at least 1 image in train and val; fill gaps if needed
        missing_classes = []
        for cls in CLASSES:
            train_dir = os.path.join(output_dir, 'train', cls)
            if not os.path.exists(train_dir) or len(os.listdir(train_dir)) == 0:
                missing_classes.append(cls)
                
        if not success:
            print("\nKaggle download failed. Generating complete synthetic fallback dataset...")
            generate_synthetic_dataset(output_dir, args.num_synthetic)
        elif missing_classes:
            print(f"\nSome classes had no data downloaded: {missing_classes}")
            print(f"Generating synthetic fallback for missing classes ({args.num_synthetic} images each)...")
            train_count = int(args.num_synthetic * 0.8)
            for cls in missing_classes:
                for i in range(args.num_synthetic):
                    split = 'train' if i < train_count else 'val'
                    img = _generate_synthetic_xray(cls, i)
                    path = os.path.join(output_dir, split, cls, f"synth_{cls}_{i:04d}.png")
                    img.save(path)
                print(f"  {cls}: {train_count} train, {args.num_synthetic - train_count} val (synthetic)")
    
    print_dataset_summary(output_dir)
    print("\nDataset preparation complete!")
    print(f"Data directory: {os.path.abspath(output_dir)}")


if __name__ == "__main__":
    main()
