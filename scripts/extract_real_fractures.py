"""
Extracts real fracture radiographs from pkdarabi archive
bypassing the Windows 260-char path limit by reading directly from the zip.
"""
import os
import zipfile
import shutil
import random

archive_path = r'C:\Users\kiran\.cache\kagglehub\datasets\pkdarabi\bone-break-classification-image-dataset\4.archive'
train_dir = r'C:\Users\kiran\.gemini\antigravity\scratch\OrthoAI\data\train\Fracture'
val_dir = r'C:\Users\kiran\.gemini\antigravity\scratch\OrthoAI\data\val\Fracture'

os.makedirs(train_dir, exist_ok=True)
os.makedirs(val_dir, exist_ok=True)

# 1. Clean out existing synthetic images in Fracture folders
for d in [train_dir, val_dir]:
    for f in os.listdir(d):
        if f.startswith('synth_') or f.startswith('aug_'):
            try:
                os.remove(os.path.join(d, f))
            except Exception:
                pass

print(f"Opening archive: {archive_path}")
with zipfile.ZipFile(archive_path, 'r') as z:
    all_names = [n for n in z.namelist() if n.lower().endswith(('.jpg', '.jpeg', '.png'))]
    print(f"Total fracture images in archive: {len(all_names)}")

    random.seed(42)
    random.shuffle(all_names)

    # Use 350 for train, 80 for val
    train_names = all_names[:350]
    val_names = all_names[350:430]

    for idx, name in enumerate(train_names):
        data = z.read(name)
        ext = os.path.splitext(name)[1].lower() or '.jpg'
        out_name = f"real_frac_train_{idx:04d}{ext}"
        with open(os.path.join(train_dir, out_name), 'wb') as f:
            f.write(data)

    for idx, name in enumerate(val_names):
        data = z.read(name)
        ext = os.path.splitext(name)[1].lower() or '.jpg'
        out_name = f"real_frac_val_{idx:04d}{ext}"
        with open(os.path.join(val_dir, out_name), 'wb') as f:
            f.write(data)

# Also add the user's uploaded real comminuted fracture image
user_img = r'C:\Users\kiran\.gemini\antigravity\brain\6aceb682-126e-4e2b-8cf4-c5408d084005\.user_uploaded\media_1792696810622.png'
if os.path.exists(user_img):
    shutil.copy(user_img, os.path.join(train_dir, 'user_comminuted_fracture_01.png'))
    print("Added user's comminuted fracture image to training set.")

print(f"Extracted {len(os.listdir(train_dir))} real fracture images to train/Fracture")
print(f"Extracted {len(os.listdir(val_dir))} real fracture images to val/Fracture")
