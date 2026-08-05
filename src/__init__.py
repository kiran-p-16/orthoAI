import os
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"

# OrthoAI - Multi-Disease Bone Diagnostic System
# Core source package

CLASS_NAMES = ['Normal', 'Fracture', 'Osteoporosis', 'Bone_Cancer']
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
