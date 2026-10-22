import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from pytorch_grad_cam import GradCAM

from src import CLASS_NAMES, IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD
from src.dataset import apply_clahe
from src.model import OrthoAIModel

class GradCAMExplainer:
    """
    Grad-CAM Explainer for generating visual explanations of model predictions.
    """
    def __init__(self, model: OrthoAIModel, device = 'cpu'):
        """
        Initializes the GradCAMExplainer.

        Args:
            model (OrthoAIModel): The trained OrthoAIModel instance.
            device (str): Device to run the model on ('cpu' or 'cuda').
        """
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()

        self.transforms = A.Compose([
            A.LongestMaxSize(max_size=IMG_SIZE),
            A.PadIfNeeded(min_height=IMG_SIZE, min_width=IMG_SIZE, border_mode=cv2.BORDER_REFLECT),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ])

    def preprocess_image(self, image_path: str) -> tuple[torch.Tensor, np.ndarray, dict]:
        """
        Preprocesses the input image for the model and prepares it for overlay.

        Args:
            image_path (str): Path to the input image.

        Returns:
            tuple: (input_tensor, rgb_image_0to1_numpy, pad_info)
        """
        image_bgr = cv2.imread(image_path)
        if image_bgr is None:
            raise ValueError(f"Could not read image at {image_path}")

        # Apply CLAHE and convert BGR -> RGB
        image_clahe = apply_clahe(image_bgr)
        image_rgb = cv2.cvtColor(image_clahe, cv2.COLOR_BGR2RGB)

        # Store original RGB image as float32 in [0, 1] for Grad-CAM overlay
        rgb_image_0to1 = np.float32(image_rgb) / 255.0

        h_orig, w_orig = rgb_image_0to1.shape[:2]
        scale = IMG_SIZE / max(h_orig, w_orig)
        h_scaled = min(int(round(h_orig * scale)), IMG_SIZE)
        w_scaled = min(int(round(w_orig * scale)), IMG_SIZE)
        pad_top = (IMG_SIZE - h_scaled) // 2
        pad_left = (IMG_SIZE - w_scaled) // 2
        pad_info = {
            'h_orig': h_orig, 'w_orig': w_orig,
            'h_scaled': h_scaled, 'w_scaled': w_scaled,
            'pad_top': pad_top, 'pad_left': pad_left
        }

        # Apply transformations to get input tensor
        transformed = self.transforms(image=image_rgb)
        input_tensor = transformed['image'].unsqueeze(0)

        return input_tensor, rgb_image_0to1, pad_info

    def generate_heatmap(self, image_path: str) -> dict:
        """
        Generates a Grad-CAM heatmap for the given image.

        Args:
            image_path (str): Path to the image.

        Returns:
            dict: Results containing predicted class, confidence, probabilities, 
                  overlay image, and original image.
        """
        input_tensor, rgb_image_0to1, pad_info = self.preprocess_image(image_path)
        input_tensor = input_tensor.to(self.device)

        target_layers = [self.model.get_gradcam_target_layer()]
        
        # Initialize GradCAM
        with GradCAM(model=self.model, target_layers=target_layers) as cam:
            # Generate CAM (targets=None means it will use the highest scoring class)
            grayscale_cam = cam(input_tensor=input_tensor, targets=None)
            grayscale_cam = grayscale_cam[0, :]
            
        # Get predictions for confidence and probabilities
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = F.softmax(outputs, dim=1).cpu().numpy().flatten()
            
        pred_idx = np.argmax(probabilities)
        confidence = float(probabilities[pred_idx])
        pred_class = CLASS_NAMES[pred_idx]
        
        prob_dict = {CLASS_NAMES[i]: float(probabilities[i]) for i in range(len(CLASS_NAMES))}

        # Extract active anatomical image region from the reflection-padded CAM
        pt = pad_info['pad_top']
        hs = pad_info['h_scaled']
        pl = pad_info['pad_left']
        ws = pad_info['w_scaled']
        active_cam = grayscale_cam[pt:pt + hs, pl:pl + ws]

        # Resize heatmap slice precisely to match original image dimensions
        original_uint8 = np.uint8(255 * rgb_image_0to1)
        h_orig, w_orig = original_uint8.shape[:2]
        
        cam_resized = cv2.resize(active_cam, (w_orig, h_orig))
        heatmap_colored = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        overlay = cv2.addWeighted(original_uint8, 0.5, heatmap_rgb, 0.5, 0)
        
        overlay_pil = Image.fromarray(overlay)
        original_pil = Image.fromarray(original_uint8)

        return {
            'predicted_class': pred_class,
            'confidence': confidence,
            'probabilities': prob_dict,
            'overlay_image': overlay_pil,
            'original_image': original_pil
        }

    def save_heatmap(self, overlay_image: Image.Image, output_path: str):
        """
        Saves the heatmap overlay image to disk.

        Args:
            overlay_image (PIL.Image.Image): The overlay image to save.
            output_path (str): Path to save the image.
        """
        overlay_image.save(output_path)
