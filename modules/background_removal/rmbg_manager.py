from __future__ import annotations

import time
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageSegmentation
from torchvision import transforms
from torchvision.transforms.functional import to_pil_image, resized_crop
from ben2 import BEN_Base

from config import Settings
from logger_config import logger


class BackgroundRemovalService:
    def __init__(self, settings: Settings):
        """
        Initialize the BackgroundRemovalService.
        """
        self.settings = settings

        # Set padding percentage, output size
        self.padding_percentage = self.settings.padding_percentage
        self.output_size = self.settings.output_image_size
        self.limit_padding = self.settings.limit_padding

        # Set device
        self.device = f"cuda:{settings.qwen_gpu}" if torch.cuda.is_available() else "cpu"

        # Set model
        self.model: AutoModelForImageSegmentation | None = None
        self.ben2_model: BEN_Base | None = None

        # Set transform
        self.transforms = transforms.Compose(
            [
                transforms.Resize(self.settings.input_image_size), 
                transforms.ToTensor(),
            ]
        )

        # Set normalize
        self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
       
    async def startup(self) -> None:
        """
        Startup the BackgroundRemovalService.
        """
        logger.info(f"Loading {self.settings.background_removal_model_id} model...")

        # Load BiRefNet model
        try:
            from modules.background_removal.Biref_module import BiRefNet
            self.model = BiRefNet(self.settings.background_removal_model_id)
            self.model.to(self.device)
            logger.success(f"{self.settings.background_removal_model_id} model loaded.")
        except Exception as e:
            logger.error(f"Error loading {self.settings.background_removal_model_id} model: {e}")
            raise RuntimeError(f"Error loading {self.settings.background_removal_model_id} model: {e}")

        # BEN2 model will be assigned from the separate BEN2 service
        self.ben2_model = None

    async def shutdown(self) -> None:
        """
        Shutdown the BackgroundRemovalService.
        """
        self.model = None
        self.ben2_model = None
        logger.info("BackgroundRemovalService closed.")

    def assign_ben2_model(self, ben2_model):
        """
        Assign the BEN2 model from the separate BEN2 service.
        """
        self.ben2_model = ben2_model

    def ensure_ready(self) -> None:
        """
        Ensure the BackgroundRemovalService is ready.
        """
        if self.model is None:
            raise RuntimeError(f"{self.settings.background_removal_model_id} model not initialized.")
        # BEN2 model is optional for combined mask functionality

    def _get_combined_mask(self, rgb_image: Image.Image, threshold: float = 0.5) -> torch.Tensor:
        """
        Get combined mask from both BEN2 and BiRefNet models.
        Combines continuous masks first, then applies threshold to preserve more information.
        """
        with torch.no_grad():
            mask_ben_2 = None
            mask_biref = None
            
            # Get mask from BEN2 (if available)
            if self.ben2_model is not None:
                try:
                    rgba_ben_2 = self.ben2_model.inference(rgb_image.copy())
                    rgba_ben_2 = rgba_ben_2.convert("RGBA")
                    alpha_ben_2 = rgba_ben_2.split()[-1]
                    mask_ben_2 = self.transforms(alpha_ben_2).to(self.device)
                    mask_ben_2 = mask_ben_2.squeeze(0).mul_(255).int().div(255).float()
                    mask_ben_2 = mask_ben_2.clamp(0, 1)
                except Exception as e:
                    logger.warning(f"BEN2 mask generation failed: {e}")
                    mask_ben_2 = None

            # Get mask from BiRefNet (if available)
            if self.model is not None:
                try:
                    rgba_biref = self.model(rgb_image.copy())
                    alpha_biref = rgba_biref.split()[-1]  # Get alpha channel
                    mask_biref = self.transforms(alpha_biref).to(self.device)
                    mask_biref = mask_biref.squeeze(0).mul_(255).int().div(255).float()
                    mask_biref = mask_biref.clamp(0, 1)
                except Exception as e:
                    logger.warning(f"BiRefNet mask generation failed: {e}")
                    mask_biref = None

        # Combine continuous masks first (maximum preserves the stronger signal from either model)
        if mask_ben_2 is not None and mask_biref is not None:
            mask_combined = torch.maximum(mask_ben_2, mask_biref)
        elif mask_ben_2 is not None:
            mask_combined = mask_ben_2
        elif mask_biref is not None:
            mask_combined = mask_biref
        else:
            # Fallback: create a mask that keeps the entire image
            logger.warning("Both BEN2 and BiRefNet failed, using full image mask")
            h, w = rgb_image.size[1], rgb_image.size[0]
            mask_combined = torch.ones((h, w), device=self.device)
        
        # Then apply threshold to the combined mask
        mask = (mask_combined > threshold).float()
        
        return mask

    def remove_background(self, image: Image.Image) -> Image.Image:
        """
        Remove the background from the image.
        """
        try:
            t1 = time.time()
            original_size = image.size
            
            # Check if the image has alpha channel
            has_alpha = False
            
            if image.mode == "RGBA":
                # Get alpha channel
                alpha = np.array(image)[:, :, 3]
                if not np.all(alpha==255):
                    has_alpha=True
            
            if has_alpha:
                # If the image has alpha channel, return the image
                output = image
                processing_size = None
                image_without_background = output
                
            else:
                # PIL.Image (H, W, C) C=3
                rgb_image = image.convert('RGB')
                
                # Tensor (H, W, C) -> (C, H',W')
                rgb_tensor = self.transforms(rgb_image).to(self.device)
                processing_size = rgb_tensor.shape[1:]  # (H, W) from (C, H, W)
                
                # Get combined mask from both models
                mask = self._get_combined_mask(rgb_image)
                
                # Use the combined mask for background removal
                output = self._remove_background(rgb_tensor, mask)

                image_without_background = to_pil_image(output[:3])

            removal_time = time.time() - t1
            if processing_size is not None:
                logger.success(f"Background remove - Time: {removal_time:.2f}s - OutputSize: {image_without_background.size} - InputSize: {original_size} - ProcessingSize: {processing_size[::-1]}")
            else:
                logger.success(f"Background remove - Time: {removal_time:.2f}s - OutputSize: {image_without_background.size} - InputSize: {original_size} (has alpha, skipped)")

            return image_without_background
            
        except Exception as e:
            logger.error(f"Error removing background: {e}")
            return image

    def _remove_background(self, image_tensor: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Remove the background from the image using the provided mask.
        """
        # Get bounding box indices
        bbox_indices = torch.argwhere(mask > 0.8)
        if len(bbox_indices) == 0:
            crop_args = dict(top = 0, left = 0, height = mask.shape[1], width = mask.shape[0])
        else:
            h_min, h_max = torch.aminmax(bbox_indices[:, 1])
            w_min, w_max = torch.aminmax(bbox_indices[:, 0])
            width, height = w_max - w_min, h_max - h_min
            center =  (h_max + h_min) / 2, (w_max + w_min) / 2
            size = max(width, height)
            padded_size_factor = 1 + self.padding_percentage
            size = int(size * padded_size_factor)
            top = int(center[1] - size // 2)
            left = int(center[0] - size // 2)
            bottom = int(center[1] + size // 2)
            right = int(center[0] + size // 2)

            if self.limit_padding:
                top = max(0, top)
                left = max(0, left)
                bottom = min(mask.shape[1], bottom)
                right = min(mask.shape[0], right)

            crop_args = dict(
                top=top,
                left=left,
                height=bottom - top,
                width=right - left
            )

            mask = mask.unsqueeze(0)
            # Concat mask with image and blacken the background: (C=3, H, W) | (1, H, W) -> (C=4, H, W)
            tensor_rgba = torch.cat([image_tensor*mask, mask], dim=-3)
            output = resized_crop(tensor_rgba, **crop_args, size = self.output_size, antialias=False)
            return output

