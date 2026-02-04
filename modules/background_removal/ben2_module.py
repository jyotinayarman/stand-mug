import torch
from PIL import Image
from torchvision import transforms

from ben2 import BEN_Base

from modules.background_removal.rmbg_manager import BackgroundRemovalService
from logger_config import logger

class BEN2BackgroundRemovalService(BackgroundRemovalService):
    async def startup(self) -> None:
        """
        Startup the BEN2BackgroundRemovalService.
        """
        logger.info("Loading BEN2 model...")
        try:
            self.model = BEN_Base.from_pretrained("PramaLLC/BEN2")
            self.model = self.model.to(self.device).eval()
            logger.success("BEN2 model loaded.")
        except Exception as e:
            logger.error(f"Error loading BEN2 model: {e}")
            raise RuntimeError(f"Error loading BEN2 model: {e}")
    
    def _initialize_model_and_transforms(self) -> tuple[BEN_Base, transforms.Compose]:
        """
        Initialize BEN2 model and transforms.
        """
        model: BEN_Base | None = None

        transform = transforms.Compose(
            [
                transforms.Resize(self.settings.input_image_size), 
                transforms.ToTensor(),
            ]
        )

        return model, transform
    
    def _load_model(self) -> BEN_Base:
        """
        Load the BEN2 background removal model.
        """
        model = BEN_Base.from_pretrained("PramaLLC/BEN2")
        return model.to(self.device).eval()

    def _remove_background(self, image_tensor: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Remove the background from the image using BEN2 model.
        Note: BEN2 generates its own mask, so the input mask parameter is ignored.
        """
        # Convert tensor back to PIL image for BEN2 processing
        from torchvision.transforms.functional import to_pil_image
        rgb_image = to_pil_image(image_tensor)

        with torch.no_grad():
            rgba = self.model.inference(rgb_image.copy())

        rgba = rgba.convert("RGBA")
        
        # Convert back to tensor format expected by parent class
        rgba_tensor = self.transforms(rgba).to(self.device)
        return rgba_tensor