from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings

config_dir = Path(__file__).parent


class Settings(BaseSettings):
    api_title: str = "404 Base Miner Service"

    # API settings
    host: str = "0.0.0.0"
    port: int = 10006

    # GPU settings
    qwen_gpu: int = Field(default=0, env="QWEN_GPU")
    trellis_gpu: int = Field(default=0, env="TRELLIS_GPU")
    dtype: str = Field(default="bf16", env="QWEN_DTYPE")

    # Hugging Face settings
    hf_token: Optional[str] = Field(default=None, env="HF_TOKEN")

    # Trellis settings
    trellis_model_id: str = Field(default="microsoft/TRELLIS.2-4B", env="TRELLIS_MODEL_ID")

    # Qwen Edit settings
    qwen_edit_base_model_path: str = Field(
        default="Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
        env="QWEN_EDIT_BASE_MODEL_PATH"
    )
    qwen_edit_model_path: str = Field(
        default="Qwen/Qwen-Image-Edit-2511",
        env="QWEN_EDIT_MODEL_PATH"
    )
    qwen_edit_lora_repo: str = Field(
        default="lightx2v/Qwen-Image-Edit-2511-Lightning",
        env="QWEN_EDIT_LORA_REPO"
    )
    qwen_edit_height: int = Field(default=1024, env="QWEN_EDIT_HEIGHT")
    qwen_edit_width: int = Field(default=1024, env="QWEN_EDIT_WIDTH")
    num_inference_steps: int = Field(default=4, env="NUM_INFERENCE_STEPS")
    true_cfg_scale: float = Field(default=1.0, env="TRUE_CFG_SCALE")
    qwen_edit_prompt_path: Path = Field(
        default=config_dir.joinpath("qwen_edit_prompt.json"),
        env="QWEN_EDIT_PROMPT_PATH"
    )

    # Multi-view generation prompts
    left_view_prompt: str = Field(
        default="Show this object in left three-quarters view and make sure it is fully visible. Turn background neutral solid color contrasting with an object. Delete background details. Delete watermarks. Keep object colors. Sharpen image details",
        env="LEFT_VIEW_PROMPT"
    )
    right_view_prompt: str = Field(
        default="Show this object in right three-quarters view and make sure it is fully visible. Turn background neutral solid color contrasting with an object. Delete background details. Delete watermarks. Keep object colors. Sharpen image details",
        env="RIGHT_VIEW_PROMPT"
    )
    back_view_prompt: str = Field(
        default="Show this object from the back view and make sure it is fully visible. Turn background neutral solid color contrasting with an object. Delete background details. Delete watermarks. Keep object colors. Sharpen image details",
        env="BACK_VIEW_PROMPT"
    )

    # Background removal settings
    background_removal_model_id: str = Field(default="ZhengPeng7/BiRefNet", env="BACKGROUND_REMOVAL_MODEL_ID")
    input_image_size: tuple[int, int] = Field(default=(1024, 1024), env="INPUT_IMAGE_SIZE")  # (height, width)
    output_image_size: tuple[int, int] = Field(default=(518, 518), env="OUTPUT_IMAGE_SIZE")  # (height, width)
    padding_percentage: float = Field(default=0.2, env="PADDING_PERCENTAGE")
    limit_padding: bool = Field(default=True, env="LIMIT_PADDING")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()

__all__ = ["Settings", "settings"]
