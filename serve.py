import gc
import os
import argparse
import asyncio
from io import BytesIO
from time import time
from PIL import Image
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

import torch
import uvicorn
from loguru import logger
from fastapi import FastAPI, UploadFile, File, APIRouter, Form
from fastapi.responses import Response, StreamingResponse
from starlette.datastructures import State

import o_voxel
from trellis2.pipelines import Trellis2ImageTo3DPipeline
from config import settings
from modules.image_edit import QwenEditModule
from modules.background_removal.rmbg_manager import BackgroundRemovalService
from modules.background_removal.ben2_module import BEN2BackgroundRemovalService


def get_args() -> argparse.Namespace:
    """ Function for getting arguments """
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=10006)
    return parser.parse_args()


def clean_vram() -> None:
    """ Function for cleaning VRAM. """
    gc.collect()
    torch.cuda.empty_cache()


executor = ThreadPoolExecutor(max_workers=1)


class MyFastAPI(FastAPI):
    state: State
    router: APIRouter
    version: str


@asynccontextmanager
async def lifespan(app: MyFastAPI) -> AsyncIterator[None]:
    logger.info("Loading Trellis 2 generator models ...")
    try:
        torch.cuda.empty_cache()
        gc.collect()
        logger.info("Loading Trellis models directly to GPU...")
        app.state.trellis_generator = Trellis2ImageTo3DPipeline.from_pretrained(settings.trellis_model_id)
        torch.cuda.empty_cache()
        gc.collect()
        logger.info("Trellis models loaded on GPU")
    except Exception as e:
        logger.exception(f"Exception during Trellis model loading: {e}")
        raise SystemExit("Trellis model failed to load → exiting server")

    # Initialize Qwen Edit Module (required for image editing)
    try:
        logger.info("Loading Qwen Edit model ...")
        torch.cuda.empty_cache()
        gc.collect()
        app.state.qwen_edit = QwenEditModule(settings)
        await app.state.qwen_edit.startup()
        torch.cuda.empty_cache()
        gc.collect()
        logger.info("Qwen model loaded")
    except Exception as e:
        logger.exception(f"Exception during Qwen model loading: {e}")
        raise SystemExit("Qwen model failed to load → exiting server")

    # Initialize Background Removal Services (continuous mask combination)
    try:
        logger.info("Loading background removal models...")
        torch.cuda.empty_cache()
        gc.collect()
        app.state.rmbg = BackgroundRemovalService(settings)
        app.state.ben2 = BEN2BackgroundRemovalService(settings)
        await app.state.rmbg.startup()
        await app.state.ben2.startup()
        app.state.rmbg.assign_ben2_model(app.state.ben2.model)
        torch.cuda.empty_cache()
        gc.collect()
        logger.info("Background removal models loaded")
    except Exception as e:
        logger.exception(f"Exception during background removal model loading: {e}")
        raise SystemExit("Background removal model failed to load → exiting server")

    # Warmup with real image to pre-allocate GPU memory
    logger.info("Warming up pipeline...")
    try:
        warmup_image_path = os.path.join(os.path.dirname(__file__), "warmup_image.png")
        warmup_image = Image.open(warmup_image_path)
        _ = generation_block(warmup_image, seed=42)
        clean_vram()
        logger.info("Warmup complete.")
    except Exception as e:
        logger.warning(f"Warmup failed (non-critical): {e}")
        clean_vram()

    yield

    # Cleanup
    if app.state.qwen_edit is not None:
        await app.state.qwen_edit.shutdown()
    if hasattr(app.state, 'rmbg') and app.state.rmbg is not None:
        await app.state.rmbg.shutdown()
    if hasattr(app.state, 'ben2') and app.state.ben2 is not None:
        await app.state.ben2.shutdown()


app = MyFastAPI(title="404 Base Miner Service", version="0.0.0")
app.router.lifespan_context = lifespan


def generation_block(prompt_image: Image.Image, seed: int = -1):
    """
    Function for 3D data generation using Qwen-edited image.

    This uses Qwen to edit the image with a specific prompt,
    then uses Trellis2's single-image pipeline for 3D reconstruction.
    """
    # Prompt for Qwen image editing
    edit_prompt = "Show this object in three-quarters view and make sure it is fully visible. Turn background neutral solid color contrasting with an object. Delete background details. Delete watermarks. Keep object colors. Sharpen image details"

    t_start = time()

    # Step 1: Edit image using Qwen
    logger.info("Editing image with Qwen...")
    edited_image = app.state.qwen_edit.edit_image(
        prompt_image=prompt_image,
        seed=seed,
        prompt=edit_prompt
    )

    t_qwen = time()
    logger.debug(f"Qwen image editing took: {(t_qwen - t_start)} secs.")

    # Step 1.5: Remove background using continuous mask combination (rmbg_v2 + BEN2)
    logger.info("Removing background with continuous mask combination...")
    processed_image = app.state.rmbg.remove_background(edited_image)
    
    t_rmbg = time()
    logger.debug(f"Background removal took: {(t_rmbg - t_qwen)} secs.")

    # Step 2: Use Trellis2 single-image pipeline (skip preprocessing since we already did it)
    logger.info("Running Trellis2 single-image pipeline")
    mesh = app.state.trellis_generator.run(
        image=processed_image,
        preprocess_image=False,
        seed=seed,
        pipeline_type="1024_cascade",
        sparse_structure_sampler_params={
            "steps": 12,
            "guidance_strength": 7.5,
        },
        shape_slat_sampler_params={
            "steps": 12,
            "guidance_strength": 3.0,
        },
        tex_slat_sampler_params={
            "steps": 12,
            "guidance_strength": 3.0,
        },
    )[0]
    mesh.simplify()

    glb = o_voxel.postprocess.to_glb(
        vertices=mesh.vertices,
        faces=mesh.faces,
        attr_volume=mesh.attrs,
        coords=mesh.coords,
        attr_layout=mesh.layout,
        voxel_size=mesh.voxel_size,
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        decimation_target=1000000,
        texture_size=1024,
        remesh=True,
        remesh_band=1,
        remesh_project=0,
        verbose=True
    )

    buffer = BytesIO()
    glb.export(buffer, extension_webp=False, file_type="glb")
    buffer.seek(0)

    t_get_model = time()
    logger.debug(f"Total Model Generation took: {(t_get_model - t_start)} secs.")

    clean_vram()

    t_gc = time()
    logger.debug(f"Garbage Collection took: {(t_gc - t_get_model)} secs")

    return buffer


@app.post("/generate")
async def generate_model(prompt_image_file: UploadFile = File(...), seed: int = Form()) -> Response:
    """ Generates a 3D model as GLB file using Qwen-edited single image """

    logger.info("Task received. Prompt-Image")

    contents = await prompt_image_file.read()
    prompt_image = Image.open(BytesIO(contents))

    loop = asyncio.get_running_loop()
    buffer = await loop.run_in_executor(executor, generation_block, prompt_image, seed)
    buffer_size = len(buffer.getvalue())
    buffer.seek(0)
    logger.info(f"Task completed.")

    async def generate_chunks():
        chunk_size = 1024 * 1024  # 1 MB
        while chunk := buffer.read(chunk_size):
            yield chunk

    return StreamingResponse(
        generate_chunks(),
        media_type="application/octet-stream",
        headers={"Content-Length": str(buffer_size)}
    )


@app.get("/version", response_model=str)
async def version() -> str:
    """ Returns current endpoint version."""
    return app.version


@app.get("/health")
def health_check() -> dict[str, str]:
    """ Return if the server is alive """
    return {"status": "healthy"}


if __name__ == "__main__":
    args: argparse.Namespace = get_args()
    uvicorn.run(app, host=args.host, port=args.port, reload=False)
