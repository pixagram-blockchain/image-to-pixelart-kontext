"""
Image generation logic for the Pixagram Pixel Art Converter.
Optimized for ZeroGPU with speed improvements and aspect ratio preservation.
"""

import torch
from PIL import Image
from typing import Tuple

from config import (
    DEFAULT_GUIDANCE_SCALE,
    DEFAULT_NUM_INFERENCE_STEPS,
    TRIGGER_WORD,
)
from model import get_pipeline
from utils import prepare_image, create_seed, format_prompt


def generate_pixel_art(
    input_image: Image.Image,
    additional_prompt: str = "",
    guidance_scale: float = DEFAULT_GUIDANCE_SCALE,
    num_inference_steps: int = DEFAULT_NUM_INFERENCE_STEPS,
    seed: int = -1,
) -> Tuple[Image.Image, int]:
    """
    Generate pixel art from an input image.
    This function should be called within a GPU context (via @spaces.GPU decorator).
    Preserves the original image aspect ratio.
    
    Args:
        input_image: Input PIL Image
        additional_prompt: Additional style instructions to append to trigger word
        guidance_scale: Guidance scale for generation
        num_inference_steps: Number of inference steps
        seed: Random seed (-1 for random)
        
    Returns:
        Tuple of (generated image, seed used)
    """
    # Prepare the image and get target dimensions (preserves aspect ratio)
    prepared_image, target_width, target_height = prepare_image(input_image)
    
    # Create the prompt
    prompt = format_prompt(TRIGGER_WORD, additional_prompt)
    
    # Create seed
    actual_seed = create_seed(seed)
    generator = torch.Generator(device="cuda").manual_seed(actual_seed)
    
    # Get the pipeline (loads if not already loaded)
    pipe = get_pipeline()
    
    # Generate the image with inference mode for speed
    with torch.inference_mode():
        result = pipe(
            image=prepared_image,
            prompt=prompt,
            guidance_scale=guidance_scale,
            num_inference_steps=num_inference_steps,
            generator=generator,
            width=target_width,
            height=target_height,
        )
    
    output_image = result.images[0]
    
    return output_image, actual_seed
