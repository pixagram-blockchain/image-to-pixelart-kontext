"""
Utility functions for image processing and validation.
Includes proper aspect ratio preservation.
"""

import numpy as np
from PIL import Image
from typing import Tuple, Optional

from config import MAX_IMAGE_SIZE, MIN_IMAGE_SIZE


def validate_image(image: Image.Image) -> bool:
    """
    Validate that the image meets the requirements.
    
    Args:
        image: PIL Image to validate
        
    Returns:
        True if valid, False otherwise
    """
    if image is None:
        return False
    
    width, height = image.size
    if width < MIN_IMAGE_SIZE or height < MIN_IMAGE_SIZE:
        return False
    
    return True


def round_to_multiple(value: int, multiple: int = 8, min_val: int = MIN_IMAGE_SIZE) -> int:
    """
    Round a value to the nearest multiple while respecting minimum.
    
    Args:
        value: Value to round
        multiple: Multiple to round to (default 8 for diffusion models)
        min_val: Minimum allowed value
        
    Returns:
        Rounded value
    """
    rounded = max(min_val, (value // multiple) * multiple)
    return rounded


def calculate_dimensions_preserve_aspect(
    width: int,
    height: int,
    max_size: int = MAX_IMAGE_SIZE,
    multiple: int = 8,
) -> Tuple[int, int]:
    """
    Calculate output dimensions that preserve aspect ratio.
    Ensures dimensions are multiples of 8 for the diffusion model.
    
    Args:
        width: Original width
        height: Original height
        max_size: Maximum dimension size
        multiple: Dimensions must be multiples of this (default 8)
        
    Returns:
        Tuple of (new_width, new_height) preserving aspect ratio
    """
    aspect_ratio = width / height
    
    # Scale down if larger than max_size
    if max(width, height) > max_size:
        if width > height:
            new_width = max_size
            new_height = int(max_size / aspect_ratio)
        else:
            new_height = max_size
            new_width = int(max_size * aspect_ratio)
    else:
        new_width, new_height = width, height
    
    # Round to multiples of 8 while trying to preserve aspect ratio
    new_width = round_to_multiple(new_width, multiple)
    new_height = round_to_multiple(new_height, multiple)
    
    # Ensure minimum size
    new_width = max(new_width, MIN_IMAGE_SIZE)
    new_height = max(new_height, MIN_IMAGE_SIZE)
    
    return new_width, new_height


def resize_image(
    image: Image.Image,
    max_size: int = MAX_IMAGE_SIZE,
    maintain_aspect: bool = True
) -> Image.Image:
    """
    Resize image while maintaining aspect ratio.
    Output dimensions are multiples of 8.
    
    Args:
        image: PIL Image to resize
        max_size: Maximum dimension size
        maintain_aspect: Whether to maintain aspect ratio (always True now)
        
    Returns:
        Resized PIL Image
    """
    width, height = image.size
    
    new_width, new_height = calculate_dimensions_preserve_aspect(
        width, height, max_size
    )
    
    if (new_width, new_height) != (width, height):
        image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
    
    return image


def prepare_image(image: Image.Image) -> Tuple[Image.Image, int, int]:
    """
    Prepare an image for processing by the model.
    Returns the prepared image along with target dimensions.
    
    Args:
        image: Input PIL Image
        
    Returns:
        Tuple of (prepared PIL Image in RGB format, target_width, target_height)
    """
    # Convert to RGB if necessary
    if image.mode != "RGB":
        image = image.convert("RGB")
    
    # Get original dimensions
    orig_width, orig_height = image.size
    
    # Calculate target dimensions preserving aspect ratio
    target_width, target_height = calculate_dimensions_preserve_aspect(
        orig_width, orig_height
    )
    
    # Resize if needed
    if (target_width, target_height) != (orig_width, orig_height):
        image = image.resize((target_width, target_height), Image.Resampling.LANCZOS)
    
    return image, target_width, target_height


def get_optimal_size(
    width: int,
    height: int,
    max_size: int = MAX_IMAGE_SIZE
) -> Tuple[int, int]:
    """
    Calculate optimal output size maintaining aspect ratio.
    
    Args:
        width: Original width
        height: Original height
        max_size: Maximum dimension
        
    Returns:
        Tuple of (new_width, new_height)
    """
    return calculate_dimensions_preserve_aspect(width, height, max_size)


def create_seed(seed: int) -> int:
    """
    Create a valid seed value.
    
    Args:
        seed: Input seed (-1 for random)
        
    Returns:
        Valid seed integer
    """
    if seed == -1:
        seed = np.random.randint(0, np.iinfo(np.int32).max)
    return seed


def format_prompt(base_prompt: str, additional_instructions: str = "") -> str:
    """
    Format the prompt with trigger word and additional instructions.
    
    Args:
        base_prompt: Base prompt (typically the trigger word)
        additional_instructions: Additional style instructions
        
    Returns:
        Formatted prompt string
    """
    if additional_instructions:
        return f"{base_prompt}, {additional_instructions}"
    return base_prompt
