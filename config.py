"""
Configuration settings for the Pixagram Pixel Art Converter.
Optimized for speed while maintaining quality.
"""

# Model Configuration
BASE_MODEL_ID = "black-forest-labs/FLUX.1-Kontext-dev"
LORA_REPO_ID = "primerz/pixagram"
LORA_FILENAME = "pixelize.safetensors"

# LoRA Settings
LORA_SCALE = 1.0
LORA_ADAPTER_NAME = "pixelize"

# Generation Defaults - Optimized for speed
DEFAULT_GUIDANCE_SCALE = 2.5
DEFAULT_NUM_INFERENCE_STEPS = 16  # Reduced from 24 for faster generation
DEFAULT_SEED = -1  # -1 means random

# Trigger word for the LoRA
TRIGGER_WORD = "Make the image pixel art style"

# Image Settings
MAX_IMAGE_SIZE = 1024
MIN_IMAGE_SIZE = 256
DEFAULT_OUTPUT_SIZE = 1024

# UI Settings
TITLE = "🎨 Pixagram - Pixel Art Converter"
DESCRIPTION = """
Transform your images into beautiful pixel art using AI!

This app uses **FLUX.1-Kontext** with a specialized **Pixagram LoRA** to convert 
regular images into pixel art style. Simply upload an image and let the AI do its magic.

**Tips:**
- For best results, use clear images with good contrast
- You can add additional style instructions to the prompt
- Adjust the guidance scale for more or less stylization
- Original aspect ratio is preserved in the output
"""

ARTICLE = """
### About Pixagram

Pixagram is a Web3 social media platform and NFT marketplace specialized in pixel art.
This converter uses our custom-trained LoRA model to transform images into pixel art style.

**Powered by:**
- FLUX.1-Kontext-dev by Black Forest Labs
- Pixagram LoRA by primerz/pixagram
"""

# Example prompts
EXAMPLE_PROMPTS = [
    "Make the image pixel art style",
    "Make the image pixel art style, 16-bit retro game aesthetic",
    "Make the image pixel art style, vibrant colors",
    "Make the image pixel art style, minimalist",
]
