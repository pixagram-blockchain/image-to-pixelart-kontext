"""
Model loading and initialization for the Pixagram Pixel Art Converter.
Optimized for ZeroGPU (Hugging Face Spaces serverless GPU) with speed improvements.
Pre-loads models on startup to minimize first-generation latency.
"""

import os
import torch
from diffusers import FluxKontextPipeline
from huggingface_hub import hf_hub_download
from typing import Optional

from config import (
    BASE_MODEL_ID,
    LORA_REPO_ID,
    LORA_FILENAME,
    LORA_SCALE,
    LORA_ADAPTER_NAME,
)

# Global pipeline instance
pipe: Optional[FluxKontextPipeline] = None
_on_gpu: bool = False


def get_hf_token() -> Optional[str]:
    """Get Hugging Face token from environment."""
    return os.environ.get("HF_TOKEN")


def preload_pipeline() -> FluxKontextPipeline:
    """
    Pre-load the FLUX Kontext pipeline with Pixagram LoRA to CPU.
    Called on app startup to cache weights and reduce first-generation latency.
    
    Returns:
        Loaded FluxKontextPipeline (on CPU)
    """
    global pipe
    
    if pipe is not None:
        return pipe
    
    hf_token = get_hf_token()
    
    print(f"Pre-loading base model: {BASE_MODEL_ID}")
    
    # Use bfloat16 for best compatibility with FLUX models
    dtype = torch.bfloat16
    
    # Load the base FLUX Kontext pipeline to CPU first
    pipe = FluxKontextPipeline.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=dtype,
        token=hf_token,
    )
    
    # Download and load the LoRA weights
    print(f"Pre-loading LoRA from: {LORA_REPO_ID}/{LORA_FILENAME}")
    lora_path = hf_hub_download(
        repo_id=LORA_REPO_ID,
        filename=LORA_FILENAME,
        token=hf_token,
    )
    
    pipe.load_lora_weights(
        lora_path,
        adapter_name=LORA_ADAPTER_NAME,
    )
    
    # Fuse the LoRA weights for faster inference
    pipe.fuse_lora(lora_scale=LORA_SCALE)
    
    print("Model pre-loaded to CPU successfully!")
    
    return pipe


def move_to_gpu() -> FluxKontextPipeline:
    """
    Move the pipeline to GPU and enable optimizations.
    Must be called within @spaces.GPU context.
    
    Returns:
        Pipeline on CUDA
    """
    global pipe, _on_gpu
    
    if pipe is None:
        pipe = preload_pipeline()
    
    if not _on_gpu:
        print("Moving model to GPU...")
        pipe.to("cuda")
        
        # Enable memory optimizations
        try:
            pipe.enable_vae_tiling()
            print("VAE tiling enabled")
        except Exception as e:
            print(f"VAE tiling not available: {e}")
        
        try:
            pipe.enable_vae_slicing()
            print("VAE slicing enabled")
        except Exception as e:
            print(f"VAE slicing not available: {e}")
        
        _on_gpu = True
        print("Model moved to GPU successfully!")
    
    return pipe


def get_pipeline() -> FluxKontextPipeline:
    """
    Get the pipeline on GPU, ready for inference.
    Must be called within @spaces.GPU context.
    
    Returns:
        The loaded FluxKontextPipeline on CUDA
    """
    return move_to_gpu()


def clear_pipeline() -> None:
    """
    Clear the pipeline to free memory.
    """
    global pipe, _on_gpu
    if pipe is not None:
        del pipe
        pipe = None
    
    _on_gpu = False
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# Pre-load the model when this module is imported
print("=" * 50)
print("Starting model pre-load...")
print("=" * 50)
preload_pipeline()
print("=" * 50)
print("Model pre-load complete!")
print("=" * 50)
