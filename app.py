"""
Pixagram Pixel Art Converter - Hugging Face Space Application

Transform regular images into pixel art using FLUX.1-Kontext with Pixagram LoRA.
Optimized for ZeroGPU (Hugging Face Spaces serverless GPU) with speed improvements.
"""

import spaces
import gradio as gr
from PIL import Image

# Pre-load models on startup (imported early to trigger preload)
from model import preload_pipeline
print("Ensuring model is pre-loaded...")
preload_pipeline()

from config import (
    TITLE,
    DESCRIPTION,
    ARTICLE,
    DEFAULT_GUIDANCE_SCALE,
    DEFAULT_NUM_INFERENCE_STEPS,
    DEFAULT_SEED,
    TRIGGER_WORD,
)
from generator import generate_pixel_art
from utils import create_seed


@spaces.GPU(duration=90)
def process_image(
    input_image: Image.Image,
    additional_prompt: str,
    guidance_scale: float,
    num_inference_steps: int,
    seed: int,
) -> tuple:
    """
    Process an image and convert it to pixel art.
    Decorated with @spaces.GPU for ZeroGPU support.
    Preserves original aspect ratio.
    
    Args:
        input_image: Input image from Gradio
        additional_prompt: Additional style instructions
        guidance_scale: Guidance scale parameter
        num_inference_steps: Number of denoising steps
        seed: Random seed (-1 for random)
        
    Returns:
        Tuple of (output image, seed info text)
    """
    if input_image is None:
        gr.Warning("Please upload an image first!")
        return None, "No image provided"
    
    try:
        output_image, actual_seed = generate_pixel_art(
            input_image=input_image,
            additional_prompt=additional_prompt,
            guidance_scale=guidance_scale,
            num_inference_steps=num_inference_steps,
            seed=seed,
        )
        
        # Build the full prompt for display
        full_prompt = TRIGGER_WORD
        if additional_prompt:
            full_prompt += f", {additional_prompt}"
        
        # Include image dimensions in seed info
        seed_info = f"Seed: {actual_seed}\nOutput: {output_image.size[0]}x{output_image.size[1]}\nPrompt: {full_prompt}"
        
        return output_image, seed_info
    
    except Exception as e:
        gr.Error(f"Generation failed: {str(e)}")
        return None, f"Error: {str(e)}"


def randomize_seed():
    """Generate a random seed."""
    return create_seed(-1)


# Build the Gradio interface
with gr.Blocks(
    title=TITLE,
    theme=gr.themes.Soft(
        primary_hue="purple",
        secondary_hue="pink",
    ),
) as demo:
    
    gr.Markdown(f"# {TITLE}")
    gr.Markdown(DESCRIPTION)
    
    with gr.Row():
        with gr.Column(scale=1):
            # Input section
            input_image = gr.Image(
                label="📷 Upload Image",
                type="pil",
                height=400,
            )
            
            additional_prompt = gr.Textbox(
                label="✨ Additional Style Instructions (optional)",
                placeholder="e.g., 16-bit retro game aesthetic, vibrant colors...",
                lines=2,
            )
            
            with gr.Accordion("⚙️ Advanced Settings", open=False):
                guidance_scale = gr.Slider(
                    label="Guidance Scale",
                    minimum=1.0,
                    maximum=10.0,
                    value=DEFAULT_GUIDANCE_SCALE,
                    step=0.5,
                    info="Higher values = stronger adherence to prompt",
                )
                
                num_inference_steps = gr.Slider(
                    label="Inference Steps",
                    minimum=8,
                    maximum=50,
                    value=DEFAULT_NUM_INFERENCE_STEPS,
                    step=1,
                    info="More steps = higher quality but slower (16 recommended for speed)",
                )
                
                with gr.Row():
                    seed = gr.Number(
                        label="Seed",
                        value=DEFAULT_SEED,
                        precision=0,
                        info="-1 for random seed",
                    )
                    randomize_btn = gr.Button("🎲 Random", size="sm")
            
            generate_btn = gr.Button(
                "🎨 Convert to Pixel Art",
                variant="primary",
                size="lg",
            )
        
        with gr.Column(scale=1):
            # Output section
            output_image = gr.Image(
                label="🖼️ Pixel Art Result",
                type="pil",
                height=400,
            )
            
            seed_info = gr.Textbox(
                label="📋 Generation Info",
                lines=3,
                interactive=False,
            )
    
    # Example prompts
    gr.Markdown("### 💡 Example Style Instructions")
    gr.Examples(
        examples=[
            [""],
            ["16-bit retro game aesthetic"],
            ["vibrant colors, high contrast"],
            ["minimalist, limited color palette"],
            ["isometric view, game asset style"],
        ],
        inputs=[additional_prompt],
        label="Click to use",
    )
    
    gr.Markdown(ARTICLE)
    
    # Event handlers
    randomize_btn.click(
        fn=randomize_seed,
        outputs=[seed],
    )
    
    generate_btn.click(
        fn=process_image,
        inputs=[
            input_image,
            additional_prompt,
            guidance_scale,
            num_inference_steps,
            seed,
        ],
        outputs=[output_image, seed_info],
    )


if __name__ == "__main__":
    demo.queue()
    demo.launch(share=True)
