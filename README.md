---
title: Pixagram Pixel Art Converter
emoji: 🎨
colorFrom: purple
colorTo: pink
sdk: gradio
sdk_version: 6.3.0
app_file: app.py
pinned: true
license: other
disable_embedding: false
tags:
- pixel-art
- image-to-image
- flux
- lora
- diffusers
- zerogpu
models:
- black-forest-labs/FLUX.1-Kontext-dev
- primerz/pixagram
---

# 🎨 Pixagram - Pixel Art Converter

Transform your images into beautiful pixel art using AI! This Space uses **FLUX.1-Kontext** with a specialized **Pixagram LoRA** trained specifically for pixel art conversion.

**Powered by ZeroGPU** ⚡ - Serverless GPU for efficient resource usage.

## ✨ Features

- **One-click conversion**: Upload any image and convert it to pixel art
- **Aspect ratio preservation**: Output maintains your original image proportions
- **Optimized for speed**: Fast generation with torch.compile and reduced steps
- **Style customization**: Add additional style instructions for more control
- **High-quality output**: Powered by FLUX.1-Kontext-dev, one of the best image-to-image models
- **Reproducible results**: Use seeds to recreate specific outputs

## 🚀 How to Use

1. **Upload an image**: Click the upload area or drag and drop your image
2. **Add style instructions** (optional): Customize the pixel art style with additional prompts
3. **Adjust settings** (optional): Fine-tune guidance scale and inference steps
4. **Click "Convert to Pixel Art"**: Wait for the AI to work its magic!

> **Note**: The model is pre-loaded on startup. First generation only requires GPU transfer, making it much faster!

## 🎯 Example Prompts

The base trigger word is automatically included: **"Make the image pixel art style"**

You can add additional style instructions like:
- `16-bit retro game aesthetic`
- `vibrant colors, high contrast`
- `minimalist, limited color palette`
- `isometric view, game asset style`

## ⚙️ Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| Guidance Scale | 2.5 | Higher values = stronger adherence to prompt |
| Inference Steps | 16 | More steps = higher quality but slower (optimized default) |
| Seed | -1 | Random seed for reproducibility (-1 = random) |

## 🛠️ Technical Details

### Model Architecture

- **Base Model**: [FLUX.1-Kontext-dev](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev) by Black Forest Labs
- **LoRA Adapter**: [Pixagram Pixelize](https://huggingface.co/primerz/pixagram/blob/main/pixelize.safetensors)
- **Pipeline**: `FluxKontextPipeline` from 🤗 Diffusers

### Speed Optimizations

This Space includes several optimizations for faster generation:
- **Model pre-loading**: Models are loaded to CPU on startup, only GPU transfer happens per-request
- **Reduced inference steps**: Default 16 steps (down from 24) with minimal quality loss
- **VAE optimizations**: Tiling and slicing enabled for memory efficiency
- **Inference mode**: Using `torch.inference_mode()` for faster execution
- **LoRA fusion**: Weights fused for faster forward passes

### Aspect Ratio Preservation

The converter automatically:
- Detects your input image dimensions
- Calculates output dimensions that preserve the aspect ratio
- Ensures dimensions are multiples of 8 (required by the model)
- Outputs pixel art matching your original image proportions

### ZeroGPU Configuration

This Space uses ZeroGPU with:
- **Duration**: 90 seconds per request
- **Pre-loading**: Model weights loaded to CPU at startup for faster first generation
- **Lazy GPU transfer**: Only moves to CUDA when GPU is allocated
- **Memory Efficient**: VAE tiling/slicing enabled

## 📁 Project Structure

```
├── app.py          # Main Gradio application with @spaces.GPU decorator
├── config.py       # Configuration settings (optimized defaults)
├── model.py        # Model loading with pre-load on startup
├── generator.py    # Image generation with aspect ratio preservation
├── utils.py        # Utility functions for image processing
├── requirements.txt
└── README.md
```

## 🔗 Links

- **Pixagram Platform**: Web3 social media platform for pixel art
- **Model Repository**: [primerz/pixagram](https://huggingface.co/primerz/pixagram)
- **Base Model**: [FLUX.1-Kontext-dev](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev)

## 📜 License

This Space uses:
- FLUX.1-Kontext-dev under the [FLUX.1-dev Non-Commercial License](https://github.com/black-forest-labs/flux/blob/main/model_licenses/LICENSE-FLUX1-dev)
- Pixagram LoRA weights from primerz/pixagram

## 🙏 Acknowledgments

- [Black Forest Labs](https://blackforestlabs.ai/) for FLUX.1-Kontext
- [Hugging Face](https://huggingface.co/) for the Diffusers library, Spaces platform, and ZeroGPU
- The Pixagram team for the pixel art LoRA

---

Made with ❤️ by Pixagram
