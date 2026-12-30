"""
OLLAMA + LOCAL IMAGE GENERATOR
================================

Type a natural-language description and generate an image.

Pipeline:
    User text
       |
       v
    Ollama (llama3.2)
       |  improves / structures the prompt
       v
    Stable Diffusion XL Turbo
       |
       v
    PNG image

Designed for macOS Apple Silicon (MPS), but also works on CUDA/CPU
when the required PyTorch build is installed.

Install:
    pip install -U ollama diffusers transformers accelerate safetensors pillow torch

Ollama:
    ollama pull llama3.2

Run:
    python ollama_image_generator.py

The program intentionally handles errors gracefully instead of crashing.
It cannot guarantee that every possible request can be generated: the
underlying image model has technical and safety limitations.
"""

from __future__ import annotations

import os
import re
import sys
import traceback
from datetime import datetime
from pathlib import Path

import torch
import ollama
from diffusers import AutoPipelineForText2Image


# ============================================================
# CONFIGURATION
# ============================================================

OLLAMA_MODEL = "llama3.2"

# Fast local model. It is much smaller/faster than full SDXL.
IMAGE_MODEL = "stabilityai/sdxl-turbo"

OUTPUT_DIR = Path("generated_images")

DEFAULT_WIDTH = 512
DEFAULT_HEIGHT = 512

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# DEVICE DETECTION
# ============================================================

def choose_device():
    """
    Prefer Apple MPS, then CUDA, then CPU.
    """

    if torch.backends.mps.is_available():
        return "mps"

    if torch.cuda.is_available():
        return "cuda"

    return "cpu"


DEVICE = choose_device()


# ============================================================
# LOAD IMAGE MODEL
# ============================================================

PIPELINE = None


def load_pipeline():
    """
    Load the image model only when the first image is requested.
    """

    global PIPELINE

    if PIPELINE is not None:
        return PIPELINE

    print("\nLoading image model...")
    print("Model:", IMAGE_MODEL)
    print("Device:", DEVICE)

    try:

        dtype = torch.float16 if DEVICE in ("mps", "cuda") else torch.float32

        PIPELINE = AutoPipelineForText2Image.from_pretrained(
            IMAGE_MODEL,
            torch_dtype=dtype,
            variant="fp16" if DEVICE in ("mps", "cuda") else None,
        )

        PIPELINE = PIPELINE.to(DEVICE)

        # SDXL Turbo is designed for very few inference steps.
        print("Image model loaded successfully.")

        return PIPELINE

    except Exception as exc:

        print("\nCould not load the image model.")
        print("Reason:", exc)

        print("\nPossible fixes:")
        print("1. Check your internet connection for the first download.")
        print("2. Install/update diffusers, transformers and torch.")
        print("3. Make sure enough disk space is available.")
        print("4. On Apple Silicon, use a recent PyTorch version.")

        raise


# ============================================================
# OLLAMA PROMPT ENGINEERING
# ============================================================

PROMPT_SYSTEM = r"""
You are an expert image-prompt engineer.

Convert the user's natural-language image request into ONE detailed,
high-quality prompt for a text-to-image model.

Preserve the user's intended subject, action, environment, composition,
style, mood, lighting, camera/viewpoint, colors, materials and important
text.

Do not turn the request into a story.
Do not add unrelated subjects.
Do not answer the request in prose.
Return ONLY the final image-generation prompt.

If the user gives a simple request, enrich it naturally without changing
its meaning.

For diagrams, educational illustrations, mathematical figures, charts,
architecture, product concepts or scientific scenes, explicitly describe
the required layout and labels so the image model has a better chance of
following them.
"""


def enhance_prompt(user_text: str) -> str:
    """
    Ask Ollama to convert the user's text into a stronger image prompt.
    """

    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[
            {
                "role": "system",
                "content": PROMPT_SYSTEM,
            },
            {
                "role": "user",
                "content": user_text,
            },
        ],
        options={
            "temperature": 0.3,
        },
    )

    prompt = response["message"]["content"].strip()

    # Remove accidental markdown fences.
    prompt = re.sub(r"^```(?:text)?", "", prompt).strip()
    prompt = re.sub(r"```$", "", prompt).strip()

    return prompt


# ============================================================
# IMAGE GENERATION
# ============================================================

def generate_image(
    prompt: str,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    steps: int = 4,
    guidance: float = 0.0,
):
    """
    Generate an image using SDXL Turbo.

    SDXL Turbo generally works best with a small number of steps.
    """

    pipe = load_pipeline()

    print("\nGenerating image...")
    print("Prompt:")
    print(prompt)

    # SDXL Turbo works particularly well at 512x512.
    width = int(width)
    height = int(height)

    image = pipe(
        prompt=prompt,
        num_inference_steps=max(1, min(int(steps), 8)),
        guidance_scale=float(guidance),
        width=width,
        height=height,
    ).images[0]

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_file = (
        OUTPUT_DIR /
        f"image_{timestamp}.png"
    )

    image.save(output_file)

    return output_file


# ============================================================
# SAFE ERROR HANDLING
# ============================================================

def generate_from_user_text(user_text: str):
    """
    Complete user -> Ollama -> image pipeline.
    """

    try:

        print("\n" + "=" * 70)
        print("STEP 1: OLLAMA UNDERSTANDS YOUR REQUEST")
        print("=" * 70)

        enhanced = enhance_prompt(user_text)

        print("\nEnhanced prompt:")
        print(enhanced)


        print("\n" + "=" * 70)
        print("STEP 2: IMAGE GENERATION")
        print("=" * 70)

        output = generate_image(
            enhanced
        )

        print("\nImage generated successfully!")
        print("Saved to:")
        print(output)

        return output


    except KeyboardInterrupt:

        print("\nGeneration cancelled by user.")
        return None


    except Exception as exc:

        print("\nImage generation could not be completed.")
        print("Error:", type(exc).__name__)
        print("Details:", exc)

        return None


# ============================================================
# COMMAND-LINE INTERFACE
# ============================================================

def print_help():

    print(
        """
Commands:

  /help
      Show this help.

  /device
      Show the detected PyTorch device.

  /model
      Show the Ollama and image models.

  /exit
      Quit the program.

Examples:

  A futuristic city at night with flying cars

  A scientific illustration of the solar system

  A realistic photograph of a mountain village at sunrise

  An educational diagram showing the architecture of a computer network

  A mathematical illustration of a parabola y^2 = 8x,
  showing vertex, focus, directrix and axis

  A cinematic fantasy castle floating above clouds
"""
    )


def main():

    print("=" * 70)
    print("          OLLAMA UNIVERSAL IMAGE GENERATOR")
    print("=" * 70)

    print("Ollama model :", OLLAMA_MODEL)
    print("Image model  :", IMAGE_MODEL)
    print("Device       :", DEVICE)
    print("Output       :", OUTPUT_DIR.resolve())

    print(
        """
Type your image description and press Enter.
Type /help for commands.
Type /exit to stop.
"""
    )

    while True:

        try:

            user_text = input("\nImage request: ").strip()

        except (KeyboardInterrupt, EOFError):

            print("\nProgram stopped.")
            break


        if not user_text:
            print("Please enter an image description.")
            continue


        command = user_text.lower()

        if command == "/exit":
            print("Goodbye.")
            break

        if command == "/help":
            print_help()
            continue

        if command == "/device":
            print("Device:", DEVICE)
            continue

        if command == "/model":
            print("Ollama:", OLLAMA_MODEL)
            print("Image model:", IMAGE_MODEL)
            continue


        generate_from_user_text(
            user_text
        )


# ============================================================
# START
# ============================================================

if __name__ == "__main__":
    main()
