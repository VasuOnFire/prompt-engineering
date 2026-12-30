#!/usr/bin/env python3

# ================================================================
# EXPERIMENT-2 : MULTIMODAL PROMPTING EXPLORATION
# ================================================================
#
# AIM:
# Generate an image from a detailed text prompt.
# Feed the generated image into an image-understanding model.
# Compare the model caption with the original prompt.
# Calculate an alignment score.
#
# PIPELINE:
#
# Text Prompt
#     |
#     v
# Pollinations AI
#     |
#     v
# Generated Image
#     |
#     v
# Groq Qwen 3.8 27B Vision
#     |
#     v
# Image Caption + Detailed Analysis
#     |
#     v
# Keyword Alignment
#     |
#     v
# AI Alignment Judge
#     |
#     v
# Final Score
#
# FEATURES:
#   1. Full experiment
#   2. Demo experiment
#   3. Existing image analysis
#   4. Batch experiments
#   5. Experiment history
#   6. Pollinations diagnostic
#   7. Groq diagnostic
#   8. API model checking
#   9. JSON report
#  10. TXT report
#  11. Generated image saving
#  12. Secure runtime API-key input
#
# ================================================================

import os
import re
import json
import base64
import getpass
import textwrap
from pathlib import Path
from datetime import datetime
from urllib.parse import quote

import requests
from PIL import Image
from groq import Groq


# ================================================================
# CONFIGURATION
# ================================================================

APP_NAME = "Experiment-2: Multimodal Prompting Exploration"

POLLINATIONS_BASE_URL = "https://gen.pollinations.ai"

POLLINATIONS_IMAGE_MODEL = "flux"

# Current Groq multimodal model
GROQ_VISION_MODEL = "qwen/qwen3.8-27b"

# Same model can perform the text-only alignment evaluation
GROQ_JUDGE_MODEL = "qwen/qwen3.8-27b"

IMAGE_WIDTH = 1024
IMAGE_HEIGHT = 1024

REQUEST_TIMEOUT = 180

OUTPUT_DIR = Path("multimodal_output")
EXPERIMENTS_DIR = OUTPUT_DIR / "experiments"
HISTORY_FILE = OUTPUT_DIR / "experiments.json"


# ================================================================
# DEMO PROMPT
# ================================================================

DEMO_PROMPT = (
    "A red vintage bicycle leaning against a blue wooden door, "
    "yellow flowers in a basket on the handlebars, "
    "cobblestone street, bright sunny afternoon, "
    "photorealistic"
)


# ================================================================
# TERMINAL COLORS
# ================================================================

RESET = "\033[0m"
BOLD = "\033[1m"

RED = "\033[91m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
BLUE = "\033[94m"
MAGENTA = "\033[95m"
CYAN = "\033[96m"


def color(text, colour):
    return f"{colour}{text}{RESET}"


# ================================================================
# GLOBAL CLIENTS
# ================================================================

GROQ_CLIENT = None
GROQ_API_KEY = None
POLLINATIONS_API_KEY = None


# ================================================================
# DIRECTORY SETUP
# ================================================================

def setup_directories():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    EXPERIMENTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


# ================================================================
# BASIC UTILITIES
# ================================================================

def clear_screen():
    os.system(
        "clear" if os.name != "nt" else "cls"
    )


def pause():
    input(
        color(
            "\nPress ENTER to continue...",
            CYAN
        )
    )


def current_timestamp():
    return datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )


def safe_filename(value, max_length=60):

    value = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        value
    )

    value = value.strip("_")

    if not value:
        value = "experiment"

    return value[:max_length]


def mask_key(key):

    if not key:
        return "NOT SET"

    if len(key) <= 8:
        return "*" * len(key)

    return (
        key[:4]
        + "*" * max(4, len(key) - 8)
        + key[-4:]
    )


# ================================================================
# JSON EXTRACTION
# ================================================================

def extract_json(text):

    if not text:
        raise ValueError(
            "The AI returned an empty response."
        )

    text = text.strip()

    # Remove Markdown code fences
    text = re.sub(
        r"^```json\s*",
        "",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(
        r"^```\s*",
        "",
        text
    )

    text = re.sub(
        r"\s*```$",
        "",
        text
    )

    text = text.strip()

    # Direct JSON
    try:
        return json.loads(text)

    except json.JSONDecodeError:
        pass

    # Find JSON object inside response
    start = text.find("{")
    end = text.rfind("}")

    if start >= 0 and end > start:

        candidate = text[
            start:end + 1
        ]

        try:
            return json.loads(candidate)

        except json.JSONDecodeError:
            pass

    raise ValueError(
        "Unable to extract JSON from AI response.\n\n"
        + text[:2000]
    )


# ================================================================
# API KEY SETUP
# ================================================================

def setup_api_keys():

    global GROQ_API_KEY
    global POLLINATIONS_API_KEY
    global GROQ_CLIENT

    print()
    print(
        color(
            "=" * 72,
            CYAN
        )
    )

    print(
        color(
            "API KEY CONFIGURATION",
            BOLD + CYAN
        )
    )

    print(
        color(
            "=" * 72,
            CYAN
        )
    )

    print()
    print(
        "Keys are entered at runtime and are not saved by this program."
    )

    print()
    print(
        color(
            "Do NOT put your API keys directly inside this Python file.",
            YELLOW
        )
    )

    # ------------------------------------------------------------
    # GROQ
    # ------------------------------------------------------------

    while True:

        GROQ_API_KEY = getpass.getpass(
            "Enter Groq API key: "
        ).strip()

        if GROQ_API_KEY:
            break

        print(
            color(
                "Groq API key cannot be empty.",
                RED
            )
        )

    # ------------------------------------------------------------
    # POLLINATIONS
    # ------------------------------------------------------------

    while True:

        POLLINATIONS_API_KEY = getpass.getpass(
            "Enter Pollinations API key: "
        ).strip()

        if POLLINATIONS_API_KEY:
            break

        print(
            color(
                "Pollinations API key cannot be empty.",
                RED
            )
        )

    # ------------------------------------------------------------
    # GROQ CLIENT
    # ------------------------------------------------------------

    try:

        GROQ_CLIENT = Groq(
            api_key=GROQ_API_KEY
        )

        print()
        print(
            color(
                "[SUCCESS] Groq client initialized.",
                GREEN
            )
        )

        print(
            color(
                "[SUCCESS] Pollinations key loaded.",
                GREEN
            )
        )

        return True

    except Exception as error:

        print(
            color(
                f"[ERROR] Groq initialization failed:\n{error}",
                RED
            )
        )

        return False


# ================================================================
# POLLINATIONS REQUEST HEADERS
# ================================================================

def pollinations_headers():

    return {
        "Authorization":
            f"Bearer {POLLINATIONS_API_KEY}",

        "Accept":
            "image/*",

        "User-Agent":
            "Multimodal-Prompting-Experiment/2.0",
    }


# ================================================================
# POLLINATIONS IMAGE URL
# ================================================================

def pollinations_image_url(prompt):

    encoded_prompt = quote(
        prompt,
        safe=""
    )

    return (
        f"{POLLINATIONS_BASE_URL}/image/"
        f"{encoded_prompt}"
    )


# ================================================================
# POLLINATIONS DIAGNOSTIC
# ================================================================

def test_pollinations():

    print()
    print(
        color(
            "=" * 72,
            CYAN
        )
    )

    print(
        color(
            "POLLINATIONS API TEST",
            BOLD + CYAN
        )
    )

    print(
        color(
            "=" * 72,
            CYAN
        )
    )

    if not POLLINATIONS_API_KEY:

        print(
            color(
                "Pollinations key is not loaded.",
                RED
            )
        )

        return False

    print(
        f"\nKey: {mask_key(POLLINATIONS_API_KEY)}"
    )

    prompt = "A simple red apple on a white table"

    url = pollinations_image_url(
        prompt
    )

    print()
    print(
        "Testing authenticated image generation..."
    )

    try:

        response = requests.get(
            url,
            headers=pollinations_headers(),
            params={
                "model":
                    POLLINATIONS_IMAGE_MODEL,

                "width":
                    256,

                "height":
                    256,

                "nologo":
                    "true",
            },
            timeout=REQUEST_TIMEOUT
        )

        print(
            f"HTTP Status: "
            f"{response.status_code}"
        )

        print(
            f"Content-Type: "
            f"{response.headers.get('content-type', 'unknown')}"
        )

        # --------------------------------------------------------
        # SUCCESS
        # --------------------------------------------------------

        if response.status_code == 200:

            if len(response.content) == 0:

                print(
                    color(
                        "ERROR: Empty response.",
                        RED
                    )
                )

                return False

            print(
                color(
                    "\n[SUCCESS] Pollinations image API works.",
                    GREEN
                )
            )

            return True

        # --------------------------------------------------------
        # AUTH ERROR
        # --------------------------------------------------------

        if response.status_code in (401, 403):

            print()
            print(
                color(
                    "AUTHENTICATION FAILED.",
                    RED
                )
            )

            print(
                "\nPollinations response:"
            )

            print(
                response.text[:1500]
            )

            print()
            print(
                color(
                    "Check that the key is active and authorized "
                    "for image generation.",
                    YELLOW
                )
            )

            return False

        # --------------------------------------------------------
        # OTHER ERROR
        # --------------------------------------------------------

        print()
        print(
            color(
                "Pollinations returned an error:",
                RED
            )
        )

        print(
            response.text[:2000]
        )

        return False

    except requests.Timeout:

        print(
            color(
                "Request timed out.",
                RED
            )
        )

        return False

    except requests.RequestException as error:

        print(
            color(
                f"Network error:\n{error}",
                RED
            )
        )

        return False


# ================================================================
# GROQ DIAGNOSTIC
# ================================================================

def test_groq():

    print()
    print(
        color(
            "=" * 72,
            CYAN
        )
    )

    print(
        color(
            "GROQ API TEST",
            BOLD + CYAN
        )
    )

    print(
        color(
            "=" * 72,
            CYAN
        )
    )

    try:

        completion = GROQ_CLIENT.chat.completions.create(

            model=GROQ_JUDGE_MODEL,

            messages=[
                {
                    "role": "user",
                    "content":
                        "Reply with exactly: GROQ API OK"
                }
            ],

            temperature=0,

            max_completion_tokens=30
        )

        answer = (
            completion
            .choices[0]
            .message
            .content
        )

        print()
        print(
            color(
                "[SUCCESS] Groq API is working.",
                GREEN
            )
        )

        print(
            f"Response: {answer}"
        )

        return True

    except Exception as error:

        print(
            color(
                f"[ERROR] Groq API failed:\n{error}",
                RED
            )
        )

        return False


# ================================================================
# TEXT → IMAGE
# ================================================================

def generate_image(
    prompt,
    output_path
):

    print()
    print(
        color(
            "=" * 72,
            BLUE
        )
    )

    print(
        color(
            "TEXT → IMAGE",
            BOLD + BLUE
        )
    )

    print(
        color(
            "=" * 72,
            BLUE
        )
    )

    print()
    print(
        color(
            "Original Prompt:",
            YELLOW
        )
    )

    print(
        textwrap.fill(
            prompt,
            width=78
        )
    )

    print()
    print(
        "Generating image using Pollinations..."
    )

    url = pollinations_image_url(
        prompt
    )

    try:

        response = requests.get(

            url,

            headers=pollinations_headers(),

            params={
                "model":
                    POLLINATIONS_IMAGE_MODEL,

                "width":
                    IMAGE_WIDTH,

                "height":
                    IMAGE_HEIGHT,

                "nologo":
                    "true",
            },

            timeout=REQUEST_TIMEOUT
        )

        print(
            f"HTTP Status: {response.status_code}"
        )

        # --------------------------------------------------------
        # AUTH FAILURE
        # --------------------------------------------------------

        if response.status_code in (401, 403):

            print()

            print(
                color(
                    "Pollinations authentication failed.",
                    RED
                )
            )

            print(
                response.text[:2000]
            )

            print()
            print(
                color(
                    "Run option 6 → API Diagnostics "
                    "to test your key.",
                    YELLOW
                )
            )

            return False

        # --------------------------------------------------------
        # OTHER FAILURE
        # --------------------------------------------------------

        if response.status_code != 200:

            print(
                color(
                    f"Pollinations HTTP error: "
                    f"{response.status_code}",
                    RED
                )
            )

            print(
                response.text[:2000]
            )

            return False

        if not response.content:

            print(
                color(
                    "Pollinations returned an empty image.",
                    RED
                )
            )

            return False

        # --------------------------------------------------------
        # SAVE
        # --------------------------------------------------------

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(
            output_path,
            "wb"
        ) as file:

            file.write(
                response.content
            )

        # --------------------------------------------------------
        # VALIDATE IMAGE
        # --------------------------------------------------------

        try:

            with Image.open(
                output_path
            ) as image:

                image.verify()

        except Exception:

            print(
                color(
                    "Response was not a valid image.",
                    RED
                )
            )

            return False

        print()
        print(
            color(
                "[SUCCESS] Image generated.",
                GREEN
            )
        )

        print(
            f"Saved to:\n{output_path}"
        )

        return True

    except requests.Timeout:

        print(
            color(
                "Pollinations request timed out.",
                RED
            )
        )

        return False

    except requests.RequestException as error:

        print(
            color(
                f"Network error:\n{error}",
                RED
            )
        )

        return False

    except Exception as error:

        print(
            color(
                f"Image generation error:\n{error}",
                RED
            )
        )

        return False


# ================================================================
# IMAGE → DATA URL
# ================================================================

def image_to_data_url(
    image_path
):

    image_path = Path(
        image_path
    )

    if not image_path.exists():

        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    extension = (
        image_path
        .suffix
        .lower()
    )

    mime_types = {

        ".jpg":
            "image/jpeg",

        ".jpeg":
            "image/jpeg",

        ".png":
            "image/png",

        ".webp":
            "image/webp",
    }

    mime_type = mime_types.get(
        extension,
        "image/png"
    )

    with open(
        image_path,
        "rb"
    ) as file:

        encoded = base64.b64encode(
            file.read()
        ).decode(
            "utf-8"
        )

    return (
        f"data:{mime_type};base64,{encoded}"
    )


# ================================================================
# IMAGE → VISION ANALYSIS
# ================================================================

def analyze_image(
    image_path,
    original_prompt=""
):

    print()
    print(
        color(
            "=" * 72,
            MAGENTA
        )
    )

    print(
        color(
            "IMAGE → VISION MODEL",
            BOLD + MAGENTA
        )
    )

    print(
        color(
            "=" * 72,
            MAGENTA
        )
    )

    print(
        f"\nImage: {image_path}"
    )

    try:

        data_url = image_to_data_url(
            image_path
        )

        # --------------------------------------------------------
        # VISION SYSTEM PROMPT
        # --------------------------------------------------------

        system_prompt = """
You are an expert computer-vision analysis system.

Analyze the supplied image carefully.

Your job is to describe ONLY what is actually visible.

Return valid JSON.

Required JSON structure:

{
    "caption": "...",
    "detailed_description": "...",
    "objects": [],
    "colors": [],
    "environment": [],
    "actions": [],
    "composition": [],
    "style": [],
    "text_visible": [],
    "confidence": 0
}

Rules:

caption:
Give one concise natural-language description.

detailed_description:
Describe the complete visible scene.

objects:
List important visible objects.

colors:
List important visible colors.

environment:
Describe the setting/background.

actions:
Describe visible actions or relationships.

composition:
Describe spatial arrangement.

style:
Describe visual style.

text_visible:
List readable text if any.

confidence:
Number from 0 to 100.

Do not invent invisible details.
"""

        # --------------------------------------------------------
        # USER PROMPT
        # --------------------------------------------------------

        user_prompt = """
Analyze this generated image.

Describe what you can actually see.

Do not simply copy the original generation prompt.
"""

        if original_prompt:

            user_prompt += f"""

The original generation prompt was:

{original_prompt}

Use this only as comparison context.
Do not assume that every requested object actually
appears in the image.
"""

        # --------------------------------------------------------
        # GROQ REQUEST
        # --------------------------------------------------------

        completion = GROQ_CLIENT.chat.completions.create(

            model=GROQ_VISION_MODEL,

            messages=[

                {
                    "role":
                        "system",

                    "content":
                        system_prompt
                },

                {
                    "role":
                        "user",

                    "content": [

                        {
                            "type":
                                "text",

                            "text":
                                user_prompt
                        },

                        {
                            "type":
                                "image_url",

                            "image_url": {

                                "url":
                                    data_url
                            }
                        }
                    ]
                }
            ],

            temperature=0,

            max_completion_tokens=1800,

            response_format={
                "type":
                    "json_object"
            }
        )

        response_text = (
            completion
            .choices[0]
            .message
            .content
        )

        result = extract_json(
            response_text
        )

        print()
        print(
            color(
                "[SUCCESS] Vision analysis completed.",
                GREEN
            )
        )

        print()
        print(
            color(
                "MODEL CAPTION:",
                YELLOW
            )
        )

        print(
            textwrap.fill(
                result.get(
                    "caption",
                    ""
                ),
                width=78
            )
        )

        return result

    except Exception as error:

        print()
        print(
            color(
                f"Vision analysis failed:\n{error}",
                RED
            )
        )

        return None


# ================================================================
# KEYWORD PROCESSING
# ================================================================

STOPWORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "with",
    "on",
    "in",
    "at",
    "of",
    "to",
    "for",
    "from",
    "is",
    "are",
    "be",
    "this",
    "that",
    "scene",
    "image",
    "photo",
    "picture",
    "photorealistic",
}


def normalize_word(word):

    word = word.lower()

    word = re.sub(
        r"[^a-z0-9-]",
        "",
        word
    )

    # Simple plural handling
    if word.endswith("ies"):

        word = (
            word[:-3]
            + "y"
        )

    elif (
        word.endswith("s")
        and not word.endswith("ss")
    ):

        word = word[:-1]

    return word


def extract_keywords(text):

    words = re.findall(
        r"\b[a-zA-Z][a-zA-Z0-9-]*\b",
        text.lower()
    )

    keywords = []

    for word in words:

        normalized = normalize_word(
            word
        )

        if (
            len(normalized) >= 3
            and normalized not in STOPWORDS
        ):

            if normalized not in keywords:

                keywords.append(
                    normalized
                )

    return keywords


# ================================================================
# KEYWORD ALIGNMENT
# ================================================================

def calculate_keyword_alignment(
    original_prompt,
    vision_analysis
):

    caption = vision_analysis.get(
        "caption",
        ""
    )

    description = vision_analysis.get(
        "detailed_description",
        ""
    )

    prompt_keywords = extract_keywords(
        original_prompt
    )

    vision_keywords = set(
        extract_keywords(
            caption
            + " "
            + description
        )
    )

    matched = []
    missing = []

    for keyword in prompt_keywords:

        if keyword in vision_keywords:

            matched.append(
                keyword
            )

        else:

            missing.append(
                keyword
            )

    if prompt_keywords:

        score = (
            len(matched)
            / len(prompt_keywords)
        ) * 100

    else:

        score = 0

    return {

        "prompt_keywords":
            prompt_keywords,

        "matched_keywords":
            matched,

        "missing_keywords":
            missing,

        "score":
            round(score, 2)
    }


# ================================================================
# AI ALIGNMENT JUDGE
# ================================================================

def judge_alignment(
    original_prompt,
    vision_analysis
):

    print()
    print(
        color(
            "=" * 72,
            YELLOW
        )
    )

    print(
        color(
            "AI ALIGNMENT JUDGE",
            BOLD + YELLOW
        )
    )

    print(
        color(
            "=" * 72,
            YELLOW
        )
    )

    caption = vision_analysis.get(
        "caption",
        ""
    )

    description = vision_analysis.get(
        "detailed_description",
        ""
    )

    judge_prompt = f"""
Evaluate how accurately the generated image matches
the original text prompt.

ORIGINAL PROMPT:
{original_prompt}

VISION CAPTION:
{caption}

VISION DETAILED DESCRIPTION:
{description}

Score each category from 0 to 100.

subject:
Main subject accuracy.

objects:
Requested objects.

environment:
Requested environment/background.

actions:
Requested actions and relationships.

colors:
Requested important colors.

composition:
Spatial arrangement.

style:
Requested artistic/visual style.

overall:
Overall semantic and visual alignment.

Be strict but fair.

Return ONLY JSON:

{{
    "subject": 0,
    "objects": 0,
    "environment": 0,
    "actions": 0,
    "colors": 0,
    "composition": 0,
    "style": 0,
    "overall": 0,
    "strengths": [],
    "missing_or_incorrect": [],
    "reasoning": "..."
}}
"""

    try:

        completion = GROQ_CLIENT.chat.completions.create(

            model=GROQ_JUDGE_MODEL,

            messages=[

                {
                    "role":
                        "system",

                    "content":
                        "You are a strict image-prompt "
                        "alignment evaluator."
                },

                {
                    "role":
                        "user",

                    "content":
                        judge_prompt
                }
            ],

            temperature=0,

            max_completion_tokens=1800,

            response_format={
                "type":
                    "json_object"
            }
        )

        response_text = (
            completion
            .choices[0]
            .message
            .content
        )

        result = extract_json(
            response_text
        )

        print()
        print(
            color(
                "[SUCCESS] Alignment evaluation completed.",
                GREEN
            )
        )

        return result

    except Exception as error:

        print(
            color(
                f"Alignment judge failed:\n{error}",
                RED
            )
        )

        return None


# ================================================================
# FINAL SCORE
# ================================================================

def calculate_final_score(
    keyword_result,
    judge_result
):

    keyword_score = float(
        keyword_result.get(
            "score",
            0
        )
    )

    ai_score = float(
        judge_result.get(
            "overall",
            0
        )
    )

    # ------------------------------------------------------------
    # WEIGHTING
    #
    # Keyword alignment = 35%
    # AI visual/semantic alignment = 65%
    # ------------------------------------------------------------

    final_score = (
        keyword_score * 0.35
        +
        ai_score * 0.65
    )

    return round(
        final_score,
        2
    )


# ================================================================
# SCORE LABEL
# ================================================================

def score_label(score):

    if score >= 90:
        return "EXCELLENT"

    if score >= 80:
        return "VERY GOOD"

    if score >= 70:
        return "GOOD"

    if score >= 60:
        return "MODERATE"

    if score >= 40:
        return "WEAK"

    return "POOR"


# ================================================================
# SAVE EXPERIMENT
# ================================================================

def save_experiment(
    experiment_path,
    result
):

    json_path = (
        experiment_path
        / "result.json"
    )

    report_path = (
        experiment_path
        / "report.txt"
    )

    # ------------------------------------------------------------
    # JSON
    # ------------------------------------------------------------

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            indent=4,
            ensure_ascii=False
        )

    # ------------------------------------------------------------
    # TEXT REPORT
    # ------------------------------------------------------------

    vision = result.get(
        "vision_analysis",
        {}
    )

    keyword = result.get(
        "keyword_alignment",
        {}
    )

    judge = result.get(
        "ai_alignment",
        {}
    )

    final_score = result.get(
        "final_score",
        0
    )

    report = []

    report.append(
        "=" * 75
    )

    report.append(
        "EXPERIMENT-2: MULTIMODAL PROMPTING EXPLORATION"
    )

    report.append(
        "=" * 75
    )

    report.append("")

    report.append(
        f"Experiment ID: "
        f"{result.get('experiment_id')}"
    )

    report.append(
        f"Timestamp: "
        f"{result.get('timestamp')}"
    )

    report.append("")

    report.append(
        "1. ORIGINAL TEXT PROMPT"
    )

    report.append(
        "-" * 75
    )

    report.append(
        result.get(
            "original_prompt",
            ""
        )
    )

    report.append("")

    report.append(
        "2. GENERATED IMAGE"
    )

    report.append(
        "-" * 75
    )

    report.append(
        result.get(
            "generated_image",
            ""
        )
    )

    report.append("")

    report.append(
        "3. IMAGE-UNDERSTANDING MODEL CAPTION"
    )

    report.append(
        "-" * 75
    )

    report.append(
        vision.get(
            "caption",
            ""
        )
    )

    report.append("")

    report.append(
        "4. DETAILED IMAGE DESCRIPTION"
    )

    report.append(
        "-" * 75
    )

    report.append(
        vision.get(
            "detailed_description",
            ""
        )
    )

    report.append("")

    report.append(
        "5. KEYWORD ALIGNMENT"
    )

    report.append(
        "-" * 75
    )

    report.append(
        f"Score: "
        f"{keyword.get('score', 0)}/100"
    )

    report.append(
        "Matched keywords: "
        + ", ".join(
            keyword.get(
                "matched_keywords",
                []
            )
        )
    )

    report.append(
        "Missing keywords: "
        + ", ".join(
            keyword.get(
                "missing_keywords",
                []
            )
        )
    )

    report.append("")

    report.append(
        "6. AI ALIGNMENT JUDGE"
    )

    report.append(
        "-" * 75
    )

    categories = [
        "subject",
        "objects",
        "environment",
        "actions",
        "colors",
        "composition",
        "style",
        "overall",
    ]

    for category in categories:

        report.append(
            f"{category.capitalize():15}"
            f": "
            f"{judge.get(category, 0)}/100"
        )

    report.append("")

    report.append(
        "Strengths:"
    )

    for item in judge.get(
        "strengths",
        []
    ):

        report.append(
            f"  + {item}"
        )

    report.append("")

    report.append(
        "Missing / Incorrect:"
    )

    for item in judge.get(
        "missing_or_incorrect",
        []
    ):

        report.append(
            f"  - {item}"
        )

    report.append("")

    report.append(
        "AI Reasoning:"
    )

    report.append(
        judge.get(
            "reasoning",
            ""
        )
    )

    report.append("")

    report.append(
        "=" * 75
    )

    report.append(
        f"FINAL ALIGNMENT SCORE: "
        f"{final_score}/100"
    )

    report.append(
        f"RATING: "
        f"{score_label(final_score)}"
    )

    report.append(
        "=" * 75
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "\n".join(report)
        )

    return (
        json_path,
        report_path
    )


# ================================================================
# HISTORY
# ================================================================

def load_history():

    if not HISTORY_FILE.exists():

        return []

    try:

        with open(
            HISTORY_FILE,
            "r",
            encoding="utf-8"
        ) as file:

            return json.load(file)

    except Exception:

        return []


def save_history(history):

    with open(
        HISTORY_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            history,
            file,
            indent=4,
            ensure_ascii=False
        )


def add_to_history(result):

    history = load_history()

    history.append({

        "experiment_id":
            result.get(
                "experiment_id"
            ),

        "timestamp":
            result.get(
                "timestamp"
            ),

        "prompt":
            result.get(
                "original_prompt"
            ),

        "final_score":
            result.get(
                "final_score"
            ),

        "rating":
            result.get(
                "rating"
            ),

        "experiment_path":
            result.get(
                "experiment_path"
            )
    })

    save_history(
        history
    )


# ================================================================
# FULL EXPERIMENT
# ================================================================

def run_full_experiment(
    prompt
):

    setup_directories()

    experiment_id = (
        current_timestamp()
        + "_"
        + safe_filename(
            prompt[:45]
        )
    )

    experiment_path = (
        EXPERIMENTS_DIR
        / experiment_id
    )

    experiment_path.mkdir(
        parents=True,
        exist_ok=True
    )

    image_path = (
        experiment_path
        / "generated_image.png"
    )

    print()
    print(
        color(
            "=" * 75,
            CYAN
        )
    )

    print(
        color(
            "MULTIMODAL EXPERIMENT STARTED",
            BOLD + CYAN
        )
    )

    print(
        color(
            "=" * 75,
            CYAN
        )
    )

    # ============================================================
    # STEP 1
    # ============================================================

    print()
    print(
        color(
            "STEP 1/5 — TEXT → IMAGE",
            BOLD + BLUE
        )
    )

    success = generate_image(
        prompt,
        image_path
    )

    if not success:

        return None

    # ============================================================
    # STEP 2
    # ============================================================

    print()
    print(
        color(
            "STEP 2/5 — IMAGE → CAPTION",
            BOLD + MAGENTA
        )
    )

    vision_result = analyze_image(
        image_path,
        prompt
    )

    if not vision_result:

        return None

    # ============================================================
    # STEP 3
    # ============================================================

    print()
    print(
        color(
            "STEP 3/5 — KEYWORD ALIGNMENT",
            BOLD + YELLOW
        )
    )

    keyword_result = (
        calculate_keyword_alignment(
            prompt,
            vision_result
        )
    )

    print()

    print(
        f"Keyword score: "
        f"{keyword_result['score']}/100"
    )

    print(
        "Matched: "
        + ", ".join(
            keyword_result[
                "matched_keywords"
            ]
        )
    )

    print(
        "Missing: "
        + ", ".join(
            keyword_result[
                "missing_keywords"
            ]
        )
    )

    # ============================================================
    # STEP 4
    # ============================================================

    print()
    print(
        color(
            "STEP 4/5 — AI ALIGNMENT JUDGE",
            BOLD + YELLOW
        )
    )

    judge_result = judge_alignment(
        prompt,
        vision_result
    )

    if not judge_result:

        return None

    # ============================================================
    # STEP 5
    # ============================================================

    print()
    print(
        color(
            "STEP 5/5 — FINAL SCORE",
            BOLD + GREEN
        )
    )

    final_score = calculate_final_score(
        keyword_result,
        judge_result
    )

    # ============================================================
    # RESULT OBJECT
    # ============================================================

    result = {

        "experiment_id":
            experiment_id,

        "timestamp":
            datetime.now().isoformat(),

        "original_prompt":
            prompt,

        "image_model":
            POLLINATIONS_IMAGE_MODEL,

        "vision_model":
            GROQ_VISION_MODEL,

        "judge_model":
            GROQ_JUDGE_MODEL,

        "generated_image":
            str(
                image_path.absolute()
            ),

        "vision_analysis":
            vision_result,

        "keyword_alignment":
            keyword_result,

        "ai_alignment":
            judge_result,

        "final_score":
            final_score,

        "rating":
            score_label(
                final_score
            ),

        "experiment_path":
            str(
                experiment_path.absolute()
            )
    }

    # ============================================================
    # SAVE
    # ============================================================

    json_path, report_path = save_experiment(
        experiment_path,
        result
    )

    add_to_history(
        result
    )

    # ============================================================
    # DISPLAY FINAL RESULT
    # ============================================================

    print()
    print(
        color(
            "=" * 75,
            GREEN
        )
    )

    print(
        color(
            "EXPERIMENT COMPLETED",
            BOLD + GREEN
        )
    )

    print(
        color(
            "=" * 75,
            GREEN
        )
    )

    print()

    print(
        color(
            f"FINAL SCORE: {final_score}/100",
            BOLD + GREEN
        )
    )

    print(
        f"RATING: {score_label(final_score)}"
    )

    print()
    print(
        f"Generated image:\n{image_path.absolute()}"
    )

    print()
    print(
        f"JSON result:\n{json_path.absolute()}"
    )

    print()
    print(
        f"Text report:\n{report_path.absolute()}"
    )

    print()
    print(
        color(
            "AI JUDGE REASONING:",
            CYAN
        )
    )

    print(
        judge_result.get(
            "reasoning",
            ""
        )
    )

    return result


# ================================================================
# CUSTOM EXPERIMENT
# ================================================================

def custom_experiment():

    print()
    print(
        color(
            "ENTER IMAGE GENERATION PROMPT",
            BOLD + CYAN
        )
    )

    print()

    prompt = input(
        "Prompt: "
    ).strip()

    if not prompt:

        print(
            color(
                "Prompt cannot be empty.",
                RED
            )
        )

        return

    run_full_experiment(
        prompt
    )


# ================================================================
# DEMO EXPERIMENT
# ================================================================

def demo_experiment():

    print()
    print(
        color(
            "DEMO EXPERIMENT",
            BOLD + CYAN
        )
    )

    print()

    print(
        textwrap.fill(
            DEMO_PROMPT,
            width=78
        )
    )

    print()

    run_full_experiment(
        DEMO_PROMPT
    )


# ================================================================
# EXISTING IMAGE
# ================================================================

def analyze_existing_image():

    print()
    print(
        color(
            "ANALYZE EXISTING IMAGE",
            BOLD + MAGENTA
        )
    )

    print()

    image_path = input(
        "Enter image path: "
    ).strip()

    if not image_path:

        return

    image_path = Path(
        image_path
    ).expanduser()

    if not image_path.exists():

        print(
            color(
                "Image file not found.",
                RED
            )
        )

        return

    original_prompt = input(
        "\nOriginal prompt "
        "(optional): "
    ).strip()

    vision_result = analyze_image(
        image_path,
        original_prompt
    )

    if not vision_result:

        return

    if original_prompt:

        keyword_result = (
            calculate_keyword_alignment(
                original_prompt,
                vision_result
            )
        )

        print()
        print(
            f"Keyword alignment: "
            f"{keyword_result['score']}/100"
        )

        judge_result = judge_alignment(
            original_prompt,
            vision_result
        )

        if judge_result:

            final_score = (
                calculate_final_score(
                    keyword_result,
                    judge_result
                )
            )

            print()
            print(
                color(
                    f"FINAL ALIGNMENT: "
                    f"{final_score}/100",
                    BOLD + GREEN
                )
            )


# ================================================================
# BATCH EXPERIMENTS
# ================================================================

def batch_experiments():

    print()
    print(
        color(
            "BATCH EXPERIMENTS",
            BOLD + CYAN
        )
    )

    print()
    print(
        "Enter prompts one by one."
    )

    print(
        "Press ENTER without text to finish."
    )

    prompts = []

    while True:

        prompt = input(
            f"Prompt {len(prompts) + 1}: "
        ).strip()

        if not prompt:

            break

        prompts.append(
            prompt
        )

    if not prompts:

        print(
            color(
                "No prompts entered.",
                YELLOW
            )
        )

        return

    results = []

    for index, prompt in enumerate(
        prompts,
        start=1
    ):

        print()
        print(
            color(
                f"BATCH {index}/{len(prompts)}",
                BOLD + BLUE
            )
        )

        try:

            result = run_full_experiment(
                prompt
            )

            if result:

                results.append(
                    result
                )

        except KeyboardInterrupt:

            print(
                color(
                    "\nBatch interrupted.",
                    YELLOW
                )
            )

            break

        except Exception as error:

            print(
                color(
                    f"Experiment error: {error}",
                    RED
                )
            )

    # ------------------------------------------------------------
    # BATCH SUMMARY
    # ------------------------------------------------------------

    if not results:

        return

    scores = [
        item.get(
            "final_score",
            0
        )
        for item in results
    ]

    average = (
        sum(scores)
        / len(scores)
    )

    print()
    print(
        color(
            "=" * 72,
            GREEN
        )
    )

    print(
        color(
            "BATCH SUMMARY",
            BOLD + GREEN
        )
    )

    print(
        color(
            "=" * 72,
            GREEN
        )
    )

    for item in results:

        print(
            f"\n{item['experiment_id']}"
        )

        print(
            f"Score: "
            f"{item['final_score']}/100"
        )

        print(
            f"Rating: "
            f"{item['rating']}"
        )

    print()
    print(
        color(
            f"AVERAGE SCORE: {average:.2f}/100",
            BOLD + GREEN
        )
    )


# ================================================================
# HISTORY
# ================================================================

def show_history():

    print()
    print(
        color(
            "EXPERIMENT HISTORY",
            BOLD + CYAN
        )
    )

    print(
        color(
            "=" * 72,
            CYAN
        )
    )

    history = load_history()

    if not history:

        print(
            "\nNo experiment history found."
        )

        return

    for index, item in enumerate(
        reversed(history),
        start=1
    ):

        print()

        print(
            f"{index}. "
            f"{item.get('experiment_id')}"
        )

        print(
            f"   Score  : "
            f"{item.get('final_score')}/100"
        )

        print(
            f"   Rating : "
            f"{item.get('rating')}"
        )

        print(
            f"   Prompt : "
            f"{item.get('prompt')}"
        )


# ================================================================
# CONFIGURATION
# ================================================================

def show_configuration():

    print()
    print(
        color(
            "CONFIGURATION",
            BOLD + CYAN
        )
    )

    print(
        color(
            "=" * 72,
            CYAN
        )
    )

    print(
        f"\nApplication:"
        f"\n  {APP_NAME}"
    )

    print(
        f"\nPollinations:"
        f"\n  URL   : {POLLINATIONS_BASE_URL}"
        f"\n  Model : {POLLINATIONS_IMAGE_MODEL}"
    )

    print(
        f"\nGroq:"
        f"\n  Vision : {GROQ_VISION_MODEL}"
        f"\n  Judge  : {GROQ_JUDGE_MODEL}"
    )

    print(
        f"\nImage:"
        f"\n  Width  : {IMAGE_WIDTH}"
        f"\n  Height : {IMAGE_HEIGHT}"
    )

    print(
        f"\nOutput:"
        f"\n  {OUTPUT_DIR.absolute()}"
    )

    print(
        f"\nPollinations Key:"
        f"\n  {mask_key(POLLINATIONS_API_KEY)}"
    )

    print(
        f"\nGroq Client:"
        f"\n  {'READY' if GROQ_CLIENT else 'NOT READY'}"
    )


# ================================================================
# OPEN OUTPUT DIRECTORY
# ================================================================

def open_output_folder():

    setup_directories()

    path = OUTPUT_DIR.absolute()

    print()
    print(
        f"Output folder:\n{path}"
    )

    if os.name == "posix":

        os.system(
            f'open "{path}"'
        )

    elif os.name == "nt":

        os.system(
            f'explorer "{path}"'
        )


# ================================================================
# API DIAGNOSTICS MENU
# ================================================================

def api_diagnostics():

    print()
    print(
        color(
            "API DIAGNOSTICS",
            BOLD + CYAN
        )
    )

    print()

    print(
        "1. Test Pollinations"
    )

    print(
        "2. Test Groq"
    )

    print(
        "3. Test Both"
    )

    choice = input(
        "\nChoice: "
    ).strip()

    if choice == "1":

        test_pollinations()

    elif choice == "2":

        test_groq()

    elif choice == "3":

        test_pollinations()

        print()

        test_groq()

    else:

        print(
            color(
                "Invalid choice.",
                RED
            )
        )


# ================================================================
# MENU
# ================================================================

def show_menu():

    print()
    print(
        color(
            "=" * 75,
            CYAN
        )
    )

    print(
        color(
            "EXPERIMENT-2: MULTIMODAL PROMPTING EXPLORATION",
            BOLD + CYAN
        )
    )

    print(
        color(
            "=" * 75,
            CYAN
        )
    )

    print()

    print(
        "1. Run Full Experiment"
    )

    print(
        "2. Run Demo Experiment"
    )

    print(
        "3. Analyze Existing Image"
    )

    print(
        "4. Batch Experiments"
    )

    print(
        "5. Experiment History"
    )

    print(
        "6. API Diagnostics"
    )

    print(
        "7. Open Output Folder"
    )

    print(
        "8. Show Configuration"
    )

    print(
        "9. Exit"
    )


# ================================================================
# MAIN
# ================================================================

def main():

    clear_screen()

    setup_directories()

    print(
        color(
            "=" * 75,
            CYAN
        )
    )

    print(
        color(
            APP_NAME,
            BOLD + CYAN
        )
    )

    print(
        color(
            "=" * 75,
            CYAN
        )
    )

    print()
    print(
        "TEXT → IMAGE → VISION → ALIGNMENT → SCORE"
    )

    # ------------------------------------------------------------
    # API SETUP
    # ------------------------------------------------------------

    if not setup_api_keys():

        print(
            color(
                "\nAPI setup failed.",
                RED
            )
        )

        return

    # ------------------------------------------------------------
    # INITIAL GROQ TEST
    # ------------------------------------------------------------

    print()
    print(
        "Testing Groq connection..."
    )

    test_groq()

    print()
    print(
        color(
            "Pollinations will be tested before image generation.",
            YELLOW
        )
    )

    pause()

    # ------------------------------------------------------------
    # MAIN LOOP
    # ------------------------------------------------------------

    while True:

        clear_screen()

        show_menu()

        choice = input(
            "\nSelect option: "
        ).strip()

        try:

            if choice == "1":

                custom_experiment()

                pause()

            elif choice == "2":

                demo_experiment()

                pause()

            elif choice == "3":

                analyze_existing_image()

                pause()

            elif choice == "4":

                batch_experiments()

                pause()

            elif choice == "5":

                show_history()

                pause()

            elif choice == "6":

                api_diagnostics()

                pause()

            elif choice == "7":

                open_output_folder()

                pause()

            elif choice == "8":

                show_configuration()

                pause()

            elif choice == "9":

                print()
                print(
                    color(
                        "Thank you. Exiting...",
                        GREEN
                    )
                )

                break

            else:

                print(
                    color(
                        "Invalid option.",
                        RED
                    )
                )

                pause()

        except KeyboardInterrupt:

            print()
            print(
                color(
                    "Operation cancelled.",
                    YELLOW
                )
            )

            pause()

        except Exception as error:

            print()
            print(
                color(
                    f"Unexpected error:\n{error}",
                    RED
                )
            )

            pause()


# ================================================================
# ENTRY POINT
# ================================================================

if __name__ == "__main__":

    main()
