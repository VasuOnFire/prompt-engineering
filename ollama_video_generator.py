import os
import json
import subprocess
from pathlib import Path

import ollama
from PIL import Image, ImageDraw

# =========================
# CONFIGURATION
# =========================

OLLAMA_MODEL = "llama3.2"

VIDEO_WIDTH = 1280
VIDEO_HEIGHT = 720
SCENE_DURATION = 5

OUTPUT_DIR = Path("ai_video_output")
SCENE_DIR = OUTPUT_DIR / "scenes"

OUTPUT_DIR.mkdir(exist_ok=True)
SCENE_DIR.mkdir(exist_ok=True)


# =========================
# OLLAMA STORYBOARD
# =========================

def create_storyboard(user_text):

    prompt = f"""
You are an AI video director.

Create a short cinematic video storyboard based on this idea:

"{user_text}"

Return ONLY valid JSON in this format:

{{
    "title": "video title",
    "scenes": [
        {{
            "description": "detailed visual description",
            "caption": "short caption"
        }}
    ]
}}

Create 5 scenes.

Each scene should contain:
- cinematic visual description
- environment
- lighting
- camera style
- subject/action

Do not include markdown.
"""

    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    content = response["message"]["content"].strip()

    # Remove accidental markdown fences
    content = content.replace("```json", "")
    content = content.replace("```", "")
    content = content.strip()

    return json.loads(content)


# =========================
# CREATE PLACEHOLDER IMAGE
# =========================

def create_scene_image(description, scene_number):

    """
    Simple fallback image generator.

    You can replace this function with
    Stable Diffusion / Flux / another
    image generation model later.
    """

    image = Image.new(
        "RGB",
        (VIDEO_WIDTH, VIDEO_HEIGHT),
        (20, 25, 40)
    )

    draw = ImageDraw.Draw(image)

    # Title
    draw.text(
        (60, 60),
        f"AI VIDEO - SCENE {scene_number}",
        fill="white"
    )

    # Description
    words = description.split()
    lines = []

    current = ""

    for word in words:
        if len(current + " " + word) < 70:
            current += " " + word
        else:
            lines.append(current)
            current = word

    lines.append(current)

    y = 180

    for line in lines:
        draw.text(
            (60, y),
            line.strip(),
            fill="white"
        )
        y += 40

    filename = SCENE_DIR / f"scene_{scene_number}.png"

    image.save(filename)

    return filename


# =========================
# CREATE VIDEO WITH FFMPEG
# =========================

def create_scene_video(image_path, output_path):

    command = [
        "ffmpeg",
        "-y",

        "-loop",
        "1",

        "-i",
        str(image_path),

        "-t",
        str(SCENE_DURATION),

        "-vf",
        f"scale={VIDEO_WIDTH}:{VIDEO_HEIGHT},"
        f"format=yuv420p",

        "-r",
        "30",

        str(output_path)
    ]

    subprocess.run(
        command,
        check=True
    )


# =========================
# COMBINE SCENES
# =========================

def combine_scenes(scene_videos):

    concat_file = OUTPUT_DIR / "concat.txt"

    with open(concat_file, "w") as f:

        for video in scene_videos:

            absolute_path = Path(video).absolute()

            f.write(
                f"file '{absolute_path}'\n"
            )

    output_video = OUTPUT_DIR / "video_without_music.mp4"

    command = [
        "ffmpeg",
        "-y",

        "-f",
        "concat",

        "-safe",
        "0",

        "-i",
        str(concat_file),

        "-c",
        "copy",

        str(output_video)
    ]

    subprocess.run(
        command,
        check=True
    )

    return output_video


# =========================
# ADD BACKGROUND MUSIC
# =========================

def add_background_music(video_path, music_path):

    final_video = OUTPUT_DIR / "final_ai_video.mp4"

    command = [
        "ffmpeg",
        "-y",

        "-i",
        str(video_path),

        "-stream_loop",
        "-1",

        "-i",
        str(music_path),

        "-filter_complex",
        "[1:a]volume=0.20[music]",

        "-map",
        "0:v",

        "-map",
        "[music]",

        "-c:v",
        "copy",

        "-c:a",
        "aac",

        "-shortest",

        str(final_video)
    ]

    subprocess.run(
        command,
        check=True
    )

    return final_video


# =========================
# MAIN PROGRAM
# =========================

def main():

    print("\n==============================")
    print("   OLLAMA AI VIDEO GENERATOR")
    print("==============================\n")

    user_text = input(
        "Enter your video idea:\n> "
    ).strip()

    if not user_text:

        print("Please enter a video idea.")

        return

    print("\n🤖 Asking Ollama to create storyboard...")

    try:

        storyboard = create_storyboard(
            user_text
        )

    except Exception as e:

        print("Ollama error:")
        print(e)

        return

    print(
        f"\n🎬 Title: {storyboard['title']}"
    )

    scene_videos = []

    for index, scene in enumerate(
        storyboard["scenes"],
        start=1
    ):

        print(
            f"\n🖼️ Creating Scene {index}..."
        )

        image = create_scene_image(
            scene["description"],
            index
        )

        video = (
            SCENE_DIR /
            f"scene_{index}.mp4"
        )

        create_scene_video(
            image,
            video
        )

        scene_videos.append(video)

    print("\n🎞️ Combining scenes...")

    video = combine_scenes(
        scene_videos
    )

    print("\n🎵 Background music")

    music_path = input(
        "Enter music file path "
        "(example: music.mp3):\n> "
    ).strip()

    if music_path and Path(music_path).exists():

        final_video = add_background_music(
            video,
            music_path
        )

    else:

        print(
            "\nNo music selected."
        )

        final_video = video

    print("\n==============================")
    print("✅ VIDEO CREATED")
    print("==============================")

    print(
        f"\nOutput:\n{final_video.absolute()}"
    )


if __name__ == "__main__":
    main()
