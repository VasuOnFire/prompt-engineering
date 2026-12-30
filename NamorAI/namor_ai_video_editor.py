from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional

import streamlit as st
import yt_dlp

APP_TITLE = "Namor AI Video Editor"
MAX_UPLOAD_MB = 500

VIDEO_EXTENSIONS = {
    ".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi"
}

AUDIO_EXTENSIONS = {
    ".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"
}

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🎬",
    layout="wide",
)

st.title("🎬 Namor AI Video Editor")

st.write(
    "Download supported videos you are authorized to use, "
    "preview them, crop them, change audio, and download "
    "your edited video."
)

st.warning(
    "Use only videos you own or are authorized to download "
    "and edit. URL downloading depends on current site support "
    "and platform rules. This app does not bypass private-account "
    "access, DRM, or other restrictions."
)


def safe_stem(filename: str) -> str:
    """Make a safe filename without changing the extension."""
    stem = re.sub(
        r"[^A-Za-z0-9._-]+",
        "_",
        Path(filename).stem,
    ).strip("._")

    return (stem or "video")[:80]


def require_ffmpeg() -> None:
    """Check that FFmpeg and FFprobe are available."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError(
            "FFmpeg is missing. Install it with: brew install ffmpeg"
        )

    if not shutil.which("ffprobe"):
        raise RuntimeError(
            "FFprobe is missing. Reinstall FFmpeg with: "
            "brew install ffmpeg"
        )


def video_info(path: Path) -> dict:
    """Read video dimensions, duration, and audio availability."""
    require_ffmpeg()

    result = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-show_entries",
            "format=duration:stream=codec_type,width,height",
            "-of", "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=45,
    )

    if result.returncode != 0:
        raise RuntimeError(
            "Could not read video metadata: "
            + (result.stderr or "Unknown error")[-1000:]
        )

    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            "Could not interpret the video's metadata."
        ) from exc

    streams = data.get("streams", [])

    video_stream = next(
        (
            stream
            for stream in streams
            if stream.get("codec_type") == "video"
        ),
        None,
    )

    if video_stream is None:
        raise RuntimeError(
            "The selected file does not contain a video stream."
        )

    duration = float(
        data.get("format", {}).get("duration") or 0
    )

    has_audio = any(
        stream.get("codec_type") == "audio"
        for stream in streams
    )

    return {
        "duration": duration,
        "width": video_stream.get("width", "?"),
        "height": video_stream.get("height", "?"),
        "has_audio": has_audio,
    }


def download_video_url(url: str, downloads_dir: Path) -> Path:
    """Download a supported public video using yt-dlp."""
    url = url.strip()

    if not re.match(r"^https?://", url, re.IGNORECASE):
        raise ValueError(
            "Enter a URL starting with https:// or http://."
        )

    supported_hosts = (
        "youtube.com",
        "youtu.be",
        "instagram.com",
        "instagr.am",
    )

    if not any(host in url.lower() for host in supported_hosts):
        raise ValueError(
            "This option supports YouTube and Instagram URLs. "
            "For other sources, upload a video file."
        )

    job_dir = downloads_dir / f"download_{int(time.time())}"
    job_dir.mkdir(parents=True, exist_ok=True)

    options = {
        "outtmpl": str(job_dir / "%(id)s.%(ext)s"),
        "format": "bestvideo*+bestaudio/best",
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": False,
        "restrictfilenames": True,
        "socket_timeout": 30,
        "retries": 2,
        "fragment_retries": 2,
    }

    with yt_dlp.YoutubeDL(options) as downloader:
        downloader.extract_info(url, download=True)

    candidates = [
        path
        for path in job_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in VIDEO_EXTENSIONS
        and path.stat().st_size > 0
    ]

    if not candidates:
        raise RuntimeError(
            "No video was downloaded. The URL may be unsupported, "
            "private, login-restricted, or unavailable. "
            "Try uploading a video file you own."
        )

    return max(
        candidates,
        key=lambda path: path.stat().st_mtime,
    )


def crop_filter(preset: str) -> Optional[str]:
    """Return the FFmpeg filter for the chosen aspect ratio."""
    presets = {
        "Keep original frame": None,

        "Vertical 9:16 (Status / Reels)":
            "scale=1080:1920:force_original_aspect_ratio=increase,"
            "crop=1080:1920",

        "Portrait 4:5":
            "scale=1080:1350:force_original_aspect_ratio=increase,"
            "crop=1080:1350",

        "Square 1:1":
            "scale=1080:1080:force_original_aspect_ratio=increase,"
            "crop=1080:1080",

        "Landscape 16:9":
            "scale=1920:1080:force_original_aspect_ratio=increase,"
            "crop=1920:1080",
    }

    return presets[preset]


def edit_video(
    source: Path,
    destination: Path,
    aspect_preset: str,
    audio_mode: str,
    added_audio: Optional[Path],
    original_has_audio: bool,
) -> None:
    """Crop/re-encode a video and apply the requested audio operation."""
    require_ffmpeg()

    command = [
        "ffmpeg",
        "-hide_banner",
        "-y",
        "-i", str(source),
    ]

    use_added_audio = audio_mode in {
        "Replace original with added audio",
        "Mix added audio with original",
    }

    if use_added_audio:
        if added_audio is None or not added_audio.exists():
            raise ValueError(
                "Choose an audio file for this audio option."
            )

        if (
            audio_mode == "Mix added audio with original"
            and not original_has_audio
        ):
            raise ValueError(
                "The source video has no audio to mix. "
                "Choose 'Replace original with added audio' instead."
            )

        # Repeat the added audio if it is shorter than the video.
        command.extend([
            "-stream_loop", "-1",
            "-i", str(added_audio),
        ])

    video_filter = crop_filter(aspect_preset)

    if video_filter:
        command.extend(["-vf", video_filter])

    command.extend(["-map", "0:v:0"])

    if audio_mode == "Remove audio (mute video)":
        command.append("-an")

    elif audio_mode == "Keep original audio":
        # Optional audio mapping also supports silent source videos.
        command.extend([
            "-map", "0:a:0?",
            "-c:a", "aac",
            "-b:a", "192k",
        ])

    elif audio_mode == "Replace original with added audio":
        command.extend([
            "-map", "1:a:0",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
        ])

    elif audio_mode == "Mix added audio with original":
        # Lower the source audio to 25% and mix in the new track.
        audio_filter = (
            "[0:a:0]volume=0.25[original];"
            "[1:a:0]volume=0.85[added];"
            "[original][added]"
            "amix=inputs=2:duration=longest:"
            "dropout_transition=2[mixed]"
        )

        command.extend([
            "-filter_complex", audio_filter,
            "-map", "[mixed]",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
        ])

    else:
        raise ValueError("Unknown audio option.")

    # H.264 + AAC in MP4 is broadly compatible.
    command.extend([
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(destination),
    ])

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=3600,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            "Video processing exceeded one hour and was stopped."
        ) from exc

    if result.returncode != 0:
        raise RuntimeError(
            "FFmpeg could not edit this video:\n"
            + (result.stderr or "Unknown error")[-2500:]
        )

    if not destination.exists() or destination.stat().st_size == 0:
        raise RuntimeError(
            "No edited video was created."
        )


def format_duration(seconds: float) -> str:
    if seconds <= 0:
        return "Unknown"

    total_seconds = int(seconds)

    return (
        f"{total_seconds // 60}:"
        f"{total_seconds % 60:02d}"
    )


# Store working files for this browser session.
if "work_dir" not in st.session_state:
    st.session_state.work_dir = tempfile.mkdtemp(
        prefix="namor_editor_"
    )

if "source_video" not in st.session_state:
    st.session_state.source_video = ""

if "edited_video" not in st.session_state:
    st.session_state.edited_video = ""

work_dir = Path(st.session_state.work_dir)
work_dir.mkdir(parents=True, exist_ok=True)


# Sidebar system check.
with st.sidebar:
    st.header("System check")

    if st.button("Check FFmpeg"):
        try:
            require_ffmpeg()

            version = subprocess.run(
                ["ffmpeg", "-version"],
                capture_output=True,
                text=True,
                timeout=10,
            )

            st.success("FFmpeg and FFprobe are installed.")

            if version.stdout:
                st.caption(version.stdout.splitlines()[0])

        except Exception as exc:
            st.error(str(exc))

    st.caption(
        "Large videos can take time to download and process. "
        "Keep this page open while an operation is running."
    )


# Source options.
url_tab, upload_tab = st.tabs([
    "Paste YouTube / Instagram URL",
    "Upload video file",
])

with url_tab:
    url = st.text_input(
        "Video URL",
        placeholder="https://www.youtube.com/watch?v=...",
    )

    if st.button("Download video", type="primary"):
        if not url.strip():
            st.error("Paste a video URL first.")
        else:
            try:
                with st.spinner(
                    "Downloading video. Large videos take longer..."
                ):
                    source = download_video_url(
                        url,
                        work_dir / "downloads",
                    )

                st.session_state.source_video = str(source)
                st.session_state.edited_video = ""

                st.success(f"Video downloaded: {source.name}")

            except Exception as exc:
                st.error(f"Download failed: {exc}")


with upload_tab:
    uploaded_video = st.file_uploader(
        "Choose a video you own or may edit",
        type=["mp4", "mov", "m4v", "mkv", "webm", "avi"],
    )

    if uploaded_video is not None:
        size_mb = len(uploaded_video.getvalue()) / (1024 * 1024)

        st.caption(
            f"Selected size: {size_mb:.1f} MB "
            f"(maximum {MAX_UPLOAD_MB} MB)"
        )

        if size_mb > MAX_UPLOAD_MB:
            st.error(
                f"The file exceeds the {MAX_UPLOAD_MB} MB limit."
            )

        elif st.button("Use uploaded video"):
            source = work_dir / (
                safe_stem(uploaded_video.name)
                + Path(uploaded_video.name).suffix.lower()
            )

            source.write_bytes(uploaded_video.getvalue())

            st.session_state.source_video = str(source)
            st.session_state.edited_video = ""

            st.success(f"Video ready: {source.name}")


# Original video preview and editor.
source_text = st.session_state.source_video

if source_text and Path(source_text).exists():
    source = Path(source_text)

    st.divider()
    st.header("1. Preview original video")

    try:
        info = video_info(source)

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Duration",
            format_duration(info["duration"]),
        )

        col2.metric(
            "Resolution",
            f"{info['width']} × {info['height']}",
        )

        col3.metric(
            "Audio",
            "Present" if info["has_audio"] else "No audio",
        )

        col4.metric(
            "File size",
            f"{source.stat().st_size / (1024 * 1024):.1f} MB",
        )

        # Play the original video.
        st.video(str(source))

    except Exception as exc:
        st.error(f"This video could not be read: {exc}")

    st.header("2. Edit video")

    aspect = st.selectbox(
        "Crop / aspect ratio",
        [
            "Keep original frame",
            "Vertical 9:16 (Status / Reels)",
            "Portrait 4:5",
            "Square 1:1",
            "Landscape 16:9",
        ],
        help=(
            "Cropping is centered. Some sides of the original "
            "video may be cut off."
        ),
    )

    audio_mode = st.selectbox(
        "Audio options",
        [
            "Keep original audio",
            "Remove audio (mute video)",
            "Replace original with added audio",
            "Mix added audio with original",
        ],
    )

    uploaded_audio = None

    if audio_mode in {
        "Replace original with added audio",
        "Mix added audio with original",
    }:
        uploaded_audio = st.file_uploader(
            "Choose an audio file",
            type=["mp3", "wav", "m4a", "aac", "ogg", "flac"],
            key="added_audio",
        )

        st.caption(
            "The added audio repeats if it is shorter than the video. "
            "Mix mode lowers the original audio to 25%."
        )

    if st.button("Apply edits and create video", type="primary"):
        try:
            added_audio_path = None

            if audio_mode in {
                "Replace original with added audio",
                "Mix added audio with original",
            }:
                if uploaded_audio is None:
                    raise ValueError(
                        "Please select an audio file first."
                    )

                added_audio_path = (
                    work_dir
                    / (
                        "added_audio"
                        + Path(uploaded_audio.name).suffix.lower()
                    )
                )

                if added_audio_path.suffix.lower() not in AUDIO_EXTENSIONS:
                    raise ValueError("Unsupported audio format.")

                added_audio_path.write_bytes(
                    uploaded_audio.getvalue()
                )

            current_info = video_info(source)

            output = work_dir / (
                f"{safe_stem(source.name)}"
                f"_edited_{int(time.time())}.mp4"
            )

            with st.spinner(
                "Editing video with FFmpeg. Keep this page open..."
            ):
                edit_video(
                    source=source,
                    destination=output,
                    aspect_preset=aspect,
                    audio_mode=audio_mode,
                    added_audio=added_audio_path,
                    original_has_audio=current_info["has_audio"],
                )

            st.session_state.edited_video = str(output)

            st.success("Your edited video is ready!")

        except Exception as exc:
            st.error(f"Editing failed: {exc}")


# Edited video preview and download.
edited_text = st.session_state.edited_video

if edited_text and Path(edited_text).exists():
    output = Path(edited_text)

    st.divider()
    st.header("3. Preview and download edited video")

    # Play the edited video before saving.
    st.video(str(output))

    st.write(
        f"**Output:** `{output.name}` · "
        f"{output.stat().st_size / (1024 * 1024):.1f} MB"
    )

    st.download_button(
        "Download edited MP4",
        data=output.read_bytes(),
        file_name=output.name,
        mime="video/mp4",
        type="primary",
    )

    st.caption(
        "Your original video is not overwritten. "
        "Choose new edit settings and apply them again to make another version."
    )


st.divider()

st.caption(
    "Namor AI Video Editor — local video processing. "
    "YouTube and Instagram downloading depends on current URL support "
    "and your right to access and reuse the content."
)
