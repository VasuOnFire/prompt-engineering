#!/usr/bin/env python3
"""
Ollama YouTube Downloader — desktop GUI for macOS
Downloads videos you own or are authorized to download.
Requires: yt-dlp, requests, FFmpeg, and a running Ollama server.
"""

import json
import os
import queue
import re
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path

import requests
import yt_dlp


APP_TITLE = "Ollama YouTube Downloader"
OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "llama3.2"
MAX_HEIGHTS = {
    "Best available": None,
    "1080p": 1080,
    "1440p (2K)": 1440,
    "2160p (4K)": 2160,
    "4320p (8K)": 4320,
}


def safe_filename(value: str) -> str:
    value = re.sub(r'[\\/:*?"<>|]+', "_", value).strip()
    return value or "YouTube Download"


class DownloaderApp:
    def __init__(self, root):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("760x640")
        self.root.minsize(680, 560)

        self.events = queue.Queue()
        self.worker_thread = None
        self.is_downloading = False

        self.url_var = tk.StringVar()
        self.quality_var = tk.StringVar(value="AI choose")
        self.playlist_var = tk.BooleanVar(value=False)
        self.output_var = tk.StringVar(
            value=str(Path.home() / "Downloads" / "YouTube")
        )
        self.model_var = tk.StringVar(value=DEFAULT_MODEL)
        self.status_var = tk.StringVar(value="Ready")
        self.progress_var = tk.DoubleVar(value=0)

        self._build_ui()
        self.root.after(100, self._process_events)

    def _build_ui(self):
        outer = ttk.Frame(self.root, padding=18)
        outer.pack(fill="both", expand=True)

        title = ttk.Label(
            outer, text="YouTube Video Downloader",
            font=("Helvetica", 19, "bold")
        )
        title.pack(anchor="w")
        ttk.Label(
            outer,
            text="AI-assisted quality selection powered by your local Ollama model",
        ).pack(anchor="w", pady=(2, 16))

        ttk.Label(outer, text="YouTube URL").pack(anchor="w")
        url_row = ttk.Frame(outer)
        url_row.pack(fill="x", pady=(4, 12))
        self.url_entry = ttk.Entry(url_row, textvariable=self.url_var)
        self.url_entry.pack(fill="x", expand=True)

        settings = ttk.LabelFrame(outer, text="Download settings", padding=12)
        settings.pack(fill="x", pady=(0, 12))

        row1 = ttk.Frame(settings)
        row1.pack(fill="x", pady=4)
        ttk.Label(row1, text="Video quality:", width=17).pack(side="left")
        quality = ttk.Combobox(
            row1, textvariable=self.quality_var,
            values=["AI choose", *MAX_HEIGHTS.keys()],
            state="readonly", width=22
        )
        quality.pack(side="left")
        ttk.Checkbutton(
            row1, text="Download playlist (if URL is a playlist)",
            variable=self.playlist_var
        ).pack(side="left", padx=(18, 0))

        row2 = ttk.Frame(settings)
        row2.pack(fill="x", pady=4)
        ttk.Label(row2, text="Ollama model:", width=17).pack(side="left")
        ttk.Entry(row2, textvariable=self.model_var, width=24).pack(side="left")
        ttk.Label(row2, text="(used for AI choose)").pack(side="left", padx=8)

        row3 = ttk.Frame(settings)
        row3.pack(fill="x", pady=4)
        ttk.Label(row3, text="Save folder:", width=17).pack(side="left")
        ttk.Entry(row3, textvariable=self.output_var).pack(
            side="left", fill="x", expand=True
        )
        ttk.Button(row3, text="Browse…", command=self._browse).pack(
            side="left", padx=(8, 0)
        )

        action_row = ttk.Frame(outer)
        action_row.pack(fill="x", pady=(2, 12))
        self.download_button = ttk.Button(
            action_row, text="Start download", command=self._start_download
        )
        self.download_button.pack(side="left")
        ttk.Button(action_row, text="Clear log", command=self._clear_log).pack(
            side="left", padx=8
        )

        ttk.Label(outer, textvariable=self.status_var).pack(anchor="w")
        self.progress = ttk.Progressbar(
            outer, variable=self.progress_var, maximum=100, mode="determinate"
        )
        self.progress.pack(fill="x", pady=(5, 12))

        ttk.Label(outer, text="Activity").pack(anchor="w")
        self.log = tk.Text(outer, height=15, wrap="word", state="disabled")
        self.log.pack(fill="both", expand=True, pady=(4, 0))

        footer = ttk.Label(
            outer,
            text="Note: 4K/8K is available only when the original video provides it. "
                 "FFmpeg is required to merge separate video and audio streams.",
            wraplength=700
        )
        footer.pack(anchor="w", pady=(10, 0))

    def _browse(self):
        folder = filedialog.askdirectory(
            initialdir=self.output_var.get() or str(Path.home())
        )
        if folder:
            self.output_var.set(folder)

    def _log(self, message):
        self.log.configure(state="normal")
        self.log.insert("end", message.rstrip() + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _clear_log(self):
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")

    def _start_download(self):
        if self.is_downloading:
            return
        url = self.url_var.get().strip()
        if not url:
            messagebox.showwarning("Missing URL", "Paste a YouTube video or playlist URL.")
            return
        if not (url.startswith("https://") or url.startswith("http://")):
            messagebox.showwarning("Invalid URL", "Please enter a full http(s) URL.")
            return

        output_dir = Path(self.output_var.get()).expanduser()
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            messagebox.showerror("Folder error", str(exc))
            return

        self.is_downloading = True
        self.download_button.configure(state="disabled")
        self.progress_var.set(0)
        self.status_var.set("Preparing download…")
        self._log("Starting…")

        self.worker_thread = threading.Thread(
            target=self._download_worker,
            args=(url, output_dir),
            daemon=True
        )
        self.worker_thread.start()

    def _choose_quality_with_ollama(self, url):
        model = self.model_var.get().strip() or DEFAULT_MODEL
        prompt = (
            "Choose the best download quality for this YouTube URL based on the "
            "user's quality setting. Return exactly one label from this list: "
            "Best available, 1080p, 1440p (2K), 2160p (4K), 4320p (8K). "
            "If the user did not specify a preference, choose Best available. "
            f"URL: {url}"
        )
        response = requests.post(
            OLLAMA_URL,
            json={"model": model, "prompt": prompt, "stream": False},
            timeout=90
        )
        response.raise_for_status()
        answer = response.json().get("response", "").strip().lower()

        # Parse only an allowed quality label; default safely if the model replies oddly.
        if "4320" in answer or "8k" in answer:
            return "4320p (8K)"
        if "2160" in answer or "4k" in answer:
            return "2160p (4K)"
        if "1440" in answer or "2k" in answer:
            return "1440p (2K)"
        if "1080" in answer:
            return "1080p"
        return "Best available"

    def _format_selector(self, quality):
        max_height = MAX_HEIGHTS.get(quality)
        if max_height is None:
            return "bv*+ba/b"
        # Prefer separate best video + audio streams, then a combined format fallback.
        return (
            f"bv*[height<={max_height}]+ba/"
            f"b[height<={max_height}]/b"
        )

    def _progress_hook(self, data):
        if data.get("status") == "downloading":
            total = data.get("total_bytes") or data.get("total_bytes_estimate")
            downloaded = data.get("downloaded_bytes", 0)
            percent = (downloaded / total * 100) if total else 0
            speed = data.get("_speed_str", "").strip()
            eta = data.get("_eta_str", "").strip()
            self.events.put(("progress", percent, speed, eta))
        elif data.get("status") == "finished":
            self.events.put(("log", "Download stream received; merging / finalizing…"))

    def _download_worker(self, url, output_dir):
        try:
            selected = self.quality_var.get()
            if selected == "AI choose":
                self.events.put(("status", "Asking Ollama to select quality…"))
                try:
                    selected = self._choose_quality_with_ollama(url)
                    self.events.put(("log", f"Ollama selected: {selected}"))
                except requests.RequestException as exc:
                    selected = "Best available"
                    self.events.put((
                        "log",
                        f"Ollama unavailable ({exc}); using Best available."
                    ))
            else:
                self.events.put(("log", f"Selected quality: {selected}"))

            playlist = self.playlist_var.get()
            if playlist:
                output_template = str(
                    output_dir / "%(playlist_title)s" / "%(title)s.%(ext)s"
                )
            else:
                output_template = str(output_dir / "%(title)s.%(ext)s")

            options = {
                "format": self._format_selector(selected),
                "outtmpl": output_template,
                "merge_output_format": "mp4",
                "noplaylist": not playlist,
                "ignoreerrors": playlist,
                "retries": 5,
                "fragment_retries": 5,
                "continuedl": True,
                "progress_hooks": [self._progress_hook],
                "windowsfilenames": False,
                "quiet": True,
                "no_warnings": False,
            }

            self.events.put(("status", "Downloading…"))
            with yt_dlp.YoutubeDL(options) as ydl:
                ydl.download([url])

            self.events.put(("done", "Download task finished. Check the save folder."))
        except Exception as exc:
            self.events.put(("error", str(exc)))

    def _process_events(self):
        try:
            while True:
                event = self.events.get_nowait()
                kind = event[0]
                if kind == "log":
                    self._log(event[1])
                elif kind == "status":
                    self.status_var.set(event[1])
                elif kind == "progress":
                    _, percent, speed, eta = event
                    self.progress_var.set(max(0, min(100, percent)))
                    detail = f"Downloading: {percent:.1f}%"
                    if speed:
                        detail += f" | {speed}"
                    if eta:
                        detail += f" | ETA {eta}"
                    self.status_var.set(detail)
                elif kind == "done":
                    self._log(event[1])
                    self.status_var.set("Finished")
                    self.progress_var.set(100)
                    self._finish()
                    messagebox.showinfo("Finished", event[1])
                elif kind == "error":
                    self._log("ERROR: " + event[1])
                    self.status_var.set("Download failed")
                    self._finish()
                    messagebox.showerror("Download error", event[1])
        except queue.Empty:
            pass
        self.root.after(100, self._process_events)

    def _finish(self):
        self.is_downloading = False
        self.download_button.configure(state="normal")


def main():
    root = tk.Tk()
    try:
        style = ttk.Style()
        if "aqua" in style.theme_names():
            style.theme_use("aqua")
    except Exception:
        pass
    DownloaderApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
