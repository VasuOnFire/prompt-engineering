"""Handwritten Notes to Clean PDF — Streamlit + Ollama.

Run:
    streamlit run clean_pdf.py

Requirements:
    python -m pip install -U streamlit pymupdf ollama reportlab
    ollama pull qwen2.5vl:3b

The app prefers qwen2.5vl:3b to avoid empty final answers seen with some
Qwen3-VL runs. Qwen3-VL models are also supported as alternatives.
"""

from __future__ import annotations

import html
import io
import time
from pathlib import Path
from typing import Any

import pymupdf as fitz  # Preferred PyMuPDF import; avoids the deprecated fitz alias
import streamlit as st
from ollama import Client
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

APP_TITLE = "Handwritten Notes to Clean PDF"
PREFERRED_MODELS = ("qwen2.5vl:3b", "qwen2.5vl:7b", "qwen3-vl:4b", "qwen3-vl:8b")
OLLAMA_HOST = "http://127.0.0.1:11434"
# A page may take a while on a local vision model, so allow a long timeout.
OLLAMA_TIMEOUT_SECONDS = 300.0
# 1.5x is a balance between readable handwriting and smaller images.
PDF_RENDER_SCALE = 1.5
# Keep the model loaded between page requests to avoid reload delays.
MODEL_KEEP_ALIVE = "10m"

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="📘",
    layout="centered",
)

# One shared Ollama HTTP client for the Streamlit process.
client = Client(host=OLLAMA_HOST, timeout=OLLAMA_TIMEOUT_SECONDS)


@st.cache_data(ttl=10, show_spinner=False)
def get_installed_models() -> list[str]:
    """Return model names installed in the local Ollama instance."""
    result = client.list()
    entries: Any = getattr(result, "models", None)
    if entries is None and isinstance(result, dict):
        entries = result.get("models", [])

    names: list[str] = []
    for entry in entries or []:
        if isinstance(entry, dict):
            name = entry.get("model") or entry.get("name")
        else:
            name = getattr(entry, "model", None) or getattr(entry, "name", None)
        if name and str(name) not in names:
            names.append(str(name))
    return names


def choose_default_model(models: list[str]) -> str:
    """Prefer the smaller Qwen vision model, then the 8B alternative."""
    for preferred in PREFERRED_MODELS:
        if preferred in models:
            return preferred
    qwen_vision = [name for name in models if "qwen3-vl" in name.lower()]
    return qwen_vision[0] if qwen_vision else ""


TRANSCRIPTION_PROMPT = """Transcribe this handwritten page into clean, typed text.

Act directly. Do not provide reasoning, analysis, or an explanation.
Preserve the original language and meaning. Do not summarize.
Keep headings, paragraphs, lists, numbering, formulas, equations, symbols,
and code where visible. Correct obvious spelling errors only when certain.
Use [unclear] only for a word or short section that truly cannot be read.
Return the transcription only. Begin with the first visible note immediately.
"""


@st.cache_data(show_spinner=False, max_entries=128)
def transcribe_page_cached(image_bytes: bytes, model_name: str) -> str:
    """Transcribe a rendered page. Successful pages are cached across reruns."""
    response = client.chat(
        model=model_name,
        messages=[
            {
                "role": "user",
                "content": TRANSCRIPTION_PROMPT,
                "images": [image_bytes],
            }
        ],
        options={
            "temperature": 0,
            "num_predict": 4096,
        },
        keep_alive=MODEL_KEEP_ALIVE,
    )

    # Current ollama-python responses expose .message.content.
    message = getattr(response, "message", None)
    content = getattr(message, "content", None)
    if content is None and isinstance(response, dict):
        content = response.get("message", {}).get("content", "")

    result = str(content or "").strip()
    if not result:
        thinking = getattr(message, "thinking", None)
        if thinking is None and isinstance(response, dict):
            thinking = response.get("message", {}).get("thinking")
        if thinking:
            raise ValueError(
                "The model returned reasoning but no final transcription. "
                "Use qwen2.5vl:3b from the Settings panel, or install it with "
                "`ollama pull qwen2.5vl:3b` and refresh the app."
            )
        raise ValueError(
            "The vision model returned an empty transcription. "
            "Try qwen2.5vl:3b and check that the page image is readable."
        )
    return result


def find_pdf_font() -> str:
    """Find a Unicode-capable TrueType font available on common systems."""
    candidates = [
        # macOS
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
        "/Library/Fonts/Arial Unicode.ttf",
        "/System/Library/Fonts/Supplemental/Verdana.ttf",
        # Common Linux fonts
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        # Common Windows installation
        "C:/Windows/Fonts/arial.ttf",
    ]
    for candidate in candidates:
        font_path = Path(candidate)
        if not font_path.is_file():
            continue
        try:
            pdfmetrics.registerFont(TTFont("NotesUnicodeFont", str(font_path)))
            return "NotesUnicodeFont"
        except Exception:
            # Try the next available font if this one cannot be registered.
            continue
    return "Helvetica"


def create_clean_pdf(page_texts: list[str], title: str = "Clean Typed Notes") -> bytes:
    """Build a readable A4 PDF from the transcribed text."""
    if not page_texts:
        raise ValueError("There is no transcribed text to put in the PDF.")

    output = io.BytesIO()
    document = SimpleDocTemplate(
        output,
        pagesize=A4,
        rightMargin=1.8 * cm,
        leftMargin=1.8 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title=title,
        author="Handwritten Notes to Clean PDF",
    )

    styles = getSampleStyleSheet()
    font_name = find_pdf_font()
    title_style = ParagraphStyle(
        "CleanNotesTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        fontName=font_name,
        textColor=colors.HexColor("#17365D"),
        fontSize=18,
        leading=23,
        spaceAfter=16,
    )
    page_heading_style = ParagraphStyle(
        "OriginalPageHeading",
        parent=styles["Heading2"],
        fontName=font_name,
        textColor=colors.HexColor("#17365D"),
        fontSize=12,
        leading=16,
        spaceBefore=8,
        spaceAfter=8,
        keepWithNext=True,
    )
    body_style = ParagraphStyle(
        "CleanNotesBody",
        parent=styles["BodyText"],
        fontName=font_name,
        fontSize=10,
        leading=14,
        spaceAfter=4,
        splitLongWords=1,
        allowWidows=0,
        allowOrphans=0,
    )

    story = [Paragraph(html.escape(title), title_style), Spacer(1, 4)]

    for page_number, page_text in enumerate(page_texts, start=1):
        story.append(
            Paragraph(f"Original notes page {page_number}", page_heading_style)
        )
        nonempty_lines = 0
        for raw_line in page_text.splitlines():
            line = raw_line.strip()
            if not line:
                story.append(Spacer(1, 4))
                continue
            # Escape HTML/XML-special characters before ReportLab parses paragraphs.
            safe_line = html.escape(line, quote=False)
            story.append(Paragraph(safe_line, body_style))
            nonempty_lines += 1
        if nonempty_lines == 0:
            story.append(Paragraph("[No text was extracted from this page.]", body_style))
        story.append(Spacer(1, 10))

    document.build(story)
    return output.getvalue()


def render_page_as_image(page: fitz.Page) -> bytes:
    """Render one PDF page into PNG bytes for the vision model."""
    pixmap = page.get_pixmap(
        matrix=fitz.Matrix(PDF_RENDER_SCALE, PDF_RENDER_SCALE),
        colorspace=fitz.csRGB,
        alpha=False,
    )
    return pixmap.tobytes("png")


st.title("📘 Handwritten Notes to Clean PDF")
st.write(
    "Upload a handwritten PDF. The local AI transcribes each page into "
    "typed text and creates a clean, printable PDF."
)
st.caption("Your document is processed by Ollama on this computer; it is not uploaded to a cloud AI service by this app.")

# Verify Ollama is reachable before showing a conversion control.
try:
    installed_models = get_installed_models()
except Exception as exc:
    st.error("Cannot connect to Ollama. Open the Ollama app and try again.")
    st.code("ollama list")
    st.caption(f"Technical detail: {type(exc).__name__}: {exc}")
    st.stop()

vision_models = [
    name for name in installed_models
    if "qwen2.5vl" in name.lower() or "qwen3-vl" in name.lower()
]
if not vision_models:
    st.warning("No supported Qwen vision model was found in Ollama.")
    st.code("ollama pull qwen2.5vl:3b")
    st.info("After the model finishes downloading, refresh this page.")
    st.stop()

default_model = choose_default_model(vision_models)
default_index = vision_models.index(default_model) if default_model in vision_models else 0
with st.sidebar:
    st.header("Settings")
    selected_model = st.selectbox(
        "Vision model",
        options=vision_models,
        index=default_index,
        help="Recommended: qwen2.5vl:3b. It avoids the empty-final-answer issue seen with some Qwen3-VL runs. Larger models may read difficult handwriting better but can be slower.",
    )
    st.caption(f"Page image scale: {PDF_RENDER_SCALE}×")
    st.caption(f"Request timeout: {int(OLLAMA_TIMEOUT_SECONDS)} seconds per page")

if selected_model.lower().startswith("qwen3-vl"):
    st.warning(
        "Some Qwen3-VL runs may return an empty final answer. For more reliable "
        "transcription, install and select qwen2.5vl:3b: "
        "`ollama pull qwen2.5vl:3b`, then refresh this page."
    )

uploaded_file = st.file_uploader(
    "Upload your handwritten PDF",
    type=["pdf"],
    help="For your first test, try a short PDF with 2–3 pages.",
)

if uploaded_file is not None:
    st.write(f"**File:** {uploaded_file.name} · {len(uploaded_file.getvalue()) / (1024 * 1024):.2f} MB")

    if st.button("Convert to Clean Notes PDF", type="primary", use_container_width=True):
        # Clear output from any previous run when a new conversion begins.
        st.session_state.pop("clean_pdf", None)
        st.session_state.pop("clean_text", None)
        st.session_state.pop("failed_pages", None)

        document = None
        transcribed_pages: list[str] = []
        failed_pages: list[int] = []
        elapsed_total = time.monotonic()

        try:
            pdf_data = uploaded_file.getvalue()
            document = fitz.open(stream=pdf_data, filetype="pdf")
            total_pages = document.page_count

            if total_pages < 1:
                raise ValueError("The uploaded PDF contains no pages.")

            progress = st.progress(0.0)
            status = st.empty()
            details = st.empty()

            for index in range(total_pages):
                page_number = index + 1
                page_start = time.monotonic()
                status.info(f"Reading handwritten page {page_number} of {total_pages}…")

                try:
                    page = document.load_page(index)
                    image_bytes = render_page_as_image(page)
                    try:
                        text = transcribe_page_cached(image_bytes, selected_model)
                    except ValueError as first_error:
                        # If Qwen3-VL returns no final answer, retry this page with
                        # Qwen2.5-VL when it is installed. This avoids losing a page
                        # just because the selected model returned blank content.
                        fallback_models = [
                            name for name in ("qwen2.5vl:3b", "qwen2.5vl:7b")
                            if name in vision_models and name != selected_model
                        ]
                        if "empty" not in str(first_error).lower() and "final transcription" not in str(first_error).lower():
                            raise
                        if not fallback_models:
                            raise
                        fallback_model = fallback_models[0]
                        details.info(
                            f"Page {page_number}: empty model response; retrying with {fallback_model}..."
                        )
                        text = transcribe_page_cached(image_bytes, fallback_model)

                    transcribed_pages.append(text)
                    page_time = time.monotonic() - page_start
                    details.write(
                        f"Page {page_number}/{total_pages} completed in {page_time:.1f} seconds."
                    )
                except Exception as page_error:
                    failed_pages.append(page_number)
                    transcribed_pages.append(
                        f"[Page {page_number} could not be transcribed. "
                        "Please review this page in the original PDF.]"
                    )
                    details.warning(
                        f"Page {page_number} failed ({type(page_error).__name__}): {page_error}"
                    )

                progress.progress(page_number / total_pages)

            document.close()
            document = None

            status.info("Creating the clean PDF…")
            clean_pdf = create_clean_pdf(transcribed_pages)
            st.session_state["clean_pdf"] = clean_pdf
            st.session_state["clean_text"] = "\n\n".join(transcribed_pages)
            st.session_state["failed_pages"] = failed_pages

            duration = time.monotonic() - elapsed_total
            status.success(f"Finished in {duration / 60:.1f} minutes.")
            if failed_pages:
                st.warning(
                    "A PDF was created, but these pages need manual review: "
                    + ", ".join(str(number) for number in failed_pages)
                )
            else:
                st.success(f"All {total_pages} pages were transcribed successfully.")

        except Exception as exc:
            st.error(f"Could not process this PDF: {type(exc).__name__}: {exc}")
            st.info("Check that the PDF opens normally and Ollama is running with the selected model installed.")
        finally:
            if document is not None:
                document.close()

if "clean_pdf" in st.session_state:
    st.subheader("Your converted notes")
    with st.expander("Preview extracted text", expanded=False):
        st.text_area(
            "Transcribed notes",
            value=st.session_state.get("clean_text", ""),
            height=320,
        )

    st.download_button(
        label="⬇️ Download Clean PDF",
        data=st.session_state["clean_pdf"],
        file_name="clean_typed_notes.pdf",
        mime="application/pdf",
        type="primary",
        use_container_width=True,
    )
