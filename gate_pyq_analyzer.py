#!/usr/bin/env python3
"""
GATE PYQ DOCUMENT ANALYZER
==========================

Purpose
-------
Drag/drop a GATE syllabus PDF into the terminal. The program:

1. Reads the syllabus PDF.
2. Extracts every topic/subtopic.
3. Searches the web for GATE previous-year-question (PYQ) sources.
4. If PYQ PDFs are supplied by the user, extracts the ACTUAL questions
   from those PDFs and maps them to the syllabus.
5. Uses Ollama only to:
      - classify/map questions to syllabus topics
      - solve the supplied PYQs
      - give short explanations
6. It NEVER creates practice questions.
7. It NEVER converts a generated question into a "PYQ".
8. It clearly labels web-discovered sources versus user-supplied PYQs.

IMPORTANT COPYRIGHT/ACCURACY DESIGN
-----------------------------------
- Exact full PYQ text is reproduced only when it comes from a PDF/file
  supplied by the user.
- For PYQs found only on the web, the program records:
      year / topic / source / URL / question identifier
  and gives a short paraphrase or solution summary rather than copying
  a full copyrighted question.
- The program does not invent a year, question number, answer, or source.
- If a year/question cannot be verified, it says "not verified".

Recommended:
    ollama pull llama3.2

Install:
    pip install pymupdf ollama requests beautifulsoup4 ddgs

Run:
    python gate_pyq_analyzer.py

Then drag and drop your syllabus PDF into Terminal and press Enter.

You can optionally provide a folder containing GATE PYQ PDFs.
For example:
    /Users/yourname/Downloads/GATE_PYQs/

If you have actual PYQ PDFs, using them is the most reliable way to
produce the original question text without inventing/modifying it.
"""

import json
import os
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import fitz
import ollama
import requests
from bs4 import BeautifulSoup

try:
    from ddgs import DDGS
except ImportError:
    DDGS = None


MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

OUTPUT_DIR = Path("gate_pyq_output")
OUTPUT_DIR.mkdir(exist_ok=True)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 Chrome/140 Safari/537.36"
    )
}

MAX_WEB_RESULTS_PER_TOPIC = 6
MAX_WEB_TOPICS = 50
MAX_PAGE_CHARS = 6000


# ============================================================
# INPUT / DRAG & DROP
# ============================================================

def clean_dragged_path(raw: str) -> Path:
    """
    macOS Terminal drag/drop normally inserts a quoted or escaped path.
    This function removes common wrappers.
    """
    raw = raw.strip()

    if len(raw) >= 2 and raw[0] == "'" and raw[-1] == "'":
        raw = raw[1:-1]

    if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
        raw = raw[1:-1]

    # Terminal may escape spaces as \ .
    raw = raw.replace("\\ ", " ")

    return Path(raw).expanduser()


def ask_for_file(prompt: str, required=True) -> Path | None:
    print()
    print(prompt)
    print("👉 Drag the PDF/file from Finder into this Terminal window.")
    print("   Then press ENTER.")
    print()

    while True:
        raw = input("> ").strip()

        if not raw:
            if required:
                print("Please drag a file and press ENTER.")
                continue
            return None

        path = clean_dragged_path(raw)

        if path.exists() and path.is_file():
            return path

        print(f"❌ File not found: {path}")
        print("Try dragging the file into Terminal again.")


def ask_for_directory():
    print()
    print("OPTIONAL: Do you have actual GATE PYQ PDFs?")
    print("If YES, drag the folder containing them into Terminal.")
    print("If NO, just press ENTER.")
    print()

    raw = input("> ").strip()

    if not raw:
        return None

    path = clean_dragged_path(raw)

    if path.exists() and path.is_dir():
        return path

    print(f"❌ Folder not found: {path}")
    return None


# ============================================================
# PDF EXTRACTION
# ============================================================

def extract_pdf(path: Path) -> str:
    pages = []

    with fitz.open(path) as doc:
        for page_number, page in enumerate(doc, start=1):
            text = page.get_text("text")

            if text.strip():
                pages.append(
                    f"\n--- PAGE {page_number} ---\n{text}"
                )

    text = "\n".join(pages).strip()

    if not text:
        raise ValueError(
            f"No selectable text found in {path.name}. "
            "The PDF may be scanned/image-only."
        )

    return text


def collect_pyq_pdfs(folder: Path | None):
    if not folder:
        return []

    files = sorted(
        list(folder.glob("*.pdf")) +
        list(folder.glob("*.PDF"))
    )

    return files


# ============================================================
# OLLAMA
# ============================================================

def ollama_json(prompt: str):
    response = ollama.chat(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a strict GATE CSE document analyst. "
                    "Never invent PYQs, years, question numbers, answers, "
                    "or sources. Only call something a previous-year "
                    "question when the supplied evidence identifies it."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        options={"temperature": 0.05},
    )

    text = response["message"]["content"].strip()

    text = re.sub(r"^```json\s*", "", text)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    return json.loads(text)


def ollama_text(prompt: str):
    response = ollama.chat(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a GATE CSE faculty assistant. "
                    "Solve only the supplied real question. "
                    "Do not create a different question."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        options={"temperature": 0.05},
    )

    return response["message"]["content"].strip()


# ============================================================
# SYLLABUS ANALYSIS
# ============================================================

def analyze_syllabus(text: str):
    prompt = f"""
Analyze the following GATE CSE syllabus document.

Extract the complete hierarchy:
subject -> unit/section -> topic -> subtopic.

Do NOT add topics that are not present in the document.

Return ONLY JSON:

{{
  "sections": [
    {{
      "section": "source heading",
      "topics": [
        {{
          "topic": "source topic",
          "subtopics": ["source subtopic"]
        }}
      ]
    }}
  ]
}}

SYLLABUS:
{text[:70000]}
"""

    return ollama_json(prompt)


# ============================================================
# WEB SEARCH
# ============================================================

def web_search(query: str, limit=6):
    if DDGS is None:
        print(
            "⚠️ ddgs is not installed. "
            "Run: pip install ddgs"
        )
        return []

    try:
        results = []

        with DDGS() as ddgs:
            for item in ddgs.text(
                query,
                max_results=limit,
            ):
                results.append(
                    {
                        "title": item.get("title", ""),
                        "url": item.get("href", ""),
                        "snippet": item.get("body", ""),
                    }
                )

        return results

    except Exception as exc:
        print(f"   Search warning: {exc}")
        return []


def search_web_for_topic(topic: str):
    queries = [
        f'GATE CSE {topic} previous year question',
        f'GATE CSE {topic} PYQ solution',
        f'GATE CSE {topic} question paper answer key',
    ]

    all_results = []
    seen = set()

    for query in queries:
        print(f"      🔎 {query}")

        for result in web_search(
            query,
            MAX_WEB_RESULTS_PER_TOPIC,
        ):
            url = result.get("url", "")

            if not url or url in seen:
                continue

            seen.add(url)
            all_results.append(
                {
                    "query": query,
                    **result,
                }
            )

        time.sleep(0.4)

    return all_results


# ============================================================
# USER-SUPPLIED PYQ EXTRACTION
# ============================================================

def identify_pyq_questions(pdf_path: Path, pdf_text: str):
    """
    Extract actual questions from a user-supplied PYQ PDF.

    The model is instructed to preserve the question text exactly
    as extracted and NOT create/modify questions.
    """

    prompt = f"""
This PDF was supplied directly by the user as a GATE previous-year
question paper.

Extract the actual GATE questions found in this document.

STRICT RULES:
1. Do NOT create questions.
2. Do NOT rewrite questions.
3. Do NOT merge different questions.
4. Preserve question wording as closely as possible to the source text.
5. Record year/question number only if the document supports it.
6. Extract the answer/options if they are actually present.
7. If the PDF is an answer-key PDF and contains only answers, do not
   pretend it contains the complete question.
8. Return only questions actually present in the document.

Return ONLY JSON:

{{
  "paper": "{pdf_path.name}",
  "questions": [
    {{
      "question_number": "source number or unknown",
      "year": "source year or unknown",
      "question_text": "exact source question text",
      "options": ["A. ...", "B. ..."],
      "source_page": "page number or unknown"
    }}
  ]
}}

DOCUMENT:
{pdf_text[:90000]}
"""

    return ollama_json(prompt)


def map_question_to_syllabus(question, syllabus):
    prompt = f"""
Map this REAL supplied GATE question to the closest topic in the
supplied syllabus.

QUESTION:
{json.dumps(question, ensure_ascii=False)}

SYLLABUS:
{json.dumps(syllabus, ensure_ascii=False)}

Return ONLY JSON:

{{
  "section": "matching syllabus section",
  "topic": "matching syllabus topic",
  "subtopic": "matching syllabus subtopic or empty",
  "confidence": "high|medium|low"
}}

Do not invent a syllabus topic.
"""

    return ollama_json(prompt)


# ============================================================
# SOLVE ACTUAL PYQ
# ============================================================

def solve_actual_pyq(question, mapping):
    prompt = f"""
Solve this ACTUAL GATE previous-year question supplied by the user.

Question:
{question.get("question_text", "")}

Options:
{json.dumps(question.get("options", []), ensure_ascii=False)}

Year:
{question.get("year", "unknown")}

Question number:
{question.get("question_number", "unknown")}

Syllabus mapping:
{json.dumps(mapping, ensure_ascii=False)}

Give:
1. Final answer.
2. Short step-by-step solution.
3. Small concept explanation.
4. If the answer cannot be determined from the supplied text,
   explicitly say "Cannot determine from supplied question."

Do NOT change the question.
Do NOT create another question.
Do NOT claim an official answer unless an official answer is supplied.
"""

    return ollama_text(prompt)


# ============================================================
# WEB EVIDENCE ANALYSIS
# ============================================================

def analyze_web_evidence(topic: str, results):
    """
    Web-only research is used to locate/verify PYQ sources and links.
    It does NOT produce full copied questions.
    """

    prompt = f"""
We are researching this GATE CSE syllabus topic:

{topic}

WEB SEARCH RESULTS:
{json.dumps(results[:20], ensure_ascii=False)}

Identify only evidence that supports a GATE PYQ source.

Return ONLY JSON:

{{
  "topic": "{topic}",
  "verified_sources": [
    {{
      "title": "...",
      "url": "...",
      "year_if_explicitly_verified": "...",
      "question_identifier_if_explicitly_verified": "...",
      "evidence": "short explanation of what the source supports"
    }}
  ],
  "resources": [
    {{
      "title": "...",
      "url": "...",
      "type": "official|question-paper|answer-key|solution|lecture|notes|other"
    }}
  ]
}}

STRICT:
- Never invent a year.
- Never infer a year from a URL alone.
- Never claim a question appeared in GATE unless the evidence supports it.
- Do not output full copyrighted question text from web pages.
"""

    try:
        return ollama_json(prompt)
    except Exception:
        return {
            "topic": topic,
            "verified_sources": [],
            "resources": [],
        }


# ============================================================
# REPORT
# ============================================================

def write_report(
    syllabus_path,
    syllabus,
    supplied_pyqs,
    web_reports,
):
    report = OUTPUT_DIR / "GATE_PYQ_REPORT.md"

    lines = [
        "# GATE CSE — PYQ Analysis Report",
        "",
        f"**Syllabus:** `{syllabus_path.name}`",
        "",
        "## Important rule",
        "",
        "This report contains only actual PYQs extracted from "
        "user-supplied PYQ documents. Questions are not generated "
        "as practice questions.",
        "",
        "Web-only results are listed as verified source links and "
        "are not reproduced as full question text.",
        "",
        "## 1. Syllabus Topics",
        "",
    ]

    for section in syllabus.get("sections", []):
        lines.append(
            f"### {section.get('section', '')}"
        )

        for topic in section.get("topics", []):
            lines.append(
                f"- **{topic.get('topic', '')}**"
            )

            for sub in topic.get("subtopics", []):
                lines.append(f"  - {sub}")

    lines.extend(
        [
            "",
            "## 2. Actual PYQs From Supplied Documents",
            "",
        ]
    )

    if not supplied_pyqs:
        lines.append(
            "No PYQ PDF was supplied. Therefore, no actual "
            "question text is reproduced here."
        )
        lines.append("")
        lines.append(
            "Use the web-source section below to locate PYQ papers, "
            "or supply your own GATE PYQ PDFs."
        )

    for item in supplied_pyqs:
        q = item["question"]
        mapping = item["mapping"]
        solution = item["solution"]

        lines.extend(
            [
                f"### {q.get('year', 'Unknown year')} — "
                f"Question {q.get('question_number', 'Unknown')}",
                "",
                f"**Source PDF:** `{item['paper']}`",
                "",
                f"**Syllabus topic:** {mapping.get('topic', '')}",
                "",
                "**Original question from supplied PDF:**",
                "",
                "```text",
                q.get("question_text", ""),
                "```",
                "",
            ]
        )

        if q.get("options"):
            lines.append("**Options:**")
            for option in q["options"]:
                lines.append(f"- {option}")
            lines.append("")

        lines.extend(
            [
                "**Solution:**",
                "",
                solution,
                "",
                "---",
                "",
            ]
        )

    lines.extend(
        [
            "## 3. Web-Verified PYQ Sources & Resources",
            "",
        ]
    )

    for web_report in web_reports:
        lines.append(
            f"### {web_report.get('topic', '')}"
        )

        sources = web_report.get("verified_sources", [])

        if sources:
            for source in sources:
                lines.append(
                    f"- **{source.get('title', '')}**"
                )
                lines.append(
                    f"  - URL: {source.get('url', '')}"
                )
                lines.append(
                    f"  - Year: "
                    f"{source.get('year_if_explicitly_verified', 'not verified')}"
                )
                lines.append(
                    f"  - Question: "
                    f"{source.get('question_identifier_if_explicitly_verified', 'not verified')}"
                )
                lines.append(
                    f"  - Evidence: {source.get('evidence', '')}"
                )
        else:
            lines.append(
                "No sufficiently verified PYQ source found."
            )

        resources = web_report.get("resources", [])

        if resources:
            lines.append("")
            lines.append("**Resources:**")

            for resource in resources:
                lines.append(
                    f"- [{resource.get('title', 'Resource')}]"
                    f"({resource.get('url', '')}) "
                    f"— {resource.get('type', 'other')}"
                )

        lines.append("")

    report.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    return report


# ============================================================
# MAIN
# ============================================================

def main():
    print()
    print("=" * 60)
    print("          GATE PYQ DOCUMENT ANALYZER")
    print("=" * 60)
    print()
    print("This program does NOT generate practice questions.")
    print("It analyzes real PYQs and solves them.")
    print()

    # 1. Syllabus
    syllabus_path = ask_for_file(
        "STEP 1 — Provide your GATE syllabus PDF:"
    )

    print()
    print(f"📄 Reading syllabus: {syllabus_path.name}")

    try:
        syllabus_text = extract_pdf(syllabus_path)
    except Exception as exc:
        print(f"❌ {exc}")
        sys.exit(1)

    # 2. Ollama syllabus analysis
    print()
    print("🤖 Ollama is analyzing every syllabus section/topic...")

    try:
        syllabus = analyze_syllabus(syllabus_text)
    except Exception as exc:
        print(f"❌ Ollama error: {exc}")
        print()
        print("Make sure Ollama is running:")
        print("    ollama serve")
        print()
        print("And make sure the model exists:")
        print("    ollama pull llama3.2")
        sys.exit(1)

    print(
        f"✅ Found "
        f"{sum(len(x.get('topics', [])) for x in syllabus.get('sections', []))} "
        f"major topics."
    )

    # Save syllabus extraction
    (OUTPUT_DIR / "syllabus_analysis.json").write_text(
        json.dumps(
            syllabus,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 3. Optional PYQ folder
    pyq_folder = ask_for_directory()
    pyq_files = collect_pyq_pdfs(pyq_folder)

    if pyq_files:
        print()
        print(f"📚 Found {len(pyq_files)} PYQ PDF files.")

    supplied_pyqs = []

    # 4. Extract actual PYQs
    for index, pdf in enumerate(pyq_files, start=1):
        print()
        print(
            f"📖 Processing PYQ PDF "
            f"{index}/{len(pyq_files)}: {pdf.name}"
        )

        try:
            text = extract_pdf(pdf)
            extracted = identify_pyq_questions(
                pdf,
                text,
            )
        except Exception as exc:
            print(f"   ⚠️ Could not process: {exc}")
            continue

        questions = extracted.get("questions", [])

        print(
            f"   ✅ Extracted {len(questions)} "
            f"actual question(s)."
        )

        for question in questions:
            print(
                f"   📝 {question.get('year', 'unknown')} "
                f"Q{question.get('question_number', '?')}"
            )

            try:
                mapping = map_question_to_syllabus(
                    question,
                    syllabus,
                )

                solution = solve_actual_pyq(
                    question,
                    mapping,
                )

            except Exception as exc:
                mapping = {
                    "section": "not analyzed",
                    "topic": "not analyzed",
                    "subtopic": "",
                    "confidence": "low",
                }

                solution = (
                    "Solution could not be generated: "
                    f"{exc}"
                )

            supplied_pyqs.append(
                {
                    "paper": pdf.name,
                    "question": question,
                    "mapping": mapping,
                    "solution": solution,
                }
            )

    # 5. Web research for topics
    print()
    print("=" * 60)
    print("WEB RESEARCH")
    print("=" * 60)

    topics = []

    for section in syllabus.get("sections", []):
        for item in section.get("topics", []):
            topic = item.get("topic", "").strip()

            if topic and topic not in topics:
                topics.append(topic)

    topics = topics[:MAX_WEB_TOPICS]

    web_reports = []

    for i, topic in enumerate(topics, start=1):
        print()
        print(f"[{i}/{len(topics)}] {topic}")

        results = search_web_for_topic(topic)

        report = analyze_web_evidence(
            topic,
            results,
        )

        web_reports.append(report)

    # 6. Final report
    report_path = write_report(
        syllabus_path,
        syllabus,
        supplied_pyqs,
        web_reports,
    )

    json_path = OUTPUT_DIR / "GATE_PYQ_DATA.json"

    json_path.write_text(
        json.dumps(
            {
                "syllabus_file": str(syllabus_path),
                "syllabus": syllabus,
                "supplied_pyq_analysis": supplied_pyqs,
                "web_research": web_reports,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 60)
    print("                 COMPLETE")
    print("=" * 60)
    print()
    print("📘 Report:")
    print(report_path.resolve())
    print()
    print("🗂️ JSON data:")
    print(json_path.resolve())
    print()

    if not pyq_files:
        print(
            "ℹ️ No PYQ PDFs were supplied. "
            "The report contains web-verified PYQ source links, "
            "but no full web-found question text."
        )
    else:
        print(
            f"✅ {len(supplied_pyqs)} actual PYQs "
            "were analyzed from your supplied PDFs."
        )


if __name__ == "__main__":
    main()
