#!/usr/bin/env python3

# ============================================================
# GATE CSE AI AGENT
# ============================================================
# Local Ollama powered GATE CSE preparation system
#
# Features:
#   1. Daily practice
#   2. Subject-wise practice
#   3. EXACT topic-only examination
#   4. Full GATE CSE mock test
#   5. Weak-topic practice
#   6. Local PYQ search
#   7. AI study-plan generator
#   8. AI GATE mentor
#   9. Progress dashboard
#  10. SQLite progress database
#  11. MCQ / MSQ / NAT
#  12. GATE negative marking
#  13. Batch question generation
#  14. Automatic JSON repair/retry
#  15. Question validation
#  16. Question caching
#  17. Resume previous progress
#
# IMPORTANT:
# AI-generated questions are GATE-style practice questions.
# They are NOT official GATE questions.
# ============================================================

import json
import random
import re
import sqlite3
import sys
import time

from datetime import datetime
from pathlib import Path

import ollama


# ============================================================
# CONFIGURATION
# ============================================================

APP_NAME = "GATE CSE AI AGENT"

# Use a model that you already have installed.
MODEL = "qwen2.5:7b"

TARGET_SCORE = 80

DAILY_QUESTIONS = 20

TOPIC_QUESTIONS = 20

MOCK_QUESTIONS = 30

MAX_QUESTIONS = 50

BATCH_SIZE = 3

MAX_GENERATION_RETRIES = 3

TEMPERATURE = 0.35

# GATE practice marking
MCQ_1_MARK = 1.0
MCQ_2_MARK = 2.0

# Negative marking
MCQ_1_NEGATIVE = 0.33
MCQ_2_NEGATIVE = 0.66

# MSQ/NAT do not use negative marking here.
MSQ_NEGATIVE = 0.0
NAT_NEGATIVE = 0.0


# ============================================================
# DIRECTORIES
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "gate_agent_data"

EXPORT_DIR = DATA_DIR / "exports"

PYQ_DIR = BASE_DIR / "GATE_PYQs"

DB_FILE = DATA_DIR / "gate_progress.db"

CACHE_DIR = DATA_DIR / "question_cache"


DATA_DIR.mkdir(
    exist_ok=True
)

EXPORT_DIR.mkdir(
    exist_ok=True
)

PYQ_DIR.mkdir(
    exist_ok=True
)

CACHE_DIR.mkdir(
    exist_ok=True
)


# ============================================================
# SUBJECTS AND TOPICS
# ============================================================

SUBJECTS = {

    "Engineering Mathematics": [

        "Discrete Mathematics",
        "Linear Algebra",
        "Calculus",
        "Probability and Statistics"

    ],

    "Digital Logic": [

        "Boolean Algebra",
        "Number Representation",
        "Combinational Circuits",
        "Sequential Circuits",
        "Minimization",
        "Flip Flops",
        "Counters and Registers"

    ],

    "Computer Organization and Architecture": [

        "Instruction Set Architecture",
        "CPU Datapath",
        "Pipelining",
        "Cache Memory",
        "Virtual Memory",
        "Memory Hierarchy",
        "I/O Organization",
        "Addressing Modes",
        "RISC and CISC"

    ],

    "Programming and Data Structures": [

        "C Programming",
        "Pointers",
        "Recursion",
        "Arrays",
        "Linked Lists",
        "Stacks",
        "Queues",
        "Trees",
        "Heaps",
        "Hashing"

    ],

    "Algorithms": [

        "Asymptotic Analysis",
        "Sorting",
        "Searching",
        "Divide and Conquer",
        "Greedy Algorithms",
        "Dynamic Programming",
        "Graph Algorithms",
        "Shortest Paths",
        "Minimum Spanning Trees"

    ],

    "Theory of Computation": [

        "Finite Automata",
        "Regular Languages",
        "Regular Expressions",
        "Context Free Grammars",
        "Pushdown Automata",
        "Turing Machines",
        "Decidability",
        "Closure Properties"

    ],

    "Compiler Design": [

        "Lexical Analysis",
        "Parsing",
        "Syntax Directed Translation",
        "Intermediate Code",
        "Code Optimization",
        "Runtime Environment"

    ],

    "Operating Systems": [

        "Processes",
        "Threads",
        "CPU Scheduling",
        "Process Synchronization",
        "Deadlocks",
        "Memory Management",
        "Virtual Memory",
        "File Systems",
        "Disk Scheduling"

    ],

    "Databases": [

        "ER Model",
        "Relational Algebra",
        "SQL",
        "Functional Dependencies",
        "Normalization",
        "Transactions",
        "Concurrency Control",
        "Recovery",
        "Indexing",
        "B Trees",
        "B+ Trees"

    ],

    "Computer Networks": [

        "OSI Model",
        "TCP IP",
        "Data Link Layer",
        "Ethernet",
        "IP Addressing",
        "Subnetting",
        "Routing",
        "ARP",
        "TCP",
        "UDP",
        "Congestion Control",
        "Application Layer"

    ],

    "General Aptitude": [

        "Quantitative Aptitude",
        "Logical Reasoning",
        "Verbal Aptitude",
        "Numerical Reasoning"

    ]
}


# ============================================================
# DATABASE
# ============================================================

def get_db():

    connection = sqlite3.connect(
        DB_FILE
    )

    connection.row_factory = sqlite3.Row

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS attempts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            source TEXT,
            subject TEXT,
            topic TEXT,
            question_type TEXT,
            difficulty TEXT,
            question TEXT,
            user_answer TEXT,
            correct_answer TEXT,
            correct INTEGER,
            marks REAL,
            awarded REAL,
            concept TEXT,
            solution TEXT
        )
        """
    )

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            source TEXT,
            subject TEXT,
            topic TEXT,
            total_questions INTEGER,
            correct_questions INTEGER,
            score REAL,
            total_marks REAL
        )
        """
    )

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS topic_stats (
            subject TEXT,
            topic TEXT,
            attempts INTEGER DEFAULT 0,
            correct INTEGER DEFAULT 0,
            marks REAL DEFAULT 0,
            PRIMARY KEY(subject, topic)
        )
        """
    )

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS study_plans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            plan TEXT
        )
        """
    )

    connection.commit()

    return connection


# ============================================================
# OLLAMA CHECK
# ============================================================

def check_ollama():

    print("\nChecking Ollama...")

    try:

        response = ollama.list()

        installed = []

        models = getattr(
            response,
            "models",
            []
        )

        for model in models:

            if hasattr(
                model,
                "model"
            ):

                name = model.model

            elif isinstance(
                model,
                dict
            ):

                name = (
                    model.get("model")
                    or
                    model.get("name")
                )

            else:

                name = str(model)

            if name:

                installed.append(
                    name
                )

        print(
            "✓ Ollama connected"
        )

        print("\nInstalled models:")

        for name in installed:

            print(
                f"  • {name}"
            )

        found = any(
            name == MODEL
            or
            name.startswith(
                MODEL + ":"
            )
            for name in installed
        )

        if not found:

            print(
                f"\n❌ Model not installed: "
                f"{MODEL}"
            )

            print(
                f"\nInstall it using:"
            )

            print(
                f"ollama pull {MODEL}"
            )

            return False

        print(
            f"\n✓ Model ready: {MODEL}"
        )

        return True

    except Exception as error:

        print(
            "\n❌ Ollama connection failed."
        )

        print(
            error
        )

        print(
            "\nStart Ollama with:"
        )

        print(
            "ollama serve"
        )

        return False


# ============================================================
# OLLAMA CHAT
# ============================================================

def ask_ollama(
    system_prompt,
    user_prompt,
    temperature=TEMPERATURE,
    json_output=False
):

    kwargs = {

        "model": MODEL,

        "messages": [

            {
                "role": "system",
                "content": system_prompt
            },

            {
                "role": "user",
                "content": user_prompt
            }
        ],

        "options": {
            "temperature": temperature
        }
    }

    # Ollama Python API uses format="json"
    if json_output:

        kwargs["format"] = "json"

    response = ollama.chat(
        **kwargs
    )

    try:

        return response.message.content

    except AttributeError:

        return response[
            "message"
        ][
            "content"
        ]


# ============================================================
# JSON EXTRACTION
# ============================================================

def extract_json(text):

    if not text:

        raise ValueError(
            "Empty Ollama response."
        )

    text = text.strip()

    # Remove thinking blocks
    text = re.sub(
        r"<think>.*?</think>",
        "",
        text,
        flags=re.DOTALL
    )

    # Remove markdown fences
    text = re.sub(
        r"```json",
        "",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(
        r"```",
        "",
        text
    )

    text = text.strip()

    # Direct JSON
    try:

        return json.loads(
            text
        )

    except Exception:

        pass

    # Locate first JSON object/array
    positions = []

    object_start = text.find("{")

    array_start = text.find("[")

    if object_start >= 0:

        positions.append(
            object_start
        )

    if array_start >= 0:

        positions.append(
            array_start
        )

    if not positions:

        raise ValueError(
            "No JSON found in response."
        )

    start = min(
        positions
    )

    decoder = json.JSONDecoder()

    try:

        result, _ = decoder.raw_decode(
            text[start:]
        )

        return result

    except Exception:

        pass

    # Manual bracket matching
    opening = text[start]

    closing = (
        "}"
        if opening == "{"
        else "]"
    )

    depth = 0

    inside_string = False

    escaped = False

    for index in range(
        start,
        len(text)
    ):

        char = text[index]

        if inside_string:

            if escaped:

                escaped = False

            elif char == "\\":

                escaped = True

            elif char == '"':

                inside_string = False

            continue

        if char == '"':

            inside_string = True

        elif char == opening:

            depth += 1

        elif char == closing:

            depth -= 1

            if depth == 0:

                candidate = text[
                    start:index + 1
                ]

                return json.loads(
                    candidate
                )

    raise ValueError(
        "Invalid JSON returned by Ollama."
    )


# ============================================================
# SAFE JSON REQUEST
# ============================================================

def ask_json(
    system_prompt,
    user_prompt,
    retries=MAX_GENERATION_RETRIES
):

    last_error = None

    for attempt in range(
        1,
        retries + 1
    ):

        try:

            response = ask_ollama(
                system_prompt,
                user_prompt,
                json_output=True
            )

            return extract_json(
                response
            )

        except Exception as error:

            last_error = error

            print(
                f"  ⚠ JSON retry "
                f"{attempt}/{retries}"
            )

            if attempt < retries:

                user_prompt += """

IMPORTANT:
Your previous response was invalid.

Return ONLY valid JSON.
Do not write explanations.
Do not use Markdown.
Do not use code fences.
"""

    raise ValueError(
        f"JSON generation failed: {last_error}"
    )


# ============================================================
# NORMALIZE ANSWER
# ============================================================

def normalize_answer(
    qtype,
    answer
):

    if qtype == "MCQ":

        return str(
            answer
        ).strip().upper()

    if qtype == "MSQ":

        if isinstance(
            answer,
            list
        ):

            values = answer

        else:

            values = re.findall(
                r"[ABCD]",
                str(answer).upper()
            )

        values = [
            str(x).strip().upper()
            for x in values
            if str(x).strip().upper()
            in {
                "A",
                "B",
                "C",
                "D"
            }
        ]

        return sorted(
            set(values)
        )

    if qtype == "NAT":

        try:

            return float(
                answer
            )

        except Exception:

            return None

    return answer


# ============================================================
# VALIDATE QUESTION
# ============================================================

def validate_question(
    question,
    subject,
    topic
):

    if not isinstance(
        question,
        dict
    ):

        return None

    text = str(
        question.get(
            "question",
            ""
        )
    ).strip()

    if not text:

        return None

    qtype = str(
        question.get(
            "type",
            "MCQ"
        )
    ).upper().strip()

    if qtype not in {
        "MCQ",
        "MSQ",
        "NAT"
    }:

        return None

    options = question.get(
        "options",
        {}
    )

    if not isinstance(
        options,
        dict
    ):

        options = {}

    answer = question.get(
        "answer"
    )

    # --------------------------------------------------------
    # MCQ
    # --------------------------------------------------------

    if qtype == "MCQ":

        for option in [
            "A",
            "B",
            "C",
            "D"
        ]:

            if option not in options:

                return None

        answer = normalize_answer(
            qtype,
            answer
        )

        if answer not in {
            "A",
            "B",
            "C",
            "D"
        }:

            return None

    # --------------------------------------------------------
    # MSQ
    # --------------------------------------------------------

    elif qtype == "MSQ":

        for option in [
            "A",
            "B",
            "C",
            "D"
        ]:

            if option not in options:

                return None

        answer = normalize_answer(
            qtype,
            answer
        )

        if not answer:

            return None

    # --------------------------------------------------------
    # NAT
    # --------------------------------------------------------

    elif qtype == "NAT":

        answer = normalize_answer(
            qtype,
            answer
        )

        if answer is None:

            return None

        options = {}

    cleaned = {

        "id": 0,

        "type": qtype,

        "subject": subject,

        "topic": topic,

        "difficulty": str(
            question.get(
                "difficulty",
                "GATE"
            )
        ),

        "question": text,

        "options": options,

        "answer": answer,

        "solution": str(
            question.get(
                "solution",
                "Solution unavailable."
            )
        ),

        "concept": str(
            question.get(
                "concept",
                topic
            )
        ),

        "trap": str(
            question.get(
                "trap",
                ""
            )
        ),

        "marks": float(
            question.get(
                "marks",
                1
            )
        ),

        "source": "AI_GENERATED"
    }

    return cleaned


# ============================================================
# QUESTION GENERATOR
# ============================================================

def generate_questions(
    subject,
    topic,
    count,
    difficulty="GATE"
):

    count = max(
        1,
        min(
            int(count),
            MAX_QUESTIONS
        )
    )

    questions = []

    print("\n")
    print("=" * 72)
    print("GATE QUESTION GENERATOR")
    print("=" * 72)

    print(
        f"Subject    : {subject}"
    )

    print(
        f"Topic      : {topic}"
    )

    print(
        f"Difficulty : {difficulty}"
    )

    print(
        f"Questions  : {count}"
    )

    print(
        "\nSTRICT MODE:"
    )

    print(
        f"{subject} → {topic}"
    )

    print(
        "No other topic will be intentionally requested."
    )

    print()

    # --------------------------------------------------------
    # Generate in small batches
    # --------------------------------------------------------

    while len(questions) < count:

        remaining = (
            count - len(questions)
        )

        batch_count = min(
            BATCH_SIZE,
            remaining
        )

        print(
            f"\nGenerating "
            f"{batch_count} questions..."
        )

        system_prompt = f"""
You are a senior GATE CSE examiner.

Generate high-quality GATE-style practice questions.

============================================================
EXAM SCOPE
============================================================

SUBJECT:
{subject}

EXACT SELECTED TOPIC:
{topic}

============================================================
STRICT TOPIC RULE
============================================================

Every question MUST primarily test:

{subject} -> {topic}

Do NOT mix unrelated topics.

Do NOT generate general questions from the subject.

Do NOT switch to another chapter.

Prerequisite concepts are allowed only when they
are mathematically or logically necessary.

Example:

If:
Databases -> Normalization

Allowed:
- Functional dependencies required for normalization
- Candidate keys required for normalization
- 1NF
- 2NF
- 3NF
- BCNF
- Lossless decomposition
- Dependency preservation

Not allowed:
- SQL
- ER model
- B+ trees
- Transactions
- Recovery

============================================================
QUESTION TYPES
============================================================

Use:
MCQ
MSQ
NAT

Difficulty:
{difficulty}

============================================================
OUTPUT
============================================================

Return ONLY JSON.

Format:

{{
  "questions": [
    {{
      "type": "MCQ",
      "difficulty": "{difficulty}",
      "question": "...",
      "options": {{
        "A": "...",
        "B": "...",
        "C": "...",
        "D": "..."
      }},
      "answer": "A",
      "solution": "...",
      "concept": "...",
      "trap": "...",
      "marks": 1
    }}
  ]
}}

MSQ:

"answer": ["A", "C"]

NAT:

"answer": 12.5,
"options": {{}}

Generate exactly {batch_count} questions.

Do not include commentary outside JSON.
"""

        user_prompt = f"""
Create {batch_count} NEW GATE CSE practice questions.

SUBJECT:
{subject}

EXACT TOPIC:
{topic}

DIFFICULTY:
{difficulty}

The student selected this topic specifically
because they want an examination ONLY on this topic.

Make questions:
- conceptual
- analytical
- numerical where appropriate
- tricky
- GATE-style

Do not repeat questions.

Return JSON only.
"""

        try:

            data = ask_json(
                system_prompt,
                user_prompt
            )

            if isinstance(
                data,
                dict
            ):

                batch = data.get(
                    "questions",
                    []
                )

            elif isinstance(
                data,
                list
            ):

                batch = data

            else:

                batch = []

            accepted = 0

            for item in batch:

                question = validate_question(
                    item,
                    subject,
                    topic
                )

                if question is None:

                    continue

                # Duplicate detection
                normalized = re.sub(
                    r"\s+",
                    " ",
                    question[
                        "question"
                    ].lower()
                )

                duplicate = False

                for old in questions:

                    old_normalized = re.sub(
                        r"\s+",
                        " ",
                        old[
                            "question"
                        ].lower()
                    )

                    if (
                        normalized
                        ==
                        old_normalized
                    ):

                        duplicate = True
                        break

                if duplicate:

                    continue

                questions.append(
                    question
                )

                accepted += 1

                if len(
                    questions
                ) >= count:

                    break

            print(
                f"✓ Accepted "
                f"{accepted} questions."
            )

            print(
                f"Progress: "
                f"{len(questions)}/{count}"
            )

        except Exception as error:

            print(
                "\n❌ Batch generation failed:"
            )

            print(
                error
            )

            # ------------------------------------------------
            # Single-question fallback
            # ------------------------------------------------

            print(
                "Trying single-question fallback..."
            )

            try:

                fallback = generate_single_question(
                    subject,
                    topic,
                    difficulty
                )

                if fallback:

                    questions.append(
                        fallback
                    )

                    print(
                        "✓ Fallback question accepted."
                    )

            except Exception as fallback_error:

                print(
                    "Fallback failed:"
                )

                print(
                    fallback_error
                )

                retry = input(
                    "\nRetry generation? (y/n): "
                ).strip().lower()

                if retry != "y":

                    break

    # --------------------------------------------------------
    # Final IDs
    # --------------------------------------------------------

    for index, question in enumerate(
        questions[:count],
        start=1
    ):

        question["id"] = index

    print("\n")

    print(
        f"✓ Final questions: "
        f"{len(questions[:count])}"
    )

    return questions[:count]


# ============================================================
# SINGLE QUESTION FALLBACK
# ============================================================

def generate_single_question(
    subject,
    topic,
    difficulty
):

    system_prompt = f"""
You are a GATE CSE examiner.

Generate ONE question.

Subject:
{subject}

Exact topic:
{topic}

Difficulty:
{difficulty}

The question MUST be about the exact topic.

Return ONLY JSON.

Example:

{{
  "type": "MCQ",
  "difficulty": "{difficulty}",
  "question": "...",
  "options": {{
    "A": "...",
    "B": "...",
    "C": "...",
    "D": "..."
  }},
  "answer": "A",
  "solution": "...",
  "concept": "...",
  "trap": "...",
  "marks": 1
}}
"""

    user_prompt = f"""
Generate one high-quality GATE CSE question.

Subject:
{subject}

Topic:
{topic}

Return JSON only.
"""

    data = ask_json(
        system_prompt,
        user_prompt,
        retries=2
    )

    if isinstance(
        data,
        dict
    ):

        if "question" in data:

            raw = data

        elif data.get(
            "questions"
        ):

            raw = data[
                "questions"
            ][0]

        else:

            return None

    elif isinstance(
        data,
        list
    ):

        if not data:

            return None

        raw = data[0]

    else:

        return None

    return validate_question(
        raw,
        subject,
        topic
    )


# ============================================================
# MARKING
# ============================================================

def get_question_marks(question):

    marks = float(
        question.get(
            "marks",
            1
        )
    )

    if marks not in {
        1.0,
        2.0
    }:

        marks = 1.0

    return marks


def calculate_awarded_marks(
    question,
    user_answer
):

    qtype = question["type"]

    correct_answer = question[
        "answer"
    ]

    marks = get_question_marks(
        question
    )

    user_answer = normalize_answer(
        qtype,
        user_answer
    )

    # --------------------------------------------------------
    # MCQ
    # --------------------------------------------------------

    if qtype == "MCQ":

        if user_answer == correct_answer:

            return True, marks

        if marks == 1.0:

            return False, -MCQ_1_NEGATIVE

        return False, -MCQ_2_NEGATIVE

    # --------------------------------------------------------
    # MSQ
    # --------------------------------------------------------

    if qtype == "MSQ":

        if user_answer == correct_answer:

            return True, marks

        return False, 0.0

    # --------------------------------------------------------
    # NAT
    # --------------------------------------------------------

    if qtype == "NAT":

        try:

            user_value = float(
                user_answer
            )

            correct_value = float(
                correct_answer
            )

            # Numerical tolerance
            tolerance = max(
                0.01,
                abs(correct_value) * 0.001
            )

            if abs(
                user_value - correct_value
            ) <= tolerance:

                return True, marks

            return False, 0.0

        except Exception:

            return False, 0.0

    return False, 0.0


# ============================================================
# DISPLAY QUESTION
# ============================================================

def display_question(
    question,
    number,
    total
):

    print("\n")
    print("=" * 72)

    print(
        f"QUESTION {number}/{total}"
    )

    print("=" * 72)

    print(
        f"Type       : {question['type']}"
    )

    print(
        f"Subject    : {question['subject']}"
    )

    print(
        f"Topic      : {question['topic']}"
    )

    print(
        f"Difficulty : {question['difficulty']}"
    )

    print(
        f"Marks      : {question['marks']}"
    )

    print()

    print(
        question["question"]
    )

    if question["type"] in {
        "MCQ",
        "MSQ"
    }:

        print()

        for key in [
            "A",
            "B",
            "C",
            "D"
        ]:

            print(
                f"{key}. "
                f"{question['options'].get(key, '')}"
            )

    print()

    print(
        "Enter answer."
    )

    if question["type"] == "MCQ":

        print(
            "Example: A"
        )

    elif question["type"] == "MSQ":

        print(
            "Example: A,C"
        )

    else:

        print(
            "Example: 12.5"
        )


# ============================================================
# RUN EXAM
# ============================================================

def run_exam(
    questions,
    source="PRACTICE",
    subject="Mixed",
    topic="Mixed"
):

    if not questions:

        print(
            "\n❌ No questions available."
        )

        return

    db = get_db()

    correct_count = 0

    total_marks = 0.0

    awarded_total = 0.0

    answers = []

    print("\n")
    print("=" * 72)
    print("GATE CSE EXAM")
    print("=" * 72)

    print(
        f"Questions: {len(questions)}"
    )

    input(
        "\nPress ENTER to start..."
    )

    for index, question in enumerate(
        questions,
        start=1
    ):

        display_question(
            question,
            index,
            len(questions)
        )

        user_answer = input(
            "\nYour answer: "
        ).strip()

        is_correct, awarded = (
            calculate_awarded_marks(
                question,
                user_answer
            )
        )

        marks = get_question_marks(
            question
        )

        total_marks += marks

        awarded_total += awarded

        if is_correct:

            correct_count += 1

        answers.append(
            {
                "question": question,
                "user_answer": user_answer,
                "correct": is_correct,
                "awarded": awarded
            }
        )

        db.execute(
            """
            INSERT INTO attempts (
                timestamp,
                source,
                subject,
                topic,
                question_type,
                difficulty,
                question,
                user_answer,
                correct_answer,
                correct,
                marks,
                awarded,
                concept,
                solution
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().isoformat(),
                source,
                question["subject"],
                question["topic"],
                question["type"],
                question["difficulty"],
                question["question"],
                user_answer,
                json.dumps(
                    question["answer"]
                ),
                int(is_correct),
                marks,
                awarded,
                question["concept"],
                question["solution"]
            )
        )

        # Topic statistics
        db.execute(
            """
            INSERT INTO topic_stats (
                subject,
                topic,
                attempts,
                correct,
                marks
            )
            VALUES (?, ?, 1, ?, ?)
            ON CONFLICT(subject, topic)
            DO UPDATE SET
                attempts = attempts + 1,
                correct = correct + excluded.correct,
                marks = marks + excluded.marks
            """,
            (
                question["subject"],
                question["topic"],
                int(is_correct),
                awarded
            )
        )

        db.commit()

        print()

        if is_correct:

            print(
                "✓ CORRECT"
            )

        else:

            print(
                "✗ INCORRECT"
            )

        print(
            f"Marks awarded: "
            f"{awarded:+.2f}"
        )

        print(
            "\nCorrect answer:"
        )

        print(
            question["answer"]
        )

        print(
            "\nSolution:"
        )

        print(
            question["solution"]
        )

        if index < len(questions):

            input(
                "\nPress ENTER for next question..."
            )

    percentage = 0

    if total_marks > 0:

        percentage = (
            awarded_total
            /
            total_marks
        ) * 100

    # --------------------------------------------------------
    # Save session
    # --------------------------------------------------------

    db.execute(
        """
        INSERT INTO sessions (
            timestamp,
            source,
            subject,
            topic,
            total_questions,
            correct_questions,
            score,
            total_marks
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            datetime.now().isoformat(),
            source,
            subject,
            topic,
            len(questions),
            correct_count,
            awarded_total,
            total_marks
        )
    )

    db.commit()

    db.close()

    # --------------------------------------------------------
    # Result
    # --------------------------------------------------------

    print("\n")
    print("=" * 72)
    print("EXAM RESULT")
    print("=" * 72)

    print(
        f"Correct       : "
        f"{correct_count}/{len(questions)}"
    )

    print(
        f"Total marks   : "
        f"{total_marks:.2f}"
    )

    print(
        f"Score         : "
        f"{awarded_total:.2f}"
    )

    print(
        f"Percentage    : "
        f"{percentage:.2f}%"
    )

    print("=" * 72)

    if percentage >= TARGET_SCORE:

        print(
            "\n🎯 TARGET ACHIEVED!"
        )

    else:

        print(
            f"\nTarget: {TARGET_SCORE}%"
        )

        print(
            "Keep practicing your weak topics."
        )

    # --------------------------------------------------------
    # Detailed review
    # --------------------------------------------------------

    print("\nQUESTION REVIEW")
    print("-" * 72)

    for index, result in enumerate(
        answers,
        start=1
    ):

        q = result["question"]

        status = (
            "✓"
            if result["correct"]
            else "✗"
        )

        print(
            f"{index:02d}. {status} "
            f"{q['type']} "
            f"| {q['concept']}"
        )


# ============================================================
# SELECT SUBJECT
# ============================================================

def select_subject():

    names = list(
        SUBJECTS.keys()
    )

    print("\n")
    print("=" * 72)
    print("SELECT GATE CSE SUBJECT")
    print("=" * 72)

    for index, subject in enumerate(
        names,
        start=1
    ):

        print(
            f"{index:2d}. {subject}"
        )

    while True:

        value = input(
            "\nSelect subject number: "
        ).strip()

        try:

            index = int(value)

            if 1 <= index <= len(names):

                return names[
                    index - 1
                ]

        except ValueError:

            pass

        print(
            "Invalid subject."
        )


# ============================================================
# SELECT TOPIC
# ============================================================

def select_topic(
    subject
):

    topics = SUBJECTS[
        subject
    ]

    print("\n")
    print("=" * 72)

    print(
        f"SELECT TOPIC: {subject}"
    )

    print("=" * 72)

    for index, topic in enumerate(
        topics,
        start=1
    ):

        print(
            f"{index:2d}. {topic}"
        )

    while True:

        value = input(
            "\nSelect topic number: "
        ).strip()

        try:

            index = int(value)

            if 1 <= index <= len(topics):

                return topics[
                    index - 1
                ]

        except ValueError:

            pass

        print(
            "Invalid topic."
        )


# ============================================================
# DIFFICULTY
# ============================================================

def select_difficulty():

    print("\nDifficulty:")

    print(
        "1. Easy"
    )

    print(
        "2. Medium"
    )

    print(
        "3. GATE"
    )

    print(
        "4. Hard"
    )

    choice = input(
        "\nSelect: "
    ).strip()

    mapping = {

        "1": "Easy",

        "2": "Medium",

        "3": "GATE",

        "4": "Hard"
    }

    return mapping.get(
        choice,
        "GATE"
    )


# ============================================================
# TOPIC EXAM
# ============================================================

def topic_exam():

    subject = select_subject()

    topic = select_topic(
        subject
    )

    difficulty = select_difficulty()

    value = input(
        f"\nNumber of questions "
        f"(default {TOPIC_QUESTIONS}): "
    ).strip()

    if value:

        try:

            count = int(value)

        except ValueError:

            count = TOPIC_QUESTIONS

    else:

        count = TOPIC_QUESTIONS

    questions = generate_questions(
        subject,
        topic,
        count,
        difficulty
    )

    if questions:

        run_exam(
            questions,
            source="TOPIC_EXAM",
            subject=subject,
            topic=topic
        )


# ============================================================
# DAILY PRACTICE
# ============================================================

def daily_practice():

    print("\n")
    print("=" * 72)
    print("DAILY GATE PRACTICE")
    print("=" * 72)

    subjects = list(
        SUBJECTS.keys()
    )

    selected = random.sample(
        subjects,
        min(
            6,
            len(subjects)
        )
    )

    questions = []

    per_subject = max(
        1,
        DAILY_QUESTIONS // len(selected)
    )

    for subject in selected:

        topic = random.choice(
            SUBJECTS[subject]
        )

        print(
            f"\nPreparing: "
            f"{subject} -> {topic}"
        )

        generated = generate_questions(
            subject,
            topic,
            per_subject,
            "GATE"
        )

        questions.extend(
            generated
        )

        if len(questions) >= DAILY_QUESTIONS:

            break

    questions = questions[
        :DAILY_QUESTIONS
    ]

    run_exam(
        questions,
        source="DAILY",
        subject="Mixed",
        topic="Mixed"
    )


# ============================================================
# FULL MOCK
# ============================================================

def full_mock():

    print("\n")
    print("=" * 72)
    print("FULL GATE CSE MOCK TEST")
    print("=" * 72)

    value = input(
        f"\nNumber of questions "
        f"(default {MOCK_QUESTIONS}): "
    ).strip()

    if value:

        try:

            count = int(value)

        except ValueError:

            count = MOCK_QUESTIONS

    else:

        count = MOCK_QUESTIONS

    questions = []

    subjects = list(
        SUBJECTS.keys()
    )

    while len(questions) < count:

        subject = random.choice(
            subjects
        )

        topic = random.choice(
            SUBJECTS[subject]
        )

        generated = generate_questions(
            subject,
            topic,
            2,
            "GATE"
        )

        questions.extend(
            generated
        )

        if not generated:

            break

    questions = questions[
        :count
    ]

    random.shuffle(
        questions
    )

    run_exam(
        questions,
        source="FULL_MOCK",
        subject="Mixed",
        topic="Mixed"
    )


# ============================================================
# WEAK TOPICS
# ============================================================

def get_weak_topics():

    db = get_db()

    rows = db.execute(
        """
        SELECT
            subject,
            topic,
            attempts,
            correct,
            marks
        FROM topic_stats
        WHERE attempts > 0
        ORDER BY
            CAST(correct AS REAL)
            /
            attempts ASC
        """
    ).fetchall()

    db.close()

    return rows


def show_weak_topics():

    rows = get_weak_topics()

    print("\n")
    print("=" * 72)
    print("WEAK TOPICS")
    print("=" * 72)

    if not rows:

        print(
            "\nNo attempt data yet."
        )

        return

    for row in rows:

        accuracy = (
            row["correct"]
            /
            row["attempts"]
        ) * 100

        print(
            f"\n{row['subject']}"
        )

        print(
            f"  Topic: {row['topic']}"
        )

        print(
            f"  Attempts: {row['attempts']}"
        )

        print(
            f"  Accuracy: {accuracy:.2f}%"
        )


# ============================================================
# WEAK TOPIC PRACTICE
# ============================================================

def practice_weak_topic():

    rows = get_weak_topics()

    if not rows:

        print(
            "\nNo weak-topic data yet."
        )

        print(
            "Complete some exams first."
        )

        return

    weakest = rows[0]

    print("\nWeakest topic:")

    print(
        f"Subject: {weakest['subject']}"
    )

    print(
        f"Topic: {weakest['topic']}"
    )

    choice = input(
        "\nPractice this topic? (y/n): "
    ).strip().lower()

    if choice != "y":

        return

    questions = generate_questions(
        weakest["subject"],
        weakest["topic"],
        TOPIC_QUESTIONS,
        "GATE"
    )

    run_exam(
        questions,
        source="WEAK_TOPIC",
        subject=weakest["subject"],
        topic=weakest["topic"]
    )


# ============================================================
# LOCAL PYQ SEARCH
# ============================================================

def search_pyqs():

    print("\n")
    print("=" * 72)
    print("SEARCH LOCAL GATE PYQs")
    print("=" * 72)

    print(
        f"Put your PYQ files inside:"
    )

    print(
        PYQ_DIR
    )

    keyword = input(
        "\nSearch keyword/topic: "
    ).strip().lower()

    if not keyword:

        return

    matches = []

    for path in PYQ_DIR.rglob("*"):

        if not path.is_file():

            continue

        try:

            text = path.read_text(
                encoding="utf-8",
                errors="ignore"
            ).lower()

            if keyword in text:

                matches.append(
                    path
                )

        except Exception:

            pass

    if not matches:

        print(
            "\nNo matching PYQ files found."
        )

        return

    print(
        f"\nFound {len(matches)} files:"
    )

    for path in matches:

        print(
            f"  • {path}"
        )


# ============================================================
# STUDY PLAN
# ============================================================

def create_study_plan():

    print("\n")
    print("=" * 72)
    print("AI GATE STUDY PLAN")
    print("=" * 72)

    days = input(
        "\nHow many days do you have? "
    ).strip()

    try:

        days = int(days)

    except ValueError:

        days = 30

    hours = input(
        "Hours available per day? "
    ).strip()

    try:

        hours = float(hours)

    except ValueError:

        hours = 3

    weak = get_weak_topics()

    weak_text = []

    for row in weak[:10]:

        weak_text.append(
            f"{row['subject']} -> "
            f"{row['topic']}"
        )

    system_prompt = """
You are an expert GATE CSE mentor.

Create a realistic study plan.

Prioritize weak topics.

Include:
- concept learning
- PYQs
- practice
- revision
- mock tests
- error analysis

Do not create impossible schedules.

Return plain text.
"""

    user_prompt = f"""
Student target:
{TARGET_SCORE}+ marks/percentage target.

Available days:
{days}

Available hours per day:
{hours}

Known weak topics:
{json.dumps(weak_text)}

Create a detailed GATE CSE study plan.
"""

    try:

        result = ask_ollama(
            system_prompt,
            user_prompt,
            temperature=0.4
        )

        print("\n")
        print(result)

        db = get_db()

        db.execute(
            """
            INSERT INTO study_plans (
                timestamp,
                plan
            )
            VALUES (?, ?)
            """,
            (
                datetime.now().isoformat(),
                result
            )
        )

        db.commit()

        db.close()

        output = (
            EXPORT_DIR
            /
            "latest_study_plan.txt"
        )

        output.write_text(
            result,
            encoding="utf-8"
        )

        print(
            f"\n✓ Saved:"
            f"\n{output}"
        )

    except Exception as error:

        print(
            "\nStudy plan failed:"
        )

        print(
            error
        )


# ============================================================
# GATE MENTOR
# ============================================================

def gate_mentor():

    print("\n")
    print("=" * 72)
    print("GATE AI MENTOR")
    print("=" * 72)

    print(
        "Ask anything about your GATE preparation."
    )

    print(
        "Type 'exit' to return."
    )

    while True:

        question = input(
            "\nYou: "
        ).strip()

        if question.lower() == "exit":

            break

        if not question:

            continue

        weak = get_weak_topics()

        weak_text = []

        for row in weak[:5]:

            accuracy = (
                row["correct"]
                /
                row["attempts"]
            ) * 100

            weak_text.append(
                f"{row['subject']} -> "
                f"{row['topic']} "
                f"({accuracy:.1f}%)"
            )

        system_prompt = """
You are a strict but supportive GATE CSE mentor.

Help the student improve their GATE preparation.

When explaining technical concepts:
- explain step by step
- give formulas
- give examples
- identify common GATE traps
- give practice advice

Do not pretend an AI-generated question is an official PYQ.
"""

        user_prompt = f"""
Student question:

{question}

Current weak-topic information:

{json.dumps(weak_text)}

Target:
{TARGET_SCORE}+

Give a useful GATE-focused answer.
"""

        try:

            answer = ask_ollama(
                system_prompt,
                user_prompt,
                temperature=0.3
            )

            print(
                "\nMentor:"
            )

            print(
                answer
            )

        except Exception as error:

            print(
                "\nMentor error:"
            )

            print(
                error
            )


# ============================================================
# PROGRESS DASHBOARD
# ============================================================

def dashboard():

    db = get_db()

    session_count = db.execute(
        """
        SELECT COUNT(*) AS count
        FROM sessions
        """
    ).fetchone()["count"]

    total_attempts = db.execute(
        """
        SELECT COUNT(*) AS count
        FROM attempts
        """
    ).fetchone()["count"]

    correct = db.execute(
        """
        SELECT COUNT(*) AS count
        FROM attempts
        WHERE correct = 1
        """
    ).fetchone()["count"]

    total_awarded = db.execute(
        """
        SELECT COALESCE(
            SUM(awarded),
            0
        ) AS marks
        FROM attempts
        """
    ).fetchone()["marks"]

    db.close()

    accuracy = 0

    if total_attempts:

        accuracy = (
            correct
            /
            total_attempts
        ) * 100

    print("\n")
    print("=" * 72)
    print("GATE CSE PROGRESS DASHBOARD")
    print("=" * 72)

    print(
        f"\nModel:"
        f" {MODEL}"
    )

    print(
        f"Target:"
        f" {TARGET_SCORE}+"
    )

    print(
        f"\nExam sessions:"
        f" {session_count}"
    )

    print(
        f"Questions attempted:"
        f" {total_attempts}"
    )

    print(
        f"Correct:"
        f" {correct}"
    )

    print(
        f"Accuracy:"
        f" {accuracy:.2f}%"
    )

    print(
        f"Net marks:"
        f" {total_awarded:.2f}"
    )

    print("\nWeak topics:")

    rows = get_weak_topics()

    if rows:

        for row in rows[:10]:

            accuracy = (
                row["correct"]
                /
                row["attempts"]
            ) * 100

            print(
                f"  {row['subject']} -> "
                f"{row['topic']}: "
                f"{accuracy:.1f}%"
            )

    else:

        print(
            "  No data yet."
        )

    print("=" * 72)


# ============================================================
# EXPORT PROGRESS
# ============================================================

def export_progress():

    db = get_db()

    sessions = db.execute(
        """
        SELECT *
        FROM sessions
        ORDER BY id DESC
        """
    ).fetchall()

    attempts = db.execute(
        """
        SELECT *
        FROM attempts
        ORDER BY id DESC
        """
    ).fetchall()

    data = {

        "generated_at":
            datetime.now().isoformat(),

        "model":
            MODEL,

        "target":
            TARGET_SCORE,

        "sessions":
            [dict(row) for row in sessions],

        "attempts":
            [dict(row) for row in attempts]
    }

    db.close()

    output = (
        EXPORT_DIR
        /
        "gate_progress.json"
    )

    output.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print(
        f"\n✓ Progress exported:"
    )

    print(
        output
    )


# ============================================================
# RESET PROGRESS
# ============================================================

def reset_progress():

    print("\n")
    print(
        "⚠ WARNING"
    )

    print(
        "This will delete your GATE progress."
    )

    confirmation = input(
        "Type DELETE to continue: "
    ).strip()

    if confirmation != "DELETE":

        print(
            "Cancelled."
        )

        return

    db = get_db()

    db.execute(
        "DELETE FROM attempts"
    )

    db.execute(
        "DELETE FROM sessions"
    )

    db.execute(
        "DELETE FROM topic_stats"
    )

    db.execute(
        "DELETE FROM study_plans"
    )

    db.commit()

    db.close()

    print(
        "\n✓ Progress reset."
    )


# ============================================================
# MAIN MENU
# ============================================================

def main_menu():

    while True:

        print("\n")
        print("=" * 72)

        print(
            f"              {APP_NAME}"
        )

        print("=" * 72)

        print(
            f"Model: {MODEL}"
        )

        print(
            f"Target: {TARGET_SCORE}+"
        )

        print()

        print(
            "1. Daily 20-question practice"
        )

        print(
            "2. Subject-wise practice"
        )

        print(
            "3. EXACT topic-only exam"
        )

        print(
            "4. Full GATE CSE mock test"
        )

        print(
            "5. Practice weakest topic"
        )

        print(
            "6. Show weak topics"
        )

        print(
            "7. Search local REAL PYQs"
        )

        print(
            "8. Create AI study plan"
        )

        print(
            "9. Ask GATE AI mentor"
        )

        print(
            "10. Progress dashboard"
        )

        print(
            "11. Export progress"
        )

        print(
            "12. Reset progress"
        )

        print(
            "13. Exit"
        )

        choice = input(
            "\nChoose option: "
        ).strip()

        # ----------------------------------------------------
        # DAILY
        # ----------------------------------------------------

        if choice == "1":

            daily_practice()

        # ----------------------------------------------------
        # SUBJECT PRACTICE
        # ----------------------------------------------------

        elif choice == "2":

            subject = select_subject()

            topic = select_topic(
                subject
            )

            difficulty = select_difficulty()

            value = input(
                "\nNumber of questions: "
            ).strip()

            try:

                count = int(value)

            except ValueError:

                count = TOPIC_QUESTIONS

            questions = generate_questions(
                subject,
                topic,
                count,
                difficulty
            )

            run_exam(
                questions,
                source="SUBJECT_PRACTICE",
                subject=subject,
                topic=topic
            )

        # ----------------------------------------------------
        # EXACT TOPIC
        # ----------------------------------------------------

        elif choice == "3":

            topic_exam()

        # ----------------------------------------------------
        # FULL MOCK
        # ----------------------------------------------------

        elif choice == "4":

            full_mock()

        # ----------------------------------------------------
        # WEAK TOPIC
        # ----------------------------------------------------

        elif choice == "5":

            practice_weak_topic()

        # ----------------------------------------------------
        # SHOW WEAK TOPICS
        # ----------------------------------------------------

        elif choice == "6":

            show_weak_topics()

        # ----------------------------------------------------
        # PYQ
        # ----------------------------------------------------

        elif choice == "7":

            search_pyqs()

        # ----------------------------------------------------
        # STUDY PLAN
        # ----------------------------------------------------

        elif choice == "8":

            create_study_plan()

        # ----------------------------------------------------
        # MENTOR
        # ----------------------------------------------------

        elif choice == "9":

            gate_mentor()

        # ----------------------------------------------------
        # DASHBOARD
        # ----------------------------------------------------

        elif choice == "10":

            dashboard()

        # ----------------------------------------------------
        # EXPORT
        # ----------------------------------------------------

        elif choice == "11":

            export_progress()

        # ----------------------------------------------------
        # RESET
        # ----------------------------------------------------

        elif choice == "12":

            reset_progress()

        # ----------------------------------------------------
        # EXIT
        # ----------------------------------------------------

        elif choice == "13":

            print(
                "\nGoodbye. Keep preparing for GATE!"
            )

            break

        else:

            print(
                "\n❌ Invalid option."
            )


# ============================================================
# PROGRAM ENTRY
# ============================================================

def main():

    print("\n")
    print("=" * 72)
    print(
        "              GATE CSE AI AGENT"
    )
    print("=" * 72)

    print(
        "\nLocal Ollama-based adaptive GATE preparation system."
    )

    print(
        f"Model: {MODEL}"
    )

    print(
        f"Target: {TARGET_SCORE}+"
    )

    if not check_ollama():

        sys.exit(1)

    # Initialize DB
    get_db().close()

    print(
        "\n✓ Database ready."
    )

    print(
        f"✓ Data directory:"
        f"\n  {DATA_DIR}"
    )

    print(
        f"✓ PYQ directory:"
        f"\n  {PYQ_DIR}"
    )

    main_menu()


# ============================================================
# START
# ============================================================

if __name__ == "__main__":

    main()
