#!/usr/bin/env python3

"""
============================================================
GATE CSE DEEP AI AGENT
============================================================

Local GATE CSE preparation system powered by Ollama.

Features:
    • Ollama local LLM
    • Qwen 3.5 support
    • Subject → Topic selection
    • Strict single-topic examination
    • MCQ / MSQ / NAT
    • Adaptive difficulty
    • Automatic scoring
    • Detailed explanations
    • Weak-topic detection
    • SQLite progress tracking
    • Topic accuracy
    • Study history
    • AI performance analysis
    • AI study plan
    • Full mock tests
    • Topic tests
    • Incorrect-question practice

IMPORTANT:
AI-generated questions are GATE-style practice questions.
They are NOT official GATE previous-year questions.
============================================================
"""

import json
import random
import re
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

import ollama


# ============================================================
# CONFIGURATION
# ============================================================

APP_NAME = "GATE CSE DEEP AI AGENT"

MODEL = "qwen3.5:latest"

DATABASE_NAME = "gate_deep_progress.db"

MAX_JSON_RETRIES = 3

DEFAULT_TOPIC_QUESTIONS = 20

DEFAULT_MOCK_QUESTIONS = 30

TARGET_ACCURACY = 80


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "gate_agent_data"

DB_FILE = DATA_DIR / DATABASE_NAME

EXPORT_DIR = DATA_DIR / "exports"

DATA_DIR.mkdir(
    exist_ok=True
)

EXPORT_DIR.mkdir(
    exist_ok=True
)


# ============================================================
# GATE CSE SYLLABUS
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
        "Combinational Circuits",
        "Sequential Circuits",
        "Number Representation",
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

    connection.execute("""
        CREATE TABLE IF NOT EXISTS attempts (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            timestamp TEXT,

            subject TEXT,

            topic TEXT,

            question_type TEXT,

            difficulty TEXT,

            question TEXT,

            user_answer TEXT,

            correct_answer TEXT,

            correct INTEGER,

            marks REAL,

            concept TEXT,

            solution TEXT,

            source TEXT

        )
    """)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS sessions (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            timestamp TEXT,

            mode TEXT,

            subject TEXT,

            topic TEXT,

            total_questions INTEGER,

            correct_questions INTEGER,

            score REAL,

            total_marks REAL

        )
    """)

    connection.commit()

    return connection


# ============================================================
# OLLAMA CONNECTION
# ============================================================

def check_ollama():

    print("\nChecking Ollama...")

    try:

        response = ollama.list()

        models = []

        raw_models = getattr(
            response,
            "models",
            []
        )

        for model in raw_models:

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

                models.append(name)

        print(
            "✓ Ollama connected"
        )

        print("\nInstalled models:")

        for model in models:

            print(
                "  •",
                model
            )

        found = any(

            name == MODEL
            or
            name.startswith(
                MODEL + ":"
            )

            for name in models

        )

        if not found:

            print(
                f"\n❌ Model not found: {MODEL}"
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
    temperature=0.2,
    json_mode=False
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

            "temperature": temperature,

            "top_p": 0.9,

            "top_k": 40,

            "repeat_penalty": 1.05

        }

    }

    if json_mode:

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

    text = re.sub(
        r"<think>.*?</think>",
        "",
        text,
        flags=re.DOTALL
    )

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

    try:

        return json.loads(
            text
        )

    except Exception:

        pass

    decoder = json.JSONDecoder()

    for index, char in enumerate(text):

        if char not in "{[":

            continue

        try:

            value, _ = decoder.raw_decode(
                text[index:]
            )

            return value

        except Exception:

            continue

    raise ValueError(
        "No valid JSON found."
    )


# ============================================================
# JSON AI REQUEST
# ============================================================

def ask_json(
    system_prompt,
    user_prompt
):

    last_response = ""

    for attempt in range(
        1,
        MAX_JSON_RETRIES + 1
    ):

        try:

            response = ask_ollama(

                system_prompt,

                user_prompt,

                temperature=0.15,

                json_mode=True

            )

            last_response = response

            return extract_json(
                response
            )

        except Exception as error:

            print(
                f"\n⚠ JSON error "
                f"{attempt}/{MAX_JSON_RETRIES}"
            )

            print(
                error
            )

            user_prompt = f"""
Your previous output was invalid.

Return ONLY valid JSON.

No markdown.
No explanation.
No ```json.
No text before JSON.
No text after JSON.

Original request:

{user_prompt}
"""

    print(
        "\n❌ Failed to generate valid JSON."
    )

    print(
        last_response
    )

    raise ValueError(
        "Invalid JSON from Ollama."
    )


# ============================================================
# DISPLAY HEADER
# ============================================================

def header(title):

    print("\n")
    print("=" * 72)
    print(title.center(72))
    print("=" * 72)


# ============================================================
# SELECT SUBJECT
# ============================================================

def select_subject():

    header(
        "SELECT GATE SUBJECT"
    )

    subjects = list(
        SUBJECTS.keys()
    )

    for index, subject in enumerate(
        subjects,
        start=1
    ):

        print(
            f"{index:2}. {subject}"
        )

    while True:

        choice = input(
            "\nSelect subject number: "
        ).strip()

        try:

            number = int(
                choice
            )

            if 1 <= number <= len(subjects):

                return subjects[
                    number - 1
                ]

        except ValueError:

            pass

        print(
            "Invalid selection."
        )


# ============================================================
# SELECT TOPIC
# ============================================================

def select_topic(
    subject
):

    header(
        f"SELECT TOPIC — {subject}"
    )

    topics = SUBJECTS[
        subject
    ]

    for index, topic in enumerate(
        topics,
        start=1
    ):

        print(
            f"{index:2}. {topic}"
        )

    while True:

        choice = input(
            "\nSelect topic number: "
        ).strip()

        try:

            number = int(
                choice
            )

            if 1 <= number <= len(topics):

                return topics[
                    number - 1
                ]

        except ValueError:

            pass

        print(
            "Invalid topic."
        )


# ============================================================
# TOPIC ACCURACY
# ============================================================

def get_topic_stats(
    subject,
    topic
):

    connection = get_db()

    row = connection.execute(
        """
        SELECT
            COUNT(*) AS total,
            COALESCE(SUM(correct), 0) AS correct,
            COALESCE(SUM(marks), 0) AS marks
        FROM attempts
        WHERE subject = ?
        AND topic = ?
        """,
        (
            subject,
            topic
        )
    ).fetchone()

    connection.close()

    total = row["total"]

    correct = row["correct"]

    if total == 0:

        return {
            "total": 0,
            "correct": 0,
            "accuracy": None,
            "marks": 0
        }

    accuracy = (
        correct
        /
        total
        *
        100
    )

    return {

        "total": total,

        "correct": correct,

        "accuracy": accuracy,

        "marks": row["marks"]

    }


# ============================================================
# ADAPTIVE DIFFICULTY
# ============================================================

def choose_difficulty(
    subject,
    topic
):

    stats = get_topic_stats(
        subject,
        topic
    )

    accuracy = stats[
        "accuracy"
    ]

    if accuracy is None:

        return "GATE"

    if accuracy < 50:

        return "Easy"

    if accuracy < 65:

        return "Medium"

    if accuracy < 80:

        return "GATE"

    if accuracy < 90:

        return "Hard"

    return "Very Hard"


# ============================================================
# QUESTION GENERATOR
# ============================================================

def generate_questions(
    subject,
    topic,
    count,
    difficulty
):

    system_prompt = f"""
You are an expert GATE CSE examiner.

============================================================
STRICT EXAM SCOPE
============================================================

Subject:
{subject}

ONE EXACT TOPIC:
{topic}

The examination is STRICTLY restricted to this topic.

Do not intentionally test unrelated topics.

Prerequisite concepts are allowed only when necessary
to solve a question from the selected topic.

============================================================
QUESTION TYPES
============================================================

Generate a mixture of:

MCQ
MSQ
NAT

MCQ:
Exactly one correct answer.

MSQ:
One or more correct answers.

NAT:
Numerical answer.

============================================================
DIFFICULTY
============================================================

{difficulty}

Questions should test:

• conceptual understanding
• numerical ability
• analytical reasoning
• application
• common GATE traps
• multi-step reasoning

Avoid trivial questions.

Avoid ambiguous questions.

Do not create fake official PYQs.

============================================================
OUTPUT
============================================================

Return ONLY valid JSON.

Structure:

{{
    "questions": [
        {{
            "type": "MCQ",
            "difficulty": "Hard",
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

For MSQ:

"answer": ["A", "C"]

For NAT:

"answer": 12.5

NAT questions must have:

"options": {{}}

Generate exactly {count} questions.
"""

    user_prompt = f"""
Create a GATE CSE practice examination.

SUBJECT:
{subject}

EXACT TOPIC:
{topic}

NUMBER OF QUESTIONS:
{count}

DIFFICULTY:
{difficulty}

Every question must remain inside:

{subject} → {topic}

Do not mix unrelated topics.

Make every question useful for serious GATE preparation.

Return JSON only.
"""

    data = ask_json(
        system_prompt,
        user_prompt
    )

    if isinstance(
        data,
        dict
    ):

        questions = data.get(
            "questions",
            []
        )

    elif isinstance(
        data,
        list
    ):

        questions = data

    else:

        questions = []

    valid = []

    for item in questions:

        if not isinstance(
            item,
            dict
        ):

            continue

        text = str(
            item.get(
                "question",
                ""
            )
        ).strip()

        if not text:

            continue

        qtype = str(
            item.get(
                "type",
                "MCQ"
            )
        ).upper()

        if qtype not in {
            "MCQ",
            "MSQ",
            "NAT"
        }:

            continue

        options = item.get(
            "options",
            {}
        )

        if not isinstance(
            options,
            dict
        ):

            options = {}

        answer = item.get(
            "answer"
        )

        # ----------------------------------------------------
        # MCQ
        # ----------------------------------------------------

        if qtype == "MCQ":

            if not all(
                key in options
                for key in [
                    "A",
                    "B",
                    "C",
                    "D"
                ]
            ):

                continue

            answer = str(
                answer
            ).upper().strip()

            if answer not in {
                "A",
                "B",
                "C",
                "D"
            }:

                continue

        # ----------------------------------------------------
        # MSQ
        # ----------------------------------------------------

        elif qtype == "MSQ":

            if isinstance(
                answer,
                str
            ):

                answer = re.findall(
                    r"[ABCD]",
                    answer.upper()
                )

            if not isinstance(
                answer,
                list
            ):

                continue

            answer = sorted(
                set(
                    str(x).upper()
                    for x in answer
                    if str(x).upper()
                    in {
                        "A",
                        "B",
                        "C",
                        "D"
                    }
                )
            )

            if not answer:

                continue

        # ----------------------------------------------------
        # NAT
        # ----------------------------------------------------

        else:

            try:

                answer = float(
                    answer
                )

            except (
                ValueError,
                TypeError
            ):

                continue

            options = {}

        try:

            marks = float(
                item.get(
                    "marks",
                    1
                )
            )

        except (
            ValueError,
            TypeError
        ):

            marks = 1

        valid.append({

            "id":
                len(valid) + 1,

            "type":
                qtype,

            "difficulty":
                str(
                    item.get(
                        "difficulty",
                        difficulty
                    )
                ),

            "question":
                text,

            "options":
                options,

            "answer":
                answer,

            "solution":
                str(
                    item.get(
                        "solution",
                        ""
                    )
                ),

            "concept":
                str(
                    item.get(
                        "concept",
                        topic
                    )
                ),

            "trap":
                str(
                    item.get(
                        "trap",
                        ""
                    )
                ),

            "marks":
                marks,

            "subject":
                subject,

            "topic":
                topic,

            "source":
                "AI_GENERATED"

        })

        if len(valid) >= count:

            break

    if not valid:

        raise ValueError(
            "No valid questions generated."
        )

    return valid


# ============================================================
# DISPLAY QUESTION
# ============================================================

def display_question(
    question,
    number,
    total
):

    print("\n")
    print("-" * 72)

    print(
        f"QUESTION {number}/{total}"
    )

    print(
        f"Type       : {question['type']}"
    )

    print(
        f"Difficulty : {question['difficulty']}"
    )

    print(
        f"Marks      : {question['marks']}"
    )

    print("-" * 72)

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

            if key in question["options"]:

                print(
                    f"{key}. "
                    f"{question['options'][key]}"
                )

    print()


# ============================================================
# NORMALIZE USER ANSWER
# ============================================================

def normalize_answer(
    answer,
    qtype
):

    answer = answer.strip()

    if qtype == "MCQ":

        return answer.upper()

    if qtype == "MSQ":

        values = re.findall(
            r"[ABCD]",
            answer.upper()
        )

        return sorted(
            set(values)
        )

    if qtype == "NAT":

        try:

            return float(
                answer
            )

        except ValueError:

            return None

    return answer


# ============================================================
# CHECK ANSWER
# ============================================================

def check_answer(
    user_answer,
    correct_answer,
    qtype
):

    if qtype == "MCQ":

        return (
            user_answer
            ==
            correct_answer
        )

    if qtype == "MSQ":

        return (
            sorted(user_answer)
            ==
            sorted(correct_answer)
        )

    if qtype == "NAT":

        if user_answer is None:

            return False

        try:

            expected = float(
                correct_answer
            )

            # Small tolerance
            return abs(
                user_answer - expected
            ) <= 0.01

        except (
            ValueError,
            TypeError
        ):

            return False

    return False


# ============================================================
# SAVE ATTEMPT
# ============================================================

def save_attempt(
    question,
    user_answer,
    correct
):

    connection = get_db()

    connection.execute(
        """
        INSERT INTO attempts (

            timestamp,
            subject,
            topic,
            question_type,
            difficulty,
            question,
            user_answer,
            correct_answer,
            correct,
            marks,
            concept,
            solution,
            source

        )

        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,

        (

            datetime.now().isoformat(),

            question["subject"],

            question["topic"],

            question["type"],

            question["difficulty"],

            question["question"],

            json.dumps(
                user_answer
            ),

            json.dumps(
                question["answer"]
            ),

            int(correct),

            question["marks"]
            if correct
            else 0,

            question["concept"],

            question["solution"],

            question["source"]

        )
    )

    connection.commit()

    connection.close()


# ============================================================
# RUN EXAM
# ============================================================

def run_exam(
    questions,
    mode,
    subject,
    topic
):

    header(
        f"{mode} EXAM"
    )

    print(
        f"Subject : {subject}"
    )

    print(
        f"Topic   : {topic}"
    )

    print(
        f"Questions: {len(questions)}"
    )

    print(
        "\nAnswer format:"
    )

    print(
        "MCQ → A"
    )

    print(
        "MSQ → A,C"
    )

    print(
        "NAT → 12.5"
    )

    input(
        "\nPress ENTER to start..."
    )

    correct_count = 0

    total_marks = 0

    obtained_marks = 0

    results = []

    for index, question in enumerate(
        questions,
        start=1
    ):

        display_question(
            question,
            index,
            len(questions)
        )

        while True:

            user_input = input(
                "Your answer: "
            )

            user_answer = normalize_answer(
                user_input,
                question["type"]
            )

            if question["type"] == "NAT":

                if user_answer is None:

                    print(
                        "Enter a valid number."
                    )

                    continue

            elif question["type"] == "MCQ":

                if user_answer not in {
                    "A",
                    "B",
                    "C",
                    "D"
                }:

                    print(
                        "Enter A, B, C or D."
                    )

                    continue

            elif question["type"] == "MSQ":

                if not user_answer:

                    print(
                        "Enter answers such as A,C."
                    )

                    continue

            break

        correct = check_answer(

            user_answer,

            question["answer"],

            question["type"]

        )

        total_marks += question[
            "marks"
        ]

        if correct:

            correct_count += 1

            obtained_marks += question[
                "marks"
            ]

            print(
                "\n✓ CORRECT"
            )

        else:

            print(
                "\n✗ INCORRECT"
            )

        print(
            "\nCorrect answer:"
        )

        print(
            question["answer"]
        )

        print(
            "\nConcept:"
        )

        print(
            question["concept"]
        )

        print(
            "\nSolution:"
        )

        print(
            question["solution"]
        )

        if question.get(
            "trap"
        ):

            print(
                "\nCommon trap:"
            )

            print(
                question["trap"]
            )

        save_attempt(
            question,
            user_answer,
            correct
        )

        results.append({

            "question":
                question,

            "user_answer":
                user_answer,

            "correct":
                correct

        })

    # --------------------------------------------------------
    # Session score
    # --------------------------------------------------------

    percentage = (

        obtained_marks
        /
        total_marks
        *
        100

        if total_marks > 0
        else 0

    )

    connection = get_db()

    connection.execute(
        """
        INSERT INTO sessions (

            timestamp,
            mode,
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

            mode,

            subject,

            topic,

            len(questions),

            correct_count,

            percentage,

            total_marks

        )
    )

    connection.commit()

    connection.close()

    # --------------------------------------------------------
    # Result
    # --------------------------------------------------------

    header(
        "EXAM RESULT"
    )

    print(
        f"Subject       : {subject}"
    )

    print(
        f"Topic         : {topic}"
    )

    print(
        f"Correct       : "
        f"{correct_count}/{len(questions)}"
    )

    print(
        f"Marks         : "
        f"{obtained_marks:.2f}/"
        f"{total_marks:.2f}"
    )

    print(
        f"Accuracy      : "
        f"{percentage:.2f}%"
    )

    if percentage >= 90:

        print(
            "\n🔥 Excellent performance!"
        )

    elif percentage >= 80:

        print(
            "\n✓ Strong performance."
        )

    elif percentage >= 65:

        print(
            "\n⚠ Good, but more practice is needed."
        )

    else:

        print(
            "\n⚠ This topic needs serious revision."
        )

    return results


# ============================================================
# TOPIC EXAM
# ============================================================

def topic_exam():

    subject = select_subject()

    topic = select_topic(
        subject
    )

    stats = get_topic_stats(
        subject,
        topic
    )

    difficulty = choose_difficulty(
        subject,
        topic
    )

    header(
        "TOPIC EXAM CONFIGURATION"
    )

    print(
        f"Subject      : {subject}"
    )

    print(
        f"Topic        : {topic}"
    )

    print(
        f"Previous Qs  : {stats['total']}"
    )

    if stats["accuracy"] is None:

        print(
            "Previous accuracy: No data"
        )

    else:

        print(
            f"Previous accuracy: "
            f"{stats['accuracy']:.2f}%"
        )

    print(
        f"Adaptive difficulty: "
        f"{difficulty}"
    )

    value = input(
        f"\nNumber of questions "
        f"[default {DEFAULT_TOPIC_QUESTIONS}]: "
    ).strip()

    if value:

        try:

            count = int(
                value
            )

        except ValueError:

            count = DEFAULT_TOPIC_QUESTIONS

    else:

        count = DEFAULT_TOPIC_QUESTIONS

    count = max(
        1,
        min(
            count,
            50
        )
    )

    print(
        "\nGenerating strict topic exam..."
    )

    questions = generate_questions(

        subject,

        topic,

        count,

        difficulty

    )

    run_exam(

        questions,

        "TOPIC",

        subject,

        topic

    )


# ============================================================
# FULL MOCK TEST
# ============================================================

def full_mock():

    header(
        "FULL GATE CSE MOCK TEST"
    )

    value = input(
        f"Number of questions "
        f"[default {DEFAULT_MOCK_QUESTIONS}]: "
    ).strip()

    if value:

        try:

            count = int(
                value
            )

        except ValueError:

            count = DEFAULT_MOCK_QUESTIONS

    else:

        count = DEFAULT_MOCK_QUESTIONS

    count = max(
        5,
        min(
            count,
            50
        )
    )

    print(
        "\nGenerating full GATE-style mock..."
    )

    system_prompt = f"""
You are an expert GATE CSE examiner.

Create a balanced GATE CSE mock examination.

Include questions from multiple subjects.

Question types:

MCQ
MSQ
NAT

Generate exactly {count} questions.

Each question must include:

type
subject
topic
difficulty
question
options
answer
solution
concept
trap
marks

Return ONLY valid JSON.

Structure:

{{
    "questions": []
}}

These are AI-generated GATE-style questions,
NOT official GATE PYQs.
"""

    user_prompt = f"""
Generate {count} balanced GATE CSE questions.

Cover the major GATE CSE subjects.

Avoid excessive repetition.

Include conceptual, numerical and analytical questions.

Return JSON only.
"""

    data = ask_json(
        system_prompt,
        user_prompt
    )

    questions = data.get(
        "questions",
        []
    )

    valid = []

    for item in questions:

        if not isinstance(
            item,
            dict
        ):

            continue

        if not item.get(
            "question"
        ):

            continue

        item["id"] = (
            len(valid) + 1
        )

        item.setdefault(
            "type",
            "MCQ"
        )

        item.setdefault(
            "difficulty",
            "GATE"
        )

        item.setdefault(
            "options",
            {}
        )

        item.setdefault(
            "marks",
            1
        )

        item.setdefault(
            "concept",
            "General"
        )

        item.setdefault(
            "solution",
            ""
        )

        item.setdefault(
            "trap",
            ""
        )

        item.setdefault(
            "subject",
            "General"
        )

        item.setdefault(
            "topic",
            "General"
        )

        item["source"] = (
            "AI_GENERATED"
        )

        valid.append(
            item
        )

        if len(valid) >= count:

            break

    if not valid:

        print(
            "Could not generate mock."
        )

        return

    # Full mock has no single topic.
    # Use a generic label.

    run_exam(

        valid,

        "FULL MOCK",

        "GATE CSE",

        "Multiple Subjects"

    )


# ============================================================
# WEAK TOPICS
# ============================================================

def show_weak_topics():

    header(
        "WEAK TOPICS"
    )

    connection = get_db()

    rows = connection.execute(
        """
        SELECT
            subject,
            topic,
            COUNT(*) AS total,
            SUM(correct) AS correct
        FROM attempts
        GROUP BY subject, topic
        ORDER BY
            CAST(SUM(correct) AS REAL)
            /
            COUNT(*)
            ASC
        """
    ).fetchall()

    connection.close()

    if not rows:

        print(
            "No performance data yet."
        )

        return

    print(
        f"{'Subject':35} "
        f"{'Topic':30} "
        f"{'Accuracy':10}"
    )

    print(
        "-" * 80
    )

    for row in rows:

        accuracy = (

            row["correct"]
            /
            row["total"]
            *
            100

        )

        print(
            f"{row['subject'][:34]:35} "
            f"{row['topic'][:29]:30} "
            f"{accuracy:7.2f}%"
        )


# ============================================================
# OVERALL PROGRESS
# ============================================================

def show_progress():

    header(
        "GATE PROGRESS"
    )

    connection = get_db()

    row = connection.execute(
        """
        SELECT
            COUNT(*) AS total,
            SUM(correct) AS correct
        FROM attempts
        """
    ).fetchone()

    sessions = connection.execute(
        """
        SELECT
            COUNT(*) AS total_sessions
        FROM sessions
        """
    ).fetchone()

    connection.close()

    total = row["total"]

    correct = row["correct"] or 0

    if total == 0:

        print(
            "No attempts recorded."
        )

        return

    accuracy = (
        correct
        /
        total
        *
        100
    )

    print(
        f"Questions attempted : {total}"
    )

    print(
        f"Correct answers     : {correct}"
    )

    print(
        f"Overall accuracy    : "
        f"{accuracy:.2f}%"
    )

    print(
        f"Exam sessions       : "
        f"{sessions['total_sessions']}"
    )

    print(
        "\nTarget accuracy:"
    )

    print(
        f"{TARGET_ACCURACY}%"
    )


# ============================================================
# AI PERFORMANCE ANALYSIS
# ============================================================

def ai_performance_analysis():

    connection = get_db()

    rows = connection.execute(
        """
        SELECT
            subject,
            topic,
            COUNT(*) AS total,
            SUM(correct) AS correct
        FROM attempts
        GROUP BY subject, topic
        """
    ).fetchall()

    connection.close()

    if not rows:

        print(
            "\nNo performance data available."
        )

        return

    performance = []

    for row in rows:

        accuracy = (
            row["correct"]
            /
            row["total"]
            *
            100
        )

        performance.append({

            "subject":
                row["subject"],

            "topic":
                row["topic"],

            "attempts":
                row["total"],

            "correct":
                row["correct"],

            "accuracy":
                round(
                    accuracy,
                    2
                )

        })

    system_prompt = """
You are an expert GATE CSE mentor.

Analyze the student's performance.

Identify:

1. Strong subjects
2. Weak subjects
3. Weak topics
4. Topics requiring revision
5. Recommended difficulty
6. Study priorities
7. Exam strategy
8. Common performance patterns

Do not invent performance data.

Return ONLY valid JSON.

Structure:

{
    "overall_assessment": "",
    "strong_topics": [],
    "weak_topics": [],
    "priority_topics": [],
    "recommendations": [],
    "strategy": []
}
"""

    user_prompt = f"""
Student performance:

{json.dumps(
    performance,
    indent=2
)}

Analyze the student and provide a practical
GATE CSE improvement strategy.
"""

    try:

        analysis = ask_json(
            system_prompt,
            user_prompt
        )

    except Exception as error:

        print(
            "\nAnalysis failed:"
        )

        print(
            error
        )

        return

    header(
        "AI PERFORMANCE ANALYSIS"
    )

    print(
        "\nOverall:"
    )

    print(
        analysis.get(
            "overall_assessment",
            ""
        )
    )

    print(
        "\nStrong topics:"
    )

    for item in analysis.get(
        "strong_topics",
        []
    ):

        print(
            "  ✓",
            item
        )

    print(
        "\nWeak topics:"
    )

    for item in analysis.get(
        "weak_topics",
        []
    ):

        print(
            "  ⚠",
            item
        )

    print(
        "\nPriority topics:"
    )

    for item in analysis.get(
        "priority_topics",
        []
    ):

        print(
            "  →",
            item
        )

    print(
        "\nRecommendations:"
    )

    for item in analysis.get(
        "recommendations",
        []
    ):

        print(
            "  •",
            item
        )

    print(
        "\nStrategy:"
    )

    for item in analysis.get(
        "strategy",
        []
    ):

        print(
            "  •",
            item
        )


# ============================================================
# AI STUDY PLAN
# ============================================================

def create_study_plan():

    days_input = input(
        "\nHow many days should the plan cover? "
        "[7]: "
    ).strip()

    try:

        days = int(
            days_input
        ) if days_input else 7

    except ValueError:

        days = 7

    days = max(
        1,
        min(
            days,
            60
        )
    )

    connection = get_db()

    rows = connection.execute(
        """
        SELECT
            subject,
            topic,
            COUNT(*) AS total,
            SUM(correct) AS correct
        FROM attempts
        GROUP BY subject, topic
        """
    ).fetchall()

    connection.close()

    performance = []

    for row in rows:

        accuracy = (
            row["correct"]
            /
            row["total"]
            *
            100
        )

        performance.append({

            "subject":
                row["subject"],

            "topic":
                row["topic"],

            "accuracy":
                round(
                    accuracy,
                    2
                )

        })

    system_prompt = f"""
You are a GATE CSE preparation mentor.

Create a {days}-day personalized study plan.

Prioritize weak topics.

Include:

• Concept revision
• Practice questions
• Numerical practice
• Revision
• Mock tests
• Error analysis

Do not invent the student's performance.

Return ONLY JSON.

Structure:

{{
    "plan": [
        {{
            "day": 1,
            "focus": "...",
            "subject": "...",
            "topic": "...",
            "activities": [],
            "questions": 20
        }}
    ]
}}
"""

    user_prompt = f"""
Student performance:

{json.dumps(
    performance,
    indent=2
)}

Create a realistic {days}-day GATE CSE study plan.
"""

    try:

        plan = ask_json(
            system_prompt,
            user_prompt
        )

    except Exception as error:

        print(
            "\nStudy plan generation failed."
        )

        print(
            error
        )

        return

    header(
        f"{days}-DAY AI STUDY PLAN"
    )

    for day in plan.get(
        "plan",
        []
    ):

        print(
            f"\nDAY {day.get('day')}"
        )

        print(
            f"Focus   : {day.get('focus')}"
        )

        print(
            f"Subject : {day.get('subject')}"
        )

        print(
            f"Topic   : {day.get('topic')}"
        )

        print(
            f"Questions: {day.get('questions')}"
        )

        for activity in day.get(
            "activities",
            []
        ):

            print(
                f"  • {activity}"
            )

    # Save plan

    filename = (
        EXPORT_DIR
        /
        f"study_plan_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )

    filename.write_text(

        json.dumps(
            plan,
            indent=2,
            ensure_ascii=False
        ),

        encoding="utf-8"

    )

    print(
        f"\n✓ Study plan saved:"
    )

    print(
        filename
    )


# ============================================================
# EXPORT PROGRESS
# ============================================================

def export_progress():

    connection = get_db()

    attempts = connection.execute(
        """
        SELECT *
        FROM attempts
        ORDER BY id
        """
    ).fetchall()

    connection.close()

    data = [

        dict(row)

        for row in attempts

    ]

    filename = (
        EXPORT_DIR
        /
        f"progress_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )

    filename.write_text(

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
        filename
    )


# ============================================================
# RETRY WRONG QUESTIONS
# ============================================================

def retry_wrong_questions():

    connection = get_db()

    rows = connection.execute(
        """
        SELECT *
        FROM attempts
        WHERE correct = 0
        ORDER BY id DESC
        LIMIT 20
        """
    ).fetchall()

    connection.close()

    if not rows:

        print(
            "\nNo incorrect questions available."
        )

        return

    header(
        "INCORRECT QUESTION REVIEW"
    )

    for index, row in enumerate(
        rows,
        start=1
    ):

        print(
            f"\n{index}. "
            f"{row['subject']} → "
            f"{row['topic']}"
        )

        print(
            f"Question: "
            f"{row['question']}"
        )

        print(
            f"Your answer: "
            f"{row['user_answer']}"
        )

        print(
            f"Correct answer: "
            f"{row['correct_answer']}"
        )

        print(
            f"Concept: "
            f"{row['concept']}"
        )

        print(
            f"Solution: "
            f"{row['solution']}"
        )

        print(
            "-" * 72
        )


# ============================================================
# MAIN MENU
# ============================================================

def main_menu():

    while True:

        header(
            APP_NAME
        )

        print(
            f"Model: {MODEL}"
        )

        print()

        print(
            "1. Topic Test"
        )

        print(
            "2. Full GATE Mock Test"
        )

        print(
            "3. Show Progress"
        )

        print(
            "4. Show Weak Topics"
        )

        print(
            "5. AI Performance Analysis"
        )

        print(
            "6. AI Study Plan"
        )

        print(
            "7. Review Wrong Questions"
        )

        print(
            "8. Export Progress"
        )

        print(
            "9. Exit"
        )

        choice = input(
            "\nChoose option: "
        ).strip()

        if choice == "1":

            try:

                topic_exam()

            except Exception as error:

                print(
                    "\nTopic test error:"
                )

                print(
                    error
                )

        elif choice == "2":

            try:

                full_mock()

            except Exception as error:

                print(
                    "\nMock test error:"
                )

                print(
                    error
                )

        elif choice == "3":

            show_progress()

        elif choice == "4":

            show_weak_topics()

        elif choice == "5":

            ai_performance_analysis()

        elif choice == "6":

            create_study_plan()

        elif choice == "7":

            retry_wrong_questions()

        elif choice == "8":

            export_progress()

        elif choice == "9":

            print(
                "\nGood luck with GATE! 🚀"
            )

            break

        else:

            print(
                "\nInvalid option."
            )


# ============================================================
# PROGRAM ENTRY
# ============================================================

def main():

    header(
        APP_NAME
    )

    print(
        "Local Ollama-powered adaptive GATE preparation system."
    )

    print(
        "\nThis application does NOT use a cloud API."
    )

    if not check_ollama():

        sys.exit(1)

    # Initialize database

    connection = get_db()

    connection.close()

    print(
        "\n✓ Database ready."
    )

    main_menu()


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()
