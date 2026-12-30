#!/usr/bin/env python3

# ============================================================
# GATE CSE AI AGENT
# Local Ollama Based Adaptive GATE Preparation System
# ============================================================

import json
import random
import re
import sqlite3
from datetime import datetime
from pathlib import Path

import ollama


# ============================================================
# CONFIGURATION
# ============================================================

APP_NAME = "GATE CSE AI AGENT"

MODEL = "qwen2.5:7b"

TARGET_SCORE = 80

DEFAULT_TOPIC_QUESTIONS = 20

DEFAULT_DAILY_QUESTIONS = 20

DEFAULT_MOCK_QUESTIONS = 30

MAX_QUESTIONS = 50

MAX_JSON_RETRIES = 3


# ============================================================
# DIRECTORIES
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "gate_agent_data"

PYQ_DIR = BASE_DIR / "GATE_PYQs"

EXPORT_DIR = DATA_DIR / "exports"

DB_FILE = DATA_DIR / "gate_progress.db"


DATA_DIR.mkdir(
    exist_ok=True
)

PYQ_DIR.mkdir(
    exist_ok=True
)

EXPORT_DIR.mkdir(
    exist_ok=True
)


# ============================================================
# GATE CSE SUBJECTS AND TOPICS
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

def get_database():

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

        installed_models = []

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

                installed_models.append(
                    name
                )

        print(
            "✓ Ollama connected"
        )

        print(
            "\nInstalled models:"
        )

        for model in installed_models:

            print(
                f"  • {model}"
            )

        found = any(

            name == MODEL
            or
            name.startswith(
                MODEL + ":"
            )

            for name in installed_models

        )

        if not found:

            print(
                f"\n❌ Required model "
                f"not found:"
            )

            print(
                MODEL
            )

            print(
                "\nInstall it with:"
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
            "\n❌ Cannot connect to Ollama."
        )

        print(
            error
        )

        print(
            "\nMake sure Ollama is running."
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
    temperature=0.2
):

    response = ollama.chat(

        model=MODEL,

        messages=[

            {
                "role": "system",
                "content": system_prompt
            },

            {
                "role": "user",
                "content": user_prompt
            }

        ],

        options={
            "temperature": temperature
        }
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
# ROBUST JSON EXTRACTION
# ============================================================

def extract_json(response_text):

    if not response_text:

        raise ValueError(
            "Ollama returned an empty response."
        )

    text = response_text.strip()

    # Remove <think>...</think>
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

    # --------------------------------------------------------
    # Try complete response
    # --------------------------------------------------------

    try:

        return json.loads(
            text
        )

    except Exception:

        pass

    # --------------------------------------------------------
    # Locate JSON object or array
    # --------------------------------------------------------

    object_position = text.find(
        "{"
    )

    array_position = text.find(
        "["
    )

    positions = []

    if object_position >= 0:

        positions.append(
            object_position
        )

    if array_position >= 0:

        positions.append(
            array_position
        )

    if not positions:

        raise ValueError(
            "No JSON object or array found."
        )

    start = min(
        positions
    )

    # --------------------------------------------------------
    # JSON decoder
    # --------------------------------------------------------

    decoder = json.JSONDecoder()

    try:

        value, _ = decoder.raw_decode(
            text[start:]
        )

        return value

    except Exception:

        pass

    # --------------------------------------------------------
    # Bracket matching
    # --------------------------------------------------------

    opening = text[start]

    closing = (
        "}"
        if opening == "{"
        else "]"
    )

    depth = 0

    in_string = False

    escaped = False

    for index in range(
        start,
        len(text)
    ):

        char = text[index]

        if in_string:

            if escaped:

                escaped = False

            elif char == "\\":

                escaped = True

            elif char == '"':

                in_string = False

            continue

        if char == '"':

            in_string = True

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
        "Could not parse valid JSON."
    )


# ============================================================
# OLLAMA JSON REQUEST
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
                user_prompt
            )

            last_response = response

            return extract_json(
                response
            )

        except Exception as error:

            print(
                f"\n⚠ JSON generation "
                f"failed "
                f"({attempt}/"
                f"{MAX_JSON_RETRIES})"
            )

            print(
                error
            )

            user_prompt = user_prompt + """

Your previous response was invalid.

Return ONLY valid JSON.

Do NOT include:
- Markdown
- ```json
- Explanations
- Introductory text
- Closing text

Start directly with { or [.
"""

    print(
        "\nOllama raw response:"
    )

    print(
        last_response
    )

    raise ValueError(
        "Ollama did not return valid JSON."
    )


# ============================================================
# GENERATE QUESTIONS
# ============================================================

def generate_questions(
    subject,
    topic,
    count=20,
    difficulty="GATE"
):

    # ========================================================
    # VERY IMPORTANT:
    #
    # subject + topic are passed separately.
    #
    # The model is explicitly forbidden from mixing topics.
    # ========================================================

    system_prompt = f"""

You are a senior GATE CSE examiner.

The student has selected EXACTLY ONE topic.

SUBJECT:
{subject}

SELECTED TOPIC:
{topic}

STRICT TOPIC BOUNDARY:

Every question MUST be directly related to:

{subject} → {topic}

DO NOT generate questions from other topics.

DO NOT mix topics.

DO NOT broaden the topic.

DO NOT use questions whose main concept belongs
to another topic.

For example:

If the selected topic is:
DBMS → Normalization

Allowed:
- Functional dependencies as required for normalization
- 1NF
- 2NF
- 3NF
- BCNF
- Lossless decomposition
- Dependency preservation
- Candidate keys when directly required for normalization

Not allowed:
- SQL query questions
- ER model questions
- Transaction scheduling
- B+ tree questions
- General database questions unrelated to normalization

The question must test the selected topic.

IMPORTANT:

These are AI-generated GATE-style questions.

They are NOT official GATE PYQs.

Question types:

MCQ
MSQ
NAT

Difficulty:
{difficulty}

Return ONLY JSON.

Use this exact structure:

{{
    "questions": [
        {{
            "type": "MCQ",
            "difficulty": "GATE",
            "question": "Question text",
            "options": {{
                "A": "Option A",
                "B": "Option B",
                "C": "Option C",
                "D": "Option D"
            }},
            "answer": "A",
            "solution": "Detailed solution",
            "concept": "Exact concept tested",
            "trap": "Common mistake",
            "marks": 1
        }}
    ]
}}

For MSQ:

"answer": ["A", "C"]

For NAT:

"answer": 12.5

NAT questions must NOT contain options.

Return exactly {count} questions.
"""

    user_prompt = f"""

Create a topic-focused GATE CSE examination.

SUBJECT:
{subject}

ONE AND ONLY ONE TOPIC:
{topic}

NUMBER OF QUESTIONS:
{count}

DIFFICULTY:
{difficulty}

Every question must remain inside:

{subject} → {topic}

The student specifically wants an exam ONLY on this
topic.

Generate different question patterns:

- conceptual
- numerical
- analytical
- tricky
- GATE-style reasoning

Do not repeat the same concept unnecessarily.

Provide a complete solution for every question.

Return JSON only.
"""

    data = ask_json(
        system_prompt,
        user_prompt
    )

    # ========================================================
    # FIX FOR:
    #
    # list indices must be integers or slices, not str
    #
    # Ollama may return:
    #
    # {
    #     "questions": [...]
    # }
    #
    # OR:
    #
    # [...]
    # ========================================================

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

    if not isinstance(
        questions,
        list
    ):

        questions = []

    valid_questions = []

    for item in questions:

        if not isinstance(
            item,
            dict
        ):

            continue

        question_text = str(
            item.get(
                "question",
                ""
            )
        ).strip()

        if not question_text:

            continue

        qtype = str(
            item.get(
                "type",
                "MCQ"
            )
        ).upper().strip()

        if qtype not in {
            "MCQ",
            "MSQ",
            "NAT"
        }:

            qtype = "MCQ"

        options = item.get(
            "options",
            {}
        )

        if not isinstance(
            options,
            dict
        ):

            options = {}

        # ----------------------------------------------------
        # MCQ validation
        # ----------------------------------------------------

        if qtype == "MCQ":

            required_options = [
                "A",
                "B",
                "C",
                "D"
            ]

            if not all(
                option in options
                for option in required_options
            ):

                continue

        answer = item.get(
            "answer",
            ""
        )

        # ----------------------------------------------------
        # MSQ normalization
        # ----------------------------------------------------

        if qtype == "MSQ":

            if isinstance(
                answer,
                list
            ):

                answer = [
                    str(x)
                    .strip()
                    .upper()
                    for x in answer
                ]

            else:

                answer = [
                    x
                    for x in re.split(
                        r"[, ]+",
                        str(answer)
                    )
                    if x
                ]

                answer = [
                    x.upper()
                    for x in answer
                ]

        # ----------------------------------------------------
        # NAT validation
        # ----------------------------------------------------

        if qtype == "NAT":

            if isinstance(
                answer,
                str
            ):

                try:

                    answer = float(
                        answer
                    )

                except ValueError:

                    continue

        question = {

            "id":
                len(valid_questions) + 1,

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
                question_text,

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
                float(
                    item.get(
                        "marks",
                        1
                    )
                ),

            "subject":
                subject,

            "topic":
                topic,

            "source":
                "AI_GENERATED"

        }

        valid_questions.append(
            question
        )

        if len(
            valid_questions
        ) >= count:

            break

    if not valid_questions:

        raise ValueError(
            "Ollama generated no valid questions."
        )

    return valid_questions


# ============================================================
# SELECT SUBJECT
# ============================================================

def choose_subject():

    subjects = list(
        SUBJECTS.keys()
    )

    print(
        "\n" + "=" * 70
    )

    print(
        "SELECT GATE SUBJECT"
    )

    print(
        "=" * 70
    )

    for index, subject in enumerate(
        subjects,
        start=1
    ):

        print(
            f"{index}. {subject}"
        )

    print(
        "0. Back"
    )

    value = input(
        "\nChoose subject: "
    ).strip()

    try:

        number = int(
            value
        )

    except ValueError:

        print(
            "Invalid selection."
        )

        return None

    if number == 0:

        return None

    if (
        number < 1
        or
        number > len(subjects)
    ):

        print(
            "Invalid subject."
        )

        return None

    return subjects[
        number - 1
    ]


# ============================================================
# SELECT ONE TOPIC
# ============================================================

def choose_topic(
    subject
):

    topics = SUBJECTS[
        subject
    ]

    print(
        "\n" + "=" * 70
    )

    print(
        f"{subject.upper()} — SELECT ONE TOPIC"
    )

    print(
        "=" * 70
    )

    for index, topic in enumerate(
        topics,
        start=1
    ):

        print(
            f"{index}. {topic}"
        )

    print(
        "0. Back"
    )

    value = input(
        "\nChoose ONE topic: "
    ).strip()

    try:

        number = int(
            value
        )

    except ValueError:

        print(
            "Invalid selection."
        )

        return None

    if number == 0:

        return None

    if (
        number < 1
        or
        number > len(topics)
    ):

        print(
            "Invalid topic."
        )

        return None

    return topics[
        number - 1
    ]


# ============================================================
# DISPLAY QUESTION
# ============================================================

def display_question(
    question,
    number,
    total
):

    print()
    print(
        "=" * 78
    )

    print(
        f"QUESTION {number}/{total}"
    )

    print(
        f"Subject : {question['subject']}"
    )

    print(
        f"Topic   : {question['topic']}"
    )

    print(
        f"Type    : {question['type']}"
    )

    print(
        f"Marks   : {question['marks']:g}"
    )

    print(
        "-" * 78
    )

    print(
        question["question"]
    )

    if question["type"] in {
        "MCQ",
        "MSQ"
    }:

        for option in [
            "A",
            "B",
            "C",
            "D"
        ]:

            if option in question[
                "options"
            ]:

                print(
                    f"\n{option}) "
                    f"{question['options'][option]}"
                )

    print(
        "-" * 78
    )


# ============================================================
# CHECK ANSWER
# ============================================================

def check_answer(
    question,
    user_answer
):

    qtype = question[
        "type"
    ]

    correct_answer = question[
        "answer"
    ]

    # --------------------------------------------------------
    # MCQ
    # --------------------------------------------------------

    if qtype == "MCQ":

        return (

            str(
                user_answer
            )
            .strip()
            .upper()

            ==

            str(
                correct_answer
            )
            .strip()
            .upper()

        )

    # --------------------------------------------------------
    # MSQ
    # --------------------------------------------------------

    if qtype == "MSQ":

        def normalize(
            value
        ):

            if isinstance(
                value,
                list
            ):

                values = value

            else:

                values = re.split(
                    r"[, ]+",
                    str(value)
                )

            return sorted(
                set(
                    str(x)
                    .strip()
                    .upper()
                    for x in values
                    if str(x).strip()
                )
            )

        return (

            normalize(
                user_answer
            )

            ==

            normalize(
                correct_answer
            )

        )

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

            tolerance = max(
                0.01,
                abs(correct_value)
                * 0.001
            )

            return (
                abs(
                    user_value
                    -
                    correct_value
                )
                <= tolerance
            )

        except Exception:

            return False

    return False


# ============================================================
# SAVE QUESTION ATTEMPT
# ============================================================

def save_attempt(
    question,
    user_answer,
    correct
):

    connection = get_database()

    connection.execute(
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
            concept,
            solution
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (

            datetime.now().isoformat(
                timespec="seconds"
            ),

            question.get(
                "source",
                "PRACTICE"
            ),

            question["subject"],

            question["topic"],

            question["type"],

            question["difficulty"],

            question["question"],

            str(
                user_answer
            ),

            json.dumps(
                question["answer"],
                ensure_ascii=False
            ),

            int(correct),

            question["marks"],

            question["concept"],

            question["solution"]

        )
    )

    connection.commit()

    connection.close()


# ============================================================
# RUN EXAM
# ============================================================

def run_exam(
    questions,
    source,
    exam_subject=None,
    exam_topic=None
):

    if not questions:

        print(
            "\nNo questions available."
        )

        return

    # ========================================================
    # FINAL SCOPE CHECK
    # ========================================================

    if exam_subject and exam_topic:

        for question in questions:

            question["subject"] = (
                exam_subject
            )

            question["topic"] = (
                exam_topic
            )

    total_questions = len(
        questions
    )

    total_marks = sum(

        float(
            q.get(
                "marks",
                1
            )
        )

        for q in questions

    )

    correct_count = 0

    score = 0

    user_answers = []

    print()
    print(
        "=" * 78
    )

    print(
        "GATE CSE EXAM STARTED"
    )

    print(
        "=" * 78
    )

    if exam_subject:

        print(
            f"Subject : {exam_subject}"
        )

    if exam_topic:

        print(
            f"Topic   : {exam_topic}"
        )

        print(
            "\n⚠ THIS EXAM IS ONLY ON THE SELECTED TOPIC."
        )

    print(
        f"Questions: {total_questions}"
    )

    print(
        f"Total marks: {total_marks:g}"
    )

    print(
        "=" * 78
    )

    input(
        "\nPress ENTER to begin..."
    )

    # ========================================================
    # QUESTIONS
    # ========================================================

    for number, question in enumerate(
        questions,
        start=1
    ):

        display_question(
            question,
            number,
            total_questions
        )

        while True:

            user_answer = input(
                "\nYour answer "
                "(or 'skip'): "
            ).strip()

            if user_answer.lower() == "skip":

                user_answer = ""

                break

            # ------------------------------------------------
            # MCQ
            # ------------------------------------------------

            if question["type"] == "MCQ":

                if user_answer.upper() not in {
                    "A",
                    "B",
                    "C",
                    "D"
                }:

                    print(
                        "Please enter A, B, C or D."
                    )

                    continue

            # ------------------------------------------------
            # MSQ
            # ------------------------------------------------

            elif question["type"] == "MSQ":

                cleaned = (
                    user_answer
                    .upper()
                    .replace(
                        ",",
                        ""
                    )
                    .replace(
                        " ",
                        ""
                    )
                )

                if not cleaned:

                    print(
                        "Example: AC"
                    )

                    continue

                if any(
                    char not in "ABCD"
                    for char in cleaned
                ):

                    print(
                        "Use A, B, C or D."
                    )

                    continue

            # ------------------------------------------------
            # NAT
            # ------------------------------------------------

            elif question["type"] == "NAT":

                try:

                    float(
                        user_answer
                    )

                except ValueError:

                    print(
                        "Enter a numerical answer."
                    )

                    continue

            break

        correct = check_answer(
            question,
            user_answer
        )

        save_attempt(
            question,
            user_answer,
            correct
        )

        user_answers.append(
            user_answer
        )

        if correct:

            correct_count += 1

            score += float(
                question.get(
                    "marks",
                    1
                )
            )

            print(
                "\n✓ Correct"
            )

        else:

            print(
                "\n✗ Incorrect"
            )

    # ========================================================
    # FINAL SCORE
    # ========================================================

    accuracy = (

        score
        /
        total_marks
        *
        100

        if total_marks > 0

        else 0

    )

    connection = get_database()

    connection.execute(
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

            datetime.now().isoformat(
                timespec="seconds"
            ),

            source,

            exam_subject or "Mixed",

            exam_topic or "Mixed",

            total_questions,

            correct_count,

            score,

            total_marks

        )
    )

    connection.commit()

    connection.close()

    # ========================================================
    # RESULT
    # ========================================================

    print()
    print(
        "=" * 78
    )

    print(
        "EXAM RESULT"
    )

    print(
        "=" * 78
    )

    print(
        f"Questions : {total_questions}"
    )

    print(
        f"Correct   : {correct_count}"
    )

    print(
        f"Wrong     : "
        f"{total_questions - correct_count}"
    )

    print(
        f"Score     : "
        f"{score:g}/{total_marks:g}"
    )

    print(
        f"Accuracy  : "
        f"{accuracy:.2f}%"
    )

    if accuracy >= TARGET_SCORE:

        print(
            "\n🔥 80+ TARGET ACHIEVED"
        )

    elif accuracy >= 60:

        print(
            "\n✓ Good. Continue improving."
        )

    else:

        print(
            "\n⚠ This topic needs revision."
        )

    # ========================================================
    # SOLUTIONS
    # ========================================================

    print()
    print(
        "=" * 78
    )

    print(
        "DETAILED SOLUTIONS"
    )

    print(
        "=" * 78
    )

    for index, question in enumerate(
        questions,
        start=1
    ):

        print()
        print(
            f"Q{index}. "
            f"{question['question']}"
        )

        print(
            f"\nYour answer: "
            f"{user_answers[index - 1] or 'Skipped'}"
        )

        print(
            f"Correct answer: "
            f"{question['answer']}"
        )

        print(
            f"\nConcept:"
        )

        print(
            question["concept"]
        )

        print(
            f"\nSolution:"
        )

        print(
            question["solution"]
        )

        if question.get(
            "trap"
        ):

            print(
                f"\nGATE Trap:"
            )

            print(
                question["trap"]
            )

        print(
            "-" * 78
        )


# ============================================================
# TOPIC-ONLY EXAM
# ============================================================

def topic_exam():

    print()
    print(
        "=" * 78
    )

    print(
        "TOPIC-WISE GATE EXAM"
    )

    print(
        "=" * 78
    )

    # --------------------------------------------------------
    # STEP 1: SUBJECT
    # --------------------------------------------------------

    subject = choose_subject()

    if not subject:

        return

    # --------------------------------------------------------
    # STEP 2: EXACTLY ONE TOPIC
    # --------------------------------------------------------

    topic = choose_topic(
        subject
    )

    if not topic:

        return

    # --------------------------------------------------------
    # STEP 3: QUESTIONS
    # --------------------------------------------------------

    value = input(
        "\nNumber of questions "
        "[20]: "
    ).strip()

    try:

        count = (
            int(value)
            if value
            else DEFAULT_TOPIC_QUESTIONS
        )

    except ValueError:

        count = DEFAULT_TOPIC_QUESTIONS

    count = max(
        5,
        min(
            count,
            MAX_QUESTIONS
        )
    )

    # --------------------------------------------------------
    # STEP 4: DIFFICULTY
    # --------------------------------------------------------

    print(
        "\nDifficulty:"
    )

    print(
        "1. GATE"
    )

    print(
        "2. HARD"
    )

    print(
        "3. MIXED"
    )

    difficulty_choice = input(
        "\nChoose difficulty [1]: "
    ).strip()

    difficulty_map = {

        "1": "GATE",

        "2": "HARD",

        "3": "MIXED"

    }

    difficulty = difficulty_map.get(
        difficulty_choice,
        "GATE"
    )

    # --------------------------------------------------------
    # CONFIRM SCOPE
    # --------------------------------------------------------

    print()
    print(
        "=" * 78
    )

    print(
        "EXAM CONFIGURATION"
    )

    print(
        "=" * 78
    )

    print(
        f"Subject     : {subject}"
    )

    print(
        f"ONE Topic   : {topic}"
    )

    print(
        f"Questions   : {count}"
    )

    print(
        f"Difficulty  : {difficulty}"
    )

    print(
        "\nIMPORTANT:"
    )

    print(
        "This exam will contain questions ONLY"
    )

    print(
        f"from {subject} → {topic}"
    )

    print(
        "No other topic will be intentionally included."
    )

    print(
        "=" * 78
    )

    confirm = input(
        "\nStart this exam? (y/n): "
    ).strip().lower()

    if confirm != "y":

        return

    # --------------------------------------------------------
    # GENERATE
    # --------------------------------------------------------

    print(
        "\n🧠 Generating topic-only questions..."
    )

    try:

        questions = generate_questions(

            subject=subject,

            topic=topic,

            count=count,

            difficulty=difficulty

        )

    except Exception as error:

        print(
            "\n❌ Question generation failed:"
        )

        print(
            error
        )

        return

    # --------------------------------------------------------
    # FINAL VALIDATION
    # --------------------------------------------------------

    if len(
        questions
    ) < count:

        print(
            f"\n⚠ Ollama generated "
            f"{len(questions)} valid questions "
            f"instead of {count}."
        )

    for question in questions:

        # Force exam scope
        question["subject"] = subject

        question["topic"] = topic

    print(
        f"\n✓ {len(questions)} questions generated."
    )

    print(
        f"✓ Scope locked to:"
        f" {subject} → {topic}"
    )

    # --------------------------------------------------------
    # RUN
    # --------------------------------------------------------

    run_exam(

        questions,

        "TOPIC_EXAM",

        exam_subject=subject,

        exam_topic=topic

    )


# ============================================================
# DAILY ADAPTIVE PRACTICE
# ============================================================

def get_weak_topics(
    limit=10
):

    connection = get_database()

    rows = connection.execute(
        """
        SELECT
            subject,
            topic,
            COUNT(*) AS attempts,
            SUM(correct) AS correct
        FROM attempts
        GROUP BY subject, topic
        """
    ).fetchall()

    connection.close()

    results = []

    for row in rows:

        attempts = row[
            "attempts"
        ]

        correct = row[
            "correct"
        ] or 0

        accuracy = (

            correct
            /
            attempts
            *
            100

            if attempts
            else 0

        )

        results.append({

            "subject":
                row["subject"],

            "topic":
                row["topic"],

            "attempts":
                attempts,

            "correct":
                correct,

            "accuracy":
                accuracy

        })

    results.sort(
        key=lambda item: (
            item["accuracy"],
            -item["attempts"]
        )
    )

    return results[:limit]


def get_adaptive_topic():

    weak = get_weak_topics(
        10
    )

    if weak:

        top_weak = weak[
            :min(
                5,
                len(weak)
            )
        ]

        selected = random.choice(
            top_weak
        )

        return (
            selected["subject"],
            selected["topic"]
        )

    subject = random.choice(
        list(
            SUBJECTS.keys()
        )
    )

    topic = random.choice(
        SUBJECTS[subject]
    )

    return (
        subject,
        topic
    )


def daily_practice():

    print()
    print(
        "=" * 78
    )

    print(
        "DAILY 20-QUESTION ADAPTIVE PRACTICE"
    )

    print(
        "=" * 78
    )

    questions = []

    for group in range(4):

        subject, topic = (
            get_adaptive_topic()
        )

        print(
            f"\nGenerating group "
            f"{group + 1}/4:"
        )

        print(
            f"{subject} → {topic}"
        )

        try:

            generated = generate_questions(

                subject,

                topic,

                5,

                "GATE"

            )

            questions.extend(
                generated
            )

        except Exception as error:

            print(
                f"⚠ Failed: {error}"
            )

    if not questions:

        print(
            "\n❌ Could not generate questions."
        )

        return

    random.shuffle(
        questions
    )

    questions = questions[
        :DEFAULT_DAILY_QUESTIONS
    ]

    run_exam(
        questions,
        "DAILY_PRACTICE"
    )


# ============================================================
# FULL MIXED MOCK
# ============================================================

def full_mock():

    print()
    print(
        "=" * 78
    )

    print(
        "FULL GATE CSE MOCK TEST"
    )

    print(
        "=" * 78
    )

    questions = []

    subjects = list(
        SUBJECTS.keys()
    )

    selected_subjects = random.sample(
        subjects,
        min(
            8,
            len(subjects)
        )
    )

    for subject in selected_subjects:

        topic = random.choice(
            SUBJECTS[subject]
        )

        print(
            f"\nGenerating:"
            f" {subject} → {topic}"
        )

        try:

            generated = generate_questions(

                subject,

                topic,

                4,

                "GATE"

            )

            questions.extend(
                generated
            )

        except Exception as error:

            print(
                f"⚠ Failed: {error}"
            )

    if not questions:

        print(
            "\n❌ Mock generation failed."
        )

        return

    random.shuffle(
        questions
    )

    questions = questions[
        :DEFAULT_MOCK_QUESTIONS
    ]

    for index, question in enumerate(
        questions,
        start=1
    ):

        question["id"] = index

    print(
        f"\n✓ Generated "
        f"{len(questions)} questions."
    )

    run_exam(
        questions,
        "FULL_MOCK"
    )


# ============================================================
# PRACTICE WEAKEST TOPIC
# ============================================================

def practice_weakest():

    weak = get_weak_topics(
        1
    )

    if not weak:

        print(
            "\nNo performance data available."
        )

        print(
            "Take a topic exam first."
        )

        return

    weakest = weak[0]

    subject = weakest[
        "subject"
    ]

    topic = weakest[
        "topic"
    ]

    print()
    print(
        "=" * 78
    )

    print(
        "WEAKEST TOPIC"
    )

    print(
        "=" * 78
    )

    print(
        f"Subject : {subject}"
    )

    print(
        f"Topic   : {topic}"
    )

    print(
        f"Accuracy: "
        f"{weakest['accuracy']:.2f}%"
    )

    print(
        "\nGenerating another exam ONLY on this topic..."
    )

    try:

        questions = generate_questions(

            subject,

            topic,

            DEFAULT_TOPIC_QUESTIONS,

            "HARD"

        )

        run_exam(

            questions,

            "WEAKEST_TOPIC",

            subject,

            topic

        )

    except Exception as error:

        print(
            error
        )


# ============================================================
# SHOW WEAK TOPICS
# ============================================================

def show_weak_topics():

    print()
    print(
        "=" * 78
    )

    print(
        "WEAK TOPICS"
    )

    print(
        "=" * 78
    )

    weak = get_weak_topics(
        30
    )

    if not weak:

        print(
            "\nNo data available."
        )

        return

    for index, item in enumerate(
        weak,
        start=1
    ):

        print(

            f"{index:2}. "
            f"{item['subject']} → "
            f"{item['topic']} | "
            f"{item['accuracy']:.1f}% | "
            f"{item['correct']}/"
            f"{item['attempts']}"

        )


# ============================================================
# REAL PYQ LOADER
# ============================================================

def load_real_pyqs():

    all_questions = []

    if not PYQ_DIR.exists():

        return all_questions

    for file in PYQ_DIR.iterdir():

        if file.suffix.lower() != ".json":

            continue

        try:

            data = json.loads(
                file.read_text(
                    encoding="utf-8"
                )
            )

            if isinstance(
                data,
                dict
            ):

                data = data.get(
                    "questions",
                    []
                )

            if not isinstance(
                data,
                list
            ):

                continue

            for question in data:

                if not isinstance(
                    question,
                    dict
                ):

                    continue

                question["source"] = (
                    "REAL_PYQ"
                )

                all_questions.append(
                    question
                )

        except Exception as error:

            print(
                f"Could not read "
                f"{file.name}: "
                f"{error}"
            )

    return all_questions


# ============================================================
# REAL PYQ EXAM
# ============================================================

def real_pyq_exam():

    print()
    print(
        "=" * 78
    )

    print(
        "REAL GATE PYQ EXAM"
    )

    print(
        "=" * 78
    )

    questions = load_real_pyqs()

    if not questions:

        print(
            "\nNo real PYQs found."
        )

        print(
            "\nPut your legally obtained PYQ JSON files in:"
        )

        print(
            PYQ_DIR
        )

        return

    print(
        f"\nLoaded {len(questions)} PYQs."
    )

    subject_filter = input(
        "\nSubject filter "
        "(blank = all): "
    ).strip().lower()

    topic_filter = input(
        "Topic filter "
        "(blank = all): "
    ).strip().lower()

    filtered = []

    for question in questions:

        subject = str(
            question.get(
                "subject",
                ""
            )
        ).lower()

        topic = str(
            question.get(
                "topic",
                ""
            )
        ).lower()

        if (
            subject_filter
            and
            subject_filter not in subject
        ):

            continue

        if (
            topic_filter
            and
            topic_filter not in topic
        ):

            continue

        filtered.append(
            question
        )

    if not filtered:

        print(
            "\nNo matching PYQs."
        )

        return

    try:

        count = int(
            input(
                f"\nNumber of questions "
                f"[max {len(filtered)}]: "
            )
        )

    except ValueError:

        count = min(
            20,
            len(filtered)
        )

    selected = random.sample(

        filtered,

        min(
            count,
            len(filtered)
        )

    )

    normalized = []

    for index, question in enumerate(
        selected,
        start=1
    ):

        q = dict(
            question
        )

        q["id"] = index

        q.setdefault(
            "type",
            "MCQ"
        )

        q.setdefault(
            "difficulty",
            "Official PYQ"
        )

        q.setdefault(
            "marks",
            1
        )

        q.setdefault(
            "options",
            {}
        )

        q.setdefault(
            "solution",
            "No solution provided."
        )

        q.setdefault(
            "concept",
            q.get(
                "topic",
                ""
            )
        )

        q.setdefault(
            "trap",
            ""
        )

        q.setdefault(
            "subject",
            "Unknown"
        )

        q.setdefault(
            "topic",
            "Unknown"
        )

        normalized.append(
            q
        )

    run_exam(
        normalized,
        "REAL_PYQ"
    )


# ============================================================
# STUDY PLAN
# ============================================================

def create_study_plan():

    print()
    print(
        "=" * 78
    )

    print(
        "PERSONALIZED GATE STUDY PLAN"
    )

    print(
        "=" * 78
    )

    try:

        days = int(
            input(
                "\nDays remaining [30]: "
            )
            or
            "30"
        )

    except ValueError:

        days = 30

    try:

        hours = float(
            input(
                "Study hours/day [4]: "
            )
            or
            "4"
        )

    except ValueError:

        hours = 4

    weak_topics = get_weak_topics(
        10
    )

    system_prompt = """

You are an expert GATE CSE mentor.

Create a personalized preparation plan
for a student targeting 80+ marks.

Prioritize weak topics.

Include:

- concept study
- GATE PYQs
- topic tests
- revision
- mock tests
- error analysis
- formula revision
- spaced repetition

Do not guarantee a GATE score.

Return ONLY JSON:

{
    "goal": "...",
    "strategy": [],
    "weekly_plan": [],
    "milestones": [],
    "rules": []
}
"""

    user_prompt = f"""

Days remaining:
{days}

Study hours per day:
{hours}

Weak topics:
{json.dumps(
    weak_topics,
    indent=2
)}

GATE subjects:
{json.dumps(
    list(
        SUBJECTS.keys()
    ),
    indent=2
)}

Create the study plan.
"""

    try:

        plan = ask_json(
            system_prompt,
            user_prompt
        )

        output = json.dumps(
            plan,
            indent=2,
            ensure_ascii=False
        )

        print(
            "\n" + output
        )

        connection = get_database()

        connection.execute(
            """
            INSERT INTO study_plans (
                timestamp,
                plan
            )
            VALUES (?, ?)
            """,
            (
                datetime.now().isoformat(
                    timespec="seconds"
                ),
                output
            )
        )

        connection.commit()

        connection.close()

        path = (
            EXPORT_DIR
            /
            "latest_study_plan.json"
        )

        path.write_text(
            output,
            encoding="utf-8"
        )

        print(
            f"\n✓ Study plan saved:"
            f"\n{path}"
        )

    except Exception as error:

        print(
            "\n❌ Study plan generation failed:"
        )

        print(
            error
        )


# ============================================================
# GATE MENTOR
# ============================================================

def gate_mentor():

    print()
    print(
        "=" * 78
    )

    print(
        "GATE AI MENTOR"
    )

    print(
        "=" * 78
    )

    print(
        "\nAsk any GATE CSE question."
    )

    print(
        "Type 'exit' to return."
    )

    weak = get_weak_topics(
        10
    )

    system_prompt = f"""

You are an expert GATE CSE faculty and mentor.

Student target:
80+ marks.

Explain concepts from a GATE examination
perspective.

When useful, provide:

1. Simple explanation
2. Technical explanation
3. Example
4. GATE shortcut
5. Common trap
6. Practice question

Current weak topics:

{json.dumps(
    weak,
    indent=2
)}

IMPORTANT:

Do not call AI-generated questions official GATE PYQs.

Only call a question a real PYQ when it comes
from the student's real PYQ database.
"""

    while True:

        question = input(
            "\nYou: "
        ).strip()

        if question.lower() in {
            "exit",
            "quit"
        }:

            break

        if not question:

            continue

        try:

            answer = ask_ollama(

                system_prompt,

                question,

                0.25

            )

            print(
                "\nGATE Mentor:"
            )

            print(
                answer
            )

        except Exception as error:

            print(
                "\nError:"
            )

            print(
                error
            )


# ============================================================
# PROGRESS DASHBOARD
# ============================================================

def dashboard():

    print()
    print(
        "=" * 78
    )

    print(
        "GATE CSE PROGRESS DASHBOARD"
    )

    print(
        "=" * 78
    )

    connection = get_database()

    overall = connection.execute(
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
            COUNT(*) AS count
        FROM sessions
        """
    ).fetchone()

    connection.close()

    total = overall[
        "total"
    ] or 0

    correct = overall[
        "correct"
    ] or 0

    accuracy = (

        correct
        /
        total
        *
        100

        if total
        else 0

    )

    print(
        f"\nQuestions attempted : {total}"
    )

    print(
        f"Correct             : {correct}"
    )

    print(
        f"Overall accuracy    : "
        f"{accuracy:.2f}%"
    )

    print(
        f"Exams completed     : "
        f"{sessions['count'] or 0}"
    )

    print(
        f"Target              : "
        f"{TARGET_SCORE}+"
    )

    print(
        "\nWeakest topics:"
    )

    weak = get_weak_topics(
        10
    )

    if not weak:

        print(
            "No topic data yet."
        )

    else:

        for item in weak:

            print(

                f"• "
                f"{item['subject']} → "
                f"{item['topic']} : "
                f"{item['accuracy']:.1f}%"

            )


# ============================================================
# EXPORT PROGRESS
# ============================================================

def export_progress():

    connection = get_database()

    rows = connection.execute(
        """
        SELECT *
        FROM attempts
        ORDER BY id
        """
    ).fetchall()

    connection.close()

    data = [
        dict(row)
        for row in rows
    ]

    path = (
        EXPORT_DIR
        /
        "gate_progress.json"
    )

    path.write_text(

        json.dumps(
            data,
            indent=2,
            ensure_ascii=False
        ),

        encoding="utf-8"

    )

    print(
        f"\n✓ Progress exported:"
        f"\n{path}"
    )


# ============================================================
# MAIN MENU
# ============================================================

def print_main_menu():

    print()
    print(
        "=" * 78
    )

    print(
        "GATE CSE AI AGENT"
    )

    print(
        "=" * 78
    )

    print(
        f"Model  : {MODEL}"
    )

    print(
        f"Target : {TARGET_SCORE}+ / 100"
    )

    print(
        "Mode   : Local Ollama"
    )

    print(
        "=" * 78
    )

    print(
        "\n1. Daily 20-question practice"
    )

    print(
        "2. Subject → ONE topic exam"
    )

    print(
        "3. Full GATE CSE mock test"
    )

    print(
        "4. Practice weakest topic"
    )

    print(
        "5. Show weak topics"
    )

    print(
        "6. Practice REAL GATE PYQs"
    )

    print(
        "7. Create personalized study plan"
    )

    print(
        "8. Ask GATE AI mentor"
    )

    print(
        "9. Progress dashboard"
    )

    print(
        "10. Export progress"
    )

    print(
        "11. Exit"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print(
        "=" * 78
    )

    print(
        "             GATE CSE AI AGENT"
    )

    print(
        "=" * 78
    )

    print(
        f"Model: {MODEL}"
    )

    print(
        "Local AI powered by Ollama"
    )

    print(
        "Target: 80+ / 100"
    )

    print(
        "=" * 78
    )

    # --------------------------------------------------------
    # OLLAMA
    # --------------------------------------------------------

    if not check_ollama():

        return

    # --------------------------------------------------------
    # DATABASE
    # --------------------------------------------------------

    connection = get_database()

    connection.close()

    # --------------------------------------------------------
    # MENU LOOP
    # --------------------------------------------------------

    while True:

        print_main_menu()

        choice = input(
            "\nChoose option: "
        ).strip()

        try:

            if choice == "1":

                daily_practice()

            elif choice == "2":

                topic_exam()

            elif choice == "3":

                full_mock()

            elif choice == "4":

                practice_weakest()

            elif choice == "5":

                show_weak_topics()

            elif choice == "6":

                real_pyq_exam()

            elif choice == "7":

                create_study_plan()

            elif choice == "8":

                gate_mentor()

            elif choice == "9":

                dashboard()

            elif choice == "10":

                export_progress()

            elif choice == "11":

                print(
                    "\nGood luck with GATE CSE!"
                )

                print(
                    "Keep practicing consistently."
                )

                break

            else:

                print(
                    "\n❌ Invalid option."
                )

        except KeyboardInterrupt:

            print(
                "\n\nReturning to menu..."
            )

        except Exception as error:

            print(
                "\n❌ Unexpected error:"
            )

            print(
                error
            )

        if choice != "11":

            input(
                "\nPress ENTER to continue..."
            )


# ============================================================
# PROGRAM ENTRY
# ============================================================

if __name__ == "__main__":

    main()
