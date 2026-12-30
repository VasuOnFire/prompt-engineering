import json
import yaml
import re
from ollama import chat


def ask_ollama(prompt):
    response = chat(
        model="qwen3:4b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"]


dataset = """
Dataset: Three Computer Science Textbooks
1. Title: Structure and Interpretation of Computer Programs, Author: Harold Abelson, Year: 1996
2. Title: Introduction to Algorithms, Author: Thomas H. Cormen, Year: 2009
3. Title: Clean Code, Author: Robert C. Martin, Year: 2008
"""


def generate_and_validate_json():

    prompt = f"""
{dataset}

Convert this dataset into a JSON object containing a key "books"
(list of objects with fields "title", "author", "publication_year").

Return ONLY raw JSON without markdown formatting.
"""

    print("=" * 60)
    print("JSON GENERATION")
    print("=" * 60)

    print("\nPROMPT:\n")
    print(prompt)

    raw_text = ask_ollama(prompt).strip()

    # Remove ```json ... ``` if Ollama adds Markdown formatting
    clean_text = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        raw_text,
        flags=re.IGNORECASE
    ).strip()

    print("\nRAW OUTPUT:\n")
    print(raw_text)

    print("\n--- JSON Validation ---")

    try:
        parsed_json = json.loads(clean_text)

        print("JSON Status: VALID Syntax")
        print(json.dumps(parsed_json, indent=2))

    except json.JSONDecodeError as e:
        print(f"JSON Status: INVALID ({e})")


def generate_and_validate_yaml():

    prompt = f"""
{dataset}

Convert this dataset into valid YAML with fields:
'title', 'author', 'publication_year'.

Return ONLY raw YAML.
"""

    print("\n" + "=" * 60)
    print("YAML GENERATION")
    print("=" * 60)

    print("\nPROMPT:\n")
    print(prompt)

    raw_text = ask_ollama(prompt).strip()

    # Remove ```yaml ... ``` if Ollama adds Markdown formatting
    clean_text = re.sub(
        r"^```(?:yaml|yml)?\s*|\s*```$",
        "",
        raw_text,
        flags=re.IGNORECASE
    ).strip()

    print("\nRAW OUTPUT:\n")
    print(raw_text)

    print("\n--- YAML Validation ---")

    try:
        parsed_yaml = yaml.safe_load(clean_text)

        print("YAML Status: VALID Syntax")
        print(
            yaml.dump(
                parsed_yaml,
                default_flow_style=False,
                sort_keys=False
            )
        )

    except yaml.YAMLError as e:
        print(f"YAML Status: INVALID ({e})")


if __name__ == "__main__":
    generate_and_validate_json()
    generate_and_validate_yaml()
