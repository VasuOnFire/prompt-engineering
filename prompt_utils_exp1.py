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


def run_experiment_1():

    prompt = """
List exactly three major benefits of daily physical exercise.

Requirements:
1. The answer MUST contain exactly 3 dot points.
2. Each point MUST start with the "•" symbol.
3. After the 3 dot points, create a Markdown table.
4. The table MUST contain exactly two columns:
   Benefit | Description
5. Do not use numbered lists.
6. Do not use "-" or "*" as bullet symbols.
"""

    print("=" * 60)
    print("SENDING PROMPT")
    print("=" * 60)
    print(prompt)

    output = ask_ollama(prompt)

    print("\n" + "=" * 60)
    print("MODEL OUTPUT")
    print("=" * 60)
    print(output)

    print("\n" + "=" * 60)
    print("VERIFICATION")
    print("=" * 60)

    # Find lines beginning with the dot symbol •
    bullet_points = re.findall(
        r"^\s*•\s+",
        output,
        re.MULTILINE
    )

    bullet_count = len(bullet_points)

    if bullet_count == 3:
        print("Dot Points: PASSED")
        print(f"Found exactly {bullet_count} dot points.")
    else:
        print("Dot Points: FAILED")
        print(f"Expected: 3")
        print(f"Found: {bullet_count}")

    # Check Markdown table header
    has_table = bool(
        re.search(
            r"\|\s*Benefit\s*\|\s*Description\s*\|",
            output,
            re.IGNORECASE
        )
    )

    if has_table:
        print("Markdown Table: PASSED")
    else:
        print("Markdown Table: FAILED")


if __name__ == "__main__":
    run_experiment_1()
