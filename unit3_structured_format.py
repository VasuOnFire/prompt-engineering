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
Please list exactly three major benefits of daily physical exercise.

Format your output strictly as follows:

• First benefit
• Second benefit
• Third benefit

Then create a Markdown table with exactly two columns:

| Benefit | Description |

Requirements:
- You MUST provide exactly 3 dot points.
- Every benefit MUST start with the "•" symbol.
- Do NOT use numbers.
- Do NOT use "-" or "*" as bullet symbols.
- After the 3 dot points, provide the Markdown table.
- The table must contain exactly two columns: Benefit and Description.
"""

    print("=" * 60)
    print("SENDING PROMPT")
    print("=" * 60)

    print(prompt)

    # Send prompt to Ollama
    output = ask_ollama(prompt)

    print("\n" + "=" * 60)
    print("MODEL RAW OUTPUT")
    print("=" * 60)

    print(output)

    print("\n" + "=" * 60)
    print("VERIFICATION")
    print("=" * 60)

    # Check for dot points
    dot_points = re.findall(
        r"^\s*•\s+.+$",
        output,
        re.MULTILINE
    )

    dot_point_count = len(dot_points)

    if dot_point_count == 3:
        print("Dot Points: PASSED")
        print(f"Found exactly {dot_point_count} dot points.")
    else:
        print("Dot Points: FAILED")
        print(f"Expected: 3")
        print(f"Found: {dot_point_count}")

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
