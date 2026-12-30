import re
from ollama import chat


# --------------------------------------------------
# Ollama helper function
# --------------------------------------------------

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


# --------------------------------------------------
# Experiment 1
# --------------------------------------------------

def run_experiment_1():

    prompt = (
        "Please list three major benefits of daily physical exercise.\n\n"
        "Format your output strictly as follows:\n"
        "1. First, provide a bulleted list highlighting key benefits.\n"
        "2. Next, construct a Markdown table with exactly two columns: "
        "'Benefit' and 'Description'.\n"
    )

    print("--- Sending Prompt ---")
    print(prompt)

    # Send prompt to Ollama
    output = ask_ollama(prompt)

    print("\n--- Model Raw Output ---")
    print(output)

    print("\n--- Verification Step ---")

    # Verify presence of bullet points
    has_bullets = bool(
        re.search(r"^\s*[-*]\s+", output, re.MULTILINE)
    )

    # Verify Markdown table header
    has_table = bool(
        re.search(
            r"\|\s*Benefit\s*\|\s*Description\s*\|",
            output,
            re.IGNORECASE
        )
    )

    print(
        f"Bullet List Present: "
        f"{'PASSED' if has_bullets else 'FAILED'}"
    )

    print(
        f"Markdown Table Header Present: "
        f"{'PASSED' if has_table else 'FAILED'}"
    )


# --------------------------------------------------
# Run experiment
# --------------------------------------------------

if __name__ == "__main__":
    run_experiment_1()
