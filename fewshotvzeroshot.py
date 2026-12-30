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

    return response["message"]["content"].strip()


# ============================================================
# ZERO-SHOT PROMPT
# ============================================================

zero_shot_prompt = """
Classify the sentiment of the following review as
Positive, Negative, or Neutral.

Respond with ONLY ONE label:
Positive
Negative
Neutral

Review:
"The battery life is decent but the screen scratches way too easily."
"""


# ============================================================
# FEW-SHOT PROMPT
# ============================================================

few_shot_prompt = """
Classify the sentiment of each review as Positive, Negative, or Neutral.

Respond with ONLY the label.
Do not provide explanations.

Example 1:
Review: "This blender is amazing, it crushes ice in seconds."
Sentiment: Positive

Example 2:
Review: "Arrived broken and customer service never replied."
Sentiment: Negative

Example 3:
Review: "It's an okay umbrella, does the job, nothing special."
Sentiment: Neutral

Now classify this review:

Review: "The battery life is decent but the screen scratches way too easily."
Sentiment:
"""


# ============================================================
# ZERO-SHOT
# ============================================================

print("=" * 60)
print("ZERO-SHOT")
print("=" * 60)

print(f"PROMPT:\n{zero_shot_prompt}\n")

zero_shot_output = ask_ollama(zero_shot_prompt)

print(f"OUTPUT: {zero_shot_output}")


# ============================================================
# FEW-SHOT
# ============================================================

print("\n" + "=" * 60)
print("FEW-SHOT")
print("=" * 60)

print(f"PROMPT:\n{few_shot_prompt}\n")

few_shot_output = ask_ollama(few_shot_prompt)

print(f"OUTPUT: {few_shot_output}")


# ============================================================
# CONSISTENCY CHECK
# ============================================================

print("\n" + "=" * 60)
print("CONSISTENCY CHECK (3 RUNS EACH)")
print("=" * 60)

zero_shot_runs = [
    ask_ollama(zero_shot_prompt)
    for _ in range(3)
]

few_shot_runs = [
    ask_ollama(few_shot_prompt)
    for _ in range(3)
]

print("\nZero-shot runs:")
for i, result in enumerate(zero_shot_runs, 1):
    print(f"{i}. {result}")

print("\nFew-shot runs:")
for i, result in enumerate(few_shot_runs, 1):
    print(f"{i}. {result}")


# ============================================================
# COMPARISON NOTES
# ============================================================

print("\n" + "=" * 60)
print("COMPARISON NOTES")
print("=" * 60)

print("""
- Zero-shot classification is performed without examples.
- Few-shot classification provides example input-output pairs.
- Few-shot prompting helps the model follow the required
  label vocabulary and output format.
- Repeating the prompts three times allows us to observe
  consistency across multiple model responses.
- The review contains both positive and negative aspects,
  so the model must determine the dominant sentiment.
""")
