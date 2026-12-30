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
# Step 1: Deliberately vague / contradictory prompt
# --------------------------------------------------

bad_prompt = """
Write a short long detailed summary about the thing
in a formal casual tone.
"""


print("=" * 60)
print("STEP 1: VAGUE / CONTRADICTORY PROMPT")
print("=" * 60)

print(f"\nPROMPT:\n{bad_prompt}")

bad_output = ask_ollama(bad_prompt)

print(f"\nOUTPUT:\n{bad_output}")


# --------------------------------------------------
# Step 2: Analyze the failure
# --------------------------------------------------

print("\n" + "=" * 60)
print("STEP 2: FAILURE MODE ANALYSIS")
print("=" * 60)

print("""
Diagnosed issues in the prompt:

1. AMBIGUITY:
   "the thing" has no clear subject.
   The model does not know what it should summarize.

2. CONTRADICTION:
   "short long detailed" contains conflicting
   length requirements.

   "formal casual" also contains conflicting
   style requirements.

3. MISSING CONTEXT:
   No audience, purpose, or output format is specified.

These problems can cause the model to produce
an unclear or generic response.
""")


# --------------------------------------------------
# Step 3: Refined prompt
# --------------------------------------------------

refined_prompt = """
Write a summary of the causes of World War I.

Requirements:
- Length: approximately 150 words.
- Tone: formal and objective, suitable for a history textbook.
- Audience: high school students with no prior background on the topic.
- Format: a single paragraph, no bullet points.

The summary should explain the major causes clearly,
including militarism, alliances, imperialism,
nationalism, and the assassination of Archduke Franz Ferdinand.

Example of the desired style:

"The Industrial Revolution began in Britain in the late
18th century, driven by innovations in manufacturing and
steam power. It transformed economies from agrarian to
industrial, reshaping labor, urbanization, and global trade
patterns over the following century."
"""


print("\n" + "=" * 60)
print("STEP 3: REFINED PROMPT")
print("=" * 60)

print(f"\nPROMPT:\n{refined_prompt}")

refined_output = ask_ollama(refined_prompt)

print(f"\nOUTPUT:\n{refined_output}")


# --------------------------------------------------
# Step 4: Before / After comparison
# --------------------------------------------------

print("\n" + "=" * 60)
print("STEP 4: BEFORE VS AFTER COMPARISON")
print("=" * 60)

print(f"""
BEFORE (vague / contradictory):

{bad_output}


AFTER (clarified with explicit constraints):

{refined_output}


IMPROVEMENT:

The refined prompt resolves ambiguity by defining
the subject, removes contradictory instructions,
and adds context such as audience, tone, length,
format, and required content.

This demonstrates how prompt refinement can produce
a clearer and more useful AI response.
""")
