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


user_question = "How should I start investing with $1,000?"


# ============================================================
# ROLE-BASED PROMPT ONLY
# ============================================================

role_prompt = f"""
You are a financial advisor with 15 years of experience helping
first-time investors. Speak in a professional, reassuring, and clear tone.

Client question: {user_question}
"""


# ============================================================
# ROLE-BASED + NEGATIVE PROMPT
# ============================================================

role_negative_prompt = f"""
You are a financial advisor with 15 years of experience helping
first-time investors. Speak in a professional, reassuring, and clear tone.

Do not mention any specific brand names, company names, or app names.

Do not name:
- Brokerages
- Banks
- Investment platforms
- Financial apps
- Specific companies

Refer to account types and investment options only in generic terms.

Client question: {user_question}
"""


# ============================================================
# ROLE-BASED PROMPT ONLY
# ============================================================

print("=" * 60)
print("ROLE-BASED PROMPT ONLY")
print("=" * 60)

print(f"PROMPT:\n{role_prompt}\n")

role_output = ask_ollama(role_prompt)

print(f"OUTPUT:\n{role_output}")


# ============================================================
# ROLE-BASED + NEGATIVE PROMPT
# ============================================================

print("\n" + "=" * 60)
print("ROLE-BASED + NEGATIVE PROMPT")
print("=" * 60)

print(f"PROMPT:\n{role_negative_prompt}\n")

role_negative_output = ask_ollama(role_negative_prompt)

print(f"OUTPUT:\n{role_negative_output}")


# ============================================================
# EVALUATION NOTES
# ============================================================

print("\n" + "=" * 60)
print("EVALUATION NOTES")
print("=" * 60)

print("""
- The role instruction shapes the tone and structure of the response.

- The model may still mention well-known brokerages, banks,
  investment platforms, or financial apps.

- The negative constraint instructs the model not to mention
  specific brands or companies.

- The response should instead use generic descriptions such as:
  "a low-cost index fund"
  "a diversified investment fund"
  "a retirement account"
  "a brokerage account"

- Check the negative-prompt output carefully.

- If a specific company, brokerage, bank, or app is mentioned,
  consider it a negative-prompt failure case.
""")
