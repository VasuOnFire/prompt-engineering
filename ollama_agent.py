import ollama
import json


# ============================================================
# 1. CALCULATOR TOOL
# ============================================================

def calculator(expression):
    """
    Simple calculator tool.
    """

    try:
        result = eval(
            expression,
            {"__builtins__": {}},
            {}
        )

        return str(result)

    except Exception as e:
        return f"Error: {e}"


# ============================================================
# 2. REGISTER TOOL
# ============================================================

tools = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Calculate a mathematical expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Mathematical expression such as 25*4+10"
                    }
                },
                "required": ["expression"]
            }
        }
    }
]


# ============================================================
# 3. SYSTEM PROMPT
# ============================================================

system_prompt = """
You are a helpful AI agent.

You have access to a calculator tool.

Use the calculator tool whenever the user asks
you to perform mathematical calculations.

For normal questions, answer directly.

Always provide a clear final answer.
"""


# ============================================================
# 4. CHAT HISTORY
# ============================================================

messages = [
    {
        "role": "system",
        "content": system_prompt
    }
]


# ============================================================
# 5. RUN AGENT
# ============================================================

def run_agent(question):

    messages.append({
        "role": "user",
        "content": question
    })


    # First call to Ollama
    response = ollama.chat(
        model="llama3.2",
        messages=messages,
        tools=tools
    )


    # Add assistant response
    messages.append(response["message"])


    # ========================================================
    # 6. CHECK WHETHER TOOL IS REQUIRED
    # ========================================================

    if response["message"].get("tool_calls"):

        for tool_call in response["message"]["tool_calls"]:

            function_name = tool_call["function"]["name"]

            arguments = tool_call["function"]["arguments"]


            # Execute calculator
            if function_name == "calculator":

                expression = arguments["expression"]

                result = calculator(expression)


                print("\nTool Used: Calculator")
                print("Expression:", expression)
                print("Result:", result)


                # Send tool result back to Ollama
                messages.append({
                    "role": "tool",
                    "name": "calculator",
                    "content": result
                })


        # ====================================================
        # 7. FINAL ANSWER
        # ====================================================

        final_response = ollama.chat(
            model="llama3.2",
            messages=messages,
            tools=tools
        )


        messages.append(
            final_response["message"]
        )


        return final_response["message"]["content"]


    # No tool required
    return response["message"]["content"]


# ============================================================
# 8. MAIN PROGRAM
# ============================================================

print("========================================")
print("       OLLAMA SIMPLE LLM AGENT")
print("========================================")

print("Model: llama3.2")
print("Tool : Calculator")

print("\nType 'exit' to stop.")


while True:

    question = input("\nYou: ").strip()


    if question.lower() == "exit":
        print("Agent stopped.")
        break


    if not question:
        continue


    try:

        answer = run_agent(question)

        print("\nAgent:", answer)

    except Exception as e:

        print("\nError:", e)
