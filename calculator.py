import ast
import operator
import ollama

MODEL = "qwen3:4b"

# Safe mathematical operations
OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

def calculate(expression):
    def solve(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](solve(node.left), solve(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
            return OPS[type(node.op)](solve(node.operand))
        raise ValueError("Unsupported mathematical expression")

    tree = ast.parse(expression, mode="eval")
    return solve(tree.body)

def main():
    print("=== Ollama AI Calculator ===")
    print("Examples: 25 * 4, 100 / 5, 2 ** 8")
    print("Type 'exit' to quit.\n")

    while True:
        question = input("Calculate: ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if not question:
            continue

        try:
            response = ollama.chat(
                model=MODEL,
                messages=[{
                    "role": "system",
                    "content": (
                        "Convert the user's math question into one "
                        "valid Python arithmetic expression. "
                        "Use only numbers and +, -, *, /, **, %. "
                        "Return only the expression, without explanation."
                    )
                }, {"role": "user", "content": question}],
                options={"temperature": 0}
            )

            expression = response["message"]["content"].strip()
            expression = expression.replace("```python", "").replace("```", "").strip()

            result = calculate(expression)
            print(f"Expression: {expression}")
            print(f"Answer: {result}\n")

        except Exception as error:
            print(f"Could not calculate: {error}\n")

if __name__ == "__main__":
    main()
