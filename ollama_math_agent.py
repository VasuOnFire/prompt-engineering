import ollama
import sympy as sp
import json
import re


# ============================================================
# OLLAMA MODEL
# ============================================================

MODEL = "llama3.2"


# ============================================================
# SYMBOLS
# ============================================================

x, y, z, t = sp.symbols("x y z t")
a, b, c = sp.symbols("a b c")


# ============================================================
# SAFE SYMPY PARSER
# ============================================================

def parse_math(expr):

    expr = expr.replace("^", "**")
    expr = expr.replace("×", "*")
    expr = expr.replace("÷", "/")

    return sp.sympify(
        expr,
        locals={
            "x": x,
            "y": y,
            "z": z,
            "t": t,
            "pi": sp.pi,
            "e": sp.E,
            "sin": sp.sin,
            "cos": sp.cos,
            "tan": sp.tan,
            "exp": sp.exp,
            "log": sp.log,
            "sqrt": sp.sqrt,
        }
    )


# ============================================================
# 1. EQUATION SOLVER
# ============================================================

def solve_equation(equation):

    equation = equation.replace("^", "**")

    if "=" in equation:

        left, right = equation.split("=", 1)

        expr = parse_math(left) - parse_math(right)

    else:

        expr = parse_math(equation)

    variables = list(
        expr.free_symbols
    )

    if not variables:

        return str(sp.simplify(expr))

    solutions = sp.solve(
        expr,
        variables[0]
    )

    return str(solutions)


# ============================================================
# 2. DIFFERENTIATION
# ============================================================

def differentiate(expression, variable="x"):

    expr = parse_math(expression)

    var = sp.Symbol(variable)

    return str(
        sp.diff(expr, var)
    )


# ============================================================
# 3. LIMIT
# ============================================================

def calculate_limit(
    expression,
    variable="x",
    point=0
):

    expr = parse_math(expression)

    var = sp.Symbol(variable)

    return str(
        sp.limit(
            expr,
            var,
            point
        )
    )


# ============================================================
# 4. INTEGRATION
# ============================================================

def integrate_function(
    expression,
    variable="x"
):

    expr = parse_math(expression)

    var = sp.Symbol(variable)

    return str(
        sp.integrate(
            expr,
            var
        )
    )


# ============================================================
# 5. DEFINITE INTEGRAL
# ============================================================

def definite_integral(
    expression,
    variable,
    lower,
    upper
):

    expr = parse_math(expression)

    var = sp.Symbol(variable)

    return str(
        sp.integrate(
            expr,
            (var, lower, upper)
        )
    )


# ============================================================
# 6. TAYLOR / MACLAURIN
# ============================================================

def taylor_series(
    expression,
    variable="x",
    point=0,
    order=6
):

    expr = parse_math(expression)

    var = sp.Symbol(variable)

    return str(
        sp.series(
            expr,
            var,
            point,
            order
        )
    )


# ============================================================
# 7. PARTIAL DIFFERENTIATION
# ============================================================

def partial_derivative(
    expression,
    variable
):

    expr = parse_math(expression)

    var = sp.Symbol(variable)

    return str(
        sp.diff(
            expr,
            var
        )
    )


# ============================================================
# 8. SECOND PARTIAL DERIVATIVE
# ============================================================

def second_partial(
    expression,
    variable
):

    expr = parse_math(expression)

    var = sp.Symbol(variable)

    return str(
        sp.diff(
            expr,
            var,
            2
        )
    )


# ============================================================
# 9. GRADIENT
# ============================================================

def gradient(expression):

    expr = parse_math(expression)

    variables = [x, y, z]

    result = []

    for var in variables:

        if var in expr.free_symbols:

            result.append(
                sp.diff(expr, var)
            )

    return str(
        sp.Matrix(result)
    )


# ============================================================
# 10. MATRIX
# ============================================================

def matrix_operations(matrix_data):

    M = sp.Matrix(matrix_data)

    result = {}

    result["Matrix"] = str(M)

    result["Rank"] = str(
        M.rank()
    )

    if M.rows == M.cols:

        result["Determinant"] = str(
            M.det()
        )

        if M.det() != 0:

            result["Inverse"] = str(
                M.inv()
            )

        else:

            result["Inverse"] = (
                "Matrix is singular."
            )

        result["Eigenvalues"] = str(
            M.eigenvals()
        )

        result["Eigenvectors"] = str(
            M.eigenvects()
        )

    return json.dumps(
        result,
        indent=2
    )


# ============================================================
# 11. MAXIMA AND MINIMA
# ============================================================

def maxima_minima(expression):

    expr = parse_math(expression)

    first = sp.diff(expr, x)

    second = sp.diff(
        expr,
        x,
        2
    )

    critical_points = sp.solve(
        first,
        x
    )

    result = []

    for point in critical_points:

        value = expr.subs(
            x,
            point
        )

        second_value = second.subs(
            x,
            point
        )

        if second_value > 0:

            nature = "Local minimum"

        elif second_value < 0:

            nature = "Local maximum"

        else:

            nature = "Inconclusive"

        result.append(
            (
                point,
                value,
                nature
            )
        )

    return str(result)


# ============================================================
# 12. LAGRANGE MULTIPLIERS
# ============================================================

def lagrange_multiplier(
    function,
    constraint
):

    f = parse_math(function)

    g = parse_math(constraint)

    lam = sp.symbols("lambda")

    equations = [

        sp.diff(f, x)
        - lam * sp.diff(g, x),

        sp.diff(f, y)
        - lam * sp.diff(g, y),

        g
    ]

    solutions = sp.solve(
        equations,
        [x, y, lam],
        dict=True
    )

    return str(solutions)


# ============================================================
# 13. DIFFERENTIAL EQUATION
# ============================================================

def differential_equation(
    equation
):

    expr = equation.replace(
        "^",
        "**"
    )

    lhs, rhs = expr.split("=")

    ode = sp.Eq(
        parse_math(lhs),
        parse_math(rhs)
    )

    function = sp.Function("y")

    try:

        solution = sp.dsolve(
            ode
        )

        return str(solution)

    except Exception as e:

        return (
            "Could not solve the differential "
            f"equation: {e}"
        )


# ============================================================
# 14. LAPLACE TRANSFORM
# ============================================================

def laplace_transform(
    expression
):

    expr = parse_math(expression)

    result = sp.laplace_transform(
        expr,
        t,
        sp.Symbol("s"),
        noconds=True
    )

    return str(result)


# ============================================================
# 15. INVERSE LAPLACE
# ============================================================

def inverse_laplace(
    expression
):

    s = sp.Symbol("s")

    expr = parse_math(expression)

    result = sp.inverse_laplace_transform(
        expr,
        s,
        t
    )

    return str(result)


# ============================================================
# 16. FOURIER SERIES
# ============================================================

def fourier_series(
    expression,
    variable="x",
    period=2 * sp.pi
):

    expr = parse_math(expression)

    var = sp.Symbol(variable)

    result = sp.fourier_series(
        expr,
        (var, -sp.pi, sp.pi)
    )

    return str(
        result.truncate(6)
    )


# ============================================================
# 17. OLLAMA UNDERSTANDS THE QUESTION
# ============================================================

def understand_question(question):

    prompt = f"""
You are a mathematical problem analyzer.

Analyze the user's question and return ONLY JSON.

Possible operations:

equation
derivative
limit
integral
definite_integral
taylor
partial_derivative
matrix
maxima_minima
lagrange
differential_equation
laplace
inverse_laplace
fourier
gradient

Return this format:

{{
  "operation": "...",
  "expression": "...",
  "variable": "x",
  "point": 0
}}

User question:

{question}
"""

    response = ollama.chat(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    text = response["message"]["content"]

    match = re.search(
        r"\{.*\}",
        text,
        re.DOTALL
    )

    if not match:

        raise ValueError(
            "Ollama could not understand the problem."
        )

    return json.loads(
        match.group()
    )


# ============================================================
# 18. MATHEMATICS AGENT
# ============================================================

def mathematics_agent(question):

    info = understand_question(
        question
    )

    operation = info.get(
        "operation"
    )

    expression = info.get(
        "expression",
        ""
    )

    variable = info.get(
        "variable",
        "x"
    )

    point = info.get(
        "point",
        0
    )


    # -------------------------------
    # EQUATION
    # -------------------------------

    if operation == "equation":

        return solve_equation(
            expression
        )


    # -------------------------------
    # DIFFERENTIATION
    # -------------------------------

    elif operation == "derivative":

        return differentiate(
            expression,
            variable
        )


    # -------------------------------
    # LIMIT
    # -------------------------------

    elif operation == "limit":

        return calculate_limit(
            expression,
            variable,
            point
        )


    # -------------------------------
    # INTEGRATION
    # -------------------------------

    elif operation == "integral":

        return integrate_function(
            expression,
            variable
        )


    # -------------------------------
    # TAYLOR
    # -------------------------------

    elif operation == "taylor":

        return taylor_series(
            expression,
            variable,
            point
        )


    # -------------------------------
    # PARTIAL DERIVATIVE
    # -------------------------------

    elif operation == "partial_derivative":

        return partial_derivative(
            expression,
            variable
        )


    # -------------------------------
    # MAXIMA / MINIMA
    # -------------------------------

    elif operation == "maxima_minima":

        return maxima_minima(
            expression
        )


    # -------------------------------
    # GRADIENT
    # -------------------------------

    elif operation == "gradient":

        return gradient(
            expression
        )


    # -------------------------------
    # DIFFERENTIAL EQUATION
    # -------------------------------

    elif operation == "differential_equation":

        return differential_equation(
            expression
        )


    # -------------------------------
    # LAPLACE
    # -------------------------------

    elif operation == "laplace":

        return laplace_transform(
            expression
        )


    # -------------------------------
    # INVERSE LAPLACE
    # -------------------------------

    elif operation == "inverse_laplace":

        return inverse_laplace(
            expression
        )


    # -------------------------------
    # FOURIER
    # -------------------------------

    elif operation == "fourier":

        return fourier_series(
            expression
        )


    return (
        "This type of mathematics problem "
        "is not currently supported."
    )


# ============================================================
# 19. FINAL OLLAMA EXPLANATION
# ============================================================

def explain_solution(
    question,
    solution
):

    prompt = f"""
You are a mathematics professor.

Question:
{question}

Mathematical result:
{solution}

Explain the solution clearly.

Include:
1. Given problem
2. Formula or method
3. Step-by-step calculation
4. Final answer

Do not change the mathematical result.
"""

    response = ollama.chat(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"]


# ============================================================
# 20. MAIN PROGRAM
# ============================================================

print("=" * 60)
print("        OLLAMA MATHEMATICS AGENT")
print("=" * 60)

print("""
Supported areas:

Algebra
Quadratic equations
Cubic equations
Polynomial equations
Linear equations

Differential Calculus
Limits
Continuity
Differentiation
Taylor / Maclaurin
Maxima / Minima
Partial derivatives
Lagrange multipliers

Matrices
Rank
Inverse
Eigenvalues
Eigenvectors

Differential Equations
ODEs

Integral Calculus
Integration
Definite integrals

Laplace Transforms
Fourier Series

Vector Calculus
Gradient

Type 'exit' to stop.
""")


while True:

    question = input(
        "\nMath Problem: "
    ).strip()


    if question.lower() == "exit":

        print("\nAgent stopped.")
        break


    if not question:

        continue


    try:

        print(
            "\nAnalyzing problem..."
        )

        solution = mathematics_agent(
            question
        )

        print(
            "\nMathematical Result:"
        )

        print(
            solution
        )


        print(
            "\nGenerating explanation..."
        )

        explanation = explain_solution(
            question,
            solution
        )

        print(
            "\n========================================"
        )

        print(
            explanation
        )

        print(
            "========================================"
        )


    except Exception as e:

        print(
            "\nError:",
            e
        )
