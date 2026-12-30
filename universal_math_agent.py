import json
import re
import ast
import numpy as np
import sympy as sp
import ollama

MODEL = "llama3.2"
x, y, z, t, s = sp.symbols("x y z t s")
L = sp.symbols("lambda")

LOCAL = {
    "x": x, "y": y, "z": z, "t": t, "s": s,
    "pi": sp.pi, "E": sp.E, "e": sp.E, "oo": sp.oo,
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
    "cot": sp.cot, "sec": sp.sec, "csc": sp.csc,
    "asin": sp.asin, "acos": sp.acos, "atan": sp.atan,
    "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
    "exp": sp.exp, "sqrt": sp.sqrt, "log": sp.log,
    "ln": sp.log, "Abs": sp.Abs
}

def norm(q):
    q = str(q).strip()
    for a,b in {"×":"*","÷":"/","−":"-","–":"-","²":"^2","³":"^3",
                "π":"pi","∞":"oo","≤":"<=", "≥":">="}.items():
        q=q.replace(a,b)
    q=re.sub(r"\bln\b","log",q,flags=re.I)
    return q.replace("^","**")

def parse(q):
    from sympy.parsing.sympy_parser import parse_expr, standard_transformations, implicit_multiplication_application, convert_xor
    return parse_expr(norm(q), local_dict=LOCAL,
        transformations=standard_transformations+(implicit_multiplication_application,convert_xor),
        evaluate=True)

def var_of(expr, preferred="x"):
    p=LOCAL.get(preferred)
    if p in getattr(expr,"free_symbols",set()): return p
    for v in (x,y,z,t):
        if v in expr.free_symbols: return v
    return sorted(expr.free_symbols,key=str)[0] if expr.free_symbols else x

def eq_parts(q):
    q=norm(q)
    m=re.search(r"(?<![<>!])=(?!=)",q)
    if not m: return parse(q), sp.Integer(0)
    return parse(q[:m.start()]), parse(q[m.end():])

def clean(v):
    if isinstance(v,np.ndarray): return np.array2string(v,precision=10,suppress_small=True)
    if isinstance(v,(list,tuple)): return "["+", ".join(clean(i) for i in v)+"]"
    if isinstance(v,dict): return json.dumps({str(k):clean(a) for k,a in v.items()},indent=2)
    return str(v)

def result(title,value,notes=None):
    return {"title":title,"result":clean(value),"notes":notes or []}

# ---------- core symbolic solvers ----------

def equation(q):
    a,b=eq_parts(q); e=sp.expand(a-b); vs=sorted(e.free_symbols,key=str)
    if not vs: return result("Equation",sp.simplify(e))
    v=vs[0]
    try: sol=sp.solve(sp.Eq(a,b),v,dict=True)
    except Exception: sol=[]
    if sol: return result("Equation solution",sol,[f"Rearranged: {e}=0",f"Variable: {v}"])
    try: return result("Equation solution",sp.solveset(e,v,domain=sp.S.Complexes))
    except Exception: return result("Equation","No closed-form result was obtained.")

def expr_op(q,op):
    e=parse(q); return result(op, getattr(sp,op)(e))

def derivative(q,v="x",n=1):
    e=parse(q); v=var_of(e,v); return result("Derivative",sp.diff(e,v,int(n)))

def limit(q,v="x",p=0,direction="+-"):
    e=parse(q); v=var_of(e,v)
    p=sp.oo if str(p).lower() in ("oo","inf","infinity") else (-sp.oo if str(p).lower() in ("-oo","-inf","-infinity") else parse(str(p)))
    d="-" if str(direction).lower() in ("left","-") else ("+" if str(direction).lower() in ("right","+") else "+-")
    return result("Limit",sp.limit(e,v,p,dir=d))

def continuity(q,v="x",p=0):
    e=parse(q); v=var_of(e,v); p=parse(str(p))
    a=sp.limit(e,v,p,dir="-"); b=sp.limit(e,v,p,dir="+"); c=e.subs(v,p)
    return result("Continuity",{"left_limit":a,"right_limit":b,"value":c,
                                "continuous":sp.simplify(a-b)==0 and sp.simplify(a-c)==0})

def integrate(q,v="x"):
    e=parse(q); v=var_of(e,v); return result("Integral",sp.integrate(e,v))

def definite(q,v="x",lo=0,hi=1):
    e=parse(q); v=var_of(e,v); return result("Definite integral",sp.integrate(e,(v,parse(str(lo)),parse(str(hi)))))

def taylor(q,v="x",p=0,n=6):
    e=parse(q); v=var_of(e,v); return result("Taylor/Maclaurin series",sp.series(e,v,parse(str(p)),int(n)))

def extrema(q):
    e=parse(q); v=var_of(e); d=sp.diff(e,v); dd=sp.diff(e,v,2); pts=sp.solve(d,v)
    out=[]
    for p in pts:
        sec=sp.simplify(dd.subs(v,p))
        nature="local minimum" if sec.is_positive else ("local maximum" if sec.is_negative else "inconclusive")
        out.append({"x":p,"value":sp.simplify(e.subs(v,p)),"classification":nature})
    return result("Maxima and minima",out)

def lagrange(f,g):
    f=parse(f); g=parse(g)
    vs=[v for v in (x,y,z) if v in f.free_symbols|g.free_symbols]
    eq=[sp.Eq(sp.diff(f,v),L*sp.diff(g,v)) for v in vs]+[sp.Eq(g,0)]
    return result("Lagrange multipliers",sp.solve(eq,vs+[L],dict=True))

def matrix(q):
    try: M=sp.Matrix(ast.literal_eval(q))
    except Exception: M=sp.Matrix([[parse(a) for a in row.split(",")] for row in q.strip("[]").replace(" ","").split("],[")])
    out={"matrix":M,"rank":M.rank()}
    if M.rows==M.cols:
        out["determinant"]=M.det()
        out["inverse"]=M.inv() if M.det()!=0 else "Singular"
        out["eigenvalues"]=M.eigenvals()
        out["eigenvectors"]=M.eigenvects()
        out["characteristic_polynomial"]=M.charpoly().as_expr()
    return result("Matrix / Linear Algebra",out)

def cayley(q):
    M=sp.Matrix(ast.literal_eval(q)); p=M.charpoly().as_expr(); lam0=M.charpoly().gen
    pm=p.subs(lam0,M).applyfunc(sp.simplify)
    return result("Cayley-Hamilton theorem",{"p(lambda)":p,"p(A)":pm,"verified":pm==sp.zeros(M.rows)})

def ode(q):
    yf=sp.Function("y")(x); q=norm(q).replace("y''","Derivative(y(x),(x,2))").replace("y'","Derivative(y(x),x)").replace("dy/dx","Derivative(y(x),x)")
    from sympy.parsing.sympy_parser import parse_expr,standard_transformations,implicit_multiplication_application,convert_xor
    T=standard_transformations+(implicit_multiplication_application,convert_xor)
    if "=" in q:
        a,b=q.split("=",1); eq=sp.Eq(parse_expr(a,local_dict={**LOCAL,"y":sp.Function("y"),"Derivative":sp.Derivative},transformations=T),
                                      parse_expr(b,local_dict={**LOCAL,"y":sp.Function("y"),"Derivative":sp.Derivative},transformations=T))
    else: eq=sp.Eq(parse(q),0)
    return result("Differential equation",sp.dsolve(eq,yf))

def laplace(q): return result("Laplace transform",sp.laplace_transform(parse(q),t,s,noconds=True))
def ilaplace(q): return result("Inverse Laplace transform",sp.inverse_laplace_transform(parse(q),s,t))
def fourier(q): return result("Fourier series",sp.fourier_series(parse(q),(x,-sp.pi,sp.pi)).truncate(8))
def gradient(q):
    e=parse(q); vs=[v for v in (x,y,z) if v in e.free_symbols]; return result("Gradient",sp.Matrix([sp.diff(e,v) for v in vs]))
def divergence(q):
    F=[parse(a) for a in q]; return result("Divergence",sum(sp.diff(a,v) for a,v in zip(F,(x,y,z))))
def curl(q):
    F=[parse(a) for a in q]+[0,0,0]; F=F[:3]
    return result("Curl",sp.Matrix([sp.diff(F[2],y)-sp.diff(F[1],z),sp.diff(F[0],z)-sp.diff(F[2],x),sp.diff(F[1],x)-sp.diff(F[0],y)]))
def conic(q):
    a,b=eq_parts(q); e=sp.expand(a-b); A=e.coeff(x,2); B=e.coeff(x,1).coeff(y,1); C=e.coeff(y,2)
    D=e.coeff(x,1).subs(y,0); E=e.coeff(y,1).subs(x,0); F=e.subs({x:0,y:0}); disc=sp.simplify(B**2-4*A*C)
    kind="Parabola" if disc==0 else ("Hyperbola" if disc.is_positive else ("Circle" if sp.simplify(A-C)==0 else "Ellipse"))
    return result("Conic section",{"type":kind,"equation":sp.factor(e),"A":A,"B":B,"C":C,"D":D,"E":E,"F":F,"discriminant":disc})

def numerical_roots(q):
    a,b=eq_parts(q); e=sp.expand(a-b); v=var_of(e); roots=[]
    for g in np.linspace(-20,20,81):
        try:
            r=complex(sp.nsolve(e,v,float(g)))
            if all(abs(r-r0)>1e-7 for r0 in roots): roots.append(r)
        except Exception: pass
    return result("Numerical roots",roots)

# ---------- Ollama router ----------

ROUTER = """
You are a university mathematics routing engine.
Return ONLY JSON. Choose one operation:
equation,factor,expand,simplify,logarithm,trigonometry,limit,continuity,
derivative,partial_derivative,taylor,extrema,lagrange,matrix,cayley,ode,
integral,definite_integral,laplace,inverse_laplace,fourier,gradient,
divergence,curl,conic,numerical_roots.

JSON:
{"operation":"...","expression":"...","variable":"x","point":"0","order":1,
"lower":"0","upper":"1","function":"","constraint":"","matrix":"","vector":[]}

Preserve the original mathematical expression. Use equation for algebra,
quadratic, cubic, polynomial, logarithmic, exponential and trigonometric
equations. Use conic for ellipse/parabola/circle/hyperbola.
"""

def router(q):
    r=ollama.chat(model=MODEL,messages=[{"role":"system","content":ROUTER},{"role":"user","content":q}],options={"temperature":0})
    m=re.search(r"\{.*\}",r["message"]["content"],re.S)
    if not m: raise ValueError("Ollama returned invalid routing JSON.")
    return json.loads(m.group())

def run(route,q):
    op=route.get("operation","")
    e=route.get("expression") or q; v=route.get("variable","x")
    if op=="equation" or op=="logarithm": return equation(e)
    if op=="factor": return result("Factorization",sp.factor(parse(e)))
    if op=="expand": return result("Expansion",sp.expand(parse(e)))
    if op=="simplify": return result("Simplification",sp.simplify(parse(e)))
    if op=="trigonometry": return result("Trigonometric simplification",sp.trigsimp(parse(e)))
    if op=="limit": return limit(e,v,route.get("point",0))
    if op=="continuity": return continuity(e,v,route.get("point",0))
    if op in ("derivative","partial_derivative"): return derivative(e,v,route.get("order",1))
    if op=="taylor": return taylor(e,v,route.get("point",0),route.get("order",6))
    if op=="extrema": return extrema(e)
    if op=="lagrange": return lagrange(route.get("function",e),route.get("constraint",""))
    if op=="matrix": return matrix(route.get("matrix") or e)
    if op=="cayley": return cayley(route.get("matrix") or e)
    if op=="ode": return ode(e)
    if op=="integral": return integrate(e,v)
    if op=="definite_integral": return definite(e,v,route.get("lower",0),route.get("upper",1))
    if op=="laplace": return laplace(e)
    if op=="inverse_laplace": return ilaplace(e)
    if op=="fourier": return fourier(e)
    if op=="gradient": return gradient(e)
    if op=="divergence": return divergence(route.get("vector",[]))
    if op=="curl": return curl(route.get("vector",[]))
    if op=="conic": return conic(e)
    if op=="numerical_roots": return numerical_roots(e)
    return result("Unknown problem","No solver was selected.")

def explain(q,r):
    prompt=f"""You are an expert mathematics professor.
Problem: {q}
Verified symbolic/numerical result: {r['result']}
Explain the solution step by step. Include the formula/theorem, substitutions,
calculation and final answer. Do not invent a different result. If the result
is conditional or incomplete, say so."""
    return ollama.chat(model=MODEL,messages=[{"role":"user","content":prompt}],options={"temperature":0})["message"]["content"]

def fallback(q,error):
    prompt=f"""A symbolic mathematics solver failed on this problem.
Problem: {q}
Error: {error}
Give the safest mathematical explanation possible. Do not claim an exact
answer unless it can be justified."""
    return ollama.chat(model=MODEL,messages=[{"role":"user","content":prompt}],options={"temperature":0})["message"]["content"]

def main():
    print("="*70)
    print("        OLLAMA UNIVERSAL MATHEMATICS AGENT")
    print("="*70)
    print("Handles algebra, logarithms, equations, calculus, matrices, ODEs,")
    print("integrals, Laplace, Fourier, vector calculus and conic sections.")
    print("Type exit to stop.")
    while True:
        q=input("\nMath Problem: ").strip()
        if q.lower() in {"exit","quit","q"}: break
        if not q: continue
        try:
            print("\nAnalyzing...")
            route=router(q)
            print("Detected:",route.get("operation"))
            r=run(route,q)
            print("\n"+"="*70)
            print(r["title"])
            print("="*70)
            print(r["result"])
            print("\nStep-by-step explanation:")
            try: print(explain(q,r))
            except Exception as e: print("Explanation unavailable:",e)
        except Exception as e:
            print("\nSolver could not complete automatically.")
            print("Trying safe fallback...")
            try: print(fallback(q,f"{type(e).__name__}: {e}"))
            except Exception as e2: print("Fallback unavailable:",e2)

if __name__=="__main__":
    main()
