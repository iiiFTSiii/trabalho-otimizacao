"""Caso inicial + demo ao vivo — Problema 8 (apresentação em 03/12/2026).

PARA A DEMO: altere os parâmetros aqui no topo e rode `python3 main.py`
(o professor pode pedir alterações ao vivo — Classroom, obs. do formato).
"""
import numpy as np

from src.functions import f, grad, hess, tridiagonal_Q
from src.gradient import gradiente, exact_step
from src.newton import newton

# ------------------------- parâmetros da demo ----------------------------
N = 2                        # nº de variáveis (2 = caso inicial do enunciado)
BETA = 0.5                   # off-diagonal (0.5 = matriz do enunciado)
X0 = np.array([1.0, 0.0])    # None => vetor de uns (para N > 2)
METODO = "todos"             # "const" | "exact" | "armijo" | "newton" | "todos"
ALPHA = 0.1                  # passo do método constante (item c: α = 0,1)
TOL = 1e-8                   # tolerância combinada (Aula 10, seção 7.7)
MAX_ITER = 1000
RODAR_EXPERIMENTOS = False   # True => roda todos os experimentos (eixo C)
# ---------------------------------------------------------------------------


def _resumo(nome, x, hist, t):
    print(f"{nome:<26s} iters={hist['iters']:>4d}  "
          f"f={hist['f'][-1]:.6e}  ‖∇f‖={hist['gnorm'][-1]:.3e}  "
          f"‖x−x*‖={np.linalg.norm(x):.3e}  t={t * 1e3:8.2f} ms")


def conferencia_manual(Q, x0, tol, max_iter):
    """Confere a 1ª iteração com o cálculo manual do docs/matematica.md (item c)."""
    print("\nConferência com o cálculo manual (docs/matematica.md — item c):")
    _, h = gradiente(Q, x0, "const", 0.1, tol, max_iter)
    x1_teo, x1_cod = np.array([0.7, -0.05]), h["x"][1]
    print(f"  gradiente α=0,1 : x1 teórico=(0.7, −0.05)   "
          f"código=({x1_cod[0]:.4f}, {x1_cod[1]:.4f})  "
          f"|diff|={np.linalg.norm(x1_cod - x1_teo):.1e}")
    _, h = newton(Q, x0, tol, max_iter)
    x1_teo, x1_cod = np.array([0.41025641, -0.10256410]), h["x"][1]
    print(f"  Newton          : x1 teórico≈(0.4103, −0.1026) "
          f"código=({x1_cod[0]:.4f}, {x1_cod[1]:.4f})  "
          f"|diff|={np.linalg.norm(x1_cod - x1_teo):.1e}")
    g0 = grad(x0, Q)
    print(f"  passo exato em x0 (eq. 7.27): α* = {exact_step(x0, g0, Q):.4f} "
          f"(fórmula quadrática daria {g0 @ g0 / (g0 @ Q @ g0):.4f})")


def main():
    Q = tridiagonal_Q(N, BETA)          # N=2, β=0.5 → [[2, .5], [.5, 2]]
    x0 = X0 if X0 is not None else np.ones(N)
    print(f"N={N}  Q=tridiag(2, {BETA:g})  x0={np.round(x0, 4)}  "
          f"tol={TOL:g}  α={ALPHA:g}")
    print(f"λ(Q) ∈ [{np.linalg.eigvalsh(Q)[0]:.4f}, "
          f"{np.linalg.eigvalsh(Q)[-1]:.4f}]  κ={np.linalg.cond(Q):.3f}\n")

    if METODO == "todos":
        from src.experiments import comparar_metodos
        comparar_metodos(Q, x0, tol=TOL, max_iter=MAX_ITER, alpha=ALPHA)
    else:
        import time
        t0 = time.perf_counter()
        if METODO == "newton":
            x, hist = newton(Q, x0, TOL, MAX_ITER)
        else:
            x, hist = gradiente(Q, x0, METODO, ALPHA, TOL, MAX_ITER)
        _resumo(METODO, x, hist, time.perf_counter() - t0)
        print("\nprimeiras iterações (k, x_k, f(x_k)):")
        for k, (xk, fk) in enumerate(zip(hist["x"][:6], hist["f"][:6])):
            print(f"  k={k}: x={np.round(xk, 6)}  f={fk:.6e}")

    if N == 2 and np.allclose(x0, (1.0, 0.0)):
        conferencia_manual(Q, x0, TOL, MAX_ITER)

    if RODAR_EXPERIMENTOS:
        from src.experiments import run_all
        run_all(tol=TOL, alpha=ALPHA)


if __name__ == "__main__":
    main()
