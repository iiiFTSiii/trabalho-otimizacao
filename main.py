"""Caso inicial + demo ao vivo — Problema 8 (apresentação em 03/12/2026).

Uso rápido (todos os parâmetros têm defaults do enunciado):

    python3 main.py                                # caso inicial: 4 métodos
    python3 main.py --metodo const --alpha 1.2     # passo exagerado: divergência
    python3 main.py --x0 10,10 --metodo const       # longe de x*: diverge
    python3 main.py --x0 10,10 --metodo armijo     # Armijo adapta: converge
    python3 main.py --N 100 --metodo newton        # 4 iterações, qualquer N
    python3 main.py --beta 0.99 --N 50 --metodo armijo   # vale estreito (κ≈167)
    python3 main.py --experimentos                 # todos os gráficos e tabelas
"""
import argparse
import time

import numpy as np

from src.functions import f, grad, tridiagonal_Q
from src.gradient import gradiente, exact_step
from src.newton import newton


def parse_args():
    p = argparse.ArgumentParser(
        description="Problema 8 — Métodos do Gradiente e de Newton")
    p.add_argument("--N", type=int, default=2,
                   help="número de variáveis (default: 2, caso do enunciado)")
    p.add_argument("--beta", type=float, default=0.5,
                   help="valor fora da diagonal de Q (default: 0.5, do enunciado)")
    p.add_argument("--x0", type=str, default=None,
                   help="ponto inicial, ex.: 1,0 ou 10,10 "
                        "(default: (1,0) se N=2; vetor de uns se N>2)")
    p.add_argument("--metodo", type=str, default="todos",
                   choices=["const", "exact", "armijo", "newton", "todos"],
                   help="método a executar (default: todos)")
    p.add_argument("--alpha", type=float, default=0.1,
                   help="passo do método constante (default: 0.1)")
    p.add_argument("--tol", type=float, default=1e-8,
                   help="tolerância combinada de parada (default: 1e-8)")
    p.add_argument("--max-iter", type=int, default=5000,
                   help="número máximo de iterações (default: 5000)")
    p.add_argument("--experimentos", action="store_true",
                   help="executa todos os experimentos e gera os gráficos")
    a = p.parse_args()

    if a.x0 is None:
        a.x0v = np.array([1.0, 0.0]) if a.N == 2 else np.ones(a.N)
    else:
        partes = a.x0.replace(";", ",").replace(" ", "").split(",")
        a.x0v = np.array([float(v) for v in partes])
        if a.x0v.size != a.N:
            raise SystemExit(f"ERRO: --x0 deve ter N={a.N} componentes")
    return a


def _fmt_vetor(v, m=3):
    """Vetor legível: (1, 1, ..., 1) quando N é grande."""
    v = np.round(v, 4)
    if v.size <= 2 * m + 1:
        return np.array2string(v, separator=", ")
    return (f"{np.array2string(v[:m], separator=', ')[:-1]}, ..., "
            f"{np.array2string(v[-m:], separator=', ')[1:]}")


def _resumo(nome, x, hist, t):
    marca = "" if np.isfinite(hist["f"][-1]) else "   <-- DIVERGIU"
    print(f"{nome:<26s} iters={hist['iters']:>5d}  "
          f"f={hist['f'][-1]:.6e}  ‖∇f‖={hist['gnorm'][-1]:.3e}  "
          f"‖x−x*‖={np.linalg.norm(x):.3e}  t={t * 1e3:8.2f} ms{marca}")


def conferencia_manual(Q, x0, tol, max_iter):
    """Confere a 1ª iteração com o cálculo manual apresentado nos slides."""
    print("\nConferência com o cálculo manual (slides):")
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
    print(f"  passo exato em x0: α* = {exact_step(x0, g0, Q):.4f} "
          f"(a fórmula só-quadrática daria {g0 @ g0 / (g0 @ Q @ g0):.4f})")


def main():
    a = parse_args()
    Q = tridiagonal_Q(a.N, a.beta)       # N=2, beta=0.5 -> [[2, .5], [.5, 2]]
    lam = np.linalg.eigvalsh(Q)
    print(f"N={a.N}  Q=tridiag(2, {a.beta:g})  x0={_fmt_vetor(a.x0v)}  "
          f"tol={a.tol:g}  α={a.alpha:g}")
    print(f"λ(Q) ∈ [{lam[0]:.4f}, {lam[-1]:.4f}]  κ={lam[-1] / lam[0]:.3f}\n")

    if a.metodo == "todos":
        from src.experiments import comparar_metodos
        comparar_metodos(Q, a.x0v, tol=a.tol, max_iter=a.max_iter,
                         alpha=a.alpha)
    else:
        t0 = time.perf_counter()
        if a.metodo == "newton":
            x, hist = newton(Q, a.x0v, a.tol, a.max_iter)
        else:
            x, hist = gradiente(Q, a.x0v, a.metodo, a.alpha, a.tol, a.max_iter)
        _resumo(a.metodo, x, hist, time.perf_counter() - t0)
        if a.N <= 6:
            print("\nprimeiras iterações (k, x_k, f(x_k)):")
            for k, (xk, fk) in enumerate(zip(hist["x"][:6], hist["f"][:6])):
                print(f"  k={k}: x={np.round(xk, 6)}  f={fk:.6e}")
        else:
            print("\nprimeiras iterações (k, ‖x_k‖, f(x_k)):")
            for k, (xk, fk) in enumerate(zip(hist["x"][:6], hist["f"][:6])):
                print(f"  k={k}: ‖x‖={np.linalg.norm(xk):.6e}  f={fk:.6e}")

    if (a.metodo == "todos" and a.N == 2
            and np.allclose(a.x0v, (1.0, 0.0))):
        conferencia_manual(Q, a.x0v, a.tol, a.max_iter)

    if a.experimentos:
        from src.experiments import run_all
        run_all(tol=a.tol, alpha=a.alpha)


if __name__ == "__main__":
    main()
