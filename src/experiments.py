"""Experimentos numéricos — itens (f), (g) e (h) do Problema 8.

Eixo C: variar N e pontos iniciais (item f), medir iterações, tempo e
precisão, produzir gráficos do erro ||x_k - x*|| (item g) e discussão
(item h). Gráficos salvos em results/.

Nota sobre condicionamento: na família tridiagonal do enunciado
(diagonal 2, off-diagonal 0.5) tem-se kappa(Q) -> 3 quando N -> infinito
(medido: kappa(2) = 1.67, kappa(50) = 2.99), ou seja, kappa quase não
varia. Como o item (f) pede variação de N e x0 (kappa é item do
Problema 7), kappa_extension() usa tridiag(2, beta) com beta != 0.5
como EXTENSÃO declarada para exibir o efeito de kappa no gradiente.
"""
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.functions import f, tridiagonal_Q
from src.gradient import gradiente
from src.newton import newton

RESULTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def _erro(hist):
    """Erro ||x_k - x*|| por iteração (x* = 0 no Problema 8)."""
    return [float(np.linalg.norm(x)) for x in hist["x"]]


def _linha(nome, x, hist, t):
    """Linha de tabela comparativa."""
    finito = np.isfinite(hist["f"][-1])
    marca = "" if finito else "   <-- DIVERGIU"
    return (f"{nome:<26s} iters={hist['iters']:>5d}  "
            f"f={hist['f'][-1]:.6e}  ‖∇f‖={hist['gnorm'][-1]:.3e}  "
            f"‖x−x*‖={np.linalg.norm(x):.3e}  t={t * 1e3:8.2f} ms{marca}")


def comparar_metodos(Q, x0, tol=1e-8, max_iter=1000, alpha=0.1,
                     verbose=True):
    """Roda os 4 métodos em (Q, x0) e devolve {nome: (x, hist, tempo)}."""
    specs = [
        (f"gradiente const α={alpha:g}", lambda: gradiente(Q, x0, "const", alpha, tol, max_iter)),
        ("gradiente exato",              lambda: gradiente(Q, x0, "exact", alpha, tol, max_iter)),
        ("gradiente Armijo",             lambda: gradiente(Q, x0, "armijo", alpha, tol, max_iter)),
        ("Newton",                       lambda: newton(Q, x0, tol, max_iter)),
    ]
    out = {}
    for nome, fn in specs:
        t0 = time.perf_counter()
        x, hist = fn()
        out[nome] = (x, hist, time.perf_counter() - t0)
        if verbose:
            print(_linha(nome, x, hist, out[nome][2]))
    return out


# ---------------------------------------------------------------- item (c/g)
def caso_inicial(tol=1e-8, alpha=0.1):
    """Caso inicial do enunciado: N=2, Q=[[2,.5],[.5,2]], x0=(1,0)."""
    Q = tridiagonal_Q(2, 0.5)
    x0 = np.array([1.0, 0.0])
    print("=" * 78)
    print(f"CASO INICIAL — N=2, Q=[[2,0.5],[0.5,2]], x0=(1,0), tol={tol:g}")
    print("=" * 78)
    res = comparar_metodos(Q, x0, tol=tol, alpha=alpha)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    cores = ["tab:blue", "tab:orange", "tab:green", "tab:red"]

    for chave, ylab, arq in [
        ("f", "f(x_k)", "fig1_f_iteracoes.png"),
        ("gnorm", "‖∇f(x_k)‖", "fig2_gnorm_iteracoes.png"),
    ]:
        plt.figure(figsize=(7, 4.2))
        for cor, (nome, (_, hist, _)) in zip(cores, res.items()):
            ys = hist[chave]
            if not all(np.isfinite(ys)):
                ys = [y for y in ys if np.isfinite(y)]
            plt.semilogy(range(len(ys)), np.abs(ys) + 1e-300,
                         marker="o", ms=3, lw=1.2, color=cor, label=nome)
        plt.xlabel("iteração k")
        plt.ylabel(ylab)
        plt.title(f"Caso inicial (N=2): {ylab} por iteração")
        plt.grid(True, which="both", alpha=0.3)
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, arq), dpi=150)
        plt.close()

    # Item (g): erro por iteração — convergência local, Armijo × Newton
    plt.figure(figsize=(7, 4.2))
    for nome, cor in [("gradiente Armijo", "tab:green"), ("Newton", "tab:red")]:
        _, hist, _ = res[nome]
        plt.semilogy(_erro(hist), marker="o", ms=3, lw=1.2,
                     color=cor, label=nome)
    plt.xlabel("iteração k")
    plt.ylabel("‖x_k − x*‖  (escala log)")
    plt.title("Item (g): convergência local — Newton quadrático perto de x*")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "fig3_erro_convergencia_local.png"),
                dpi=150)
    plt.close()
    print(f"\nGráficos salvos em {RESULTS_DIR}/fig1..fig3")
    return res


# ------------------------------------------------------------------ item (f)
def vary_x0(x0s=((1, 0), (2, 2), (5, 5), (10, 10)), tol=1e-8, alpha=0.1):
    """Item (f), parte 1: pontos iniciais diferentes (N=2 fixo)."""
    Q = tridiagonal_Q(2, 0.5)
    print("\n" + "=" * 78)
    print(f"ITEM (f) — VARIAÇÃO DO PONTO INICIAL (N=2, α={alpha:g})")
    print("=" * 78)
    for x0 in x0s:
        x0 = np.asarray(x0, dtype=float)
        print(f"\nx0 = {tuple(x0.tolist())}:")
        comparar_metodos(Q, x0, tol=tol, alpha=alpha)
    print("\nObservação: longe de x* o termo quártico domina e a curvatura "
          "local (3x_i²) cresce; o passo constante deixa de ser seguro "
          "e pode divergir — Armijo adapta o passo e Newton é praticamente "
          "insensível ao x0 (item h).")


def vary_N(ns=(2, 5, 10, 20, 50, 100), tol=1e-8, alpha=0.1):
    """Item (f), parte 2: número de variáveis (x0 = ones)."""
    print("\n" + "=" * 78)
    print("ITEM (f) — VARIAÇÃO DE N (Q tridiagonal do enunciado, x0 = 1s)")
    print("=" * 78)
    linhas = []
    for N in ns:
        Q = tridiagonal_Q(N, 0.5)
        x0 = np.ones(N)
        t0 = time.perf_counter()
        _, h_a = gradiente(Q, x0, "armijo", alpha, tol, 1000 * N)
        t_a = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter()
        _, h_n = newton(Q, x0, tol, 1000)
        t_n = (time.perf_counter() - t0) * 1e3
        linhas.append((N, h_a["iters"], t_a, h_n["iters"], t_n))
        print(f"N={N:>4d} | Armijo: iters={h_a['iters']:>5d}  t={t_a:8.2f} ms "
              f"| Newton: iters={h_n['iters']:>4d}  t={t_n:7.2f} ms")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ns_ = [l[0] for l in linhas]
    ax1.plot(ns_, [l[1] for l in linhas], "o-", color="tab:green",
             label="gradiente Armijo")
    ax1.plot(ns_, [l[3] for l in linhas], "s-", color="tab:red",
             label="Newton")
    ax1.set_xlabel("N (variáveis)")
    ax1.set_ylabel("iterações")
    ax1.set_title("Iterações × N")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.plot(ns_, [l[2] for l in linhas], "o-", color="tab:green",
             label="gradiente Armijo")
    ax2.plot(ns_, [l[4] for l in linhas], "s-", color="tab:red",
             label="Newton")
    ax2.set_xlabel("N (variáveis)")
    ax2.set_ylabel("tempo (ms)")
    ax2.set_title("Tempo × N  (Newton: solve O(N³) por iteração)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "fig4_desempenho_N.png"), dpi=150)
    plt.close(fig)
    print(f"\nGráfico salvo em {RESULTS_DIR}/fig4_desempenho_N.png")


# ------------------------------------------------------- extensão (Problema 7)
def kappa_extension(N=50, betas=(0.5, 0.9, 0.99), tol=1e-8, alpha=0.1):
    """EXTENSÃO declarada: efeito de κ(Q) com tridiag(2, β), |β| < 1.

    No enunciado β é fixo em 0.5 (κ satura em ≈ 3); aqui β varia para
    exibir o condicionamento — ponte com o Problema 7 (item e).
    """
    print("\n" + "=" * 78)
    print("EXTENSÃO — EFEITO DE κ(Q) (tridiag(2, β); o enunciado fixa β=0.5)")
    print("=" * 78)
    for beta in betas:
        Q = tridiagonal_Q(N, beta)
        lam = np.linalg.eigvalsh(Q)
        kappa = lam[-1] / lam[0]
        x0 = np.ones(N)
        _, h_a = gradiente(Q, x0, "armijo", alpha, tol, 1000 * N)
        _, h_n = newton(Q, x0, tol, 1000)
        print(f"β={beta:<5g} κ={kappa:>7.1f} | Armijo: iters={h_a['iters']:>6d} "
              f"| Newton: iters={h_n['iters']:>4d}")
    print("\nQuanto pior o condicionamento, mais zigzag no gradiente "
          "(Aula 10, seção 7.9) e mais iterações; Newton é insensível a κ "
          "porque pré-condiciona pela própria Hessiana (seção 7.10.3).")


def run_all(tol=1e-8, alpha=0.1):
    """Roda todos os experimentos do eixo C."""
    caso_inicial(tol=tol, alpha=alpha)
    vary_x0(tol=tol, alpha=alpha)
    vary_N(tol=tol, alpha=alpha)
    kappa_extension(tol=tol, alpha=alpha)
    print("\n" + "=" * 78)
    print("ITEM (h) — SÍNTESE PARA A DISCUSSÃO FINAL")
    print("=" * 78)
    print("""  • Gradiente const : ~O(N) por iteração, mas exige α seguro
      (Aula 10, eq. 7.25 — quadrática; aqui assintótico) e pode divergir
      com x0 distante; convergência LINEAR, lenta perto de x*.
  • Gradiente exato : menos iterações que const (passo ótimo na direção);
      custo extra do cúbico por iteração; ainda linear.
  • Gradiente Armijo: robusto e barato — escolha padrão do gradiente.
  • Newton          : resolve Hf(x_k)d = ∇f(x_k) (sem inverter, item d);
      custo O(N³) por iteração, mas converge QUADRATICAMENTE perto de x*
      (item g) — o erro cai na ordem do quadrado do anterior; número de
      iterações quase constante, insensível a κ e a x0.
  Compromisso clássico (item h): custo baixo por iteração × muitas
  iterações (gradiente) versus custo alto por iteração × pouquíssimas
  iterações (Newton).""")
