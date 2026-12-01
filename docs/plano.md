# Plano de Trabalho — Problema 8: Gradiente e de Newton

## 1. Escopo

- **Problema:** 8 — Métodos do Gradiente e de Newton.
- **Função:** `f(x) = (1/2) xᵀQx + (1/4) Σ xᵢ⁴`, `Q` simétrica positiva definida.
- **Métodos:** gradiente (constante, exato, Armijo) vs. Newton.
- **Apresentação:** 03/12/2026.
- **Grupo:** 3 integrantes.

## 2. Princípio: PARALELISMO (ninguém espera por ninguém)

A única dependência comum é o **contrato de interface** (seção 3), acordado em ~30 min
no início do dia 01/12. Depois, cada um trabalha independente; há só **uma integração
de 30 min** em 02/12.

- C **não espera** B: programa contra o contrato e usa `stub.py` até integrar.
- A **não espera** ninguém: só precisa do enunciado.
- B **não espera** A nem C: implementa e testa sozinho no caso inicial.

## 3. Contrato de interface (único ponto de sincronização)

Assinaturas fixas (exemplo Python/NumPy):

- `f(x, Q) -> float`
- `grad(x, Q) -> vetor`
- `hess(x, Q) -> matriz`
- `gradiente(Q, x0, method, alpha, tol, max_iter) -> (x, hist)`
  - `method ∈ {"const","exact","armijo"}`
  - `hist`: `x` (pontos), `f`, `gnorm`, `alpha`, `iters`
- `newton(Q, x0, tol, max_iter) -> (x, hist)` (mesmo `hist`)
- `tridiagonal_Q(N) -> matriz`

## 4. Divisão em 3 eixos

| Aluno | Papel | Aulas | Itens | Entregável |
|-------|-------|-------|-------|-----------|
| **A** (a definir) | Modelagem & Teoria | 1,2,9 | a,b,c(manual) | texto + slides |
| **B** (José) | Algoritmo & Implementação | 10+Newton | c,d | functions/gradient/newton |
| **C** (a definir) | Experimentação & Análise | 9,10 | e,f,g,h | experiments + gráficos |

### A — Modelagem & Teoria
- Derivar `∇f` e `Hf` passo a passo; justificar convexidade e `x*=0`.
- Calcular manualmente a 1ª iteração de Newton e do gradiente (α=0,1).
- Montar slides iniciais.

### B — Algoritmo & Implementação (José)
- Implementar `f`, `∇f`, `Hf`; gradiente const/exato/Armijo; Newton via `solve`.
- Critérios de parada combinados; generalizar para `N` (Q tridiagonal).
- Testar sozinho no caso inicial.

### C — Experimentação & Análise
- Variar `N`, `x0` e `κ(Q)`; medir iterações, tempo, erro `‖xₖ−x*‖`.
- Gráficos `f`, `‖∇f‖`, erro (log) gradiente×Newton; discussão (item h).

## 5. Cronograma paralelo

| Quando | A | B (José) | C |
|--------|---|----------|---|
| 01/12 manhã | matemática + slides | functions/gradient/newton | stub.py + experiments.py |
| 01/12 tarde | revisar teoria | testar caso inicial | gráficos com stub |
| 02/12 manhã | **integração 30 min** (trocar stub pelo real, rodar main.py) — todos | | |
| 02/12 tarde | ensaio 1 + perguntas | revisão do código | revisar gráficos |
| 03/12 manhã | ajustes + slides PDF + ensaio 2 | | |
| 03/12 | apresentação + demo | | |

## 6. Roteiro da apresentação (10 min)

1. **A (3 min):** problema, `f`, `∇f`, `Hf`, convexidade, `x*=0`; 1ª iteração manual.
2. **B (4 min):** métodos, código, sistema linear.
3. **C (3 min):** experimentos, gráficos, iterações/tempo/erro, conclusão.

## 7. Demo ao vivo (5–10 min)

- `main.py` com parâmetros no topo (N, método, α, tol).
- Ensaiar: mudar `N`, trocar método, mudar `x0`, aumentar `κ`, mudar `α`.
- Guardar gráficos de referência para comparar após alteração.

## 8. Riscos

- **R1:** grupo de 3 (enunciado fala em duplas) → confirmar com o professor.
- **R2:** sem slide de Newton → Aula 10 define Newton como `Pk=[Hf]⁻¹`.
- **R3:** prazo curto → priorizar caso inicial + experimentos N e κ.
- **R4:** divergência do passo constante → `α < 2/λmax(Q)`; Armijo como padrão.
- **R5:** dependência entre eixos → resolvida pelo contrato + `stub.py`.