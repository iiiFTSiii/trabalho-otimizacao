# Referência Matemática — Problema 8

## Função objetivo

```
f(x) = (1/2) xᵀ Q x + (1/4) Σ_{i=1}^N xᵢ⁴
```

com `Q` simétrica positiva definida.

## Gradiente

```
∇f(x) = Q x + x⊙³
```

onde `x⊙³` é o vetor com componentes `xᵢ³`.

## Hessiana

```
Hf(x) = Q + diag(3 x₁², 3 x₂², …, 3 x_N²)
```

## Minimizador global

Como `xᵀQx ≥ 0` (Q pos. def.) e `Σ xᵢ⁴ ≥ 0`, tem-se `f(x) ≥ 0`, com igualdade
somente em `x = 0`. Logo:

```
x* = 0,   f(x*) = 0
```

## Método do Gradiente

```
x_{k+1} = x_k − α_k ∇f(x_k)
```

- **Passo constante:** `α_k = α` fixo (converge se `0 < α < 2/λmax(Q)`).
- **Busca exata (quadrática):** `α_k = (gᵀg)/(gᵀQg)`, com `g = ∇f(x_k)`.
- **Armijo (retrocesso):** aceita `α` se `f(x_k − α g) ≤ f(x_k) − c α ‖g‖²`,
  senão `α ← ρ α` (ex.: `c=1e-4`, `ρ=0.5`).

## Método de Newton

```
Hf(x_k) d_k = ∇f(x_k)      (resolver o sistema, sem inverter H)
x_{k+1} = x_k − d_k
```

## Caso inicial (N = 2)

```
Q = [[2, 0.5], [0.5, 2]],  x0 = (1, 0)
```

- `∇f(x0) = Q x0 + x0⊙³ = (2, 0.5) + (1, 0) = (3, 0.5)`
- `Hf(x0) = Q + diag(3·1², 3·0²) = [[5, 0.5], [0.5, 2]]`

**1ª iteração — gradiente (α = 0.1):**
`x1 = x0 − 0.1·(3, 0.5) = (0.7, 0.05)`

**1ª iteração — Newton:**
resolver `[[5,0.5],[0.5,2]] d = (3, 0.5)` → `d ≈ (0.5897, 0.1026)`;
`x1 = x0 − d ≈ (0.4103, −0.1026)`.

## Generalização

`Q` tridiagonal `N×N` com `2` na diagonal e `0.5` nas sub/superdiagonais.
Número de condição: `κ(Q) = λmax/λmin`.