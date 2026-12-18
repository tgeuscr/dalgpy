# `dalgpy`

Authoritative symbolic Python package for Dixon's algebra
$T = \mathbb{R} \otimes \mathbb{C} \otimes \mathbb{H} \otimes \mathbb{O}$
($64_{\mathbb{R}} = 32_{\mathbb{C}}$) and its associative real endomorphism
algebra $\mathrm{End}_{\mathbb{R}}(T) \cong \mathrm{Mat}(64, \mathbb{R}) \cong \mathrm{Cl}(2, 10)$,
built on SymPy.

## Installation

```bash
pip install -e .
```

## Algebraic Hierarchy & Conventions

### 1. Division Algebra Classes (`H`, `P`, `O`, `T`)

| Class | Algebra | Basis / Presentation | Priority |
|---|---|---|---|
| `H` | $\mathbb{C}\otimes\mathbb{H}$ | $(1, \hat{q}_1, \hat{q}_2, \hat{q}_3)$ | `11.0` |
| `P` | $\mathbb{C}\otimes\mathbb{H}$ | Chiral projectors $\lambda_\pm = \frac{1 \pm i\hat{q}_3}{2}$ (`lp`, `lm`) | `11.0` |
| `O` | $\mathbb{C}\otimes\mathbb{O}$ (or $\mathbb{C}\otimes\mathbb{H}\otimes\mathbb{O}$) | $(1, \hat{e}_1, \dots, \hat{e}_7)$ | `12.0` |
| `T` | $\mathbb{R}\otimes\mathbb{C}\otimes\mathbb{H}\otimes\mathbb{O}$ | Witt/Zorn projectors $\mu_\pm = \frac{1 \pm i\hat{e}_7}{2}$ (`mp`, `mm`) | `12.0` |
| `OP` | $\mathrm{End}_{\mathbb{R}}(T) \cong \mathrm{Cl}(2,10)$ | Associative $\mathbb{R}$-linear operators | `13.0` |

- **Quaternion multiplication (`H.qmul`)**:
  $q_1 q_2 = q_3$, $q_2 q_3 = q_1$, $q_3 q_1 = q_2$, $q_k^2 = -1$.
- **Octonion Fano table (`O.omul`)**: oriented Fano triples
  $(1,2,4)$, $(1,5,6)$, $(2,3,5)$, $(4,6,3)$, $(7,2,6)$, $(7,1,3)$, $(7,4,5)$,
  so $e_1 e_2 = e_4$, $e_1 e_3 = e_7$, $e_1 e_5 = e_6$, $e_2 e_3 = e_5$,
  $e_4 e_6 = e_3$, $e_7 e_2 = e_6$, $e_7 e_4 = e_5$, and $e_k^2 = -1$.
- **Non-associativity / non-power-associativity**: `O` over commutative scalars
  is alternative and power-associative, whereas $T = \mathbb{C}\otimes\mathbb{H}\otimes\mathbb{O}$
  is **neither alternative nor power-associative** (in general $(x^2)x \neq x(x^2)$).
  Use `assoc(a, b, c) = (a*b)*c - a*(b*c)` alongside `comm` and `acomm`.

### 2. Constructors on `T`

- `T(h0, h1, ..., h7)`: 8-slot octonionic constructor (slots may be scalars, `H`, or `P`).
- `T(o_elem)`: promote an `O` instance to `T`.
- `T("psi")` / `T.spinor("psi")`: general 32-complex-component element in the
  $(\lambda_\pm, \mu_\pm)$ Dirac/Zorn projector basis.
- `T.zorn(m0, m1, m2, m3, a0, a1, a2, a3)`: explicit Witt/Zorn builder
  $(m_0 + m_1 e_1 + m_2 e_2 + m_3 e_4)\mu_+ + (a_0 + a_1 e_1 + a_2 e_2 + a_3 e_4)\mu_-$.
- `T.components("a")`: 8-slot `H`-component builder `T(H("a^0"), ..., H("a^7"))`.

### 3. Conjugations, Norms, and Inner Products

- **Involutions**: `.cc` (complex), `.qc` (quaternionic), `.oc` (octonionic),
  `.dg` ($x \mapsto \bar{x}_{\mathbb{C}}^{\mathrm{qc}}$), and canonical total
  anti-involution `.ddg` ($x \mapsto \bar{x}_{\mathbb{C}}^{\mathrm{qc}\,\mathrm{oc}}$),
  satisfying $(ab)^{\mathrm{ddg}} = b^{\mathrm{ddg}} a^{\mathrm{ddg}}$ and
  $\langle xa, b \rangle = \langle a, x^{\mathrm{ddg}} b \rangle$ for all $x,a,b \in T$.
- **Norms**:
  - `.hnormsq` / `.hnorm()`: positive-definite Hermitian/Euclidean scalar norm squared
    $\mathrm{inner}(x, x)$, always scalar-valued on `H`, `P`, `O`, `T`.
  - `.normsq` / `.norm()`: Cayley–Dickson bilinear quadratic form ($x x^{\mathrm{qc}}$ on `H`/`P`,
    $x x^{\mathrm{oc}}$ when scalar-valued on `O`/`T`). `.inverse()` raises `ZeroDivisionError`
    on null zero-divisors (`lp`, `mp`, `0`) and `ValueError` when $x x^{\mathrm{oc}}$ is non-scalar.
- **Inner & outer products**:
  - `inner(a, b)` (factor `1`): canonical Euclidean trace form
    (`inner(1, 1) = 1`, `inner(lp, lp) = 1/2`, `inner(lp*mp, lp*mp) = 1/4`).
  - `innerP(a, b) = 2 * inner(a, b)` (factor `2`): matches `(a.d.H * b.d)[0, 0]` on `P`.
  - `innerT(a, b) = 4 * inner(a, b)` (factor `4`): matches `(a.d.H * b.d)[0, 0]` on `T`.
  - `outer`, `outerP`, `outerT`: rank-1 ket-bra operators using the corresponding inner product.

### 4. Spinor Column Orderings

- On `H`/`P`: `.lc = [h0 - i*h3, h1 + i*h2]^T`, `.rc = [h0 + i*h3, h1 - i*h2]^T`, `.d = [lc; rc]`.
- On `O`/`T`:
  - `.matter_projection()` stacks `P(h0 - i*h7).d`, `P(h1 + i*h3).d`, `P(h2 + i*h6).d`, `P(h4 + i*h5).d` (`16×1`: `.lepton` `4×1` + `.quark` `12×1`).
  - `.antimatter_projection()` stacks `P(h0 + i*h7).d`, `P(h1 - i*h3).d`, `P(h2 - i*h6).d`, `P(h4 - i*h5).d` (`16×1`: `.antilepton` `4×1` + `.antiquark` `12×1`).
  - `.d` stacks `[matter_projection; antimatter_projection]` (`32×1`).

### 5. `OP` Matrix Representations & Standard Operator Suite

Every `OP` instance supports `op(psi)` and `op * psi`, exact real-Euclidean
adjoint `op.ad`, `op.matrix_real(space="T"|"O"|"P"|"H")` ($64\times 64$, $16\times 16$,
$8\times 8$, $4\times 4$), `op.matrix_dirac(space="T"|"P")` ($32\times 32$, $4\times 4$
for $\mathbb{C}$-linear operators), and `op.trace(space)`.

- **Fundamental actions & involutions**: `L`, `R`, `eL`, `eR`, `KC` ($\kappa_{\mathbb{C}}$),
  `KQ` ($\kappa_{\mathbb{H}}$), `KO` ($\kappa_{\mathbb{O}}$).
- **Clifford hierarchy $\mathrm{Cl}(1,3) \subset \mathrm{Cl}(1,9) \subset \mathrm{Cl}(2,10)$**:
  - `G0..G3` ($\eta = \mathrm{diag}(+1,-1,-1,-1)$), Lorentz `expG01..expG31`,
    Newman–Penrose `G_l, G_n, G_m, G_mbar`, light-cone projectors `P_lc_good, P_lc_bad`,
    `Gchir4 = i*R(q3)`, `JWeyl = -R(q3)`, `C4 = KC*L(q1)`.
  - `G4..G9 = i*R(e_a)*R(e7)*R(q3)` ($a=1..6$), `Gchir6 = i*R(e7)`,
    `Gchir10 = R(q3)*R(e7)`, `C10 = KC*L(q1)*R(e7)`.
  - Conformal $\mathrm{Cl}(2,10)$ ($\eta = \mathrm{diag}(+1,-1^{10},+1)$):
    `G10 = Gchir10*L(i)` ($G_{10}^2 = -1$), `G11 = Gchir10*C10` ($G_{11}^2 = +1$, coincides with `JF`),
    `Gchir12`, `D_conf`, `P_conf(mu)`, `K_conf(mu)`.
- **Gauge & KO-dimension 6 NCG operators on $H_F = T$**:
  - $\mathrm{SU}(3)_c \subset G_2$ fixing $e_7$: `GM1..GM8`, `U8, U9`, `expGM1..expGM8`, `expU8, expU9`
    (all `GM1..GM8` are pure octonionic associator differences).
  - Pati–Salam / Standard Model (anti-Hermitian generators $X^\dagger = -X$, physical observables $-i X$):
    `T1L, T2L, T3L`, `T1R, T2R, T3R`, `U1_BL = (2*L(e7) + R(e7))/3`,
    `Y_weak = T3R + U1_BL/2`, `Q_em = T3L + Y_weak`, sterile neutrino projector `P_nuR`,
    and $\mathbb{C}$-antilinear Majorana operator `M_maj_nuR(m_re, m_im)`.
  - KO-dimension 6 spectral triple: `JF = -R(q3)*L(q1)*KC`, `gammaF = -i*JWeyl = i*R(q3)`
    ($J_F^2 = +1$, $J_F \gamma_F = -\gamma_F J_F$).

## Testing

```bash
pytest
# or with unittest:
python3 -m unittest discover -s tests && python3 -m unittest dalgpy_test.py
```
