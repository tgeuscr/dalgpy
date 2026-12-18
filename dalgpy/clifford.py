"""Clifford algebra hierarchy ``Cl(1, 3) ⊂ Cl(1, 9) ⊂ Cl(2, 10) ≅ End_R(T)``.

Conventions
-----------
* **Metric signature**: ``η = diag(+1, -1, ..., -1, +1) = diag(+1, -1^10, +1)``
  so that ``{Γ^A, Γ^B} = 2 η^{AB}`` for ``A, B ∈ {0, ..., 11}``:
  - ``G0``: timelike (``G0^2 = +1``)
  - ``G1..G3``: 3D spatial gammas (``G_k^2 = -1``)
  - ``G4..G9``: 6D internal octonionic gammas generating ``Spin(6) ≅ SU(4)_PS``
    (``G_a^2 = -1``)
  - ``G10 = Gchir10 * L(i)``: 10th spacelike gamma (``G10^2 = -1``)
  - ``G11 = Gchir10 * C10``: 2nd timelike gamma (``G11^2 = +1``, coincides with
    the KO-dimension 6 real structure ``JF = -R(q3) * L(q1) * KC``)

  Note: Because ``Gchir10 = R(q3) * R(e7)`` and ``C10 = KC * L(q1) * R(e7)``
  commute and both square to ``+1``, ``(Gchir10 * C10)^2 = +1`` (timelike)
  while ``(Gchir10 * L(i))^2 = -1`` (spacelike). Placing the spacelike generator
  at ``G10`` and the timelike generator at ``G11`` yields the canonical
  ``η = diag(+1, -1^10, +1)`` signature directly.
"""

from __future__ import annotations

from typing import Any

from sympy import I as i, cos, cosh, sin, sinh, sqrt

from .algebras import e1, e2, e3, e4, e5, e6, e7, q1, q3
from .operators import KC, L, OP, R

# ===========================================================================
# 4D Spacetime Cl(1, 3)
# ===========================================================================

G0, G1, G2, G3 = OP.gamma_basis()


def expG01(t: Any) -> OP:
    """Lorentz boost in the ``(0, 1)`` plane: ``cosh(t) + sinh(t) * G0 * G1``."""
    return cosh(t) + sinh(t) * G0 * G1


def expG02(t: Any) -> OP:
    """Lorentz boost in the ``(0, 2)`` plane: ``cosh(t) + sinh(t) * G0 * G2``."""
    return cosh(t) + sinh(t) * G0 * G2


def expG03(t: Any) -> OP:
    """Lorentz boost in the ``(0, 3)`` plane: ``cosh(t) + sinh(t) * G0 * G3``."""
    return cosh(t) + sinh(t) * G0 * G3


def expG12(t: Any) -> OP:
    """Spatial rotation in the ``(1, 2)`` plane: ``cos(t) + sin(t) * G1 * G2``."""
    return cos(t) + sin(t) * G1 * G2


def expG23(t: Any) -> OP:
    """Spatial rotation in the ``(2, 3)`` plane: ``cos(t) + sin(t) * G2 * G3``."""
    return cos(t) + sin(t) * G2 * G3


def expG31(t: Any) -> OP:
    """Spatial rotation in the ``(3, 1)`` plane: ``cos(t) + sin(t) * G3 * G1``."""
    return cos(t) + sin(t) * G3 * G1


# Newman–Penrose null tetrad: {G_l, G_n} = +2, {G_m, G_mbar} = -2, all squares 0
G_l = ((G0 + G3) / sqrt(2)).with_symbol(r"\gamma^\ell")
G_n = ((G0 - G3) / sqrt(2)).with_symbol(r"\gamma^n")
G_m = ((G1 + i * G2) / sqrt(2)).with_symbol(r"\gamma^m")
G_mbar = ((G1 - i * G2) / sqrt(2)).with_symbol(r"\gamma^{\bar{m}}")

# Light-cone projectors: P_lc_good = G_n * G_l / 2 = (1 + G0*G3)/2, P_lc_bad = G_l * G_n / 2
P_lc_good = ((1 + G0 * G3) / 2).with_symbol(r"P_{\mathrm{good}}")
P_lc_bad = ((1 - G0 * G3) / 2).with_symbol(r"P_{\mathrm{bad}}")

# 4D chirality, Weyl complex structure, and 4D charge conjugation
Gchir4 = (i * R(q3)).with_symbol(r"\gamma_5")
JWeyl = (-R(q3)).with_symbol(r"J_{\mathrm{Weyl}}")

#: 4D Majorana/charge conjugation operator ``C4 = KC * L(q1)`` (``C4^2 = -1``).
#: Commutes with ``G0..G3``. On the internal Standard Model space ``H_F = T``,
#: ``C4`` composes pure charge-reversing ``CP`` (``KC``) with the weak-isospin
#: ``π``-rotation ``L(q1)`` (swapping ``ν <-> e`` and ``u <-> d``).
#: Contrast with ``G0 = -L(q1) * R(q1)`` (which acts as 4D parity ``γ^0`` on
#: Dirac spinors and reverses ``L(q3)`` without acting on ``O``) and ``KC``
#: (pure charge-reversing Standard Model ``CP`` on ``H_F``).
C4 = (KC * L(q1)).with_symbol(r"C_4")

# ===========================================================================
# 6D Internal Octonionic Cl(0, 6) and 10D Cl(1, 9)
# ===========================================================================

G4 = (i * R(e1) * R(e7) * R(q3)).with_symbol(r"\Gamma^4")
G5 = (i * R(e2) * R(e7) * R(q3)).with_symbol(r"\Gamma^5")
G6 = (i * R(e3) * R(e7) * R(q3)).with_symbol(r"\Gamma^6")
G7 = (i * R(e4) * R(e7) * R(q3)).with_symbol(r"\Gamma^7")
G8 = (i * R(e5) * R(e7) * R(q3)).with_symbol(r"\Gamma^8")
G9 = (i * R(e6) * R(e7) * R(q3)).with_symbol(r"\Gamma^9")

Gchir6 = (i * R(e7)).with_symbol(r"\Gamma_{\mathrm{chir},6}")
Gchir10 = (R(q3) * R(e7)).with_symbol(r"\Gamma_{\mathrm{chir},10}")
C10 = (KC * L(q1) * R(e7)).with_symbol(r"C_{10}")

# ===========================================================================
# 12D Conformal Completion Cl(2, 10) ≅ End_R(T)
# ===========================================================================

G10 = (Gchir10 * L(i)).with_symbol(r"\Gamma^{10}")
G11 = (Gchir10 * C10).with_symbol(r"\Gamma^{11}")
Gchir12 = (-Gchir10 * L(i) * C10).with_symbol(r"\Gamma_{\mathrm{chir},12}")

GAMMAS_12: tuple[OP, ...] = (G0, G1, G2, G3, G4, G5, G6, G7, G8, G9, G10, G11)

# Conformal generators of SO(2, 10) (restricts to 4D conformal SO(2, 4) for mu in 0..3)
D_conf = ((G10 * G11) / 2).with_symbol(r"D_{\mathrm{conf}}")


def P_conf(mu: int) -> OP:
    """Conformal translation generator ``P_μ = Γ_μ (Γ^{11} + Γ^{10}) / 2`` for ``μ ∈ 0..9``."""
    if not 0 <= mu <= 9:
        raise ValueError(f"Conformal index mu must be in 0..9, got {mu}")
    return (GAMMAS_12[mu] * (G11 + G10) / 2).with_symbol(rf"P_{{{mu}}}")


def K_conf(mu: int) -> OP:
    """Special conformal generator ``K_μ = -Γ_μ (Γ^{11} - Γ^{10}) / 2`` for ``μ ∈ 0..9``."""
    if not 0 <= mu <= 9:
        raise ValueError(f"Conformal index mu must be in 0..9, got {mu}")
    return (-GAMMAS_12[mu] * (G11 - G10) / 2).with_symbol(rf"K_{{{mu}}}")
