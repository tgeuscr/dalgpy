"""Gauge, Pati–Salam / Standard Model, and KO-dimension 6 NCG operators on ``T``.

Generator conventions
---------------------
All Lie-algebra gauge generators in this module (``GM1..GM8``, ``T1L..T3L``,
``T1R..T3R``, ``U1_BL``, ``Y_weak``, ``Q_em``) are **anti-Hermitian**
(``X.ad == -X``), so that the corresponding physical Hermitian observables are
``-i * X`` (i.e., an eigenstate satisfies ``X * psi = i * q * psi`` with real
quantum number ``q``) and finite group elements take the form ``exp(t * X)``.

Internal Standard Model multiplet assignments on ``T`` (32 complex states)
--------------------------------------------------------------------------
With ``PL10 = (1 - Gchir10)/2`` projecting onto ``(lp*mp) ⊕ (lm*mm)`` and
``PR10 = (1 + Gchir10)/2`` projecting onto ``(lm*mp) ⊕ (lp*mm)``:

* Matter (``mp``):
  - ``lp * mp``: ``e_L^-`` (``B-L=-1, T3L=-1/2, T3R=0, Y=-1/2, Q=-1``)
  - ``q1 * lp * mp``: ``nu_L`` (``B-L=-1, T3L=+1/2, T3R=0, Y=-1/2, Q=0``)
  - ``lm * mp``: ``nu_R`` (``B-L=-1, T3L=0, T3R=+1/2, Y=0, Q=0``)
  - ``q1 * lm * mp``: ``e_R^-`` (``B-L=-1, T3L=0, T3R=-1/2, Y=-1, Q=-1``)
  - ``{lp, q1*lp} * e_c * mp`` (``c ∈ {1, 2, 4}``): ``(d_L^c, u_L^c)``
  - ``{lm, q1*lm} * e_c * mp`` (``c ∈ {1, 2, 4}``): ``(u_R^c, d_R^c)``
* Antimatter (``mm``): exact ``CP``-conjugates obtained via ``KC``
  (e.g., ``lm * mm = e_R^+``, ``q1 * lm * mm = nubar_R``, ``lp * mm = nubar_L``,
  ``q1 * lp * mm = e_L^+``).

Discrete symmetries (``KC``, ``G0``, ``C4``, ``JF``)
----------------------------------------------------
* ``KC`` (``κ_C``, ``C``-antilinear) acts as **pure charge-reversing Standard
  Model ``CP``** on ``H_F = T``: it reverses every physical charge
  (``B-L``, ``T3L``, ``T3R``, ``Y``, ``Q_em``, color weights ``GM7, GM8``) as
  well as chirality ``gammaF``.
* ``C4 = KC * L(q1)`` composes ``KC`` with the **weak-isospin ``π``-rotation**
  ``L(q1) = exp(π (T1L + T1R))`` (swapping ``ν <-> e`` and ``u <-> d``).
* ``G0 = -L(q1) * R(q1)`` acts on 4D Dirac spinors as parity ``γ^0`` (swapping
  ``lp <-> lm`` while preserving the spinor doublet slot); on ``H_F`` it flips
  ``gammaF`` and exchanges ``T3L <-> -T3R`` without acting on ``O`` (so it
  preserves ``B-L`` and ``SU(3)_c``). Composing ``G0 * C4 = R(q1) * KC`` yields
  chirality-preserving charge conjugation reversing ``Q_em``, ``B-L``, and color.
* ``JF = -R(q3) * L(q1) * KC`` and ``gammaF = -i * JWeyl = i * R(q3)`` satisfy
  the KO-dimension 6 spectral-triple signs ``JF^2 = +1`` and
  ``JF * gammaF = -gammaF * JF`` (and ``JF == G11 = Gchir10 * C10``).
"""

from __future__ import annotations

from typing import Any

from sympy import I as i, cos, sin, sqrt, sympify

from .algebras import lm, lp, mm, mp, q1, q2, q3, e7
from .clifford import Gchir10, JWeyl
from .operators import KC, L, OP, R, outerT

# ===========================================================================
# SU(3)_c ⊂ G_2 = Aut(O) fixing e7
# ===========================================================================

GM1, GM2, GM3, GM4, GM5, GM6, GM7, GM8 = OP.gellmann()

U8 = ((GM7 + sqrt(3) * GM8) / 2).with_symbol(r"U_8")
U9 = ((-GM7 + sqrt(3) * GM8) / 2).with_symbol(r"U_9")


def _su3_exp(gen: OP, t: Any) -> OP:
    """Closed-form ``exp(t * gen)`` for any generator satisfying ``gen**3 == -gen``."""
    g2 = gen * gen
    return (1 + g2) - cos(t) * g2 + sin(t) * gen


def expGM1(t: Any) -> OP:
    return _su3_exp(GM1, t)


def expGM2(t: Any) -> OP:
    return _su3_exp(GM2, t)


def expGM3(t: Any) -> OP:
    return _su3_exp(GM3, t)


def expGM4(t: Any) -> OP:
    return _su3_exp(GM4, t)


def expGM5(t: Any) -> OP:
    return _su3_exp(GM5, t)


def expGM6(t: Any) -> OP:
    return _su3_exp(GM6, t)


def expGM7(t: Any) -> OP:
    return _su3_exp(GM7, t)


def expU8(t: Any) -> OP:
    return _su3_exp(U8, t)


def expU9(t: Any) -> OP:
    return _su3_exp(U9, t)


def expGM8(t: Any) -> OP:
    return expU8(t / sqrt(3)) * expU9(t / sqrt(3))


# ===========================================================================
# Pati–Salam SU(2)_L × SU(2)_R × U(1)_{B-L} and Standard Model Electroweak
# ===========================================================================

_P_SU2L = (1 - Gchir10) / 2  # projects onto (lp*mp) ⊕ (lm*mm)
_P_SU2R = (1 + Gchir10) / 2  # projects onto (lm*mp) ⊕ (lp*mm)

T1L = (L(q1) * _P_SU2L / 2).with_symbol(r"T_{1L}")
T2L = (L(q2) * _P_SU2L / 2).with_symbol(r"T_{2L}")
T3L = (L(q3) * _P_SU2L / 2).with_symbol(r"T_{3L}")

T1R = (L(q1) * _P_SU2R / 2).with_symbol(r"T_{1R}")
T2R = (L(q2) * _P_SU2R / 2).with_symbol(r"T_{2R}")
T3R = (L(q3) * _P_SU2R / 2).with_symbol(r"T_{3R}")

U1_BL = ((2 * L(e7) + R(e7)) / 3).with_symbol(r"U_{1,B-L}")
Y_weak = (T3R + U1_BL / 2).with_symbol(r"Y_W")
Q_em = (T3L + Y_weak).with_symbol(r"Q_{\mathrm{em}}")

# Right-handed sterile neutrino subspace {nu_R = lm*mp, nu_R^c = lp*mm}
P_nuR = (outerT(lm * mp, lm * mp) + outerT(lp * mm, lp * mm)).with_symbol(r"P_{\nu_R}")


def M_maj_nuR(m_re: Any = 1, m_im: Any = 0) -> OP:
    """Right-handed neutrino Majorana mass operator on ``End_R(T)``.

    Defined as the ``R``-linear, ``C``-antilinear, ``R``-self-adjoint operator::

        M_maj_nuR(m_re, m_im) = (m_re + i * m_im) * KC * P_nuR

    For real ``m_re, m_im``, it satisfies ``M.ad == M``,
    ``M**2 == (m_re**2 + m_im**2) * P_nuR``, ``{M, gammaF} == 0``, commutes with
    all unbroken Standard Model gauge generators ``SU(3)_c × SU(2)_L × U(1)_Y``,
    and violates ``B - L`` by ``|Δ(B - L)| = 2``.
    """
    mr, mi = sympify(m_re), sympify(m_im)
    return ((mr + i * mi) * KC * P_nuR).with_symbol(r"M_{\mathrm{Maj},\nu_R}")


# ===========================================================================
# Finite KO-Dimension 6 Spectral-Triple Operators on H_F = T
# ===========================================================================

#: Finite KO-dimension 6 internal grading ``γ_F = -i * JWeyl = i * R(q3)``.
#: Satisfies ``gammaF^2 = +1``, ``gammaF.ad == gammaF``, and
#: ``JF * gammaF == -gammaF * JF``.
gammaF = (-i * JWeyl).with_symbol(r"\gamma_F")

#: Finite KO-dimension 6 real structure ``J_F = -R(q3) * L(q1) * KC``.
#: Satisfies ``JF^2 = +1``, ``JF.ad == JF``, ``JF * gammaF == -gammaF * JF``,
#: and coincides with ``G11 = Gchir10 * C10``.
#: Note: Because ``JF = i * gammaF * C4`` carries the weak-isospin ``π``-rotation
#: ``L(q1)`` (as does ``C4``), pure charge-reversing Standard Model ``CP`` on
#: ``H_F`` is implemented by ``KC`` (while ``G0`` implements 4D parity ``γ^0``
#: and ``G0 * C4`` implements chirality-preserving charge conjugation ``C``).
JF = (-R(q3) * L(q1) * KC).with_symbol(r"J_F")
