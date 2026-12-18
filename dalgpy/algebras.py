"""Symbolic division algebras H, P (C ⊗ H), O (C ⊗ O), and T (R ⊗ C ⊗ H ⊗ O).

Mathematical conventions
------------------------
* **Quaternions** (``H``): basis ``(1, q1, q2, q3)`` with
  ``q1*q2 = q3``, ``q2*q3 = q1``, ``q3*q1 = q2``, ``q_k**2 = -1``.
* **Complexified quaternions / Dirac spinors** (``P``): chiral projectors
  ``lp = (1 + i*q3)/2``, ``lm = (1 - i*q3)/2``.
* **Octonions** (``O``): basis ``(1, e1..e7)`` with oriented Fano triples
  ``(1,2,4), (1,5,6), (2,3,5), (4,6,3), (7,2,6), (7,1,3), (7,4,5)``
  (so ``e1*e2 = e4``, ``e1*e3 = e7``, ``e1*e5 = e6``, etc.).
* **Dixon's algebra** (``T = R ⊗ C ⊗ H ⊗ O``): Witt/Zorn projectors
  ``mp = (1 + i*e7)/2``, ``mm = (1 - i*e7)/2``.

Note on associativity
---------------------
While ``O`` over commutative scalars (``R`` or ``C``) is alternative and
power-associative, the tensor product ``T = C ⊗ H ⊗ O`` is **neither
alternative nor power-associative** (in general ``(x*x)*x != x*(x*x)`` when
non-commuting ``H`` and non-associating ``O`` components mix).
"""

from __future__ import annotations

from typing import Any, Callable, Iterator, overload

from sympy import (
    Expr as _Expr,
    Function,
    I as i,
    Matrix,
    S as singleton,
    Symbol,
    SympifyError,
    acos,
    cos,
    cosh,
    exp,
    expand,
    ln,
    simplify,
    sin,
    sinh,
    sqrt,
    symarray,
    symbols,
    sympify,
    trigsimp,
)
from sympy.printing.latex import LatexPrinter
from sympy.printing.precedence import PRECEDENCE
from sympy.printing.str import StrPrinter

from ._core import (
    _coeff_repr,
    _coeff_str_repr,
    _extract_sign,
    _format_latex_terms,
    _format_str_terms,
    _is_zero_coeff,
    _neg_expr,
    _normalize_neg_add,
    _register_eq_types,
    _scalar_part,
    _slot_cached_property,
)

_H_LATEX_BASIS = ("", r"\hat{q}_1", r"\hat{q}_2", r"\hat{q}_3")
_H_STR_BASIS = ("", "q1", "q2", "q3")
_P_LATEX_BASIS = (r"\lambda_{+}", r"\lambda_{-}")
_P_STR_BASIS = ("lp", "lm")
_O_LATEX_BASIS = (
    "",
    r"\hat{e}_1",
    r"\hat{e}_2",
    r"\hat{e}_3",
    r"\hat{e}_4",
    r"\hat{e}_5",
    r"\hat{e}_6",
    r"\hat{e}_7",
)
_O_STR_BASIS = ("", "e1", "e2", "e3", "e4", "e5", "e6", "e7")
_T_LATEX_BASIS = (r"\mu_{+}", r"\mu_{-}")
_T_STR_BASIS = ("mp", "mm")


def _safe_sympify_eq(other: Any) -> tuple[bool, Any]:
    """Safely sympify the RHS of ``__eq__``; returns ``(ok, value)``."""
    if other is None or isinstance(other, (str, bytes, list, tuple, dict, set)):
        return False, other
    try:
        return True, sympify(other)
    except (SympifyError, TypeError, ValueError):
        return False, other


_ZERO = singleton.Zero

# Precomputed associative quaternion multiplication table: _HMUL_TABLE[j][k] = (slot, sign)
_HMUL_TABLE: tuple[tuple[tuple[int, int], ...], ...] = (
    ((0, 1), (1, 1), (2, 1), (3, 1)),
    ((1, 1), (0, -1), (3, 1), (2, -1)),
    ((2, 1), (3, -1), (0, -1), (1, 1)),
    ((3, 1), (2, 1), (1, -1), (0, -1)),
)

# Precomputed non-associative octonion Fano multiplication table: _OMUL_TABLE[j][k] = (slot, sign)
# Matches O.omul exactly: e1*e2=e4, e1*e3=e7, e1*e5=e6, e2*e3=e5, e4*e6=e3, e7*e2=e6, e7*e4=e5
_OMUL_TABLE: tuple[tuple[tuple[int, int], ...], ...] = (
    ((0, 1), (1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (6, 1), (7, 1)),
    ((1, 1), (0, -1), (4, 1), (7, 1), (2, -1), (6, 1), (5, -1), (3, -1)),
    ((2, 1), (4, -1), (0, -1), (5, 1), (1, 1), (3, -1), (7, 1), (6, -1)),
    ((3, 1), (7, -1), (5, -1), (0, -1), (6, 1), (2, 1), (4, -1), (1, 1)),
    ((4, 1), (2, 1), (1, -1), (6, -1), (0, -1), (7, 1), (3, 1), (5, -1)),
    ((5, 1), (6, -1), (3, 1), (2, -1), (7, -1), (0, -1), (1, 1), (4, 1)),
    ((6, 1), (5, 1), (7, -1), (4, 1), (3, -1), (1, -1), (0, -1), (2, 1)),
    ((7, 1), (3, 1), (6, 1), (1, -1), (5, 1), (4, -1), (2, -1), (0, -1)),
)


def _norm_slot(c: Any) -> Any:
    if c is _ZERO or c == 0 and isinstance(c, int):
        return _ZERO
    return _normalize_neg_add(sympify(c))


def _clean_spinor_entry(expr: Any) -> Any:
    """Fast canonicalization for spinor components: expand polynomials, simplify trig/hyp."""
    expanded = expand(expr)
    if expanded.has(sin, cos, sinh, cosh):
        return simplify(expanded)
    return expanded


# ===========================================================================
# H: Quaternions (over C)
# ===========================================================================


class H(_Expr):
    """Complexified quaternion algebra ``C ⊗ H`` in the standard basis ``(1, q1, q2, q3)``."""

    __slots__ = ("_h0", "_h1", "_h2", "_h3", "_normsq", "_hnormsq", "__weakref__")

    _op_priority = 11.0
    _is_dalg_element = True

    is_Sequence = False
    _iterable = False
    __iterable__ = False

    # ---------Construction-----------------------------------------
    def __new__(cls, h0: Any = 0, h1: Any = 0, h2: Any = 0, h3: Any = 0) -> H:
        if isinstance(h0, str) and (h1 == 0 and h2 == 0 and h3 == 0):
            return cls(*H.coeffs(h0))

        if isinstance(h0, H) and (h1 == 0 and h2 == 0 and h3 == 0):
            _h0, _h1, _h2, _h3 = h0
            obj = _Expr.__new__(cls, _h0, _h1, _h2, _h3)
            obj._h0 = _h0
            obj._h1 = _h1
            obj._h2 = _h2
            obj._h3 = _h3
            return obj

        c0, c1, c2, c3 = (_norm_slot(c) for c in (h0, h1, h2, h3))
        if any(isinstance(c, (H, O)) for c in (c0, c1, c2, c3)):
            raise ValueError(
                "H coefficients cannot be division-algebra elements (except copying a single H)"
            )
        obj = _Expr.__new__(cls, c0, c1, c2, c3)
        obj._h0 = c0
        obj._h1 = c1
        obj._h2 = c2
        obj._h3 = c3
        return obj

    @property
    def h0(self) -> Any:
        return self._h0

    @property
    def h1(self) -> Any:
        return self._h1

    @property
    def h2(self) -> Any:
        return self._h2

    @property
    def h3(self) -> Any:
        return self._h3

    def _sympy_(self) -> H:
        return self

    # ---------Algebraic properties---------------------------------
    @property
    def is_commutative(self) -> bool:
        return False

    @property
    def is_associative(self) -> bool:
        return True

    @property
    def is_number(self) -> bool:
        return True

    # ---------Binary magic methods---------------------------------
    def __add__(self, other: Any) -> Any:
        if getattr(other, "is_operator", False):
            return NotImplemented
        other = sympify(other)
        if isinstance(other, H):
            return H(*(x + y for x, y in zip(self, other)))
        if isinstance(other, _Expr) and not isinstance(other, O):
            return H(self._h0 + other, *self[1:])
        return NotImplemented

    def __radd__(self, other: Any) -> Any:
        if getattr(other, "is_operator", False):
            return NotImplemented
        other = sympify(other)
        if isinstance(other, H):
            return H(*(x + y for x, y in zip(other, self)))
        if isinstance(other, _Expr) and not isinstance(other, O):
            return H(other + self._h0, *self[1:])
        return NotImplemented

    def __sub__(self, other: Any) -> Any:
        if getattr(other, "is_operator", False):
            return NotImplemented
        other = sympify(other)
        if isinstance(other, H):
            return H(*(x + _neg_expr(y) for x, y in zip(self, other)))
        if isinstance(other, _Expr) and not isinstance(other, O):
            return H(self._h0 + _neg_expr(other), *self[1:])
        return NotImplemented

    def __rsub__(self, other: Any) -> Any:
        if getattr(other, "is_operator", False):
            return NotImplemented
        other = sympify(other)
        if isinstance(other, H):
            return H(*(x + _neg_expr(y) for x, y in zip(other, self)))
        if isinstance(other, _Expr) and not isinstance(other, O):
            return H(other + _neg_expr(self._h0), *(_neg_expr(x) for x in self[1:]))
        return NotImplemented

    def __mul__(self, other: Any) -> Any:
        if getattr(other, "is_operator", False):
            return NotImplemented
        other = sympify(other)
        if isinstance(other, H):
            return H.qmul(self, other)
        if isinstance(other, _Expr) and not isinstance(other, O):
            return H(*(x * other for x in self))
        return NotImplemented

    def __rmul__(self, other: Any) -> Any:
        if getattr(other, "is_operator", False):
            return NotImplemented
        other = sympify(other)
        if isinstance(other, H):
            return H.qmul(other, self)
        if isinstance(other, _Expr) and not isinstance(other, O):
            return H(*(other * x for x in self))
        return NotImplemented

    def __truediv__(self, other: Any) -> Any:
        if getattr(other, "is_operator", False):
            return NotImplemented
        other = sympify(other)
        return self * other**-1

    def __rtruediv__(self, other: Any) -> Any:
        if getattr(other, "is_operator", False):
            return NotImplemented
        other = sympify(other)
        return other * self**-1

    def __pow__(self, other: Any) -> Any:
        q = self
        n = sympify(other)
        if not n.is_Integer:
            return NotImplemented
        if n == 0:
            return H(1)
        residue: Any = None
        if n < 0:
            q, n = q.inverse(), -n
        while n > 0:
            if n % 2 == 1:
                residue = q if residue is None else q * residue
            n = n // 2
            if n > 0:
                q = q * q
        return residue

    def __eq__(self, other: Any) -> Any:
        if getattr(other, "is_operator", False):
            return NotImplemented
        ok, other = _safe_sympify_eq(other)
        if not ok:
            return False
        if isinstance(other, H):
            return all(x == y or expand(x) == expand(y) for x, y in zip(self, other))
        if isinstance(other, _Expr) and not isinstance(other, O):
            return self.is_scalar and (self._h0 == other or expand(self._h0) == expand(other))
        return NotImplemented

    # ---------Unary magic methods----------------------------------
    def __neg__(self) -> H:
        return H(*(_neg_expr(x) for x in self))

    def __bool__(self) -> bool:
        return any(x != 0 and expand(x) != 0 for x in self)

    # ---------Iteration, indexing, call, diff, expand/simplify-----
    def __iter__(self) -> Iterator[Any]:
        return iter((self._h0, self._h1, self._h2, self._h3))

    @overload
    def __getitem__(self, index: int) -> Any: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[Any, ...]: ...

    def __getitem__(self, index: int | slice) -> Any:
        return (self._h0, self._h1, self._h2, self._h3)[index]

    def __call__(self, *x: Any) -> H:
        return H(*(H._call_term(c, *x) for c in self))

    @staticmethod
    def _call_term(term: Any, *x: Any) -> Any:
        return term.replace(
            lambda t: t.is_Symbol,
            lambda t: (
                Function(str(t), commutative=False)(*x)
                if t.is_commutative is False
                else Function(str(t), complex=True)(*x)
            ),
        )

    def _hashable_content(self) -> tuple[Any, ...]:
        return (self._h0, self._h1, self._h2, self._h3)

    __hash__ = _Expr.__hash__

    def diff(self, *syms: Any, **kwargs: Any) -> H:
        if not syms:
            raise TypeError("diff() missing symbols to differentiate with")
        return H(*(x.diff(*syms, **kwargs) for x in self))

    def expand(self, **hints: Any) -> H:
        """Expand all slot coefficients while preserving the ``H`` (or ``P``) type."""
        return type(self)(*(expand(x, **hints) for x in self))

    def _eval_simplify(self, **kwargs: Any) -> H:
        return type(self)(*(simplify(x, **kwargs) for x in self))

    def simplify(self, **kwargs: Any) -> H:
        """Simplify all slot coefficients while preserving the ``H`` (or ``P``) type."""
        return self._eval_simplify(**kwargs)

    # ---------Conjugations-----------------------------------------
    @property
    def qc(self) -> H:
        """Quaternionic conjugation: ``(h0, h1, h2, h3) -> (h0, -h1, -h2, -h3)``."""
        return H(self._h0, *(_neg_expr(x) for x in self[1:]))

    @property
    def cc(self) -> H:
        """Complex conjugation acting on all complex scalar coefficients."""
        return H(*(x.conjugate() for x in self))

    @property
    def oc(self) -> H:
        """Octonionic conjugation (identity on ``H``)."""
        return self

    @property
    def dg(self) -> H:
        """Hermitian involution ``x -> (x.cc).qc`` on ``C ⊗ H``."""
        return self.cc.qc

    @property
    def ddg(self) -> H:
        """Total involution on ``T`` (reduces to ``.dg`` on ``C ⊗ H``)."""
        return self.dg

    def conjugate(self) -> H:
        return self.cc

    def conj(self) -> H:
        return self.cc

    @property
    def re(self) -> Any:
        return self._h0

    @property
    def im(self) -> H:
        return H(0, *self[1:])

    # ---------Exponential and log----------------------------------
    def exp(self) -> Any:
        vector_norm = self.im.norm()
        if vector_norm.is_zero:
            return exp(self._h0)
        return exp(self._h0) * H(
            cos(vector_norm), *(x * sin(vector_norm) / vector_norm for x in self[1:])
        )

    def log(self) -> Any:
        vector_norm = self.im.norm()
        if vector_norm.is_zero:
            return ln(self._h0)
        norm = self.norm()
        return H(ln(norm), *(x * acos(self._h0 / norm) / vector_norm for x in self[1:]))

    # ---------Norms and inverse------------------------------------
    @_slot_cached_property("_hnormsq")
    def hnormsq(self) -> Any:
        """Positive-definite Hermitian / Euclidean scalar norm squared ``sum(|h_k|^2)``."""
        return expand(sum(x.conjugate() * x for x in self))

    def hnorm(self) -> Any:
        """Positive-definite Euclidean norm ``sqrt(self.hnormsq)``."""
        return sqrt(self.hnormsq)

    @_slot_cached_property("_normsq")
    def normsq(self) -> Any:
        """Cayley–Dickson bilinear quadratic form ``x * x.qc = h0^2 + h1^2 + h2^2 + h3^2``."""
        return trigsimp(sum(x**2 for x in self))

    def norm(self) -> Any:
        return sqrt(self.normsq)

    def inverse(self) -> H:
        """Multiplicative inverse ``x.qc / x.normsq``; raises ``ZeroDivisionError`` on null divisors."""
        if self.is_scalar:
            if expand(self._h0) == 0:
                raise ZeroDivisionError(
                    "Cannot compute inverse of a null / zero-divisor element (normsq == 0)"
                )
            return H(1 / self._h0)
        ns = self.normsq
        if expand(ns) == 0:
            raise ZeroDivisionError(
                "Cannot compute inverse of a null / zero-divisor element (normsq == 0)"
            )
        return self.qc / ns

    def normed(self) -> H:
        return self / self.norm()

    @property
    def n(self) -> H:
        return self.normed()

    # ---------Helpers----------------------------------------------
    @property
    def is_add(self) -> bool:
        return sum(1 for coeff in self if not _is_zero_coeff(coeff)) > 1

    @property
    def is_leading_neg(self) -> bool:
        for coeff in self:
            if not _is_zero_coeff(coeff):
                return _extract_sign(coeff)[1]
        return False

    @property
    def precedence(self) -> int:
        return PRECEDENCE["Add"] if (self.is_add or self.is_leading_neg) else PRECEDENCE["Mul"]

    @property
    def is_scalar(self) -> bool:
        return all(expand(x) == 0 for x in self[1:])

    @property
    def is_imaginary(self) -> bool:
        return expand(self._h0) == 0 if self else False

    @staticmethod
    def qmul(a: H, b: H) -> H:
        """Associative quaternion product on ``C ⊗ H``."""
        if not isinstance(a, H) or not isinstance(b, H):
            raise TypeError("qmul requires H inputs")
        nz_a = [(j, c) for j, c in enumerate(a) if c is not _ZERO]
        nz_b = [(k, c) for k, c in enumerate(b) if c is not _ZERO]
        if not nz_a or not nz_b:
            return H(0, 0, 0, 0)
        acc: list[Any] = [_ZERO, _ZERO, _ZERO, _ZERO]
        for j, aj in nz_a:
            row = _HMUL_TABLE[j]
            for k, bk in nz_b:
                slot, sign = row[k]
                term = aj * bk
                if sign < 0:
                    term = _neg_expr(term)
                acc[slot] = term if acc[slot] is _ZERO else acc[slot] + term
        return H(*acc)

    # ---------Plain-text & LaTeX pretty printing-------------------
    @staticmethod
    def coeff_repr_complex(coeff: Any, printer: LatexPrinter) -> tuple[Any, Any, Any]:
        return _coeff_repr(coeff, printer)

    @staticmethod
    def pprint(coefficients: tuple[tuple[Any, Any, Any], ...]) -> str:
        return _format_latex_terms(coefficients, _H_LATEX_BASIS)

    def _latex(self, printer: LatexPrinter) -> str:
        coefficients = tuple(_coeff_repr(x, printer) for x in self)
        return _format_latex_terms(coefficients, _H_LATEX_BASIS)

    def _repr_latex_(self) -> str:
        return rf"$\displaystyle {self._latex(LatexPrinter())}$"

    def _sympystr(self, printer: StrPrinter) -> str:
        coefficients = tuple(_coeff_str_repr(x, printer) for x in self)
        return _format_str_terms(coefficients, _H_STR_BASIS)

    def __str__(self) -> str:
        return self._sympystr(StrPrinter())

    def __repr__(self) -> str:
        return self.__str__()

    # ---------Matrix representations-------------------------------
    def lmatrix(self) -> Matrix:
        h0, h1, h2, h3 = self
        return Matrix(
            (
                (h0, -h1, -h2, -h3),
                (h1, h0, -h3, h2),
                (h2, h3, h0, -h1),
                (h3, -h2, h1, h0),
            )
        )

    @property
    def lm(self) -> Matrix:
        return self.lmatrix()

    def rmatrix(self) -> Matrix:
        h0, h1, h2, h3 = self
        return Matrix(
            (
                (h0, -h1, -h2, -h3),
                (h1, h0, h3, -h2),
                (h2, -h3, h0, h1),
                (h3, h2, -h1, h0),
            )
        )

    @property
    def rm(self) -> Matrix:
        return self.rmatrix()

    def vector(self) -> Matrix:
        return Matrix(4, 1, list(self))

    @property
    def v(self) -> Matrix:
        return self.vector()

    def cmatrix(self) -> Matrix:
        return Matrix(
            (
                (self._h0 - i * self._h3, -self._h1 + i * self._h2),
                (self._h1 + i * self._h2, self._h0 + i * self._h3),
            )
        )

    @property
    def cm(self) -> Matrix:
        return self.cmatrix()

    @property
    def lc(self) -> Matrix:
        return Matrix(
            (
                _clean_spinor_entry(self._h0 - i * self._h3),
                _clean_spinor_entry(self._h1 + i * self._h2),
            )
        )

    @property
    def rc(self) -> Matrix:
        return Matrix(
            (
                _clean_spinor_entry(self._h0 + i * self._h3),
                _clean_spinor_entry(self._h1 - i * self._h2),
            )
        )

    def dirac(self) -> Matrix:
        return Matrix(
            (
                _clean_spinor_entry(self._h0 - i * self._h3),
                _clean_spinor_entry(self._h1 + i * self._h2),
                _clean_spinor_entry(self._h0 + i * self._h3),
                _clean_spinor_entry(self._h1 - i * self._h2),
            )
        )

    @property
    def d(self) -> Matrix:
        return self.dirac()

    @property
    def L(self) -> Matrix:
        return LMQ(self)

    @property
    def R(self) -> Matrix:
        return RMQ(self)

    # ---------Misc-------------------------------------------------
    @staticmethod
    def basis() -> tuple[H, H, H]:
        return H(0, 1, 0, 0), H(0, 0, 1, 0), H(0, 0, 0, 1)

    @staticmethod
    def coeffs(string: str) -> tuple[Any, ...]:
        return tuple(symarray(string, 4, complex=True))

    @staticmethod
    def coeffs_real(string: str) -> tuple[Any, ...]:
        return tuple(symarray(string, 4, real=True))

    @staticmethod
    def icoords(string: str) -> tuple[Any, Any, Any, Any]:
        x0, x1, x2, x3 = H.coeffs_real(string)
        return x0, -i * x1, -i * x2, -i * x3


# ===========================================================================
# P: Complexified Quaternions in Chiral Projector Basis (lp, lm)
# ===========================================================================


def _promote_result_to_P(method: Callable[..., Any]) -> Callable[..., Any]:
    def wrapper(self: Any, other: Any) -> Any:
        result = method(self, other)
        return P._maybe_promote(result, self, other)

    return wrapper


class P(H):
    """Complexified quaternions ``C ⊗ H`` rendered in the chiral projector basis ``(lp, lm)``."""

    # ---------Construction-----------------------------------------
    def __new__(cls, h0: Any = 0, h1: Any = 0, h2: Any = 0, h3: Any = 0) -> P:
        if isinstance(h0, str):
            if h1 == 0 and h2 == 0 and h3 == 0:
                qLp, qLm = symbols(rf"{h0}_L^{{+}} {h0}_L^{{-}}", complex=True)
                qRp, qRm = symbols(rf"{h0}_R^{{+}} {h0}_R^{{-}}", complex=True)
                q1_b, _, _ = H.basis()
                lp_b, lm_b = P.projectors()
                return (qLp + qLm * q1_b) * lp_b + (qRp + qRm * q1_b) * lm_b
            if isinstance(h1, str) and (h2 == 0 and h3 == 0):
                qLp, qLm = symbols(rf"{h0}^{{+}} {h0}^{{-}}", complex=True)
                qRp, qRm = symbols(rf"{h1}^{{+}} {h1}^{{-}}", complex=True)
                q1_b, _, _ = H.basis()
                lp_b, lm_b = P.projectors()
                return (qLp + qLm * q1_b) * lp_b + (qRp + qRm * q1_b) * lm_b
        return super().__new__(cls, h0, h1, h2, h3)  # type: ignore[return-value]

    # ---------Magic methods----------------------------------------
    @_promote_result_to_P
    def __add__(self, other: Any) -> Any:
        return super().__add__(other)

    @_promote_result_to_P
    def __radd__(self, other: Any) -> Any:
        return super().__radd__(other)

    @_promote_result_to_P
    def __sub__(self, other: Any) -> Any:
        return super().__sub__(other)

    @_promote_result_to_P
    def __rsub__(self, other: Any) -> Any:
        return super().__rsub__(other)

    @_promote_result_to_P
    def __mul__(self, other: Any) -> Any:
        return super().__mul__(other)

    @_promote_result_to_P
    def __rmul__(self, other: Any) -> Any:
        return super().__rmul__(other)

    @_promote_result_to_P
    def __truediv__(self, other: Any) -> Any:
        return super().__truediv__(other)

    @_promote_result_to_P
    def __rtruediv__(self, other: Any) -> Any:
        return super().__rtruediv__(other)

    @_promote_result_to_P
    def __pow__(self, n: Any) -> Any:
        return super().__pow__(n)

    def __neg__(self) -> P:
        return P(super().__neg__())

    def __call__(self, *x: Any) -> P:
        return P(super().__call__(*x))

    def exp(self) -> Any:
        res = super().exp()
        return P(res) if isinstance(res, H) else res

    def log(self) -> Any:
        res = super().log()
        return P(res) if isinstance(res, H) else res

    def inverse(self) -> P:
        return P(super().inverse())

    def normed(self) -> P:
        return P(super().normed())

    @property
    def qc(self) -> P:
        return P(super().qc)

    @property
    def cc(self) -> P:
        return P(super().cc)

    @property
    def oc(self) -> P:
        return P(super().oc)

    @property
    def dg(self) -> P:
        return P(super().dg)

    @property
    def ddg(self) -> P:
        return self.dg

    def conjugate(self) -> P:
        return self.cc

    def conj(self) -> P:
        return self.cc

    def diff(self, *syms: Any, **kwargs: Any) -> P:
        return P(super().diff(*syms, **kwargs))

    # ---------Helpers----------------------------------------------
    def _chiral_parts(self) -> tuple[H, H]:
        qL = H(expand(self._h0 - i * self._h3), expand(self._h1 + i * self._h2), 0, 0)
        qR = H(expand(self._h0 + i * self._h3), expand(self._h1 - i * self._h2), 0, 0)
        return qL, qR

    @property
    def is_add(self) -> bool:
        qL, qR = self._chiral_parts()
        return bool(qL) and bool(qR)

    @property
    def is_leading_neg(self) -> bool:
        for coeff in (
            expand(self._h0 - i * self._h3),
            expand(self._h1 + i * self._h2),
            expand(self._h0 + i * self._h3),
            expand(self._h1 - i * self._h2),
        ):
            if not _is_zero_coeff(coeff):
                return _extract_sign(coeff)[1]
        return False

    # ---------Plain-text & LaTeX pretty printing-------------------
    def _latex(self, printer: LatexPrinter) -> str:
        return P.latexP(self, printer)

    def _repr_latex_(self) -> str:
        return rf"$\displaystyle {self._latex(LatexPrinter())}$"

    @staticmethod
    def latexP(q: H, printer: LatexPrinter) -> str:
        qL = H(expand(q.h0 - i * q.h3), expand(q.h1 + i * q.h2), 0, 0)
        qR = H(expand(q.h0 + i * q.h3), expand(q.h1 - i * q.h2), 0, 0)
        if not (qL or qR):
            return "0"
        qL_cur, qL_isneg = _extract_sign(qL, printer)
        qR_cur, qR_isneg = _extract_sign(qR, printer)
        coefficients = (
            (printer._print(qL_cur), qL_isneg, qL_cur.is_add) if qL_cur is not None else (0, 0, 0),
            (printer._print(qR_cur), qR_isneg, qR_cur.is_add) if qR_cur is not None else (0, 0, 0),
        )
        return _format_latex_terms(coefficients, _P_LATEX_BASIS)

    def _sympystr(self, printer: StrPrinter) -> str:
        qL, qR = self._chiral_parts()
        if not (qL or qR):
            return "0"
        qL_cur, qL_isneg = _extract_sign(qL, printer)
        qR_cur, qR_isneg = _extract_sign(qR, printer)
        coefficients = (
            (printer._print(qL_cur), qL_isneg, qL_cur.is_add) if qL_cur is not None else (0, 0, 0),
            (printer._print(qR_cur), qR_isneg, qR_cur.is_add) if qR_cur is not None else (0, 0, 0),
        )
        return _format_str_terms(coefficients, _P_STR_BASIS)

    # ---------Promotion & projectors-------------------------------
    @staticmethod
    def _maybe_promote(result: Any, *operands: Any) -> Any:
        if isinstance(result, H) and any(isinstance(op, P) for op in operands):
            return P(result)
        return result

    @staticmethod
    def projectors() -> tuple[P, P]:
        return P(1, 0, 0, i) / 2, P(1, 0, 0, -i) / 2


# ===========================================================================
# O: Octonions (over C or C ⊗ H)
# ===========================================================================


class O(_Expr):
    """Octonion algebra ``C ⊗ O`` (and base class for Dixon's algebra ``T = C ⊗ H ⊗ O``).

    Over commutative scalars (``R`` or ``C``), ``O`` is alternative and
    power-associative. When slots contain non-commuting ``H``/``P`` elements,
    ``O`` / ``T`` is neither alternative nor power-associative.
    """

    __slots__ = (
        "_h0",
        "_h1",
        "_h2",
        "_h3",
        "_h4",
        "_h5",
        "_h6",
        "_h7",
        "_normsq",
        "_hnormsq",
        "__weakref__",
    )

    _op_priority = 12.0
    _is_dalg_element = True

    is_Sequence = False
    _iterable = False
    __iterable__ = False

    # ---------Construction-----------------------------------------
    def __new__(
        cls,
        h0: Any = 0,
        h1: Any = 0,
        h2: Any = 0,
        h3: Any = 0,
        h4: Any = 0,
        h5: Any = 0,
        h6: Any = 0,
        h7: Any = 0,
    ) -> O:
        if isinstance(h0, str) and (
            h1 == 0 and h2 == 0 and h3 == 0 and h4 == 0 and h5 == 0 and h6 == 0 and h7 == 0
        ):
            return cls(*O.coeffs(h0))

        if isinstance(h0, O) and (
            h1 == 0 and h2 == 0 and h3 == 0 and h4 == 0 and h5 == 0 and h6 == 0 and h7 == 0
        ):
            _h0, _h1, _h2, _h3, _h4, _h5, _h6, _h7 = h0
            obj = _Expr.__new__(cls, _h0, _h1, _h2, _h3, _h4, _h5, _h6, _h7)
            obj._h0 = _h0
            obj._h1 = _h1
            obj._h2 = _h2
            obj._h3 = _h3
            obj._h4 = _h4
            obj._h5 = _h5
            obj._h6 = _h6
            obj._h7 = _h7
            return obj

        coeffs = tuple(_norm_slot(c) for c in (h0, h1, h2, h3, h4, h5, h6, h7))
        if any(isinstance(c, O) for c in coeffs):
            raise ValueError("O coefficients cannot be O or T elements")
        c0, c1, c2, c3, c4, c5, c6, c7 = coeffs
        obj = _Expr.__new__(cls, c0, c1, c2, c3, c4, c5, c6, c7)
        obj._h0 = c0
        obj._h1 = c1
        obj._h2 = c2
        obj._h3 = c3
        obj._h4 = c4
        obj._h5 = c5
        obj._h6 = c6
        obj._h7 = c7
        return obj

    @property
    def h0(self) -> Any:
        return self._h0

    @property
    def h1(self) -> Any:
        return self._h1

    @property
    def h2(self) -> Any:
        return self._h2

    @property
    def h3(self) -> Any:
        return self._h3

    @property
    def h4(self) -> Any:
        return self._h4

    @property
    def h5(self) -> Any:
        return self._h5

    @property
    def h6(self) -> Any:
        return self._h6

    @property
    def h7(self) -> Any:
        return self._h7

    def _sympy_(self) -> O:
        return self

    # ---------Algebraic properties---------------------------------
    @property
    def is_commutative(self) -> bool:
        return False

    @property
    def is_associative(self) -> bool:
        return False

    @property
    def is_number(self) -> bool:
        return True

    # ---------Binary magic methods---------------------------------
    def __add__(self, other: Any) -> Any:
        if getattr(other, "is_operator", False):
            return NotImplemented
        other = sympify(other)
        if isinstance(other, O):
            return O(*(x + y for x, y in zip(self, other)))
        if isinstance(other, _Expr):
            return O(self._h0 + other, *self[1:])
        return NotImplemented

    def __radd__(self, other: Any) -> Any:
        if getattr(other, "is_operator", False):
            return NotImplemented
        other = sympify(other)
        if isinstance(other, O):
            return O(*(x + y for x, y in zip(other, self)))
        if isinstance(other, _Expr):
            return O(other + self._h0, *self[1:])
        return NotImplemented

    def __sub__(self, other: Any) -> Any:
        if getattr(other, "is_operator", False):
            return NotImplemented
        other = sympify(other)
        if isinstance(other, O):
            return O(*(x + _neg_expr(y) for x, y in zip(self, other)))
        if isinstance(other, _Expr):
            return O(self._h0 + _neg_expr(other), *self[1:])
        return NotImplemented

    def __rsub__(self, other: Any) -> Any:
        if getattr(other, "is_operator", False):
            return NotImplemented
        other = sympify(other)
        if isinstance(other, O):
            return O(*(x + _neg_expr(y) for x, y in zip(other, self)))
        if isinstance(other, _Expr):
            return O(other + _neg_expr(self._h0), *(_neg_expr(x) for x in self[1:]))
        return NotImplemented

    def __mul__(self, other: Any) -> Any:
        if getattr(other, "is_operator", False):
            return NotImplemented
        other = sympify(other)
        if isinstance(other, O):
            return O.omul(self, other)
        if isinstance(other, _Expr):
            return O(*(x * other for x in self))
        return NotImplemented

    def __rmul__(self, other: Any) -> Any:
        if getattr(other, "is_operator", False):
            return NotImplemented
        other = sympify(other)
        if isinstance(other, O):
            return O.omul(other, self)
        if isinstance(other, _Expr):
            return O(*(other * x for x in self))
        return NotImplemented

    def __truediv__(self, other: Any) -> Any:
        if getattr(other, "is_operator", False):
            return NotImplemented
        other = sympify(other)
        return self * other**-1

    def __rtruediv__(self, other: Any) -> Any:
        if getattr(other, "is_operator", False):
            return NotImplemented
        other = sympify(other)
        return other * self**-1

    def __pow__(self, other: Any) -> Any:
        q = self
        n = sympify(other)
        if not n.is_Integer:
            return NotImplemented
        if n == 0:
            return O(1)
        if n < 0:
            q, n = q.inverse(), -n
        if n >= 3 and any(isinstance(c, H) and not c.is_scalar for c in q):
            q2 = q * q
            if q2 * q != q * q2:
                raise ValueError(
                    "Element of T = C ⊗ H ⊗ O is not power-associative "
                    "(x^2 * x != x * x^2); parenthesize products explicitly."
                )
        residue: Any = None
        while n > 0:
            if n % 2 == 1:
                residue = q if residue is None else q * residue
            n = n // 2
            if n > 0:
                q = q * q
        return residue

    def __eq__(self, other: Any) -> Any:
        if getattr(other, "is_operator", False):
            return NotImplemented
        ok, other = _safe_sympify_eq(other)
        if not ok:
            return False
        if isinstance(other, O):
            return all(x == y or expand(x) == expand(y) for x, y in zip(self, other))
        if isinstance(other, _Expr):
            return self.is_scalar and (self._h0 == other or expand(self._h0) == expand(other))
        return NotImplemented

    # ---------Unary magic methods----------------------------------
    def __neg__(self) -> O:
        return O(*(_neg_expr(x) for x in self))

    def __bool__(self) -> bool:
        return any(
            bool(x) if isinstance(x, H) else (x != 0 and expand(x) != 0)
            for x in self
        )

    # ---------Iteration, indexing, call, diff, expand/simplify-----
    def __iter__(self) -> Iterator[Any]:
        return iter(
            (
                self._h0,
                self._h1,
                self._h2,
                self._h3,
                self._h4,
                self._h5,
                self._h6,
                self._h7,
            )
        )

    @overload
    def __getitem__(self, index: int) -> Any: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[Any, ...]: ...

    def __getitem__(self, index: int | slice) -> Any:
        return (
            self._h0,
            self._h1,
            self._h2,
            self._h3,
            self._h4,
            self._h5,
            self._h6,
            self._h7,
        )[index]

    def __call__(self, *x: Any) -> O:
        return O(*(O._call_term(c, *x) for c in self))

    @staticmethod
    def _call_term(term: Any, *x: Any) -> Any:
        if isinstance(term, H):
            return term(*x)
        return term.replace(
            lambda t: t.is_Symbol,
            lambda t: (
                Function(str(t), commutative=False)(*x)
                if t.is_commutative is False
                else Function(str(t), complex=True)(*x)
            ),
        )

    def _hashable_content(self) -> tuple[Any, ...]:
        return (
            self._h0,
            self._h1,
            self._h2,
            self._h3,
            self._h4,
            self._h5,
            self._h6,
            self._h7,
        )

    __hash__ = _Expr.__hash__

    def diff(self, *syms: Any, **kwargs: Any) -> O:
        if not syms:
            raise TypeError("diff() missing symbols to differentiate with")
        return O(*(x.diff(*syms, **kwargs) for x in self))

    def expand(self, **hints: Any) -> O:
        """Expand all slot coefficients while preserving the ``O`` (or ``T``) type."""
        return type(self)(*(expand(x, **hints) for x in self))

    def _eval_simplify(self, **kwargs: Any) -> O:
        return type(self)(*(simplify(x, **kwargs) for x in self))

    def simplify(self, **kwargs: Any) -> O:
        """Simplify all slot coefficients while preserving the ``O`` (or ``T``) type."""
        return self._eval_simplify(**kwargs)

    # ---------Conjugations-----------------------------------------
    @property
    def oc(self) -> O:
        """Octonionic conjugation: ``(h0, h1..h7) -> (h0, -h1..-h7)``."""
        return O(self._h0, *(_neg_expr(x) for x in self[1:]))

    @property
    def qc(self) -> O:
        """Quaternionic conjugation acting on any ``H``/``P`` slot coefficients."""
        return O(*(x.qc if isinstance(x, H) else x for x in self))

    @property
    def cc(self) -> O:
        """Complex conjugation acting on all complex scalar coefficients."""
        return O(*(x.conjugate() for x in self))

    @property
    def dg(self) -> O:
        """Quaternionic + complex involution ``x -> (x.cc).qc`` (leaves ``O`` untouched)."""
        return O(*(x.dg if isinstance(x, H) else x.conjugate() for x in self))

    @property
    def ddg(self) -> O:
        """Canonical total anti-involution on ``T``: ``x -> (x.cc).qc.oc``.

        Satisfies ``(a * b).ddg == b.ddg * a.ddg`` and
        ``inner(x * a, b) == inner(a, x.ddg * b)`` for all ``x, a, b in T``.
        """
        return self.cc.qc.oc

    def conjugate(self) -> O:
        return self.cc

    def conj(self) -> O:
        return self.cc

    @property
    def re(self) -> Any:
        return self._h0

    @property
    def im(self) -> O:
        return O(0, *self[1:])

    # ---------Exponential and log----------------------------------
    def exp(self) -> Any:
        vector_norm = self.im.norm()
        if vector_norm.is_zero:
            return exp(self._h0)
        return exp(self._h0) * O(
            cos(vector_norm), *(x * sin(vector_norm) / vector_norm for x in self[1:])
        )

    def log(self) -> Any:
        vector_norm = self.im.norm()
        if vector_norm.is_zero:
            return ln(self._h0)
        norm = self.norm()
        return O(ln(norm), *(x * acos(self._h0 / norm) / vector_norm for x in self[1:]))

    # ---------Norms and inverse------------------------------------
    @_slot_cached_property("_hnormsq")
    def hnormsq(self) -> Any:
        """Positive-definite Hermitian / Euclidean scalar norm squared ``inner(self, self)``."""
        total = sympify(0)
        for c in self:
            if isinstance(c, H):
                total = total + c.hnormsq
            else:
                total = total + c.conjugate() * c
        return expand(total)

    def hnorm(self) -> Any:
        """Positive-definite Euclidean norm ``sqrt(self.hnormsq)``."""
        return sqrt(self.hnormsq)

    @_slot_cached_property("_normsq")
    def normsq(self) -> Any:
        """Cayley–Dickson bilinear quadratic form ``x * x.oc`` when scalar-valued.

        Always defined on scalar/complex ``O``. For general ``T`` elements with
        non-commuting ``H``/``P`` slots, ``x * x.oc`` is generally non-scalar and
        raises ``ValueError``; use ``.hnormsq`` or ``inner(x, x)`` for the
        positive-definite Euclidean norm squared on ``T``.
        """
        if not any(isinstance(c, H) for c in self):
            return trigsimp(sum(c**2 for c in self))
        prod = self * self.oc
        if prod.is_scalar:
            s = prod._h0
            if not isinstance(s, H) or s.is_scalar:
                return trigsimp(_scalar_part(s))
        raise ValueError(
            "Cayley-Dickson quadratic form x * x.oc is non-scalar for this T element; "
            "use .hnormsq or inner(x, x) for the positive-definite Euclidean norm squared."
        )

    def norm(self) -> Any:
        return sqrt(self.normsq)

    def inverse(self) -> O:
        """Two-sided Cayley–Dickson inverse when defined.

        Raises ``ZeroDivisionError`` for null zero-divisors (e.g. ``mp``, ``lp``),
        and ``ValueError`` for general ``T`` elements whose quadratic form
        ``x * x.oc`` is non-scalar.
        """
        if self.is_scalar:
            if isinstance(self._h0, H):
                return O(self._h0.inverse())
            if expand(self._h0) == 0:
                raise ZeroDivisionError(
                    "Cannot compute inverse of a null / zero-divisor element (normsq == 0)"
                )
            return O(1 / self._h0)
        ns = self.normsq
        if expand(ns) == 0:
            raise ZeroDivisionError(
                "Cannot compute inverse of a null / zero-divisor element (normsq == 0)"
            )
        return self.oc / ns

    def normed(self) -> O:
        return self / self.norm()

    @property
    def n(self) -> O:
        return self.normed()

    # ---------Helpers----------------------------------------------
    @property
    def is_add(self) -> bool:
        return sum(1 for coeff in self if not _is_zero_coeff(coeff)) > 1

    @property
    def is_leading_neg(self) -> bool:
        for coeff in self:
            if not _is_zero_coeff(coeff):
                return _extract_sign(coeff)[1]
        return False

    @property
    def precedence(self) -> int:
        return PRECEDENCE["Add"] if (self.is_add or self.is_leading_neg) else PRECEDENCE["Mul"]

    @property
    def is_scalar(self) -> bool:
        return all(expand(x) == 0 for x in self[1:])

    @property
    def is_imaginary(self) -> bool:
        return expand(self._h0) == 0 if self else False

    @staticmethod
    def omul(a: O, b: O) -> O:
        """Non-associative octonionic product with fixed oriented Fano table."""
        if not isinstance(a, O) or not isinstance(b, O):
            raise TypeError("omul requires O inputs")
        nz_a = [(j, c) for j, c in enumerate(a) if c is not _ZERO]
        nz_b = [(k, c) for k, c in enumerate(b) if c is not _ZERO]
        if not nz_a or not nz_b:
            return O(0, 0, 0, 0, 0, 0, 0, 0)
        acc: list[Any] = [_ZERO, _ZERO, _ZERO, _ZERO, _ZERO, _ZERO, _ZERO, _ZERO]
        for j, aj in nz_a:
            row = _OMUL_TABLE[j]
            for k, bk in nz_b:
                slot, sign = row[k]
                term = aj * bk
                if sign < 0:
                    term = _neg_expr(term)
                acc[slot] = term if acc[slot] is _ZERO else acc[slot] + term
        return O(*acc)

    # ---------Plain-text & LaTeX pretty printing-------------------
    @staticmethod
    def coeff_repr_quaternion(coeff: Any, printer: LatexPrinter) -> tuple[Any, Any, Any]:
        return _coeff_repr(coeff, printer)

    @staticmethod
    def coeff_repr(coeff: Any, printer: LatexPrinter) -> tuple[Any, Any, Any]:
        return _coeff_repr(coeff, printer)

    @staticmethod
    def pprint(coefficients: tuple[tuple[Any, Any, Any], ...]) -> str:
        return _format_latex_terms(coefficients, _O_LATEX_BASIS)

    def _latex(self, printer: LatexPrinter) -> str:
        coefficients = tuple(_coeff_repr(x, printer) for x in self)
        return _format_latex_terms(coefficients, _O_LATEX_BASIS)

    def _repr_latex_(self) -> str:
        return rf"$\displaystyle {self._latex(LatexPrinter())}$"

    def _sympystr(self, printer: StrPrinter) -> str:
        coefficients = tuple(_coeff_str_repr(x, printer) for x in self)
        return _format_str_terms(coefficients, _O_STR_BASIS)

    def __str__(self) -> str:
        return self._sympystr(StrPrinter())

    def __repr__(self) -> str:
        return self.__str__()

    # ---------Matrix & spinor column representations---------------
    def lmatrix(self) -> Matrix:
        h0, h1, h2, h3, h4, h5, h6, h7 = self
        return Matrix(
            (
                (h0, -h1, -h2, -h3, -h4, -h5, -h6, -h7),
                (h1, h0, -h4, -h7, h2, -h6, h5, h3),
                (h2, h4, h0, -h5, -h1, h3, -h7, h6),
                (h3, h7, h5, h0, -h6, -h2, h4, -h1),
                (h4, -h2, h1, h6, h0, -h7, -h3, h5),
                (h5, h6, -h3, h2, h7, h0, -h1, -h4),
                (h6, -h5, h7, -h4, h3, h1, h0, -h2),
                (h7, -h3, -h6, h1, -h5, h4, h2, h0),
            )
        )

    @property
    def lm(self) -> Matrix:
        return self.lmatrix()

    def rmatrix(self) -> Matrix:
        h0, h1, h2, h3, h4, h5, h6, h7 = self
        return Matrix(
            (
                (h0, -h1, -h2, -h3, -h4, -h5, -h6, -h7),
                (h1, h0, h4, h7, -h2, h6, -h5, -h3),
                (h2, -h4, h0, h5, h1, -h3, h7, -h6),
                (h3, -h7, -h5, h0, h6, h2, -h4, h1),
                (h4, h2, -h1, -h6, h0, h7, h3, -h5),
                (h5, -h6, h3, -h2, -h7, h0, h1, h4),
                (h6, h5, -h7, h4, -h3, -h1, h0, h2),
                (h7, h3, h6, -h1, h5, -h4, -h2, h0),
            )
        )

    @property
    def rm(self) -> Matrix:
        return self.rmatrix()

    def vector(self) -> Matrix:
        return Matrix(8, 1, list(self))

    @property
    def v(self) -> Matrix:
        return self.vector()

    def matter_projection(self) -> Matrix:
        return Matrix(
            (
                P(expand(self._h0 - i * self._h7)).d,
                P(expand(self._h1 + i * self._h3)).d,
                P(expand(self._h2 + i * self._h6)).d,
                P(expand(self._h4 + i * self._h5)).d,
            )
        )

    def antimatter_projection(self) -> Matrix:
        return Matrix(
            (
                P(expand(self._h0 + i * self._h7)).d,
                P(expand(self._h1 - i * self._h3)).d,
                P(expand(self._h2 - i * self._h6)).d,
                P(expand(self._h4 - i * self._h5)).d,
            )
        )

    @property
    def lepton(self) -> Matrix:
        return Matrix(self.matter_projection()[:4])

    @property
    def quark(self) -> Matrix:
        return Matrix(self.matter_projection()[4:])

    @property
    def antilepton(self) -> Matrix:
        return Matrix(self.antimatter_projection()[:4])

    @property
    def antiquark(self) -> Matrix:
        return Matrix(self.antimatter_projection()[4:])

    def dirac(self) -> Matrix:
        return Matrix((self.matter_projection(), self.antimatter_projection()))

    @property
    def d(self) -> Matrix:
        return self.dirac()

    # ---------Misc-------------------------------------------------
    @staticmethod
    def basis() -> tuple[O, O, O, O, O, O, O]:
        return (
            O(0, 1, 0, 0, 0, 0, 0, 0),
            O(0, 0, 1, 0, 0, 0, 0, 0),
            O(0, 0, 0, 1, 0, 0, 0, 0),
            O(0, 0, 0, 0, 1, 0, 0, 0),
            O(0, 0, 0, 0, 0, 1, 0, 0),
            O(0, 0, 0, 0, 0, 0, 1, 0),
            O(0, 0, 0, 0, 0, 0, 0, 1),
        )

    @staticmethod
    def coeffs(string: str) -> tuple[Any, ...]:
        return tuple(symarray(string, 8, complex=True))

    @staticmethod
    def coeffs_real(string: str) -> tuple[Any, ...]:
        return tuple(symarray(string, 8, real=True))

    @staticmethod
    def icoords(string: str) -> tuple[Any, ...]:
        x0, x1, x2, x3, x4, x5, x6, x7 = O.coeffs_real(string)
        return x0, -i * x1, -i * x2, -i * x3, -i * x4, -i * x5, -i * x6, -i * x7


# ===========================================================================
# T: Dixon's Algebra R ⊗ C ⊗ H ⊗ O in Witt/Zorn Projector Basis (mp, mm)
# ===========================================================================


def _promote_result_to_T(method: Callable[..., Any]) -> Callable[..., Any]:
    def wrapper(self: Any, other: Any) -> Any:
        result = method(self, other)
        return T._maybe_promote(result, self, other)

    return wrapper


class T(O):
    """Dixon's algebra ``T = R ⊗ C ⊗ H ⊗ O`` (``64_R = 32_C``) in Witt/Zorn projector form.

    Construction
    ------------
    * ``T(h0, h1, ..., h7)``: 8-slot octonionic constructor (slots may be scalars, ``H``, or ``P``).
    * ``T(o_elem)``: promote an ``O`` element to ``T``.
    * ``T("psi")`` or ``T.spinor("psi")``: general 32-complex-component element in the
      ``(lp, lm) × (mp, mm)`` Dirac/Zorn projector basis.
    * ``T("psi", "chi")`` or ``T.spinor("psi", "chi")``: separate matter/antimatter symbol stems.
    * ``T.zorn(m0, m1, m2, m3, a0, a1, a2, a3)``: explicit Zorn-projector builder
      ``(m0 + m1*e1 + m2*e2 + m3*e4)*mp + (a0 + a1*e1 + a2*e2 + a3*e4)*mm``.
    * ``T.components("a")``: 8-slot ``H``-component builder ``T(H("a^0"), ..., H("a^7"))``.
    """

    # ---------Construction-----------------------------------------
    def __new__(
        cls,
        h0: Any = 0,
        h1: Any = 0,
        h2: Any = 0,
        h3: Any = 0,
        h4: Any = 0,
        h5: Any = 0,
        h6: Any = 0,
        h7: Any = 0,
    ) -> T:
        if isinstance(h0, str):
            if h1 == 0 and h2 == 0 and h3 == 0 and h4 == 0 and h5 == 0 and h6 == 0 and h7 == 0:
                return cls.spinor(h0)
            if isinstance(h1, str) and (
                h2 == 0 and h3 == 0 and h4 == 0 and h5 == 0 and h6 == 0 and h7 == 0
            ):
                return cls.spinor(h0, h1)
        return super().__new__(cls, h0, h1, h2, h3, h4, h5, h6, h7)  # type: ignore[return-value]

    @classmethod
    def zorn(
        cls,
        m0: Any = 0,
        m1: Any = 0,
        m2: Any = 0,
        m3: Any = 0,
        a0: Any = 0,
        a1: Any = 0,
        a2: Any = 0,
        a3: Any = 0,
    ) -> T:
        """Build a ``T`` element from its 4 matter (``mp``) and 4 antimatter (``mm``) components."""
        e1_b, e2_b, _, e4_b, _, _, _ = O.basis()
        mp_b, mm_b = cls.projectors()
        return (m0 + m1 * e1_b + m2 * e2_b + m3 * e4_b) * mp_b + (
            a0 + a1 * e1_b + a2 * e2_b + a3 * e4_b
        ) * mm_b

    @classmethod
    def spinor(cls, name: str = r"\psi", antimatter_name: str | None = None) -> T:
        """Build a general 32-complex-component element of ``T`` in ``(lp, lm) × (mp, mm)`` form."""
        q1_b, _, _ = H.basis()
        lp_b, lm_b = P.projectors()

        def _make_dirac(stem: str, idx: int) -> P:
            cLp = Symbol(rf"{stem}_{{{idx},L}}^{{+}}", complex=True)
            cLm = Symbol(rf"{stem}_{{{idx},L}}^{{-}}", complex=True)
            cRp = Symbol(rf"{stem}_{{{idx},R}}^{{+}}", complex=True)
            cRm = Symbol(rf"{stem}_{{{idx},R}}^{{-}}", complex=True)
            return (cLp + cLm * q1_b) * lp_b + (cRp + cRm * q1_b) * lm_b

        if antimatter_name is None:
            slots = tuple(_make_dirac(name, k) for k in range(8))
        else:
            slots = tuple(_make_dirac(name, k) for k in range(4)) + tuple(
                _make_dirac(antimatter_name, k) for k in range(4)
            )
        return cls.zorn(*slots)

    @classmethod
    def components(cls, name: str = "a", *, real: bool = False) -> T:
        """Build a general 32-component ``T`` element in the component basis ``(H(name^0), ..., H(name^7))``."""
        if real:
            return cls(*(H(*H.coeffs_real(f"{name}^{j}")) for j in range(8)))
        return cls(*(H(f"{name}^{j}") for j in range(8)))

    # ---------Magic methods----------------------------------------
    @_promote_result_to_T
    def __add__(self, other: Any) -> Any:
        return super().__add__(other)

    @_promote_result_to_T
    def __radd__(self, other: Any) -> Any:
        return super().__radd__(other)

    @_promote_result_to_T
    def __sub__(self, other: Any) -> Any:
        return super().__sub__(other)

    @_promote_result_to_T
    def __rsub__(self, other: Any) -> Any:
        return super().__rsub__(other)

    @_promote_result_to_T
    def __mul__(self, other: Any) -> Any:
        return super().__mul__(other)

    @_promote_result_to_T
    def __rmul__(self, other: Any) -> Any:
        return super().__rmul__(other)

    @_promote_result_to_T
    def __truediv__(self, other: Any) -> Any:
        return super().__truediv__(other)

    @_promote_result_to_T
    def __rtruediv__(self, other: Any) -> Any:
        return super().__rtruediv__(other)

    @_promote_result_to_T
    def __pow__(self, n: Any) -> Any:
        return super().__pow__(n)

    def __neg__(self) -> T:
        return T(super().__neg__())

    def __call__(self, *x: Any) -> T:
        return T(super().__call__(*x))

    def exp(self) -> Any:
        res = super().exp()
        return T(res) if isinstance(res, O) else res

    def log(self) -> Any:
        res = super().log()
        return T(res) if isinstance(res, O) else res

    def inverse(self) -> T:
        return T(super().inverse())

    def normed(self) -> T:
        return T(super().normed())

    @property
    def oc(self) -> T:
        return T(super().oc)

    @property
    def qc(self) -> T:
        return T(super().qc)

    @property
    def cc(self) -> T:
        return T(super().cc)

    @property
    def dg(self) -> T:
        return T(super().dg)

    @property
    def ddg(self) -> T:
        return T(super().ddg)

    def conjugate(self) -> T:
        return self.cc

    def conj(self) -> T:
        return self.cc

    def diff(self, *syms: Any, **kwargs: Any) -> T:
        return T(super().diff(*syms, **kwargs))

    # ---------Helpers----------------------------------------------
    def _zorn_parts(self) -> tuple[O, O]:
        qp = O(
            expand(self._h0 - i * self._h7),
            expand(self._h1 + i * self._h3),
            expand(self._h2 + i * self._h6),
            0,
            expand(self._h4 + i * self._h5),
            0,
            0,
            0,
        )
        qm = O(
            expand(self._h0 + i * self._h7),
            expand(self._h1 - i * self._h3),
            expand(self._h2 - i * self._h6),
            0,
            expand(self._h4 - i * self._h5),
            0,
            0,
            0,
        )
        return qp, qm

    @property
    def is_add(self) -> bool:
        qp, qm = self._zorn_parts()
        return bool(qp) and bool(qm)

    @property
    def is_leading_neg(self) -> bool:
        for coeff in (
            expand(self._h0 - i * self._h7),
            expand(self._h1 + i * self._h3),
            expand(self._h2 + i * self._h6),
            expand(self._h4 + i * self._h5),
            expand(self._h0 + i * self._h7),
            expand(self._h1 - i * self._h3),
            expand(self._h2 - i * self._h6),
            expand(self._h4 - i * self._h5),
        ):
            if not _is_zero_coeff(coeff):
                return _extract_sign(coeff)[1]
        return False

    # ---------Plain-text & LaTeX pretty printing-------------------
    def _latex(self, printer: LatexPrinter) -> str:
        qp, qm = self._zorn_parts()
        if not (qp or qm):
            return "0"
        qp_cur, qp_isneg = _extract_sign(qp, printer)
        qm_cur, qm_isneg = _extract_sign(qm, printer)
        coefficients = (
            (printer._print(qp_cur), qp_isneg, qp_cur.is_add) if qp_cur is not None else (0, 0, 0),
            (printer._print(qm_cur), qm_isneg, qm_cur.is_add) if qm_cur is not None else (0, 0, 0),
        )
        return _format_latex_terms(coefficients, _T_LATEX_BASIS)

    def _repr_latex_(self) -> str:
        return rf"$\displaystyle {self._latex(LatexPrinter())}$"

    def _sympystr(self, printer: StrPrinter) -> str:
        qp, qm = self._zorn_parts()
        if not (qp or qm):
            return "0"
        qp_cur, qp_isneg = _extract_sign(qp, printer)
        qm_cur, qm_isneg = _extract_sign(qm, printer)
        coefficients = (
            (printer._print(qp_cur), qp_isneg, qp_cur.is_add) if qp_cur is not None else (0, 0, 0),
            (printer._print(qm_cur), qm_isneg, qm_cur.is_add) if qm_cur is not None else (0, 0, 0),
        )
        return _format_str_terms(coefficients, _T_STR_BASIS)

    # ---------Promotion & projectors-------------------------------
    @staticmethod
    def _maybe_promote(result: Any, *operands: Any) -> Any:
        if isinstance(result, O) and any(isinstance(op, T) for op in operands):
            return T(result)
        return result

    @staticmethod
    def projectors() -> tuple[T, T]:
        return T(1, 0, 0, 0, 0, 0, 0, i) / 2, T(1, 0, 0, 0, 0, 0, 0, -i) / 2


# ===========================================================================
# Algebraic brackets & matrix representation helpers
# ===========================================================================


def comm(a: Any, b: Any) -> Any:
    """Commutator ``[a, b] = a*b - b*a``."""
    return a * b - b * a


def acomm(a: Any, b: Any) -> Any:
    """Anticommutator ``{a, b} = a*b + b*a``."""
    return a * b + b * a


def assoc(a: Any, b: Any, c: Any) -> Any:
    """Associator ``[a, b, c] = (a*b)*c - a*(b*c)``."""
    return (a * b) * c - a * (b * c)


def LMQ(a: H) -> Matrix:
    """4×4 Dirac-basis matrix for left quaternionic multiplication ``L(a)`` on ``P``."""
    a0, a1, a2, a3 = a
    return Matrix(
        [
            [a0 - i * a3, -a1 + i * a2, 0, 0],
            [a1 + i * a2, a0 + i * a3, 0, 0],
            [0, 0, a0 + i * a3, -a1 - i * a2],
            [0, 0, a1 - i * a2, a0 - i * a3],
        ]
    )


def RMQ(a: H) -> Matrix:
    """4×4 Dirac-basis matrix for right quaternionic multiplication ``R(a)`` on ``P``."""
    a0, a1, a2, a3 = a
    return Matrix(
        [
            [a0 - i * a3, 0, 0, -a1 - i * a2],
            [0, a0 - i * a3, a1 + i * a2, 0],
            [0, -a1 + i * a2, a0 + i * a3, 0],
            [a1 - i * a2, 0, 0, a0 + i * a3],
        ]
    )


def LMO(a: O) -> Matrix:
    """8×8 Zorn-basis matrix for left octonionic multiplication ``L(a)`` on ``C ⊗ O``."""
    a0, a1, a2, a3, a4, a5, a6, a7 = a
    return Matrix(
        [
            [a0 - i * a7, -a1 + i * a3, -a2 + i * a6, -a4 + i * a5, 0, 0, 0, 0],
            [a1 + i * a3, a0 + i * a7, 0, 0, 0, 0, -a4 + i * a5, a2 - i * a6],
            [a2 + i * a6, 0, a0 + i * a7, 0, 0, a4 - i * a5, 0, -a1 + i * a3],
            [a4 + i * a5, 0, 0, a0 + i * a7, 0, -a2 + i * a6, a1 - i * a3, 0],
            [0, 0, 0, 0, a0 + i * a7, -a1 - i * a3, -a2 - i * a6, -a4 - i * a5],
            [0, 0, -a4 - i * a5, a2 + i * a6, a1 - i * a3, a0 - i * a7, 0, 0],
            [0, a4 + i * a5, 0, -a1 - i * a3, a2 - i * a6, 0, a0 - i * a7, 0],
            [0, -a2 - i * a6, a1 + i * a3, 0, a4 - i * a5, 0, 0, a0 - i * a7],
        ]
    )


def RMO(a: O) -> Matrix:
    """8×8 Zorn-basis matrix for right octonionic multiplication ``R(a)`` on ``C ⊗ O``."""
    a0, a1, a2, a3, a4, a5, a6, a7 = a
    return Matrix(
        [
            [a0 - i * a7, 0, 0, 0, 0, -a1 - i * a3, -a2 - i * a6, -a4 - i * a5],
            [0, a0 - i * a7, 0, 0, a1 + i * a3, 0, a4 - i * a5, -a2 + i * a6],
            [0, 0, a0 - i * a7, 0, a2 + i * a6, -a4 + i * a5, 0, a1 - i * a3],
            [0, 0, 0, a0 - i * a7, a4 + i * a5, a2 - i * a6, -a1 + i * a3, 0],
            [0, -a1 + i * a3, -a2 + i * a6, -a4 + i * a5, a0 + i * a7, 0, 0, 0],
            [a1 - i * a3, 0, a4 + i * a5, -a2 - i * a6, 0, a0 + i * a7, 0, 0],
            [a2 - i * a6, -a4 - i * a5, 0, a1 + i * a3, 0, 0, a0 + i * a7, 0],
            [a4 - i * a5, a2 + i * a6, -a1 - i * a3, 0, 0, 0, 0, a0 + i * a7],
        ]
    )


# Register H and O with SymPy's __eq__ hooks (idempotent)
_register_eq_types(H, O)

# Canonical basis units and projectors
q1, q2, q3 = H.basis()
e1, e2, e3, e4, e5, e6, e7 = O.basis()
lp, lm = P.projectors()
mp, mm = T.projectors()
