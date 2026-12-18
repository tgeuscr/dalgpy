"""Associative real endomorphism algebra ``OP`` (``End_R(T) ≅ Mat(64, R) ≅ Cl(2, 10)``).

Also provides fundamental left/right multiplication operators (``L``, ``R``,
``eL``, ``eR``), algebra involutions (``KC``, ``KQ``, ``KO``), and Hermitian
inner/outer products (``inner``, ``outer``, ``innerP``, ``outerP``,
``innerT``, ``outerT``).

Inner-product normalization conventions
---------------------------------------
* ``inner(a, b)``: canonical Euclidean / trace Hermitian form (factor ``1``):
  ``inner(1, 1) = 1``, ``inner(lp, lp) = 1/2``, ``inner(mp, mp) = 1/2``,
  ``inner(lp*mp, lp*mp) = 1/4``.
* ``innerP(a, b) = 2 * inner(a, b)``: chiral-projector-normalized form (factor ``2``):
  ``innerP(lp, lp) = 1`` and ``innerP(a, b) == (a.d.H * b.d)[0, 0]`` on ``P``.
* ``innerT(a, b) = 4 * inner(a, b)``: double-projector-normalized form (factor ``4``):
  ``innerT(lp*mp, lp*mp) = 1`` and ``innerT(a, b) == (a.d.H * b.d)[0, 0]`` on ``T``.
"""

from __future__ import annotations

from typing import Any, Callable, Literal

from sympy import Expr as _Expr, I as i, Matrix, S as singleton, Symbol, SympifyError, expand, sympify
from sympy.printing.latex import latex

from ._core import _cc, _ddg, _register_eq_types, _scalar_part
from .algebras import H, O, P, T, e1, e2, e3, e4, e5, e6, e7, lm, lp, mm, mp, q1, q2, q3

SpaceReal = Literal["T", "O", "P", "H"]
SpaceDirac = Literal["T", "P"]

# ---------------------------------------------------------------------------
# Canonical orthonormal real bases & Dirac (.d) spinor bases (built lazily)
# ---------------------------------------------------------------------------

_REAL_BASES: dict[str, tuple[Any, ...]] = {}
_DIRAC_BASES: dict[str, tuple[Any, ...]] = {}


def _get_real_basis(space: SpaceReal) -> tuple[Any, ...]:
    if space not in _REAL_BASES:
        h_units = (H(1), q1, q2, q3)
        o_units = (O(1), e1, e2, e3, e4, e5, e6, e7)
        t_units = (T(1), T(e1), T(e2), T(e3), T(e4), T(e5), T(e6), T(e7))
        _REAL_BASES["H"] = h_units
        _REAL_BASES["P"] = h_units + tuple(i * u for u in h_units)
        _REAL_BASES["O"] = o_units + tuple(i * u for u in o_units)
        real_t = tuple(q * o for o in t_units for q in h_units)
        _REAL_BASES["T"] = real_t + tuple(i * u for u in real_t)
    if space not in _REAL_BASES:
        raise ValueError(f"Unknown space {space!r}; expected one of 'T', 'O', 'P', 'H'")
    return _REAL_BASES[space]


def _get_dirac_basis(space: SpaceDirac) -> tuple[Any, ...]:
    if space not in _DIRAC_BASES:
        p_basis = (lp, q1 * lp, lm, q1 * lm)
        _DIRAC_BASES["P"] = p_basis
        _DIRAC_BASES["T"] = tuple(
            p * o * m
            for m in (mp, mm)
            for o in (T(1), e1, e2, e4)
            for p in p_basis
        )
    if space not in _DIRAC_BASES:
        raise ValueError(f"Unknown Dirac space {space!r}; expected 'T' or 'P'")
    return _DIRAC_BASES[space]


def _extract_t_complex_coords(val: Any) -> list[Any]:
    """Return the 32 complex coordinates ``[c_{a,b}]`` (``a=0..7, b=0..3``) of *val* in ``T``."""
    val = sympify(val)
    if isinstance(val, O):
        o_slots = tuple(val)
    else:
        o_slots = (val, 0, 0, 0, 0, 0, 0, 0)
    coords: list[Any] = []
    for slot in o_slots:
        if isinstance(slot, H):
            coords.extend(slot)
        else:
            coords.extend((slot, 0, 0, 0))
    return coords


def _fast_real_imag(c: Any) -> tuple[Any, Any]:
    """Fast exact ``(re, im)`` split avoiding ``expand()`` on trivial zeros and rationals."""
    if c is singleton.Zero or c == 0:
        return singleton.Zero, singleton.Zero
    if getattr(c, "is_Rational", False):
        return c, singleton.Zero
    if c is i:
        return singleton.Zero, singleton.One
    if c == -i:
        return singleton.Zero, singleton.NegativeOne
    return expand(c).as_real_imag()


def _extract_real_column(val: Any, space: SpaceReal) -> list[Any]:
    """Extract the real coordinate column vector of *val* in the canonical real basis of *space*."""
    coords = _extract_t_complex_coords(val)
    if space == "T":
        re_col: list[Any] = []
        im_col: list[Any] = []
        for c in coords:
            re_p, im_p = _fast_real_imag(c)
            re_col.append(re_p)
            im_col.append(im_p)
        return re_col + im_col

    if space == "O":
        # Verify H-imaginary slots vanish
        for a in range(8):
            for b in range(1, 4):
                c = coords[a * 4 + b]
                if c is not singleton.Zero and c != 0 and expand(c) != 0:
                    raise ValueError(
                        "Operator maps C ⊗ O outside C ⊗ O (nonzero H components); use space='T'"
                    )
        re_col = []
        im_col = []
        for a in range(8):
            re_p, im_p = _fast_real_imag(coords[a * 4])
            re_col.append(re_p)
            im_col.append(im_p)
        return re_col + im_col

    if space == "P":
        for idx in range(4, 32):
            c = coords[idx]
            if c is not singleton.Zero and c != 0 and expand(c) != 0:
                raise ValueError(
                    "Operator maps C ⊗ H outside C ⊗ H (nonzero O components); use space='T'"
                )
        re_col = []
        im_col = []
        for b in range(4):
            re_p, im_p = _fast_real_imag(coords[b])
            re_col.append(re_p)
            im_col.append(im_p)
        return re_col + im_col

    if space == "H":
        for idx in range(4, 32):
            c = coords[idx]
            if c is not singleton.Zero and c != 0 and expand(c) != 0:
                raise ValueError(
                    "Operator maps H outside H (nonzero O components); use space='T'"
                )
        re_col = []
        for b in range(4):
            re_p, im_p = _fast_real_imag(coords[b])
            if im_p is not singleton.Zero and im_p != 0 and expand(im_p) != 0:
                raise ValueError(
                    "Operator maps real H outside real H (nonzero imaginary part); "
                    "use space='P' or space='T'"
                )
            re_col.append(re_p)
        return re_col

    raise ValueError(f"Unknown space {space!r}; expected one of 'T', 'O', 'P', 'H'")


def _to_dirac_column(val: Any, space: SpaceDirac) -> Matrix:
    """Convert *val* to its canonical ``.d`` Dirac/Zorn column vector (4×1 for P, 32×1 for T)."""
    val = sympify(val)
    if space == "P":
        if isinstance(val, O):
            if not val.is_scalar:
                raise ValueError("Operator maps P outside P (nonzero O components); use space='T'")
            val = val.h0
        return val.d if isinstance(val, H) else P(val).d
    if space == "T":
        return val.d if isinstance(val, O) else T(val).d
    raise ValueError(f"Unknown Dirac space {space!r}; expected 'T' or 'P'")


# ===========================================================================
# OP: Associative Real Endomorphism Algebra End_R(T) ≅ Mat(64, R) ≅ Cl(2, 10)
# ===========================================================================


class OP:
    """Linear (``R``-linear) operator on ``T = R ⊗ C ⊗ H ⊗ O``.

    Supports:
    * Application via ``op(psi)`` (works on scalars, ``H``, ``P``, ``O``, ``T``)
      or ``op * psi`` (on ``H``, ``P``, ``O``, ``T``).
    * Composition ``A * B``, addition/subtraction ``A ± B``, scalar/algebra
      scaling ``c * A``, ``A * c``, ``A / c``, integer powers ``A ** n`` (``n >= 0``).
    * Exact real-Euclidean adjoint ``op.ad`` satisfying
      ``Re(inner(A(x), y)) == Re(inner(x, A.ad(y)))`` for every ``R``-linear
      operator (both ``C``-linear and ``C``-antilinear), and
      ``inner(A(x), y) == inner(x, A.ad(y))`` for every ``C``-linear operator.
    * Matrix representations ``op.matrix_real(space)``, ``op.matrix_dirac(space)``,
      and exact real trace ``op.trace(space)``.
    """

    __slots__ = ("_f", "_af", "_a", "_symbol", "_mat_real_cache", "_mat_dirac_cache")

    _op_priority = 13.0
    is_operator = True
    _default_a: T | None = None

    # ---------Construction-----------------------------------------
    def __init__(
        self,
        f: Callable[[Any], Any],
        af: Callable[[Any], Any] | None = None,
        *,
        symbol: Any = None,
    ) -> None:
        if not callable(f):
            raise TypeError("OP action f must be callable")
        if af is not None and not callable(af):
            raise TypeError("OP adjoint action af must be callable or None")
        self._f = f
        self._af = af if af is not None else f
        self._symbol = (
            Symbol(symbol, commutative=False)
            if isinstance(symbol, str)
            else sympify(symbol) if symbol is not None else None
        )
        self._a: Any = None
        self._mat_real_cache: dict[str, Matrix] = {}
        self._mat_dirac_cache: dict[str, Matrix] = {}

    @property
    def f(self) -> Callable[[Any], Any]:
        return self._f

    @property
    def af(self) -> Callable[[Any], Any]:
        return self._af

    @property
    def a(self) -> T:
        """General 32-complex-symbol (64 real DoF) symbolic probe in ``T``."""
        if self._a is not None:
            return self._a
        if OP._default_a is None:
            OP._default_a = T(*(H(f"a^{j}") for j in range(8)))
        return OP._default_a

    @property
    def symbol(self) -> Any:
        """Noncommutative SymPy expression used to display this operator."""
        if self._symbol is not None:
            return self._symbol
        name = getattr(self._f, "__name__", type(self._f).__name__)
        return Symbol(f"OP({name})", commutative=False)

    @symbol.setter
    def symbol(self, symbol: Any) -> None:
        self._symbol = (
            Symbol(symbol, commutative=False)
            if isinstance(symbol, str)
            else sympify(symbol) if symbol is not None else None
        )

    def with_symbol(self, symbol: Any) -> OP:
        """Return the same linear action carrying a new display symbol."""
        op = OP(self._f, self._af, symbol=symbol)
        op._mat_real_cache = dict(self._mat_real_cache)
        op._mat_dirac_cache = dict(self._mat_dirac_cache)
        return op

    @staticmethod
    def _operand_symbol(value: Any) -> Any:
        """Convert an operator-algebra operand to a display expression."""
        if isinstance(value, OP):
            return value.symbol
        if isinstance(value, (H, O)):
            tex = rf"\left({latex(value)}\right)" if value.is_add else latex(value)
            return Symbol(tex, commutative=False)
        return sympify(value)

    def _decorated_symbol(self, decoration: str) -> Symbol:
        return Symbol(
            rf"\left({latex(self.symbol)}\right)^{{{decoration}}}",
            commutative=False,
        )

    @property
    def ad(self) -> OP:
        """Exact real-Euclidean adjoint ``A^†`` on ``End_R(T)``."""
        return OP(
            self._af,
            self._f,
            symbol=self._decorated_symbol(r"\dagger"),
        )

    @property
    def cc(self) -> OP:
        """Complex-conjugated operator ``KC ∘ A ∘ KC``."""
        return OP(
            lambda q: _cc(self._f(_cc(q))),
            lambda q: _cc(self._af(_cc(q))),
            symbol=self._decorated_symbol("c"),
        )

    # ---------Application & Magic methods---------------------------
    def __call__(self, q: Any) -> Any:
        """Apply this operator to *q* (scalar, ``H``, ``P``, ``O``, or ``T``)."""
        return self._f(sympify(q))

    def __add__(self, other: Any) -> OP:
        if isinstance(other, OP):
            return OP(
                lambda q: self._f(q) + other._f(q),
                lambda q: self._af(q) + other._af(q),
                symbol=self.symbol + other.symbol,
            )
        other = sympify(other)
        if isinstance(other, _Expr):
            other_ad = _ddg(other)
            return OP(
                lambda q: self._f(q) + other * q,
                lambda q: self._af(q) + other_ad * q,
                symbol=self.symbol + self._operand_symbol(other),
            )
        return NotImplemented

    def __radd__(self, other: Any) -> OP:
        other = sympify(other)
        if isinstance(other, _Expr):
            other_ad = _ddg(other)
            return OP(
                lambda q: other * q + self._f(q),
                lambda q: other_ad * q + self._af(q),
                symbol=self._operand_symbol(other) + self.symbol,
            )
        return NotImplemented

    def __sub__(self, other: Any) -> OP:
        if isinstance(other, OP):
            return OP(
                lambda q: self._f(q) - other._f(q),
                lambda q: self._af(q) - other._af(q),
                symbol=self.symbol - other.symbol,
            )
        other = sympify(other)
        if isinstance(other, _Expr):
            other_ad = _ddg(other)
            return OP(
                lambda q: self._f(q) - other * q,
                lambda q: self._af(q) - other_ad * q,
                symbol=self.symbol - self._operand_symbol(other),
            )
        return NotImplemented

    def __rsub__(self, other: Any) -> OP:
        other = sympify(other)
        if isinstance(other, _Expr):
            other_ad = _ddg(other)
            return OP(
                lambda q: other * q - self._f(q),
                lambda q: other_ad * q - self._af(q),
                symbol=self._operand_symbol(other) - self.symbol,
            )
        return NotImplemented

    def __mul__(self, other: Any) -> Any:
        if isinstance(other, (H, O)):
            return self._f(other)
        if isinstance(other, OP):
            return OP(
                lambda q: self._f(other._f(q)),
                lambda q: other._af(self._af(q)),
                symbol=self.symbol * other.symbol,
            )
        other = sympify(other)
        if isinstance(other, _Expr):
            return OP(
                lambda q: self._f(other * q),
                lambda q: other.conjugate() * self._af(q),
                symbol=self.symbol * self._operand_symbol(other),
            )
        return NotImplemented

    def __rmul__(self, other: Any) -> OP:
        other = sympify(other)
        if isinstance(other, _Expr):
            other_ad = _ddg(other)
            return OP(
                lambda q: other * self._f(q),
                lambda q: self._af(other_ad * q),
                symbol=self._operand_symbol(other) * self.symbol,
            )
        return NotImplemented

    def __truediv__(self, other: Any) -> OP:
        other = sympify(other)
        if isinstance(other, _Expr):
            other_ad = _ddg(other)
            return OP(
                lambda q: self._f(q) / other,
                lambda q: self._af(q / other_ad),
                symbol=self.symbol / self._operand_symbol(other),
            )
        return NotImplemented

    def __pow__(self, other: Any) -> OP:
        n = sympify(other)
        if not n.is_Integer or n < 0:
            return NotImplemented
        if n == 0:
            return OP(lambda q: q, lambda q: q, symbol=1)
        q = self
        residue: OP | None = None
        while n > 0:
            if n % 2 == 1:
                residue = q if residue is None else q * residue
            n = n // 2
            if n > 0:
                q = q * q
        assert residue is not None
        return residue

    def __neg__(self) -> OP:
        return OP(
            lambda q: -self._f(q),
            lambda q: -self._af(q),
            symbol=-self.symbol,
        )

    def __eq__(self, other: Any) -> Any:
        if isinstance(other, OP):
            if self._a is None and other._a is None:
                m1 = self._mat_real_cache.get("T")
                m2 = other._mat_real_cache.get("T")
                if m1 is not None and m2 is not None:
                    return m1 == m2
                # Fast-path reject on the unit element before touching the 32-symbol probe
                unit = T(1)
                if self._f(unit) != other._f(unit):
                    return False
                probe = self.a
                return self._f(probe) == other._f(probe)
            probe = self._a if self._a is not None else other._a
            return self._f(probe) == other._f(probe)
        if other is None or isinstance(other, (str, bytes, list, tuple, dict, set)):
            return False
        try:
            other_sym = sympify(other)
        except (SympifyError, TypeError, ValueError):
            return False
        if isinstance(other_sym, _Expr):
            if self._a is None:
                unit = T(1)
                if self._f(unit) != other_sym * unit:
                    return False
                probe = self.a
                return self._f(probe) == other_sym * probe
            return self._f(self._a) == other_sym * self._a
        return NotImplemented

    # ---------Matrix representations & trace------------------------
    def matrix_real(self, space: SpaceReal = "T") -> Matrix:
        """Return the exact real SymPy matrix on the canonical ``R``-basis of *space*.

        Dimensions:
        * ``space="T"``: ``64 × 64`` on ``R ⊗ C ⊗ H ⊗ O``
        * ``space="O"``: ``16 × 16`` on ``C ⊗ O``
        * ``space="P"``: ``8 × 8`` on ``C ⊗ H``
        * ``space="H"``: ``4 × 4`` on real ``H``

        Works for every ``R``-linear operator, including ``C``-antilinear
        operators such as ``KC``, ``C4``, ``C10``, ``G11``, ``JF``, and Majorana operators.
        """
        cached = self._mat_real_cache.get(space)
        if cached is not None:
            return cached
        basis = _get_real_basis(space)
        cols = [_extract_real_column(self._f(u), space) for u in basis]
        rows = [list(row) for row in zip(*cols)]
        mat = Matrix(rows)
        self._mat_real_cache[space] = mat
        return mat

    def matrix_dirac(self, space: SpaceDirac = "T") -> Matrix:
        """Return the exact complex SymPy matrix on the ``.d`` Dirac/Zorn spinor basis.

        Dimensions:
        * ``space="T"``: ``32 × 32`` satisfying ``(op * psi).d == op.matrix_dirac("T") * psi.d``
        * ``space="P"``: ``4 × 4`` satisfying ``(op * psi).d == op.matrix_dirac("P") * psi.d``

        Raises ``ValueError`` if *self* is not ``C``-linear (i.e., ``[self, L(i)] != 0``).
        """
        cached = self._mat_dirac_cache.get(space)
        if cached is not None:
            return cached
        basis = _get_dirac_basis(space)
        cols: list[Matrix] = []
        for b in basis:
            vb = self._f(b)
            vib = self._f(i * b)
            if vib != i * vb:
                raise ValueError(
                    "matrix_dirac requires a C-linear operator ([op, L(i)] == 0); "
                    "use matrix_real() for C-antilinear or general R-linear operators."
                )
            cols.append(_to_dirac_column(vb, space))
        mat = Matrix.hstack(*cols)
        self._mat_dirac_cache[space] = mat
        return mat

    def trace(self, space: SpaceReal = "T") -> Any:
        """Return the exact real trace ``Tr_R(op)`` on *space*."""
        cached = self._mat_real_cache.get(space)
        if cached is not None:
            return expand(cached.trace())
        basis = _get_real_basis(space)
        total = sympify(0)
        for idx, u in enumerate(basis):
            col = _extract_real_column(self._f(u), space)
            total = total + col[idx]
        return expand(total)

    # ---------SymPy & printing-------------------------------------
    def _sympy_(self) -> OP:
        return self

    def __repr__(self) -> str:
        return str(self.symbol)

    def _latex(self, printer: Any = None) -> str:
        return latex(self.symbol) if printer is None else printer.doprint(self.symbol)

    def _repr_latex_(self) -> str:
        return rf"$\displaystyle {self._latex()}$"

    # ---------Backward-compatible static factories-----------------
    @staticmethod
    def G0() -> OP:
        return (-L(q1) * R(q1)).with_symbol(r"\gamma^0")

    @staticmethod
    def G1() -> OP:
        return (-R(q2)).with_symbol(r"\gamma^1")

    @staticmethod
    def G2() -> OP:
        return (-i * L(q3) * R(q1)).with_symbol(r"\gamma^2")

    @staticmethod
    def G3() -> OP:
        return (i * L(q2) * R(q1)).with_symbol(r"\gamma^3")

    @staticmethod
    def gamma_basis() -> tuple[OP, OP, OP, OP]:
        return OP.G0(), OP.G1(), OP.G2(), OP.G3()

    @staticmethod
    def GM1() -> OP:
        return ((eL(24) - eL(56)) / 2).with_symbol(r"\Lambda_1")

    @staticmethod
    def GM2() -> OP:
        return ((eL(35) - eL(41)) / 2).with_symbol(r"\Lambda_2")

    @staticmethod
    def GM3() -> OP:
        return ((eL(46) - eL(52)) / 2).with_symbol(r"\Lambda_3")

    @staticmethod
    def GM4() -> OP:
        return ((eL(12) - eL(63)) / 2).with_symbol(r"\Lambda_4")

    @staticmethod
    def GM5() -> OP:
        return ((eL(23) - eL(61)) / 2).with_symbol(r"\Lambda_5")

    @staticmethod
    def GM6() -> OP:
        return ((eL(15) - eL(34)) / 2).with_symbol(r"\Lambda_6")

    @staticmethod
    def GM7() -> OP:
        return ((eL(13) - eL(26)) / 2).with_symbol(r"\Lambda_7")

    @staticmethod
    def GM8() -> OP:
        from sympy import sqrt

        return ((eL(13) + eL(26) - 2 * eL(45)) / (2 * sqrt(3))).with_symbol(r"\Lambda_8")

    @staticmethod
    def gellmann() -> tuple[OP, OP, OP, OP, OP, OP, OP, OP]:
        return (
            OP.GM1(),
            OP.GM2(),
            OP.GM3(),
            OP.GM4(),
            OP.GM5(),
            OP.GM6(),
            OP.GM7(),
            OP.GM8(),
        )


# Register OP with SymPy's __eq__ hooks so `0 == OP(...)` and `1 == OP(...)` work
_register_eq_types(OP)


# ===========================================================================
# Fundamental Actions & Involutions
# ===========================================================================


def L(x: Any) -> OP:
    """Left multiplication operator ``q -> x * q`` with exact adjoint ``L(x.ddg)``."""
    x_sym = sympify(x)
    x_ad = _ddg(x_sym)
    return OP(
        lambda q: x_sym * q,
        lambda q: x_ad * q,
        symbol=rf"L\left( {latex(x_sym)} \right)",
    )


def R(x: Any) -> OP:
    """Right multiplication operator ``q -> q * x`` with exact adjoint ``R(x.ddg)``."""
    x_sym = sympify(x)
    x_ad = _ddg(x_sym)
    return OP(
        lambda q: q * x_sym,
        lambda q: q * x_ad,
        symbol=rf"R\left( {latex(x_sym)} \right)",
    )


def eL(indices: int | str | tuple[int, ...]) -> OP:
    """Nested left octonionic unit product, e.g. ``eL(24)(q) = e2 * (e4 * q)``."""
    if isinstance(indices, tuple):
        idx_str = "".join(str(j) for j in indices)
    else:
        idx_str = str(indices)
    basis = O.basis()
    op: OP = OP(lambda q: q, lambda q: q, symbol=1)
    for ch in idx_str:
        k = int(ch)
        if not 1 <= k <= 7:
            raise ValueError(f"Octonion index must be in 1..7, got {k}")
        op = op * L(basis[k - 1])
    return op.with_symbol(rf"e_L({idx_str})")


def eR(indices: int | str | tuple[int, ...]) -> OP:
    """Nested right octonionic unit product, e.g. ``eR(24)(q) = (q * e4) * e2``."""
    if isinstance(indices, tuple):
        idx_str = "".join(str(j) for j in indices)
    else:
        idx_str = str(indices)
    basis = O.basis()
    op: OP = OP(lambda q: q, lambda q: q, symbol=1)
    for ch in idx_str:
        k = int(ch)
        if not 1 <= k <= 7:
            raise ValueError(f"Octonion index must be in 1..7, got {k}")
        op = op * R(basis[k - 1])
    return op.with_symbol(rf"e_R({idx_str})")


#: Complex conjugation involution ``κ_C`` (``R``-linear, ``C``-antilinear, ``R``-self-adjoint).
#: On the internal space ``H_F = T``, ``KC`` acts as pure charge-reversing Standard Model ``CP``
#: (reversing ``B - L``, ``T3L``, ``T3R``, ``Y``, ``Q_em``, color weights, and chirality ``gammaF``).
KC = OP(
    lambda q: _cc(q),
    lambda q: _cc(q),
    symbol=r"\kappa_{\mathbb{C}}",
)

#: Quaternionic conjugation involution ``κ_H`` (``C``-linear, ``R``-self-adjoint).
KQ = OP(
    lambda q: q.qc if isinstance(q, (H, O)) else sympify(q),
    lambda q: q.qc if isinstance(q, (H, O)) else sympify(q),
    symbol=r"\kappa_{\mathbb{H}}",
)

#: Octonionic conjugation involution ``κ_O`` (``C``-linear, ``R``-self-adjoint).
KO = OP(
    lambda q: q.oc if isinstance(q, O) else sympify(q),
    lambda q: q.oc if isinstance(q, O) else sympify(q),
    symbol=r"\kappa_{\mathbb{O}}",
)


# ===========================================================================
# Inner and Outer Products
# ===========================================================================


def inner(a: Any, b: Any) -> Any:
    """Canonical Euclidean / trace Hermitian inner product ``(a.ddg * b)_0`` (factor ``1``).

    Satisfies ``inner(1, 1) = 1``, ``inner(lp, lp) = 1/2``, ``inner(mp, mp) = 1/2``,
    and ``inner(lp*mp, lp*mp) = 1/4``. Works seamlessly on scalars, ``H``, ``P``,
    ``O``, and ``T``.
    """
    a_ad = _ddg(a)
    result = a_ad * sympify(b)
    return expand(_scalar_part(result))


def innerP(a: Any, b: Any) -> Any:
    """Chiral-projector-normalized inner product ``2 * inner(a, b)`` on ``P`` (factor ``2``).

    Satisfies ``innerP(lp, lp) = 1`` and matches ``(a.d.H * b.d)[0, 0]`` on ``P``.
    """
    return expand(2 * inner(a, b))


def innerT(a: Any, b: Any) -> Any:
    """Double-projector-normalized inner product ``4 * inner(a, b)`` on ``T`` (factor ``4``).

    Satisfies ``innerT(lp*mp, lp*mp) = 1`` and matches ``(a.d.H * b.d)[0, 0]`` on ``T``.
    """
    return expand(4 * inner(a, b))


def outer(a: Any, b: Any) -> OP:
    """Rank-1 ket-bra operator ``|a><b|`` using canonical ``inner`` (factor ``1``)."""
    a_sym, b_sym = sympify(a), sympify(b)
    return OP(
        lambda c: a_sym * inner(b_sym, c),
        lambda c: b_sym * inner(a_sym, c),
        symbol=rf"\left| {latex(a_sym)} \right\rangle \left\langle {latex(b_sym)} \right|",
    )


def outerP(a: Any, b: Any) -> OP:
    """Rank-1 ket-bra operator ``|a><b|_P`` using ``innerP`` (factor ``2``)."""
    a_sym, b_sym = sympify(a), sympify(b)
    return OP(
        lambda c: a_sym * innerP(b_sym, c),
        lambda c: b_sym * innerP(a_sym, c),
        symbol=rf"\left| {latex(a_sym)} \right\rangle \left\langle {latex(b_sym)} \right|_P",
    )


def outerT(a: Any, b: Any) -> OP:
    """Rank-1 ket-bra operator ``|a><b|_T`` using ``innerT`` (factor ``4``)."""
    a_sym, b_sym = sympify(a), sympify(b)
    return OP(
        lambda c: a_sym * innerT(b_sym, c),
        lambda c: b_sym * innerT(a_sym, c),
        symbol=rf"\left| {latex(a_sym)} \right\rangle \left\langle {latex(b_sym)} \right|_T",
    )
