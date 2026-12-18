"""Core internal utilities for symbolic division algebras and SymPy integration."""

from __future__ import annotations

import threading
from typing import Any, Callable, Iterable, Sequence

from sympy import Add, Expr as _Expr, S as singleton, expand, sympify
from sympy.core.function import _coeff_isneg as isneg
from sympy.core.numbers import Number
from sympy.printing.latex import LatexPrinter
from sympy.printing.str import StrPrinter


def _slot_cached_property(slot_name: str) -> Callable[[Callable[[Any], Any]], property]:
    """Return a property that caches its computed value in the given ``__slots__`` slot."""

    def decorator(func: Callable[[Any], Any]) -> property:
        def getter(self: Any) -> Any:
            value = getattr(self, slot_name, None)
            if value is None:
                value = func(self)
                object.__setattr__(self, slot_name, value)
            return value

        return property(getter)

    return decorator


def _is_dalg_element(x: Any) -> bool:
    """Return True if *x* is an instance of one of the division-algebra classes (H, P, O, T)."""
    return bool(getattr(x, "_is_dalg_element", False))


def _neg_expr(x: Any) -> Any:
    """Negate a SymPy or division-algebra expression, distributing ``-1`` across top-level Adds."""
    if _is_dalg_element(x):
        return -x
    if getattr(x, "is_Add", False):
        return Add(*(_neg_expr(t) for t in x.args))
    return -x


def _normalize_neg_add(x: Any) -> Any:
    """Canonicalize ``Mul(-1, Add(...))`` into ``Add(*(-t ...))`` for non-commutative expressions."""
    if getattr(x, "is_commutative", True) or _is_dalg_element(x):
        return x
    if x.is_Add:
        return Add(*(_normalize_neg_add(t) for t in x.args))
    if (
        x.is_Mul
        and len(x.args) == 2
        and x.args[0] is singleton.NegativeOne
        and x.args[1].is_Add
    ):
        return _neg_expr(_normalize_neg_add(x.args[1]))
    return x


def _is_zero_coeff(x: Any) -> bool:
    """Return True if a slot coefficient vanishes algebraically."""
    if _is_dalg_element(x):
        return not bool(x)
    if x == 0:
        return True
    if not getattr(x, "is_commutative", True):
        return expand(x) == 0
    return False


def _extract_sign(coeff: Any, printer: Any = None) -> tuple[Any, bool]:
    """Extract ``(positive_body, is_negative)``, or ``(None, False)`` when *coeff* == 0."""
    if _is_zero_coeff(coeff):
        return None, False
    if _is_dalg_element(coeff):
        neg = coeff.is_leading_neg
        return (-coeff if neg else coeff), neg
    cur = _normalize_neg_add(coeff)
    if _is_zero_coeff(cur):
        return None, False
    terms = (
        printer._as_ordered_terms(cur)
        if (printer is not None and hasattr(printer, "_as_ordered_terms") and cur.is_Add)
        else cur.as_ordered_terms()
    )
    if isneg(terms[0]):
        flipped = _neg_expr(cur)
        fterms = (
            printer._as_ordered_terms(flipped)
            if (printer is not None and hasattr(printer, "_as_ordered_terms") and flipped.is_Add)
            else flipped.as_ordered_terms()
        )
        if not isneg(fterms[0]):
            return flipped, True
    return cur, False


def _coeff_repr(coeff: Any, printer: LatexPrinter) -> tuple[Any, bool | int, bool | int]:
    """Unified LaTeX representation tuple ``(tex_str, is_negative, needs_add_parens)``."""
    cur, neg = _extract_sign(coeff, printer)
    if cur is None:
        return 0, 0, 0
    is_add = cur.is_add if _is_dalg_element(cur) else cur.is_Add
    return printer._print(cur), neg, is_add


def _coeff_str_repr(coeff: Any, printer: StrPrinter) -> tuple[Any, bool | int, bool | int]:
    """Unified plain-text representation tuple ``(text, is_negative, needs_add_parens)``."""
    cur, neg = _extract_sign(coeff, printer)
    if cur is None:
        return 0, 0, 0
    is_add = cur.is_add if _is_dalg_element(cur) else cur.is_Add
    return printer._print(cur), neg, is_add


def _format_latex_terms(
    coefficients: Sequence[tuple[Any, Any, Any]],
    basis: Sequence[str],
) -> str:
    """Format ``(coeff_tex, is_negative, is_add)`` pairs against *basis* into LaTeX.

    Preserves nested delimiter cycling ``()`` -> ``[]`` -> ``\\{\\}``, leading-sign
    extraction, ``\\,`` thin spacing, and unit-coefficient omission.
    """
    if all(c == (0, 0, 0) for c in coefficients):
        return "0"
    terms: list[str] = []
    l, r = r"\left", r"\right"
    for (coeff, negative, is_add), unit in zip(coefficients, basis):
        if not coeff:
            continue
        wrap = bool(is_add) and (bool(unit) or bool(negative))
        if wrap:
            if r"\left[" in coeff:
                lbrace, rbrace = rf"{l}\{{", rf"{r}\}}"
            elif r"\left(" in coeff:
                lbrace, rbrace = rf"{l}[", rf"{r}]"
            else:
                lbrace, rbrace = rf"{l}(", rf"{r})"
        else:
            lbrace, rbrace = "", ""
        sign = "-" if negative else ("+" if terms else "")
        spacing = r"\," if (coeff != "1" and unit) else ""
        body = "" if (coeff == "1" and unit) else coeff
        terms.append(rf"{sign}{lbrace}{body}{rbrace}{spacing}{unit}")
    return " ".join(terms)


def _format_str_terms(
    coefficients: Sequence[tuple[Any, Any, Any]],
    basis: Sequence[str],
) -> str:
    """Format ``(coeff_str, is_negative, is_add)`` pairs against *basis* into readable text."""
    if all(c == (0, 0, 0) for c in coefficients):
        return "0"
    terms: list[str] = []
    for (coeff, negative, is_add), unit in zip(coefficients, basis):
        if not coeff:
            continue
        wrap = bool(is_add) and (bool(unit) or bool(negative))
        body = f"({coeff})" if wrap else coeff
        if unit:
            term = unit if (coeff == "1" and not wrap) else f"{body}*{unit}"
        else:
            term = body
        if not terms:
            terms.append(f"-{term}" if negative else term)
        else:
            terms.append(f"- {term}" if negative else f"+ {term}")
    return " ".join(terms)


def _scalar_part(x: Any) -> Any:
    """Extract the scalar (real/complex) slot from nested ``O``/``H`` elements."""
    while _is_dalg_element(x):
        x = x.h0
    return x


def _cc(x: Any) -> Any:
    """Complex conjugation working uniformly on division-algebra elements and SymPy scalars."""
    if _is_dalg_element(x):
        return x.cc
    return sympify(x).conjugate()


def _ddg(x: Any) -> Any:
    """Total involution ``ddg`` working uniformly on ``H``, ``P``, ``O``, ``T``, and scalars."""
    if _is_dalg_element(x):
        return x.ddg
    return sympify(x).conjugate()


# ---------------------------------------------------------------------------
# Idempotent, thread-safe, recursion-safe SymPy __eq__ hooks
# ---------------------------------------------------------------------------

_eq_guard = threading.local()
_REGISTERED_EQ_TYPES: tuple[type, ...] = ()


def _iter_subclasses(cls: type) -> Iterable[type]:
    """Yield *cls* and all of its subclasses recursively."""
    yield cls
    for sub in cls.__subclasses__():
        yield from _iter_subclasses(sub)


def _make_safe_eq(orig_eq: Callable[[Any, Any], Any]) -> Callable[[Any, Any], Any]:
    """Wrap *orig_eq* so right-hand dalgpy types participate in equality comparisons."""

    def _dalgpy_eq(self: Any, other: Any) -> Any:
        if getattr(_eq_guard, "active", False):
            return orig_eq(self, other)
        res = orig_eq(self, other)
        if (
            (res is NotImplemented or res is singleton.false or res is False)
            and _REGISTERED_EQ_TYPES
            and isinstance(other, _REGISTERED_EQ_TYPES)
        ):
            try:
                _eq_guard.active = True
                alt = other.__eq__(self)
            finally:
                _eq_guard.active = False
            if alt is not NotImplemented:
                return alt
        return res

    _dalgpy_eq._dalgpy_wrapped = True  # type: ignore[attr-defined]
    return _dalgpy_eq


def _register_eq_types(*types: type) -> None:
    """Register dalgpy classes with the SymPy ``Expr`` / ``Number`` equality hooks.

    Idempotent across module reloads and safe across threads and recursive calls.
    """
    global _REGISTERED_EQ_TYPES
    existing = list(_REGISTERED_EQ_TYPES)
    for t in types:
        if t not in existing:
            existing.append(t)
    _REGISTERED_EQ_TYPES = tuple(existing)

    # Patch Expr.__eq__ once
    if not getattr(_Expr.__eq__, "_dalgpy_wrapped", False):
        orig_expr_eq = _Expr.__eq__
        _Expr._dalgpy_orig_eq = orig_expr_eq  # type: ignore[attr-defined]
        _Expr.__eq__ = _make_safe_eq(orig_expr_eq)  # type: ignore[method-assign]

    # Patch Number and every subclass defining its own __eq__ (Float, Rational, Integer, ...)
    for subcls in _iter_subclasses(Number):
        if "__eq__" in subcls.__dict__ and not getattr(subcls.__eq__, "_dalgpy_wrapped", False):
            orig_sub_eq = subcls.__eq__
            subcls._dalgpy_orig_eq = orig_sub_eq  # type: ignore[attr-defined]
            subcls.__eq__ = _make_safe_eq(orig_sub_eq)  # type: ignore[method-assign]
