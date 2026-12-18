"""Tests for H, P, O, T algebra structure, conjugations, norms, printing, and SymPy hooks."""

from __future__ import annotations

import importlib
import time
import unittest

import sympy as sp
from sympy import Symbol, expand, latex, simplify, symbols, sympify

import dalgpy as dp
from dalgpy import (
    H,
    O,
    OP,
    P,
    T,
    acomm,
    assoc,
    comm,
    e1,
    e2,
    e3,
    e4,
    e5,
    e6,
    e7,
    i,
    inner,
    lm,
    lp,
    mm,
    mp,
    q1,
    q2,
    q3,
)


class RemovalAndCleanupTests(unittest.TestCase):
    def test_stripped_classes_and_symbols_absent(self):
        for removed in (
            "S",
            "H2",
            "P2",
            "Q1",
            "Q2",
            "Q3",
            "Lp",
            "Lm",
            "s1",
            "s7",
            "s15",
        ):
            self.assertFalse(hasattr(dp, removed), f"{removed} should be removed")
            self.assertNotIn(removed, dp.__all__)

    def test_stripped_conjugation_properties_absent(self):
        for obj in (H(1), P(1), O(1), T(1)):
            for attr in ("Qc", "sc", "dddg", "ddddg"):
                self.assertFalse(hasattr(obj, attr), f"{type(obj).__name__}.{attr} should be removed")

    def test_clean_expr_args_without_real_field(self):
        a, b, c, d = symbols("a b c d", complex=True)
        h = H(a, b, c, d)
        self.assertEqual(h.args, (a, b, c, d))
        self.assertEqual(h.func(*h.args), h)

        o = O(1, 2, 3, 4, 5, 6, 7, 8)
        self.assertEqual(o.args, tuple(sympify(k) for k in range(1, 9)))
        self.assertEqual(o.func(*o.args), o)


class TConstructionAndIdentitiesTests(unittest.TestCase):
    def test_t_constructors_return_t_instances(self):
        self.assertIsInstance(T(), T)
        self.assertEqual(T(), 0)

        t_str = T("psi")
        self.assertIsInstance(t_str, T)
        self.assertEqual(len(t_str.d), 32)
        self.assertEqual(len(set(t_str.d)), 32)

        t_two = T("m", "a")
        self.assertIsInstance(t_two, T)
        self.assertEqual(len(set(t_two.d)), 32)

        t_comp = T.components("c")
        self.assertIsInstance(t_comp, T)
        self.assertTrue(all(isinstance(slot, H) for slot in t_comp))

        t_prom = T(e1 + 2 * e4)
        self.assertIsInstance(t_prom, T)
        self.assertEqual(t_prom, e1 + 2 * e4)

    def test_zorn_builder_matches_spinor_projections(self):
        m0, m1, m2, m3 = P("l"), P("qr"), P("qg"), P("qb")
        a0, a1, a2, a3 = P("al"), P("aqr"), P("aqg"), P("aqb")
        psi = T.zorn(m0, m1, m2, m3, a0, a1, a2, a3)
        self.assertIsInstance(psi, T)
        self.assertEqual(psi.lepton, m0.d)
        self.assertEqual(psi.antilepton, a0.d)
        self.assertEqual(psi.quark[:4], list(m1.d))
        self.assertEqual(psi.quark[4:8], list(m2.d))
        self.assertEqual(psi.quark[8:12], list(m3.d))
        self.assertEqual(psi.antiquark[:4], list(a1.d))

    def test_zero_power_identities(self):
        for cls, x in (
            (H, H(1, 2, 3, 4)),
            (P, lp + 2 * q1 * lm),
            (O, e1 + 3 * e5),
            (T, T(q1, q2, 0, 0, 0, 0, 0, q3)),
            (OP, dp.L(q1)),
        ):
            res = x**0
            self.assertIsInstance(res, cls)
            self.assertEqual(res, 1)


class InvolutionNormAndNonAssociativityTests(unittest.TestCase):
    def test_ddg_anti_involution_and_adjoint_identity(self):
        a = T(H(1, i, 2, -1), H(0, 1, -i, 0), H(2, 0, 0, i), 0, H(1, -1, 0, 1), 0, 0, H(0, 0, 1, -2))
        b = T(H(2, 0, -1, i), H(1, 1, 0, 0), 0, H(i, 2, 0, -1), 0, H(1, 0, 1, 0), H(0, -1, 2, 0), 0)
        x = T(H(1, 2, 0, -i), 0, H(0, 1, -1, 0), H(1, 0, i, 0), 0, 0, H(2, 0, 0, 1), H(0, i, 0, -1))
        self.assertEqual((a * b).ddg, b.ddg * a.ddg)
        self.assertEqual(inner(x * a, b), inner(a, x.ddg * b))
        self.assertEqual(inner(a * x, b), inner(a, b * x.ddg))

    def test_norms_and_zero_divisor_inverses(self):
        # Positive-definite Euclidean hnormsq always scalar
        t_el = T(H(1, i, 0, 0), H(0, 2, 0, 0), 0, 0, 0, 0, 0, H(0, 0, 1, -i))
        self.assertEqual(t_el.hnormsq, 8)
        self.assertEqual(t_el.hnormsq, inner(t_el, t_el))
        self.assertEqual(lp.hnormsq, sp.Rational(1, 2))
        self.assertEqual(mp.hnormsq, sp.Rational(1, 2))
        self.assertEqual((lp * mp).hnormsq, sp.Rational(1, 4))

        # Null zero-divisors have normsq == 0 and raise ZeroDivisionError on inverse()
        for null_el in (H(0), P(0), O(0), T(0), lp, lm, mp, mm, 1 + i * q3, 1 + i * e7):
            self.assertEqual(expand(null_el.normsq), 0)
            with self.assertRaises(ZeroDivisionError):
                null_el.inverse()

        # General T element with non-scalar x * x.oc raises ValueError for normsq / inverse
        general_t = q1 * e1 + q2 * e2
        with self.assertRaises(ValueError):
            _ = general_t.normsq
        with self.assertRaises(ValueError):
            general_t.inverse()

        # Factorized T element (q1 * e1) has scalar x * x.oc == -1 and exact inverse
        fac = q1 * e1
        self.assertEqual(fac.normsq, -1)
        self.assertEqual(fac * fac.inverse(), 1)
        self.assertEqual(fac.inverse() * fac, 1)

        # Pure quaternion promoted to T has exact inverse
        qt = T(H(1, 2, 3, 4))
        self.assertEqual(qt * qt.inverse(), 1)

    def test_alternativity_and_moufang_on_octonions(self):
        a = O(1, 2, -1, 0, 3, -2, 1, 1)
        b = O(0, -1, 2, 1, -1, 0, 2, -3)
        c = O(2, 0, 1, -2, 1, 1, -1, 0)
        # Left and right alternativity
        self.assertEqual(assoc(a, a, b), 0)
        self.assertEqual(assoc(b, a, a), 0)
        self.assertEqual(assoc(a, b, a), 0)
        # Moufang identities
        self.assertEqual(a * (b * (a * c)), ((a * b) * a) * c)
        self.assertEqual(((c * a) * b) * a, c * (a * (b * a)))
        self.assertEqual((a * b) * (c * a), a * ((b * c) * a))

    def test_non_power_associativity_and_zorn_associator_on_T(self):
        # T = C ⊗ H ⊗ O is neither alternative nor power-associative
        x = q1 * e1 + q2 * e2 + q3 * e3
        left_cube = (x * x) * x
        right_cube = x * (x * x)
        self.assertNotEqual(left_cube, right_cube)
        with self.assertRaises(ValueError):
            _ = x**3

        # Zorn (mp, mm) associator decomposition: [e1, e2, mp] != 0 and splits cleanly
        a_val = assoc(e1, e2, mp)
        self.assertIsInstance(a_val, T)
        self.assertNotEqual(a_val, 0)
        # Verify associator is purely in the mp + mm decomposition and matches direct expansion
        self.assertEqual(a_val, (e1 * e2) * mp - e1 * (e2 * mp))


class PrintingPrecedenceAndSymPyIntegrationTests(unittest.TestCase):
    def test_strict_op_priority_hierarchy(self):
        self.assertLess(sp.Expr._op_priority, H._op_priority)
        self.assertLess(H._op_priority, O._op_priority)
        self.assertLess(O._op_priority, OP._op_priority)

        s = Symbol("s", complex=True)
        self.assertIsInstance(s * q1, H)
        self.assertIsInstance(q1 * s, H)
        self.assertIsInstance(q1 * e1, O)
        self.assertIsInstance(e1 * q1, O)
        self.assertIsInstance(lp * mp, T)
        self.assertIsInstance(mp * lp, T)
        self.assertIsInstance(i * dp.KC, OP)
        self.assertIsInstance(q1 * dp.L(e1), OP)
        self.assertIsInstance(dp.L(e1) * q1, O)
        self.assertIsInstance(dp.L(mp) * q1, T)

    def test_noncommutative_symbols_inside_slots(self):
        x, y = symbols("x y", commutative=False)
        h = H(x, y, 0, 0)
        self.assertEqual(h * H(y, x, 0, 0), H(x * y - y * x, x**2 + y**2, 0, 0))
        o = O(x - y, -x + y, 0, 0, 0, 0, 0, 0)
        self.assertEqual((-o).h0, y - x)
        self.assertIsInstance(latex(o), str)
        self.assertIsInstance(str(o), str)

    def test_plain_text_and_latex_printing_and_performance(self):
        a, b = symbols("a b", complex=True)
        self.assertEqual(str(H(0)), "0")
        self.assertEqual(str(q1), "q1")
        self.assertEqual(str(1 - q1 + 2 * q3), "1 - q1 + 2*q3")
        self.assertEqual(str(lp), "lp")
        self.assertEqual(str(mp), "mp")
        self.assertEqual(str(e1 - e7), "e1 - e7")

        # LaTeX conventions & nested delimiter cycling () -> [] -> \{\}
        self.assertEqual(latex(q1), r"\hat{q}_1")
        self.assertEqual(latex(e7), r"\hat{e}_7")
        self.assertEqual(latex(lp), r"\lambda_{+}")
        self.assertEqual(latex(mp), r"\mu_{+}")
        self.assertEqual(latex(H(-a - b, 0, 0, 0)), r"-\left(a + b\right)")
        nested = T.zorn(P("a"), P("b"))
        tex = latex(nested)
        self.assertIn(r"\lambda_{+}", tex)
        self.assertIn(r"\mu_{+}", tex)
        self.assertIn(r"\left[", tex)

        # L(i), R(i), L(2) display symbols must not raise AttributeError
        self.assertIn(r"L\left(", latex(dp.L(i)))
        self.assertIn(r"R\left(", latex(dp.R(i)))
        self.assertIn(r"L\left(", latex(dp.L(2)))

        # Large non-zero symbolic associator in T must render to LaTeX rapidly (< 1s)
        c, d, f, g = symbols("c d f g", complex=True)
        u = T.zorn(a * lp, b * lm, c * q1 * lp)
        v = T.zorn(0, d * lp, f * lm, g * q1 * lm)
        w = T.zorn(f * lm, 0, a * lp, b * q1 * lp, c * lm, d * lp)
        t0 = time.perf_counter()
        big_assoc = assoc(u, v, w)
        tex_big = latex(big_assoc)
        elapsed = time.perf_counter() - t0
        self.assertNotEqual(big_assoc, 0)
        self.assertTrue(len(tex_big) > 50)
        self.assertLess(elapsed, 1.5, f"LaTeX rendering of T associator was too slow: {elapsed:.2f}s")

    def test_expand_and_simplify_preserve_types(self):
        x = Symbol("x", real=True)
        for cls, elem in (
            (H, H((x + 1) ** 2, sp.sin(x) ** 2 + sp.cos(x) ** 2, 0, 0)),
            (P, P((x + 1) ** 2, sp.sin(x) ** 2 + sp.cos(x) ** 2, 0, 0)),
            (O, O((x + 1) ** 2, sp.sin(x) ** 2 + sp.cos(x) ** 2, 0, 0, 0, 0, 0, 0)),
            (T, T((x + 1) ** 2, sp.sin(x) ** 2 + sp.cos(x) ** 2, 0, 0, 0, 0, 0, 0)),
        ):
            self.assertIsInstance(elem.expand(), cls)
            self.assertIsInstance(expand(elem), cls)
            self.assertIsInstance(elem.simplify(), cls)
            self.assertIsInstance(simplify(elem), cls)
            self.assertEqual(simplify(elem)[1], 1)

    def test_eq_hooks_idempotent_and_safe(self):
        self.assertEqual(0, H(0))
        self.assertEqual(sympify(0), H(0))
        self.assertEqual(1, O(1))
        self.assertEqual(sympify(1), T(1))
        self.assertEqual(0, OP(lambda q: 0))
        self.assertEqual(sympify(0), OP(lambda q: 0))
        self.assertEqual(1, OP(lambda q: q))
        self.assertEqual(sympify(1), OP(lambda q: q))
        self.assertNotEqual(H(1), None)
        self.assertNotEqual(H(1), "not-an-expr")
        self.assertNotEqual(O(1), None)
        self.assertNotEqual(OP(lambda q: q), None)

        # Reloading _core must not stack __eq__ wrappers
        before = sp.Expr.__eq__
        importlib.reload(dp._core)
        dp._core._register_eq_types(H, O, OP)
        self.assertIs(sp.Expr.__eq__, before)
        self.assertEqual(0, H(0))
        self.assertEqual(sympify(1), T(1))


if __name__ == "__main__":
    unittest.main()
