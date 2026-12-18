"""Tests for OP algebra, callability, matrix representations, traces, adjoints, and inner/outer products."""

from __future__ import annotations

import unittest

import sympy as sp
from sympy import Matrix, Rational, SparseMatrix, Symbol, expand, re

from dalgpy import (
    C4,
    G0,
    G1,
    G2,
    G3,
    G4,
    G10,
    G11,
    GM1,
    GM7,
    GM8,
    H,
    JF,
    KC,
    KO,
    KQ,
    L,
    M_maj_nuR,
    O,
    OP,
    P,
    Q_em,
    R,
    T,
    U1_BL,
    e1,
    e2,
    e4,
    e7,
    expG01,
    gammaF,
    i,
    inner,
    innerP,
    innerT,
    lm,
    lp,
    mm,
    mp,
    outer,
    outerP,
    outerT,
    q1,
    q2,
    q3,
)


class OperatorCallabilityAndMatricesTests(unittest.TestCase):
    def test_callability_on_scalars_and_algebra_elements(self):
        self.assertEqual(L(q1)(1), q1)
        self.assertEqual(L(i)(q1), i * q1)
        self.assertEqual(R(e1)(1), e1)
        self.assertEqual(KC(i), -i)
        self.assertEqual(KC(lp * mp), lm * mm)
        self.assertEqual(KQ(q1), -q1)
        self.assertEqual(KO(e7), -e7)
        self.assertEqual(G0(lp), G0 * lp)
        self.assertEqual((L(q1) ** 0)(e2), e2)
        self.assertEqual((L(q1) ** 1)(e2), q1 * e2)

    def test_real_matrix_dimensions_and_homomorphism(self):
        # 4x4 on H, 8x8 on P, 16x16 on O, 64x64 on T
        self.assertEqual(L(q1).matrix_real("H").shape, (4, 4))
        self.assertEqual(G0.matrix_real("P").shape, (8, 8))
        self.assertEqual(GM1.matrix_real("O").shape, (16, 16))
        self.assertEqual(KC.matrix_real("T").shape, (64, 64))
        self.assertEqual(G11.matrix_real("T").shape, (64, 64))
        self.assertEqual(M_maj_nuR(2, 3).matrix_real("T").shape, (64, 64))

        # Matrix homomorphism: (A * B).matrix_real() == A.matrix_real() * B.matrix_real()
        pairs = [
            (G0, G1),
            (G4, GM1),
            (KC, L(q1)),
            (G10, G11),
            (JF, gammaF),
            (L(i), KC),
        ]
        for A, B in pairs:
            mA = SparseMatrix(A.matrix_real("T"))
            mB = SparseMatrix(B.matrix_real("T"))
            self.assertEqual(SparseMatrix((A * B).matrix_real("T")), mA * mB)
            self.assertEqual(SparseMatrix((A + B).matrix_real("T")), mA + mB)

        # Space preservation guards
        with self.assertRaises(ValueError):
            L(i).matrix_real("H")
        with self.assertRaises(ValueError):
            L(e1).matrix_real("P")
        with self.assertRaises(ValueError):
            L(q1).matrix_real("O")

    def test_dirac_matrix_compatibility_and_antilinear_guard(self):
        # 4x4 on P
        psi_p = P("a")
        for op in (G0, G1, G2, G3, L(q1), R(q3)):
            M4 = op.matrix_dirac("P")
            self.assertEqual(M4.shape, (4, 4))
            self.assertEqual(expand((op * psi_p).d), expand(M4 * psi_p.d))

        # 32x32 on T
        psi_t = T.zorn(P("l"), P("qr"), P("qg"), P("qb"), P("al"), P("aqr"), P("aqg"), P("aqb"))
        for op in (G0, G4, GM1, GM7, U1_BL, Q_em, gammaF):
            M32 = op.matrix_dirac("T")
            self.assertEqual(M32.shape, (32, 32))
            self.assertEqual(expand((op * psi_t).d), expand(SparseMatrix(M32) * psi_t.d))

        # Homomorphism on matrix_dirac
        self.assertEqual(
            SparseMatrix((G0 * G4).matrix_dirac("T")),
            SparseMatrix(G0.matrix_dirac("T")) * SparseMatrix(G4.matrix_dirac("T")),
        )

        # C-antilinear operators must raise ValueError on matrix_dirac
        for antilin in (KC, C4, G11, JF, M_maj_nuR(1, 0), i * KC):
            with self.assertRaises(ValueError):
                antilin.matrix_dirac("T")

    def test_trace_exact(self):
        id_op = OP(lambda q: q)
        self.assertEqual(id_op.trace("H"), 4)
        self.assertEqual(id_op.trace("P"), 8)
        self.assertEqual(id_op.trace("O"), 16)
        self.assertEqual(id_op.trace("T"), 64)
        self.assertEqual(KC.trace("T"), 0)
        self.assertEqual(KQ.trace("H"), -2)
        self.assertEqual(KO.trace("O"), -12)
        self.assertEqual(G0.trace("T"), 0)
        self.assertEqual(G11.trace("T"), 0)

    def test_exact_real_euclidean_adjointness(self):
        # On the canonical orthonormal R-basis, exact R-adjointness is
        # equivalent to (A.ad).matrix_real("T") == A.matrix_real("T").T !
        u = T(H(1, i, -2, 0), H(0, 1, 0, i), 0, H(2, 0, -i, 1), 0, 0, 0, H(0, -1, 2, 0))
        v = T(H(0, 2, 1, -i), H(1, -1, 0, 0), H(i, 0, 1, 0), 0, H(1, 0, 0, 2), 0, 0, 0)
        a_out = lp * mp + i * q1 * e1 * mp
        b_out = lm * mm - e2 * mp

        # Both C-linear and C-antilinear operators
        r_linear_ops = [
            L(q1 + i * e4),
            R(q2 - i * e7),
            KC,
            KQ,
            KO,
            i * KC,
            KC * i,
            C4,
            G0,
            G4,
            G10,
            G11,
            JF,
            M_maj_nuR(2, -3),
            outer(a_out, b_out),
            outerP(lp, q1 * lm),
            outerT(a_out, b_out),
        ]
        for op in r_linear_ops:
            M = op.matrix_real("T")
            M_ad = op.ad.matrix_real("T")
            self.assertEqual(M_ad, M.T, f"Real transpose adjoint failed for {op}")
            # Also verify directly on generic complex T elements u, v
            lhs = re(inner(op(u), v))
            rhs = re(inner(u, op.ad(v)))
            self.assertEqual(expand(lhs - rhs), 0)

        # C-linear operators additionally satisfy complex inner(A x, y) == inner(x, A.ad y)
        for op in (L(q1 + i * e4), R(q2 - i * e7), G0, G4, GM1, outer(a_out, b_out)):
            self.assertEqual(expand(inner(op(u), v) - inner(u, op.ad(v))), 0)

    def test_symbolic_parameter_operator_equality(self):
        t = Symbol("t", real=True)
        # Parameterized operator equality works cleanly via probe fallback
        self.assertEqual(expG01(t), sp.cosh(t) + sp.sinh(t) * G0 * G1)
        self.assertNotEqual(expG01(t), expG01(-t))


class InnerAndOuterProductTests(unittest.TestCase):
    def test_inner_normalizations_and_edge_cases(self):
        # Pure SymPy scalars
        self.assertEqual(inner(2, 3), 6)
        self.assertEqual(inner(i, i), 1)
        self.assertEqual(inner(i, 1), -i)

        # Exact 1 : 2 : 4 normalization factors
        self.assertEqual(inner(1, 1), 1)
        self.assertEqual(inner(lp, lp), Rational(1, 2))
        self.assertEqual(inner(mp, mp), Rational(1, 2))
        self.assertEqual(inner(lp * mp, lp * mp), Rational(1, 4))

        self.assertEqual(innerP(lp, lp), 1)
        self.assertEqual(innerP(lm, lm), 1)
        self.assertEqual(innerP(lp, lm), 0)

        # Previously crashed with AttributeError: 'Half' object has no attribute 'h0'
        self.assertEqual(innerT(mp, mp), 2)
        self.assertEqual(innerT(e1, e1), 4)
        self.assertEqual(innerT(lp * mp, lp * mp), 1)

        # Exact match with .d.H * .d on P and T
        pa, pb = P("a"), P("b")
        self.assertEqual(innerP(pa, pb), expand((pa.d.H * pb.d)[0, 0]))

        ta = T.zorn(P("a0"), P("a1"), 0, 0, P("a4"), 0, 0, 0)
        tb = T.zorn(P("b0"), P("b1"), 0, 0, P("b4"), 0, 0, 0)
        self.assertEqual(innerT(ta, tb), expand((ta.d.H * tb.d)[0, 0]))

    def test_outer_projectors(self):
        p_lp = outerP(lp, lp)
        self.assertEqual(p_lp(lp), lp)
        self.assertEqual(p_lp(lm), 0)
        self.assertEqual(p_lp * p_lp, p_lp)

        p_state = outerT(lp * mp, lp * mp)
        self.assertEqual(p_state(lp * mp), lp * mp)
        self.assertEqual(p_state(lm * mp), 0)
        self.assertEqual(p_state * p_state, p_state)


if __name__ == "__main__":
    unittest.main()
