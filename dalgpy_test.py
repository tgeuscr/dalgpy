#!/home/m/packages/anaconda3/envs/sym/bin/python

import unittest
from dalgpy import *
from sympy  import symbols, expand, simplify, cos, sin, cosh, sinh, sqrt, Matrix, symarray

class QuaternionTests(unittest.TestCase):
    def test_quaternion_construction_symbolic(self):
        a0, a1, a2, a3 = symarray("a", 4, complex= True)        
        self.assertEqual(H("a"),
            H(a0, a1, a2, a3)
        )

    def test_quaternion_construction_explicit(self):
        a0, a1, a2, a3 = symarray("a", 4, complex= True)
        self.assertEqual(H("a"),
            a0 + a1*q1 + a2*q2 + a3*q3
        )

    def test_addition_quaternions(self):
        a, b = H("a"), H("b")
        a0, a1, a2, a3 = a
        b0, b1, b2, b3 = b
        self.assertEqual(a+b, H(
            a0 + b0,
            a1 + b1,
            a2 + b2,
            a3 + b3)
        )

    def test_addition_quaternions_scalar(self):
        a, b = H("a"), symbols("b", complex= True)
        a0, a1, a2, a3 = a
        self.assertEqual(a+b,
            H(a0 + b, a1, a2, a3)
        )

    def test_addition_scalar_quaternions(self):
        a, b = H("a"), symbols("b", complex= True)
        a0, a1, a2, a3 = a
        self.assertEqual(b+a,
            H(b + a0, a1, a2, a3)
        )

    def test_subtraction_quaternions(self):
        a, b = H("a"), H("b")
        a0, a1, a2, a3 = a
        b0, b1, b2, b3 = b
        self.assertEqual(a-b, H(
            a0 - b0,
            a1 - b1,
            a2 - b2,
            a3 - b3)
        )

    def test_subtraction_quaternions_scalar(self):
        a, b = H("a"), symbols("b", complex= True)
        a0, a1, a2, a3 = a
        self.assertEqual(a-b,
            H(a0 - b, a1, a2, a3)
        )

    def test_subtraction_scalar_quaternions(self):
        a, b = H("a"), symbols("b", complex= True)
        a0, a1, a2, a3 = a
        self.assertEqual(b-a,
            H(b - a0, -a1, -a2, -a3)
        )

    def test_product_table(self):
        self.assertEqual(q1*q2,  q3)
        self.assertEqual(q2*q3,  q1)
        self.assertEqual(q3*q1,  q2)
        self.assertEqual(q2*q1, -q3)
        self.assertEqual(q3*q2, -q1)
        self.assertEqual(q1*q3, -q2)

    def test_product_quaternions(self):
        a, b = H("a"), H("b")
        a0, a1, a2, a3 = a
        b0, b1, b2, b3 = b
        self.assertEqual(a*b, H(
            a0*b0 - a1*b1 - a2*b2 - a3*b3,
            a1*b0 + a0*b1 - a3*b2 + a2*b3,
            a2*b0 + a3*b1 + a0*b2 - a1*b3,
            a3*b0 - a2*b1 + a1*b2 + a0*b3)
        )

    def test_product_quaternions_scalar(self):
        a, b = H("a"), symbols("b", complex= True)
        a0, a1, a2, a3 = a
        self.assertEqual(a*b,
            H(a0*b, a1*b, a2*b, a3*b)
        )

    def test_product_scalar_quaternions(self):
        a, b = H("a"), symbols("b", complex= True)
        a0, a1, a2, a3 = a
        self.assertEqual(b*a,
            H(b*a0, b*a1, b*a2, b*a3)
        )

    def test_division_quaternions(self):
        a, b = H("a"), H("b")
        self.assertEqual(a/b, a*(b.qc/(b*b.qc)))

    def test_quaternion_equality(self):
        a = symbols("a", complex= True)
        self.assertEqual(q1**2, -1)
        self.assertEqual(q2**2, -1)
        self.assertEqual(q3**2, -1)
        self.assertEqual(-1, q1**2)
        self.assertEqual(-1, q2**2)
        self.assertEqual(-1, q3**2)
        self.assertEqual(H(0), 0)
        self.assertEqual(H(a), a)
        self.assertEqual(H(i), i)
        self.assertEqual(0, H(0))
        self.assertEqual(a, H(a))
        self.assertEqual(i, H(i))

    def test_exponential(self):
        t = symbols(r"\theta", positive= True)
        self.assertEqual((q1*t).exp(), cos(t) + sin(t)*q1)
        self.assertEqual((q2*t).exp(), cos(t) + sin(t)*q2)
        self.assertEqual((q3*t).exp(), cos(t) + sin(t)*q3)

    def test_log(self):
        t = symbols(r"\theta", positive= True)
        self.assertEqual((q1*t).log().exp(), q1*t)
        self.assertEqual((q2*t).log().exp(), q2*t)
        self.assertEqual((q3*t).log().exp(), q3*t)

    def test_product_as_matrix_actions(self):
        a, b = H("a"), H("b")
        self.assertEqual((a*b).v, a.lm*b.v)
        self.assertEqual((a*b).v, b.rm*a.v)

    def test_complex_matrix_isomorphism(self):
        a, b = H("a"), H("b")
        self.assertEqual(expand((a*b).cm), expand(a.cm*b.cm))

class DiracTests(unittest.TestCase):
    def test_dirac_spinor_construction(self):
        aLp, aLm, aRp, aRm = symbols(r"a_L^{+} a_L^{-} a_R^{+} a_R^{-}", complex= True)
        self.assertEqual(P("a"),
            (aLp + aLm*q1)*lp + (aRp + aRm*q1)*lm
        )
        ap, am, bp, bm = symbols(r"a^{+} a^{-} b^{+} b^{-}", complex= True)
        self.assertEqual(P("a", "b"),
            (ap + am*q1)*lp + (bp + bm*q1)*lm
        )

    def test_gamma_actions(self):
        a = P("a")
        self.assertEqual((G0*a).d, Matrix(
            (
                (H( ).cm, H(1).cm),
                (H(1).cm, H( ).cm),
            )
        )*a.d)
        self.assertEqual((G1*a).d, Matrix(
            (
                ( H(     ).cm, H(-i*q1).cm),
                (-H(-i*q1).cm, H(     ).cm),
            )
        )*a.d)
        self.assertEqual((G2*a).d, Matrix(
            (
                ( H(     ).cm, H(-i*q2).cm),
                (-H(-i*q2).cm, H(     ).cm),
            )
        )*a.d)
        self.assertEqual((G3*a).d, Matrix(
            (
                ( H(     ).cm, H(-i*q3).cm),
                (-H(-i*q3).cm, H(     ).cm),
            )
        )*a.d)

    def test_lorentz_rotations(self):
        a, t = P("a"), symbols(r"\theta", positive= True)
        self.assertEqual(expand((expG12(t)*a).d), simplify(expand(Matrix(
            (
                ((q3*t).exp().cm, H().cm),
                (H().cm, (q3*t).exp().cm),
            )
        )*a.d)))
        self.assertEqual(expand((expG23(t)*a).d), simplify(expand(Matrix(
            (
                ((q1*t).exp().cm, H().cm),
                (H().cm, (q1*t).exp().cm),
            )
        )*a.d)))
        self.assertEqual(expand((expG31(t)*a).d), simplify(expand(Matrix(
            (
                ((q2*t).exp().cm, H().cm),
                (H().cm, (q2*t).exp().cm),
            )
        )*a.d)))

    def test_lorentz_boosts(self):
        a, t = P("a"), symbols(r"\theta", positive= True)
        self.assertEqual(expand((expG03(t)*a).d), simplify(expand(Matrix(
            (
                ((i*q3*t).exp().cm,  H().cm),
                (H().cm, (-i*q3*t).exp().cm),
            )
        )*a.d)))
        self.assertEqual(expand((expG01(t)*a).d), simplify(expand(Matrix(
            (
                ((i*q1*t).exp().cm,  H().cm),
                (H().cm, (-i*q1*t).exp().cm),
            )
        )*a.d)))
        self.assertEqual(expand((expG02(t)*a).d), simplify(expand(Matrix(
            (
                ((i*q2*t).exp().cm,  H().cm),
                (H().cm, (-i*q2*t).exp().cm),
            )
        )*a.d)))

class OctonionTests(unittest.TestCase):
    def test_octonion_construction(self):
        a0, a1, a2, a3, a4, a5, a6, a7 = symarray("a", 8, complex= True)        
        self.assertEqual(O("a"),
            O(a0, a1, a2, a3, a4, a5, a6, a7)
        )

    def test_addition_octonions(self):
        a, b = O(*((H(f"a^{j}") for j in range(8)))), O(*((H(f"b^{j}") for j in range(8))))
        a0, a1, a2, a3, a4, a5, a6, a7 = a
        b0, b1, b2, b3, b4, b5, b6, b7 = b
        self.assertEqual(a+b, O(
            a0 + b0,
            a1 + b1,
            a2 + b2,
            a3 + b3,
            a4 + b4,
            a5 + b5,
            a6 + b6,
            a7 + b7)
        )

    def test_addition_octonions_scalar(self):
        a, b = O(*((H(f"a^{j}") for j in range(8)))), H("b")
        a0, a1, a2, a3, a4, a5, a6, a7 = a
        self.assertEqual(a+b,
            O(a0 + b, a1, a2, a3, a4, a5, a6, a7)
        )

    def test_addition_scalar_octonions(self):
        a, b = O(*((H(f"a^{j}") for j in range(8)))), H("b")
        a0, a1, a2, a3, a4, a5, a6, a7 = a
        self.assertEqual(b+a,
            O(b + a0, a1, a2, a3, a4, a5, a6, a7)
        )

    def test_subtraction_octonions(self):
        a, b = O(*((H(f"a^{j}") for j in range(8)))), O(*((H(f"b^{j}") for j in range(8))))
        a0, a1, a2, a3, a4, a5, a6, a7 = a
        b0, b1, b2, b3, b4, b5, b6, b7 = b
        self.assertEqual(a-b, O(
            a0 - b0,
            a1 - b1,
            a2 - b2,
            a3 - b3,
            a4 - b4,
            a5 - b5,
            a6 - b6,
            a7 - b7)
        )

    def test_subtraction_quaternions_scalar(self):
        a, b = O(*((H(f"a^{j}") for j in range(8)))), H("b")
        a0, a1, a2, a3, a4, a5, a6, a7 = a
        self.assertEqual(a-b,
            O(a0 - b, a1, a2, a3, a4, a5, a6, a7)
        )

    def test_subtraction_scalar_quaternions(self):
        a, b = O(*((H(f"a^{j}") for j in range(8)))), H("b")
        a0, a1, a2, a3, a4, a5, a6, a7 = a
        self.assertEqual(b-a,
            O(b - a0, -a1, -a2, -a3, -a4, -a5, -a6, -a7)
        )

    def test_product_table(self):
        self.assertEqual(e1*e2,  e4)
        self.assertEqual(e2*e4,  e1)
        self.assertEqual(e4*e1,  e2)
        self.assertEqual(e2*e1, -e4)
        self.assertEqual(e4*e2, -e1)
        self.assertEqual(e1*e4, -e2)
        self.assertEqual(e1*e5,  e6)
        self.assertEqual(e5*e6,  e1)
        self.assertEqual(e6*e1,  e5)
        self.assertEqual(e5*e1, -e6)
        self.assertEqual(e6*e5, -e1)
        self.assertEqual(e1*e6, -e5)
        self.assertEqual(e2*e3,  e5)
        self.assertEqual(e3*e5,  e2)
        self.assertEqual(e5*e2,  e3)
        self.assertEqual(e3*e2, -e5)
        self.assertEqual(e5*e3, -e2)
        self.assertEqual(e2*e5, -e3)
        self.assertEqual(e4*e6,  e3)
        self.assertEqual(e6*e3,  e4)
        self.assertEqual(e3*e4,  e6)
        self.assertEqual(e6*e4, -e3)
        self.assertEqual(e3*e6, -e4)
        self.assertEqual(e4*e3, -e6)
        self.assertEqual(e7*e2,  e6)
        self.assertEqual(e2*e6,  e7)
        self.assertEqual(e6*e7,  e2)
        self.assertEqual(e2*e7, -e6)
        self.assertEqual(e6*e2, -e7)
        self.assertEqual(e7*e6, -e2)
        self.assertEqual(e7*e1,  e3)
        self.assertEqual(e1*e3,  e7)
        self.assertEqual(e3*e7,  e1)
        self.assertEqual(e1*e7, -e3)
        self.assertEqual(e3*e1, -e7)
        self.assertEqual(e7*e3, -e1)
        self.assertEqual(e7*e4,  e5)
        self.assertEqual(e4*e5,  e7)
        self.assertEqual(e5*e7,  e4)
        self.assertEqual(e4*e7, -e5)
        self.assertEqual(e5*e4, -e7)
        self.assertEqual(e7*e5, -e4)

    def test_product_octonions(self):
        a, b = O(*((H(f"a^{j}") for j in range(8)))), O(*((H(f"b^{j}") for j in range(8))))
        a0, a1, a2, a3, a4, a5, a6, a7 = a
        b0, b1, b2, b3, b4, b5, b6, b7 = b
        self.assertEqual(a*b, O(
            a0*b0 - a1*b1 - a2*b2 - a3*b3 - a4*b4 - a5*b5 - a6*b6 - a7*b7,
            a1*b0 + a0*b1 - a4*b2 - a7*b3 + a2*b4 - a6*b5 + a5*b6 + a3*b7,
            a2*b0 + a4*b1 + a0*b2 - a5*b3 - a1*b4 + a3*b5 - a7*b6 + a6*b7,
            a3*b0 + a7*b1 + a5*b2 + a0*b3 - a6*b4 - a2*b5 + a4*b6 - a1*b7,
            a4*b0 - a2*b1 + a1*b2 + a6*b3 + a0*b4 - a7*b5 - a3*b6 + a5*b7,
            a5*b0 + a6*b1 - a3*b2 + a2*b3 + a7*b4 + a0*b5 - a1*b6 - a4*b7,
            a6*b0 - a5*b1 + a7*b2 - a4*b3 + a3*b4 + a1*b5 + a0*b6 - a2*b7,
            a7*b0 - a3*b1 - a6*b2 + a1*b3 - a5*b4 + a4*b5 + a2*b6 + a0*b7)
        )

    def test_product_octonion_scalar(self):
        a, b = O(*((H(f"a^{j}") for j in range(8)))), H("b")
        a0, a1, a2, a3, a4, a5, a6, a7 = a
        self.assertEqual(a*b,
            O(a0*b, a1*b, a2*b, a3*b, a4*b, a5*b, a6*b, a7*b)
        )

    def test_product_scalar_octonion(self):
        a, b = O(*((H(f"a^{j}") for j in range(8)))), H("b")
        a0, a1, a2, a3, a4, a5, a6, a7 = a
        self.assertEqual(b*a,
            O(b*a0, b*a1, b*a2, b*a3, b*a4, b*a5, b*a6, b*a7)
        )

    def test_division_octonions(self):
        a, b = O("a"), O("b")
        self.assertEqual(a/b, a*(b.oc/(b*b.oc)))

    def test_quaternion_equality(self):
        a, b = symbols("a", complex= True), H("b")
        self.assertEqual(e1**2, -1)
        self.assertEqual(e2**2, -1)
        self.assertEqual(e3**2, -1)
        self.assertEqual(e4**2, -1)
        self.assertEqual(e5**2, -1)
        self.assertEqual(e6**2, -1)
        self.assertEqual(e7**2, -1)
        self.assertEqual(-1, e1**2)
        self.assertEqual(-1, e2**2)
        self.assertEqual(-1, e3**2)
        self.assertEqual(-1, e4**2)
        self.assertEqual(-1, e5**2)
        self.assertEqual(-1, e6**2)
        self.assertEqual(-1, e7**2)
        self.assertEqual(O(0), 0)
        self.assertEqual(O(a), a)
        self.assertEqual(O(i), i)
        self.assertEqual(O(0), H(0))
        self.assertEqual(O(a), H(a))
        self.assertEqual(O(i), H(i))
        self.assertEqual(0, O(0))
        self.assertEqual(a, O(a))
        self.assertEqual(i, O(i))
        self.assertEqual(H(0), O(0))
        self.assertEqual(H(a), O(a))
        self.assertEqual(H(i), O(i))
        self.assertEqual(O(b), b)
        self.assertEqual(b, O(b))

    """def test_exponential(self):
        t = symbols(r"\theta", positive= True)
        self.assertEqual((q1*t).exp(), cos(t) + sin(t)*q1)
        self.assertEqual((q2*t).exp(), cos(t) + sin(t)*q2)
        self.assertEqual((q3*t).exp(), cos(t) + sin(t)*q3)

    def test_log(self):
        t = symbols(r"\theta", positive= True)
        self.assertEqual((q1*t).log().exp(), q1*t)
        self.assertEqual((q2*t).log().exp(), q2*t)
        self.assertEqual((q3*t).log().exp(), q3*t)

    def test_product_as_matrix_actions(self):
        a, b = H("a"), H("b")
        self.assertEqual((a*b).v, a.lm*b.v)
        self.assertEqual((a*b).v, b.rm*a.v)"""

class DixonTests(unittest.TestCase):
    def test_gellmann_actions(self):
        Psi = T.spinor(r"\psi")
        O4 = H( ).lm
        I4 = H(1).lm
        self.assertEqual((GM1*Psi).lepton,
            O4*Psi.lepton
        )
        self.assertEqual((GM1*Psi).quark,
            Matrix(
                ((O4, O4,  O4),
                 (O4, O4, -I4),
                 (O4, I4,  O4))
            )*Psi.quark
        )
        self.assertEqual((GM1*Psi).antilepton,
            O4*Psi.antilepton
        )
        self.assertEqual((GM1*Psi).antiquark,
            Matrix(
                ((O4, O4,  O4),
                 (O4, O4, -I4),
                 (O4, I4,  O4))
            ).conjugate()*Psi.antiquark
        )
        self.assertEqual((GM3*Psi).lepton,
            O4*Psi.lepton
        )
        self.assertEqual((GM3*Psi).quark,
            Matrix(
                ((O4,   O4,   O4),
                 (O4,   O4, i*I4),
                 (O4, i*I4,   O4))
            )*Psi.quark
        )
        self.assertEqual((GM3*Psi).antilepton,
            O4*Psi.antilepton
        )
        self.assertEqual((GM3*Psi).antiquark,
            Matrix(
                ((O4,   O4,   O4),
                 (O4,   O4, i*I4),
                 (O4, i*I4,   O4))
            ).conjugate()*Psi.antiquark
        )
        self.assertEqual((GM2*Psi).lepton,
            O4*Psi.lepton
        )
        self.assertEqual((GM2*Psi).quark,
            Matrix(
                ((O4, O4, -I4),
                 (O4, O4,  O4),
                 (I4, O4,  O4))
            )*Psi.quark
        )
        self.assertEqual((GM2*Psi).antilepton,
            O4*Psi.antilepton
        )
        self.assertEqual((GM2*Psi).antiquark,
            Matrix(
                ((O4, O4, -I4),
                 (O4, O4,  O4),
                 (I4, O4,  O4))
            ).conjugate()*Psi.antiquark
        )
        self.assertEqual((GM6*Psi).lepton,
            O4*Psi.lepton
        )
        self.assertEqual((GM6*Psi).quark,
            Matrix(
                ((  O4, O4, i*I4),
                 (  O4, O4,   O4),
                 (i*I4, O4,   O4))
            )*Psi.quark
        )
        self.assertEqual((GM6*Psi).antilepton,
            O4*Psi.antilepton
        )
        self.assertEqual((GM6*Psi).antiquark,
            Matrix(
                ((  O4, O4, i*I4),
                 (  O4, O4,   O4),
                 (i*I4, O4,   O4))
            ).conjugate()*Psi.antiquark
        )
        self.assertEqual((GM4*Psi).lepton,
            O4*Psi.lepton
        )
        self.assertEqual((GM4*Psi).quark,
            Matrix(
                ((O4, -I4, O4),
                 (I4,  O4, O4),
                 (O4,  O4, O4))
            )*Psi.quark
        )
        self.assertEqual((GM4*Psi).antilepton,
            O4*Psi.antilepton
        )
        self.assertEqual((GM4*Psi).antiquark,
            Matrix(
                ((O4, -I4, O4),
                 (I4,  O4, O4),
                 (O4,  O4, O4))
            ).conjugate()*Psi.antiquark
        )
        self.assertEqual((GM5*Psi).lepton,
            O4*Psi.lepton
        )
        self.assertEqual((GM5*Psi).quark,
            Matrix(
                ((  O4, i*I4, O4),
                 (i*I4,   O4, O4),
                 (  O4,   O4, O4))
            )*Psi.quark
        )
        self.assertEqual((GM5*Psi).antilepton,
            O4*Psi.antilepton
        )
        self.assertEqual((GM5*Psi).antiquark,
            Matrix(
                ((  O4, i*I4, O4),
                 (i*I4,   O4, O4),
                 (  O4,   O4, O4))
            ).conjugate()*Psi.antiquark
        )
        self.assertEqual((GM7*Psi).lepton,
            O4*Psi.lepton
        )
        self.assertEqual((GM7*Psi).quark,
            Matrix(
                ((i*I4,    O4, O4),
                 (  O4, -i*I4, O4),
                 (  O4,    O4, O4))
            )*Psi.quark
        )
        self.assertEqual((GM7*Psi).antilepton,
            O4*Psi.antilepton
        )
        self.assertEqual((GM7*Psi).antiquark,
            Matrix(
                ((i*I4,    O4, O4),
                 (  O4, -i*I4, O4),
                 (  O4,    O4, O4))
            ).conjugate()*Psi.antiquark
        )
        self.assertEqual((GM8*Psi).lepton,
            O4*Psi.lepton
        )
        self.assertEqual((GM8*Psi).quark,
            Matrix(
                ((i*I4/sqrt(3),   O4,              O4        ),
                 (  O4,         i*I4/sqrt(3),      O4        ),
                 (  O4,           O4,         -2*i*I4/sqrt(3)))
            )*Psi.quark
        )
        self.assertEqual((GM8*Psi).antilepton,
            O4*Psi.antilepton
        )
        self.assertEqual((GM8*Psi).antiquark,
            Matrix(
                ((i*I4/sqrt(3),   O4,              O4        ),
                 (  O4,         i*I4/sqrt(3),      O4        ),
                 (  O4,           O4,         -2*i*I4/sqrt(3)))
            ).conjugate()*Psi.antiquark
        )
        self.assertEqual(U8, ( GM7 + sqrt(3)*GM8)/2)
        self.assertEqual(U9, (-GM7 + sqrt(3)*GM8)/2)
        self.assertEqual((U8*Psi).lepton,
            O4*Psi.lepton
        )
        self.assertEqual((U8*Psi).quark,
            Matrix(
                ((i*I4, O4,    O4),
                 (  O4, O4,    O4),
                 (  O4, O4, -i*I4))
            )*Psi.quark
        )
        self.assertEqual((U8*Psi).antilepton,
            O4*Psi.antilepton
        )
        self.assertEqual((U8*Psi).antiquark,
            Matrix(
                ((i*I4, O4,    O4),
                 (  O4, O4,    O4),
                 (  O4, O4, -i*I4))
            ).conjugate()*Psi.antiquark
        )
        self.assertEqual((U9*Psi).lepton,
            O4*Psi.lepton
        )
        self.assertEqual((U9*Psi).quark,
            Matrix(
                ((O4,   O4,    O4),
                 (O4, i*I4,    O4),
                 (O4,   O4, -i*I4))
            )*Psi.quark
        )
        self.assertEqual((U9*Psi).antilepton,
            O4*Psi.antilepton
        )
        self.assertEqual((U9*Psi).antiquark,
            Matrix(
                ((O4,   O4,    O4),
                 (O4, i*I4,    O4),
                 (O4,   O4, -i*I4))
            ).conjugate()*Psi.antiquark
        )

    def test_gellmann_powers(self):
        self.assertEqual(GM1**3, -GM1)
        self.assertEqual(GM2**3, -GM2)
        self.assertEqual(GM3**3, -GM3)
        self.assertEqual(GM4**3, -GM4)
        self.assertEqual(GM5**3, -GM5)
        self.assertEqual(GM6**3, -GM6)
        self.assertEqual(GM7**3, -GM7)
        self.assertEqual( U8**3,  -U8)
        self.assertEqual( U9**3,  -U9)
        self.assertEqual(GM8**8 + 2*GM8**6 + GM8**4 + 4*GM8**2/27, 0)

def main():
    unittest.main()

if __name__ == "__main__":
    main()
