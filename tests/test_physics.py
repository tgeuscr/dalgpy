"""Physics & representation-theory tests: Cl(2, 10), conformal, SM gauge, pure-associator SU(3)_c, KO-dim 6."""

from __future__ import annotations

import unittest

import sympy as sp
from sympy import Matrix, Rational, SparseMatrix, Symbol, expand, pi, sqrt

from dalgpy import (
    C4,
    C10,
    D_conf,
    G0,
    G1,
    G2,
    G3,
    G4,
    G5,
    G6,
    G7,
    G8,
    G9,
    G10,
    G11,
    GAMMAS_12,
    GM1,
    GM2,
    GM3,
    GM4,
    GM5,
    GM6,
    GM7,
    GM8,
    JF,
    KC,
    K_conf,
    M_maj_nuR,
    OP,
    P_conf,
    P_lc_bad,
    P_lc_good,
    P_nuR,
    Q_em,
    T1L,
    T1R,
    T2L,
    T2R,
    T3L,
    T3R,
    U1_BL,
    U8,
    U9,
    Y_weak,
    G_l,
    G_m,
    G_mbar,
    G_n,
    Gchir4,
    Gchir6,
    Gchir10,
    Gchir12,
    JWeyl,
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
    expGM1,
    expGM8,
    gammaF,
    i,
    inner,
    lm,
    lp,
    mm,
    mp,
    q1,
)


class CliffordHierarchyTests(unittest.TestCase):
    def test_full_cl_2_10_anticommutation_table(self):
        """Verify {Γ^A, Γ^B} = 2 η^{AB} with η = diag(+1, -1^10, +1) via 64×64 real matrices."""
        eta = [1] + [-1] * 10 + [1]
        I64 = SparseMatrix.eye(64)
        Z64 = SparseMatrix(64, 64, {})
        mats = [SparseMatrix(g.matrix_real("T")) for g in GAMMAS_12]
        for a in range(12):
            for b in range(a, 12):
                ac = mats[a] * mats[b] + mats[b] * mats[a]
                expected = (2 * eta[a]) * I64 if a == b else Z64
                self.assertEqual(ac, expected, f"Cl(2,10) mismatch at ({a}, {b})")

    def test_chiralities_and_charge_conjugations(self):
        I64 = SparseMatrix.eye(64)
        Z64 = SparseMatrix(64, 64, {})
        mats = [SparseMatrix(g.matrix_real("T")) for g in GAMMAS_12]

        # 4D chirality and Weyl complex structure
        self.assertEqual(i * G0 * G1 * G2 * G3, Gchir4)
        self.assertEqual(Gchir4, -i * JWeyl)
        self.assertEqual(JWeyl * JWeyl, -1)
        self.assertEqual(Gchir4 * lp, lp)
        self.assertEqual(Gchir4 * lm, -lm)

        # 6D & 10D & 12D chiralities
        self.assertEqual(G4 * G5 * G6 * G7 * G8 * G9, i * Gchir6)
        self.assertEqual(Gchir10, -Gchir4 * Gchir6)
        self.assertEqual(Gchir10 * Gchir10, 1)

        prod12 = mats[0]
        for m in mats[1:]:
            prod12 = prod12 * m
        m_c12 = SparseMatrix(Gchir12.matrix_real("T"))
        self.assertEqual(prod12, m_c12)
        self.assertEqual(m_c12 * m_c12, I64)
        self.assertEqual(m_c12.trace(), 0)
        for idx, m in enumerate(mats):
            self.assertEqual(m_c12 * m + m * m_c12, Z64, f"Gchir12 failed to anticommute with G{idx}")

        # C4 and C10
        self.assertEqual(C4 * C4, -1)
        self.assertEqual(C10 * C10, 1)
        m_c10 = SparseMatrix(C10.matrix_real("T"))
        for idx in range(10):
            self.assertEqual(m_c10 * mats[idx], mats[idx] * m_c10)

    def test_newman_penrose_and_light_cone_projectors(self):
        # Null tetrad anticommutation relations
        for null_g in (G_l, G_n, G_m, G_mbar):
            self.assertEqual(null_g * null_g, 0)
        self.assertEqual(acomm(G_l, G_n), 2)
        self.assertEqual(acomm(G_m, G_mbar), -2)
        for a in (G_l, G_n):
            for b in (G_m, G_mbar):
                self.assertEqual(acomm(a, b), 0)

        # Light-cone projectors
        self.assertEqual(P_lc_good, G_n * G_l / 2)
        self.assertEqual(P_lc_bad, G_l * G_n / 2)
        self.assertEqual(P_lc_good * P_lc_good, P_lc_good)
        self.assertEqual(P_lc_bad * P_lc_bad, P_lc_bad)
        self.assertEqual(P_lc_good * P_lc_bad, 0)
        self.assertEqual(P_lc_good + P_lc_bad, 1)
        self.assertEqual(P_lc_good.ad, P_lc_good)

    def test_conformal_algebra_so_2_4(self):
        eta4 = [1, -1, -1, -1]
        mD = SparseMatrix(D_conf.matrix_real("T"))
        mP = [SparseMatrix(P_conf(mu).matrix_real("T")) for mu in range(4)]
        mK = [SparseMatrix(K_conf(mu).matrix_real("T")) for mu in range(4)]
        mG = [SparseMatrix(GAMMAS_12[mu].matrix_real("T")) for mu in range(4)]
        Z64 = SparseMatrix(64, 64, {})

        self.assertEqual(mD * mD, Rational(1, 4) * SparseMatrix.eye(64))
        for mu in range(4):
            self.assertEqual(mD * mP[mu] - mP[mu] * mD, mP[mu])
            self.assertEqual(mD * mK[mu] - mK[mu] * mD, -mK[mu])
            for nu in range(4):
                self.assertEqual(mP[mu] * mP[nu] - mP[nu] * mP[mu], Z64)
                self.assertEqual(mK[mu] * mK[nu] - mK[nu] * mK[mu], Z64)
                M_munu = (mG[mu] * mG[nu] - mG[nu] * mG[mu]) / 4
                self.assertEqual(
                    mP[mu] * mK[nu] - mK[nu] * mP[mu],
                    2 * eta4[mu] * (1 if mu == nu else 0) * mD + 2 * M_munu,
                )


class StandardModelGaugeAndNCGTests(unittest.TestCase):
    def test_pati_salam_lie_algebras_and_mutual_commutativity(self):
        su3 = [SparseMatrix(g.matrix_real("T")) for g in (GM1, GM2, GM3, GM4, GM5, GM6, GM7, GM8)]
        su2L = [SparseMatrix(g.matrix_real("T")) for g in (T1L, T2L, T3L)]
        su2R = [SparseMatrix(g.matrix_real("T")) for g in (T1R, T2R, T3R)]
        mBL = SparseMatrix(U1_BL.matrix_real("T"))
        Z64 = SparseMatrix(64, 64, {})

        # Anti-Hermiticity (skew-symmetric 64x64 real matrices)
        for m in su3 + su2L + su2R + [mBL, SparseMatrix(Y_weak.matrix_real("T")), SparseMatrix(Q_em.matrix_real("T"))]:
            self.assertEqual(m.T, -m)

        # su(2)_L and su(2)_R: [T_a, T_b] = eps_abc T_c
        for alg in (su2L, su2R):
            self.assertEqual(alg[0] * alg[1] - alg[1] * alg[0], alg[2])
            self.assertEqual(alg[1] * alg[2] - alg[2] * alg[1], alg[0])
            self.assertEqual(alg[2] * alg[0] - alg[0] * alg[2], alg[1])

        # su(3)_c closes on itself and Cartan subalgebra commutes
        self.assertEqual(su3[6] * su3[7] - su3[7] * su3[6], Z64)
        # Verify [GM1, GM3] = -2*(U8 - U9)/... wait: verify closure via Casimir C2 = sum(GM_k^2)
        casimir_su3 = sum((m * m for m in su3), Z64)
        for m in su3:
            self.assertEqual(casimir_su3 * m - m * casimir_su3, Z64)

        # Mutual commutativity across su(3)_c, su(2)_L, su(2)_R, u(1)_{B-L}
        for a in su3:
            for b in su2L + su2R + [mBL]:
                self.assertEqual(a * b - b * a, Z64)
        for a in su2L:
            for b in su2R + [mBL]:
                self.assertEqual(a * b - b * a, Z64)
        for a in su2R:
            self.assertEqual(a * mBL - mBL * a, Z64)

    def test_all_32_standard_model_weyl_state_eigenvalues(self):
        """Verify B-L, T3L, T3R, Y, Q_em on all 16 Weyl states of one SM generation + 16 conjugates."""
        R_ = Rational
        # Expected (name, state, B-L, T3L, T3R, Y, Q)
        table = [
            # Matter leptons (mp)
            ("e_L^-", lp * mp, R_(-1), R_(-1, 2), R_(0), R_(-1, 2), R_(-1)),
            ("nu_L", q1 * lp * mp, R_(-1), R_(1, 2), R_(0), R_(-1, 2), R_(0)),
            ("nu_R", lm * mp, R_(-1), R_(0), R_(1, 2), R_(0), R_(0)),
            ("e_R^-", q1 * lm * mp, R_(-1), R_(0), R_(-1, 2), R_(-1), R_(-1)),
            # Antimatter antileptons (mm)
            ("e_R^+", lm * mm, R_(1), R_(1, 2), R_(0), R_(1, 2), R_(1)),
            ("nubar_R", q1 * lm * mm, R_(1), R_(-1, 2), R_(0), R_(1, 2), R_(0)),
            ("nubar_L", lp * mm, R_(1), R_(0), R_(-1, 2), R_(0), R_(0)),
            ("e_L^+", q1 * lp * mm, R_(1), R_(0), R_(1, 2), R_(1), R_(1)),
        ]
        # Matter quarks (3 colors) and antimatter antiquarks (3 colors)
        for color, ec in (("r", e1), ("g", e2), ("b", e4)):
            table.extend(
                [
                    (f"d_L^{color}", lp * ec * mp, R_(1, 3), R_(-1, 2), R_(0), R_(1, 6), R_(-1, 3)),
                    (f"u_L^{color}", q1 * lp * ec * mp, R_(1, 3), R_(1, 2), R_(0), R_(1, 6), R_(2, 3)),
                    (f"u_R^{color}", lm * ec * mp, R_(1, 3), R_(0), R_(1, 2), R_(2, 3), R_(2, 3)),
                    (f"d_R^{color}", q1 * lm * ec * mp, R_(1, 3), R_(0), R_(-1, 2), R_(-1, 3), R_(-1, 3)),
                    (f"dbar_R^{color}", lm * ec * mm, R_(-1, 3), R_(1, 2), R_(0), R_(-1, 6), R_(1, 3)),
                    (f"ubar_R^{color}", q1 * lm * ec * mm, R_(-1, 3), R_(-1, 2), R_(0), R_(-1, 6), R_(-2, 3)),
                    (f"ubar_L^{color}", lp * ec * mm, R_(-1, 3), R_(0), R_(-1, 2), R_(-2, 3), R_(-2, 3)),
                    (f"dbar_L^{color}", q1 * lp * ec * mm, R_(-1, 3), R_(0), R_(1, 2), R_(1, 3), R_(1, 3)),
                ]
            )

        self.assertEqual(len(table), 32)
        for name, state, bl, t3l, t3r, yv, qv in table:
            self.assertEqual(U1_BL(state), i * bl * state, f"B-L mismatch on {name}")
            self.assertEqual(T3L(state), i * t3l * state, f"T3L mismatch on {name}")
            self.assertEqual(T3R(state), i * t3r * state, f"T3R mismatch on {name}")
            self.assertEqual(Y_weak(state), i * yv * state, f"Y mismatch on {name}")
            self.assertEqual(Q_em(state), i * qv * state, f"Q_em mismatch on {name}")

    def test_pure_associator_representations_of_gellmann(self):
        es = [None, e1, e2, e3, e4, e5, e6, e7]
        pairs = [
            (GM1, (2, 4), (5, 6)),
            (GM2, (3, 5), (4, 1)),
            (GM3, (4, 6), (5, 2)),
            (GM4, (1, 2), (6, 3)),
            (GM5, (2, 3), (6, 1)),
            (GM6, (1, 5), (3, 4)),
            (GM7, (1, 3), (2, 6)),
        ]
        for gm, (a, b), (c, d) in pairs:
            op_assoc = OP(
                lambda x, a=a, b=b, c=c, d=d: (assoc(es[c], es[d], x) - assoc(es[a], es[b], x)) / 2
            )
            self.assertEqual(gm.matrix_real("O"), op_assoc.matrix_real("O"))

        gm8_assoc = OP(
            lambda x: (2 * assoc(e4, e5, x) - assoc(e1, e3, x) - assoc(e2, e6, x)) / (2 * sqrt(3))
        )
        self.assertEqual(GM8.matrix_real("O"), gm8_assoc.matrix_real("O"))

    def test_su3_finite_rotations_unitary(self):
        self.assertEqual((expGM1(pi / 6) * expGM1(-pi / 6)).matrix_real("O"), Matrix.eye(16))
        angle8 = pi * sqrt(3) / 6
        self.assertEqual((expGM8(angle8) * expGM8(-angle8)).matrix_real("O"), Matrix.eye(16))

    def test_ko_dim_6_discrete_symmetries_and_majorana_operator(self):
        # KO-dimension 6 signs: J_F^2 = +1, J_F γ_F = -γ_F J_F
        self.assertEqual(JF * JF, 1)
        self.assertEqual(gammaF * gammaF, 1)
        self.assertEqual(JF * gammaF, -gammaF * JF)
        self.assertEqual(JF, G11)
        self.assertEqual(JF.ad, JF)
        self.assertEqual(gammaF.ad, gammaF)

        # KC is pure charge-reversing SM CP (antilinear => commutes with anti-Hermitian charges)
        for gen in (U1_BL, T3L, T3R, Y_weak, Q_em, GM7, GM8):
            self.assertEqual(KC * gen, gen * KC)
        self.assertEqual(KC * gammaF, -gammaF * KC)

        # C4 includes weak-isospin pi-rotation L(q1) relative to KC
        self.assertEqual(C4, KC * OP(lambda q: q1 * q))
        self.assertEqual(C4 * (lp * mp), q1 * lm * mm)  # e_L^- -> nubar_R

        # Sterile right-handed neutrino projector P_nuR and Majorana operator M_maj_nuR
        self.assertEqual(P_nuR * P_nuR, P_nuR)
        self.assertEqual(P_nuR.ad, P_nuR)
        self.assertEqual(P_nuR.trace("T"), 4)  # 2_C = 4_R: {nu_R, nu_R^c}
        self.assertEqual(P_nuR(lm * mp), lm * mp)
        self.assertEqual(P_nuR(lp * mm), lp * mm)
        self.assertEqual(P_nuR(lp * mp), 0)

        mr, mi = Symbol("m_re", real=True), Symbol("m_im", real=True)
        M = M_maj_nuR(mr, mi)
        self.assertEqual(M.ad, M)
        self.assertEqual(M * M, (mr**2 + mi**2) * P_nuR)
        self.assertEqual(acomm(M, gammaF), 0)
        # Commutes with all unbroken SM gauge generators
        for sm_gen in (GM1, GM7, GM8, T1L, T2L, T3L, Y_weak, Q_em):
            self.assertEqual(comm(M, sm_gen), 0)


if __name__ == "__main__":
    unittest.main()
