"""Tests of the pair operators for packets (rlm3d/pair_collision.py)."""
import numpy as np
import pytest

from rlm3d.collision_box import TwoDeuterons, centers, deuteron_box, deuteron_packet, evolve_deuteron
from rlm3d.dd_channels import scattering_params
from rlm3d.pair_collision import PairCollision
from rlm3d.pair_cubic import PairField


@pytest.fixture(scope="module")
def system():
    a, L = 4.0, 3
    box, p = deuteron_box(a, L), scattering_params(a, L, 2)
    A, B = (deuteron_packet(box, z, s*0.2, 3.0)[0] for z, s in zip(centers(box), (1, -1)))
    return p, box, TwoDeuterons(box), A, B


def overlap_error(S, exact, psi):
    return np.sqrt(max(2 - 2*np.real(np.vdot(exact, psi))/np.linalg.norm(exact)/np.linalg.norm(psi), 0))


def exact(S, A, B, t, n=40):
    """Extrapolation of two Trotter steps."""
    x, y = (S.evolve(S.product(A, B)[0], t/m, m) for m in (n, 2*n))
    return (4*y - x)/3


def test_short_times(system):
    """The error of the state increases with t for the rank 2 and with t^2 for the rank 3, so that the signs and factors of the state are those of the equations."""
    p, _, S, A, B = system
    box = S.box
    for rank, power in ((2, 1), (3, 2)):
        for field in ("none", "second"):
            e = []
            for t in (0.01, 0.02):
                P = PairCollision(p, box, A, B, rank, field, 0.0025)
                P.evolve(round(t/0.0025))
                e.append(overlap_error(S, exact(S, A, B, t), P.state(S)))
            assert abs(np.log2(e[1]/e[0]) - power) < 0.15, (rank, field, e)


def test_single_pair_and_rank_two(system):
    """The evolution of one pair is exact, the rank 2 without a field is the product of the two packets, and the equation of the rank 2 with a field is that of pair_cubic.py."""
    p, box, S, A, B = system
    P = PairCollision(p, box, A, B, 2, "none", 0.005)
    P.evolve(20)
    one = [evolve_deuteron(box, M, 0.1/400, 400) for M in (A, B)]
    assert np.abs(P.single(0, 0.1) - one[0]).max() < 1e-5
    assert np.linalg.norm(P.state(S)/np.linalg.norm(P.state(S)) - S.product(*one)[0]) < 1e-4
    Q, E = PairCollision(p, box, A, B, 2, "second", 0.005), PairField(P.E.D, 0.005)
    d = [Q.density(0, t) for t in (0, 0.0025, 0.005)]
    assert np.abs(Q._step(B, d) - E.step(B, None, d)[0]).max() < 1e-13
