"""Functions of scripts/measure_dd_large.py: S at the real energy from kappa, the rows of a shell, and the selection of the separated packets."""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/"scripts")]

import measure_dd_large as m  # noqa: E402
from rlm3d.dd_amplitudes import packet_weights  # noqa: E402
from rlm3d.dd_channels import scattering_params  # noqa: E402
from rlm3d.dd_wedge import Wedge  # noqa: E402


def test_s_of_kappa():
    """|S| = 1 for a real kappa, |S| < 1 for an absorptive part, and S = 1 - 2 pi i rho t for kappa = 1/t - i pi rho."""
    rho, t = 0.7, 0.3 - 0.4j
    assert abs(abs(m.s_of_kappa(1.3, rho)) - 1) < 1e-14
    assert abs(m.s_of_kappa(1.3 + 0.2j, rho)) < 1
    assert abs(m.s_of_kappa(1/t - 1j*np.pi*rho, rho) - (1 - 2j*np.pi*rho*t)) < 1e-14


def test_rows_of_a_shell():
    """All rows have the same columns, and P_tot = P_in + P_el up to the overlap of the channels, which are not orthogonal at a finite distance."""
    p = scattering_params(4.0, 4, 2)
    W = Wedge(p, np.float64)
    breakup = W.breakup_energies()
    rows = [x for n in (0, 1) for x in m.shell_rows(p, W.recursion(W.state(np.eye(len(W.shells))[n]), 4.0, 1e-8), W.shells, n, breakup)]
    assert len({tuple(x) for x in rows}) == 1
    assert len(rows) == 2*len(m.EPSILONS)*(len(m.TIMES) + 1)
    last = [x for x in rows if x["T"] == np.inf and x["S_0"] != ""]
    assert last and all(x["P_in"] >= 0 and x["P_el"] >= 0 and x["P_tot"] > 0 for x in last)
    for x in last:
        assert abs(x["P_in"] + x["P_el"] - x["P_tot"]) < 0.35*x["P_tot"]


def test_elastic_rows():
    """The rows with the overlaps with a few shells of dd only agree with those of the complete recursion except for P_in and P_el."""
    p = scattering_params(4.0, 4, 2)
    W = Wedge(p, np.float64)
    start = np.eye(len(W.shells))[1]
    full = m.shell_rows(p, W.recursion(W.state(start), 3.0, 1e-8), W.shells, 1, W.breakup_energies())
    part = m.shell_rows(p, W.recursion(W.state(start), 3.0, 1e-8, breakup=3), W.shells, 1, np.zeros(0))
    for x, y in zip(full, part):
        assert y["P_in"] == y["P_el"] == "" and list(x) == list(y)
        assert abs(x["t"] - y["t"]) < 1e-9*abs(x["t"])


def test_momentum_rows():
    """At the energy of a shell, the degree 0 is the amplitude of this shell in shell_rows, and S_1 is the line through epsilon and 2 epsilon."""
    p = scattering_params(4.0, 4, 2)
    W = Wedge(p, np.float64)
    r = [W.recursion(W.state(x), 3.0, 1e-8, breakup=3) for x in np.eye(len(W.shells))[:3]]
    E = W.shells[1].energy
    rows = m.momentum_rows(p, r, np.array([x.energy for x in W.shells]), [x.n for x in W.shells], 2*m.deuteron_energy(p), [E])
    rows = {(x["degree"], x["eps"]): x for x in rows}
    for x in m.shell_rows(p, r[1], W.shells, 1, np.zeros(0)):
        if x["T"] == np.inf and (0, x["eps"]) in rows:
            y = rows[0, x["eps"]]
            assert abs(x["kappa"] - y["kappa"]) < 1e-9*abs(x["kappa"]) and abs(x["S_0"] - y["S_0"]) < 1e-9
    y = rows[1, 0.5]
    assert abs(y["S_1"] - m.s_of_kappa(2*y["kappa"] - rows[1, 1.0]["kappa"], y["rho"])) < 1e-14


def test_separated_packet():
    """The free correlator of the selected packet gives S = 1 within 0.1 and a small part before t = 0 in a box with L = 12."""
    p = scattering_params(4.0, 12, 2)
    shells = Wedge(p, np.float32).shells
    packet, window, early = m.separated_packet(p, 2.0, shells)
    (g, eta), (h, eta_f) = (packet_weights(p, "dd", m.Packet(packet.r_0, packet.width, packet.k, x), shells) for x in (True, False))
    t = np.linspace(0, window, 801)
    D = m.free_correlator(shells, g, h, t)
    _, free = m.packet_integrals(1.6, t, D, D, 2*np.pi*np.conj(eta_f(1.6))*eta(1.6))
    assert early < 0.1 and abs(free - 1) < 0.1
