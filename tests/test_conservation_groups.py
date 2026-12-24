"""Conservation groups: sets of states whose derivatives sum to zero and are linear
in each other, such as the states of a Markov chain (finsberg/gotranx#322)."""

from __future__ import annotations

from pathlib import Path

import pytest
from structlog.testing import capture_logs

import gotranx
from gotranx.linearization import check_conservation_groups, conservation_groups
from gotranx.schemes import resolve_conservation_groups

ODEFILES = Path(__file__).parent / "odefiles"
CHAIN = ["C1", "C2", "C3", "I", "O"]  # ode.states is sorted by name


def _ode(text: str):
    return gotranx.load.ode_from_string(text)


THREE_STATE_CHAIN = """
parameters(k1=1.0, k2=2.0, k3=0.5, k4=0.1)
states("chain", A=1.0, B=0.0, C=0.0, V=-80.0)
expressions("chain")
a = k1*exp(V/20)
b = k2*exp(-V/20)
dA_dt = -a*A + b*B
dB_dt = a*A - b*B - k3*B + k4*C
dC_dt = k3*B - k4*C
dV_dt = -(V + 80)
"""


def test_three_state_chain_is_found():
    assert conservation_groups(_ode(THREE_STATE_CHAIN)) == [["A", "B", "C"]]


def test_chain_beside_gate_leaves_the_gate_out():
    text = THREE_STATE_CHAIN.replace("V=-80.0)", "V=-80.0, m=0.1)") + (
        "minf = 1/(1 + exp(-V/10))\ndm_dt = (minf - m)/2.0\n"
    )
    assert conservation_groups(_ode(text)) == [["A", "B", "C"]]


def test_eliminated_state_gives_no_group():
    text = """
parameters(kon=0.1, koff=0.05, kws=0.02, ksu=0.01)
states("land", TmB=1.0, XS=0.0, XW=0.0)
expressions("land")
XU = 1 - TmB - XS - XW
dTmB_dt = koff*XU - kon*TmB
dXW_dt = kon*XU - kws*XW
dXS_dt = kws*XW - ksu*XS
"""
    assert conservation_groups(_ode(text)) == []


def test_nonlinearly_coupled_state_is_pruned():
    text = """
parameters(k1=1.0, k2=2.0, k3=0.5, k4=0.1, k5=0.3)
states("chain", A=1.0, B=0.0, C=0.0, D=0.3)
expressions("chain")
dA_dt = -k1*A + k2*B + k5*D
dB_dt = k1*A - k2*B - k3*B + k4*C
dC_dt = k3*B - k4*C - k5*D
dD_dt = -A*D + B
"""
    assert conservation_groups(_ode(text)) == [["A", "B", "C"]]


def test_two_independent_chains():
    text = """
parameters(p=1.0, q=2.0, r=0.5)
states("chains", Q1=1.0, P1=1.0, Q2=0.0, P2=0.0, Q3=0.0)
expressions("chains")
dP1_dt = -p*P1 + q*P2
dP2_dt = p*P1 - q*P2
dQ1_dt = -r*Q1 + q*Q2
dQ2_dt = r*Q1 - q*Q2 - p*Q2 + r*Q3
dQ3_dt = p*Q2 - r*Q3
"""
    assert conservation_groups(_ode(text)) == [["P1", "P2"], ["Q1", "Q2", "Q3"]]


ABSORBING = """
parameters(a=1.0, b=0.5, c=0.2)
states("trap", A=1.0, B=0.0, T=0.0)
expressions("trap")
dA_dt = -a*A + b*B
dB_dt = a*A - b*B - c*B
dT_dt = c*B
"""


def test_absorbing_state_is_in_the_group():
    assert conservation_groups(_ode(ABSORBING)) == [["A", "B", "T"]]


def test_one_way_reader_is_pruned():
    ode = gotranx.load_ode(ODEFILES / "markov_chain.ode")
    assert conservation_groups(ode) == [CHAIN]


def test_ordinary_gates_are_never_a_group():
    ode = gotranx.load_ode(ODEFILES / "beeler_reuter_1977.ode")
    assert conservation_groups(ode) == []


def test_groups_are_logged():
    ode = gotranx.load_ode(ODEFILES / "markov_chain.ode")
    with capture_logs() as logs:
        conservation_groups(ode)
    assert {"event": "conservation group: C1, C2, C3, I, O", "log_level": "info"} in logs


# Groups given by hand


@pytest.fixture(scope="module")
def chain():
    return gotranx.load_ode(ODEFILES / "markov_chain.ode")


@pytest.mark.parametrize(
    "groups, match",
    [
        ([["C1"]], "fewer than two.*C1"),
        ([["C1", "Z"]], "Z"),
        ([["C1", "C2"], ["C1", "C3"]], "C1"),
        ([["C1", "C1", "C2"]], "C1"),
        ([["C1", "C2"]], "do not sum to zero"),
    ],
)
def test_bad_groups_are_refused(chain, groups, match):
    with pytest.raises(ValueError, match=match):
        check_conservation_groups(chain, groups)


def test_nonlinear_group_is_warned_about_and_kept():
    text = """
parameters(k=1.0)
states("pair", A=1.0, B=0.5)
expressions("pair")
dA_dt = -k*A*B
dB_dt = k*A*B
"""
    with capture_logs() as logs:
        groups = check_conservation_groups(_ode(text), [["A", "B"]])
    assert groups == [["A", "B"]]
    assert any("not linear" in e["event"] and e["log_level"] == "warning" for e in logs)


def test_given_groups_are_normalized(chain):
    assert check_conservation_groups(chain, [["O", "I", "C3", "C2", "C1"]]) == [CHAIN]


def test_resolve_detects_when_none_is_given(chain):
    assert resolve_conservation_groups(chain, None, False) == conservation_groups(chain)
    assert resolve_conservation_groups(chain, [["I", "O", "C1", "C2", "C3"]], False) == [CHAIN]
