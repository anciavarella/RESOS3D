import pytest

from rlm3d.basis import Mode, Params, mode_from_index, mode_index


@pytest.mark.parametrize("l_max", [0, 1, 2, 3])
def test_mode_index_is_a_bijection(l_max):
    p = Params(a=0.5, n_r=3, l_max=l_max, omega=1.0, c_s=0, c_t=0)
    assert p.n_modes == 4*3*(l_max + 1)**2
    modes = [mode_from_index(j, l_max) for j in range(p.n_modes)]
    assert len(set(modes)) == p.n_modes
    assert [mode_index(m, l_max) for m in modes] == list(range(p.n_modes))
    assert {m.n for m in modes} == {1, 2, 3}


def test_invalid_input_is_rejected():
    for mode in (Mode(0, 0, 0, 1, 1), Mode(1, 2, 0, 1, 1), Mode(1, 1, 2, 1, 1), Mode(1, 0, 0, 0, 1)):
        with pytest.raises(ValueError):
            mode_index(mode, 1)
    with pytest.raises(ValueError):
        mode_from_index(-1, 1)
    with pytest.raises(ValueError):
        Params(a=0.5, n_r=0, l_max=1, omega=1.0, c_s=0, c_t=0)
