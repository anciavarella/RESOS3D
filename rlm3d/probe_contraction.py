"""Contractions of normal ordered operators that do not depend on the component, with the densities of one and two nucleons of the nucleus, for the tests of the truncation of the probe in small boxes.

An operator of rank R is

    O = sum X[u_1, ..., u_R, l_1, ..., l_R] c^dag_{u_1 s_1} ... c^dag_{u_R s_R} c_{l_R s_R} ... c_{l_1 s_1},

with a sum over the sites u_i and l_i and over the component s_i of each of the R nucleons. No symmetry of X is assumed and no factor 1/R! is included. The tensor X can be given as a product of factors for
different nucleons, which are not multiplied before the contraction.

A contraction replaces operators of O by an expectation value in the nucleus. A block is one of

    ("rho", i, j)                   c^dag of the nucleon i and c of the nucleon j, with the value delta(s_i, s_j) rho[u_i, l_j]
    ("lam", (i1, i2), (j1, j2))     two c^dag and two c, with the value of the correlated part of the density of two nucleons,
                                    delta(s_i1, s_j1) delta(s_i2, s_j2) lam[u_i1, u_i2, l_j1, l_j2] - delta(s_i1, s_j2) delta(s_i2, s_j1) lam[u_i1, u_i2, l_j2, l_j1]

    ("lam3", (i1, i2, i3), (j1, j2, j3))    three c^dag and three c, with the value of the cumulant of three nucleons, which is the sum over the six permutations P of the c of
                                    sign(P) lam3[u_i1, u_i2, u_i3, P(l_j1, l_j2, l_j3)] with the component of each c^dag equal to that of the c at its position

Here lam[k, l, k', l'] = <c^dag_{k s} c^dag_{l s'} c_{l' s'} c_{k' s}> - rho[k, k'] rho[l, l'] for two different components (pair_cumulant), and lam3 is the corresponding part of the density of three nucleons with three different components (triple_cumulant). The sign of a term is that of the permutation of the fermion operators which moves the
operators of every block together and brings the remaining ones into the order of the definition above. The components that are set equal by the blocks determine which c belongs to which c^dag in the result, and every component
that remains free gives the factor 4. The same rules with one component are those of spin orbitals, which is used in the tests.

The functions single, double, and pairs give C z, C^2 z/2, and Lambda z of probe_cubic.py for any rank. The cost is that of products of tensors with 2 R indices, so that these functions are used for boxes with at most 12 sites.
"""
from itertools import combinations, permutations, product
import string

import numpy as np

COMPONENTS = 4


def pair_cumulant(G, rho, components=COMPONENTS):
    """lam of the docstring from the density G of probe_cubic.py, which is the sum over the components of both nucleons."""
    c = components
    a = (c*G + G.transpose(0, 1, 3, 2))/(c*(c*c - 1))             # G = c^2 a - c a^x for the exchange a^x of the two c
    return a - np.multiply.outer(rho, rho).transpose(0, 2, 1, 3)


def triple_cumulant(T, rho, lam, components=COMPONENTS):
    """lam3 of the docstring from T[k, l, m, k', l', m'], the sum over the components of the three nucleons of <c^dag_k c^dag_l c^dag_m c_m' c_l' c_k'>.

    T is the sum over the permutations P of the c of sign(P) c^n F with the n cycles of P, where F is the density for three different components. This sum over the group is inverted with the characters of
    the three representations. lam3 is F without the products of rho and of rho with lam.
    """
    c = components
    s = [c*(c - 1)*(c - 2), c*(c + 1)*(c + 2), c*(c - 1)*(c + 1)]                   # the value of the sum in the symmetric, the antisymmetric, and the mixed representation
    x = {3: (1/s[0] + 1/s[1] + 4/s[2])/6, 2: (1/s[0] - 1/s[1])/6, 1: (1/s[0] + 1/s[1] - 2/s[2])/6}
    cycles = lambda q: sum(1 for i in range(3) if min(i, q[i], q[q[i]]) == i)
    F = sum(x[cycles(q)]*T.transpose(0, 1, 2, *(3 + i for i in q)) for q in permutations(range(3)))
    out = F - np.einsum("ko,lp,mq->klmopq", rho, rho, rho, optimize=True)
    return out - np.einsum("ko,lmpq->klmopq", rho, lam) - np.einsum("lp,kmoq->klmopq", rho, lam) - np.einsum("mq,klop->klmopq", rho, lam)


def _parity(order):
    """Sign of the permutation given by the list of positions."""
    order, sign = list(order), 1
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            if order[i] > order[j]:
                sign = -sign
    return sign


def terms(R, blocks, components=COMPONENTS):
    """The terms of one set of blocks for an operator of rank R as tuples (factor, subscripts of the densities, their names, subscripts of the result).

    The subscript of u_i is the letter i and that of l_i is the letter R + i.
    """
    up, low = string.ascii_letters[:R], string.ascii_letters[R:2*R]
    position = {("u", i): i for i in range(R)} | {("l", i): 2*R - 1 - i for i in range(R)}
    choices, moved, removed_up, removed_low = [], [], set(), set()
    for b in blocks:
        if b[0] == "rho":
            _, i, j = b
            choices.append([(1, [(i, j)], "rho", up[i] + low[j])])
            moved += [("u", i), ("l", j)]
            ups, lows = (i,), (j,)
        elif b[0] == "lam3":
            _, ups, lows = b
            choices.append([(_parity(q), [(ups[x], lows[q[x]]) for x in range(3)], "lam3", "".join(up[i] for i in ups) + "".join(low[lows[x]] for x in q)) for q in permutations(range(3))])
            moved += [("u", i) for i in ups] + [("l", j) for j in reversed(lows)]
        else:
            _, (i1, i2), (j1, j2) = b
            choices.append([(1, [(i1, j1), (i2, j2)], "lam", up[i1] + up[i2] + low[j1] + low[j2]), (-1, [(i1, j2), (i2, j1)], "lam", up[i1] + up[i2] + low[j2] + low[j1])])
            moved += [("u", i1), ("u", i2), ("l", j2), ("l", j1)]
            ups, lows = (i1, i2), (j1, j2)
        if removed_up & set(ups) or removed_low & set(lows):
            raise ValueError("an operator is in two blocks")
        removed_up |= set(ups)
        removed_low |= set(lows)
    rest_up, rest_low = [i for i in range(R) if i not in removed_up], [i for i in range(R) if i not in removed_low]
    out = []
    for choice in product(*choices):
        # the classes of nucleons with equal components
        parent = list(range(R))

        def find(i):
            while parent[i] != i:
                i = parent[i]
            return i
        factor = 1
        for sign, links, _, _ in choice:
            factor *= sign
            for i, j in links:
                parent[find(i)] = find(j)
        classes = {find(i) for i in range(R)}
        partner = {find(j): j for j in rest_low}
        used = {find(i) for i in rest_up} | set(partner)
        factor *= components**len(classes - used)
        lows = [partner[find(i)] for i in rest_up]
        order = moved + [("u", i) for i in rest_up] + [("l", j) for j in reversed(lows)]
        factor *= _parity([position[x] for x in order])
        out.append((factor, [x[3] for x in choice], [x[2] for x in choice], "".join(up[i] for i in rest_up) + "".join(low[j] for j in lows)))
    return out


_paths = {}


def contract(factors, R, schemes, rho=None, lam=None, components=COMPONENTS, lam3=None, diagonal=()):
    """The sum of the contractions of the operator for all sets of blocks in schemes.

    factors is a list of (array, nucleons) or (array, nucleons, diagonal), where the indices of the array are the u_i of its nucleons followed by their l_i. For a nucleon in diagonal the factor contains delta(u_i, l_i),
    and the array has no index l_i. A factor (array, (ups, lows)) has the indices u_i for i in ups followed by l_i for i in lows, so that it can depend on a part of the indices of several nucleons. The argument
    diagonal names further nucleons with delta(u_i, l_i).
    """
    up, low = string.ascii_letters[:R], string.ascii_letters[R:2*R]
    same = {low[i]: up[i] for f in factors if len(f) == 3 for i in f[2]} | {low[i]: up[i] for i in diagonal}
    rename = lambda text: "".join(same.get(x, x) for x in text)
    arrays = [f[0] for f in factors]
    names = []
    for f in factors:
        if len(f[1]) == 2 and isinstance(f[1][0], tuple):
            names.append(rename("".join(up[i] for i in f[1][0]) + "".join(low[i] for i in f[1][1])))
        else:
            names.append("".join(up[i] for i in f[1]) + "".join(low[i] for i in f[1] if low[i] not in same))
    values, total = dict(rho=rho, lam=lam, lam3=lam3), 0
    for blocks in schemes:
        for factor, subscripts, kinds, result in terms(R, blocks, components):
            inputs, operands, result = names + [rename(x) for x in subscripts], arrays + [values[k] for k in kinds], rename(result)
            # an index that appears twice in the result is the pair of indices of a diagonal nucleon
            for x in set(result):
                if result.count(x) == 2:
                    new = string.ascii_letters[2*R + len(inputs)]
                    result = result[:result.rindex(x)] + new + result[result.rindex(x) + 1:]
                    inputs.append(x + new)
                    operands.append(np.eye(len(arrays[0])))
            text = ",".join(inputs) + "->" + result
            key = (text, tuple(x.shape for x in operands))
            if key not in _paths:
                _paths[key] = np.einsum_path(text, *operands, optimize="optimal")[0]
            total = total + factor*np.einsum(text, *operands, optimize=_paths[key])
    return total


def singles(R):
    return [[("rho", i, j)] for i in range(R) for j in range(R)]


def doubles(R):
    """All sets of two contractions with rho, each set once."""
    one = [x[0] for x in singles(R)]
    return [[a, b] for a, b in combinations(one, 2) if a[1] != b[1] and a[2] != b[2]]


def triples(R):
    """All sets of three contractions with rho."""
    one = [x[0] for x in singles(R)]
    return [list(x) for x in combinations(one, 3) if len({y[1] for y in x}) == 3 and len({y[2] for y in x}) == 3]


def mixed(R):
    """All sets of one contraction with rho and one block with lam."""
    return [[("rho", i, j), b[0]] for i in range(R) for j in range(R) for b in pair_blocks(R) if i not in b[0][1] and j not in b[0][2]]


def pair_blocks(R, select=None):
    """All contractions of two c^dag and two c with lam. select(ups, lows) restricts them."""
    sets = list(combinations(range(R), 2))
    return [[("lam", a, b)] for a in sets for b in sets if select is None or select(a, b)]


def triple_blocks(R):
    """All contractions of three c^dag and three c with lam3."""
    sets = list(combinations(range(R), 3))
    return [[("lam3", a, b)] for a in sets for b in sets]


def single(factors, R, rho, components=COMPONENTS):
    """C z, the operator of rank R - 1 from all contractions of one c^dag and one c."""
    return contract(factors, R, singles(R), rho, components=components)


def double(factors, R, rho, components=COMPONENTS):
    """C^2 z/2, of rank R - 2."""
    return contract(factors, R, doubles(R), rho, components=components)


def pairs(factors, R, lam, components=COMPONENTS, select=None):
    """Lambda z, of rank R - 2."""
    return contract(factors, R, pair_blocks(R, select), lam=lam, components=components)


def third_rank(V, Y):
    """The terms of rank 3 of i [V, (1/2) sum Y c^dag c^dag c c] as the factor of an operator of rank 3, in which the third nucleon is diagonal."""
    phase = V[:, None, :, None, None] + V[None, :, :, None, None] - V[None, None, :, :, None] - V[None, None, :, None, :]            # [k, l, x, k', l']
    return (0.5j*phase*Y[:, :, None, :, :], (0, 1, 2), (2,))


def crossed_pairs(R=4):
    """The sets of two blocks with lam for an operator of rank 4 in which c^dag and c of the last nucleon are in different blocks."""
    rest = lambda i: tuple(x for x in range(R - 1) if x != i)
    return [[("lam", (i, R - 1), rest(j)), ("lam", rest(i), (j, R - 1))] for i in range(R - 1) for j in range(R - 1)]


def symmetric(X):
    """The coefficient Y of (1/2) sum Y c^dag c^dag c c for the tensor X of an operator of rank 2."""
    return X + X.transpose(1, 0, 3, 2)
