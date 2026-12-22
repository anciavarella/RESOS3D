"""Number of factors and rotations of one application of H_2 and of one Trotter step.

The counts are compared for the Hermitian fermion terms, for the same terms grouped into commuting
sets, and for the merged monomials of Table I of writeup/hamiltonian_basis_note.tex. They are
obtained for one radius and for one pair of different radii, and the total for N_r radii is the sum
over the radii and the pairs. With --out the table is written to a CSV file that does not exist yet.

    python scripts/count_rotations.py --out data/rotation_counts.csv
    python scripts/count_rotations.py --r-0 1.2 --out data/rotation_counts_ope.csv
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rlm3d.basis import Params  # noqa: E402
from rlm3d.hamiltonian import one_body_terms, two_body_terms  # noqa: E402
from rlm3d.majorana import majorana_form  # noqa: E402
from rlm3d.trotter import group_key, make_factor, two_body_factors  # noqa: E402


def kind(term):
    return group_key(term)[0]


def counts(terms):
    """Counts for one list of two-body terms."""
    out = Counter()
    for t in terms:
        out["terms_" + kind(t)] += 1
        for q, _ in make_factor([t]).rotations:
            out[f"fermion_len{len(q)}"] += 1
    out["fermion_factors"] = len(terms)
    grouped = two_body_factors(terms, "grouped")
    out["grouped_factors"] = len(grouped)
    for f in grouped:
        for q, _ in f.rotations:
            out[f"grouped_len{len(q)}"] += 1
    _, h1, h2 = majorana_form(terms)
    out["merged_len2"], out["merged_len4"] = len(h1), len(h2)
    return out


FIELDS = ["terms_density", "terms_hop", "terms_pair", "fermion_factors", "grouped_factors",
          "fermion_len2", "fermion_len4", "grouped_len2", "grouped_len4", "merged_len2",
          "merged_len4"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--l-max", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--r-0", type=float, help="regulator of one pion exchange, which is omitted without it")
    args = ap.parse_args()
    if args.out and args.out.exists():
        ap.error(f"{args.out} exists and is not overwritten")
    rows = []
    for l_max in args.l_max:
        # The values are generic. The counts do not depend on them unless coefficients cancel.
        p = Params(a=0.5, n_r=2, l_max=l_max, omega=4.0, c_s=-250.0, c_t=80.0,
                   r_0=args.r_0)
        d = p.modes_per_radius
        blocks = {"one radius": [], "pair of radii": []}
        for t in two_body_terms(p):
            radii = {j//d for j in t.cre + t.ann}
            if radii == {0}:
                blocks["one radius"].append(t)
            elif len(radii) == 2:
                blocks["pair of radii"].append(t)
        for name, terms in blocks.items():
            c = counts(terms)
            rows.append({"l_max": l_max, "block": name, **{f: c[f] for f in FIELDS}})
            print(rows[-1], flush=True)
        n_hop = sum(1 for t in one_body_terms(p) if not t.diagonal)
        print(f"l_max={l_max} one-body rotations: {d} per radius and {2*n_hop} per link", flush=True)
    if args.out:
        with open(args.out, "x", newline="") as fh:
            w = csv.DictWriter(fh, ["l_max", "block"] + FIELDS)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
