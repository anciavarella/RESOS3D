"""Correlators of two deuterons from the operator propagation with every truncation of the weight (DD_SCATTERING_PLAN.md).

Status (2026-12-29). The names of the truncations are defined here, and the evolution is not written.

The evolved operator is always that of two deuterons, and the other side is a fixed state of any channel. This is possible since C_fi(t) = C_if(t). The names are

majorana:K              Majorana monomials with at most K operators, and longer ones are deleted (prop_cubic.py)
majorana-RULE:K         longer monomials are replaced with RULE = mean, first, rotated, or merge (prop_mean_field.py)
separate:W:FIELD        separately evolved c(t) with the weight W = 1, 3, or 5 (separate_sparse.py)
pair:R:FIELD            separately evolved pairs c c with the rank R = 2 or 3 (pair_cubic.py)

With the ending +half both operators are evolved for half of the time, <0| O_f(t/2) O_i(-t/2)^dag |0>, and the product is evaluated with the state of four nucleons.
"""
from dataclasses import dataclass

SOURCES = ("local", "deuteron")
SEPARATE_FIELDS = ("vacuum", "separate", "source", "transition")
PAIR_FIELDS = ("none", "second", "both")
RULES = ("mean", "first", "rotated", "merge")


@dataclass(frozen=True)
class Truncation:
    """One truncation. size is the largest length, weight, or rank."""
    name: str
    engine: str             # majorana, separate, or pair
    size: int
    field: str = None       # the field, or the rule of the replacement for majorana
    half: bool = False


def parse(name):
    """The Truncation of a name."""
    base, _, ending = name.partition("+")
    engine, *rest = base.split(":")
    engine, _, rule = engine.partition("-")
    error = ValueError(f"unknown truncation {name}")
    if ending not in ("", "half") or ("+" in name and not ending) or not rest or not rest[0].isdigit():
        raise error
    size = int(rest[0])
    if engine == "majorana" and len(rest) == 1 and size >= 4 and size % 2 == 0 and (rule in RULES or (not rule and "-" not in base)):
        return Truncation(name, engine, size, rule or None, bool(ending))
    if engine == "separate" and not rule and len(rest) == 2 and size in (1, 3, 5) and rest[1] in SEPARATE_FIELDS:
        return Truncation(name, engine, size, rest[1], bool(ending))
    if engine == "pair" and not rule and len(rest) == 2 and size in (2, 3) and rest[1] in PAIR_FIELDS:
        return Truncation(name, engine, size, rest[1], bool(ending))
    raise error


# All truncations of the plan. The form +half is run for the names in HALF.
TRUNCATIONS = tuple([f"majorana:{k}" for k in (4, 6, 8)] + [f"majorana-{r}:{k}" for r in RULES for k in (4, 6)]
                    + [f"separate:{w}:{f}" for w in (1, 3, 5) for f in SEPARATE_FIELDS] + [f"pair:{r}:{f}" for r in (2, 3) for f in PAIR_FIELDS])
HALF = ("separate:3:separate", "separate:5:separate", "separate:5:transition", "pair:3:none", "pair:3:second", "pair:3:both")


def correlators(p, S, truncation, source, final, initial, dt, n_steps, delta=0.0, max_seconds=None):
    """C[t, f, i] for the times 0, dt, ..., n_steps dt, and the record of the truncation.

    source is "local" (initial is a list of the distances R of the pairs) or "deuteron" (initial is a list of the shells). final is a list of states of dd_exact.FourNucleons.
    The record contains the number of removed terms, their weight, the largest number of stored terms, and the time in seconds. If max_seconds is exceeded, PropagationStopped is raised with the correlators up to the last complete step in out.
    """
    parse(truncation)
    if source not in SOURCES:
        raise ValueError(f"source has to be one of {SOURCES}")
    raise NotImplementedError("plan, section Truncations")
