"""Record of the truncation of a propagation and the row budget (PROPAGATION_OPTIMIZATIONS.md, 2.6)."""
from dataclasses import asdict, dataclass


class PropagationStopped(RuntimeError):
    """The propagation ended before the last step. The truncation is never changed in a run.

    The correlator of the complete steps and the record are stored in out and record.
    """
    out = record = None


class TimeBudgetExceeded(PropagationStopped):
    """The wall time exceeds the budget."""


class RowBudgetExceeded(PropagationStopped):
    """The number of stored monomials exceeds the budget."""

    def __init__(self, rows, budget, step):
        super().__init__(f"{rows} rows exceed the budget of {budget} rows in step {step}")
        self.rows, self.budget, self.step = rows, budget, step


@dataclass
class TruncationRecord:
    """Rows and removed weight of one propagation.

    For each rule the number of removed rows and the sums of |o| and |o|^2 are stored. The sums are
    records and do not bound the error of the correlator. Every removal is counted, so a monomial
    that is created again and removed again contributes each time.
    """
    peak_rows: int = 0
    final_rows: int = 0
    wall_time: float = 0.0
    n_delta: int = 0
    abs_delta: float = 0.0
    weight_delta: float = 0.0
    n_length: int = 0
    abs_length: float = 0.0
    weight_length: float = 0.0

    def remove(self, rule, size):
        """Count one removed coefficient of magnitude size for the rule "delta" or "length"."""
        setattr(self, "n_" + rule, getattr(self, "n_" + rule) + 1)
        setattr(self, "abs_" + rule, getattr(self, "abs_" + rule) + size)
        setattr(self, "weight_" + rule, getattr(self, "weight_" + rule) + size**2)

    def as_dict(self):
        return asdict(self)
