"""Re-exports MANTa's span induction, which FANTA uses unchanged."""

from systems.tokenization.manta.induction import (  # noqa: F401
    boundaries_from_assignment,
    induce_boundaries,
    induce_boundaries_batch,
    induce_spans,
    induce_spans_batch,
)
