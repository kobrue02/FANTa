"""W&B run and result JSON shared by the tokenizer-eval entry points."""

from typing import Any

from common.wandb_utils import tracking
from common.eval.spec_eval import REPORT_ROLE


def start_run(label: str, args: Any, config: dict[str, Any], spec: Any = None) -> tracking.Run:
    """Start a tokenizer_eval run, a no-op without --use-wandb."""
    return tracking.init_run(
        "tokenizer_eval", {"label": label, **config}, key=label, spec=spec, spec_role=REPORT_ROLE if spec is not None else None,
        project=getattr(args, "wandb_project", None) or None, name=getattr(args, "run_name", "") or None,
        use_wandb=bool(getattr(args, "use_wandb", False)))


def write_results(path: str, payload: dict[str, Any], run: tracking.Run, *, spec: Any = None, checkpoint: str | None = None,
                  vocab_json: str | None = None, eval_info: dict[str, Any] | None = None) -> None:
    """Write the record with `_provenance`, storing `eval_info` under `_provenance.eval`."""
    prov = tracking.result_provenance(spec, REPORT_ROLE if spec is not None else None, checkpoint=checkpoint,
                                      vocab_json=vocab_json, run=run, extra={"eval": eval_info or {}})
    tracking.write_result_json(path, payload, provenance=prov)
