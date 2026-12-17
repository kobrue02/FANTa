"""Explicit data spec with validation and lazily imported loaders (see README.md)."""

from common.data.spec.schema import (  # noqa: F401
    ROLES, Caps, CorpusDef, DataSpec, Part, PlanRef, RoleSpec, Sampling, SchedulePoint, SpecError, SplitPolicy,
    dump_spec, load_spec, spec_from_dict, spec_hash, spec_to_dict,
)
from common.data.spec.checks import ValidationReport, make_content_checker, validate  # noqa: F401

_LAZY = {"iter_role": "loader", "load_role": "loader", "LoadReport": "loader", "RoleData": "loader", "Item": "loader",
         "skip_json_for_role": "loader", "describe": "loader"}


def __getattr__(name: str):
    if name in _LAZY:
        import importlib

        return getattr(importlib.import_module(f"common.data.spec.{_LAZY[name]}"), name)
    raise AttributeError(name)
