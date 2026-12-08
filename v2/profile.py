"""Typed, synthetic-only behavioral profile contract. No clinical inference."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import re
from collections.abc import Mapping

from scripts.data_audit import CATEGORIES, SCORE_BOUNDS, FEATURES

SCHEMA_VERSION = 1
ORIGIN = "authored_synthetic_development"
IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
BEHAVIOR_FIELDS = ("CALC", "FAVC", "FCVC", "NCP", "SCC", "SMOKE",
                   "CH2O", "FAF", "TUE", "CAEC", "MTRANS")
CONTEXT_FIELDS = ("Age", "Gender", "family_history_with_overweight")
CLINICAL_CONTEXT_FIELDS = (
    "comorbidities", "medications", "pregnancy", "eating_disorder_history",
    "activity_limitation", "preferences_specified",
)
ALL_FIELDS = CONTEXT_FIELDS + BEHAVIOR_FIELDS + CLINICAL_CONTEXT_FIELDS


class State(str, Enum):
    OBSERVED = "observed"
    UNKNOWN = "unknown"
    INVALID = "invalid"
    CONFLICT = "conflict"


@dataclass(frozen=True)
class Observation:
    state: State
    value: str | float | None = None

    def as_dict(self):
        return {"state": self.state.value, "value": self.value}


@dataclass(frozen=True)
class Profile:
    case_id: str
    family_id: str
    fields: tuple[tuple[str, Observation], ...]

    def observation(self, name):
        for key, observation in self.fields:
            if key == name:
                return observation
        raise KeyError(name)

    @property
    def age_scope(self):
        age = self.observation("Age")
        if age.state is not State.OBSERVED:
            return f"age_{age.state.value}"
        return "adult" if age.value >= 18 else "minor"

    @property
    def legacy_complete(self):
        return all(self.observation(k).state is State.OBSERVED for k in FEATURES)

    @property
    def age_outside_legacy_observed_range(self):
        age = self.observation("Age")
        return None if age.state is not State.OBSERVED else not 14 <= age.value <= 61

    def legacy_inputs(self):
        if not self.legacy_complete:
            raise ValueError("Legacy comparator requires all 14 observed predictors")
        return {k: self.observation(k).value for k in FEATURES}

    def as_dict(self):
        return {
            "schema_version": SCHEMA_VERSION,
            "origin": ORIGIN,
            "case_id": self.case_id,
            "family_id": self.family_id,
            "age_scope": self.age_scope,
            "legacy_complete": self.legacy_complete,
            "age_outside_legacy_observed_range": self.age_outside_legacy_observed_range,
            "observed_behavior": {k: self.observation(k).as_dict() for k in BEHAVIOR_FIELDS},
            "demographic_context": {k: self.observation(k).as_dict() for k in CONTEXT_FIELDS},
            "applicability_context": {k: self.observation(k).as_dict() for k in CLINICAL_CONTEXT_FIELDS},
        }


def _scalar(name, value):
    if name == "Age" or name in SCORE_BOUNDS:
        # Strict JSON numeric contract; never coerce strings or booleans.
        if type(value) not in (int, float):
            raise ValueError("Invalid numeric type")
        try:
            value = float(value)
        except (OverflowError, ValueError):
            raise ValueError("Invalid numeric value") from None
        if not math.isfinite(value):
            raise ValueError("Nonfinite numeric value")
        if name == "Age":
            if value <= 0 or value > 120:
                raise ValueError("Outside synthetic age plausibility bounds")
        else:
            lo, hi = SCORE_BOUNDS[name]
            if not lo <= value <= hi:
                raise ValueError("Outside encoded domain")
        return 0.0 if value == 0 else value
    allowed = ("yes", "no") if name in CLINICAL_CONTEXT_FIELDS else CATEGORIES[name]
    if not isinstance(value, str) or value not in allowed:
        raise ValueError("Invalid categorical value")
    return value


def normalize(name, value):
    # A list represents multiple assertions about one field, not a multiselect
    # or free-text clinical history. Null means not stated. Invalid assertions
    # prevent silently accepting an otherwise valid assertion.
    if name not in ALL_FIELDS:
        raise ValueError("Unexpected field")
    values = value if isinstance(value, list) else [value]
    if not values or all(v is None for v in values):
        return Observation(State.UNKNOWN)
    observed = []
    for v in values:
        if v is None:
            continue
        try:
            observed.append(_scalar(name, v))
        except ValueError:
            return Observation(State.INVALID)
    if len(set(observed)) > 1:
        return Observation(State.CONFLICT)
    return Observation(State.OBSERVED, observed[0])


def parse_profile(record):
    if not isinstance(record, Mapping) or set(record) != {"case_id", "family_id", "origin", "fields"}:
        raise ValueError("Invalid synthetic case envelope")
    if record["origin"] != ORIGIN:
        raise ValueError("Only explicitly authored synthetic development cases are accepted")
    for key in ("case_id", "family_id"):
        if not isinstance(record[key], str) or not IDENTIFIER.fullmatch(record[key]):
            raise ValueError("Invalid synthetic identifier")
    fields = record["fields"]
    if not isinstance(fields, Mapping) or set(fields) - set(ALL_FIELDS):
        # Reject targets, height/weight, free text and arbitrary identifiers.
        raise ValueError("Unexpected profile fields")
    return Profile(record["case_id"], record["family_id"],
                   tuple((name, normalize(name, fields.get(name))) for name in ALL_FIELDS))
