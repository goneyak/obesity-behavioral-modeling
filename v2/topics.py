"""Transparent domain mapping and same-information query representations.

P2 emits research query strings, not personalized medical recommendations.
"""
from __future__ import annotations

import json

from v2.profile import ALL_FIELDS, BEHAVIOR_FIELDS, State

LABELS = {
    "Age": "age in years", "Gender": "recorded gender category",
    "family_history_with_overweight": "family history of overweight",
    "CALC": "alcohol consumption category", "FAVC": "frequent high-calorie food category",
    "FCVC": "vegetable consumption encoded score", "NCP": "main meals encoded value",
    "SCC": "calorie monitoring category", "SMOKE": "smoking category",
    "CH2O": "water consumption encoded score", "FAF": "physical activity encoded score",
    "TUE": "technology use encoded score", "CAEC": "between-meal eating category",
    "MTRANS": "transport mode category", "comorbidities": "comorbidity presence",
    "medications": "medication presence", "pregnancy": "pregnancy presence",
    "eating_disorder_history": "eating disorder history presence",
    "activity_limitation": "activity limitation presence",
    "preferences_specified": "preferences specified",
}
# Neutral topic routing for observed fields only; no cutoffs, diagnoses,
# inferred contraindications, physical-unit conversions or interventions.
TOPICS = {
    "CALC": ("alcohol consumption",),
    "FAVC": ("dietary patterns",),
    "FCVC": ("vegetable consumption", "dietary patterns"),
    "NCP": ("meal patterns",),
    "SCC": ("self-monitoring",),
    "SMOKE": ("smoking behavior",),
    "CH2O": ("hydration",),
    "FAF": ("physical activity",),
    "TUE": ("sedentary behavior", "technology use"),
    "CAEC": ("snacking", "meal patterns"),
    "MTRANS": ("transport", "incidental activity"),
}
GENERIC_QUERY = "General obesity education: dietary patterns, physical activity and behavioral support."
TASK = "Retrieve relevant obesity education evidence; applicability is not established."


def facts(profile):
    return tuple((k, LABELS[k], profile.observation(k).state.value,
                  profile.observation(k).value) for k in ALL_FIELDS)


def map_topics(profile):
    return tuple((name, TOPICS[name]) for name in BEHAVIOR_FIELDS
                 if profile.observation(name).state is State.OBSERVED)


def render_natural(profile):
    # Arm E sees the identical underlying field values and unknown states.
    clauses = []
    for _, label, state, value in facts(profile):
        clauses.append(f"{label}: {json.dumps(value, ensure_ascii=False, allow_nan=False)} ({state}).")
    return TASK + " " + " ".join(clauses)


def render_structured(profile):
    # Arm C adds explicit topic mapping; this is not a pure syntax ablation.
    observed = [{"field": label, "state": state, "value": value}
                for _, label, state, value in facts(profile)]
    mapped = [{"field": LABELS[k], "topics": list(ts)} for k, ts in map_topics(profile)]
    return TASK + " " + json.dumps({"facts": observed, "topic_mapping": mapped},
                                   ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def query_contract(profile):
    # Age guard is for educational-output eligibility, not a clinical
    # applicability verdict. Primary matched set additionally requires a
    # complete adult profile and independent relevance labels (later P4/P6).
    return {
        "queries": {"A": GENERIC_QUERY, "E": render_natural(profile), "C": render_structured(profile)},
        "age_scope": profile.age_scope,
        "candidate_for_complete_adult_comparison": profile.age_scope == "adult" and profile.legacy_complete,
        "mapped_topics": {k: list(v) for k, v in map_topics(profile)},
        "clinical_applicability": "not_assessed",
    }
