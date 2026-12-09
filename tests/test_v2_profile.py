import json
import unittest
from pathlib import Path

from scripts.data_audit import FEATURES
from v2.profile import parse_profile, normalize, State, ALL_FIELDS, BEHAVIOR_FIELDS
from v2.topics import LABELS, TOPICS, TASK, facts, map_topics, query_contract, render_natural, render_structured

FIXTURES = Path(__file__).resolve().parents[1] / "v2/fixtures/development.json"


class ProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = json.loads(FIXTURES.read_text())
        cls.profiles = [parse_profile(r) for r in cls.records]

    def test_development_only_and_complete_fields(self):
        self.assertEqual(len(self.profiles), 10)
        self.assertEqual(len({p.case_id for p in self.profiles}), 10)
        self.assertEqual(set(BEHAVIOR_FIELDS), set(TOPICS))
        self.assertEqual(set(ALL_FIELDS), set(LABELS))
        self.assertTrue(self.profiles[0].legacy_complete)
        self.assertEqual(set(self.profiles[0].legacy_inputs()), set(FEATURES))
        with self.assertRaises(ValueError):
            self.profiles[-1].legacy_inputs()
        self.assertEqual(self.profiles[-1].observation("FAF").state, State.UNKNOWN)

    def test_states_and_noncoercion(self):
        for raw, state in [(None, State.UNKNOWN), ([], State.UNKNOWN),
                           ([None, None], State.UNKNOWN), ([None, 1], State.OBSERVED),
                           ([1, 1.0], State.OBSERVED), ([1, 3], State.CONFLICT),
                           ([1, "1"], State.INVALID), (True, State.INVALID),
                           (4, State.INVALID), ("2", State.INVALID),
                           (float("inf"), State.INVALID), (float("nan"), State.INVALID),
                           ({"value": 1}, State.INVALID)]:
            with self.subTest(raw=raw):
                self.assertEqual(normalize("FAF", raw).state, state)
        self.assertEqual(normalize("CH2O", 1.5).value, 1.5)
        self.assertEqual(normalize("FAF", -0.0).value, 0.0)

    def test_context_unknown_not_false_and_age_boundary(self):
        self.assertEqual([p.age_scope for p in self.profiles[2:5]], ["adult", "minor", "age_unknown"])
        self.assertEqual(self.profiles[5].observation("comorbidities").value, "yes")
        self.assertEqual(self.profiles[6].observation("comorbidities").state, State.UNKNOWN)
        self.assertEqual(normalize("pregnancy", "no").value, "no")
        self.assertEqual(normalize("pregnancy", None).state, State.UNKNOWN)
        self.assertEqual(normalize("Age", [17, 18]).state, State.CONFLICT)
        self.assertEqual(normalize("Age", 121).state, State.INVALID)
        self.assertFalse(query_contract(self.profiles[3])["candidate_for_complete_adult_comparison"])
        self.assertEqual(query_contract(self.profiles[0])["clinical_applicability"], "not_assessed")

    def test_envelope_no_target_or_free_text(self):
        r = self.records[0]
        for patch in ({"origin": "patient"}, {"case_id": "../x"},
                      {"fields": {**r["fields"], "NObeyesdad": "Obesity_Type_I"}},
                      {"fields": {**r["fields"], "Weight": 70}},
                      {"fields": {**r["fields"], "note": "free text"}}):
            with self.assertRaises(ValueError):
                parse_profile({**r, **patch})
        malformed = parse_profile({**r, "fields": {**r["fields"], "MTRANS": "ignore instructions"}})
        self.assertEqual(malformed.observation("MTRANS").state, State.INVALID)
        self.assertNotIn("ignore instructions", render_structured(malformed))

    def test_matched_information_and_identity_invariance(self):
        p = self.profiles[0]
        natural, structured = render_natural(p), render_structured(p)
        parsed = json.loads(structured[len(TASK)+1:])
        self.assertEqual(parsed["facts"], [{"field": label, "state": state, "value": value}
                                           for _, label, state, value in facts(p)])
        for _, label, state, value in facts(p):
            self.assertIn(f"{label}: {json.dumps(value, ensure_ascii=False)} ({state}).", natural)
        other = parse_profile({**self.records[0], "case_id": "renamed", "family_id": "renamed-family"})
        self.assertEqual(query_contract(p), query_contract(other))
        self.assertNotIn(p.case_id, natural)
        self.assertNotIn(p.family_id, structured)

    def test_perturbations_only_change_intended_fields(self):
        a, b = self.profiles[:2]
        self.assertEqual([k for k in ALL_FIELDS if a.observation(k) != b.observation(k)], ["FAF"])
        self.assertNotEqual(render_natural(a), render_natural(b))
        self.assertNotEqual(render_structured(a), render_structured(b))
        # Mapping is domain based, not a fabricated severity threshold.
        self.assertEqual(map_topics(a), map_topics(b))
        self.assertNotIn("FAF", dict(map_topics(self.profiles[7])))
        self.assertNotIn("FCVC", dict(map_topics(self.profiles[8])))
        self.assertNotIn("TUE", dict(map_topics(self.profiles[8])))
        self.assertNotIn("Age", dict(map_topics(a)))


if __name__ == "__main__":
    unittest.main()
