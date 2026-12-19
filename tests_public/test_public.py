"""CPU tests for the shipped candidate and its synthetic fixtures."""
import copy
import hashlib
import importlib
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts import demo_scorer, reproduce_results as stats
from sqlforge.public_dpo_checks_v1 import comparison, full_token_hash, validate_reference
from sqlforge.public_reward_checks_v1 import coverage
from sqlforge.scorer import Sandbox, scoped_path

ROOT = Path(__file__).resolve().parents[1]


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups_bytes = (ROOT / "results/paired-groups.json").read_bytes()
        cls.summary_bytes = (ROOT / "results/summary.json").read_bytes()
        cls.groups = stats.decode(cls.groups_bytes)

    def test_exact_primary_and_paired_cells(self):
        r = stats.verify_artifacts(self.summary_bytes, self.groups_bytes)
        self.assertEqual((r["models"]["M0"]["correct"],r["models"]["M1"]["correct"]), (429, 572))
        self.assertEqual(r["n"], 1034)
        self.assertEqual(r["H1"]["pair_counts"], dict(both_correct=360, gains=212, losses=69, both_incorrect=393))
        self.assertEqual(r["H1"]["group_directions"], dict(increase=16, decrease=3, tie=1))
        self.assertAlmostEqual(r["H1"]["micro_delta"], 0.13829787234042554, places=12)
        self.assertAlmostEqual(r["H1"]["macro_delta"], 0.1740181964507686, places=12)

    def test_seed_and_linear_quantiles(self):
        summary = stats.decode(self.summary_bytes)
        h = summary["primary"]["H1"]
        self.assertEqual((h["interval"]["seed"],h["interval"]["draws"]), (42, 10000))
        self.assertAlmostEqual(h["interval"]["micro"]["lower"], 0.08725376196990425, places=12)
        self.assertAlmostEqual(h["interval"]["micro"]["upper"], 0.19275888475346658, places=12)
        self.assertAlmostEqual(h["interval"]["macro"]["lower"], 0.1147256451079593, places=12)
        self.assertAlmostEqual(h["interval"]["macro"]["upper"], 0.23430604162957152, places=12)
        self.assertEqual(stats.percentile([0, 4], 0.25), 1)

    def test_bad_group_cell_and_noninteger(self):
        for field, value in (("losses", 9000), ("n", True), ("gains", -1), ("m1_correct", 0.5)):
            with self.subTest(field=field):
                candidate = copy.deepcopy(self.groups)
                candidate[0][field] = value
                with self.assertRaises(ValueError):
                    stats.analyze(candidate)

    def test_group_order_duplicates_and_fixed_size(self):
        for candidate in (self.groups[::-1], [self.groups[0], *self.groups[:-1]], self.groups[:-1]):
            with self.assertRaises(ValueError):
                stats.analyze(candidate)
        changed = copy.deepcopy(self.groups)
        changed[0]["n"] += 1
        with self.assertRaisesRegex(ValueError, "1034"):
            stats.analyze(changed)

    def test_rejects_bad_digest_and_altered_expected_value(self):
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            stats.verify_artifacts(self.summary_bytes, self.groups_bytes + b"\n")
        summary = stats.decode(self.summary_bytes)
        summary["primary"]["H1"]["interval"]["seed"] = 43
        with self.assertRaisesRegex(ValueError, "seed"):
            stats.verify_artifacts(json.dumps(summary).encode(), self.groups_bytes)

    def test_rejects_duplicate_and_nonfinite_json(self):
        for raw in (b'{"n":1,"n":2}', b'{"value":NaN}'):
            with self.assertRaises(ValueError):
                stats.decode(raw)

    def test_m2_has_only_structural_metadata(self):
        summary = stats.decode(self.summary_bytes)
        self.assertEqual(summary["M2_holdout"],dict(status="unavailable",completed_cases=580,planned_cases=1034))
        self.assertEqual(summary["champion"],"M1")
        self.assertEqual(summary["panel"],"PARTIAL")


class ScorerTests(unittest.TestCase):
    def test_fixed_demo(self):
        self.assertEqual(demo_scorer.run_demo(), {
            "equivalent read":"correct", "different result":"mismatch",
            "write request":"denied", "attachment request":"denied"})

    def test_scoped_path_and_worker_allowlist(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            path = demo_scorer.make_fixture(root)
            self.assertEqual(scoped_path(root,demo_scorer.DB),path)
            with self.assertRaises(ValueError):
                scoped_path(root,"../outside")
            with Sandbox(root,{demo_scorer.DB}) as sandbox, self.assertRaises(ValueError):
                sandbox.reference("not_in_scope",demo_scorer.REFERENCE)

    def test_sidecar_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            p = demo_scorer.make_fixture(root)
            p.with_suffix(".sqlite-wal").touch()
            with self.assertRaisesRegex(ValueError,"sidecar"):
                scoped_path(root,demo_scorer.DB)


class SourceTests(unittest.TestCase):
    def test_hashes_and_cpu_import_origins(self):
        source_map = json.loads((ROOT / "results/source-map.json").read_bytes())
        for name, metadata in source_map.items():
            path = ROOT / name
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),metadata["sha256"])
            module = name.removesuffix(".py").replace("/",".").removesuffix(".__init__")
            imported = importlib.import_module(module)
            self.assertTrue(Path(imported.__file__).resolve().is_relative_to(ROOT))
        self.assertNotIn("torch",sys.modules)

    def test_private_entrypoints_fail_closed(self):
        from sqlforge.sprint02_data import verify_references
        from sqlforge.sprint03b_data import prepare
        for entry in (verify_references,prepare):
            with self.assertRaisesRegex(RuntimeError,"private research preflight"):
                entry()

    def test_dpo_cache_and_result_shape_fixture(self):
        good = SimpleNamespace(ids=[1, 2, 3], labels=[-100, 2, 3], supervised_tokens=2)
        bad = SimpleNamespace(ids=[1, 4], labels=[-100, 4], supervised_tokens=1)
        pair = dict(pair_id="synthetic-pair",id="case",db_id="invented")
        score = dict(pair,paired_ids_and_labels_sha256=full_token_hash(good,bad),chosen_labels=2,rejected_labels=1,
                     chosen_total=3,rejected_total=2,ref_chosen=-2.0,ref_rejected=-3.0,ref_margin=1.0)
        validate_reference(score,pair,good,bad)
        with self.assertRaises(ValueError):
            validate_reference({**score,"ref_margin":0.0},pair,good,bad)
        result = SimpleNamespace(arity=1,rows=[(2,),(2,)])
        self.assertEqual(comparison(result,result)["overlap_rows_multiset"],2)

    def test_reward_mutation_coverage(self):
        cell = {"observed_sha256":"synthetic"}
        self.assertIsNone(coverage([{"instances":{"shadow":cell},"killed_by":["shadow"]}]))
        self.assertEqual(coverage([{"instances":{"shadow":cell},"killed_by":[]}]),"surviving_mutant")
        self.assertEqual(coverage([{"instances":{"original":cell},"killed_by":["original"]}]),"no_shadow_kill")

    def test_relative_document_links(self):
        for doc in (ROOT / "README.md",*sorted((ROOT / "docs").glob("*.md"))):
            for url in re.findall(r"\]\(([^)]+)\)",doc.read_text(encoding="utf-8")):
                if url.startswith(("https://","#")):
                    continue
                path = (doc.parent / url.split("#",1)[0]).resolve()
                self.assertTrue(path.is_relative_to(ROOT) and path.is_file(),f"{doc.name}: {url}")

    def test_ci_is_cpu_only_and_read_only(self):
        workflow = (ROOT / ".github/workflows/cpu.yml").read_text(encoding="utf-8")
        for term in ("contents: read","windows-latest","ubuntu-latest","persist-credentials: false",
                     "scripts/reproduce_results.py","scripts/demo_scorer.py","unittest discover -s tests_public"):
            self.assertIn(term, workflow)
        self.assertNotRegex(workflow,r"(?i)secrets\.|upload|pip install|cuda")


if __name__ == "__main__":
    unittest.main()
