"""Tests for FutureCAD transpiler, shard browser, 3D rendering, and export."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from app import futurecad_browser
from cadkit.futurecad_compat import inspect_futurecad_code, transpile_futurecad_code
from cadkit.sandbox import check_program_source
from eval.cad.run import preprocess_data

TEST_SHARD = "rewritten/test-00000-of-00001.parquet"


class TestFutureCadTranspiler(unittest.TestCase):
    def test_extrude_bidir_variants_pass_sandbox_policy(self):
        code = """import cq_monkey_patch
import cadquery as cq

s0 = cq.Workplane('XY').moveTo(0, 0).lineTo(10, 0).lineTo(10, 10).lineTo(0, 10).close()
m1 = s0.extrude_bidir(distance=(5, 0))
s1 = cq.Workplane('XY').moveTo(0, 0).circle(3)
m2 = s1.extrude_bidir(distance=(0, 8))
s2 = cq.Workplane('XY').rect(4, 4)
m3 = s2.extrude_bidir(distance=(6, 6))
s3 = cq.Workplane('XY').rect(4, 4)
m4 = s3.extrude_bidir(distance=(4, 9))
model = m1.union(m2).union(m3).union(m4)
"""
        out, warnings = transpile_futurecad_code(code)
        self.assertEqual(warnings, [])
        self.assertNotIn("cq_monkey_patch", out)
        self.assertIn("result = model", out)
        self.assertEqual(check_program_source(out), [])

    def test_negative_workplanes_and_revolve_bidir_pass_policy(self):
        code = """import cq_monkey_patch
import cadquery as cq

sk = cq.Workplane('-XY').rect(10, 10)
a = sk.extrude_bidir(distance=(3, 0))
sk2 = cq.Workplane('XZ').moveTo(4, 0).lineTo(6, 0).lineTo(6, 2).lineTo(4, 2).close()
b = sk2.revolve_bidir(angleDegrees=(180, 90), axisPoint=(0, 0, 0), axisDir=(0, 0, 1))
c = cq.Workplane('-XZ').rect(2, 2).extrude_bidir(distance=(1, 1))
d = cq.Workplane('-YZ').rect(2, 2).extrude_bidir(distance=(1, 1))
model = a.union(b).union(c).union(d)
"""
        out, warnings = transpile_futurecad_code(code)
        self.assertEqual(warnings, [])
        self.assertIn("def fc_workplane", out)
        self.assertIn("def fc_revolve_bidir", out)
        self.assertEqual(check_program_source(out), [])

    def test_cq_query_strict_vs_preview_noop(self):
        code = """import cq_monkey_patch
import cadquery as cq
model = cq.Workplane('XY').box(10, 10, 10)
model = model.filletQ(cq.Query('top edges'), 1.0)
model = model.chamferQ(cq.Query('bottom edges'), 0.5)
"""
        info = inspect_futurecad_code(code)
        self.assertTrue(info["has_query"])
        self.assertIn("cq.Query", info["ops"])

        with self.assertRaises(ValueError):
            transpile_futurecad_code(code, allow_query_noop=False)

        out, warnings = transpile_futurecad_code(code, allow_query_noop=True)
        self.assertTrue(warnings)
        self.assertNotIn("filletQ", out)
        self.assertNotIn("chamferQ", out)
        self.assertEqual(check_program_source(out), [])


class TestFutureCadBrowser(unittest.TestCase):
    def test_list_shards_and_query_filtering(self):
        shards = futurecad_browser.list_shards()
        self.assertTrue(shards)
        test_info = next((s for s in shards if s["shard"] == TEST_SHARD), None)
        self.assertIsNotNone(test_info)
        self.assertEqual(test_info["split"], "test")
        self.assertEqual(test_info["num_rows"], 4345)

        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp)
            std = futurecad_browser.query_shard(
                TEST_SHARD, compat="standard", page=1, page_size=10, state_dir=state_dir
            )
            self.assertEqual(std["total_in_shard"], 4345)
            self.assertEqual(len(std["items"]), 10)
            self.assertTrue(all(not it["has_query"] for it in std["items"]))
            self.assertEqual(std["standard_in_shard"] + std["query_in_shard"], 4345)

            qonly = futurecad_browser.query_shard(
                TEST_SHARD, compat="query_only", page=1, page_size=5, state_dir=state_dir
            )
            self.assertGreater(qonly["total"], 0)
            self.assertTrue(all(it["has_query"] for it in qonly["items"]))

            hit = futurecad_browser.query_shard(
                TEST_SHARD, compat="all", q="00003850", page=1, page_size=5, state_dir=state_dir
            )
            self.assertEqual([it["id"] for it in hit["items"]], ["00003850"])

    def test_resolve_shard_rejects_path_traversal(self):
        with self.assertRaises(ValueError):
            futurecad_browser.resolve_shard("../FutureCAD.jsonl")
        with self.assertRaises(ValueError):
            futurecad_browser.resolve_shard("rewritten/../../README.md")

    def test_render_real_models_including_neg_plane_and_revolve(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp)
            for mid in ("00000005", "00003850", "00003864"):
                detail = futurecad_browser.render_model(
                    TEST_SHARD, mid, state_dir, allow_query_noop=True, timeout_s=60.0
                )
                self.assertEqual(detail["status"], "success", f"{mid}: {detail.get('error')}")
                self.assertIsNotNone(detail["stl_url"])
                self.assertIsNotNone(detail["step_url"])
                stl_path = futurecad_browser.model_file_path(mid, "model.stl", state_dir)
                step_path = futurecad_browser.model_file_path(mid, "model.step", state_dir)
                self.assertIsNotNone(stl_path)
                self.assertIsNotNone(step_path)
                self.assertGreater(stl_path.stat().st_size, 100)
                self.assertGreater(step_path.stat().st_size, 100)
                geo = detail["geometry"]
                self.assertTrue(geo["is_valid"])
                self.assertGreater(geo["volume"], 0)
                self.assertEqual(len(geo["bbox_size"]), 3)

            # Second fetch should hit cache seamlessly
            cached = futurecad_browser.render_model(
                TEST_SHARD, "00000005", state_dir, allow_query_noop=True, timeout_s=60.0
            )
            self.assertEqual(cached["status"], "success")

    def test_export_eval_only_and_train_val_test_load_via_preprocess_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            state_dir = tmp_path / "state"
            out_dir = tmp_path / "curated"

            # eval_only with 2 standard + 1 cq.Query (should skip the query item)
            res = futurecad_browser.export_dataset(
                [
                    {"shard": TEST_SHARD, "id": "00000005"},
                    {"shard": TEST_SHARD, "id": "00000413"},
                    {"shard": TEST_SHARD, "id": "00000800"},  # has cq.Query
                ],
                name="unit_fc_eval",
                description_level="detail",
                split_mode="eval_only",
                area_rel_tolerance=0.01,
                skip_query=True,
                state_dir=state_dir,
                out_dir=out_dir,
            )
            self.assertEqual(res["kept"], 2)
            self.assertEqual(res["rejected"], 1)
            self.assertEqual(res["rejected_items"][0]["id"], "00000800")

            cfg_path = out_dir / "unit_fc_eval_config.json"
            self.assertTrue(cfg_path.is_file())
            jsonl_path = out_dir / "unit_fc_eval.jsonl"
            rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["constraints"]["area"]["rel_tolerance"], 0.01)
            self.assertIn("_reference_program", rows[0]["metadata"])

            _, _, test_samples, _ = preprocess_data(
                task_name="unit_fc_eval",
                data_config=str(cfg_path),
                mode="eval_only",
                limit=None,
                run_root=str(tmp_path / "runs"),
                timeout_s=30.0,
                verify_roundtrip=False,
            )
            self.assertEqual(len(test_samples), 2)
            # Private field must not leak into model context
            self.assertNotIn("_reference_program", test_samples[0]["context"])

            # train_val_test split with 3 valid models
            res2 = futurecad_browser.export_dataset(
                [
                    {"shard": TEST_SHARD, "id": "00000005"},
                    {"shard": TEST_SHARD, "id": "00000413"},
                    {"shard": TEST_SHARD, "id": "00001926"},
                ],
                name="unit_fc_split",
                description_level="overall",
                split_mode="train_val_test",
                skip_query=True,
                state_dir=state_dir,
                out_dir=out_dir,
            )
            self.assertEqual(res2["kept"], 3)
            self.assertEqual(res2["split_counts"], {"train": 1, "val": 1, "test": 1})
            exports = futurecad_browser.list_exports(out_dir)
            self.assertEqual({e["name"] for e in exports}, {"unit_fc_eval", "unit_fc_split"})


if __name__ == "__main__":
    unittest.main()
