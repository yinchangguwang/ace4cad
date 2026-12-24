"""Tests for blind-constraints mode, 3D IoU/CD metrics, and length fallback."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cadquery as cq

import llm
from cadkit.geometry_metrics import compare_shapes
from cadkit.task_schema import CadTask
from eval.cad.data_processor import DataProcessor


class _FakeCompletions:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.responses.pop(0)


def _fake_resp(content: str, finish_reason: str, pt: int = 100, ct: int = 200):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason=finish_reason,
            )
        ],
        usage=SimpleNamespace(prompt_tokens=pt, completion_tokens=ct),
    )


class TestBlindAndGeometryEval(unittest.TestCase):
    def test_blind_constraints_hides_gt_numbers(self):
        task = CadTask(
            task_id="fc-test-01",
            instruction="A simple rectangular block 40 by 20 by 10 mm.",
            units="mm",
            coordinate_system={"origin": "as_built", "axes": {"x": "x", "y": "y", "z": "z"}},
            constraints={
                "bbox_size": {"x": 40.0, "y": 20.0, "z": 10.0},
                "volume": {"target": 8000.0},
                "area": {"target": 2800.0, "rel_tolerance": 1e-5},
                "holes": {"count": 1, "diameter": 5.0, "positions": [[0, 0]]},
                "topology": {"cylinders": 1},
            },
            tolerances={"length": 0.05, "volume_rel": 0.002},
            output_format="step",
            metadata={
                "family": "futurecad",
                "source": "FutureCAD",
                "constraints_derived": ["area", "holes", "topology"],
                "reference_program_sha256": "abc123",
                "_reference_program": "import cadquery as cq\nresult = cq.Workplane('XY').box(40,20,10)\n",
            },
        )
        sample = task.to_sample(blind_constraints=True)
        for forbidden in (
            "Design constraints",
            "8000.0",
            "2800.0",
            "bbox_size",
            "holes",
            "topology",
            "tolerances",
            "constraints_derived",
            "reference_program_sha256",
            "_reference_program",
        ):
            self.assertNotIn(forbidden, sample["question"])
            self.assertNotIn(forbidden, sample["context"])

        self.assertIn("40 by 20 by 10", sample["question"])
        target = json.loads(sample["target"])
        self.assertEqual(target["constraints"]["volume"]["target"], 8000.0)

        # Default non-blind behavior preserved
        normal = task.to_sample()
        self.assertIn("Design constraints:", normal["question"])
        self.assertIn("8000.0", normal["context"])

    def test_compare_shapes_identical_shifted_rotated_and_different(self):
        gt = cq.Workplane("XY").box(40, 20, 10).val()
        shifted_rot = (
            cq.Workplane("XY")
            .box(20, 40, 10)
            .translate((15, -8, 12))
            .val()
        )
        m_same = compare_shapes(shifted_rot, gt, n_points=1024, align_rotation=True)
        self.assertGreater(m_same["iou_3d"], 0.99)
        self.assertLess(m_same["cd_norm"], 0.02)

        diff = cq.Workplane("XY").cylinder(50, 4).val()
        m_diff = compare_shapes(diff, gt, n_points=1024, align_rotation=True)
        self.assertLess(m_diff["iou_3d"], 0.50)
        self.assertGreater(m_diff["cd_norm"], 0.05)

        # Multi-solid compound
        c1 = cq.Workplane("XY").box(10, 10, 10).translate((-15, 0, 0)).val()
        c2 = cq.Workplane("XY").box(10, 10, 10).translate((15, 0, 0)).val()
        comp_gt = cq.Compound.makeCompound([c1, c2])
        comp_pred = comp_gt.translate((5, 5, 5))
        m_comp = compare_shapes(comp_pred, comp_gt, n_points=1024, align_rotation=True)
        self.assertGreater(m_comp["iou_3d"], 0.99)

    def test_length_fallback_retries_with_lower_effort(self):
        completions = _FakeCompletions(
            [
                _fake_resp("", "length", pt=500, ct=32768),
                _fake_resp('{"reasoning":"ok","final_answer":"import cadquery as cq\\nresult = cq.Workplane(\'XY\').box(10,10,10)\\n"}', "stop", pt=560, ct=180),
            ]
        )
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        content, info = llm.timed_llm_call(
            client=client,
            api_provider="deepseek",
            model="deepseek-flash",
            prompt="build a box",
            role="generator",
            call_id="test_fallback",
            max_tokens=32768,
            use_json_mode=True,
            temperature=0.0,
            extra_body={"thinking": {"type": "enabled"}, "reasoning_effort": "high"},
            fallback_on_length=True,
        )
        self.assertEqual(len(completions.calls), 2)
        self.assertEqual(completions.calls[1]["extra_body"]["reasoning_effort"], "low")
        self.assertIn("RETRY NOTICE", completions.calls[1]["messages"][0]["content"])
        self.assertTrue(info["length_fallback_triggered"])
        self.assertEqual(info["length_fallback_first_tokens"], 32768)
        self.assertEqual(info["length_fallback_retry_tokens"], 180)
        self.assertEqual(info["total_completion_tokens"], 32948)
        self.assertEqual(info["finish_reason"], "stop")
        self.assertFalse(info["empty_content"])
        self.assertIn("final_answer", content)

    def test_data_processor_geometry_3d_grading(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw = [
                {
                    "task_id": "g3d-001",
                    "instruction": "A 40x20x10 mm box.",
                    "units": "mm",
                    "coordinate_system": {"origin": "as_built", "axes": {"x": "x", "y": "y", "z": "z"}},
                    "constraints": {"volume": {"target": 8000.0}, "bbox_size": {"x": 40.0, "y": 20.0, "z": 10.0}},
                    "tolerances": {"length": 0.05, "volume_rel": 0.002},
                    "output_format": "step",
                    "metadata": {
                        "family": "futurecad",
                        "_reference_program": "import cadquery as cq\nresult = cq.Workplane('XY').box(40, 20, 10)\n",
                    },
                }
            ]
            dp = DataProcessor(
                task_name="g3d_test",
                run_root=str(tmp_path / "runs"),
                timeout_s=60.0,
                verify_roundtrip=False,
                grading_mode="geometry_3d",
                blind_constraints=True,
                iou_threshold=0.50,
                cd_norm_threshold=0.08,
            )
            samples = dp.process_task_data(raw)
            self.assertNotIn("8000.0", samples[0]["question"])
            self.assertNotIn("8000.0", samples[0]["context"])

            # Exact rotated match passes
            good = "import cadquery as cq\nresult = cq.Workplane('XY').box(20, 40, 10)\n"
            self.assertTrue(dp.answer_is_correct(good, samples[0]["target"]))
            ev_good = dp.evidence_for(good, samples[0]["target"])
            self.assertGreater(ev_good["geometry_3d"]["iou_3d"], 0.99)

            # Wrong shape fails with geometry_3d_mismatch
            bad = "import cadquery as cq\nresult = cq.Workplane('XY').cylinder(40, 4)\n"
            self.assertFalse(dp.answer_is_correct(bad, samples[0]["target"]))
            ev_bad = dp.evidence_for(bad, samples[0]["target"])
            self.assertEqual(ev_bad["failure_type"], "geometry_3d_mismatch")
            self.assertIn("iou_3d", ev_bad["constraints"]["failed_checks"])

            # Persisted geometry_report.json and summary include geometry_3d metrics
            report = json.loads((Path(ev_good["workdir"]) / "geometry_report.json").read_text(encoding="utf-8"))
            self.assertIn("geometry_3d", report)
            summary_path = dp.write_summary(tmp_path / "summary.json")
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertIn("mean_iou_3d", summary["stats"])
            self.assertIn("mean_cd_norm", summary["stats"])


if __name__ == "__main__":
    unittest.main()
