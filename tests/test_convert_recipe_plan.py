"""tools/convert_recipe_plan.py: a Diffbot recipe host-expert plan becomes an engine cold plan (backbone layers 0-39,
json.dumps defaults, no trailing newline), and plans/cold-agent30-1214.json is that conversion of the 1214 plan."""
import _sandbox  # noqa: F401,I001  (first import: the test sandbox, tests/_sandbox.py)
import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import convert_recipe_plan as crp


def recipe_plan(ids=lambda layer: [layer % 7, 100 + layer]):
    plan = {f"language_model.model.layers.{l}.ffn.experts": ids(l) for l in range(crp.LAYERS)}
    plan.update({f"model.layers.{l}.ffn.experts": [] for l in (40, 41, 42)})
    return plan


class ConvertRecipePlan(unittest.TestCase):
    def test_backbone_layers_in_order_and_drafter_layers_dropped(self):
        out = crp.convert(recipe_plan(), "plan-x.json")
        self.assertEqual(list(out["cold"]), [str(l) for l in range(crp.LAYERS)])
        self.assertEqual(out["cold"]["3"], [3, 103])
        self.assertEqual(out["source"], "diffbot recipe plan-x.json (cold experts in host RAM), backbone layers 0-39")
        self.assertTrue(crp.convert(recipe_plan(), "p.json", "cmd")["source"].endswith("; built with: cmd"))

    def test_bad_plans_are_refused(self):
        drafter = recipe_plan()
        drafter["model.layers.40.ffn.experts"] = [1]
        missing = recipe_plan()
        del missing["language_model.model.layers.5.ffn.experts"]
        for bad in (drafter, missing, recipe_plan(lambda l: [384]), recipe_plan(lambda l: [1, 1]), {"x": []}):
            with self.assertRaises(ValueError):
                crp.convert(bad, "p.json")

    def test_cli_writes_json_without_a_trailing_newline(self):
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d, "plan-y.json"), Path(d, "out.json")
            src.write_text(json.dumps(recipe_plan()))
            crp.main([str(src), "--out", str(dst), "--command"])
            text = dst.read_text()
            self.assertFalse(text.endswith("\n"))
            self.assertIn("--command", json.loads(text)["source"])

    def test_the_bundled_1214_plan(self):
        plan = json.loads((REPO / "plans" / "cold-agent30-1214.json").read_text())
        self.assertIn("plan-1214-agent30-c512.json", plan["source"])
        self.assertIn("tools/convert_recipe_plan.py", plan["source"])
        self.assertEqual(sum(len(v) for v in plan["cold"].values()), 5296)
        self.assertEqual(list(plan["cold"]), [str(l) for l in range(crp.LAYERS)])


if __name__ == "__main__":
    unittest.main()
