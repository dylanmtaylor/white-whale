"""tools/edit_scaling.py with a fresh preamble (session W, B1): `--preamble TEXT` replaces the first line
"Here is a Python module:" (salt_check.py: same 25,625-token geometry, first difference at 25,603), so each sample is
a cold six-edit fan-out on a held engine. Prints one JSON line per wave like edit_scaling.py, plus the preamble."""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../tools"))
import edit_scaling, ww_env
HEAD = "Here is a Python module:"
ap = argparse.ArgumentParser()
ap.add_argument("--preamble", required=True)
ap.add_argument("--clients", type=int, default=6)
ap.add_argument("--waves", type=int, default=1)
ap.add_argument("--base", default=ww_env.base_url())
a = ap.parse_args()
orig = edit_scaling.prompt
edit_scaling.prompt = lambda start: orig(start).replace(HEAD, a.preamble, 1)
key = os.environ.get("DSV41_API_KEY") or os.environ["API_KEY"]
for idx in range(a.waves):
    print(json.dumps(dict(wave=idx, preamble=a.preamble, **edit_scaling.wave(a.base.rstrip("/") + "/v1/chat/completions", key, a.clients))), flush=True)
