"""app_build.py with a user think time: sleeps USER_DELAY_S (default 2.0) before every user turn after a conversation's
first one (the fixture sends the next user turn ~3 ms after a finish; real users take seconds). Session N, closed-loop
own-output comparison. Usage: same arguments as tools/app_build.py."""
import os, sys, time
sys.path.insert(0, "/home/theo/llm/white-whale/tools")
import app_build  # noqa: E402

DELAY = float(os.environ.get("USER_DELAY_S", "2.0"))
d = list(app_build.run_task.__defaults__)
orig = d[1]


def delayed(base, key, messages, *a, **k):
    if messages and messages[-1].get("role") == "user" and any(m.get("role") == "assistant" for m in messages):
        time.sleep(DELAY)
    return orig(base, key, messages, *a, **k)


d[1] = delayed
app_build.run_task.__defaults__ = tuple(d)
sys.exit(app_build.main())
