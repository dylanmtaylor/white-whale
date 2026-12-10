"""Reasoning-style instructions (app_build.py --think-style, quality.sh QUALITY_THINK_STYLE, needles.py --think-style).

The one place the instruction text lives. `none` adds nothing (prompts byte-identical to the plain fixture); `terse`
asks the model to reason in short bullets, headings and code fragments instead of flowing prose and to keep the plan
compact: a prompt-side attempt to make planning text more predictable for the code-tuned drafter
(benchmarks/harness/plans/think-style-bracket.md). A style instruction is user-visible: promoting one is a policy call.
"""
NONE = "none"

STYLES = {
    NONE: "",
    "terse": (
        "Reasoning style: when you think, write short bullet points, headings and code fragments, not flowing prose. "
        "Keep the plan compact: name the decisions, the files and the steps; do not restate the task, do not narrate, "
        "and skip explanations that the code itself makes obvious. Use the same style for any plan you show the user."
    ),
}


def text(style: str) -> str:
    """The instruction of `style` ("" for none); KeyError for an unknown style."""
    return STYLES[style]


def apply(system: str, style: str) -> str:
    """`system` with the style's instruction prepended (unchanged for none)."""
    t = text(style)
    return f"{t}\n\n{system}" if t else system


def tag(style: str) -> str:
    """Suffix of the per-task hash key: '' for none, '~<style>' otherwise (a separate greedy reference)."""
    return "" if style == NONE else f"~{style}"
