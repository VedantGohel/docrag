"""The report draws with Agg whatever MPLBACKEND says (D66): Kaggle's notebook exports an
inline backend the project environment does not have, and matplotlib raises on it at import."""

from __future__ import annotations

import os
import subprocess
import sys

INLINE = "module://matplotlib_inline.backend_inline"


def _python(code: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "MPLBACKEND": INLINE}
    return subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300
    )


def test_bare_matplotlib_fails_on_kaggles_inline_backend() -> None:
    """The failure run 4's report step hit, reproduced: the fix below is needed."""
    bare = _python("import matplotlib")
    assert bare.returncode != 0 and "not a valid value for backend" in bare.stderr


def test_the_figures_module_imports_and_draws_with_agg_anyway() -> None:
    code = (
        "import docrag.eval.figures as f, matplotlib; "
        "fig, ax = f.plt.subplots(); ax.plot([0, 1]); "
        "import io; buf = io.BytesIO(); fig.savefig(buf, format='png'); "
        "print(matplotlib.get_backend().lower(), len(buf.getvalue()) > 0)"
    )
    res = _python(code)
    assert res.returncode == 0, res.stderr
    assert res.stdout.split() == ["agg", "True"]
