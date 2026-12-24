from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STREAMLIT_ROOT = PROJECT_ROOT / "apps/streamlit_app"


def test_deprecated_container_width_is_not_used() -> None:
    deprecated_parameter = "use_" + "container_width"
    violations = []

    for path in STREAMLIT_ROOT.rglob("*.py"):
        if deprecated_parameter in path.read_text(encoding="utf-8"):
            violations.append(str(path.relative_to(PROJECT_ROOT)))

    assert not violations, violations


def test_major_navigation_uses_pages() -> None:
    entrypoint = (
        STREAMLIT_ROOT / "aml_risk_app.py"
    ).read_text(encoding="utf-8")

    assert "st.navigation" in entrypoint
    assert "st.Page" in entrypoint
