
import sys

from pathlib import Path
from streamlit.testing.v1 import AppTest

app_path = Path(sys.argv[1])

app = AppTest.from_file(
    str(app_path),
    default_timeout=120
)

app.run()

if len(app.exception) > 0:

    for exception in app.exception:
        print(exception.message)

    raise RuntimeError(
        "Streamlit application rendering failed."
    )

expected_tabs = [
    "Interactive Recognition",
    "Research Results",
    "Ablation Studies",
    "Explainability & Methodology"
]

actual_tabs = [
    tab.label for tab in app.tabs
]

assert actual_tabs == expected_tabs, (
    f"Unexpected tabs: {actual_tabs}"
)

print("[PASS] Streamlit application rendered")

for tab in actual_tabs:
    print("[PASS]", tab)

print("[PASS] All four application tabs verified")
print("[PASS] No application rendering exceptions")
