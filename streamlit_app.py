"""Entry point for `streamlit run streamlit_app.py` (also what Streamlit Community Cloud runs).

Works without installing the package: src/ is added to the import path.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from km_assistant.ui import main  # noqa: E402

main()
