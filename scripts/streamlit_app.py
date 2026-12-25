"""The file Streamlit executes (`streamlit run scripts/streamlit_app.py`; use scripts\run_ui.py). It only puts `src` on the
import path and calls the app: all logic is in src/copilot/ui/, which talks to the API over HTTP and nothing else."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from copilot.ui.app import main  # noqa: E402

main()
