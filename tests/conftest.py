from pathlib import Path
import sys

import pytest

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import src.ai_summary as ai_summary
import src.api as api
import src.config as config
import src.etl as etl
import src.model as model


@pytest.fixture
def isolated_data_dir(tmp_path, monkeypatch):
    """Redirect all module-level data paths to a temporary directory."""
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "DATA_DIR": data_dir,
        "DB_PATH": data_dir / "datapulse.db",
        "RAW_CSV_PATH": data_dir / "raw_orders.csv",
        "ETL_SUMMARY_PATH": data_dir / "etl_summary.json",
        "MODEL_PATH": data_dir / "demand_model.pkl",
        "MODEL_METRICS_PATH": data_dir / "model_metrics.json",
        "REJECTED_CSV_PATH": data_dir / "rejected_orders.csv",
    }

    for module in (config, etl, model, api, ai_summary):
        for attr, path in paths.items():
            if hasattr(module, attr):
                monkeypatch.setattr(module, attr, path)

    return paths
