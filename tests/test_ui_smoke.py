from pathlib import Path
import warnings

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


class TestUiSmoke:
    def test_app_renders_three_tabs_offline_with_reduced_motion_and_no_deprecations(
        self, isolated_data_dir, monkeypatch, caplog
    ):
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        app_source = APP_PATH.read_text(encoding="utf-8")
        assert "use_container_width" not in app_source
        assert "@media (prefers-reduced-motion: reduce)" in app_source

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()

        assert not at.exception, f"AppTest raised exceptions: {at.exception}"
        assert len(at.tabs) == 3
        assert [tab.label for tab in at.tabs] == [
            "Overview",
            "Data & Quality",
            "Demand Prediction",
        ]

        markdown_blob = "\n".join(el.value for el in at.markdown)
        assert "@media (prefers-reduced-motion: reduce)" in markdown_blob
        assert "Offline Analytical Fallback" in markdown_blob

        deprecation_msgs = [str(w.message) for w in caught if "use_container_width" in str(w.message)]
        deprecation_logs = [
            rec.getMessage() for rec in caplog.records if "use_container_width" in rec.getMessage()
        ]
        assert not deprecation_msgs, f"Unexpected deprecation warnings: {deprecation_msgs}"
        assert not deprecation_logs, f"Unexpected deprecation logs: {deprecation_logs}"

    def test_demand_predict_form_submission_renders_forecast_readout(
        self, isolated_data_dir, monkeypatch
    ):
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
        assert not at.exception

        # Submit the demand prediction form (only form in Tab 3)
        predict_buttons = [
            btn for btn in at.button if btn.label == "Predict Demand"
        ]
        assert predict_buttons, "Expected 'Predict Demand' form submit button"
        predict_buttons[0].click().run()

        assert not at.exception, f"Form submission raised exceptions: {at.exception}"
        metric_map = {m.label: m for m in at.metric}
        assert "Predicted Units Sold" in metric_map
        assert "Estimated Net Revenue (Per Order)" in metric_map
        assert "80% range:" in (metric_map["Predicted Units Sold"].delta or "")
        assert "80% range:" in (metric_map["Estimated Net Revenue (Per Order)"].delta or "")

        markdown_blob = "\n".join(el.value for el in at.markdown)
        assert "dp-forecast-banner" in markdown_blob
