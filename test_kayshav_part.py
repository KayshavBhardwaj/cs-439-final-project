import os
import sys
import unittest
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backend_bases import MouseEvent
import numpy as np
from PyQt6 import QtWidgets

from kayshav_dashboard import ApplicationWindow
from temporal_charts import (
    compute_heatmap_matrices,
    get_weather_options,
    get_year_options,
    load_temporal_data,
    plot_temporal_heatmap,
    plot_temporal_trends,
)
from xgboost_charts import (
    load_xgb_artifacts,
    plot_feature_breakdown,
    plot_feature_importance,
    plot_prediction_gauge,
    predict_injury_probability,
)


class TestTemporalAndXGBoost(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # load shared temporal summaries and trained xgboost artifacts once
        cls.monthly_df, cls.hourly_df = load_temporal_data(None)
        cls.model, cls.metadata = load_xgb_artifacts("xgb_artifacts")

    def test_temporal_data_loaded(self):
        # check years, weather options, and fallback cleaned_crashes directory
        years = get_year_options(self.monthly_df)
        self.assertGreaterEqual(len(years), 9)
        self.assertEqual(years[0], 2018)
        weathers = get_weather_options(self.monthly_df)
        self.assertEqual(weathers[0], "ALL")
        self.assertIn("CLEAR", weathers)
        m_clean, h_clean = load_temporal_data("cleaned_crashes")
        self.assertFalse(m_clean.empty)
        self.assertFalse(h_clean.empty)

    def test_heatmap_matrix_shape_and_values(self):
        # check 7x24 matrix shape, crash totals, and night vs midday rate trend
        counts, rates = compute_heatmap_matrices(self.hourly_df, year="ALL", weather="ALL")
        self.assertEqual(counts.shape, (7, 24))
        self.assertEqual(rates.shape, (7, 24))
        self.assertGreater(counts.sum(), 980000)
        self.assertTrue(np.all((rates >= 0.0) & (rates <= 100.0)))
        self.assertGreater(rates[:, 2].mean(), rates[:, 12].mean())

    def test_all_temporal_plot_modes(self):
        # test all line views, metrics, and empty-filter edge case
        fig, (ax1, ax2) = plt.subplots(1, 2)
        for view in ["Yearly", "Monthly Timeline", "By Month (Seasonal)"]:
            for metric in ["Total Crashes", "Injury Rate (%)"]:
                pts = plot_temporal_trends(
                    ax1, self.monthly_df, view_mode=view, metric=metric, weather="ALL"
                )
                self.assertGreater(len(pts), 0)

        pts_empty = plot_temporal_trends(
            ax1, self.monthly_df, view_mode="Yearly", year_start=1999, year_end=2000
        )
        self.assertEqual(pts_empty, [])

        cbar = None
        for metric in ["Total Crashes", "Injury Rate (%)"]:
            im, cbar, c_mat, r_mat = plot_temporal_heatmap(
                ax2, self.hourly_df, year=2024, metric=metric, weather="CLEAR", cbar=cbar
            )
            self.assertIsNotNone(im)
            self.assertIsNotNone(cbar)
            self.assertEqual(c_mat.shape, (7, 24))
        plt.close(fig)

    def test_xgboost_artifacts_and_predictions(self):
        # verify model roc-auc, feature count, and risk ordering across scenarios
        self.assertGreater(self.metadata["roc_auc"], 0.78)
        self.assertEqual(len(self.metadata["feature_importances"]), 14)

        p_parked = predict_injury_probability(
            self.model, self.metadata, {"first_crash_type": "PARKED MOTOR VEHICLE"}
        )
        p_angle = predict_injury_probability(
            self.model,
            self.metadata,
            {
                "first_crash_type": "ANGLE",
                "intersection_related": "Y",
                "lighting_condition": "DARKNESS, LIGHTED ROAD",
                "hour": 2,
            },
        )
        p_ped = predict_injury_probability(
            self.model,
            self.metadata,
            {
                "first_crash_type": "PEDESTRIAN",
                "lighting_condition": "DARKNESS",
                "posted_speed_limit": 35,
                "num_units": 1,
            },
        )
        self.assertGreater(p_angle, p_parked)
        self.assertGreater(p_ped, p_angle)
        self.assertTrue(0.0 < p_parked < 0.15)
        self.assertTrue(0.5 < p_ped < 1.0)

    def test_xgboost_charts_render(self):
        # render importance, all feature breakdowns, and prediction gauge
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3)
        plot_feature_importance(ax1, self.metadata, selected_feature="lighting_condition")
        for feat in self.metadata["all_features"]:
            plot_feature_breakdown(ax2, self.metadata, feat)
        plot_prediction_gauge(ax3, 0.35, self.metadata["baseline_injury_pct"])
        plt.close(fig)

    def test_pyqt_dashboard_interactions_and_screenshots(self):
        # test interactive pyqt6 widgets, hover events, and save screenshots
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        qapp = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
        win = ApplicationWindow()
        win.show()
        qapp.processEvents()

        t_tab = win.temporal_tab
        t_tab.combo_view.setCurrentText("Monthly Timeline")
        t_tab.combo_metric.setCurrentText("Injury Rate (%)")
        t_tab.combo_weather.setCurrentText("RAIN")
        t_tab.slider_year.setValue(2022)
        self.assertEqual(t_tab.combo_year.currentText(), "2022")
        t_tab.toggle_animation(True)
        t_tab.advance_year_step()
        self.assertEqual(t_tab.combo_year.currentText(), "2023")
        t_tab.toggle_animation(False)

        t_tab.combo_view.setCurrentText("Yearly")
        t_tab.combo_metric.setCurrentText("Injury Rate (%)")
        t_tab.combo_weather.setCurrentText("ALL")
        t_tab.combo_year.setCurrentText("ALL")
        qapp.processEvents()
        os.makedirs("/tmp/hw5_previews", exist_ok=True)
        win.grab().save("/tmp/hw5_previews/pyqt_tab1_temporal.png")

        x_tab = win.xgb_tab
        x_tab.combo_inspect.setCurrentIndex(1)
        x_tab.cat_combos["first_crash_type"].setCurrentText("ANGLE")
        x_tab.cat_combos["intersection_related"].setCurrentText("Y")
        x_tab.slider_speed.setValue(45)
        x_tab.slider_hour.setValue(2)
        qapp.processEvents()

        tabs = win.centralWidget()
        tabs.setCurrentIndex(1)
        qapp.processEvents()
        win.grab().save("/tmp/hw5_previews/pyqt_tab2_xgboost.png")

        heat_px = t_tab.ax_heat.transData.transform((2, 6))
        ev_heat = MouseEvent("motion_notify_event", t_tab.mpl_canvas, int(heat_px[0]), int(heat_px[1]))
        t_tab.on_hover(ev_heat)
        self.assertTrue(t_tab.annot_heat.get_visible())
        self.assertIn("Sun 02:00-02:59", t_tab.annot_heat.get_text())

        px_x, px_y, _ = t_tab.hover_points[0]
        line_px = t_tab.ax_line.transData.transform((px_x, px_y))
        ev_line = MouseEvent("motion_notify_event", t_tab.mpl_canvas, int(line_px[0]), int(line_px[1]))
        t_tab.on_hover(ev_line)
        self.assertTrue(t_tab.annot_line.get_visible())

        x_tab.reset_defaults()
        self.assertEqual(
            x_tab.cat_combos["first_crash_type"].currentText(),
            self.metadata["defaults"]["first_crash_type"],
        )
        win.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
