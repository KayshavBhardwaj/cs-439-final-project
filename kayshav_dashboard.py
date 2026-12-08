"""Interactive PyQt6 dashboard for Kayshav's Chicago crash visualizations.

Combines two modular QWidget tabs so they can run standalone for testing/demo
or be embedded directly into the team's main PyQt6 window:
1. TemporalTabWidget: Line charts (yearly, monthly timeline, seasonal) paired
   with an interactive Hour-of-Day x Day-of-Week heatmap, year slider/animation,
   weather filter, and hover tooltips.
2. XGBoostTabWidget: XGBoost Gain feature-importance chart, per-feature injury
   rate breakdown, and a live "What-If" crash severity risk estimator.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import PyQt6
from PyQt6 import QtCore, QtWidgets
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

from temporal_charts import (
    DAY_LABELS,
    compute_max_yearly_heatmap_scale,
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


# Ensure Qt finds the macOS/cross-platform plugin directory inside PyQt6
os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = os.path.join(
    os.path.dirname(PyQt6.__file__), "Qt6", "plugins", "platforms"
)


class TemporalTabWidget(QWidget):
    """Modular widget displaying temporal line charts and interactive heatmaps."""

    def __init__(self, monthly_df, hourly_df, parent=None):
        super().__init__(parent)
        self.monthly_df = monthly_df
        self.hourly_df = hourly_df
        self.years = get_year_options(monthly_df)
        self.weather_options = get_weather_options(monthly_df)

        self.cbar = None
        self.hover_points = []
        self.heat_counts = np.zeros((7, 24))
        self.heat_rates = np.zeros((7, 24))

        # Timer for stepping through years when Play is pressed
        self.anim_timer = QtCore.QTimer(self)
        self.anim_timer.setInterval(900)
        self.anim_timer.timeout.connect(self._advance_year_step)

        self._build_ui()
        self.update_charts()

    def _build_ui(self):
        main_layout = QVBoxLayout(self)

        # Controls bar
        controls = QGridLayout()

        self.combo_view = QComboBox()
        self.combo_view.addItems(["Yearly", "Monthly Timeline", "By Month (Seasonal)"])

        self.combo_metric = QComboBox()
        self.combo_metric.addItems(["Total Crashes", "Injury Rate (%)"])

        self.combo_weather = QComboBox()
        self.combo_weather.addItems(self.weather_options)

        self.combo_year = QComboBox()
        self.combo_year.addItem("ALL")
        for yr in self.years:
            self.combo_year.addItem(str(yr))

        # Slider value = min_year - 1 means ALL; min_year..max_year means single year
        min_yr = self.years[0]
        max_yr = self.years[-1]
        self.slider_year = QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider_year.setMinimum(min_yr - 1)
        self.slider_year.setMaximum(max_yr)
        self.slider_year.setValue(min_yr - 1)

        self.lbl_year = QLabel("All Years")
        self.lbl_year.setMinimumWidth(75)

        self.btn_play = QPushButton("Play Years")
        self.btn_play.setCheckable(True)

        self.chk_lock_scale = QCheckBox("Lock Heatmap Scale Across Years")
        self.chk_lock_scale.setChecked(True)

        controls.addWidget(QLabel("Line View:"), 0, 0)
        controls.addWidget(self.combo_view, 0, 1)
        controls.addWidget(QLabel("Metric:"), 0, 2)
        controls.addWidget(self.combo_metric, 0, 3)
        controls.addWidget(QLabel("Weather:"), 0, 4)
        controls.addWidget(self.combo_weather, 0, 5)

        controls.addWidget(QLabel("Heatmap Year:"), 1, 0)
        controls.addWidget(self.combo_year, 1, 1)
        controls.addWidget(self.slider_year, 1, 2, 1, 2)
        controls.addWidget(self.lbl_year, 1, 4)
        controls.addWidget(self.btn_play, 1, 5)
        controls.addWidget(self.chk_lock_scale, 2, 0, 1, 3)

        main_layout.addLayout(controls)

        # Matplotlib canvas + toolbar
        self.mpl_canvas = FigureCanvas(Figure(figsize=(13, 5.6)))
        self.toolbar = NavigationToolbar(self.mpl_canvas, self)
        self.ax_line, self.ax_heat = self.mpl_canvas.figure.subplots(1, 2)

        # Create reusable hover annotations (one per subplot)
        self.annot_line = self.ax_line.annotate(
            "",
            xy=(0, 0),
            xytext=(12, 12),
            textcoords="offset points",
            bbox=dict(boxstyle="round,pad=0.35", fc="#ffffe0", ec="#444444", alpha=0.95),
            fontsize=8.5,
        )
        self.annot_line.set_visible(False)

        self.annot_heat = self.ax_heat.annotate(
            "",
            xy=(0, 0),
            xytext=(12, 12),
            textcoords="offset points",
            bbox=dict(boxstyle="round,pad=0.35", fc="#ffffe0", ec="#444444", alpha=0.95),
            fontsize=8.5,
        )
        self.annot_heat.set_visible(False)

        main_layout.addWidget(self.toolbar)
        main_layout.addWidget(self.mpl_canvas)

        # Connect signals
        self.combo_view.currentIndexChanged.connect(self.update_charts)
        self.combo_metric.currentIndexChanged.connect(self.update_charts)
        self.combo_weather.currentIndexChanged.connect(self.update_charts)
        self.combo_year.currentIndexChanged.connect(self._on_year_combo_changed)
        self.slider_year.valueChanged.connect(self._on_year_slider_changed)
        self.btn_play.clicked.connect(self._toggle_animation)
        self.chk_lock_scale.stateChanged.connect(self.update_charts)
        self.mpl_canvas.mpl_connect("motion_notify_event", self._on_hover)

    def _on_year_combo_changed(self):
        text = self.combo_year.currentText()
        target_val = (self.years[0] - 1) if text == "ALL" else int(text)
        self.slider_year.blockSignals(True)
        self.slider_year.setValue(target_val)
        self.slider_year.blockSignals(False)
        self.lbl_year.setText("All Years" if text == "ALL" else text)
        self.update_charts()

    def _on_year_slider_changed(self, val):
        text = "ALL" if val < self.years[0] else str(val)
        self.combo_year.blockSignals(True)
        self.combo_year.setCurrentText(text)
        self.combo_year.blockSignals(False)
        self.lbl_year.setText("All Years" if text == "ALL" else text)
        self.update_charts()

    def _toggle_animation(self, checked):
        if checked:
            self.btn_play.setText("Pause")
            if self.combo_year.currentText() == "ALL":
                self.combo_year.setCurrentText(str(self.years[0]))
            self.anim_timer.start()
        else:
            self.btn_play.setText("Play Years")
            self.anim_timer.stop()

    def _advance_year_step(self):
        curr = self.combo_year.currentText()
        if curr == "ALL" or int(curr) >= self.years[-1]:
            next_yr = self.years[0]
        else:
            next_yr = int(curr) + 1
        self.combo_year.setCurrentText(str(next_yr))

    def update_charts(self):
        view_mode = self.combo_view.currentText()
        metric = self.combo_metric.currentText()
        weather = self.combo_weather.currentText()
        year = self.combo_year.currentText()

        self.hover_points = plot_temporal_trends(
            self.ax_line,
            self.monthly_df,
            view_mode=view_mode,
            metric=metric,
            year_start=self.years[0],
            year_end=self.years[-1],
            weather=weather,
        )

        # Lock color scale across individual years when enabled so color stays consistent
        fixed_vmax = None
        if year != "ALL" and self.chk_lock_scale.isChecked():
            fixed_vmax = compute_max_yearly_heatmap_scale(
                self.hourly_df, metric=metric, weather=weather
            )

        _, self.cbar, self.heat_counts, self.heat_rates = plot_temporal_heatmap(
            self.ax_heat,
            self.hourly_df,
            year=year,
            metric=metric,
            weather=weather,
            fixed_vmax=fixed_vmax,
            cbar=self.cbar,
        )

        # Re-create annotations after ax.clear() inside plotting helpers
        self.annot_line = self.ax_line.annotate(
            "",
            xy=(0, 0),
            xytext=(12, 12),
            textcoords="offset points",
            bbox=dict(boxstyle="round,pad=0.35", fc="#ffffe0", ec="#444444", alpha=0.95),
            fontsize=8.5,
        )
        self.annot_line.set_visible(False)

        self.annot_heat = self.ax_heat.annotate(
            "",
            xy=(0, 0),
            xytext=(-70, 14),
            textcoords="offset points",
            bbox=dict(boxstyle="round,pad=0.35", fc="#ffffe0", ec="#444444", alpha=0.95),
            fontsize=8.5,
        )
        self.annot_heat.set_visible(False)

        self.mpl_canvas.figure.tight_layout()
        self.mpl_canvas.draw_idle()

    def _on_hover(self, event):
        changed = False

        # Hover on the temporal line chart
        if event.inaxes == self.ax_line and self.hover_points:
            mouse_px = np.array([event.x, event.y])
            best_pt = None
            best_dist = 20.0  # pixel hit radius
            for px_x, px_y, lbl in self.hover_points:
                disp = self.ax_line.transData.transform((px_x, px_y))
                dist = float(np.linalg.norm(disp - mouse_px))
                if dist < best_dist:
                    best_dist = dist
                    best_pt = (px_x, px_y, lbl)

            if best_pt is not None:
                self.annot_line.xy = (best_pt[0], best_pt[1])
                self.annot_line.set_text(best_pt[2])
                self.annot_line.set_visible(True)
                changed = True
            elif self.annot_line.get_visible():
                self.annot_line.set_visible(False)
                changed = True
        elif self.annot_line.get_visible():
            self.annot_line.set_visible(False)
            changed = True

        # Hover on the Hour x Day heatmap
        if event.inaxes == self.ax_heat and event.xdata is not None and event.ydata is not None:
            col = int(round(event.xdata))
            row = int(round(event.ydata))
            if 0 <= row < 7 and 0 <= col < 24:
                cnt = int(self.heat_counts[row, col])
                rate = float(self.heat_rates[row, col])
                self.annot_heat.xy = (col, row)
                self.annot_heat.set_text(
                    f"{DAY_LABELS[row]} {col:02d}:00-{col:02d}:59\n"
                    f"Crashes: {cnt:,}\nInjury Rate: {rate:.2f}%"
                )
                self.annot_heat.set_visible(True)
                changed = True
            elif self.annot_heat.get_visible():
                self.annot_heat.set_visible(False)
                changed = True
        elif self.annot_heat.get_visible():
            self.annot_heat.set_visible(False)
            changed = True

        if changed:
            self.mpl_canvas.draw_idle()


class XGBoostTabWidget(QWidget):
    """Modular widget for XGBoost feature importance and interactive risk prediction."""

    def __init__(self, model, metadata, parent=None):
        super().__init__(parent)
        self.model = model
        self.metadata = metadata
        self._build_ui()
        self.update_feature_charts()
        self.update_prediction()

    def _build_ui(self):
        main_layout = QHBoxLayout(self)

        # Left side: Feature importance + Feature breakdown plots
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        self.mpl_canvas = FigureCanvas(Figure(figsize=(8.5, 7.2), layout="constrained"))
        self.toolbar = NavigationToolbar(self.mpl_canvas, self)
        self.ax_imp, self.ax_break = self.mpl_canvas.figure.subplots(2, 1)
        left_layout.addWidget(self.toolbar)
        left_layout.addWidget(self.mpl_canvas)
        main_layout.addWidget(left_widget, stretch=3)

        # Right side: Feature inspector + What-If severity risk explorer
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)

        # Feature breakdown selector
        inspect_box = QGroupBox("Feature Breakdown Inspector")
        inspect_box.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        inspect_form = QFormLayout(inspect_box)
        self.combo_inspect = QComboBox()
        for item in self.metadata["feature_importances"]:
            self.combo_inspect.addItem(item["label"], userData=item["feature"])
        inspect_form.addRow("Inspect Feature:", self.combo_inspect)
        right_layout.addWidget(inspect_box)

        # What-If scenario inputs
        sim_box = QGroupBox("What-If Crash Severity Predictor (XGBoost)")
        sim_form = QFormLayout(sim_box)

        self.cat_combos = {}
        combo_fields = [
            ("first_crash_type", "First Crash Type"),
            ("intersection_related", "Intersection Related"),
            ("lighting_condition", "Lighting Condition"),
            ("roadway_surface_cond", "Roadway Surface"),
            ("weather_condition", "Weather Condition"),
            ("trafficway_type", "Trafficway Type"),
            ("traffic_control_device", "Traffic Control"),
        ]
        for feat_key, label_text in combo_fields:
            cb = QComboBox()
            cb.addItems(self.metadata["categories"][feat_key])
            cb.setCurrentText(str(self.metadata["defaults"][feat_key]))
            cb.currentIndexChanged.connect(self.update_prediction)
            self.cat_combos[feat_key] = cb
            sim_form.addRow(label_text + ":", cb)

        # Posted speed limit slider (5 to 70 mph)
        self.slider_speed = QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider_speed.setMinimum(5)
        self.slider_speed.setMaximum(70)
        self.slider_speed.setSingleStep(5)
        self.slider_speed.setValue(int(self.metadata["defaults"]["posted_speed_limit"]))
        self.lbl_speed = QLabel(f"{self.slider_speed.value()} mph")
        speed_row = QHBoxLayout()
        speed_row.addWidget(self.slider_speed)
        speed_row.addWidget(self.lbl_speed)
        sim_form.addRow("Speed Limit:", speed_row)

        # Hour of day slider (0 to 23)
        self.slider_hour = QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider_hour.setMinimum(0)
        self.slider_hour.setMaximum(23)
        self.slider_hour.setValue(int(self.metadata["defaults"]["hour"]))
        self.lbl_hour = QLabel(f"{self.slider_hour.value():02d}:00")
        hour_row = QHBoxLayout()
        hour_row.addWidget(self.slider_hour)
        hour_row.addWidget(self.lbl_hour)
        sim_form.addRow("Hour of Day:", hour_row)

        # Vehicles involved slider (1 to 6)
        self.slider_units = QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider_units.setMinimum(1)
        self.slider_units.setMaximum(6)
        self.slider_units.setValue(int(self.metadata["defaults"]["num_units"]))
        self.lbl_units = QLabel(str(self.slider_units.value()))
        units_row = QHBoxLayout()
        units_row.addWidget(self.slider_units)
        units_row.addWidget(self.lbl_units)
        sim_form.addRow("Vehicles Involved:", units_row)

        self.btn_reset = QPushButton("Reset to Typical Crash Defaults")
        self.btn_reset.clicked.connect(self._reset_defaults)
        sim_form.addRow(self.btn_reset)

        right_layout.addWidget(sim_box)

        # Live prediction gauge canvas
        self.gauge_canvas = FigureCanvas(Figure(figsize=(4.8, 2.3), layout="constrained"))
        self.gauge_canvas.setMinimumHeight(180)
        self.ax_gauge = self.gauge_canvas.figure.subplots()
        right_layout.addWidget(self.gauge_canvas, stretch=1)

        main_layout.addWidget(right_widget, stretch=2)

        # Connect signals
        self.combo_inspect.currentIndexChanged.connect(self.update_feature_charts)
        self.slider_speed.valueChanged.connect(self._on_sliders_changed)
        self.slider_hour.valueChanged.connect(self._on_sliders_changed)
        self.slider_units.valueChanged.connect(self._on_sliders_changed)

    def _on_sliders_changed(self):
        self.lbl_speed.setText(f"{self.slider_speed.value()} mph")
        self.lbl_hour.setText(f"{self.slider_hour.value():02d}:00")
        self.lbl_units.setText(str(self.slider_units.value()))
        self.update_prediction()

    def _reset_defaults(self):
        for feat_key, cb in self.cat_combos.items():
            cb.blockSignals(True)
            cb.setCurrentText(str(self.metadata["defaults"][feat_key]))
            cb.blockSignals(False)

        self.slider_speed.blockSignals(True)
        self.slider_speed.setValue(int(self.metadata["defaults"]["posted_speed_limit"]))
        self.slider_speed.blockSignals(False)

        self.slider_hour.blockSignals(True)
        self.slider_hour.setValue(int(self.metadata["defaults"]["hour"]))
        self.slider_hour.blockSignals(False)

        self.slider_units.blockSignals(True)
        self.slider_units.setValue(int(self.metadata["defaults"]["num_units"]))
        self.slider_units.blockSignals(False)

        self._on_sliders_changed()

    def update_feature_charts(self):
        selected_feature = self.combo_inspect.currentData()
        plot_feature_importance(
            self.ax_imp, self.metadata, selected_feature=selected_feature
        )
        plot_feature_breakdown(self.ax_break, self.metadata, selected_feature)
        self.mpl_canvas.draw_idle()

    def update_prediction(self):
        user_inputs = {
            feat_key: cb.currentText() for feat_key, cb in self.cat_combos.items()
        }
        user_inputs["posted_speed_limit"] = self.slider_speed.value()
        user_inputs["hour"] = self.slider_hour.value()
        user_inputs["num_units"] = self.slider_units.value()

        prob = predict_injury_probability(self.model, self.metadata, user_inputs)
        baseline = float(self.metadata["baseline_injury_pct"])
        plot_prediction_gauge(self.ax_gauge, prob, baseline)
        self.gauge_canvas.draw_idle()


class ApplicationWindow(QtWidgets.QMainWindow):
    """Main standalone window hosting Kayshav's temporal and XGBoost tabs."""

    def __init__(self, data_dir=None, artifacts_dir=Path("xgb_artifacts")):
        super().__init__()
        self.setWindowTitle("Chicago Traffic Crashes: Temporal & XGBoost Analysis")
        self.resize(1380, 820)

        monthly_df, hourly_df = load_temporal_data(data_dir)
        model, metadata = load_xgb_artifacts(artifacts_dir)

        tabs = QTabWidget()
        self.temporal_tab = TemporalTabWidget(monthly_df, hourly_df)
        self.xgb_tab = XGBoostTabWidget(model, metadata)

        tabs.addTab(self.temporal_tab, "Temporal Patterns (Line and Heatmap)")
        tabs.addTab(self.xgb_tab, "XGBoost Severity Analysis and Predictor")
        self.setCentralWidget(tabs)


def main():
    parser = argparse.ArgumentParser(description="Launch Kayshav's Chicago crashes PyQt6 dashboard.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("xgb_artifacts"))
    args = parser.parse_args()

    qapp = QtWidgets.QApplication.instance()
    if not qapp:
        qapp = QtWidgets.QApplication(sys.argv)

    window = ApplicationWindow(data_dir=args.data_dir, artifacts_dir=args.artifacts_dir)
    window.show()
    window.activateWindow()
    window.raise_()
    sys.exit(qapp.exec())


if __name__ == "__main__":
    main()
