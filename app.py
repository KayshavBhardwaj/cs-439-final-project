import sys
import calendar
import argparse as ap
from pathlib import Path

from PyQt6 import QtWidgets
from PyQt6.QtWidgets import QGridLayout, QComboBox, QLabel, QTabWidget, QPushButton

import geospatial
import statistical
from kayshav_dashboard import TemporalTabWidget, XGBoostTabWidget
from temporal_charts import load_temporal_data
from xgboost_charts import load_xgb_artifacts

SHARED_FILTERS = {'year': 'Year', 'month': 'Month',
                  'weather_condition': 'Weather', 'severity': 'Severity'}


class ApplicationWindow(QtWidgets.QMainWindow):
    def __init__(self, data_path, boundary_path):
        super().__init__()
        self.setWindowTitle('Chicago Traffic Crashes (2018-2026)')
        self.main_widget = QtWidgets.QWidget()
        self.setCentralWidget(self.main_widget)

        try:
            boundary = geospatial.load_boundary(boundary_path)
        except Exception as error:
            print(f'Boundary unavailable: {error}. Map will run without community modes.')
            boundary = None
        stats_data = statistical.load_data(data_path)
        monthly_df, hourly_df = load_temporal_data()
        model, metadata = load_xgb_artifacts()

        self.map_tab = geospatial.CrashMap(geospatial.load_data(data_path), boundary)
        self.stats_tab = statistical.CrashStatistics(stats_data)
        self.temporal_tab = TemporalTabWidget(monthly_df, hourly_df)
        self.xgb_tab = XGBoostTabWidget(model, metadata)

        self.tabs = QTabWidget(self.main_widget)
        self.tabs.addTab(self.map_tab, 'Map')
        self.tabs.addTab(self.stats_tab, 'Conditions vs. Severity')
        self.tabs.addTab(self.temporal_tab, 'Time Patterns')
        self.tabs.addTab(self.xgb_tab, 'XGBoost Severity Model')

        self.dropdowns = {}
        for column in SHARED_FILTERS:
            dropdown = QComboBox(self.main_widget)
            dropdown.addItem('All')
            for value in sorted(stats_data[column].dropna().unique()):
                if column == 'month':
                    dropdown.addItem(calendar.month_name[int(value)])
                else:
                    dropdown.addItem(str(value))
            dropdown.activated.connect(self.update_filters)
            self.dropdowns[column] = dropdown

        self.reset_button = QPushButton('Reset shared filters', self.main_widget)
        self.reset_button.clicked.connect(self.reset_filters)

        layout = QGridLayout(self.main_widget)
        for i, (column, label) in enumerate(SHARED_FILTERS.items()):
            layout.addWidget(QLabel(label),           0, 2 * i,     1, 1)
            layout.addWidget(self.dropdowns[column],  0, 2 * i + 1, 1, 1)
        layout.addWidget(self.reset_button,           0, 8,         1, 1)
        layout.addWidget(self.tabs,                   1, 0,         1, 9)

    def update_filters(self, index):
        # each tab keeps its own controls, the shared row just sets them all at once
        for column, dropdown in self.dropdowns.items():
            text = dropdown.currentText()
            for tab in [self.map_tab, self.stats_tab]:
                combo = tab.filters[column]
                combo.setCurrentIndex(max(combo.findText(text), 0))

        weather = self.dropdowns['weather_condition'].currentText()
        year = self.dropdowns['year'].currentText()
        combo = self.temporal_tab.combo_weather
        combo.setCurrentIndex(max(combo.findText(weather), 0))
        combo = self.temporal_tab.combo_year
        combo.setCurrentIndex(max(combo.findText(year), 0))

    def reset_filters(self):
        for dropdown in self.dropdowns.values():
            dropdown.setCurrentIndex(0)
        self.update_filters(0)


if __name__ == "__main__":
    parser = ap.ArgumentParser(description='Chicago traffic crash visualization app')
    parser.add_argument('-d', '--data', type=str, default='cleaned_crashes/crashes_cleaned.csv',
                        help='Cleaned crash CSV from preprocessing.py')
    parser.add_argument('-b', '--boundary', type=str, default='chicago_communities.geojson',
                        help='Chicago community area GeoJSON')
    args = parser.parse_args()
    if not Path(args.data).exists():
        sys.exit(f'{args.data} not found. Run preprocessing.py on the raw crash CSV first.')

    # Check whether there is already a running QApplication (e.g., if running
    # from an IDE).
    qapp = QtWidgets.QApplication.instance()
    if not qapp:
        qapp = QtWidgets.QApplication(sys.argv)

    app = ApplicationWindow(args.data, args.boundary)
    app.showMaximized()
    app.activateWindow()
    app.raise_()
    qapp.exec()
