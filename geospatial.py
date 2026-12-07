"""Chicago crash explorer: standalone window or embeddable PyQt6 widget."""
import argparse
import calendar
from pathlib import Path
from shapely.geometry import Point
from matplotlib.patches import Patch
from urllib.request import urlretrieve

import geopandas as gpd
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QApplication, QWidget, QVBoxLayout, QHBoxLayout,
                             QComboBox, QLabel, QSlider, QPushButton)

# Official Chicago community area boundaries (Socrata GeoJSON export).
BOUNDARY_URL = 'https://data.cityofchicago.org/resource/igwz-8jzy.geojson?$limit=100'
CRS = 'EPSG:26916'
COLORS = {'Non-injury': '#4477aa', 'Injury': '#ee9933',
          'Fatal': '#cc3311', 'Unknown': '#888888'}
COLUMNS = ['latitude', 'longitude', 'has_location', 'severity', 'year',
           'month', 'weather_condition', 'street_name', 'crash_date']


def load_data(path):
    # Read only the columns needed by this component to reduce memory use.
    data = pd.read_csv(path, usecols=COLUMNS)
    valid = data.has_location.astype(str).str.lower().isin(['true', '1'])
    data = data.loc[valid].dropna(subset=['latitude', 'longitude']).copy()
    return gpd.GeoDataFrame(data, geometry=gpd.points_from_xy(
        data.longitude, data.latitude), crs='EPSG:4326').to_crs(CRS)


def load_boundary(path):
    # Cache the boundary locally so subsequent launches work offline.
    path = Path(path)
    if not path.exists():
        urlretrieve(BOUNDARY_URL, path)
    areas = gpd.read_file(path).to_crs(CRS)
    areas.columns = areas.columns.str.lower()
    if 'community' not in areas or len(areas) != 77:
        raise ValueError('Expected 77 Chicago community areas and a community field.')
    areas['community'] = areas.community.str.title()
    return areas[['community', 'geometry']].dissolve(by='community').reset_index()


class CrashMap(QWidget):
    def __init__(self, data, boundary=None):
        super().__init__()
        self.setWindowTitle('Chicago Traffic Crash Explorer')
        self.data = data.copy()
        self.boundary = boundary.to_crs(data.crs) if boundary is not None else None
        # Assign each crash to a community once, not on every filter change.
        self.data['community'] = 'Outside / unmatched'
        if self.boundary is not None:
            joined = gpd.sjoin(data[['geometry']], self.boundary[['community', 'geometry']],
                               how='left', predicate='within')
            names = joined[~joined.index.duplicated()].community
            self.data['community'] = names.reindex(data.index).fillna('Outside / unmatched')
        self.data['x'] = self.data.geometry.x
        self.data['y'] = self.data.geometry.y
        self.bounds = self.data.total_bounds
        self.figure = Figure(figsize=(9, 7), layout='constrained')
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.filters = {}
        layout = QVBoxLayout(self)
        heading = QLabel('Chicago Traffic Crash Explorer')
        heading.setStyleSheet('font-size: 22px; font-weight: bold;')
        layout.addWidget(heading)
        controls = QHBoxLayout()
        for column, label in [('year', 'Year'), ('month', 'Month'),
                              ('weather_condition', 'Weather'), ('severity', 'Severity')]:
            controls.addWidget(QLabel(label))
            controls.addWidget(self.make_filter(column))
        layout.addLayout(controls)
        body = QHBoxLayout()
        panel = QVBoxLayout()
        panel.addWidget(QLabel('MAP MODE'))
        self.mode = QComboBox()
        self.mode.addItems(['Density', 'Severity points'])
        if self.boundary is not None:
            self.mode.addItems(['Community crash count', 'Community severity proportion'])
        panel.addWidget(self.mode)
        panel.addWidget(QLabel('Community area'))
        panel.addWidget(self.make_filter('community'))
        self.filters['community'].setEnabled(self.boundary is not None)
        self.resolution_label = QLabel('Density resolution: 85')
        panel.addWidget(self.resolution_label)
        self.resolution = QSlider(Qt.Orientation.Horizontal)
        self.resolution.setRange(25, 150)
        self.resolution.setValue(85)
        self.resolution.setTracking(False)
        panel.addWidget(self.resolution)
        reset = QPushButton('Reset filters')
        panel.addWidget(reset)
        panel.addWidget(QLabel('CRASH OVERVIEW'))
        self.stats = QLabel()
        self.stats.setWordWrap(True)
        panel.addWidget(self.stats)
        panel.addStretch()
        self.details = QLabel('Select a point or community on the map for details.')
        self.details.setWordWrap(True)
        panel.addWidget(self.details)
        sidebar = QWidget()
        sidebar.setLayout(panel)
        sidebar.setFixedWidth(245)
        body.addWidget(sidebar)
        chart = QVBoxLayout()
        chart.addWidget(NavigationToolbar2QT(self.canvas, self))
        chart.addWidget(self.canvas)
        body.addLayout(chart, 1)
        layout.addLayout(body, 1)
        self.status = QLabel()
        layout.addWidget(self.status)
        for combo in self.filters.values():
            combo.currentIndexChanged.connect(self.draw_map)
        self.mode.currentIndexChanged.connect(self.draw_map)
        self.resolution.valueChanged.connect(self.draw_map)
        reset.clicked.connect(self.reset_filters)
        self.canvas.mpl_connect('pick_event', self.on_pick)
        self.canvas.mpl_connect('motion_notify_event', self.on_hover)
        self.canvas.mpl_connect('button_press_event', self.on_map_click)
        self.draw_map()

    def make_filter(self, column):
        combo = QComboBox()
        combo.addItem('All', None)
        for value in sorted(self.data[column].dropna().unique()):
            label = calendar.month_name[int(value)] if column == 'month' else str(value)
            combo.addItem(label, value)
        self.filters[column] = combo
        return combo

    def reset_filters(self):
        # Block signals to avoid redrawing once for every reset control.
        for combo in self.filters.values():
            combo.blockSignals(True)
            combo.setCurrentIndex(0)
            combo.blockSignals(False)

        # Restore the default map mode without triggering an extra redraw.
        previous = self.mode.blockSignals(True)
        self.mode.setCurrentText("Density")
        self.mode.blockSignals(previous)

        # Restore the default density resolution without an extra redraw.
        previous = self.resolution.blockSignals(True)
        self.resolution.setValue(85)
        self.resolution.blockSignals(previous)

        self.draw_map()

    def draw_map(self, *_):
        mode = self.mode.currentText()
        proportion = mode == 'Community severity proportion'
        # A severity proportion must use all known severity categories.
        self.filters['severity'].setEnabled(not proportion)
        subset = self.data
        for column, combo in self.filters.items():
            value = combo.currentData()
            if value is not None and not (proportion and column == 'severity'):
                subset = subset[subset[column] == value]
        self.subset = subset
        # Cache community statistics once per filter change for responsive hover.
        self.community_stats = subset.groupby(['community', 'severity']).size().unstack(fill_value=0)
        self.point_artists = []
        self.hex_artist = None
        self.figure.clear()
        self.ax = ax = self.figure.add_subplot(111)
        ax.set_facecolor('#e9eff3')
        self.figure.set_facecolor('#e9eff3')
        self.details.setText('Select a point or community on the map for details.')
        self.resolution.setEnabled(mode == 'Density')
        self.resolution_label.setText(f'Density resolution: {self.resolution.value()}')
        if self.boundary is not None:
            self.boundary.plot(ax=ax, color='#f8f8f4', edgecolor='#a4adb3', linewidth=.5)
        if subset.empty:
            ax.text(.5, .5, 'No matching crashes', transform=ax.transAxes, ha='center')
        elif mode == 'Density':
            # Use every matching crash; fixed extent keeps bins comparable.
            x0, y0, x1, y1 = self.bounds
            bins = ax.hexbin(subset.x, subset.y, gridsize=self.resolution.value(),
                             extent=(x0, x1, y0, y1), mincnt=1, bins='log', cmap='viridis')
            self.hex_artist = bins
            self.figure.colorbar(bins, ax=ax, shrink=.8, label='Crashes per hexagon (log scale)')
        elif mode == 'Severity points':
            # Cap markers for responsiveness, but preserve all rare fatal crashes.
            for severity, color in COLORS.items():
                group = subset[subset.severity == severity]
                if len(group) > 20000:
                    group = group.sample(20000, random_state=42)
                if not group.empty:
                    artist = ax.scatter(group.x, group.y, s=45 if len(subset) < 100 else (14 if severity == 'Fatal' else 5),
                                        c=color, alpha=.65, label=severity, picker=5)
                    artist.crash_rows = group.reset_index(drop=True)
                    self.point_artists.append(artist)
            ax.legend(title='Severity', loc='upper left')
        else:
            # Aggregate by community; unknown severity is excluded from the denominator.
            counts = subset.groupby('community').size()
            areas = self.boundary.copy()
            areas['count'] = areas.community.map(counts).fillna(0)
            if proportion:
                known = subset[subset.severity.isin(['Non-injury', 'Injury', 'Fatal'])]
                serious = known[known.severity.isin(['Injury', 'Fatal'])]
                denominator = areas.community.map(known.groupby('community').size())
                numerator = areas.community.map(serious.groupby('community').size()).fillna(0)
                areas['value'] = 100 * numerator / denominator
                # Keep small samples visible but hatch them to flag uncertainty.
                areas['small'] = denominator.fillna(0).between(1, 9)
                label = 'Injury or fatal crashes (% of known severity)'
            else:
                areas['value'] = areas['count']
                label = 'Reported crashes'
            areas.plot(ax=ax, column='value', cmap='YlOrRd', legend=True,
                       edgecolor='#888888', linewidth=.5, missing_kwds={'color': '#cccccc'},
                       legend_kwds={'label': label, 'shrink': .8},
                       **({'vmin': 0, 'vmax': 100} if proportion else {'vmin': 0}))
            if proportion:
                small = areas[areas['small']]
                if not small.empty:
                    small.plot(ax=ax, facecolor='none', edgecolor='#555555', hatch='///', linewidth=.4)
                ax.legend(handles=[Patch(facecolor='#cccccc', label='No known severity'),
                                   Patch(facecolor='white', hatch='///', label='Fewer than 10 known crashes')],
                          loc='lower left', fontsize=8)
        if self.boundary is not None:
            self.boundary.boundary.plot(ax=ax, color='#687780', linewidth=.4, alpha=.65)
        # Zoom to the selected community while retaining citywide context otherwise.
        x0, y0, x1, y1 = self.bounds
        selected = self.filters['community'].currentData()
        if self.boundary is not None:
            if selected and selected != 'Outside / unmatched':
                area = self.boundary[self.boundary.community == selected]
                if not area.empty:
                    area.boundary.plot(ax=ax, color='#174ea6', linewidth=2.2, zorder=5)
                    x0, y0, x1, y1 = area.total_bounds
            else:
                x0, y0, x1, y1 = self.boundary.total_bounds
                ax.text(.91, .72, 'Lake Michigan', transform=ax.transAxes,
                        rotation=65, color='#527f9b', fontsize=10, ha='center')
        ax.set_xlim(x0-600, x1+600)
        ax.set_ylim(y0-600, y1+600)
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_anchor('C')
        year = self.filters['year'].currentData()
        period = str(year) if year else '2018–2026'
        ax.set_title(f'{mode} | {selected or "Chicago"} | {period}', fontsize=13)
        self.hover = ax.annotate('', xy=(0, 0), xytext=(12, 12),
                                 textcoords='offset points', fontsize=9, zorder=20,
                                 bbox=dict(boxstyle='round', fc='white', ec='#64748b', alpha=.96))
        self.hover.set_visible(False)
        counts = subset.severity.value_counts()
        noun = 'crash' if len(subset) == 1 else 'crashes'
        lines = [f'<h2>{len(subset):,}</h2>Matching {noun}<br><br>']
        for severity in COLORS:
            count = counts.get(severity, 0)
            pct = 100 * count / len(subset) if len(subset) else 0
            lines.append(f'<span style="color:{COLORS[severity]}">●</span> {severity}: {count:,} ({pct:.1f}%)'
                         f'<table width="200" cellspacing="0"><tr><td width="{max(1, round(pct*2))}" bgcolor="{COLORS[severity]}">&nbsp;</td>'
                         f'<td bgcolor="#555555">&nbsp;</td></tr></table><br>')
        self.stats.setText(''.join(lines))
        note = '2026 is incomplete | Counts are not exposure-adjusted risk'
        if mode == 'Severity points':
            note += ' | Up to 20,000 markers per severity'
        if proportion:
            note += ' | Severity filter ignored for proportion'
        if self.boundary is not None:
            note += f" | Unmatched: {(subset.community == 'Outside / unmatched').sum():,}"
        self.status.setText(note)
        self.canvas.draw_idle()

    def community_details(self, name):
        # Use cached counts rather than scanning a million rows on mouse movement.
        counts = self.community_stats.loc[name] if name in self.community_stats.index else {}
        known = sum(counts.get(k, 0) for k in ('Non-injury', 'Injury', 'Fatal'))
        total = sum(counts.values()) if isinstance(counts, dict) else counts.sum()
        injured = counts.get('Injury', 0) + counts.get('Fatal', 0)
        rate = f'{100 * injured / known:.1f}%' if known else 'N/A'
        warning = '\nSmall sample: interpret cautiously' if 0 < known < 10 else ''
        return f'{name}\nCrashes: {total:,}\nKnown severity: {known:,}\nInjury or fatal: {rate}{warning}'

    def on_hover(self, event):
        # Hover over a point, hexagon, or community to reveal its details.
        message = None
        if event.inaxes == self.ax and event.xdata is not None:
            for artist in self.point_artists:
                hit, info = artist.contains(event)
                if hit and len(info['ind']):
                    row = artist.crash_rows.iloc[info['ind'][0]]
                    message = f'{row.street_name}\n{row.crash_date}\n{row.severity} | {row.community}'
                    break
            if message is None and self.hex_artist is not None:
                hit, info = self.hex_artist.contains(event)
                if hit and len(info['ind']):
                    count = self.hex_artist.get_array()[info['ind'][0]]
                    message = f'Crashes in hexagon: {int(count):,}'
            if message is None and self.boundary is not None:
                hit = self.boundary[self.boundary.geometry.covers(Point(event.xdata, event.ydata))]
                if not hit.empty:
                    message = self.community_details(hit.iloc[0].community)
            if message:
                self.hover.xy = (event.xdata, event.ydata)
                self.hover.set_text(message)
        if message or self.hover.get_visible():
            self.hover.set_visible(bool(message))
            self.canvas.draw_idle()

    def on_pick(self, event):
        rows = getattr(event.artist, 'crash_rows', None)
        if rows is not None and len(event.ind):
            row = rows.iloc[event.ind[0]]
            self.details.setText(f'{row.crash_date}\n{row.street_name}\n{row.severity}\n'
                                 f'{row.weather_condition}\n{row.community}')

    def on_map_click(self, event):
        # Community details use the current filtered records, not the full dataset.
        if self.boundary is None or event.inaxes != self.ax or event.xdata is None:
            return
        if not self.mode.currentText().startswith('Community'):
            return
        hit = self.boundary[self.boundary.geometry.covers(Point(event.xdata, event.ydata))]
        if not hit.empty:
            name = hit.iloc[0].community
            self.details.setText(self.community_details(name))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('data', nargs='?', default='cleaned_crashes/crashes_cleaned.csv')
    parser.add_argument('--boundary', default='chicago_communities.geojson')
    args = parser.parse_args()
    app = QApplication([])
    try:
        boundary = load_boundary(args.boundary)
    except Exception as exc:
        print(f'Boundary unavailable: {exc}. Running without community modes.')
        boundary = None
    window = CrashMap(load_data(args.data), boundary)
    window.resize(1250, 850)
    window.show()
    app.exec()
