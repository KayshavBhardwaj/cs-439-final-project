"""Statistical crash explorer: standalone or embedded in the team application."""
import argparse
import calendar
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
from PyQt6.QtWidgets import (QApplication, QWidget, QVBoxLayout, QHBoxLayout,
                             QComboBox, QLabel, QPushButton, QProgressBar)

COLORS = {'Non-injury': '#4477aa', 'Injury': '#ee9933',
          'Fatal': '#cc3311', 'Unknown': '#888888'}
SEVERITIES = list(COLORS)
ATTRIBUTES = {'Weather': 'weather_condition', 'Lighting': 'lighting_condition',
              'Road surface': 'roadway_surface_cond', 'Speed limit': 'posted_speed_limit'}
NUMERIC = {'Posted speed limit (mph)': 'posted_speed_limit',
           'Number of units': 'num_units', 'Total injuries': 'injuries_total'}
COLUMNS = ['year', 'month', 'severity', *ATTRIBUTES.values(), 'num_units', 'injuries_total']


def load_data(path):
    # Unlike the map, statistical analysis includes crashes without coordinates.
    data = pd.read_csv(path, usecols=COLUMNS)
    for column in list(ATTRIBUTES.values())[:3]:
        data[column] = data[column].fillna('UNKNOWN').astype('category')
    data['severity'] = data['severity'].where(data['severity'].isin(SEVERITIES), 'Unknown')
    for column in NUMERIC.values():
        data[column] = pd.to_numeric(data[column], errors='coerce')
    # Zero speed limits may be placeholders; exclude them only from speed analyses.
    data.loc[data.posted_speed_limit <= 0, 'posted_speed_limit'] = np.nan
    return data


def severity_table(data, column):
    """Count crashes by category and severity, preserving all severity columns."""
    table = pd.crosstab(data[column], data['severity']).reindex(columns=SEVERITIES, fill_value=0)
    if column == 'posted_speed_limit':
        return table.sort_index()
    return table.loc[table.sum(axis=1).sort_values(ascending=False).index]


class CrashStatistics(QWidget):
    def __init__(self, data):
        super().__init__()
        self.data = data
        self.setWindowTitle('Chicago Traffic Crash Statistics')
        self.figure = Figure(figsize=(10, 7), layout='constrained')
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.filters = {}
        self.targets = []
        self.annotation = None
        layout = QVBoxLayout(self)
        heading = QLabel('Chicago Traffic Crash Statistics')
        heading.setStyleSheet('font-size: 22px; font-weight: bold;')
        layout.addWidget(heading)

        # Split filters into two rows to keep the window usable on smaller screens.
        for fields in [[('year', 'Year'), ('month', 'Month'), ('severity', 'Severity')],
                       [('weather_condition', 'Weather'), ('lighting_condition', 'Lighting'),
                        ('roadway_surface_cond', 'Road surface')]]:
            row = QHBoxLayout()
            for column, label in fields:
                row.addWidget(QLabel(label))
                combo = QComboBox()
                combo.addItem('All', None)
                for value in sorted(data[column].dropna().unique()):
                    text = calendar.month_name[int(value)] if column == 'month' else str(value)
                    combo.addItem(text, value)
                self.filters[column] = combo
                row.addWidget(combo, 1)
            layout.addLayout(row)

        body = QHBoxLayout()
        panel = QVBoxLayout()
        self.mode = self.add_choice(panel, 'Chart type', ['Grouped counts', 'Stacked percentages', 'Scatterplot'])
        self.attribute = self.add_choice(panel, 'Compare severity by', list(ATTRIBUTES))
        self.x_choice = self.add_choice(panel, 'Scatterplot X', list(NUMERIC))
        self.y_choice = self.add_choice(panel, 'Scatterplot Y', ['Total injuries', 'Number of units', 'Posted speed limit (mph)'])
        self.scale = self.add_choice(panel, 'Count scale', ['Linear', 'Logarithmic'])
        reset = QPushButton('Reset all')
        reset.clicked.connect(self.reset_filters)
        panel.addWidget(reset)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        panel.addWidget(self.summary)
        # Match the severity colors used by the geospatial explorer.
        self.severity_rows = {}
        for severity in SEVERITIES:
            label = QLabel()
            bar = QProgressBar()
            bar.setRange(0, 10000)
            bar.setTextVisible(False)
            bar.setFixedHeight(10)
            bar.setStyleSheet(f'QProgressBar {{ background: #555; border: 0; }} QProgressBar::chunk {{ background: {COLORS[severity]}; }}')
            panel.addWidget(label)
            panel.addWidget(bar)
            self.severity_rows[severity] = (label, bar)
        panel.addStretch()
        self.details = QLabel('Hover over a bar or point for details.')
        self.details.setWordWrap(True)
        panel.addWidget(self.details)
        sidebar = QWidget()
        sidebar.setLayout(panel)
        sidebar.setFixedWidth(260)
        body.addWidget(sidebar)
        chart = QVBoxLayout()
        chart.addWidget(NavigationToolbar2QT(self.canvas, self))
        chart.addWidget(self.canvas, 1)
        body.addLayout(chart, 1)
        layout.addLayout(body, 1)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        for combo in [*self.filters.values(), self.mode, self.attribute, self.x_choice, self.y_choice, self.scale]:
            combo.currentIndexChanged.connect(self.redraw)
        self.canvas.mpl_connect('motion_notify_event', self.hover)
        self.redraw()

    @staticmethod
    def add_choice(layout, label, choices):
        layout.addWidget(QLabel(label))
        combo = QComboBox()
        combo.addItems(choices)
        layout.addWidget(combo)
        return combo

    def reset_filters(self):
        # Reset every control without firing a separate redraw for each change.
        controls = [*self.filters.values(), self.mode, self.attribute, self.x_choice, self.y_choice, self.scale]
        for combo in controls:
            combo.blockSignals(True)
            combo.setCurrentIndex(0)
            combo.blockSignals(False)
        self.redraw()

    def filtered_data(self, ignore_severity=False):
        mask = np.ones(len(self.data), dtype=bool)
        for column, combo in self.filters.items():
            if ignore_severity and column == 'severity':
                continue
            value = combo.currentData()
            if value is not None:
                mask &= self.data[column].eq(value).to_numpy()
        return self.data.loc[mask]

    def redraw(self, *_):
        mode = self.mode.currentText()
        percent = mode == 'Stacked percentages'
        scatter = mode == 'Scatterplot'
        self.filters['severity'].setEnabled(not percent)
        self.attribute.setEnabled(not scatter)
        self.x_choice.setEnabled(scatter)
        self.y_choice.setEnabled(scatter)
        self.scale.setEnabled(not scatter and not percent)
        data = self.filtered_data(ignore_severity=percent)
        counts = data.severity.value_counts()
        self.summary.setText(f'CRASH OVERVIEW\n\n{len(data):,} matching crashes')
        for severity, (label, bar) in self.severity_rows.items():
            count = counts.get(severity, 0)
            share = 100 * count / max(len(data), 1)
            label.setText(f'{severity}: {count:,} ({share:.2f}%)')
            bar.setValue(round(share * 100))
        self.figure.clear()
        self.ax = self.figure.add_subplot(111)
        self.ax.set_facecolor('#e8eef4')
        self.targets = []
        self.annotation = None
        self.details.setText('Hover over a bar or point for details.')
        notes = ['Reported crashes, not exposure-adjusted risk.']
        if (data.year == 2026).any():
            notes.append('2026 is incomplete.')
        if percent:
            notes.append('Severity filter ignored; percentages include Unknown.')
        if data.empty:
            self.ax.text(.5, .5, 'No matching crashes', ha='center', va='center', transform=self.ax.transAxes)
            self.ax.set_axis_off()
        elif scatter:
            notes.extend(self.draw_scatter(data))
        else:
            notes.extend(self.draw_bars(data, percent))
        # Show active filters in the title, excluding the ignored severity filter.
        active = [f'{column.replace("_", " ").title()}: {combo.currentText()}'
                  for column, combo in self.filters.items()
                  if combo.currentIndex() and not (percent and column == 'severity')]
        context = ' | '.join(active) or 'All crashes, 2018–2026'
        self.ax.set_title(self.ax.get_title() + '\n' + textwrap.fill(context, 95), fontsize=11)
        self.status.setText(' | '.join(notes))
        self.canvas.draw_idle()

    def draw_bars(self, data, percent):
        attribute = self.attribute.currentText()
        column = ATTRIBUTES[attribute]
        table = severity_table(data, column)
        if table.empty:
            self.ax.text(.5, .5, 'No valid values for this attribute', ha='center', transform=self.ax.transAxes)
            return []
        totals = table.sum(axis=1)
        x = np.arange(len(table))
        bottom = np.zeros(len(table))
        width = .19
        for i, severity in enumerate(SEVERITIES):
            values = table[severity].to_numpy()
            shares = 100 * values / totals.to_numpy()
            if percent:
                bars = self.ax.bar(x, shares, bottom=bottom, color=COLORS[severity], label=severity)
                bottom += shares
            else:
                bars = self.ax.bar(x + (i - 1.5) * width, values, width, color=COLORS[severity], label=severity)
            for j, bar in enumerate(bars):
                if totals.iloc[j] < 10:
                    bar.set_hatch('//')
                self.targets.append((bar, f'{table.index[j]}\n{severity}: {values[j]:,}\nCategory total: {totals.iloc[j]:,}\nShare: {shares[j]:.2f}%' + ('\nSmall sample (n < 10)' if totals.iloc[j] < 10 else '')))
        # Wrap category labels and show denominators on percentage charts.
        labels = [textwrap.fill(str(v).replace('/', '/ '), 15) for v in table.index]
        if percent:
            labels = [f'{label}\n(n={n:,})' for label, n in zip(labels, totals)]
        # Vertical labels prevent long weather names and sample sizes from overlapping.
        # Constrained layout reserves the necessary space below the chart.
        rotation = 90 if percent and len(labels) > 8 else 45 if percent else 25
        self.ax.set_xticks(x, labels, rotation=rotation,
                           ha='center' if rotation == 90 else 'right',
                           fontsize=8)
        self.ax.set_ylabel('Share of crashes' if percent else 'Reported crashes')
        self.ax.set_title(f'{attribute} vs. crash severity')
        if percent:
            self.ax.set_ylim(0, 100)
            self.ax.yaxis.set_major_formatter(PercentFormatter(100))
        elif self.scale.currentText() == 'Logarithmic':
            # Zero-count bars cannot be represented on a logarithmic axis.
            self.ax.set_yscale('log')
            self.ax.set_ylim(bottom=0.8)
            self.ax.set_ylabel('Reported crashes (log scale)')
        else:
            self.ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        self.ax.legend(loc='upper left', bbox_to_anchor=(1, 1))
        self.ax.grid(axis='y', alpha=.2)
        return [f'{len(data) - int(totals.sum()):,} missing/invalid attribute values excluded.', 'Hatching: category n < 10.']

    def draw_scatter(self, data):
        x_label, y_label = self.x_choice.currentText(), self.y_choice.currentText()
        x, y = NUMERIC[x_label], NUMERIC[y_label]
        if x == y:
            self.ax.text(.5, .5, 'Choose two different numerical attributes', ha='center', transform=self.ax.transAxes)
            return []
        valid = data.dropna(subset=[x, y])
        # Aggregate identical integer coordinates to avoid overplotting and sampling bias.
        # Each bubble represents all crashes at that coordinate for one severity.
        for severity in SEVERITIES:
            group = valid.loc[valid.severity == severity].groupby([x, y]).size().reset_index(name='count')
            if group.empty:
                continue
            artist = self.ax.scatter(group[x], group[y], s=12 + 12*np.log1p(group['count']),
                                     alpha=.55, color=COLORS[severity], label=severity, picker=5)
            self.targets.append((artist, group, severity, x, y))
        self.ax.set_xlabel(x_label)
        self.ax.set_ylabel(y_label)
        self.ax.set_title('Numerical crash attributes (bubble size = log count)')
        if self.targets:
            severity_legend = self.ax.legend(loc='upper right', title='Severity')
            self.ax.add_artist(severity_legend)
            # Use the same area transformation as the actual bubbles.
            handles = [self.ax.scatter([], [], s=12 + 12*np.log1p(n),
                                       color='#777777', alpha=.55, label=f'{n:,}')
                       for n in (1, 100, 10000)]
            self.ax.legend(handles=handles, title='Crashes per bubble', loc='upper left')
        self.ax.grid(alpha=.2)
        return [f'{len(data)-len(valid):,} missing/invalid values excluded.', 'Bubble size increases logarithmically with crash count.']

    def hover(self, event):
        # Use only the artists from the current chart; no full-data scan on hover.
        if event.inaxes != self.ax:
            self.details.setText('Hover over a bar or point for details.')
            return
        for target in reversed(self.targets):
            hit, info = target[0].contains(event)
            if not hit:
                continue
            if len(target) == 2:
                self.details.setText(target[1])
            else:
                _, group, severity, x, y = target
                if len(info['ind']):
                    row = group.iloc[info['ind'][0]]
                    # Display the same readable attribute names used on the axes.
                    x_label = self.x_choice.currentText()
                    y_label = self.y_choice.currentText()
                    self.details.setText(f'{severity}\n{x_label}: {row[x]:g}\n{y_label}: {row[y]:g}\nCrashes: {int(row["count"]):,}')
            return
        self.details.setText('Hover over a bar or point for details.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', nargs='?', default=str(Path(__file__).resolve().parent / 'cleaned_crashes' / 'crashes_cleaned.csv'))
    args = parser.parse_args()
    app = QApplication([])
    window = CrashStatistics(load_data(args.dataset))
    window.resize(1350, 850)
    window.show()
    app.exec()
