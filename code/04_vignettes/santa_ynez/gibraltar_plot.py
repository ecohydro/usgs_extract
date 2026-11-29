"""
Gibraltar Dam annual-mean discharge panel (import; do not copy). Draws from the files written by
gibraltar_annual.py: data/analysis/santa_ynez/gibraltar_annual.csv (plotted series) and
gibraltar_restored_monthly.csv (restored yearly values, for the overlap markers).
"""
from pathlib import Path

import sys

import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / '02_inventory'))
import fig_style as S  # noqa: E402

OUT = Path(__file__).resolve().parents[3] / 'data/analysis/santa_ynez'
GIBRALTAR_DAM, JUNCAL_DAM = 1920, 1930
# Figure 3 scheme (Annette 2026-11-19): NWIS grey, restored-only blue, restored values also in NWIS gold
NW, RS, BOTH = S.NWIS_DARK, S.RESTORED, S.BOTH
FLOOR = 0.001                      # zero-flow years are drawn on the bottom axis (log scale)


def _runs(s):
    """Split a year-sorted frame into runs of consecutive water years (no line across gaps)."""
    s = s.sort_values('wy')
    return [g for _, g in s.groupby((s.wy.diff() != 1).cumsum())]


def _draw(ax, s, color, ms, lw, open_marker=False, marker='o'):
    pos, zero = s[s.mean_cfs > 0], s[s.mean_cfs <= 0]
    if open_marker:
        ax.plot(pos.wy, pos.mean_cfs, marker, mfc='white', mec=color, ms=ms, mew=S.LW_MIN)
    else:
        for g in _runs(pos):
            ax.plot(g.wy, g.mean_cfs, '-' + marker, color=color, ms=ms, lw=lw)
    ax.plot(zero.wy, [FLOOR] * len(zero), 'v', color=color, ms=ms + 0.5, clip_on=False)


def plot_gibraltar(ax, legend_kw=None):
    series = pd.read_csv(OUT / 'gibraltar_annual.csv')
    rest = pd.read_csv(OUT / 'gibraltar_restored_monthly.csv')
    for src in ['NWIS 11122000 (above dam)', 'NWIS 11123000 (below dam)']:
        s = series[series.src == src]
        # NWIS as squares, restored as circles, so the series differ without colour (Annette 2026-11-28)
        _draw(ax, s[s.complete.astype(bool)], NW, 2.5, S.LW_MIN, marker='s')
        _draw(ax, s[~s.complete.astype(bool)], NW, 2.5, S.LW_MIN, open_marker=True, marker='s')
    _draw(ax, series[series.src == 'Restored'], RS, 3, 1.1)
    ov = rest[(rest.water_year <= 1918) | (rest.water_year >= 1934)].dropna(subset=['annual_cfs'])
    ax.plot(ov.water_year, ov.annual_cfs.clip(lower=FLOOR), 'x', color=BOTH, ms=3.5, mew=1.0)
    # both dams: same colour and line style; labels raised above the data (Annette 2026-11-28)
    DAM_C, DAM_LS, LAB_Y = '0.35', '--', 9000
    ax.axvline(GIBRALTAR_DAM - 0.5, color=DAM_C, lw=S.LW_MIN, ls=DAM_LS)
    # label left of the line (2026-11-19: at 7 pt it ran into the Juncal Dam label)
    ax.text(GIBRALTAR_DAM - 0.9, LAB_Y, 'Gibraltar Dam\ncompleted 1920', fontsize=S.SMALL, va='top', ha='right', color=DAM_C)
    ax.axvline(JUNCAL_DAM + 0.5, color=DAM_C, lw=S.LW_MIN, ls=DAM_LS)
    ax.text(JUNCAL_DAM + 0.9, LAB_Y, 'Juncal Dam\n(upstream) 1930', fontsize=S.SMALL, va='top', ha='left', color=DAM_C)
    ax.set_yscale('log')
    ax.set_ylim(FLOOR, 10000)
    ax.set_xlim(1902, 1980)
    ax.set_xlabel('Water year')
    ax.set_ylabel('Annual mean discharge (cfs)')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=0.25, which='major')
    h = [Line2D([], [], color=NW, marker='s', ms=2.5, lw=S.LW_MIN, label='NWIS daily values, annual mean'),
         Line2D([], [], color=NW, marker='s', ms=2.5, lw=0, mfc='white', label='NWIS, incomplete water year'),
         Line2D([], [], color=RS, marker='o', ms=3, lw=1.1, label='Restored, not in NWIS (1921-1933)'),
         Line2D([], [], color=BOTH, marker='x', ms=3.5, mew=1.0, lw=0, label='Restored, also in NWIS'),
         Line2D([], [], color='0.4', marker='v', ms=3, lw=0, label='Zero flow for the year')]
    ax.legend(handles=h, **(legend_kw or dict(fontsize=S.SMALL, frameon=False, loc='upper center',
                                              bbox_to_anchor=(0.5, -0.2), ncol=3)))
    return series[series.src == 'Restored']
