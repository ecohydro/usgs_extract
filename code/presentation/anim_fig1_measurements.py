"""
Animated Figure 1 for slides: estimated measurements by water type and decade (California).
Bars grow one decade at a time; the running total counts up. Same data and rules as the paper
figure (code/02_inventory/01_measurements_by_type.ipynb, cells 3 and 5): catalog, data pages,
California scope, 7 core water types, dated tables (incl. loose dates), decade of start year,
1980 starts left out. The selection below is copied from the notebook; the script checks its
total against the notebook's printed total. If the notebook changes, update this copy.
Output: manuscript/presentation/fig1_measurements_by_decade.gif
"""
import numpy as np
import pandas as pd
import matplotlib.ticker as mticker

import anim_common as C
from anim_common import ROOT
from water_palette import CATEGORY_ORDER, get_color_for
from paper_filters import data_page_mask
import fig_style as S

# ---------------------------------------------------------------- data (notebook cell 3)
cat = pd.read_csv(ROOT / 'data/catalog/restored_tables_catalog.csv', low_memory=False)
cat = cat[data_page_mask(cat)]
pst = pd.read_csv(ROOT / 'data/analysis/location_validation/page_states.csv').rename(columns={'id': 'doc_id'})
cat = cat.merge(pst[['doc_id', 'page_number', 'page_state_class']], on=['doc_id', 'page_number'], how='left')
pc = cat['precision_class']
has_point = pc.isin(['precise', 'approximate'])
cat['ca_group'] = np.select(
    [has_point & (cat['state'] == 'California'), has_point, pc.eq('basin'),
     cat['page_state_class'].eq('out_of_state')],
    ['ca_located', 'outside_ca', 'ca_located', 'outside_ca'], default='ca_unlocated')
cat = cat[cat['water_type'].isin(CATEGORY_ORDER) & cat['year_start'].notna()].copy()
dec = (cat['year_start'] // 10 * 10).astype(int)
cat['bin'] = np.where(dec < 1850, 'Before\n1850', dec.astype(str) + 's')
cat = cat[~cat['bin'].eq('1980s') & (cat['ca_group'] != 'outside_ca')]
BIN_ORDER = ['Before\n1850'] + [f'{d}s' for d in range(1850, 1980, 10)]
pv = cat.pivot_table(index='bin', columns='water_type', values='n_measurements', aggfunc='sum', fill_value=0)
pv = pv.reindex([b for b in BIN_ORDER if b in pv.index]).reindex(
    columns=[c for c in CATEGORY_ORDER if c in pv.columns]).fillna(0)
TOTAL = pv.values.sum()
print(f'total {TOTAL:,.0f} measurements (paper figure: "Total: {TOTAL / 1e6:.1f} million")')

# ---------------------------------------------------------------- animation
C.apply()
fig = C.new_figure()
ax = fig.add_axes([0.09, 0.14, 0.62, 0.74])
labels = list(pv.index)
x = np.arange(len(labels), dtype=float)
totals = pv.sum(axis=1).values
ymax = totals.max() * 1.08
SMALL_BINS = ['Before\n1850', '1850s', '1860s', '1870s', '1880s']

# bar artists for every (decade, water type), heights set per frame
bars = {}
for wt in pv.columns:
    bars[wt] = ax.bar(x, np.zeros(len(x)), 0.8, color=get_color_for(wt), label=S.label(wt), linewidth=0)
ax.set_xlim(-0.6, len(x) - 0.4)
ax.set_ylim(0, ymax)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=13)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'{v / 1e6:g}'))
ax.set_ylabel('Estimated measurements (millions)')
ax.set_xlabel('Decade (start of record)')
ax.spines[['top', 'right']].set_visible(False)
ax.grid(axis='y', alpha=0.3)
ax.legend(title='Water category', bbox_to_anchor=(1.02, 1), loc='upper left', labelspacing=0.8,
          handlelength=1.6, handleheight=1.0)
fig.text(0.09, 0.93, 'Restored California records, by decade', fontsize=C.TITLE, fontweight='bold')
counter = ax.text(0.03, 0.95, '', transform=ax.transAxes, va='top', fontsize=C.TITLE)
small_txt = []


def set_heights(n_full, frac):
    """Decades [0, n_full) at full height, decade n_full at `frac` of its height."""
    bottom = np.zeros(len(x))
    for wt in pv.columns:
        v = pv[wt].values.copy()
        scale = np.zeros(len(x))
        scale[:n_full] = 1
        if n_full < len(x):
            scale[n_full] = frac
        for rect, h, b in zip(bars[wt], v * scale, bottom):
            rect.set_height(h)
            rect.set_y(b)
        bottom += v * scale
    shown = totals[:n_full].sum() + (totals[n_full] * frac if n_full < len(x) else 0)
    counter.set_text(f'{shown / 1e6:.1f} million measurements')


gif = C.GifWriter(fig)
set_heights(0, 0)
gif.add(800)
pad = 0.012 * totals.max()
for i, b in enumerate(labels):
    for frac in (0.25, 0.5, 0.75, 1.0):
        set_heights(i, frac)
        gif.add(60)
    set_heights(i + 1, 0)
    if b in SMALL_BINS:
        top = pv.loc[b].idxmax()
        small_txt.append(ax.text(x[i], totals[i] + pad, f'{S.num(totals[i])}  {S.label(top)}', ha='left',
                                 va='bottom', fontsize=12, rotation=45, rotation_mode='anchor'))
    gif.add(450 if b in SMALL_BINS else 300)
counter.set_text(f'Total: {TOTAL / 1e6:.1f} million estimated measurements')
gif.add(5000)
gif.save('fig1_measurements_by_decade')
