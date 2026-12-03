"""
Small pie chart for slides: share of estimated measurements by water category, to overlay on the
static Figure 1 slide (Annette 2026-12-02). Same selection as anim_fig1_measurements.py (copied from
notebook 01, cell 3), so the percentages add up to the Figure 1 total.
Output: manuscript/presentation/fig1_pie.png (transparent background) + fig1_pie_shares.csv
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import anim_common as C
from anim_common import ROOT, OUT
from water_palette import CATEGORY_ORDER, get_color_for
from paper_filters import data_page_mask
import fig_style as S

# ---------------------------------------------------------------- data (same as anim_fig1_measurements.py)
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
cat = cat[(dec < 1980) & (cat['ca_group'] != 'outside_ca')]
tot = cat.groupby('water_type')['n_measurements'].sum()
tot = tot.reindex([c for c in CATEGORY_ORDER if c in tot.index])
TOTAL = tot.sum()
print(f'total {TOTAL:,.0f} measurements (Figure 1: {TOTAL / 1e6:.1f} million)')
pct = 100 * tot / TOTAL
out = pd.DataFrame({'water_type': tot.index, 'measurements': tot.values, 'percent': pct.round(2).values})
out.to_csv(OUT / 'fig1_pie_shares.csv', index=False)
print(out.to_string(index=False))

# ---------------------------------------------------------------- pie
C.apply()
fig, ax = plt.subplots(figsize=(4.5, 4.5), dpi=200)
wedges, _ = ax.pie(tot.values, colors=[get_color_for(w) for w in tot.index], startangle=90, counterclock=False,
                   wedgeprops=dict(edgecolor='white', linewidth=1.2))
# percent labels: inside the big slice, outside (with a short leader) for the small ones >= 1%
for w, wt, p in zip(wedges, tot.index, pct.values):
    ang = np.radians((w.theta1 + w.theta2) / 2)
    if p >= 10:
        ax.text(0.55 * np.cos(ang), 0.55 * np.sin(ang), f'{p:.0f}%', ha='center', va='center',
                fontsize=22, fontweight='bold', color='white')
    elif p >= 1:
        ax.annotate(f'{p:.0f}%', (np.cos(ang), np.sin(ang)), xytext=(1.3 * np.cos(ang), 1.3 * np.sin(ang)),
                    ha='center', va='center', fontsize=15, arrowprops=dict(arrowstyle='-', lw=1, color='0.3'))
ax.set_aspect('equal')
fig.savefig(OUT / 'fig1_pie.png', transparent=True, bbox_inches='tight', pad_inches=0.05)
print(f'saved {OUT / "fig1_pie.png"}')


# ---------------------------------------------------------------- static Figure 1 slide with the pie inset
# (Annette 2026-12-02: same layout as the last frame of fig1_measurements_by_decade.gif, pie on the left)
import matplotlib.ticker as mticker  # noqa: E402

cat['bin'] = np.where(dec.loc[cat.index] < 1850, 'Before\n1850', dec.loc[cat.index].astype(str) + 's')
BIN_ORDER = ['Before\n1850'] + [f'{d}s' for d in range(1850, 1980, 10)]
pv = cat.pivot_table(index='bin', columns='water_type', values='n_measurements', aggfunc='sum', fill_value=0)
pv = pv.reindex([b for b in BIN_ORDER if b in pv.index]).reindex(columns=list(tot.index)).fillna(0)
assert pv.values.sum() == TOTAL
fig = C.new_figure()
ax = fig.add_axes([0.09, 0.14, 0.62, 0.74])
x = np.arange(len(pv))
totals = pv.sum(axis=1).values
bottom = np.zeros(len(x))
for wt in pv.columns:
    ax.bar(x, pv[wt].values, 0.8, bottom=bottom, color=get_color_for(wt), label=S.label(wt), linewidth=0)
    bottom += pv[wt].values
ax.set_xlim(-0.6, len(x) - 0.4)
ax.set_ylim(0, totals.max() * 1.08)
ax.set_xticks(x)
ax.set_xticklabels(list(pv.index), fontsize=13)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'{v / 1e6:g}'))
ax.set_ylabel('Estimated measurements (millions)')
ax.set_xlabel('Decade (start of record)')
ax.spines[['top', 'right']].set_visible(False)
ax.grid(axis='y', alpha=0.3)
ax.legend(title='Water category', bbox_to_anchor=(1.02, 1), loc='upper left', labelspacing=0.8,
          handlelength=1.6, handleheight=1.0)
# no slide title (Annette 2026-12-02)
ax.text(0.03, 0.95, f'Total: {TOTAL / 1e6:.1f} million estimated measurements', transform=ax.transAxes,
        va='top', fontsize=C.TITLE)
pad = 0.012 * totals.max()
for i, b in enumerate(pv.index):
    if b in ['Before\n1850', '1850s', '1860s', '1870s', '1880s']:
        ax.text(x[i], totals[i] + pad, f'{S.num(totals[i])}  {S.label(pv.loc[b].idxmax())}', ha='left',
                va='bottom', fontsize=12, rotation=45, rotation_mode='anchor')
# pie inset: upper left of the plot, under the total line, above the small-decade labels
axp = fig.add_axes([0.17, 0.37, 0.22, 0.34])
wedges, _ = axp.pie(tot.values, colors=[get_color_for(w) for w in tot.index], startangle=90, counterclock=False,
                    wedgeprops=dict(edgecolor='white', linewidth=1.2))
for w, p in zip(wedges, pct.values):
    ang = np.radians((w.theta1 + w.theta2) / 2)
    if p >= 10:
        axp.text(0.5 * np.cos(ang), 0.5 * np.sin(ang), f'{p:.0f}%', ha='center', va='center',
                 fontsize=18, fontweight='bold', color='white')
    elif p >= 1:
        axp.annotate(f'{p:.0f}%', (np.cos(ang), np.sin(ang)), xytext=(1.35 * np.cos(ang), 1.3 * np.sin(ang)),
                     ha='center', va='center', fontsize=14, arrowprops=dict(arrowstyle='-', lw=1, color='0.3'))
axp.set_aspect('equal')
fig.savefig(OUT / 'fig1_with_pie.png', dpi=C.DPI)
print(f'saved {OUT / "fig1_with_pie.png"}')
