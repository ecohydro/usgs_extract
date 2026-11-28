"""
DRAFT (2026-11-28): Figure 5 panel d redone with the Putah-area wells measured in BOTH periods only
(1931-1942 network and 1948-1951 network), so the change between periods is not a change of wells.

Same method as fig5_solano.py panel d: static readings only (no footnote, value not truncated), one annual
mean per well, then per year the median and 25-75th percentile across the shared wells measured that year
(years with < 10 shared wells not summarised). Depths as printed (no +1.7 ft shift). NWIS: 8/1E-15B1 annual
mean (squares) and NWIS wells per year inside the hull of ALL Putah wells + 2 km (as panel d).

Output: manuscript/figures/fig5d_shared_wells.png/.pdf (draft for comparison),
        data/analysis/gw_example/fig5d_shared_wells_by_year.csv
"""
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / 'santa_ynez'))
from fetch_nwis_gw_levels import fetch  # noqa: E402
sys.path.insert(0, str(ROOT / 'code/02_inventory'))
import fig_style as S  # noqa: E402

A = ROOT / 'data/analysis'
G = A / 'gw_example'
RESTORED, NWIS_C = S.RESTORED, S.NWIS_DARK
S.apply()

w = pd.read_csv(G / 'solano_wsp1464_wells_located.csv')
rd = pd.read_csv(G / 'solano_wsp1464_readings.csv', parse_dates=['date'])
rd['static'] = rd.footnote.isna() & rd.depth_ft.notna() & rd.note.isna()
put = w[w.area == 'Putah area']
pn = rd[rd.well.isin(put.well) & rd.static & rd.year.between(1931, 1951)]
ann = pn.groupby(['well', 'year']).depth_ft.mean().reset_index()

early, late = set(ann[ann.year <= 1942].well), set(ann[ann.year >= 1948].well)
shared = early & late
print(f'wells 1931-42: {len(early)}, 1948-51: {len(late)}, in both: {len(shared)}')
sa = ann[ann.well.isin(shared)]
yr = sa.groupby('year').depth_ft.agg(med='median', q1=lambda x: x.quantile(.25), q3=lambda x: x.quantile(.75),
                                     n='size').reindex(range(1931, 1952))
yr.to_csv(G / 'fig5d_shared_wells_by_year.csv')
print(yr.round(1).to_string())
per = sa.assign(p=np.where(sa.year <= 1942, '1931-42', np.where(sa.year >= 1948, '1948-51', 'other')))
pw = per[per.p != 'other'].groupby(['well', 'p']).depth_ft.mean().unstack()
print('per-well mean depth, 1948-51 minus 1931-42: median %.1f ft (IQR %.1f to %.1f); deeper in %d of %d wells'
      % (pw.diff(axis=1).iloc[:, 1].median(), *pw.diff(axis=1).iloc[:, 1].quantile([.25, .75]),
         (pw.diff(axis=1).iloc[:, 1] > 0).sum(), len(pw)))

# NWIS as in panel d
nw = fetch('383248121505501')
nw['date'] = pd.to_datetime(nw.time.str[:10])
nw = nw[nw.qualifier.astype(str).str.contains('Static')]
nw15 = nw[nw.date.dt.year.between(1931, 1951)].groupby(nw.date.dt.year).value.mean()
n = pd.read_csv(A / 'nwis_sites/ca_groundwater_sites.csv', low_memory=False, dtype={'site_no': str})
n = n.drop_duplicates('site_no')
hull = gpd.GeoSeries(gpd.points_from_xy(put.lon, put.lat), crs='EPSG:4326').to_crs(3310).union_all() \
    .convex_hull.buffer(2000)
n3310 = gpd.GeoSeries(gpd.points_from_xy(n.dec_long_va, n.dec_lat_va), crs='EPSG:4326').to_crs(3310)
nin = set(n.site_no[n3310.within(hull).values])
nyp = pd.read_csv(A / 'nwis_sites/nwis_years_gw.csv', dtype={'site_no': str})
nyp = nyp[nyp.site_no.isin(nin) & nyp.year.between(1931, 1951)]
nwells = nyp.groupby('year').site_no.nunique().reindex(range(1931, 1952), fill_value=0)

fig = plt.figure(figsize=(3.4, 3.3))
sub = fig.add_gridspec(2, 1, height_ratios=[3.2, 1.0], hspace=0.08)
axc = fig.add_subplot(sub[0])
yy = yr[yr.n >= 10]
for seg in (yy.loc[:1942], yy.loc[1948:]):
    axc.fill_between(seg.index, seg.q1, seg.q3, color=RESTORED, alpha=0.25, lw=0)
    axc.plot(seg.index, seg.med, '-o', color=RESTORED, ms=2.5, lw=1.0)
axc.plot(nw15.index, nw15.values, 's', color=NWIS_C, ms=3, zorder=5)
axc.invert_yaxis()
axc.set_title(f'Putah area, same {len(shared)} wells, 1931-1951', fontsize=S.TITLE, loc='left')
axc.spines[['top', 'right']].set_visible(False)
axc.grid(axis='y', color='#e6e6e6', lw=S.LW_MIN)
axc.set_xlim(1930.3, 1951.7)
axc.tick_params(labelbottom=False)
axc.set_ylabel('Depth to water (ft)')
axc.legend(handles=[Line2D([], [], color=RESTORED, marker='o', ms=2.5, lw=1.0,
                           label=f'Restored wells: median ({len(shared)} wells)'),
                    plt.Rectangle((0, 0), 1, 1, color=RESTORED, alpha=0.25, label='Restored: 25th-75th percentile'),
                    Line2D([], [], color=NWIS_C, marker='s', ms=3, lw=0, label='NWIS: 8/1E-15B1 (annual mean)')],
           fontsize=S.SMALL, frameon=False, loc='lower left')
axc.text(-0.2, 1.0, 'd', transform=axc.transAxes, fontsize=S.LETTER, fontweight='bold', va='baseline')

axn = fig.add_subplot(sub[1], sharex=axc)
x = np.arange(1931, 1952)
axn.bar(x - 0.2, yr.n.fillna(0), 0.4, color=RESTORED, lw=0, label='Restored')
axn.bar(x + 0.2, nwells.values, 0.4, color=S.NWIS, lw=0, label='NWIS')
axn.set_ylabel('Wells')
axn.spines[['top', 'right']].set_visible(False)
axn.set_xticks(range(1932, 1952, 4))
axn.legend(fontsize=S.SMALL, frameon=False, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.15))
fig.subplots_adjust(left=0.17, right=0.98, top=0.93, bottom=0.08)
for ext in ('png', 'pdf'):
    fig.savefig(ROOT / 'manuscript/figures' / f'fig5d_shared_wells.{ext}', dpi=400)
print('saved fig5d_shared_wells.png')
print('shared wells per year:', yr.n.fillna(0).astype(int).to_dict())
