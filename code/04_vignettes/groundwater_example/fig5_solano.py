"""
Figure 5: restored groundwater levels in Solano County (USGS Water-Supply Paper 1464, Thomasson and others,
1960, Appendix B; project doc 2809). Two panels side by side (Annette 2026-11-28; the earlier four-panel draft
with the per-decade bars and the 8/1E-15B1 hydrograph is in manuscript/figures/archived/).

a  Map: DWR Bulletin 118 subbasins that hold the restored wells (Solano, Yolo, Suisun-Fairfield).
   Restored wells (solano_wsp1464_wells_located.csv: PLSS section centroid / grid / NWIS coordinates) vs
   NWIS groundwater wells in the same subbasins with a water-level reading <= 1979 (nwis_years_gw.csv).
b  Putah-area network 1931-1951, ALL wells: median and 25-75th percentile of the restored wells' annual mean
   depth (as printed, below land-surface datum; NO datum adjustment, Annette 2026-11-28), NWIS 8/1E-15B1
   annual means (as held in NWIS), and wells measured per year (restored vs NWIS in the same area).
   NOTE for the caption: for 1931-1963 NWIS holds 15B1 readings 1.7 ft deeper than printed
   (data/analysis/gw_example/nwis_offset_15B1_by_period.csv).
Plotted readings: static levels only (restored: no footnote, value not truncated; NWIS: qualifier 'Static').
--all-readings: also footnoted / truncated readings -> fig5_solano_all_readings (draft).

Output: manuscript/figures/fig5_solano.png/.pdf, data/analysis/gw_example/fig5_decade_counts.csv
"""
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.transforms import offset_copy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / 'santa_ynez'))
from fetch_nwis_gw_levels import fetch  # noqa: E402
sys.path.insert(0, str(ROOT / 'code/02_inventory'))
import fig_style as S  # noqa: E402

A = ROOT / 'data/analysis'
G = A / 'gw_example'
FIG = ROOT / 'manuscript/figures'
# Figure 3 scheme in all figures (Annette 2026-11-19, fig_style.py): restored blue, NWIS grey, both gold
RESTORED, NWIS_C, NWIS_LIGHT, BOTH, STAR = S.RESTORED, S.NWIS_DARK, '#C4C4C4', S.BOTH, 'white'
S.apply()

w = pd.read_csv(G / 'solano_wsp1464_wells_located.csv')
rd = pd.read_csv(G / 'solano_wsp1464_readings.csv', parse_dates=['date'])
rd['static'] = rd.footnote.isna() & rd.depth_ft.notna() & rd.note.isna()
# --all-readings (Annette 2026-11-28): also plot readings with a footnote or a value whose tenths digit may be
# lost ('25.'); readings with no number (82 in the Putah area) still cannot be plotted. Draft output.
ALL = '--all-readings' in sys.argv
rd['added'] = False
if ALL:
    rd['added'] = rd.depth_ft.notna() & ~rd.static
    rd['static'] = rd.depth_ft.notna()
    print('all readings: added', int(rd.added.sum()), 'footnoted/truncated readings')
NAME = 'fig5_solano' + ('_all_readings' if ALL else '')

b = gpd.read_file(A / 'spatial/sgma/sgma_2019_basin_prioritization.geojson')
b['geometry'] = b.geometry.make_valid().buffer(0)
b = b.to_crs('EPSG:4326')
wg = gpd.GeoDataFrame(w, geometry=gpd.points_from_xy(w.lon, w.lat), crs='EPSG:4326')
wg = gpd.sjoin(wg, b[['Basin_Subbasin_Number', 'geometry']], how='left', predicate='within')
area = b[b.Basin_Subbasin_Number.isin(wg.Basin_Subbasin_Number.dropna().unique())]

n = pd.read_csv(A / 'nwis_sites/ca_groundwater_sites.csv', low_memory=False, dtype={'site_no': str})
n = n.drop_duplicates('site_no')
ng = gpd.GeoDataFrame(n, geometry=gpd.points_from_xy(n.dec_long_va, n.dec_lat_va), crs='EPSG:4326')
ng = gpd.sjoin(ng, area[['Basin_Subbasin_Number', 'geometry']], predicate='within')
ny = pd.read_csv(A / 'nwis_sites/nwis_years_gw.csv', dtype={'site_no': str})
ny = ny[ny.site_no.isin(ng.site_no) & (ny.year <= 1979)]
ng = ng[ng.site_no.isin(ny.site_no)]

# decade counts (for the caption)
rr = rd.merge(wg[['well', 'Basin_Subbasin_Number']], on='well')
rr = rr[rr.Basin_Subbasin_Number.notna()]
dec = pd.DataFrame({'restored_wells': rr.groupby(rr.year // 10 * 10).well.nunique(),
                    'restored_readings': rr.groupby(rr.year // 10 * 10).size(),
                    'nwis_wells': ny.groupby(ny.year // 10 * 10).site_no.nunique(),
                    'nwis_readings': ny.groupby(ny.year // 10 * 10).n_measurements.sum()}).fillna(0).astype(int)
dec.index.name = 'decade'
dec.to_csv(G / 'fig5_decade_counts.csv')
print(dec.to_string())

# ---------------------------------------------------------------- figure
import matplotlib.patheffects as pe  # noqa: E402
HALO = [pe.withStroke(linewidth=2.2, foreground='white')]
first = ny.groupby('site_no').year.min()
ng['early'] = ng.site_no.map(first) < 1950
TPAD = 4   # title pad (points); panel letters sit on the title baseline (journal style)


def title(ax, text, letter):
    ax.set_title(text, fontsize=S.TITLE, loc='left', pad=TPAD, fontweight='bold')
    ax.text(0, 1, letter, fontsize=S.LETTER, fontweight='bold', ha='right', va='baseline',
            transform=offset_copy(ax.transAxes, fig=ax.figure, x=-4, y=TPAD, units='points'))


fig = plt.figure(figsize=(S.WIDTH, 4.05))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.22)

# a: map
ax = fig.add_subplot(gs[0, 0])
area.plot(ax=ax, color='#f2f2f0', edgecolor='#9e9e9e', linewidth=S.LW_MIN)
xmin, ymin, xmax, ymax = wg.total_bounds
ax.set_xlim(xmin - 0.05, xmax + 0.05)
ax.set_ylim(ymin - 0.04, ymax + 0.04)
for name, (x, y) in {'Yolo': (-121.72, 38.62), 'Solano': (-121.80, 38.265),
                     'Suisun-Fairfield Valley': (-122.13, 38.17)}.items():
    if xmin - 0.05 < x < xmax + 0.05 and ymin - 0.04 < y < ymax + 0.04:
        ax.text(x, y, name, fontsize=S.SMALL, color='#6b6b6b', ha='center', style='italic', path_effects=HALO)
late = ng[~ng.early]
early = ng[ng.early]
ax.scatter(late.dec_long_va, late.dec_lat_va, s=10, marker='s', facecolor='none', edgecolor=NWIS_LIGHT,
           linewidths=S.LW_MIN * 0.7, zorder=4)
PT_ALPHA = 0.7   # same point transparency as Figure 2 (fig2_category_maps.py PT)
ax.scatter(early.dec_long_va, early.dec_lat_va, s=22, marker='s', color=NWIS_C, alpha=PT_ALPHA, linewidths=0,
           zorder=5)
ax.scatter(w.lon, w.lat, s=14, color=RESTORED, alpha=PT_ALPHA, linewidths=0, zorder=6)
p15 = w[w.well == '8/1E-15B1'].iloc[0]
ax.scatter([p15.lon], [p15.lat], s=90, marker='*', color=STAR, edgecolor='black', linewidths=S.LW_MIN, zorder=9)
ax.annotate('8/1E-15B1', (p15.lon, p15.lat), xytext=(6, 4), textcoords='offset points', fontsize=S.SMALL,
            path_effects=HALO, zorder=10)
ax.set_aspect(1 / np.cos(np.radians(38.4)))
ax.set_xticks([])
ax.set_yticks([])
S.scalebar(ax, 10, 38.4, loc=(0.04, 0.92))
ax.legend(handles=[Line2D([], [], marker='o', color=RESTORED, alpha=PT_ALPHA, lw=0, ms=4.5,
                          label=f'Restored wells, 1918-1952 ({len(w)})'),
                   Line2D([], [], marker='s', color=NWIS_C, alpha=PT_ALPHA, lw=0, ms=4.5,
                          label=f'NWIS wells, reading before 1950 ({len(early)})'),
                   Line2D([], [], marker='s', mfc='none', mec=NWIS_LIGHT, lw=0, ms=4,
                          label=f'NWIS wells, readings 1950-79 ({len(late)})'),
                   Line2D([], [], marker='*', color=STAR, mec='black', lw=0, ms=8,
                          label='Well 8/1E-15B1 (squares in b)')],
          loc='upper left', bbox_to_anchor=(-0.02, -0.005), fontsize=S.SMALL, frameon=False, ncol=2,
          columnspacing=0.5, handletextpad=0.2)
title(ax, 'Solano County basins (DWR Bulletin 118)', 'a')

# b: the restored network (Annette, 2026-11-16, option 1). Putah-area wells of WSP 1464, static readings
# 1931-1951; per well the annual mean, then per year the median and 25-75th percentile across wells measured
# that year (well set changes between years: UC Davis network 1931-42, USGS network 1948-51). NWIS: wells
# inside the Putah-area well hull (+2 km) with readings 1931-1951.
nw = fetch('383248121505501')
nw['date'] = pd.to_datetime(nw.time.str[:10])
nw = nw[nw.qualifier.astype(str).str.contains('Static')]
nw15 = nw[nw.date.dt.year.between(1931, 1951)].groupby(nw.date.dt.year).value.mean()
put = w[w.area == 'Putah area']
pn = rd[rd.well.isin(put.well) & rd.static & rd.year.between(1931, 1951)]
ann = pn.groupby(['well', 'year']).depth_ft.mean().reset_index()
yr = ann.groupby('year').depth_ft.agg(med='median', q1=lambda x: x.quantile(.25), q3=lambda x: x.quantile(.75),
                                      n='size').reindex(range(1931, 1952))
hull = gpd.GeoSeries(gpd.points_from_xy(put.lon, put.lat), crs='EPSG:4326').to_crs(3310).union_all() \
    .convex_hull.buffer(2000)
n3310 = gpd.GeoSeries(gpd.points_from_xy(n.dec_long_va, n.dec_lat_va), crs='EPSG:4326').to_crs(3310)
nin = set(n.site_no[n3310.within(hull).values])
nyp = pd.read_csv(A / 'nwis_sites/nwis_years_gw.csv', dtype={'site_no': str})
nyp = nyp[nyp.site_no.isin(nin) & nyp.year.between(1931, 1951)]
nwells = nyp.groupby('year').site_no.nunique().reindex(range(1931, 1952), fill_value=0)

sub = gs[0, 1].subgridspec(2, 1, height_ratios=[3.0, 1.0], hspace=0.1)
axc = fig.add_subplot(sub[0])
yy = yr[yr.n >= 10]                                       # years with few wells (1945-47: 3-8) not summarised
for seg in (yy.loc[:1942], yy.loc[1948:]):
    axc.fill_between(seg.index, seg.q1, seg.q3, color=RESTORED, alpha=0.25, lw=0)
    axc.plot(seg.index, seg.med, '-o', color=RESTORED, ms=2.5, lw=1.0)
axc.plot(nw15.index, nw15.values, 's', color=NWIS_C, ms=3, zorder=5)
axc.invert_yaxis()
axc.spines[['top', 'right']].set_visible(False)
axc.grid(axis='y', color=S.GRID, lw=S.LW_MIN)
axc.set_xlim(1930.3, 1951.7)
axc.tick_params(labelbottom=False)
axc.set_ylabel('Depth to water (ft below land surface)')
axc.legend(handles=[Line2D([], [], color=RESTORED, marker='o', ms=2.5, lw=1.0,
                           label=f'Restored wells: median ({pn.well.nunique()} wells)'),
                    plt.Rectangle((0, 0), 1, 1, color=RESTORED, alpha=0.25, label='Restored: 25th-75th percentile'),
                    Line2D([], [], color=NWIS_C, marker='s', ms=3, lw=0, label='NWIS: 8/1E-15B1 (annual mean)')],
           fontsize=S.SMALL, frameon=False, loc='lower left')
title(axc, 'Putah area network, 1931-1951', 'b')

axn = fig.add_subplot(sub[1], sharex=axc)
x = np.arange(1931, 1952)
axn.bar(x - 0.2, yr.n.fillna(0), 0.4, color=RESTORED, lw=0, label='Restored')
axn.bar(x + 0.2, nwells.values, 0.4, color=S.NWIS, lw=0, label='NWIS')
axn.set_ylabel('Wells measured')
axn.spines[['top', 'right']].set_visible(False)
axn.set_xticks(range(1932, 1952, 4))
axn.legend(fontsize=S.SMALL, frameon=False, loc='upper center', ncol=2, bbox_to_anchor=(0.45, 1.12),
           handlelength=1.2, columnspacing=1.0)
print('Putah network per year:', yr.n.fillna(0).astype(int).to_dict())
print('NWIS wells per year:', nwells.to_dict())

fig.subplots_adjust(left=0.035, right=0.98, top=0.94, bottom=0.135)
# the map keeps its aspect, so its box is shorter than the gridspec cell: match panel b to the map's box
fig.canvas.draw()
m = ax.get_position()
gap, top_h = 0.035, 0.76
h = m.height - gap
for a_, y0, hh in ((axc, m.y0 + gap + h * (1 - top_h), h * top_h), (axn, m.y0, h * (1 - top_h))):
    pos = a_.get_position()
    a_.set_position([pos.x0, y0, pos.width, hh])
for ext in ('png', 'pdf'):
    fig.savefig(FIG / f'{NAME}.{ext}', dpi=400)
print('saved', FIG / f'{NAME}.png')
print(f'NWIS early {len(early)} late {len(late)}; Putah wells plotted {pn.well.nunique()}')
