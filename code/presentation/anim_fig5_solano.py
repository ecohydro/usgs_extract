"""
Animated Figure 5 for slides: Solano County groundwater (WSP 1464).
Phase 1: the well-by-year grid fills year by year, 1918-1979 (restored wells one row each; the NWIS-only
         wells stacked into one band, shade = NWIS-only wells measured that year).
Phase 2: the two comparison periods (1931-34, 1948-51) are marked on the grid, then the change map
         appears (change in depth to water at 28 restored wells; square = the one NWIS well with
         readings in both periods).
Reads the files written by the paper script (code/04_vignettes/groundwater_example/fig5_solano_coverage.py):
data/analysis/gw_example/fig5_coverage_grid.csv and fig5_change_1931-34_1948-51.csv; re-run that script
first if the data change. Row sorting and the NWIS-well selection repeat that script.
Output: manuscript/presentation/fig5_solano.gif
"""
import geopandas as gpd
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, PowerNorm, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import anim_common as C
from anim_common import ROOT
import fig_style as S

A = ROOT / 'data/analysis'
G = A / 'gw_example'
Y0, Y1 = 1918, 1979
EARLY, LATE = (1931, 1934), (1948, 1951)

grid = pd.read_csv(G / 'fig5_coverage_grid.csv', index_col=0)
M = grid.values
is_r = ((M == 1) | (M == 2)).any(axis=1)
R, N = M[is_r].copy(), M[~is_r]
R[R == 3] = 0                                    # restored rows show restored years only (paper rule)
has = R > 0
f = has.argmax(axis=1)
la = R.shape[1] - 1 - has[:, ::-1].argmax(axis=1)
R = R[np.lexsort((la, f))]
nr, nn = len(R), len(N)
cnt = (N == 3).sum(axis=0).astype(float)
print(f'restored wells {nr} (paper: 144), NWIS-only wells {nn} (paper: 422)')

ch = pd.read_csv(G / 'fig5_change_1931-34_1948-51.csv')
print(f'change wells {len(ch)} (paper: 28), median {ch.change.median():.1f} ft')

# subbasins holding the WSP 1464 wells, and NWIS wells with readings in both periods (paper script rules)
b = gpd.read_file(A / 'spatial/sgma/sgma_2019_basin_prioritization.geojson')
b['geometry'] = b.geometry.make_valid().buffer(0)
b = b.to_crs('EPSG:4326')
w = pd.read_csv(G / 'solano_wsp1464_wells_located.csv')
wg = gpd.GeoDataFrame(w, geometry=gpd.points_from_xy(w.lon, w.lat), crs='EPSG:4326')
nums = gpd.sjoin(wg, b[['Basin_Subbasin_Number', 'geometry']], predicate='within').Basin_Subbasin_Number.unique()
area = b[b.Basin_Subbasin_Number.isin(nums)]
n = pd.read_csv(A / 'nwis_sites/ca_groundwater_sites.csv', low_memory=False, dtype={'site_no': str}).drop_duplicates('site_no')
ng = gpd.sjoin(gpd.GeoDataFrame(n, geometry=gpd.points_from_xy(n.dec_long_va, n.dec_lat_va), crs='EPSG:4326'),
               area[['geometry']], predicate='within')
ny = pd.read_csv(A / 'nwis_sites/nwis_years_gw.csv', dtype={'site_no': str})
both = set(ny[ny.year.between(*EARLY)].site_no) & set(ny[ny.year.between(*LATE)].site_no)
nw = ng[ng.site_no.isin(both)]

# ---------------------------------------------------------------- layout
C.apply()
fig = C.new_figure()
# two panels in identical boxes (Annette 2026-12-02); the map fills its box by widening its extent
PW, PH, PY = 0.385, 0.60, 0.24
ax = fig.add_axes([0.12, PY, PW, PH])
axm = fig.add_axes([0.575, PY, PW, PH])
fig.text(0.03, 0.94, 'Solano County groundwater: water-level records', fontsize=C.TITLE, fontweight='bold')

cmap = ListedColormap(['white', C.RESTORED, C.BOTH, C.NWIS])
grey = LinearSegmentedColormap.from_list('g', ['#E3E3E3', '#5E5E5E'])
grey.set_bad('white')
band, y_b = 12, nr + 2
x_edges = np.arange(Y0, Y1 + 2)
mesh_r = ax.pcolormesh(x_edges, np.arange(nr + 1), np.zeros_like(R), cmap=cmap, vmin=-0.5, vmax=3.5)
mesh_n = ax.pcolormesh(x_edges, [y_b, y_b + band], np.ma.masked_all((1, len(cnt))), cmap=grey,
                       norm=PowerNorm(0.5, vmin=1, vmax=cnt.max()))
ax.add_patch(__import__('matplotlib').patches.Rectangle((Y0, y_b), Y1 + 1 - Y0, band, fill=False, lw=0.8, ec='0.4'))
ax.set_ylim(y_b + band, 0)
ax.set_xlim(Y0, Y1 + 1)
ax.set_yticks([nr / 2, y_b + band / 2], [f'Restored\nwells\n({nr})', f'NWIS-only\nwells ({nn})'])
ax.tick_params(axis='y', length=0)
ax.set_xticks(range(1920, 1981, 10))
ax.set_xlabel('Year')
ax.spines[['top', 'right']].set_visible(False)
ax.set_title('Wells with water-level readings, by year', loc='left', fontsize=17, pad=26)
# no legends (Annette 2026-12-02: explained verbally)
cursor = ax.axvline(Y0, color='black', lw=1.5)
year_lbl = fig.text(0.97, 0.94, '', fontsize=C.BIG, fontweight='bold', ha='right')
dec_txt = []

axm.set_axis_off()
lim = np.ceil(ch.change.abs().max())


def show_map():
    axm.set_axis_on()
    area.plot(ax=axm, color='#f2f2f0', edgecolor='#9e9e9e', linewidth=1.0)
    axm.set_xlim(ch.lon.min() - 0.03, ch.lon.max() + 0.03)
    axm.set_ylim(ch.lat.min() - 0.03, ch.lat.max() + 0.03)
    sc = axm.scatter(ch.lon, ch.lat, c=ch.change, cmap='RdBu_r', norm=TwoSlopeNorm(0, -lim, lim), s=110,
                     edgecolors='0.3', linewidths=0.6, zorder=6)
    (x0, x1), (y0, y1) = axm.get_xlim(), axm.get_ylim()
    nv = nw[nw.dec_long_va.between(x0, x1) & nw.dec_lat_va.between(y0, y1)]
    axm.scatter(nv.dec_long_va, nv.dec_lat_va, s=300, marker='s', facecolor='none', edgecolor='black',
                linewidths=1.5, zorder=7)
    axm.set_aspect(1 / np.cos(np.radians(38.4)), adjustable='datalim')
    axm.set_xticks([]); axm.set_yticks([])
    S.scalebar(axm, 5, 38.4, loc=(0.04, 0.90))
    for t in axm.texts:
        t.set_fontsize(14)
    axm.set_title(f'Water-level change, {len(ch)} restored wells', loc='left', fontsize=17, pad=26)
    cax = fig.add_axes([0.575 + 0.03, 0.10, PW - 0.06, 0.025])
    cb = fig.colorbar(sc, cax=cax, orientation='horizontal')
    cb.set_label(f'{EARLY[0]}-{str(EARLY[1])[2:]} vs. {LATE[0]}-{str(LATE[1])[2:]} (ft)', fontsize=14)
    cb.ax.tick_params(labelsize=13)
    for xx, t, c, ha in ((0, 'Shallower', '#2166AC', 'left'), (1, 'Deeper', '#B2182B', 'right')):
        cax.text(xx, 1.4, t, transform=cax.transAxes, ha=ha, va='bottom', fontsize=14, color=c, fontweight='bold')
    print(f'NWIS wells with readings in both periods inside the map: {len(nv)} (paper: 1)')
    return nv


def reveal(year):
    k = year - Y0 + 1
    Rv = R.astype(float).copy()
    Rv[:, k:] = 0
    mesh_r.set_array(Rv.ravel())
    cv = np.ma.masked_equal(cnt.copy(), 0)
    cv[k:] = np.ma.masked
    mesh_n.set_array(cv[None, :].ravel())
    cursor.set_xdata([year + 1, year + 1])
    year_lbl.set_text(str(year))
    for d in range(1910, 1980, 10):                   # decade number in the band once the decade is complete
        if (d + 9 <= year or year == Y1) and d not in [t[0] for t in dec_txt]:
            lo, hi = max(d, Y0), min(d + 9, Y1)
            kk = int((N[:, lo - Y0: hi - Y0 + 1] == 3).any(axis=1).sum())
            if kk:
                yrs = [y for y in range(lo, hi + 1) if cnt[y - Y0] > 0]
                xx = (min(yrs) + max(yrs) + 1) / 2 if kk < 10 else d + 5
                dec_txt.append((d, ax.text(xx, y_b + band / 2, str(kk), ha='center', va='center', fontsize=13,
                                           path_effects=[pe.withStroke(linewidth=2, foreground='white')])))


gif = C.GifWriter(fig)
for y in range(Y0, Y1 + 1):
    reveal(y)
    gif.add(1200 if y == Y0 else (700 if y in (1942, 1951) else 120))
cursor.set_visible(False)
year_lbl.set_text('')
gif.add(2000)
for (a, b_), lab in ((EARLY, 'early'), (LATE, 'late')):
    ax.add_patch(__import__('matplotlib').patches.Rectangle((a, 0), b_ + 1 - a, y_b + band, fill=False,
                                                            ec='#B2182B', lw=2.2, zorder=5, clip_on=False))
    ax.text((a + b_ + 1) / 2, -1.5, f'{a}-{str(b_)[2:]}', ha='center', va='bottom', fontsize=13, color='#B2182B',
            fontweight='bold')
    gif.add(1000)
nv = show_map()
gif.add(4000)
# last step (Annette 2026-12-02): arrow + label on the one NWIS well with readings in both periods
r = nv.iloc[0]
axm.annotate('NWIS well', (r.dec_long_va, r.dec_lat_va), xytext=(95, -165), textcoords='offset points',
             fontsize=17, fontweight='bold', ha='center', va='center', zorder=10,
             bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='black', lw=1.2),
             arrowprops=dict(arrowstyle='-|>', lw=2.2, color='black', mutation_scale=22, shrinkB=11))
gif.add(7000)
gif.save('fig5_solano')
