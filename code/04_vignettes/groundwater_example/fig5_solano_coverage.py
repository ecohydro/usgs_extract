"""
Figure 5 drafts without the 8/1E-15B1 focus (Annette 2026-12-01). Two outputs:

fig5_solano_coverage         a = map of restored vs NWIS wells (no 10 km circle, no featured well)
                             b = coverage grid: every restored well (WSP 1464 + water-level records from other
                                 reports in the same subbasins) and every NWIS-only well in the subbasins,
                                 one column per year 1918-1979; colour = which source has readings that year.
fig5_solano_coverage_change  a = the same coverage grid
                             b = change in depth to water 1931-42 -> 1948-51 at restored wells (map).

Area = the DWR Bulletin 118 subbasins that hold the WSP 1464 wells (Solano, Yolo, Suisun-Fairfield Valley).
Restored years: any WSP 1464 reading with a value (merged-footnote errors dropped, see fig5_solano.py), plus the
year range of water-level records from other reports (doc != 2809) located inside the subbasins.
NWIS years: years with a water-level field measurement (nwis_years_gw.csv, parameter 72019, <= 1979).
A restored well = an NWIS well when the WSP well number matches the NWIS station name, the WSP file gives the
NWIS site, or (other reports) the record lies within 0.3 km of an NWIS well.
The single-well version (8/1E-15B1 hydrograph) stays in fig5_solano.py.
"""
import re
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import offset_copy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'code/02_inventory'))
import fig_style as S  # noqa: E402

A = ROOT / 'data/analysis'
G = A / 'gw_example'
FIG = ROOT / 'manuscript/figures'
RESTORED, NWIS_C, NWIS_LIGHT, BOTH = S.RESTORED, S.NWIS_DARK, '#C4C4C4', S.BOTH
PT_ALPHA = 0.7
LINK_KM = 0.3
Y0, Y1 = 1918, 1979
YEARS = range(Y0, Y1 + 1)
# change periods (panel b). Default 1931-34 vs 1948-51 (was 1931-42 until 2026-12-01); --early A B / --late A B try other periods (Annette
# 2026-12-01: e.g. equal 4-year periods 1931-34 vs 1948-51). A non-default run writes only the band figure, suffixed.
def _period(flag, default):
    if flag in sys.argv:
        i = sys.argv.index(flag)
        return int(sys.argv[i + 1]), int(sys.argv[i + 2])
    return default
EARLY, LATE = _period('--early', (1931, 1934)), _period('--late', (1948, 1951))   # equal 4-yr periods (Annette 2026-12-01)
DEFAULT_PERIODS = (EARLY, LATE) == ((1931, 1934), (1948, 1951))
yy = lambda a: f'{a[0]}-{str(a[1])[2:]}'
TAG = '' if DEFAULT_PERIODS else f'_early{yy(EARLY)}_late{yy(LATE)}'
S.apply()
HALO = [pe.withStroke(linewidth=2.2, foreground='white')]
TPAD = 4

# ---------------------------------------------------------------- data
w = pd.read_csv(G / 'solano_wsp1464_wells_located.csv', dtype={'nwis_site_no': str})
rd = pd.read_csv(G / 'solano_wsp1464_readings.csv', parse_dates=['date'])
rd['static'] = rd.footnote.isna() & rd.depth_ft.notna() & rd.note.isna()
_wmed = rd[rd.static].groupby('well').depth_ft.median()
rd['merged_error'] = (rd.depth_ft > 100) & (rd.depth_ft > 3 * rd.well.map(_wmed))
rd['static'] = rd.static & ~rd.merged_error

b = gpd.read_file(A / 'spatial/sgma/sgma_2019_basin_prioritization.geojson')
b['geometry'] = b.geometry.make_valid().buffer(0)
b = b.to_crs('EPSG:4326')
wg = gpd.GeoDataFrame(w, geometry=gpd.points_from_xy(w.lon, w.lat), crs='EPSG:4326')
wg = gpd.sjoin(wg, b[['Basin_Subbasin_Number', 'geometry']], how='left', predicate='within')
area = b[b.Basin_Subbasin_Number.isin(wg.Basin_Subbasin_Number.dropna().unique())]
print('WSP 1464 wells outside the subbasins:', int(wg.Basin_Subbasin_Number.isna().sum()))

n = pd.read_csv(A / 'nwis_sites/ca_groundwater_sites.csv', low_memory=False, dtype={'site_no': str})
n = n.drop_duplicates('site_no')
ng = gpd.GeoDataFrame(n, geometry=gpd.points_from_xy(n.dec_long_va, n.dec_lat_va), crs='EPSG:4326')
ng = gpd.sjoin(ng, area[['Basin_Subbasin_Number', 'geometry']], predicate='within')
ny = pd.read_csv(A / 'nwis_sites/nwis_years_gw.csv', dtype={'site_no': str})
ny = ny[ny.site_no.isin(ng.site_no) & (ny.year <= Y1)]
ng = ng[ng.site_no.isin(ny.site_no)].copy()
ng['early'] = ng.site_no.map(ny.groupby('site_no').year.min()) < 1950

# other reports: groundwater water-level records located inside the subbasins
pl = pd.read_csv(ROOT / 'data/catalog/restored_metadata_per_location.csv', low_memory=False,
                 usecols=['doc_id', 'page_number', 'water_type', 'latitude', 'longitude', 'year_start', 'year_end',
                          'variables', 'location'])
pl = pl[(pl.doc_id != 2809) & (pl.water_type == 'Groundwater') & pl.latitude.notna() & pl.year_start.notna()
        & pl.variables.fillna('').str.contains('water_level')]
pg = gpd.GeoDataFrame(pl, geometry=gpd.points_from_xy(pl.longitude, pl.latitude), crs='EPSG:4326')
pg = gpd.sjoin(pg, area[['geometry']], predicate='within').drop(columns='index_right')


# ---------------------------------------------------------------- restored well -> NWIS site
def nwis_name(well):
    m = re.match(r'(\d+)/(\d+)([EW])-(\d+)([A-R])(\d+)$', well)
    if not m:
        return None
    t, r, d, s, q, k = m.groups()
    return f'{int(t):03d}N{int(r):03d}{d}{int(s):02d}{q}{int(k):03d}M'


site_by_name = ng.drop_duplicates('station_nm').set_index('station_nm').site_no
site_of = {}
for r in w.itertuples():
    s = site_by_name.get(nwis_name(r.well))
    if s is None and pd.notna(r.nwis_site_no) and r.nwis_site_no in set(ng.site_no):
        s = r.nwis_site_no
    if s is not None:
        site_of[r.well] = s
print('WSP 1464 wells that are NWIS wells:', len(site_of), sorted(site_of))

# row keys: a restored well linked to NWIS uses the NWIS site number, so its NWIS years land on the same row
key_of = {wl: site_of.get(wl, wl) for wl in w.well}
rec = [(key_of[wl], int(y), 'R') for wl, y in
       rd[rd.depth_ft.notna() & ~rd.merged_error][['well', 'year']].drop_duplicates().itertuples(index=False)]

ng3310, w3310, pg3310 = ng.to_crs(3310), wg.to_crs(3310), pg.to_crs(3310)
other_keys = {}
for i, p in zip(pg.index, pg3310.geometry):
    dn = ng3310.distance(p)
    dw = w3310.distance(p)
    if dn.min() <= LINK_KM * 1000:
        k = ng.site_no.loc[dn.idxmin()] if not isinstance(ng.site_no.loc[dn.idxmin()], pd.Series) \
            else ng.site_no.loc[dn.idxmin()].iloc[0]
    elif dw.min() <= LINK_KM * 1000:
        k = key_of[wg.well.loc[dw.idxmin()]]
    else:
        k = f'{pg.latitude[i]:.4f},{pg.longitude[i]:.4f}'
    other_keys[i] = k
    rec += [(k, y, 'R') for y in range(int(pg.year_start[i]), int(pg.year_end[i]) + 1)]
pg['row_key'] = pd.Series(other_keys)
print('other-report records:', len(pg), '-> wells:', pg.row_key.nunique(),
      '(new, not WSP 1464 wells:', len(set(pg.row_key) - set(key_of.values())), ')')

rec += [(r.site_no, int(r.year), 'N') for r in ny[['site_no', 'year']].itertuples(index=False) if r.year >= Y0]
cov = pd.DataFrame(rec, columns=['row', 'year', 'src']).drop_duplicates()
cov = cov[cov.year.between(Y0, Y1)]
cell = cov.groupby(['row', 'year']).src.agg(lambda x: 2 if set(x) == {'R', 'N'} else (1 if 'R' in set(x) else 3))
has_r = set(cov[cov.src == 'R'].row)
first = cov.groupby('row').year.min()
last = cov.groupby('row').year.max()
rows_r = sorted(has_r, key=lambda k: (first[k], last[k], k))
rows_n = sorted(set(cov.row) - has_r, key=lambda k: (first[k], last[k], k))
order = rows_r + rows_n
M = np.zeros((len(order), len(YEARS)))
idx = {k: i for i, k in enumerate(order)}
for (k, y), v in cell.items():
    M[idx[k], y - Y0] = v
n_r_nwis = sum(1 for k in rows_r if (cov[(cov.row == k)].src == 'N').any())
print(f'coverage: {len(rows_r)} restored wells ({n_r_nwis} also have NWIS years), {len(rows_n)} NWIS-only wells; '
      f'well-years restored only {(M == 1).sum()}, both {(M == 2).sum()}, NWIS only {(M == 3).sum()}')
for lo, hi in ((1918, 1929), (1930, 1942), (1943, 1951), (1952, 1979)):
    sl = M[:, lo - Y0: hi - Y0 + 1]
    print(f'  {lo}-{hi}: restored-only {(sl == 1).sum()}, both {(sl == 2).sum()}, NWIS-only {(sl == 3).sum()}; '
          f'wells with restored data {((sl == 1) | (sl == 2)).any(axis=1).sum()}, '
          f'with NWIS data {((sl == 2) | (sl == 3)).any(axis=1).sum()}')
pd.DataFrame(M.astype(int), index=order, columns=list(YEARS)).to_csv(G / 'fig5_coverage_grid.csv')

# change 1931-42 -> 1948-51, each well against itself (>= 2 static readings in each period)
stt = rd[rd.static]
ann = stt.groupby(['well', 'year']).depth_ft.mean().reset_index()
e_ = ann[ann.year.between(*EARLY)].groupby('well').depth_ft.mean()
l_ = ann[ann.year.between(*LATE)].groupby('well').depth_ft.mean()
ne = stt[stt.year.between(*EARLY)].groupby('well').size()
nl = stt[stt.year.between(*LATE)].groupby('well').size()
ok = set(ne[ne >= 2].index) & set(nl[nl >= 2].index)
ch = (l_ - e_).dropna().rename('change').reset_index()
ch = ch[ch.well.isin(ok)].merge(w[['well', 'lat', 'lon']], on='well')
# NWIS wells with readings in BOTH periods = the wells where NWIS alone could show the change (Annette 2026-12-01,
# option 2; was: any reading 1931-51, which drew 15 late-only wells)
nw31 = ng[ng.site_no.isin(set(ny[ny.year.between(*EARLY)].site_no) & set(ny[ny.year.between(*LATE)].site_no))]
print(f'change: {len(ch)} wells, median {ch.change.median():.1f} ft, deeper {(ch.change > 0).sum()}, '
      f'shallower {(ch.change < 0).sum()}, range {ch.change.min():.1f} to {ch.change.max():.1f}; '
      f'NWIS wells with readings in both periods: {len(nw31)} {list(nw31.station_nm)}')
ch.to_csv(G / f'fig5_change_{yy(EARLY)}_{yy(LATE)}.csv', index=False)


# ---------------------------------------------------------------- drawing
def title(ax, text, letter):
    ax.set_title(text, fontsize=S.TITLE, loc='left', pad=TPAD, fontweight='bold')
    ax.text(0, 1, letter + '.', fontsize=S.LETTER, fontweight='bold', ha='right', va='baseline',
            transform=offset_copy(ax.transAxes, fig=ax.figure, x=-4, y=TPAD, units='points'))


def map_axes(ax):
    ax.set_aspect(1 / np.cos(np.radians(38.4)))
    ax.set_xticks([])
    ax.set_yticks([])


def draw_map(ax, letter):
    area.plot(ax=ax, color='#f2f2f0', edgecolor='#9e9e9e', linewidth=S.LW_MIN)
    xmin, ymin, xmax, ymax = wg.total_bounds
    ax.set_xlim(xmin - 0.05, xmax + 0.05)
    ax.set_ylim(ymin - 0.04, ymax + 0.04)
    for name, (x, y) in {'Yolo': (-121.72, 38.62), 'Solano': (-121.80, 38.265),
                         'Suisun-Fairfield Valley': (-122.13, 38.17)}.items():
        ax.text(x, y, name, fontsize=S.SMALL, color='#6b6b6b', ha='center', style='italic', path_effects=HALO)
    late, early = ng[~ng.early], ng[ng.early]
    ax.scatter(late.dec_long_va, late.dec_lat_va, s=10, marker='s', facecolor='none', edgecolor=NWIS_LIGHT,
               linewidths=S.LW_MIN * 0.7, zorder=4)
    ax.scatter(early.dec_long_va, early.dec_lat_va, s=22, marker='s', color=NWIS_C, alpha=PT_ALPHA, linewidths=0,
               zorder=5)
    # restored: WSP 1464 wells + other-report wells that are not already a WSP 1464 well
    extra = pg[~pg.row_key.isin(set(key_of.values()))].drop_duplicates('row_key')
    ax.scatter(w.lon, w.lat, s=14, color=RESTORED, alpha=PT_ALPHA, linewidths=0, zorder=6)
    ax.scatter(extra.longitude, extra.latitude, s=14, color=RESTORED, alpha=PT_ALPHA, linewidths=0, zorder=6)
    map_axes(ax)
    S.scalebar(ax, 10, 38.4, loc=(0.04, 0.92))
    title(ax, 'Solano County basins (DWR Bulletin 118)', letter)
    return [Line2D([], [], marker='o', color=RESTORED, alpha=PT_ALPHA, lw=0, ms=4.5,
                   label=f'Restored wells ({len(w) + len(extra)})'),
            Line2D([], [], marker='s', color=NWIS_C, alpha=PT_ALPHA, lw=0, ms=4.5,
                   label=f'NWIS wells, reading before 1950 ({len(early)})'),
            Line2D([], [], marker='s', mfc='none', mec=NWIS_LIGHT, lw=0, ms=4,
                   label=f'NWIS wells, readings 1950-79 ({len(late)})')]


def draw_coverage(ax, letter):
    cmap = ListedColormap(['white', RESTORED, BOTH, S.NWIS])
    ax.pcolormesh(np.arange(Y0, Y1 + 2), np.arange(len(order) + 1), M, cmap=cmap, vmin=-0.5, vmax=3.5,
                  rasterized=True)
    ax.axhline(len(rows_r), color='black', lw=S.LW_MIN)
    ax.set_ylim(len(order), 0)
    ax.set_xlim(Y0, Y1 + 1)
    ax.set_yticks([len(rows_r) / 2, len(rows_r) + len(rows_n) / 2],
                  [f'Restored\nwells\n({len(rows_r)})', f'NWIS-only\nwells\n({len(rows_n)})'])
    ax.tick_params(axis='y', length=0)
    ax.set_xticks(range(1920, 1981, 10))
    ax.set_xlabel('Year')
    ax.spines[['top', 'right']].set_visible(False)
    title(ax, 'Wells with water-level readings, by year', letter)
    return [Patch(color=RESTORED, label='Restored, not in NWIS'), Patch(color=BOTH, label='Restored, also in NWIS'),
            Patch(color=S.NWIS, label='NWIS only')]


def restored_rows():
    """Restored-well rows showing restored years only (Annette 2026-12-01): NWIS-only years at a restored well
    (grey) are blanked, so grey means only the NWIS-only wells; rows re-sorted by restored years."""
    R = M[:len(rows_r)].copy()
    R[R == 3] = 0
    has = R > 0
    f = has.argmax(axis=1)
    la = len(YEARS) - 1 - has[:, ::-1].argmax(axis=1)
    return R[np.lexsort((la, f))]


def draw_coverage_strip(axg, axs, letter):
    """Grid of restored wells only (NWIS years at the same well in gold) + strip of NWIS-only wells per year
    (Annette 2026-12-01: showcase the restored wells; the 422 NWIS-only rows collapsed into a count)."""
    cmap = ListedColormap(['white', RESTORED, BOTH, S.NWIS])
    nr = len(rows_r)
    axg.pcolormesh(np.arange(Y0, Y1 + 2), np.arange(nr + 1), restored_rows(), cmap=cmap, vmin=-0.5, vmax=3.5,
                   rasterized=True)
    axg.set_ylim(nr, 0)
    axg.set_xlim(Y0, Y1 + 1)
    axg.set_yticks([])
    axg.set_ylabel(f'Restored wells ({nr})')
    axg.tick_params(labelbottom=False)
    axg.spines[['top', 'right']].set_visible(False)
    title(axg, 'Wells with water-level readings, by year', letter)
    cnt = pd.Series((M[nr:] == 3).sum(axis=0), index=list(YEARS))
    axs.bar(cnt.index + 0.5, cnt.values, 0.8, color=S.NWIS, lw=0)
    axs.set_xlim(Y0, Y1 + 1)
    axs.set_ylabel(f'NWIS-only wells\n(of {len(rows_n)})')
    for a_ in (axg, axs):
        a_.yaxis.set_label_coords(-0.09, 0.5)
    axs.set_xticks(range(1920, 1981, 10))
    axs.set_xlabel('Year')
    axs.spines[['top', 'right']].set_visible(False)
    print('NWIS-only wells per year:', {k: int(v) for k, v in cnt.items() if v})
    return [Patch(color=RESTORED, label='Restored, not in NWIS'), Patch(color=BOTH, label='Restored, also in NWIS'),
            Patch(color=S.NWIS, label='NWIS only')]


def draw_coverage_band(ax, letter, band=12):
    """One grid: restored wells one row each; the 422 NWIS-only wells stacked into ONE thin band below them
    (Annette 2026-12-01: same x-axis, NWIS wells layered and numbered so they take little space).
    Band shade = NWIS-only wells measured that year; number = NWIS-only wells measured in that decade."""
    from matplotlib.colors import LinearSegmentedColormap, PowerNorm
    cmap = ListedColormap(['white', RESTORED, BOTH, S.NWIS])
    nr = len(rows_r)
    ax.pcolormesh(np.arange(Y0, Y1 + 2), np.arange(nr + 1), restored_rows(), cmap=cmap, vmin=-0.5, vmax=3.5,
                  rasterized=True)
    nwis_only = M[nr:] == 3
    cnt = nwis_only.sum(axis=0).astype(float)
    grey = LinearSegmentedColormap.from_list('g', ['#E3E3E3', '#5E5E5E'])
    grey.set_bad('white')
    y_b = nr + 2                                                   # small white gap above the band
    ax.pcolormesh(np.arange(Y0, Y1 + 2), [y_b, y_b + band], np.ma.masked_equal(cnt, 0)[None, :], cmap=grey,
                  norm=PowerNorm(0.5, vmin=1, vmax=cnt.max()), rasterized=True)
    ax.add_patch(plt.Rectangle((Y0, y_b), Y1 + 1 - Y0, band, fill=False, lw=S.LW_MIN * 0.6, ec='0.4'))
    dec = {}
    for d in range(1910, 1980, 10):
        lo, hi = max(d, Y0), min(d + 9, Y1)
        k = int(nwis_only[:, lo - Y0: hi - Y0 + 1].any(axis=1).sum())
        if k:
            dec[d] = k
            yrs = [y for y in range(lo, hi + 1) if cnt[y - Y0] > 0]
            x = (min(yrs) + max(yrs) + 1) / 2 if k < 10 else d + 5
            ax.text(x, y_b + band / 2, str(k), ha='center', va='center', fontsize=S.SMALL,
                    path_effects=[pe.withStroke(linewidth=1.5, foreground='white')])
    print('NWIS-only wells per decade (band numbers):', dec)
    ax.set_ylim(y_b + band, 0)
    ax.set_xlim(Y0, Y1 + 1)
    ax.set_yticks([nr / 2, y_b + band / 2], [f'Restored\nwells\n({nr})', f'NWIS-only\nwells ({len(rows_n)})'])
    ax.tick_params(axis='y', length=0)
    ax.set_xticks(range(1920, 1981, 10))
    ax.set_xlabel('Year')
    ax.spines[['top', 'right']].set_visible(False)
    title(ax, 'Wells with water-level readings, by year', letter)
    return [Patch(color=RESTORED, label='Restored, not in NWIS'), Patch(color=BOTH, label='Restored, also in NWIS'),
            Patch(facecolor='#9a9a9a', edgecolor='0.4', lw=S.LW_MIN * 0.6,
                  label='NWIS-only wells, stacked (n = wells per decade)')]


def draw_change(ax, letter):
    area.plot(ax=ax, color='#f2f2f0', edgecolor='#9e9e9e', linewidth=S.LW_MIN)
    ax.set_xlim(ch.lon.min() - 0.03, ch.lon.max() + 0.03)
    ax.set_ylim(ch.lat.min() - 0.03, ch.lat.max() + 0.03)
    lim = np.ceil(ch.change.abs().max())
    sc = ax.scatter(ch.lon, ch.lat, c=ch.change, cmap='RdBu_r', norm=TwoSlopeNorm(0, -lim, lim), s=26,
                    edgecolors='0.3', linewidths=0.4, zorder=6)
    # count only the NWIS wells inside the map extent (Annette 2026-12-01: legend said 16, 12 are visible)
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    nv = nw31[nw31.dec_long_va.between(x0, x1) & nw31.dec_lat_va.between(y0, y1)]
    print(f'panel b NWIS squares: {len(nv)} inside the map of {len(nw31)} in the subbasins')
    ax.scatter(nv.dec_long_va, nv.dec_lat_va, s=70, marker='s', facecolor='none', edgecolor='black',
               linewidths=S.LW_MIN, zorder=7)
    map_axes(ax)
    S.scalebar(ax, 5, 38.4, loc=(0.04, 0.92))
    title(ax, f'Water-level change at {len(ch)} restored wells', letter)
    global CHANGE_HANDLES
    CHANGE_HANDLES = [Line2D([], [], marker='o', mfc='white', mec='0.3', lw=0, ms=4.5,
                              label=f'Restored well ({len(ch)})'),
                       Line2D([], [], marker='s', mfc='none', mec='black', lw=0, ms=4.5,
                              label=f'NWIS well with readings in both periods ({len(nv)})')]   # drawn below the colour bar (inside the map it hid 4/1E-5F1, Annette 2026-12-01)
    return sc


def change_colorbar(fig, sc, pc):
    """Blue = shallower (water level rose), red = deeper (water level fell); ends labelled (Annette 2026-12-01)."""
    cax = fig.add_axes([pc.x0, pc.y0 - 0.06, pc.width, 0.018])
    cb = fig.colorbar(sc, cax=cax, orientation='horizontal')
    cb.set_label(f'Change in depth to water, {yy(EARLY)} vs. {yy(LATE)} (ft)', fontsize=S.SMALL)
    cb.ax.tick_params(labelsize=S.SMALL)
    for x, t, c, ha_ in ((0, 'Shallower', '#2166AC', 'left'), (1, 'Deeper', '#B2182B', 'right')):
        cax.text(x, 1.35, t, transform=cax.transAxes, ha=ha_, va='bottom', fontsize=S.SMALL, color=c,
                 fontweight='bold')
    fig.legend(handles=CHANGE_HANDLES, loc='upper left', bbox_to_anchor=(pc.x0 - 0.01, pc.y0 - 0.125),
               fontsize=S.SMALL, frameon=False, handletextpad=0.4)
    return cb


def save(fig, name):
    if TAG and name != 'fig5_solano_coverage_change_band':
        return                                      # other periods: band figure only
    name += TAG
    # only the paper figure goes in manuscript/figures; the other versions are archived drafts (Annette 2026-12-01)
    out = FIG if name == 'fig5_solano_coverage_change_band' else FIG / 'archived/fig5_drafts_2026-12-01'
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'{name}.{ext}', dpi=400)
    print('saved', out / f'{name}.png')


# ---- 1: map + coverage
fig = plt.figure(figsize=(S.WIDTH, 4.6))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.22)
ax = fig.add_subplot(gs[0, 0])
ha = draw_map(ax, 'a')
axb = fig.add_subplot(gs[0, 1])
hb = draw_coverage(axb, 'b')
fig.subplots_adjust(left=0.035, right=0.98, top=0.95, bottom=0.22)
fig.canvas.draw()
m = ax.get_position()
p = axb.get_position()
axb.set_position([p.x0 + 0.03, m.y0, p.width - 0.03, m.height])
ax.legend(handles=ha, loc='upper left', bbox_to_anchor=(-0.02, -0.005), fontsize=S.SMALL, frameon=False,
          handletextpad=0.2)
fig.legend(handles=hb, loc='upper left', bbox_to_anchor=(axb.get_position().x0 - 0.02, m.y0 - 0.06),
           fontsize=S.SMALL, frameon=False, handlelength=1.4, handletextpad=0.4)
save(fig, 'fig5_solano_coverage')
plt.close(fig)

# ---- 2: coverage + change
fig = plt.figure(figsize=(S.WIDTH, 4.6))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.12)
axa = fig.add_subplot(gs[0, 0])
axs = fig.add_subplot(gs[0, 0])
ha = draw_coverage_strip(axa, axs, 'a')
axc = fig.add_subplot(gs[0, 1])
sc = draw_change(axc, 'b')
fig.subplots_adjust(left=0.08, right=0.98, top=0.95, bottom=0.22)
fig.canvas.draw()
pc = axc.get_position()
pa = axa.get_position()
STRIP, GAP = 0.2, 0.025                                         # strip share of the map height; gap (fig units)
hs = (pc.height - GAP) * STRIP
axs.set_position([pa.x0, pc.y0, pa.width, hs])                  # grid + strip together as tall as the map
axa.set_position([pa.x0, pc.y0 + hs + GAP, pa.width, pc.height - hs - GAP])
change_colorbar(fig, sc, pc)
fig.legend(handles=ha, loc='upper left', bbox_to_anchor=(pa.x0 - 0.02, pc.y0 - 0.06), ncol=1,
           fontsize=S.SMALL, frameon=False, handlelength=1.4, handletextpad=0.4, columnspacing=1.0)
save(fig, 'fig5_solano_coverage_change')
plt.close(fig)

# ---- 3: coverage (NWIS-only wells stacked into one band) + change
fig = plt.figure(figsize=(S.WIDTH, 4.6))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.12)
axa = fig.add_subplot(gs[0, 0])
ha = draw_coverage_band(axa, 'a')
axc = fig.add_subplot(gs[0, 1])
sc = draw_change(axc, 'b')
fig.subplots_adjust(left=0.1, right=0.98, top=0.95, bottom=0.22)
fig.canvas.draw()
pc = axc.get_position()
pa = axa.get_position()
axa.set_position([pa.x0, pc.y0, pa.width, pc.height])
change_colorbar(fig, sc, pc)
fig.legend(handles=ha, loc='upper left', bbox_to_anchor=(pa.x0 - 0.06, pc.y0 - 0.06), ncol=1,
           fontsize=S.SMALL, frameon=False, handlelength=1.4, handletextpad=0.4)
save(fig, 'fig5_solano_coverage_change_band')
