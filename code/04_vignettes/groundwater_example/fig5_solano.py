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
FIG = ROOT / 'manuscript/figures/archived/fig5_drafts_2026-12-01'   # superseded by fig5_solano_coverage.py (Annette 2026-12-01)
# Figure 3 scheme in all figures (Annette 2026-11-19, fig_style.py): restored blue, NWIS grey, both gold
RESTORED, NWIS_C, NWIS_LIGHT, BOTH, STAR = S.RESTORED, S.NWIS_DARK, '#C4C4C4', S.BOTH, 'white'
S.apply()

w = pd.read_csv(G / 'solano_wsp1464_wells_located.csv')
rd = pd.read_csv(G / 'solano_wsp1464_readings.csv', parse_dates=['date'])
rd['static'] = rd.footnote.isna() & rd.depth_ft.notna() & rd.note.isna()
# digitizing errors (Annette 2026-11-28): a footnote number merged into the value ("4739.70" for footnote 47 + 39.70,
# "741.12"). Drop readings > 100 ft that are more than 3x the well's median of static readings.
_wmed = rd[rd.static].groupby('well').depth_ft.median()
rd['merged_error'] = (rd.depth_ft > 100) & (rd.depth_ft > 3 * rd.well.map(_wmed))
print('readings dropped as merged-footnote errors:', int((rd.static & rd.merged_error).sum()),
      rd.loc[rd.static & rd.merged_error, ['well', 'raw_value']].values.tolist())
rd['static'] = rd.static & ~rd.merged_error
# --all-readings (Annette 2026-11-28): also plot readings with a footnote or a value whose tenths digit may be
# lost ('25.'); readings with no number (82 in the Putah area) still cannot be plotted. Draft output.
ALL = '--all-readings' in sys.argv
rd['added'] = False
if ALL:
    rd['added'] = rd.depth_ft.notna() & ~rd.static
    rd['static'] = rd.depth_ft.notna()
    print('all readings: added', int(rd.added.sum()), 'footnoted/truncated readings')
# --panel-b coverage | change (Annette 2026-11-28, drafts): alternative panel b designs
PANEL_B = sys.argv[sys.argv.index('--panel-b') + 1] if '--panel-b' in sys.argv else 'well'
NAME = 'fig5_solano' + ('_all_readings' if ALL else '') + ('' if PANEL_B == 'well' else f'_{PANEL_B}')

b = gpd.read_file(A / 'spatial/sgma/sgma_2019_basin_prioritization.geojson')
b['geometry'] = b.geometry.make_valid().buffer(0)
b = b.to_crs('EPSG:4326')
wg = gpd.GeoDataFrame(w, geometry=gpd.points_from_xy(w.lon, w.lat), crs='EPSG:4326')
wg = gpd.sjoin(wg, b[['Basin_Subbasin_Number', 'geometry']], how='left', predicate='within')
area = b[b.Basin_Subbasin_Number.isin(wg.Basin_Subbasin_Number.dropna().unique())]

# Map shows WSP 1464 wells only (Annette 2026-11-28: other reports' sites removed again; tighter extent).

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
    ax.text(0, 1, letter + '.', fontsize=S.LETTER, fontweight='bold', ha='right', va='baseline',
            transform=offset_copy(ax.transAxes, fig=ax.figure, x=-4, y=TPAD, units='points'))


fig = plt.figure(figsize=(S.WIDTH, 4.6))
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
SITE15, RADIUS_KM = '383248121505501', 10
# 10 km circle around the featured well (Annette 2026-11-28)
_c = gpd.GeoSeries(gpd.points_from_xy([p15.lon], [p15.lat]), crs='EPSG:4326').to_crs(3310).buffer(RADIUS_KM * 1000)
_c.to_crs('EPSG:4326').boundary.plot(ax=ax, color='black', linewidth=S.LW_MIN, linestyle='--', zorder=8)
ax.scatter([p15.lon], [p15.lat], s=90, marker='*', color=STAR, edgecolor='black', linewidths=S.LW_MIN, zorder=9)
ax.annotate('8/1E-15B1', (p15.lon, p15.lat), xytext=(6, 4), textcoords='offset points', fontsize=S.SMALL,
            path_effects=HALO, zorder=10)
ax.set_aspect(1 / np.cos(np.radians(38.4)))
ax.set_xticks([])
ax.set_yticks([])
S.scalebar(ax, 10, 38.4, loc=(0.04, 0.92))
ax.legend(handles=[Line2D([], [], marker='o', color=RESTORED, alpha=PT_ALPHA, lw=0, ms=4.5,
                          label=f'Restored wells, WSP 1464, 1918-1955 ({len(w)})'),
                   Line2D([], [], marker='s', color=NWIS_C, alpha=PT_ALPHA, lw=0, ms=4.5,
                          label=f'NWIS wells, reading before 1950 ({len(early)})'),
                   Line2D([], [], marker='s', mfc='none', mec=NWIS_LIGHT, lw=0, ms=4,
                          label=f'NWIS wells, readings 1950-79 ({len(late)})'),
                   Line2D([], [], marker='*', color=STAR, mec='black', lw=0, ms=8, label='Well 8/1E-15B1 (b)'),
                   Line2D([], [], color='black', lw=S.LW_MIN, ls='--', label=f'{RADIUS_KM} km around 8/1E-15B1')],
          loc='upper left', bbox_to_anchor=(-0.02, -0.005), fontsize=S.SMALL, frameon=False, ncol=1,
          columnspacing=0.5, handletextpad=0.2)
title(ax, 'Solano County basins (DWR Bulletin 118)', 'a')

# b (Annette 2026-11-28): the whole 1929-1979 record of well 8/1E-15B1 -- NWIS readings as held in NWIS; restored
# readings as printed (WSP 1464 1931-51 and the data books 1961-77; well_15b1_restored.py), split into restored
# dates not in NWIS and restored dates also in NWIS (no datum adjustment; the offset is explained in the caption).
# Behind it: median and 25-75th percentile of the annual mean depth of the OTHER restored wells within 10 km
# (WSP 1464 static readings; years with >= 5 wells). Strip: wells measured per year within 10 km.
nw = fetch(SITE15)
nw['date'] = pd.to_datetime(nw.time.str[:10])
nw = nw[nw.qualifier.astype(str).str.contains('Static') & (nw.date.dt.year <= 1979)].sort_values('date')
r15 = pd.read_csv(G / 'well_15b1_restored_readings.csv', parse_dates=['date'])
in_nw = r15.date.isin(nw.date)
_wk = gpd.GeoDataFrame(w, geometry=gpd.points_from_xy(w.lon, w.lat), crs='EPSG:4326').to_crs(3310)
_p15 = _wk[_wk.well == '8/1E-15B1'].geometry.iloc[0]
near = w[(_wk.distance(_p15).values <= RADIUS_KM * 1000)]
others = near[near.well != '8/1E-15B1']
# Option A (Annette 2026-11-28): only wells measured in BOTH periods (1931-42 and 1947-51), so the median is not
# shifted by the deeper-water wells the USGS added in 1948-51
_st = rd[rd.well.isin(others.well) & rd.static]
_both = set(_st[_st.year.between(1931, 1942)].well) & set(_st[_st.year.between(1947, 1951)].well)
pn = _st[_st.well.isin(_both)]
print(f'median wells: {len(_both)} measured in both periods (of {_st.well.nunique()} within {RADIUS_KM} km)')
ann = pn.groupby(['well', 'year']).depth_ft.mean().reset_index()
YEARS = range(1929, 1980)
yr = ann.groupby('year').depth_ft.agg(med='median', q1=lambda x: x.quantile(.25), q3=lambda x: x.quantile(.75),
                                      n='size').reindex(YEARS)
MIN_WELLS = 5

# wells measured per year within 10 km: restored (WSP 1464 wells + data-book wells, one key per well) vs NWIS
keys = []
for wl, y in rd[rd.well.isin(near.well) & rd.depth_ft.notna()][['well', 'year']].drop_duplicates().itertuples(index=False):
    keys.append((SITE15 if wl == '8/1E-15B1' else wl, y))
_pl = pd.read_csv(ROOT / 'data/catalog/restored_metadata_per_location.csv', low_memory=False,
                  usecols=['doc_id', 'water_type', 'latitude', 'longitude', 'year_start', 'year_end', 'variables',
                           'nwis_site_no', 'location'], dtype={'nwis_site_no': str})
_pl = _pl[(_pl.doc_id != 2809) & (_pl.water_type == 'Groundwater') & _pl.latitude.notna() & _pl.year_start.notna()
          & _pl.variables.fillna('').str.contains('water_level')]
_pg = gpd.GeoDataFrame(_pl, geometry=gpd.points_from_xy(_pl.longitude, _pl.latitude), crs='EPSG:4326').to_crs(3310)
_d = _pg.distance(_p15).values
_pl = _pl[_d <= RADIUS_KM * 1000].assign(km=_d[_d <= RADIUS_KM * 1000] / 1000)
for r_ in _pl.itertuples():
    # rows within 0.2 km of 15B1 are 15B1 (the books print slightly different coordinates); fixes a double count
    k = SITE15 if r_.km <= 0.2 else (str(r_.nwis_site_no).replace('.0', '') if pd.notna(r_.nwis_site_no)
                                     else f'{r_.latitude:.5f},{r_.longitude:.5f}')
    keys += [(k, y) for y in range(int(r_.year_start), int(r_.year_end) + 1)]
rwells = pd.DataFrame(keys, columns=['k', 'year']).drop_duplicates().groupby('year').k.nunique().reindex(YEARS, fill_value=0)
n3310 = gpd.GeoSeries(gpd.points_from_xy(n.dec_long_va, n.dec_lat_va), crs='EPSG:4326').to_crs(3310)
nin = set(n.site_no[(n3310.distance(_p15) <= RADIUS_KM * 1000).values])
nyp = pd.read_csv(A / 'nwis_sites/nwis_years_gw.csv', dtype={'site_no': str})
nwells = nyp[nyp.site_no.isin(nin) & nyp.year.between(1929, 1979)].groupby('year').site_no.nunique() \
    .reindex(YEARS, fill_value=0)

sub = gs[0, 1].subgridspec(2, 1, height_ratios=[3.0, 1.0], hspace=0.1)
axc = fig.add_subplot(sub[0])
# Median of nearby wells dropped (Annette 2026-11-28): wells of different depths/aquifers are not comparable.
SHOW_MEDIAN = False
yy = yr[yr.n >= MIN_WELLS]
if SHOW_MEDIAN:
    for _, seg in yy.groupby((yy.index.to_series().diff() != 1).cumsum()):
        axc.fill_between(seg.index, seg.q1, seg.q3, color=RESTORED, alpha=0.15, lw=0, zorder=1)
        axc.plot(seg.index, seg.med, '-', color=RESTORED, lw=1.0, alpha=0.6, zorder=2)
_nx = nw.date.dt.year + (nw.date.dt.dayofyear - 0.5) / 365.25
for _, _seg in nw.assign(x=_nx).groupby((_nx.diff() > 2).cumsum()):   # no line across real gaps (1942-48)
    axc.plot(_seg.x, _seg.value, '-', color=S.NWIS, lw=0.6, zorder=3)
axc.plot(nw.date.dt.year + (nw.date.dt.dayofyear - 0.5) / 365.25, nw.value, 's', color=NWIS_C, ms=1.8, alpha=0.7,
         mew=0, zorder=3)   # 70% opacity (2026-11-28): long record is dense
_x = r15.date.dt.year + (r15.date.dt.dayofyear - 0.5) / 365.25
axc.plot(_x[~in_nw], r15.depth_ft[~in_nw], 'o', color=RESTORED, ms=2.6, alpha=0.7, mew=0, zorder=7)   # on top
_late = r15.date.dt.year >= 1960
axc.plot(_x[in_nw & ~_late], r15.depth_ft[in_nw & ~_late], 'x', color=BOTH, ms=3.0, mew=0.9, zorder=4)
axc.plot(_x[in_nw & _late], r15.depth_ft[in_nw & _late], 'x', color=BOTH, ms=3.0, mew=0.9, alpha=0.7, zorder=4)
axc.invert_yaxis()
axc.spines[['top', 'right']].set_visible(False)
axc.grid(axis='y', color=S.GRID, lw=S.LW_MIN)
axc.set_xlim(1928.5, 1980)
axc.tick_params(labelbottom=False)
axc.set_ylabel('Depth to water (ft below land surface)')
hb = ([Line2D([], [], color=NWIS_C, marker='s', ms=2.5, lw=0.6, alpha=0.7, label=f'8/1E-15B1: NWIS ({len(nw)})'),
                    Line2D([], [], color=RESTORED, marker='o', ms=3, lw=0, alpha=0.7,
                           label=f'8/1E-15B1: restored, not in NWIS ({(~in_nw).sum()})'),
                    Line2D([], [], color=BOTH, marker='x', ms=3.5, mew=0.9, lw=0,
                           label=f'8/1E-15B1: restored, also in NWIS ({in_nw.sum()})')]
      + ([Line2D([], [], color=RESTORED, lw=1.0, alpha=0.6,
                 label=f'Median of {pn.well.nunique()} restored wells within {RADIUS_KM} km'),
          plt.Rectangle((0, 0), 1, 1, color=RESTORED, alpha=0.15, label='25th-75th percentile')] if SHOW_MEDIAN else []))
# legend placed below panel b after the panels are positioned (it covered the data inside the axes)
title(axc, 'Well 8/1E-15B1, 1929-1979', 'b')

axn = fig.add_subplot(sub[1], sharex=axc)
x = np.array(list(YEARS))
axn.bar(x - 0.2, rwells.values, 0.4, color=RESTORED, lw=0, label='Restored')
axn.bar(x + 0.2, nwells.values, 0.4, color=S.NWIS, lw=0, label='NWIS')
axn.set_ylabel('Wells measured\n(within 10 km)')
axn.spines[['top', 'right']].set_visible(False)
axn.set_xticks(range(1930, 1981, 10))
axn.legend(fontsize=S.SMALL, frameon=False, loc='upper right', ncol=2, bbox_to_anchor=(1.0, 1.15),
           handlelength=1.2, columnspacing=1.0)
print('restored wells within 10 km per year:', {k: v for k, v in rwells.items() if v})
print('NWIS wells within 10 km per year:', {k: v for k, v in nwells.items() if v})
print('median by year (n wells, median, p25, p75):', yr.dropna().round(1).to_dict('index'))
print(f'15B1: NWIS {len(nw)}, restored {len(r15)} (not in NWIS {(~in_nw).sum()}); median years plotted: {list(yy.index)}')

# panel a: restored wells from the water-data books used in panel b (within 10 km, other than 15B1), Annette 2026-11-28
# (same blue circle as the other restored wells; sources are given in the caption, Annette 2026-11-28)
_bk = _pl[_pl.km > 0.2].drop_duplicates(['latitude', 'longitude'])
ax.scatter(_bk.longitude, _bk.latitude, s=14, color=RESTORED, alpha=PT_ALPHA, linewidths=0, zorder=6)
_leg = ax.get_legend()
_leg.get_texts()[0].set_text(f'Restored wells ({len(w) + len(_bk)})')
print('data-book wells on map:', _bk[['location', 'year_start', 'year_end', 'km']].to_string(index=False))


# ================================================================ alternative panel b designs (drafts)
if PANEL_B in ('coverage', 'change'):
    fig.delaxes(axc)
    fig.delaxes(axn)
    axb = fig.add_subplot(gs[0, 1])

if PANEL_B == 'coverage':
    # Option 1: one row per well within 10 km of 15B1, one column per year 1929-1979; colour = which source has
    # readings that year (restored only / both / NWIS only). Restored: WSP 1464 readings (any value) + the
    # data-book readings; NWIS: years with water-level measurements (nwis_years_gw.csv).
    import re as _re
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    def _nm(well):
        m_ = _re.match(r'(\d+)/(\d+)([EW])-(\d+)([A-R])(\d+)$', well)
        if not m_:
            return None
        t_, r__, d_, s_, q_, k_ = m_.groups()
        return f'{int(t_):03d}N{int(r__):03d}{d_}{int(s_):02d}{q_}{int(k_):03d}M'
    st_nm = n.set_index('site_no').station_nm
    site_of = {}
    for wl in near.well:
        hits = st_nm[st_nm == _nm(wl)]
        if len(hits):
            site_of[wl] = hits.index[0]
    site_of['8/1E-15B1'] = SITE15
    rec = []                                                      # (row key, year, source)
    for wl, y in rd[rd.well.isin(near.well) & rd.depth_ft.notna() & ~rd.merged_error][['well', 'year']] \
            .drop_duplicates().itertuples(index=False):
        rec.append((wl, int(y), 'R'))
    rec += [('8/1E-15B1', int(y), 'R') for y in r15.date.dt.year.unique()]
    for r_ in _bk.itertuples():
        rec += [(r_.location.replace('8N/', '8/'), y, 'R') for y in range(int(r_.year_start), int(r_.year_end) + 1)]
    inv = {v: k for k, v in site_of.items()}
    for r_ in nyp[nyp.site_no.isin(nin) & nyp.year.between(1929, 1979)][['site_no', 'year']].itertuples(index=False):
        key = inv.get(r_.site_no)
        if key is None:
            for k_ in (rr_.replace('8N/', '8/') for rr_ in _bk.location):   # data-book well = an NWIS site?
                if _nm(k_) == st_nm.get(r_.site_no):
                    key = k_
        rec.append((key if key else f'NWIS {st_nm.get(r_.site_no, r_.site_no)}', int(r_.year), 'N'))
    cov = pd.DataFrame(rec, columns=['row', 'year', 'src']).drop_duplicates()
    cell = cov.groupby(['row', 'year']).src.agg(lambda x: 2 if set(x) == {'R', 'N'} else (1 if 'R' in set(x) else 3))
    has_r = set(cov[cov.src == 'R'].row)
    first = cov.groupby('row').year.min()
    rows_r = sorted(has_r, key=lambda k: (first[k], k))
    rows_n = sorted(set(cov.row) - has_r, key=lambda k: (first[k], k))
    order = rows_r + rows_n
    M = np.zeros((len(order), len(YEARS)))
    idx = {k: i for i, k in enumerate(order)}
    for (k, y), v in cell.items():
        M[idx[k], y - YEARS[0]] = v
    cmap = ListedColormap(['white', RESTORED, BOTH, S.NWIS])
    axb.pcolormesh(np.arange(YEARS[0], YEARS[-1] + 2), np.arange(len(order) + 1), M, cmap=cmap, vmin=-0.5, vmax=3.5)
    axb.axhline(len(rows_r), color='black', lw=S.LW_MIN)
    axb.set_ylim(len(order), 0)
    axb.set_xlim(YEARS[0], YEARS[-1] + 1)
    axb.set_yticks([len(rows_r) / 2, len(rows_r) + len(rows_n) / 2],
                   [f'Restored\nwells ({len(rows_r)})', f'NWIS-only\nwells ({len(rows_n)})'])
    axb.tick_params(axis='y', length=0)
    axb.set_xticks(range(1930, 1981, 10))
    axb.set_xlabel('Year')
    axb.spines[['top', 'right']].set_visible(False)
    title(axb, f'Wells with water-level readings within {RADIUS_KM} km of 8/1E-15B1', 'b')
    hb = [Patch(color=RESTORED, label='Restored only'), Patch(color=BOTH, label='Restored and NWIS'),
          Patch(color=S.NWIS, label='NWIS only')]
    print(f'coverage: {len(rows_r)} restored rows ({sum(1 for k in rows_r if k in site_of)} also NWIS sites), '
          f'{len(rows_n)} NWIS-only rows; well-years restored-only {(M == 1).sum()}, both {(M == 2).sum()}, '
          f'NWIS-only {(M == 3).sum()}')

elif PANEL_B == 'change':
    # Option 2: change in depth to water at each restored well read in BOTH 1931-42 and 1948-51 (each well against
    # itself, so wells of different depths/aquifers are not mixed): mean of annual means 1948-51 minus 1931-42.
    from matplotlib.colors import TwoSlopeNorm
    stt = rd[rd.static]
    ann_all = stt.groupby(['well', 'year']).depth_ft.mean().reset_index()
    e_ = ann_all[ann_all.year.between(1931, 1942)].groupby('well').depth_ft.mean()
    l_ = ann_all[ann_all.year.between(1948, 1951)].groupby('well').depth_ft.mean()
    # >= 2 readings in each period (a single early reading, e.g. 9/1E-28P2 1941 = 46.9 ft vs ~12 ft later, is not
    # a reliable baseline)
    _ne = stt[stt.year.between(1931, 1942)].groupby('well').size()
    _nl = stt[stt.year.between(1948, 1951)].groupby('well').size()
    _ok = set(_ne[_ne >= 2].index) & set(_nl[_nl >= 2].index)
    ch = (l_ - e_).dropna().rename('change').reset_index()
    print('change: wells dropped (<2 readings in a period):', sorted(set(ch.well) - _ok))
    ch = ch[ch.well.isin(_ok)].merge(w[['well', 'lat', 'lon']], on='well')
    area.plot(ax=axb, color='#f2f2f0', edgecolor='#9e9e9e', linewidth=S.LW_MIN)
    x0, y0_, x1, y1 = ch.lon.min(), ch.lat.min(), ch.lon.max(), ch.lat.max()
    axb.set_xlim(x0 - 0.03, x1 + 0.03)
    axb.set_ylim(y0_ - 0.03, y1 + 0.03)
    lim = np.ceil(ch.change.abs().max())
    sc_ = axb.scatter(ch.lon, ch.lat, c=ch.change, cmap='RdBu_r', norm=TwoSlopeNorm(0, -lim, lim), s=26,
                      edgecolors='0.3', linewidths=0.4, zorder=6)
    # NWIS wells with any reading 1931-1951 (what NWIS holds for this period)
    _nw31 = set(ny[ny.year.between(1931, 1951)].site_no)
    _g = ng[ng.site_no.isin(_nw31)]
    axb.scatter(_g.dec_long_va, _g.dec_lat_va, s=26, marker='s', facecolor='none', edgecolor='black',
                linewidths=S.LW_MIN, zorder=7)
    axb.scatter([p15.lon], [p15.lat], s=90, marker='*', color=STAR, edgecolor='black', linewidths=S.LW_MIN, zorder=9)
    axb.set_aspect(1 / np.cos(np.radians(38.4)))
    axb.set_xticks([])
    axb.set_yticks([])
    S.scalebar(axb, 5, 38.4, loc=(0.04, 0.92))
    _cax = fig.add_axes([0, 0, 0.1, 0.02])          # positioned after layout
    cb = fig.colorbar(sc_, cax=_cax, orientation='horizontal')
    cb.set_label('Change in depth to water, 1931-42 to 1948-51 (ft); positive = deeper', fontsize=S.SMALL)
    cb.ax.tick_params(labelsize=S.SMALL)
    title(axb, f'Water-level change at {len(ch)} restored wells', 'b')
    hb = [Line2D([], [], marker='o', color='0.6', mec='0.3', lw=0, ms=4.5, label='Restored well (colour = change)'),
          Line2D([], [], marker='s', mfc='none', mec='black', lw=0, ms=4.5,
                 label=f'NWIS wells with readings 1931-51 ({len(_g)})'),
          Line2D([], [], marker='*', color=STAR, mec='black', lw=0, ms=8, label='Well 8/1E-15B1')]
    print(f'change: {len(ch)} wells; median {ch.change.median():.1f} ft; deeper at {(ch.change > 0).sum()}, '
          f'shallower at {(ch.change < 0).sum()}; range {ch.change.min():.1f} to {ch.change.max():.1f}; '
          f'NWIS wells 1931-51 in basins: {len(_g)}')

fig.subplots_adjust(left=0.035, right=0.98, top=0.95, bottom=0.22)
# the map keeps its aspect, so its box is shorter than the gridspec cell: match panel b to the map's box
fig.canvas.draw()
m = ax.get_position()
gap, top_h = 0.035, 0.76
h = m.height - gap
if PANEL_B == 'well':
    for a_, y0, hh in ((axc, m.y0 + gap + h * (1 - top_h), h * top_h), (axn, m.y0, h * (1 - top_h))):
        pos = a_.get_position()
        a_.set_position([pos.x0, y0, pos.width, hh])
    _lx = axc.get_position().x0
elif PANEL_B == 'coverage':
    pos = axb.get_position()
    axb.set_position([pos.x0 + 0.03, m.y0, pos.width - 0.03, m.height])
    _lx = axb.get_position().x0
else:
    pos = axb.get_position()                        # top aligned with panel a; colorbar right under the map
    axb.set_position([pos.x0, m.y1 - pos.height, pos.width, pos.height])
    pos = axb.get_position()
    _cax.set_position([pos.x0, pos.y0 - 0.045, pos.width, 0.018])
    _lx = pos.x0
_ly = m.y0 - 0.045 if PANEL_B != 'change' else min(m.y0, axb.get_position().y0 - 0.045) - 0.085
if PANEL_B == 'change':   # legend inside the empty lower right of the change map (it ran off the page below)
    axb.legend(handles=hb, loc='lower right', fontsize=S.SMALL, frameon=True, framealpha=0.9, edgecolor='none',
               handletextpad=0.4)
    hb = []
fig.legend(handles=hb, loc='upper left', bbox_to_anchor=(_lx - 0.02, _ly),
           fontsize=S.SMALL, frameon=False, ncol=1, handlelength=1.4, handletextpad=0.4)
for ext in ('png', 'pdf'):
    fig.savefig(FIG / f'{NAME}.{ext}', dpi=400)
print('saved', FIG / f'{NAME}.png')
print(f'NWIS early {len(early)} late {len(late)}; nearby restored wells in median {pn.well.nunique()}')
