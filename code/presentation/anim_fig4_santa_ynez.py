"""
Animated Figure 4 for slides: Santa Ynez River. One shared timeline, 1902-1979:
  top    = watershed map, static (all restored and NWIS sites; Annette 2026-12-02)
  bottom = Gibraltar Dam annual mean discharge drawn up to that year; dam lines appear in 1920 / 1930
Same sites and data as the paper figure (code/04_vignettes/santa_ynez/fig_santa_ynez.py, which cannot
be imported without re-running it, so its layer loading is repeated here; gibraltar_plot.py is imported).
Output: manuscript/presentation/fig4_santa_ynez.gif
"""
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
from matplotlib.lines import Line2D

import anim_common as C
from anim_common import ROOT
import fig_style as S
from site_activity import load_records, nwis_table, all_nwis_coords, restored_sites, CAP

sys.path.insert(0, str(ROOT / 'code/04_vignettes/santa_ynez'))
import gibraltar_plot as GP  # noqa: E402

A = ROOT / 'data/analysis'
SP = A / 'spatial'
GDB = SP / 'lakes/chap2map.gdb'

ws = gpd.read_file(SP / 'santaynezhuc8/santaynez.shp').to_crs('EPSG:4326')
rivers = gpd.read_file(GDB, layer='StreamsandRivers_Clip').to_crs('EPSG:4326')
layers = [l for l, _ in pyogrio.list_layers(GDB)]
lake_layer = [l for l in layers if 'lake' in l.lower() or 'wetland' in l.lower()][0]
lakes = gpd.clip(gpd.read_file(GDB, layer=lake_layer).to_crs('EPSG:4326'), ws)
county = gpd.read_file(SP / 'ca_counties/tl_2023_us_county.shp')
county = county[(county.STATEFP == '06') & (county.GEOID != '06083')].to_crs('EPSG:4326')
county = gpd.GeoDataFrame(pd.concat([county[['geometry']], gpd.read_file(
    SP / 'sb_county_shapefile/sb_county_shp.shp').to_crs('EPSG:4326')[['geometry']]]), geometry='geometry',
    crs='EPSG:4326')


def in_ws(df, lat, lon):
    g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df[lon], df[lat]), crs='EPSG:4326')
    return gpd.sjoin(g, ws[['geometry']], how='inner', predicate='within').drop(columns='index_right')


csv = 'ca_stream_sites_expanded.csv'
sites = in_ws(restored_sites(load_records(), 'Stream Discharge', all_nwis_coords(csv), 'site_B1').reset_index(),
              'lat', 'lon')
nwis = in_ws(nwis_table(csv).reset_index(), 'dec_lat_va', 'dec_long_va')
print(f'restored sites {len(sites)} (paper figure: 92), NWIS sites {len(nwis)}')
gib = nwis.set_index('site_no').loc['11123000']
series = pd.read_csv(A / 'santa_ynez/gibraltar_annual.csv')
rest = pd.read_csv(A / 'santa_ynez/gibraltar_restored_monthly.csv')

# ---------------------------------------------------------------- layout
C.apply()
fig = C.new_figure()
minx, miny, maxx, maxy = ws.total_bounds
axm = fig.add_axes([0.10, 0.45, 0.62, 0.47])   # same width as the discharge axes below (Annette 2026-12-02)
axb = fig.add_axes([0.10, 0.10, 0.62, 0.30])
fig.text(0.04, 0.94, 'Santa Ynez River: restored and NWIS stream records', fontsize=C.TITLE, fontweight='bold')

county.plot(ax=axm, color='#f2f2f0', edgecolor='#bdbdbd', linewidth=1.0)
ws.plot(ax=axm, color='#f9f9f8', linewidth=0, zorder=1.5)
orders = sorted(rivers.StreamOrderEdit.dropna().unique())
greens = ['#dfe6dc', '#c9d8c4', '#a3c29b', '#7fae77', '#5e9a57'][:len(orders)]
widths = [0.4, 0.6, 1.0, 1.5, 2.0][:len(orders)]
for o, c, lw in zip(orders, greens, widths):
    rivers[rivers.StreamOrderEdit == o].plot(ax=axm, color=c, linewidth=lw, zorder=2)
if not lakes.empty:
    lakes.plot(ax=axm, color='#9fd8ef', linewidth=0, zorder=3)
ws.boundary.plot(ax=axm, color='black', linewidth=1.2, zorder=4)
axm.set_xlim(minx - 0.03, maxx + 0.03)
axm.set_ylim(miny - 0.03, maxy + 0.03)
axm.set_aspect(1 / np.cos(np.radians(34.6)))
axm.set_xticks([]); axm.set_yticks([])
S.scalebar(axm, 10, 34.6, loc=(0.04, 0.08))
for t in axm.texts:
    t.set_fontsize(14)
EDGE = dict(edgecolors='white', linewidths=0.6)
# map is static (Annette 2026-12-02): all sites drawn once; NWIS squares larger, behind the restored circles
axm.scatter(sites.lon, sites.lat, s=60, color=C.RESTORED, alpha=0.75, zorder=8, **EDGE)
axm.scatter(nwis.dec_long_va, nwis.dec_lat_va, s=190, marker='s', color=C.NWIS_DARK, alpha=0.75, zorder=7, **EDGE)
axm.scatter([gib.dec_long_va], [gib.dec_lat_va], s=320, marker='*', color='white', edgecolor='black',
            linewidths=1.2, zorder=9)
axm.annotate('Gibraltar Dam gauge', (gib.dec_long_va, gib.dec_lat_va), xytext=(-30, 45),
             textcoords='offset points', fontsize=14, arrowprops=dict(arrowstyle='-', lw=1.2),
             bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.85), zorder=10)
year_lbl = fig.text(0.97, 0.94, '', fontsize=C.BIG, fontweight='bold', ha='right')
leg_ax = fig.add_axes([0.76, 0.47, 0.22, 0.45]); leg_ax.set_axis_off()


def map_legend(nr, nn):
    leg_ax.clear(); leg_ax.set_axis_off()
    h = [Line2D([], [], marker='o', color=C.RESTORED, alpha=0.75, lw=0, ms=9, label=f'Restored site ({nr})'),
         Line2D([], [], marker='s', color=C.NWIS_DARK, alpha=0.75, lw=0, ms=13, label=f'NWIS site ({nn})'),
         Line2D([], [], marker='*', color='white', mec='black', lw=0, ms=15, label='Gibraltar Dam gauge')]
    leg_ax.legend(handles=h, loc='upper left', fontsize=15, labelspacing=0.9)


# legend for the flow panel (fixed)
hb = [Line2D([], [], color=GP.NW, marker='s', ms=5, lw=1.2, label='NWIS'),
      Line2D([], [], color=GP.RS, marker='o', ms=6, lw=1.5, label='Restored, not in NWIS'),
      Line2D([], [], color=GP.BOTH, marker='x', ms=7, mew=1.5, lw=0, label='Restored, also in NWIS'),
      Line2D([], [], color='0.4', marker='v', ms=6, lw=0, label='Zero flow for the year')]
fig.legend(handles=hb, loc='upper left', bbox_to_anchor=(0.75, 0.40), fontsize=14, labelspacing=0.8)


def draw_flow(year):
    axb.clear()
    s = series[series.wy <= year]
    for src in ['NWIS 11122000 (above dam)', 'NWIS 11123000 (below dam)']:
        t = s[s.src == src]
        GP._draw(axb, t[t.complete.astype(bool)], GP.NW, 4, 1.2, marker='s')
        GP._draw(axb, t[~t.complete.astype(bool)], GP.NW, 4, 1.2, open_marker=True, marker='s')
    GP._draw(axb, s[s.src == 'Restored'], GP.RS, 5, 1.6)
    ov = rest[((rest.water_year <= 1918) | (rest.water_year >= 1934)) & (rest.water_year <= year)]
    ov = ov.dropna(subset=['annual_cfs'])
    axb.plot(ov.water_year, ov.annual_cfs.clip(lower=GP.FLOOR), 'x', color=GP.BOTH, ms=6, mew=1.5)
    for yr, lab, ha, dx in ((GP.GIBRALTAR_DAM, 'Gibraltar Dam\n1920', 'right', -0.5),
                            (GP.JUNCAL_DAM, 'Juncal Dam\n(upstream) 1930', 'left', 0.5)):
        if year >= yr:
            x = yr - 0.5 if ha == 'right' else yr + 0.5
            axb.axvline(x, color='0.35', lw=1.3, ls='--')
            axb.text(x + dx, 9000, lab, fontsize=13, va='top', ha=ha, color='0.35')
    axb.axvline(year + 0.5, color='0.75', lw=1.0)
    axb.set_yscale('log')
    axb.set_ylim(GP.FLOOR, 10000)
    axb.set_xlim(1902, 1980)
    axb.set_xlabel('Water year')
    axb.set_ylabel('Annual mean\ndischarge (cfs)')
    axb.spines[['top', 'right']].set_visible(False)
    axb.grid(axis='y', alpha=0.25)
    axb.set_title('Gibraltar Dam gauge, annual mean flow', loc='left', fontsize=17)


gif = C.GifWriter(fig)
gif.mp4 = True                                   # also write an MP4 (Annette 2026-12-02)
YEARS = list(range(1902, CAP + 1))
map_legend(len(sites), len(nwis))
for i, y in enumerate(YEARS):
    year_lbl.set_text(str(y))
    draw_flow(y)
    hold = 1200 if y in (GP.GIBRALTAR_DAM, GP.JUNCAL_DAM, 1933) else 110
    gif.add(1500 if i == 0 else hold)
year_lbl.set_text('1902-1979')
gif.add(6000)
gif.save('fig4_santa_ynez')
