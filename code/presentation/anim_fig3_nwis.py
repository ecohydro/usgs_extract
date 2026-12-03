"""
Animated Figure 3 for slides, one GIF per water type (stream discharge, groundwater).
Left: active sites per decade, stacked (NWIS / restored at an NWIS site in decades without NWIS data /
restored, no NWIS site); one decade added per step. Right: HUC12 subwatersheds filling in through
that decade:
  grey  = an NWIS site there has data by this decade
  gold  = NWIS-site subwatershed where restored data cover a decade (up to now) NWIS has no data for
  blue  = restored data by this decade, subwatershed never has an NWIS site (<= 1979)
The last frame shows exactly the paper classes (fig3_nwis_comparison.py), and the script checks
its counts against data/analysis/fig3_stats.csv. Same sites and rules as the paper (site_activity.py,
site definition B, 1 km). The HUC12 helpers below repeat fig3_nwis_comparison.py (that script
cannot be imported without re-running it).
Output: manuscript/presentation/fig3_nwis_{stream,groundwater}.gif
"""
import geopandas as gpd
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

import anim_common as C
from anim_common import ROOT
import fig_style as S
from site_activity import load_records, nwis_table, all_nwis_coords, restored_sites

A = ROOT / 'data/analysis'
DECADES = list(range(1850, 1980, 10))

ca = gpd.read_file(A / 'spatial/ca_shapefile/ca_poly.shp').to_crs('EPSG:4326')
huc = gpd.read_file(A / 'spatial/ca_wbd/ca_huc12.geojson').to_crs('EPSG:4326')
for g_ in (ca, huc):
    g_['geometry'] = g_.geometry.make_valid()
huc_ca = gpd.clip(huc, ca)
# one patch per polygon part, so a facecolor array lines up with the drawn patches
parts = huc_ca[['huc12', 'geometry']].explode(index_parts=False)
parts = parts[parts.geom_type == 'Polygon'].reset_index(drop=True)


def huc_set(lat, lon):
    p = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lon, lat), crs='EPSG:4326')
    return set(gpd.sjoin(p, huc[['huc12', 'geometry']], how='inner', predicate='within').huc12)


def huc_of(lat, lon, index):
    p = gpd.GeoDataFrame({'k': index}, geometry=gpd.points_from_xy(lon, lat), crs='EPSG:4326')
    j = gpd.sjoin(p, huc[['huc12', 'geometry']], how='left', predicate='within')
    return j.drop_duplicates('k').set_index('k').huc12


def decade_stacks(sites, nwis):
    rows = []
    for d in DECADES:
        n_act = {k for k, v in nwis.decades.items() if d in v}
        act = sites[sites.dec.map(lambda v: d in v)]
        linked = act[act.nwis_link.notna()]
        rows.append({'decade': d, 'nwis': len(n_act),
                     'restored_at_nwis_site': len(set(linked.nwis_link) - n_act),
                     'restored_no_nwis_link': int(act.nwis_link.isna().sum())})
    return pd.DataFrame(rows).set_index('decade')


stats = pd.read_csv(A / 'fig3_stats.csv').set_index('water_type')
rec = load_records()
C.apply()

for wt, csv, name, title in [('Stream Discharge', 'ca_stream_sites_expanded.csv', 'stream', 'Stream discharge'),
                             ('Groundwater', 'ca_groundwater_sites.csv', 'groundwater', 'Groundwater')]:
    nwis = nwis_table(csv)
    sites = restored_sites(rec, wt, all_nwis_coords(csv), 'site_B1')
    ts = decade_stacks(sites, nwis)
    n_h = huc_set(nwis.dec_lat_va.values, nwis.dec_long_va.values)
    r_h = huc_set(sites.lat.values, sites.lon.values)
    nh = huc_of(nwis.dec_lat_va.values, nwis.dec_long_va.values, nwis.index)
    rh = huc_of(sites.lat.values, sites.lon.values, sites.index)
    NH = pd.Series(nwis.decades.values, index=nwis.index).groupby(nh).agg(lambda x: set().union(*x)).to_dict()
    RH = pd.Series(sites.dec.values, index=sites.index).groupby(rh).agg(lambda x: set().union(*x)).to_dict()
    f_h = {h for h, d in RH.items() if h in NH and (d - NH[h])} & n_h

    # check against the paper figure's stats
    s = stats.loc[wt]
    got = {'restored_sites': len(sites), 'huc12_nwis_only': len(n_h - f_h),
           'huc12_nwis_filled_by_restored': len(f_h), 'huc12_restored_no_nwis': len(r_h - n_h)}
    for k, v in got.items():
        flag = 'OK' if v == s[k] else 'DIFFERS'
        print(f'{wt}: {k} {v} (paper {s[k]}) {flag}')

    def classes(d):
        """HUC12 -> 'nwis' / 'filled' / 'restored' through decade d (None = final paper classes)."""
        out = {}
        if d is None:
            out.update({h: 'nwis' for h in n_h - f_h})
            out.update({h: 'filled' for h in f_h})
            out.update({h: 'restored' for h in r_h - n_h})
            return out
        for h in n_h:
            r = {x for x in RH.get(h, set()) if x <= d}
            n_ = NH.get(h, set())
            if r - n_:
                out[h] = 'filled'
            elif any(x <= d for x in n_):
                out[h] = 'nwis'
        for h in r_h - n_h:
            if any(x <= d for x in RH.get(h, set())):
                out[h] = 'restored'
        return out

    COL = {'nwis': np.array([0x9E, 0x9E, 0x9E, 255]) / 255, 'filled': np.array([0xDD, 0xAA, 0x33, 255]) / 255,
           'restored': np.array([0x00, 0x72, 0xB2, 255]) / 255, None: np.array([1, 1, 1, 1.0])}

    fig = C.new_figure()
    ax = fig.add_axes([0.10, 0.20, 0.43, 0.66])
    axm = fig.add_axes([0.56, 0.12, 0.42, 0.80])
    fig.text(0.07, 0.93, f'{title}: restored sites vs. NWIS, through 1979', fontsize=C.TITLE, fontweight='bold')

    x = np.arange(len(DECADES))
    cols = [('nwis', C.NWIS, 'NWIS'), ('restored_at_nwis_site', C.BOTH, 'Restored, at an NWIS site\n(decades without NWIS data)'),
            ('restored_no_nwis_link', C.RESTORED, 'Restored, no NWIS site')]
    bar_art = {c: ax.bar(x, np.zeros(len(x)), 0.8, color=col, label=lab, linewidth=0) for c, col, lab in cols}
    ax.set_xlim(-0.6, len(x) - 0.4)
    ax.set_ylim(0, ts.sum(axis=1).max() * 1.08)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{d}s' for d in DECADES], rotation=45, ha='right', fontsize=13)
    ax.yaxis.set_major_formatter(S.num_formatter())
    ax.set_ylabel('Active sites per decade')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=0.3)
    ax.legend(loc='upper left', fontsize=14)

    ca.plot(ax=axm, color='white', edgecolor='#4d4d4d', linewidth=1.0)
    parts.plot(ax=axm, color='white', edgecolor='none', linewidth=0)
    coll = axm.collections[-1]
    huc_ca.boundary.plot(ax=axm, color='white', linewidth=0.15)
    ca.boundary.plot(ax=axm, color='#4d4d4d', linewidth=1.2)
    axm.set_axis_off()
    S.scalebar(axm, 200, 37, loc=(0.06, 0.06))
    for t in axm.texts:
        t.set_fontsize(14)
    dec_lbl = axm.text(0.62, 0.92, '', transform=axm.transAxes, fontsize=C.BIG, fontweight='bold', ha='left')
    leg = None

    def set_frame(i, d_map, final=False):
        global_cls = classes(d_map)
        fc = np.array([COL[global_cls.get(h)] for h in parts.huc12])
        coll.set_facecolor(fc)
        bottom = np.zeros(len(x))
        for c, _, _ in cols:
            v = ts[c].values * (np.arange(len(x)) <= i)
            for rect, h, b in zip(bar_art[c], v, bottom):
                rect.set_height(h)
                rect.set_y(b)
            bottom += v
        cnt = pd.Series(global_cls).value_counts()
        h_ = [Patch(color=C.NWIS, label=f'NWIS site ({S.num(cnt.get("nwis", 0))})'),
              Patch(color=C.BOTH, label=f'NWIS site + restored decades\nwithout NWIS data ({S.num(cnt.get("filled", 0))})'),
              Patch(color=C.RESTORED, label=f'Restored, no NWIS site ({S.num(cnt.get("restored", 0))})')]
        return h_

    gif = C.GifWriter(fig)
    for i, d in enumerate(DECADES):
        h_ = set_frame(i, d)
        dec_lbl.set_text(f'{d}s')
        if leg:
            leg.remove()
        leg = axm.legend(handles=h_, loc='lower left', bbox_to_anchor=(0.42, 0.62), fontsize=13,
                         title='Subwatersheds (HUC12)', title_fontsize=14, alignment='left')
        gif.add(2000 if i == 0 else 900)
    h_ = set_frame(len(DECADES) - 1, None, final=True)
    dec_lbl.set_text('1850-1979')
    leg.remove()
    leg = axm.legend(handles=h_, loc='lower left', bbox_to_anchor=(0.42, 0.62), fontsize=13,
                     title='Subwatersheds (HUC12)', title_fontsize=14, alignment='left')
    pct = 100 * len(r_h - n_h) / len(n_h)
    fig.text(0.10, 0.04, f'Restored data add {len(r_h - n_h)} subwatersheds with no NWIS site (+{pct:.0f}%)',
             fontsize=C.TITLE - 2, fontweight='bold', color=C.RESTORED)
    gif.add(6000)
    gif.save(f'fig3_nwis_{name}')
    import matplotlib.pyplot as plt
    plt.close(fig)
