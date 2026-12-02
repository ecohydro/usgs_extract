"""
SGMA priority basins: restored groundwater sites and measurements vs NWIS, on the Figure 3 basis (Annette 2026-12-01).

Goal: sentences like "we restore N groundwater sites and M measurements in K of the 94 High/Medium priority SGMA
basins, extending the number of sites and/or the record".

Restored sites  = Figure 3 groundwater sites (site_activity: entry_site_keys site_B1; California, precise/approximate,
                  measurement-dated, measurement pages, tribal out, review applied; active decades from printed row
                  years, <= 1979), assigned to the basin their point lies in.
Restored meas.  = n_measurements of groundwater tables (catalog; data pages, precise/approximate point in the basin).
NWIS wells      = site_activity.nwis_table('ca_groundwater_sites.csv'): water-level series beginning <= 1979, active
                  decades from actual years with readings.
Per basin (High/Medium, 2019 prioritization):
  restored_sites, restored_sites_no_nwis (no NWIS well link), restored_meas, nwis_wells_le1979,
  first_restored_decade / first_nwis_decade, decades_added = decades (<=1970s) with restored sites but no NWIS well,
  extends_start = restored active in a decade before the first NWIS decade.
Also writes the restored records behind every decade added (for page checks).

Page checks (2026-12-01): every page behind an added decade in a High/Medium basin was classed in
data/analysis/sgma/sgma_page_checks.csv (doc_id, page_number or '*', verdict): water_level / other (chemistry, yields,
pumpage) / exclude (wrong place or no dated measurement). Excluded pages are removed from all counts; added decades
are reported for water levels and for any groundwater data.

Outputs: data/analysis/sgma/sgma_basin_sites.csv, sgma_decades_added_records.csv, sgma_summary.csv
"""
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / 'data/analysis'
OUT = A / 'sgma'
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / 'code/02_inventory'))
import site_activity as SA  # noqa: E402
from paper_filters import data_page_mask  # noqa: E402

KEY = 'Basin_Subbasin_Number'
b = gpd.read_file(A / 'spatial/sgma/sgma_2019_basin_prioritization.geojson').to_crs('EPSG:4326')
b['geometry'] = b.geometry.make_valid()
b = b[[KEY, 'Basin_Subbasin_Name', 'Priority', 'geometry']]
HM = b.Priority.isin(['High', 'Medium'])


def in_basin(df, lon, lat):
    g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df[lon], df[lat]), crs='EPSG:4326')
    j = gpd.sjoin(g, b[[KEY, 'geometry']], how='inner', predicate='within').drop(columns=['geometry', 'index_right'])
    n_dup = int(j.index.duplicated().sum())
    if n_dup:
        print(f'  {n_dup} points fall in more than one basin polygon; first match kept')
    return pd.DataFrame(j[~j.index.duplicated()])


# ---- page checks
chk = pd.read_csv(OUT / 'sgma_page_checks.csv', dtype=str)
CHK = {(int(r.doc_id), r.page_number): r.verdict for r in chk.itertuples()}


def verdict(doc, page):
    return CHK.get((int(doc), str(int(page))), CHK.get((int(doc), '*'), 'unchecked'))


# ---- restored sites (Figure 3 groundwater)
rec = SA.load_records()
_ex = [verdict(d, p) == 'exclude' for d, p in zip(rec.doc_id, rec.page_number)]
print('records on excluded pages removed:', sum(_ex))
rec = rec[~pd.Series(_ex, index=rec.index)]
nco = SA.all_nwis_coords('ca_groundwater_sites.csv')
rs = SA.restored_sites(rec, 'Groundwater', nco, 'site_B1').reset_index().rename(columns={'site_B1': 'site'})
rs = in_basin(rs, 'lon', 'lat')
rs['first_dec'] = rs.dec.map(min)

# ---- NWIS wells (<= 1979, actual decades)
nw = SA.nwis_table('ca_groundwater_sites.csv').reset_index()
nw = in_basin(nw, 'dec_long_va', 'dec_lat_va')
nw_dec = nw.groupby(KEY).decades.apply(lambda s: set().union(*s))

# ---- restored measurements (catalog groundwater tables)
cat = pd.read_csv(ROOT / 'data/catalog/restored_tables_catalog.csv', low_memory=False)
cat = cat[data_page_mask(cat) & cat.water_type.eq('Groundwater') & cat.precision_class.isin(['precise', 'approximate'])
          & cat.latitude.notna()]
cat = in_basin(cat, 'longitude', 'latitude')
cat = cat[[verdict(d, p) != 'exclude' for d, p in zip(cat.doc_id, cat.page_number)]]
cat_dated = cat[cat.year_start.notna() & (cat.year_start <= SA.CAP)]

rows = []
for k, g in rs.groupby(KEY):
    rdec = set().union(*g.dec)
    ndec = nw_dec.get(k, set())
    added = sorted(d for d in rdec if d not in ndec)
    first_n = min(ndec) if ndec else None
    rows.append({KEY: k, 'restored_sites': len(g), 'restored_sites_no_nwis': int(g.nwis_link.isna().sum()),
                 'restored_docs': None, 'first_restored_decade': min(rdec), 'first_nwis_decade': first_n,
                 'decades_added': ' '.join(map(str, added)), 'n_decades_added': len(added),
                 'extends_start': first_n is None or min(rdec) < first_n,
                 'decades_before_nwis': sum(1 for d in added if first_n is None or d < first_n)})
st = pd.DataFrame(rows)
out = b.drop(columns='geometry').merge(st, on=KEY, how='left')
out['nwis_wells_le1979'] = out[KEY].map(nw.groupby(KEY).size()).fillna(0).astype(int)
out['nwis_wells_pre1950'] = out[KEY].map(nw[nw.decades.map(lambda s: min(s) < 1950)].groupby(KEY).size()).fillna(0).astype(int)
out['restored_sites_pre1950'] = out[KEY].map(rs[rs.first_dec < 1950].groupby(KEY).size()).fillna(0).astype(int)
out['restored_meas'] = out[KEY].map(cat.groupby(KEY).n_measurements.sum()).fillna(0).astype(int)
out['restored_meas_dated'] = out[KEY].map(cat_dated.groupby(KEY).n_measurements.sum()).fillna(0).astype(int)
out['restored_tables'] = out[KEY].map(cat.groupby(KEY).size()).fillna(0).astype(int)
out['restored_docs'] = out[KEY].map(cat.groupby(KEY).doc_id.nunique()).fillna(0).astype(int)
for c in ['restored_sites', 'restored_sites_no_nwis', 'n_decades_added', 'decades_before_nwis']:
    out[c] = out[c].fillna(0).astype(int)
out['extends_start'] = out.extends_start.fillna(False).astype(bool)
out = out.sort_values(['Priority', 'restored_sites'], ascending=[True, False])
out.to_csv(OUT / 'sgma_basin_sites.csv', index=False)

# ---- records behind the added decades (High/Medium) for page checks
r = rec[rec.water_type == 'Groundwater'].copy()
r['dec'] = [SA.record_decades(a, b_, p) for a, b_, p in zip(r.year_start, r.year_end, r.printed_years)]
r = r[r.dec.map(len) > 0]
r = in_basin(r, 'lon_combined', 'lat_combined')
hm_keys = set(out.loc[out.Priority.isin(['High', 'Medium']), KEY])
add = []
for x in r[r[KEY].isin(hm_keys)].itertuples(index=False):
    nd = nw_dec.get(getattr(x, KEY), set())
    for d in x.dec:
        if d not in nd:
            add.append({KEY: getattr(x, KEY), 'decade': d, 'meta_row': x.meta_row, 'doc_id': x.doc_id,
                        'page_number': x.page_number, 'site': x.site_B1, 'year_start': x.year_start,
                        'year_end': x.year_end})
add = pd.DataFrame(add).merge(b.drop(columns='geometry'), on=KEY)
add['verdict'] = [verdict(d, p) for d, p in zip(add.doc_id, add.page_number)]
add.to_csv(OUT / 'sgma_decades_added_records.csv', index=False)
bd = add.groupby([KEY, 'Basin_Subbasin_Name', 'Priority', 'decade']).verdict.agg(set).reset_index()
bd['tier'] = ['water_level' if 'water_level' in v else ('other' if 'other' in v else 'unchecked') for v in bd.verdict]
bd['first_nwis_decade'] = bd[KEY].map(out.set_index(KEY).first_nwis_decade)
bd['before_nwis'] = bd.first_nwis_decade.isna() | (bd.decade < bd.first_nwis_decade)
bd.drop(columns='verdict').to_csv(OUT / 'sgma_basin_decades_added.csv', index=False)
print('unchecked added records:', int((add.verdict == 'unchecked').sum()))

# ---- summary
hm = out[out.Priority.isin(['High', 'Medium'])]
w = hm[hm.restored_sites > 0]
summ = {
    'H/M basins': len(hm),
    'H/M basins with restored GW sites': len(w),
    'restored GW sites in H/M basins': int(w.restored_sites.sum()),
    '  of which no NWIS link': int(w.restored_sites_no_nwis.sum()),
    'restored GW measurements in H/M basins (all located tables)': int(hm.restored_meas.sum()),
    'restored GW measurements in H/M basins (dated <= 1979)': int(hm.restored_meas_dated.sum()),
    'NWIS wells <= 1979 in H/M basins': int(hm.nwis_wells_le1979.sum()),
    'restored sites with first record before 1950 / NWIS wells active before 1950':
        f'{int(hm.restored_sites_pre1950.sum())} / {int(hm.nwis_wells_pre1950.sum())}',
    'basins where restored data start before the first NWIS decade': int(w.extends_start.sum()),
    'basins with >= 1 decade of restored data and no NWIS data': int((w.n_decades_added > 0).sum()),
    'basin-decades added': int(w.n_decades_added.sum()),
    'basin-decades added before the first NWIS decade': int(w.decades_before_nwis.sum()),
    'CHECKED: basins with added decades (any groundwater data / water levels)':
        f"{bd[KEY].nunique()} / {bd[bd.tier == 'water_level'][KEY].nunique()}",
    'CHECKED: basin-decades added (any / water levels)': f"{len(bd)} / {int((bd.tier == 'water_level').sum())}",
    'CHECKED: basins whose record starts earlier (any / water levels)':
        f"{bd[bd.before_nwis][KEY].nunique()} / {bd[bd.before_nwis & (bd.tier == 'water_level')][KEY].nunique()}",
    'CHECKED: years earlier, water levels (median decades)':
        float((bd[bd.before_nwis & (bd.tier == 'water_level')].groupby(KEY).apply(
            lambda g: (g.first_nwis_decade.iloc[0] - g.decade.min()) / 10 if pd.notna(g.first_nwis_decade.iloc[0]) else None)).median()),
}
pd.Series(summ).to_csv(OUT / 'sgma_summary.csv', header=['value'])
for k_, v in summ.items():
    print(f'{k_}: {v}')
cols = ['Basin_Subbasin_Name', 'Priority', 'restored_sites', 'restored_sites_no_nwis', 'restored_meas',
        'nwis_wells_le1979', 'first_restored_decade', 'first_nwis_decade', 'decades_added']
pd.set_option('display.width', 250)
print(hm[hm.extends_start].sort_values('restored_sites', ascending=False)[cols].to_string(index=False))
