"""
Stats compendium: every number the paper and the data documentation cite, in one place.

Reads the pipeline outputs only (it computes nothing new except a few summaries of those files),
so it refreshes after any re-run. Run it last, after Figures 1-4 and 08_scope_extension_stats.py.

Writes data/analysis/stats_compendium/
    stats_compendium.csv              section, item, value, source  (long format, every number)
    by_water_type_ca.csv              paper set (California, tribal pages out, data pages) per water type
    record_type_by_water_type_ca.csv  tables and measurements by record type x water type, paper set
    stats_compendium.md               the same, readable

Bases (say which one when quoting a number):
    all digitized   every digitized table with metadata, incl. withheld tribal pages (metadata_base.csv;
                    the pipeline files still call this "published": table_level_metadata_published.csv)
    release         all digitized minus withheld tribal pages = what is shared
                    (data/catalog/restored_tables_catalog.csv; labelled "release (tribal pages removed)")
    paper set       release, data pages only, California scope (the Figure 1 rule; paper_filters / notebook 01)
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paper_filters import data_page_mask  # noqa: E402

ROOT = HERE.parents[1]
A = ROOT / 'data/analysis'
EV = A / 'evaluation'
OUT = A / 'stats_compendium'
OUT.mkdir(exist_ok=True)

rows = []


def add(section, item, value, source):
    rows.append({'section': section, 'item': item, 'value': value, 'source': source})


def pct(x, digits=1):
    return f'{100 * x:.{digits}f}%'


def kv(path, key_col=None, val_col=None):
    d = pd.read_csv(path)
    key_col = key_col or d.columns[0]
    val_col = val_col or d.columns[1]
    return dict(zip(d[key_col], d[val_col]))


# ------------------------------------------------------------------ 1. Volume
S = '1 Volume'
base = pd.read_csv(A / 'metadata_base.csv', usecols=['id', 'page_number', 'table_number'], low_memory=False)
add(S, 'collection: metadata rows (one row for each location listed in a table; most tables list 1, some list up to 136)', len(base), 'metadata_base.csv')
add(S, 'collection: tables', len(base.drop_duplicates(['id', 'page_number', 'table_number'])), 'metadata_base.csv')
add(S, 'collection: pages', len(base.drop_duplicates(['id', 'page_number'])), 'metadata_base.csv')
add(S, 'collection: documents', base.id.nunique(), 'metadata_base.csv')
empty = ROOT / 'data/analysis/manual_review/new_tables_no_csv/excluded_empty_tables.csv'
if empty.exists():
    add(S, 'removed: tables with an empty Reducto table', len(pd.read_csv(empty)), empty.relative_to(ROOT).as_posix())

vc = pd.read_csv(A / 'table_value_counts_summary.csv')
for scope, label in [('published', 'published'), ('catalog (published minus tribal)', 'catalog'),
                     ('tribal withheld', 'tribal withheld')]:
    r = vc[(vc.scope == scope) & (vc.water_type == 'ALL')].iloc[0]
    add(S, f'{label}: tables', int(r.tables), 'table_value_counts_summary.csv')
    add(S, f'{label}: estimated measurements', int(r.measurements), 'table_value_counts_summary.csv')
    add(S, f'{label}: daily-grid tables', int(r.daily_grid_tables), 'table_value_counts_summary.csv')

cs = kv(ROOT / 'data/catalog/catalog_summary.csv')
for k in ['documents', 'pages']:
    add(S, f'catalog: {k}', cs[k], 'data/catalog/catalog_summary.csv')

# paper set (Figure 1 rule)
cat = pd.read_csv(ROOT / 'data/catalog/restored_tables_catalog.csv', low_memory=False)
n_cat = len(cat)
cat = cat[data_page_mask(cat)].copy()
add(S, 'catalog: tables on non-data pages (index, report list, narrative)', n_cat - len(cat), 'catalog + paper_filters')
pst = pd.read_csv(A / 'location_validation/page_states.csv').rename(columns={'id': 'doc_id'})
cat = cat.merge(pst[['doc_id', 'page_number', 'page_state_class']], on=['doc_id', 'page_number'], how='left')
pc = cat.precision_class
has_pt = pc.isin(['precise', 'approximate'])
cat['ca_group'] = np.select([has_pt & cat.state.eq('California'), has_pt, pc.eq('basin'),
                             cat.page_state_class.eq('out_of_state')],
                            ['ca_located', 'outside_ca', 'ca_located', 'outside_ca'], default='ca_unlocated')
ca = cat[cat.ca_group != 'outside_ca'].copy()
# Not Water Related tables are not water data: out of the paper set and all its totals (Annette 2026-12-01)
_nwr = ca.water_type.eq('Not Water Related')
add(S, 'excluded from the paper set: Not Water Related tables / measurements (California)',
    f'{int(_nwr.sum()):,} / {int(ca.loc[_nwr, "n_measurements"].sum()):,}', 'catalog, Figure 1 rule')
ca = ca[~_nwr].copy()
add(S, 'paper set (California): tables', len(ca), 'catalog, Figure 1 rule')
add(S, 'paper set (California): estimated measurements', int(ca.n_measurements.sum()), 'catalog, Figure 1 rule')
add(S, 'paper set (California): pages', len(ca.drop_duplicates(['doc_id', 'page_number'])), 'catalog, Figure 1 rule')
add(S, 'paper set (California): documents', ca.doc_id.nunique(), 'catalog, Figure 1 rule')
add(S, 'paper set: tables with no location, counted as California', int(ca.ca_group.eq('ca_unlocated').sum()),
    'catalog, Figure 1 rule')
add(S, 'catalog, data pages: tables outside California', int(cat.ca_group.eq('outside_ca').sum()), 'catalog, Figure 1 rule')

# Figure 1 total (core types, dated, before 1980)
core = ['Stream Discharge', 'Groundwater', 'Reservoir', 'Irrigation', 'Springs', 'Precipitation', 'Water Quality']
f1 = ca[ca.water_type.isin(core) & ca.year_start.notna() & (ca.year_start < 1980)]
add(S, 'Figure 1 total (California, 7 core types, dated, start before 1980): measurements',
    int(f1.n_measurements.sum()), 'catalog, notebook 01 rule')
add(S, 'Figure 1: tables', len(f1), 'catalog, notebook 01 rule')

# ------------------------------------------------------------------ short California summary (Annette 2026-11-28)
# Paper set (California, release, data pages). Unique locations: distinct coordinates (5 decimals) of located
# tables (precise / approximate / basin / conflict) whose point lies inside California (ca_poly), as Figure 2
# but over ALL California tables (Figure 2 uses dated tables only, so its counts are a little lower).
import geopandas as gpd  # noqa: E402
_ca_poly = gpd.read_file(A / 'spatial/ca_shapefile/ca_poly.shp').to_crs('EPSG:4326')
_loc = ca[ca.precision_class.isin(['precise', 'approximate', 'basin', 'conflict']) & ca.latitude.notna()].copy()
_g = gpd.GeoDataFrame(_loc, geometry=gpd.points_from_xy(_loc.longitude, _loc.latitude), crs='EPSG:4326')
_in = gpd.sjoin(_g[['geometry']], _ca_poly[['geometry']], how='left', predicate='within').index_right.notna()
_loc = _loc[_in.groupby(level=0).any().reindex(_loc.index, fill_value=False).values]
_loc['xy'] = _loc.latitude.round(5).astype(str) + ',' + _loc.longitude.round(5).astype(str)
ORDER = ['Stream Discharge', 'Groundwater', 'Reservoir', 'Irrigation', 'Springs', 'Precipitation', 'Water Quality',
         'Other']
summ = []
for wt in ORDER:
    t = ca[ca.water_type == wt]
    summ.append({'water_type': wt, 'tables': len(t), 'documents': t.doc_id.nunique(),
                 'est_measurements': int(t.n_measurements.sum()),
                 'unique_locations': _loc[_loc.water_type == wt].xy.nunique()})
summ = pd.DataFrame(summ)
summ['pct_tables'] = (100 * summ.tables / summ.tables.sum()).round(1)
summ['pct_measurements'] = (100 * summ.est_measurements / summ.est_measurements.sum()).round(1)
tot = {'water_type': 'Total', 'tables': len(ca), 'documents': ca.doc_id.nunique(),
       'est_measurements': int(ca.n_measurements.sum()), 'unique_locations': _loc.xy.nunique(),
       'pct_tables': 100.0, 'pct_measurements': 100.0}
summ = pd.concat([summ, pd.DataFrame([tot])], ignore_index=True)
summ.to_csv(OUT / 'summary_ca.csv', index=False)
print(summ.to_string(index=False))

# ------------------------------------------------------------------ 2. By water type (paper set)
S = '2 By water type (paper set)'
ca['dated'] = ca.year_start.notna()
ca['located_pt'] = ca.precision_class.isin(['precise', 'approximate'])
g = ca.groupby('water_type')
bt = pd.DataFrame({
    'tables': g.size(),
    'measurements': g.n_measurements.sum().astype(int),
    'pages': g.apply(lambda d: len(d.drop_duplicates(['doc_id', 'page_number']))),
    'documents': g.doc_id.nunique(),
    'share_of_measurements': (g.n_measurements.sum() / ca.n_measurements.sum()).round(4),
    'located_precise_or_approx': g.located_pt.mean().round(3),
    'located_precise': g.precision_class.apply(lambda s: s.eq('precise').mean()).round(3),
    'basin_only': g.precision_class.apply(lambda s: s.eq('basin').mean()).round(3),
    'unlocated': g.precision_class.apply(lambda s: (s.isna() | s.eq('unlocated')).mean()).round(3),
    'dated': g.dated.mean().round(3),
    'year_start_median': g.year_start.median(),
    'year_start_p05': g.year_start.quantile(0.05),
    'year_end_max': g.year_end.max(),
}).sort_values('measurements', ascending=False)
bt.to_csv(OUT / 'by_water_type_ca.csv')
for wt, r in bt.iterrows():
    add(S, f'{wt}: tables / measurements (share)', f'{int(r.tables):,} / {int(r.measurements):,} ({pct(r.share_of_measurements)})',
        'by_water_type_ca.csv')

rt = (ca.assign(temporal_resolution=ca.temporal_resolution.fillna('not given'))
      .pivot_table(index='water_type', columns='temporal_resolution', values='n_measurements',
                   aggfunc=['size', 'sum'], fill_value=0))
rt.columns = [f'{"tables" if a == "size" else "measurements"}_{b}' for a, b in rt.columns]
rt.to_csv(OUT / 'record_type_by_water_type_ca.csv')
tot_rt = ca.assign(r=ca.temporal_resolution.fillna('not given')).groupby('r').agg(
    tables=('doc_id', 'size'), measurements=('n_measurements', 'sum'))
for r_, x in tot_rt.sort_values('measurements', ascending=False).iterrows():
    add('3 Record type (paper set)', f'{r_}: tables / measurements',
        f'{int(x.tables):,} / {int(x.measurements):,} ({pct(x.measurements / ca.n_measurements.sum())})',
        'record_type_by_water_type_ca.csv')

# ------------------------------------------------------------------ 4. Dates, sites, NWIS comparison
S = '4 Temporal and spatial scope vs NWIS'
sc = pd.read_csv(A / 'scope_extension_stats.csv').set_index('water_type')
f3 = pd.read_csv(A / 'fig3_stats.csv').set_index('water_type')
for wt in ['Stream Discharge', 'Groundwater']:
    s, f = sc.loc[wt], f3.loc[wt]
    add(S, f'{wt}: earliest restored record (reviewed)', str(int(s.restored_earliest_yr)), 'scope_extension_stats.csv')
    add(S, f'{wt}: earliest NWIS year with data (actual years)', str(int(s.nwis_earliest_actual_yr)), 'scope_extension_stats.csv')
    add(S, f'{wt}: sites active before 1900, NWIS vs restored (no NWIS link)',
        f'{int(s.nwis_sites_active_pre1900)} vs {int(s.restored_sites_active_pre1900)} ({int(s.restored_sites_active_pre1900_no_nwis_link)})',
        'scope_extension_stats.csv')
    add(S, f'{wt}: sites active before 1910, NWIS vs restored (no NWIS link)',
        f'{int(s.nwis_sites_active_pre1910)} vs {int(s.restored_sites_active_pre1910)} ({int(s.restored_sites_active_pre1910_no_nwis_link)})',
        'scope_extension_stats.csv')
    add(S, f'{wt}: restored sites (B1, California, dated, precise/approx) / linked to NWIS',
        f'{int(f.restored_sites):,} / {int(f.restored_sites_linked_to_nwis):,}', 'fig3_stats.csv')
    add(S, f'{wt}: NWIS sites with a record beginning <= 1979', f'{int(f.nwis_sites_le1979):,}', 'fig3_stats.csv')
    add(S, f'{wt}: HUC12 with NWIS / NWIS + restored-filled / NWIS only',
        f'{int(f.huc12_nwis):,} / {int(f.huc12_nwis_filled_by_restored):,} / {int(f.huc12_nwis_only):,}', 'fig3_stats.csv')
    add(S, f'{wt}: HUC12 restored only (previously ungauged), gain',
        f'+{int(f.huc12_restored_no_nwis):,} (+{f.pct_gain_basins}%) of {int(f.huc12_total):,} HUC12', 'fig3_stats.csv')
for tol in ['0.5', '2']:
    p = A / f'fig3_stats_tol{tol}km.csv'
    if p.exists():
        t = pd.read_csv(p).set_index('water_type')
        add(S, f'sensitivity, site tolerance {tol} km: HUC12 restored only stream / GW',
            f'+{int(t.loc["Stream Discharge", "huc12_restored_no_nwis"])} / +{int(t.loc["Groundwater", "huc12_restored_no_nwis"])}',
            p.name)
sd = pd.read_csv(A / 'site_definitions/site_count_range.csv')
for _, r in sd.iterrows():
    add('5 Site definitions', f'{r.water_type}, definition {r.definition}: sites (pre-1900 / pre-1940)',
        f'{r.sites:,} ({r.pre_1900} / {r.pre_1940})', 'site_definitions/site_count_range.csv')

# ------------------------------------------------------------------ 6. Locations
S = '6 Locations'
loc = pd.read_csv(A / 'location_validation/locations.csv', usecols=['coord_method', 'precision_class', 'evidence_scope', 'water_type'])
for k, v in loc.precision_class.fillna('unlocated').value_counts().items():
    add(S, f'metadata rows, class {k}', f'{v:,} ({pct(v / len(loc))})', 'location_validation/locations.csv')
for k, v in loc.evidence_scope.value_counts().items():
    add(S, f'metadata rows, evidence scope {k}', f'{v:,}', 'location_validation/locations.csv')
for k in ['precise', 'approximate', 'basin', 'conflict', 'unlocated', 'location_ambiguous',
          'in California', 'outside California', 'with county', 'with huc8', 'with huc12', 'with b118 basin']:
    add(S, f'catalog tables: {k}', cs[k], 'data/catalog/catalog_summary.csv')
gwl = loc[loc.water_type == 'Groundwater'].precision_class.fillna('unlocated').value_counts(normalize=True)
add(S, 'groundwater metadata rows: precise / approximate / basin / unlocated',
    ' / '.join(pct(gwl.get(k, 0), 0) for k in ['precise', 'approximate', 'basin', 'unlocated']), 'locations.csv')

# ------------------------------------------------------------------ 7. Accuracy
S = '7a Accuracy: table detection'
rc = pd.read_csv(EV / 'detection/recall_curve.csv')
for th in [0.8, 0.75]:
    r = rc[(rc.list_version == 'cleaned') & np.isclose(rc.threshold, th)].iloc[0]
    add(S, f'recall at threshold {th}', f'{pct(r.recall)} ({pct(r.low)} to {pct(r.high)}); {r.found:,} of {r.pages:,} pages, {r.reports} reports',
        'evaluation/detection/recall_curve.csv')
fa = pd.read_csv(EV / 'detection/false_alarm_estimate.csv')
for th in [0.8, 0.75]:
    r = fa[np.isclose(fa.threshold, th) & (fa.borderline_rule == 'anna_ruling')].iloc[0]
    add(S, f'false alarms among flagged pages at {th}', f'{pct(r.false_alarm_rate)} ({pct(r.low)} to {pct(r.high)})',
        'evaluation/detection/false_alarm_estimate.csv')
cc = pd.read_csv(EV / 'detection/corpus_counts.csv').set_index('batch').loc['both']
add(S, 'pages scanned / flagged for digitization', f'{cc.pages_scored:,} / {cc.pages_sent_to_reducto:,} ({pct(cc.pages_sent_to_reducto / cc.pages_scored, 0)})',
    'evaluation/detection/corpus_counts.csv')
add(S, 'reports scanned', f'{cc.reports_scored}', 'evaluation/detection/corpus_counts.csv')

S = '7b Accuracy: digitization (numbers right and under the right row and column)'
ov = pd.read_csv(EV / 'digitization/summary/overall.csv')
for _, r in ov[ov.variant == 'default'].iterrows():
    add(S, r.system, f'{pct(r.right_findable)} ({pct(r.right_findable_lo)} to {pct(r.right_findable_hi)})',
        'evaluation/digitization/summary/overall.csv')
cells = pd.read_csv(EV / 'digitization/scores/cells.csv', nrows=0)
add(S, 'test material', '20 hand-typed pages, 32 tables, 4,696 numbers (see 03_digitization/evaluation/README.md)',
    '03_digitization/evaluation/README.md')

S = '7c Accuracy: metadata (200-table test set)'
pn = pd.read_csv(EV / 'metadata/paper_numbers.csv')
for _, r in pn[pn.number.str.startswith('test, share found')].iterrows():
    add(S, r.number.replace('test, share found, ', ''), r.value, 'evaluation/metadata/paper_numbers.csv')
for _, r in pn[pn.number.str.startswith('test, Groundwater')].iterrows():
    add('7d Accuracy: metadata, groundwater group', r.number.replace('test, Groundwater, ', ''), r.value,
        'evaluation/metadata/paper_numbers.csv')
add('7c Accuracy: metadata (200-table test set)', 'superseded: Phi-4 overall accuracy (dissertation)', '87% (not recomputed; Phi-4 no longer used)',
    'Hilton_Dissertation_USGSDig.docx; test_set_cat_grades.xlsx')

S = '7e Accuracy: location methods (vs coordinates printed on the same page unless noted)'
t1 = pd.read_csv(A / 'location_validation/tier1_printed.csv')
t3 = pd.read_csv(A / 'location_validation/tier3a_nwis_station.csv')
m = t3[t3.t3a_status == 'ok'].merge(t1[t1.tier1_status.str.startswith('printed_match')], on='meta_row')
if len(m):
    la1, lo1, la2, lo2 = map(np.radians, [m.printed_latitude, m.printed_longitude, m.nwis_lat, m.nwis_lon])
    dkm = 6371 * 2 * np.arcsin(np.sqrt(np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2))
    add(S, 'NWIS station number on page', f'median {np.median(dkm):.2f} km; {pct((dkm <= 5).mean(), 0)} <= 5 km (n={len(m):,})',
        'tier3a_nwis_station.csv x tier1_printed.csv')
v = pd.read_csv(A / 'location_validation/tier3c_nwis_name_validation.csv')
for _, r in v.dropna(subset=['n']).iterrows():
    add(S, f'NWIS station name on page ({r.match})', f'median {r.median_km:.2f} km; {pct(r.le_5km, 0)} <= 5 km (n={int(r.n):,})',
        'tier3c_nwis_name_validation.csv')
tr = pd.read_csv(A / 'location_validation/trs_lookup_summary.csv')
for _, r in tr[tr.coord_source == 'actual'].iterrows():
    add(S, f'PLSS {r.ref_precision}', f'median {r.median_km:.2f} km; {pct(r.le_5km, 0)} <= 5 km (n={int(r.rows):,})',
        'trs_lookup_summary.csv')
w = pd.read_csv(A / 'location_validation/tier2b_well_numbers_validation.csv')
ww = w[(w.check == 'section centroid vs NWIS well') & (w.dir_rule == 'as printed')]
if len(ww):
    r = ww.iloc[0]
    add(S, 'state well number: section centroid vs NWIS well (directions as printed)',
        f'median {r.median_km:.2f} km; {pct(r.le_2km, 0)} <= 2 km (n={int(r.n):,})', 'tier2b_well_numbers_validation.csv')
for _, r in w[w.check == 'well-number location vs printed coords'].iterrows():
    add(S, f'well-number location vs printed ({r.dir_rule})', f'median {r.median_km:.2f} km; {pct(r.le_2km, 0)} <= 2 km (n={int(r.n)})',
        'tier2b_well_numbers_validation.csv')
gv = pd.read_csv(A / 'location_validation/tier3b_gnis_validation.csv')
for _, r in gv.iterrows():
    add(S, f'GNIS {r.kind}', f'median {r.median_km:.1f} km; {pct(r.le_5km, 0)} <= 5 km (n={int(r.n):,})', 'tier3b_gnis_validation.csv')
bv = pd.read_csv(A / 'location_validation/tier5_b118_validation.csv')
for _, r in bv.iterrows():
    add(S, f'{r.method}: precise groundwater points inside the named polygon (+2 km)', f'{pct(r.share_inside, 0)} (n={int(r.n):,})',
        'tier5_b118_validation.csv')
ov_ = pd.read_csv(A / 'location_validation/tier_oos_validation.csv')
for _, r in ov_.iterrows():
    add('7f Accuracy: out-of-state location methods', r.method, f'median {r.median_km:.1f} km; {pct(r.le_5km, 0)} <= 5 km (n={int(r.n):,})',
        'tier_oos_validation.csv')

S = '7g Accuracy: measurement counts and quality flags'
cal = kv(A / 'table_value_counts_calendar.csv')
add(S, 'daily grids: values found / expected (calendar check)', pct(cal['values found / expected']), 'table_value_counts_calendar.csv')
add(S, 'daily grids: month columns exactly one value per day', pct(cal['share exact']), 'table_value_counts_calendar.csv')
add(S, 'daily grids: tables within 2% of expected', pct(cal['tables within 2% of expected']), 'table_value_counts_calendar.csv')
rv = pd.read_csv(A / 'value_counts/review/value_count_review_scored.csv')
rv = rv[rv.scored.astype(bool) & rv.truth.notna()]
tv = pd.read_csv(A / 'table_value_counts.csv', usecols=lambda c: c in {'doc_id', 'page_number', 'table_number', 'n_measurements'})
rv = rv.merge(tv, on=['doc_id', 'page_number', 'table_number'], how='left')
if rv.n_measurements.notna().any():
    ratio = rv.n_measurements / rv.truth
    add(S, f'hand check, non-daily tables (n={len(rv)}): current count / hand count, median per table',
        f'{ratio.median():.2f}', 'value_counts/review/value_count_review_scored.csv x table_value_counts.csv')
    add(S, f'hand check (n={len(rv)}): total current count / total hand count', f'{rv.n_measurements.sum() / rv.truth.sum():.2f}',
        'value_counts/review/value_count_review_scored.csv x table_value_counts.csv')
for k in ['good', 'fair', 'poor']:
    add(S, f'catalog tables, digitization quality {k}', cs[f'quality {k}'], 'data/catalog/catalog_summary.csv')
add(S, 'NWIS nearest_named link = station printed on the page',
    f'{cs["nwis nearest_named validation: same_station"]:,} of {cs["nwis nearest_named validation: n"]:,}',
    'data/catalog/catalog_summary.csv')

# ------------------------------------------------------------------ 8. Out of state and tribal
S = '8 Out of state and tribal'
oos = kv(A / 'out_of_state/out_of_state_summary.csv')
for k, v in oos.items():
    if k.startswith(('out of state', 'California', '"out', 'published')) or 'tribal' in k:
        add(S, k, v, 'out_of_state/out_of_state_summary.csv')
tw = kv(A / 'tribal_lands/tribal_withheld_stats.csv')
for k in ['pages withheld', 'documents with a withheld page', 'tribal areas (federally recognized)', 'tribal areas in California',
          'pages withheld by text evidence only (no located point)', 'published tables on withheld pages',
          'published measurements on withheld pages', 'share of published measurements']:
    v = tw[k]
    add(S, f'tribal: {k}', pct(v) if k.startswith('share') else f'{int(v):,}', 'tribal_lands/tribal_withheld_stats.csv')

# ------------------------------------------------------------------ 9. Superseded (do not quote)
S = '9 Superseded numbers (do not quote; kept so old drafts can be spotted)'
for item, val in [
    ('Phi-4 metadata accuracy (dissertation)', '87% -> replaced by 91% mean of 8 fields (7c)'),
    ('Table detection recall (dissertation)', '79% -> replaced by 85.3% at 0.8 (7a)'),
    ('Reducto accuracy on 13 tables (dissertation)', '100% -> replaced by 96.1% raw / 86.9% CSV (7b)'),
    ('Phi-4-era date parser checks', '25/30 and 46/64 -> dates now from the new metadata (7c start/end year)'),
    ('Phi-4-era record-type check', '59/65 -> replaced by temporal_resolution 95.2% (7c)'),
    ('Previously ungauged HUC12, Nov 18-19', 'stream +447 (+36%), GW +116/117 -> see section 4'),
    ('"+29 yr, 1862 vs NWIS 1891"', 'wrong: NWIS has stream data back to 1854 -> use sites active before 1900/1910 (section 4)'),
    ('Tribal sentence, Nov 3 / Nov 13', '64,386 / 78,826 rows, 110 / 112 areas -> see section 8'),
]:
    add(S, item, val, 'CLAUDE.md work logs')

# ------------------------------------------------------------------ write
df = pd.DataFrame(rows)
# Base names (Annette 2026-11-28): "published" (old name: it includes the withheld tribal tables) -> "all digitized";
# "catalog" -> "release (tribal pages removed)". File names (table_level_metadata_published.csv, catalog files) unchanged.
RENAME = [('collection: ', 'all digitized: '), ('published (all): ', 'all digitized: '), ('published: ', 'all digitized: '),
          ('catalog tables, ', 'release tables, '), ('catalog tables: ', 'release tables: '),
          ('catalog, data pages: ', 'release, data pages: '), ('catalog: ', 'release (tribal pages removed): '),
          ('share of published measurements', 'share of all digitized measurements'),
          ('published tables on withheld pages', 'digitized tables on withheld pages'),
          ('published measurements on withheld pages', 'digitized measurements on withheld pages')]
for old, new in RENAME:
    df['item'] = df['item'].str.replace(old, new, regex=False)
def fmt(x):
    if isinstance(x, str):
        try:
            x = float(x)
        except ValueError:
            return x
    if isinstance(x, (int, np.integer)) or (isinstance(x, (float, np.floating)) and float(x).is_integer()):
        return f'{int(x):,}'
    return f'{x:g}'


df['value'] = df.value.map(fmt)
df.to_csv(OUT / 'stats_compendium.csv', index=False)

md = ['# Stats compendium', '',
      f'Generated by `code/02_inventory/23_stats_compendium.py` from the pipeline outputs '
      f'({pd.Timestamp.now():%Y-%m-%d}). Re-run after any pipeline re-run. Source paths are relative to '
      '`data/analysis/` unless they start with `data/` or `code/`.', '',
      'Bases: **all digitized** = every digitized table with metadata, incl. tables on pages withheld for '
      'tribal data sovereignty (pipeline files still call this \"published\"); **release (tribal pages removed)** = '
      'all digitized minus withheld tribal pages, i.e. what is shared (catalog, HydroShare, per-location file); '
      '**paper set** = release, data pages, '
      'California scope (Figure 1 rule: located in CA, B118 basin, or unlocated on a page that does not '
      'name only other states), water data only (Not Water Related tables excluded, 2026-12-01).', '',
      '## California summary (paper set)', '',
      '| Water type | Tables | % of tables | Documents | Est. measurements | % of measurements | Unique locations |',
      '|---|---|---|---|---|---|---|']
md += [f'| {"**Total**" if r.water_type == "Total" else r.water_type} | {r.tables:,} | {r.pct_tables:.1f}% | {r.documents:,} | '
       f'{r.est_measurements:,} | {r.pct_measurements:.1f}% | {r.unique_locations:,} |' for r in summ.itertuples()]
md += ['', 'Documents and unique locations do not add up to the totals: a report or a location can hold several '
       'water types. Unique locations = distinct points of located tables inside California (as Figure 2, but '
       'including undated tables). Not Water Related tables (judged by the metadata model not to hold water data) '
       'are not in these totals; they stay in the release but are left out of the paper.', '']

# ---- scope vs NWIS (Annette 2026-11-28): years, previously ungauged basins, decades added to NWIS basins
def _yrs(wt):
    r, n = int(sc.loc[wt, 'restored_earliest_yr']), int(sc.loc[wt, 'nwis_earliest_actual_yr'])
    return r, n, (f'+{n - r}' if n > r else f'none (NWIS starts {r - n} yr earlier)')
md += ['## California: extension beyond NWIS (stream discharge and groundwater)', '',
       'NWIS sites = sites with a record beginning by 1979; restored sites = Figure 3 sites (1 km rule, dated, '
       'precise/approximate locations). HUC12 = subwatershed (4,473 in California); HUC8 = subbasin (140).', '',
       '| | Stream discharge | Groundwater |', '|---|---|---|']
_ys, _yg = _yrs('Stream Discharge'), _yrs('Groundwater')
_f = lambda wt, c: f3.loc[wt, c]
md += [f'| Earliest restored record (reviewed) | {_ys[0]} | {_yg[0]} |',
       f'| Earliest NWIS record (any year with data) | {_ys[1]} | {_yg[1]} |',
       f'| Years added to the start of the record | {_ys[2]} | {_yg[2]} |',
       f'| Earliest NWIS daily-value / series record | {int(sc.loc["Stream Discharge", "nwis_earliest_series_begin_yr"])} | '
       f'{int(sc.loc["Groundwater", "nwis_earliest_series_begin_yr"])} |',
       f'| Sites active before 1900: NWIS / restored (restored with no NWIS link) | '
       f'{int(sc.loc["Stream Discharge", "nwis_sites_active_pre1900"])} / {int(sc.loc["Stream Discharge", "restored_sites_active_pre1900"])} '
       f'({int(sc.loc["Stream Discharge", "restored_sites_active_pre1900_no_nwis_link"])}) | '
       f'{int(sc.loc["Groundwater", "nwis_sites_active_pre1900"])} / {int(sc.loc["Groundwater", "restored_sites_active_pre1900"])} '
       f'({int(sc.loc["Groundwater", "restored_sites_active_pre1900_no_nwis_link"])}) |',
       f'| Sites active before 1910: NWIS / restored (restored with no NWIS link) | '
       f'{int(sc.loc["Stream Discharge", "nwis_sites_active_pre1910"])} / {int(sc.loc["Stream Discharge", "restored_sites_active_pre1910"])} '
       f'({int(sc.loc["Stream Discharge", "restored_sites_active_pre1910_no_nwis_link"])}) | '
       f'{int(sc.loc["Groundwater", "nwis_sites_active_pre1910"])} / {int(sc.loc["Groundwater", "restored_sites_active_pre1910"])} '
       f'({int(sc.loc["Groundwater", "restored_sites_active_pre1910_no_nwis_link"])}) |',
       f'| **Previously ungauged subwatersheds (HUC12)**: restored data, no NWIS site | '
       f'**+{int(_f("Stream Discharge", "huc12_restored_no_nwis")):,}** (+{_f("Stream Discharge", "pct_gain_basins")}% on '
       f'{int(_f("Stream Discharge", "huc12_nwis")):,} NWIS HUC12) | **+{int(_f("Groundwater", "huc12_restored_no_nwis")):,}** '
       f'(+{_f("Groundwater", "pct_gain_basins")}% on {int(_f("Groundwater", "huc12_nwis")):,}) |',
       f'| Previously ungauged subbasins (HUC8) | +{int(_f("Stream Discharge", "huc8_restored_no_nwis"))} '
       f'(+{_f("Stream Discharge", "huc8_pct_gain")}% on {int(_f("Stream Discharge", "huc8_nwis"))} NWIS HUC8) | '
       f'+{int(_f("Groundwater", "huc8_restored_no_nwis"))} (+{_f("Groundwater", "huc8_pct_gain")}% on '
       f'{int(_f("Groundwater", "huc8_nwis"))}) |',
       '', 'NWIS stream records before 1891 are flood peaks only (e.g. Hamilton City 1854, the 1862 flood, Red Bluff '
       'from 1879), so the restored data do not move the earliest stream year; they add many more early sites.', '',
       '## California: decades added to basins that already have NWIS sites', '',
       'Basins with NWIS sites where restored data cover at least one decade in which no NWIS site in that basin '
       'has data (before NWIS starts, after it ends, or in a gap). Basin-decades = those decades summed over basins.', '',
       '| | Stream discharge | Groundwater |', '|---|---|---|',
       f'| HUC12 with NWIS sites | {int(_f("Stream Discharge", "huc12_nwis")):,} | {int(_f("Groundwater", "huc12_nwis")):,} |',
       f'| HUC12 where restored data add decades | {int(_f("Stream Discharge", "huc12_nwis_filled_by_restored")):,} '
       f'({100 * _f("Stream Discharge", "huc12_nwis_filled_by_restored") / _f("Stream Discharge", "huc12_nwis"):.0f}%) | '
       f'{int(_f("Groundwater", "huc12_nwis_filled_by_restored")):,} '
       f'({100 * _f("Groundwater", "huc12_nwis_filled_by_restored") / _f("Groundwater", "huc12_nwis"):.0f}%) |',
       f'| Basin-decades added (HUC12) | {int(_f("Stream Discharge", "huc12_decades_added_in_nwis_basins")):,} | '
       f'{int(_f("Groundwater", "huc12_decades_added_in_nwis_basins")):,} |',
       f'| HUC8 with NWIS sites | {int(_f("Stream Discharge", "huc8_nwis"))} | {int(_f("Groundwater", "huc8_nwis"))} |',
       f'| HUC8 where restored data add decades | {int(_f("Stream Discharge", "huc8_nwis_filled_by_restored"))} '
       f'({100 * _f("Stream Discharge", "huc8_nwis_filled_by_restored") / _f("Stream Discharge", "huc8_nwis"):.0f}%) | '
       f'{int(_f("Groundwater", "huc8_nwis_filled_by_restored"))} '
       f'({100 * _f("Groundwater", "huc8_nwis_filled_by_restored") / _f("Groundwater", "huc8_nwis"):.0f}%) |',
       f'| Basin-decades added (HUC8) | {int(_f("Stream Discharge", "huc8_decades_added_in_nwis_basins"))} | '
       f'{int(_f("Groundwater", "huc8_decades_added_in_nwis_basins"))} |', '']
for sec, d in df.groupby('section', sort=False):
    md += [f'## {sec}', '', '| Item | Value | Source |', '|---|---|---|']
    md += [f'| {r.item} | {r.value} | {r.source} |' for r in d.itertuples()]
    md.append('')


def to_md(d):
    d = d.reset_index()

    def cell(x, col):
        if isinstance(x, (float, np.floating)) and np.isnan(x):
            return ''
        if 'year' in col and isinstance(x, (int, float, np.integer, np.floating)):
            return str(int(round(x)))
        if isinstance(x, (int, np.integer)) or (isinstance(x, (float, np.floating)) and float(x).is_integer()):
            return f'{int(x):,}'
        return f'{x:g}' if isinstance(x, (float, np.floating)) else str(x)
    return '\n'.join(['| ' + ' | '.join(map(str, d.columns)) + ' |', '|' + '---|' * len(d.columns)]
                     + ['| ' + ' | '.join(cell(x, c) for x, c in zip(r, d.columns)) + ' |'
                        for r in d.itertuples(index=False)])


md += ['## Paper set by water type', '', to_md(bt), '',
       '## Record type x water type (paper set; tables and measurements)', '', to_md(rt), '']
(OUT / 'stats_compendium.md').write_text('\n'.join(md), encoding='utf-8')
print(len(df), "numbers")
print('\nwrote', OUT)
