"""
Public per-location metadata file (release copy of the language-model metadata + rebuilt fields).

One row per location per table, for every published table, with the withheld tribal pages removed
(Annette 2026-11-18). Out-of-state rows are KEPT and labelled (Annette 2026-11-28): the paper uses
California only, the data release includes everything.

Inputs
    data/analysis/evaluation/metadata/full_run/metadata_per_location.csv   the model's fields, as read
    data/analysis/processed_metadata.parquet                                rebuilt fields (00_data_prep.py)
    data/catalog/restored_tables_catalog.csv                                document fields and file paths
Output (git-ignored, release folder)
    data/catalog/restored_metadata_per_location.csv
    data/catalog/restored_metadata_per_location_summary.csv
Column descriptions: data/metadata/metadata_key.txt, Section 5.

Run after 00_data_prep.py, 12_tribal_lands_screen.py and 18_build_catalog.py.
"""
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paper_filters import ca_scope, tribal_mask  # noqa: E402

ROOT = HERE.parents[1]
ANNA = ROOT / 'data/analysis/evaluation/metadata/full_run/metadata_per_location.csv'
PROC = ROOT / 'data/analysis/processed_metadata.parquet'
CAT = ROOT / 'data/catalog/restored_tables_catalog.csv'
OUT = ROOT / 'data/catalog/restored_metadata_per_location.csv'
KEY = ['doc_id', 'page_number', 'table_number', 'location_number']

# The model's fields, unchanged except two renames that avoid clashes with rebuilt columns.
MODEL_COLS = ['n_locations_in_table', 'location', 'location_type', 'water_source', 'data_type', 'date_start',
              'date_end', 'temporal_resolution', 'variables', 'construction_date', 'coordinates', 'well_number',
              'station_number', 'station_name', 'township_range_section', 'place_name', 'basin_or_area', 'county',
              'state', 'place_relation', 'evidence_place']
MODEL_RENAME = {'data_type': 'water_type_model', 'state': 'state_printed', 'county': 'county_printed'}

# Rebuilt / checked fields (processed_metadata.parquet), renamed for users.
REBUILT = {'water_type_clean': 'water_type', 'water_type_source': 'water_type_source',
           'year_start': 'year_start', 'year_end': 'year_end', 'date_status': 'date_status',
           'construction_year': 'construction_year', 'lat_combined': 'latitude', 'lon_combined': 'longitude',
           'coord_method': 'coord_method', 'precision_km': 'precision_km', 'precision_class': 'precision_class',
           'evidence_scope': 'evidence_scope', 'location_check': 'location_check', 'nwis_site_no': 'nwis_site_no',
           'nwis_site_source': 'nwis_match', 'b118_basin': 'b118_basin', 'page_type': 'page_type',
           'review_action': 'review_action'}

anna = pd.read_csv(ANNA, low_memory=False)
proc = pd.read_parquet(PROC)
assert not proc.duplicated(KEY).any() and not anna.duplicated(KEY).any()
print(f'model rows {len(anna):,}; processed rows {len(proc):,}')

# State labels: the same rule as the paper's California scope (paper_filters.ca_scope)
proc = ca_scope(proc, id_col='doc_id')
REBUILT.update({'state_name': 'located_state', 'in_ca_scope': 'in_california_scope',
                'oos_basis': 'out_of_state_basis'})

df = proc[KEY + list(REBUILT)].rename(columns=REBUILT).merge(
    anna[KEY + MODEL_COLS].rename(columns=MODEL_RENAME), on=KEY, how='left', validate='1:1')
assert len(df) == len(proc)

# tribal pages out (data sovereignty)
trib = tribal_mask(df, id_col='doc_id')
print(f'withheld tribal rows removed: {trib.sum():,}')
df = df[~trib].copy()

# document fields and file paths from the catalog (one per table)
cat = pd.read_csv(CAT, low_memory=False,
                  usecols=['doc_id', 'page_number', 'table_number', 'doc_title', 'year_published', 'usgs_url',
                           'table_csv', 'page_png', 'page_json'])
df = df.merge(cat, on=['doc_id', 'page_number', 'table_number'], how='left', validate='m:1')
missing = df.table_csv.isna() & df.page_json.isna()
print(f'rows whose table is not in the catalog: {missing.sum():,}')

df['out_of_state_basis'] = df.out_of_state_basis.replace('', pd.NA)
MODEL_OUT = [MODEL_RENAME.get(c, c) for c in MODEL_COLS]
REB_OUT = [v for k, v in REBUILT.items() if v != 'page_type']
order = (KEY + ['doc_title', 'year_published', 'usgs_url', 'page_type'] + REB_OUT + MODEL_OUT
         + ['table_csv', 'page_png', 'page_json'])
df = df[order].sort_values(KEY)
df.to_csv(OUT, index=False)

s = {
    'rows': len(df),
    'tables': len(df.drop_duplicates(KEY[:3])),
    'pages': len(df.drop_duplicates(KEY[:2])),
    'documents': df.doc_id.nunique(),
    'rows in California scope': int(df.in_california_scope.sum()),
    'rows outside California (point)': int(df.out_of_state_basis.eq('point').sum()),
    'rows outside California (page names only other states)': int(df.out_of_state_basis.eq('page').sum()),
    'rows with a located point (precise/approximate)': int(df.precision_class.isin(['precise', 'approximate']).sum()),
    'rows dated': int(df.year_start.notna().sum()),
    'withheld tribal rows removed': int(trib.sum()),
}
for k, v in df.precision_class.fillna('unlocated').value_counts().items():
    s[f'precision_class {k}'] = int(v)
pd.Series(s, name='value').to_csv(OUT.with_name('restored_metadata_per_location_summary.csv'), index_label='item')
print(pd.Series(s).to_string())
print('wrote', OUT, f'({OUT.stat().st_size / 1e6:.0f} MB)')
