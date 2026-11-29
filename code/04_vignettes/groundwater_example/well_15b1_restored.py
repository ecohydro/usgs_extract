"""
All restored readings for well 8N/1E-15B1 (NWIS 383248121505501), for Figure 5 panel b (Annette 2026-11-28).

Sources (depth to water, ft below land-surface datum, as printed):
  WSP 1464 (doc 2809, p. 603)                         1931-1951  parsed by solano_wsp1464_parse.py (static readings)
  Ground-water levels in the U.S. 1961-65 (doc 2257)   p64 table 2
  Water resources data for California 1966-68 (doc 70038406)  p260 table 3
  Water resources data for California WY1975, 1976, 1977 (docs 56363, 56405, 56792)  p415/p402/p437 table 3
Values over 100 ft are dropped: decimal points lost in digitizing ("334.0" for 33.40; 3 values in doc 2257).

Output: data/analysis/gw_example/well_15b1_restored_readings.csv  (date, depth_ft, doc_id, source)
"""
import csv
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DIG = ROOT / 'data/digitized'
G = ROOT / 'data/analysis/gw_example'
MON = dict(JAN=1, FEB=2, MAR=3, APR=4, MAY=5, JUN=6, JUNE=6, JUL=7, JULY=7, AUG=8, SEP=9, SEPT=9, OCT=10, NOV=11,
           DEC=12)


def mon(s):
    s = s.upper().strip('. ')
    return MON.get(s) or MON.get(s[:4]) or MON.get(s[:3])


def column_major(entries):
    """entries: [(month_text_or_None, day_text, value)] in reading order; year carried forward, +1 when the month
    goes backwards (December -> January)."""
    out, year, last_m, last_month = [], None, None, None
    for m_txt, d_txt, v in entries:
        y = re.search(r'(19\d\d)', d_txt)
        mm = re.match(r'\s*([A-Za-z]+)\.?\s*(\d+)', d_txt)
        if mm and mon(mm.group(1)):
            month, day = mon(mm.group(1)), int(mm.group(2))
        else:
            month, day = (mon(m_txt) if m_txt else last_month), int(re.match(r'\s*(\d+)', d_txt).group(1))
        if y:
            year = int(y.group(1))
        elif last_m is not None and month < last_m:
            year += 1
        last_m, last_month = month, month
        out.append((pd.Timestamp(year, month, day), v))
    return out


rows = []
# WSP 1464
rd = pd.read_csv(G / 'solano_wsp1464_readings.csv', parse_dates=['date'])
r = rd[(rd.well == '8/1E-15B1') & rd.footnote.isna() & rd.depth_ft.notna() & rd.note.isna()]
rows += [(d, v, 2809, 'WSP 1464 (1960)') for d, v in zip(r.date, r.depth_ft)]

# doc 2257 p64 t2: four groups of (month, day[, year], value), column-major
t = list(csv.reader(open(DIG / '2257/page_64/2257_page_64_table2.csv', encoding='utf-8')))
ent = [(r_[3 * g], r_[3 * g + 1], r_[3 * g + 2]) for g in range(4) for r_ in t if r_[3 * g + 1].strip()]
rows += [(d, v, 2257, 'Ground-water levels in the U.S. 1961-65 (1968)') for d, v in column_major(ent)]

# doc 70038406 p260 t3: group 0 = (month, day[, year], value); groups 1-3 = (date, value)
t = list(csv.reader(open(DIG / '70038406/page_260/70038406_page_260_table3.csv', encoding='utf-8')))[1:]
ent = [(r_[0], r_[1], r_[2]) for r_ in t if r_[1].strip()]
for c in (3, 5, 7):
    ent += [(None, r_[c], r_[c + 1]) for r_ in t if len(r_) > c + 1 and r_[c].strip()]
rows += [(d, v, 70038406, 'Water resources data for California 1966-68 (1970)') for d, v in column_major(ent)]

# WY books: (date, value) pairs per row; year from the water year
for doc, pg, wy in [(56363, 415, 1975), (56405, 402, 1976), (56792, 437, 1977)]:
    for r_ in list(csv.reader(open(DIG / f'{doc}/page_{pg}/{doc}_page_{pg}_table3.csv', encoding='utf-8')))[1:]:
        c = [x for x in r_ if x != '']
        for i in range(0, len(c) - 1, 2):
            mm = re.match(r'([A-Z]+)\.?\s*(\d+)', c[i].upper())
            if mm and mon(mm.group(1)):
                mo = mon(mm.group(1))
                rows.append((pd.Timestamp(wy - 1 if mo >= 10 else wy, mo, int(mm.group(2))), c[i + 1], doc,
                             f'Water resources data for California WY{wy}'))

df = pd.DataFrame(rows, columns=['date', 'depth_ft', 'doc_id', 'source'])
df['depth_ft'] = pd.to_numeric(df.depth_ft, errors='coerce')
bad = df.depth_ft.isna() | (df.depth_ft > 100)
print(f'dropped {bad.sum()} unreadable or lost-decimal values:',
      df.loc[bad, ['date', 'depth_ft', 'doc_id']].to_string(index=False))
df = df[~bad].sort_values('date').drop_duplicates('date')
df.to_csv(G / 'well_15b1_restored_readings.csv', index=False)
print(df.groupby('source').date.agg(['count', 'min', 'max']).to_string())
