"""
Quick look (Annette 2026-12-01): when did NWIS groundwater monitoring take off in California, compared with streams?

NWIS series lists downloaded 2026-06-10 (data through 10 Jun 2026):
  streams      ca_stream_sites_expanded_raw.csv: discharge 00060 (dv, uv), stage 00065 (uv), peaks (pk),
               field measurements (sv) -- the Figure 3 stream definition
  groundwater  ca_groundwater_sites_raw.csv: water level 72019 (gw field readings, dv, uv)
Per site: first year = earliest series begin_date, last year = latest series end_date.
  a  new sites per decade (decade of the first year)
  b  sites active per decade (every decade from first to last year; gaps inside a record are not visible in the
     series lists, so this can overstate activity a little)
Exploratory; not a paper figure.

Output: manuscript/figures/draft_nwis_sites_by_decade.png, data/analysis/nwis_sites/nwis_sites_by_decade.csv
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code/02_inventory'))
import fig_style as S  # noqa: E402
from water_palette import get_color_for  # noqa: E402

N = ROOT / 'data/analysis/nwis_sites'
S.apply()

st = pd.read_csv(N / 'ca_stream_sites_expanded_raw.csv', dtype={'site_no': str, 'parm_cd': str}, low_memory=False,
                 usecols=['site_no', 'data_type_cd', 'parm_cd', 'begin_date', 'end_date'])
st = st[((st.data_type_cd.isin(['dv', 'uv'])) & st.parm_cd.eq('00060')) | (st.data_type_cd.eq('uv') & st.parm_cd.eq('00065'))
        | st.data_type_cd.isin(['pk', 'sv'])]
gw = pd.read_csv(N / 'ca_groundwater_sites_raw.csv', dtype={'site_no': str, 'parm_cd': str}, low_memory=False,
                 usecols=['site_no', 'data_type_cd', 'parm_cd', 'begin_date', 'end_date'])
gw = gw[gw.data_type_cd.isin(['gw', 'dv', 'uv']) & gw.parm_cd.eq('72019')]

DEC = np.arange(1850, 2030, 10)
rows = []
for name, d in (('Stream Discharge', st), ('Groundwater', gw)):
    d = d.assign(b=pd.to_datetime(d.begin_date, errors='coerce').dt.year,
                 e=pd.to_datetime(d.end_date, errors='coerce').dt.year).dropna(subset=['b', 'e'])
    s = d.groupby('site_no').agg(b=('b', 'min'), e=('e', 'max'))
    first = (s.b // 10 * 10).value_counts()
    for dec in DEC:
        rows.append({'water_type': name, 'decade': dec, 'new_sites': int(first.get(dec, 0)),
                     'active_sites': int(((s.b < dec + 10) & (s.e >= dec)).sum())})
    print(name, 'sites', len(s), 'earliest', int(s.b.min()), 'latest', int(s.e.max()))
t = pd.DataFrame(rows)
t.to_csv(N / 'nwis_sites_by_decade.csv', index=False)
print(t.pivot(index='decade', columns='water_type', values=['new_sites', 'active_sites']).to_string())

fig, axes = plt.subplots(1, 2, figsize=(S.WIDTH, 2.8))
for ax, col, ttl in zip(axes, ['new_sites', 'active_sites'],
                        ['New NWIS sites per decade', 'NWIS sites active per decade']):
    for wt, lab in (('Stream Discharge', 'Stream gauges'), ('Groundwater', 'Groundwater wells')):
        x = t[t.water_type == wt]
        ax.plot(x.decade + 5, x[col], '-o', ms=3, lw=1.2, color=get_color_for(wt), label=lab)
    ax.set_title(ttl, loc='left', fontweight='bold')
    ax.set_xlim(1850, 2030)
    ax.set_xticks(range(1850, 2031, 20))
    ax.set_xlabel('Decade')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color=S.GRID, lw=0.6)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: S.num(v)))
axes[0].set_ylabel('Sites')
axes[0].legend(frameon=False, loc='upper left')
fig.text(0.01, 0.01, 'California; NWIS data through 10 June 2026 (2020s = 2020 to mid-2026).', fontsize=S.SMALL)
fig.tight_layout(rect=(0, 0.05, 1, 1))
out = ROOT / 'manuscript/figures/draft_nwis_sites_by_decade.png'
fig.savefig(out, dpi=300)
print('saved', out)
