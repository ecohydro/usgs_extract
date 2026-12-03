# Presentation animations (not paper figures)

Animated GIFs of the paper figures for slides (16:9, 1600 x 900 px, large text, paper colours).
Output: `manuscript/presentation/` (each GIF also has a `_last_frame.png`). Run from this folder with
`Programs\Python\Python313\python.exe <script>`; each script checks its numbers against the paper figure
and prints them.

| GIF | Script | Animation | Reads |
|---|---|---|---|
| `fig1_measurements_by_decade.gif` | `anim_fig1_measurements.py` | bars grow decade by decade, running total | catalog (same selection as notebook 01) |
| `fig3_nwis_stream.gif`, `fig3_nwis_groundwater.gif` | `anim_fig3_nwis.py` | bars by decade + HUC12 map filling in through each decade; last frame = paper classes | site_activity.py; checked vs `fig3_stats.csv` |
| `fig4_santa_ynez.gif` | `anim_fig4_santa_ynez.py` | static map (all sites); Gibraltar flow draws year by year 1902-1979 | site_activity.py, `gibraltar_annual.csv` |
| `fig5_solano.gif` | `anim_fig5_solano.py` | grid fills 1918-1979, periods marked, change map appears | `fig5_coverage_grid.csv`, `fig5_change_*.csv` (re-run the paper script first if data change) |
| `fig1_pie.png` (transparent), `fig1_with_pie.png` | `fig1_pie.py` | static: share of measurements by water category; slide version = Figure 1 final frame with the pie inset | catalog (same selection as notebook 01); shares in `fig1_pie_shares.csv` |

`anim_common.py`: slide style + GIF writer (one shared palette, per-frame durations).
