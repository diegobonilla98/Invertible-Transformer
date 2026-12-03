# NOAA NDBC California offshore wind cohort

Use the NOAA National Data Buoy Center standard meteorological archives for stations 46013 (Bodega Bay), 46026 (offshore San Francisco), and 46042 (offshore Monterey). The source is each station-year's gzipped original file, named `<station>h<year>.txt.gz`. The [eligibility audit](../experiments/results/noaa_ndbc_wind_eligibility_v1.json) records the exact URL, compressed size and SHA-256 for all 30 files. [NOAA archive](https://www.ndbc.noaa.gov/data/historical/stdmet/) · [Station identifiers](https://www.ndbc.noaa.gov/mobile/region.php?reg=northwest_usa)

Use 2012–2019 for training and 2020–2021 for development. Reserve 2022–2023. The downloader and reader allowlist is limited to 2012–2021 at the three specified stations. The archived audit uses only these train and development files.

## Fields and fixed grid

Parse `YY MM DD hh mm WDIR WSPD` by header name, skip comment and units lines, and retain observations whose actual UTC timestamp year agrees with the archive filename. NOAA timestamps are UTC. Wind speed is in metres per second, and `WDIR` is the direction **from which** the wind comes, measured clockwise from true north. For angle \(\theta\) and speed \(s\), store `[eastward, northward]` as \((-s\sin\theta,-s\cos\theta)\). Map 360 degrees to zero and keep calm observations that have a numeric valid direction. The standard meteorological wind field represents a buoy reporting interval. Hourly slots below select one observed record. [NOAA field, time and missing-value definitions](https://www.ndbc.noaa.gov/faq/measdes.shtml) · [Wind conventions and averaging](https://www.ndbc.noaa.gov/obsdes.shtml)

Reject records with missing or variable direction, direction outside 0–360 degrees, or nonfinite speed or speed outside \([0,99)\) m/s. This excludes the archive's 999 degree and 99.0 m/s sentinels. Missing text and explicitly variable direction tokens are filtered. After those checks, group by station and UTC hour and select the valid observation with the latest reported minute inside that hour. If multiple valid rows share that minute, select the first source line. This yields a deterministic representative for histories with minute-50 records and histories with subhourly sampling. Empty hourly slots make the containing window ineligible.

Use one common grid anchored at 2012-01-01 00:00 UTC, with 128-hour windows beginning every 128 hours. Require all 128 slots and keep each window wholly within its chronological split. The loader sorts by UTC window start, then station ID. It returns FP32 Cartesian values, station IDs, UTC start times and calendar month labels. Windows are nonoverlapping within a station. Stations can share a time interval and can reflect the same regional weather.

## Archived eligibility

- **Training** has 980 eligible windows from 1,641 fixed-grid candidates. Station 46013 contributes 461 of 547, 46026 contributes 255 of 547, and 46042 contributes 264 of 547.
- **Development** has 311 eligible windows from 408 fixed-grid candidates. Station 46013 contributes 66 of 136, 46026 contributes 124 of 136, and 46042 contributes 121 of 136.
- Across the 30 files, 697,920 data rows produced 231,365 selected valid hours, including 262 calm hours. The parser skipped 18 out-of-year rows and discarded 21,390 rows for invalid wind fields. It counted 445,147 additional valid rows in already represented hours, zero exact-minute duplicates, and zero explicit variable-direction text tokens.

Coverage differs materially across stations and years. Station 46013 has 554 valid hourly slots in its 2021 archive and contributes three development windows with starts that year. Complete-window filtering therefore selects for available, uninterrupted records. The eligibility audit records valid-hour and window counts so downstream comparisons can retain station and calendar provenance. [Eligibility audit](../experiments/results/noaa_ndbc_wind_eligibility_v1.json)

Run `python -m experiments.noaa_ndbc_data` from the repository root. This downloads missing allowlisted archives to the ignored `tmp/data/noaa_ndbc_stdmet` cache and regenerates the JSON audit. Use `load_development()` for the two in-memory splits. The run performs parsing, grid construction and eligibility checks. [Loader](../experiments/noaa_ndbc_data.py)

The later prospective evaluation opened the six reserved files only after the training checkpoints and protocol were committed. Its receipt uses the same fixed grid and parsing rule and is preserved separately. The development loader remains restricted to its original years. [Confirmation report](noaa_ndbc_wind_results.md)
