# Surface Temperature Changes in the Midwestern United States (1980-2025)

Arnav Singh · EAPS 507 · Purdue University

How have annual surface temperature anomalies changed across the Midwestern
United States between 1980 and 2025, and how does change vary geographically?
Regional temperature changes matter to agriculture, weather patterns, and daily life.

## Data and region

This analysis uses NASA GISS GISTEMP v4 monthly Land-Ocean Temperature Index
anomalies on a regular 2° × 2° grid, with ERSSTv5 ocean data and 1200 km
smoothing. [NASA's download page](https://data.giss.nasa.gov/gistemp/data_v4.html)
was accessed on December 7, 2026. The file covers January 1880 to October 2026;
this analysis uses January 1980 to December 2025 (552 months, 46 complete years).
`tempanomaly` measures departures from the 1951-1980 baseline. Temperature
anomalies in K and °C have the same numerical value; no offset is needed.

The approximate Midwest box selects centers within 36-49° N, 105-80° W.
It includes neighboring areas and may omit parts of Midwest states. Selected
centers span 37-49° N and 105-81° W (7 × 13 cells); their plotted outer edges
span 36-50° N, 106-80° W. All 91 cells have complete monthly coverage and remain
in the fixed spatial mask. Missing anomalies are never filled with zero.
[provenance.json](data/provenance.json) records the exact download URL,
retrieval timestamp, filename, byte size and SHA-256 checksums. The snapshot
was retrieved on December 7, 2026 US Eastern time (December 8 UTC).
Raw data are ignored by Git.

## Setup and execution order

The project was validated with Python 3.12.16. Package versions are pinned in
`requirements.txt`; Cartopy, external map downloads, an editable installation,
and credentials are not required. Run these commands from the project root
in Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/download_data.py
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=180 notebooks/final_analysis.ipynb
```

If the launcher does not know Python 3.12, an alternative is
`python -m pip install --user uv`, then
`python -m uv venv --python 3.12 --seed .venv` (uv can download Python).
Then use the `.venv` commands above. On Linux/macOS, use
`python3.12 -m venv .venv` and `.venv/bin/python` in place of the Windows paths.
Use a different environment name to preserve an existing environment.

To work interactively, run `.\.venv\Scripts\python.exe -m jupyter lab`, open
[notebooks/final_analysis.ipynb](notebooks/final_analysis.ipynb), select the
environment's Python kernel, then restart and run all cells. Imports work from
the project root or `notebooks/`. The notebook includes executed outputs and
regenerates the figures and CSV/JSON tables in `results/`. Tests use small,
constructed datasets with known answers and run without network access or the
NASA file.

The downloader checks the local file's recorded checksum before reusing it.
`--refresh` retrieves NASA's latest revision and updates provenance. NASA can
revise historical values, so rerun the notebook and review the written results
after refreshing. Keep the original raw file for exact reproduction; raw data
are stored locally and excluded from Git.

## Method and findings

Four functions in [analysis_tools.py](src/analysis_tools.py) handle coordinate
selection, annual means, regional averaging, and spatial period differences.
Each cell's annual mean gives equal weight to the 12 months and requires all
12 values to be valid. Cosine(latitude) weights account for cell area when
averaging across the region. A descriptive OLS fit uses all 46 annual regional
values to describe the long-term trend without establishing statistical
significance or causation.

The slope is +0.241 °C/decade, corresponding to +1.086 °C of fitted change over
45 elapsed years. The fitted change differs from the observed endpoint
difference. The lowest annual regional temperature anomaly was −0.637 °C in
1996, and the highest was +2.267 °C in 2012.

The regional mean for 2016-2025 was 0.940 °C warmer than for 1980-1989.
All 91 cell differences are positive, ranging from +0.525 to +1.254 °C.
Warming in this smoothed grid was generally greater in the eastern part of the
study area and smaller in the northwest; the grid does not resolve local trends.

| Period | Years | Mean anomaly (°C relative to 1951-1980) |
|---|---:|---:|
| 1980-1989 | 10 | 0.295 |
| 1990-1999 | 10 | 0.482 |
| 2000-2009 | 10 | 0.745 |
| 2010-2019 | 10 | 0.876 |
| 2020-2025 (partial decade) | 6 | 1.399 |

Year-to-year variability is substantial. The coarse grid and 1200 km smoothing
limit local interpretation. The approximate box, observational uncertainty,
equal monthly weights, period choice, and historical revisions also affect the
results. The spatial range describes variation across cells, not an uncertainty
interval. Comparing winter and summer separately would be a useful next step.

## Outputs and verification

- [Annual anomalies and trend](figures/annual_anomalies.png).
- [Period means](figures/decadal_anomalies.png), including the six-year final group.
- [Equal-period spatial change](figures/spatial_change.png).

The figures are saved at 220 dpi and include units, sources, and region labels.
Captions and interpretations are in the notebook. [summary.json](results/summary.json)
contains the numerical results. CSV tables hold annual means, period means,
spatial differences, and missingness by year and cell.

In a fresh Python 3.12.16 environment, all 24 unit tests passed and the eight
notebook code cells ran without errors. The three figures and six result files
reproduced byte for byte. An independent calculation with netCDF4 and NumPy
agreed on ten numerical summaries at an absolute tolerance of 1e-12 and zero
relative tolerance.

## Download details and citations

The exact compressed source is
[NASA's gridded NetCDF download](https://data.giss.nasa.gov/pub/gistemp/gistemp1200_GHCNv4_ERSSTv5.nc.gz).
The standard-library downloader checks the HTTP length when available,
validates gzip decompression and NetCDF format, and records SHA-256 checksums.
It writes temporary files and atomically renames the validated download.
Later runs verify the checksum before reusing local data.

For a manual download, retrieve the same gzip file in a browser and decompress
it to `data/gistemp1200_GHCNv4_ERSSTv5.nc`. Compare its SHA-256 with
`data/provenance.json` using PowerShell:
`Get-FileHash data/gistemp1200_GHCNv4_ERSSTv5.nc -Algorithm SHA256`.
A matching hash identifies the recorded snapshot. For a different hash, keep
the original provenance and record the new download's URL, UTC retrieval time,
filename, byte count, and hashes before rerunning the analysis. HTTP metadata
must describe the new download.

References:

- GISTEMP Team, 2026: GISS Surface Temperature Analysis (GISTEMP), version 4.
  NASA Goddard Institute for Space Studies. Dataset accessed on the UTC date
  in `data/provenance.json`, at https://data.giss.nasa.gov/gistemp/.
- Lenssen, N., G. A. Schmidt, M. Hendrickson, P. Jacobs, M. Menne, and R. Ruedy
  (2024): A GISTEMPv4 observational uncertainty ensemble. Journal of Geophysical
  Research: Atmospheres, 129, e2023JD040179.
  https://doi.org/10.1029/2023JD040179.
