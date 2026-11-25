# Environmental inequality in Rome

*Official statistics, Earth observation and machine learning for mapping socioeconomic
disparities in proximity to public green space* — project for the course **Big Data for
Official Statistics** (A.Y. 2026–2027).

Do residents of socio-economically disadvantaged areas of Rome have less proximity to public
green space? The project combines the ISTAT permanent census 2023 by census section, Copernicus
Urban Atlas 2021 and Sentinel-2 images. A Self-Organizing Map builds socioeconomic profiles
of the sections and a Random Forest, validated on spatial blocks, measures how well social
characteristics predict proximity to green. Stratified comparisons look at what goes with the
lack of proximity, and what-if scenarios show which new green would reduce the gap.

- **RQ1** – Which socioeconomic profiles emerge from the census sections of Rome (SOM)?
- **RQ2** – Does potential proximity to public green differ between the socioeconomic profiles?
- **RQ3** – How well do socioeconomic characteristics alone predict the WHO-inspired proximity (Random Forest)?
- **RQ4** – Where do low proximity and socioeconomic disadvantage overlap (priority zones)?

## Structure

```
data/raw/         downloaded data (not versioned)
data/interim/     intermediate layers (green areas, street trees, NDVI composite)
data/processed/   clean sections, indicators, profiles
notebooks/        one notebook per KDD phase + utils.py (shared helper functions)
figures/          figures used in the presentation
reports/          exclusion log and tables for the presentation
presentation/     final slides (presentation.pdf, presentation.pptx, and LaTeX Beamer source presentation.tex)
```

The presentation consists of 15 main slides (question, data, processing, analysis, machine
learning, conclusions), a closing thank-you slide, a course-concepts map for the discussion,
and an appendix (`A1`–`A28`) with full methodological details, robustness checks and references.
The LaTeX source (`presentation/presentation.tex`) compiles with XeLaTeX (e.g. `tectonic presentation.tex`).

| Notebook | KDD phase | Content |
|---|---|---|
| `01_data_selection.ipynb` | Selection | sources, files, variables, filters, IDISE linkage, Urban Atlas coverage |
| `02_data_preprocessing.ipynb` | Pre-processing | census–geometry join, reference population, Urban Atlas, Sentinel-2 composite |
| `03_data_quality.ipynb` | Pre-processing (quality) | ESS criteria in the course dimensions, types of error, unknown-access green, Urban Atlas vs NDVI, threshold, MAUP |
| `04_indicators.ipynb` | Transformation | indicators E1–E6 (E6 with a two-step floating catchment) and S1–S10, context indicator C1, dimensions, correlations, standardisation |
| `05_exploratory_analysis.ipynb` | Transformation (descriptive analysis) | distributions, maps, residents with proximity, Moran's I |
| `06_unsupervised_learning.ipynb` | Data mining | SOM, Ward profiles, comparison with k-means (compactness and repeatability) |
| `07_evaluation_interpretation.ipynb` | Interpretation | proximity by profile, concentration index, tests, NDVI dates check, sensitivity (gap by variant), robustness (seeds, majority vote, k-means, no clustering), diagnosis (geography, urban form, age), MAUP, IDISE, priority zones and IDISE thresholds, scenarios |
| `08_supervised_learning.ipynb` | Data mining | Random Forest with spatial and random validation, comparison with a tree and a logistic regression, fit check, supervision bias (other target definitions), permutation importance, urban-form check, larger spatial blocks |
| `09_communication.ipynb` | Interpretation (communication) | key results, tables for the slides, course concepts, challenges, limitations |

Run the notebooks in order: each one reads the output of the previous ones. Notebook 09,
section 5, summarises how the course concepts are used in the project.

## Environment

```bash
conda env create -f environment.yml
conda activate greenrome
python -m ipykernel install --user --name greenrome --display-name "Python (greenrome)"
```

## Data

All sources are public and free. Put them in `data/raw/` as follows (zip files stay zipped):

| Source | Where to get it | Folder |
|---|---|---|
| ISTAT census 2023 by section (`Comuni_2023.zip`) | [ISTAT – dati per sezioni di censimento](https://www.istat.it/notizia/dati-per-sezioni-di-censimento/) | `istat/` |
| ISTAT territorial bases 2021, Lazio (`R12_21.zip`) | [ISTAT – basi territoriali](https://www.istat.it/notizia/basi-territoriali-e-variabili-censuarie/) | `istat/` |
| ISTAT IDISE 2021, Rome (`Roma_IDISE_2021.zip`) | [ISTAT – IDISE 2021](https://www.istat.it/comunicato-stampa/dati-disagio-socio-economico-livello-sub-comunale-idise-anno-2021/) | `istat/` |
| Urban Atlas 2021, Roma IT001L3 (FlatGeobuf) | [Copernicus Land](https://land.copernicus.eu/en/products/urban-atlas) (free account) | `urban_atlas/` |
| Street Tree Layer 2021, Roma IT001L3 (FlatGeobuf) | [Copernicus Land](https://land.copernicus.eu/en/products/urban-atlas) (free account) | `street_tree_layer/` |
| Sentinel-2 L2A, summer 2021, tiles T33TTG and T33TUG (bands B04, B08, SCL) | [Earth Search on AWS](https://earth-search.aws.element84.com/v1) (Copernicus data, no account) | `sentinel2/<scene>/` + `scenes.csv` |

The full rerun of 24 November 2026 used Urban Atlas 2021 release V01_R01 (31 August 2026, which adds a
`pop2021` column) and Street Tree Layer 2021 release V01_R02, downloaded from WEkEO (datasets
`EO:CLMS:DAT:UA_LCU_3_YEARLY_2021` and `EO:CLMS:DAT:UA_STL_3_YEARLY_2021`, free account). The layers
match the earlier download (107,900 Urban Atlas polygons with the same counts and areas for the green
classes; 70,907 street-tree polygons), and the tables in `reports/` are reproduced.

### Sentinel-2 scenes

The scenes come from the collection `sentinel-2-l2a` of Earth Search (STAC API), tiles
T33TTG and T33TUG, June–August 2021. Scenes were selected to cover the whole tile (less than
5% of missing pixels) with cloud cover below 10%, at most two per month and tile, in the
original processing (baseline 03.xx, reflectance = value / 10000, no offset). For T33TTG no
August scene meets both conditions. For each scene the bands B04 (red), B08 (near infrared)
and SCL (scene classification) are saved as `data/raw/sentinel2/<scene>/B04.tif`, `B08.tif`
and `SCL.tif`, cropped to the bounding box of Rome plus 1 km (EPSG:32633, x 269000–323070,
y 4613750–4669940 for the 10 m bands). `scenes.csv`, in the same folder, has one row per
scene with the columns `scene`, `date`, `tile`, `cloud_cover`, `nodata_pixels` and
`processing_baseline`. The nine scenes are:

| Scene | Date | Tile | Cloud cover (%) | Baseline |
|---|---|---|---|---|
| `S2B_33TTG_20210604_0_L2A` | 2021-06-04 | 33TTG | 3.20 | 03.00 |
| `S2B_33TTG_20210614_0_L2A` | 2021-06-14 | 33TTG | 1.25 | 03.00 |
| `S2B_33TTG_20210724_0_L2A` | 2021-07-24 | 33TTG | 0.08 | 03.01 |
| `S2A_33TTG_20210729_0_L2A` | 2021-07-29 | 33TTG | 0.16 | 03.01 |
| `S2B_33TUG_20210604_0_L2A` | 2021-06-04 | 33TUG | 7.33 | 03.00 |
| `S2B_33TUG_20210724_0_L2A` | 2021-07-24 | 33TUG | 0.36 | 03.01 |
| `S2A_33TUG_20210729_0_L2A` | 2021-07-29 | 33TUG | 0.15 | 03.01 |
| `S2A_33TUG_20210808_0_L2A` | 2021-08-08 | 33TUG | 8.26 | 03.01 |
| `S2B_33TUG_20210813_0_L2A` | 2021-08-13 | 33TUG | 8.99 | 03.01 |

## Methodological choices

- Unit of analysis: residential census sections of inhabited centres with at least 50
  residents (20 and 100 as sensitivity); fictitious sections are excluded.
- Main indicator: public green (Urban Atlas 14110) of at least 0.5 ha within 300 m of the
  representative point of the section, inspired by the WHO recommendation. It measures
  potential proximity in a straight line, not actual walking access.
- Street-tree cover (E5) is computed on the part of the section inside the urban mask of the
  Street Tree Layer, the only area where trees are mapped.
- The SOM uses only the socioeconomic indicators; environmental indicators are only used to
  compare the profiles. The main comparison is repeated with 5 SOM seeds and 4–6 profiles,
  with a majority vote of the five maps and without the SOM (quintiles of the indicators).
  A logistic regression is used only as a baseline for the Random Forest, in the same nested
  spatial cross-validation (notebook 08).
- The inequality is summarised by a concentration index of the lack of proximity along
  education, reported also in the version corrected for a yes/no outcome (Erreygers, 2009).
- The diagnosis uses only stratified shares (within municipi, zone urbanistiche, building
  types, shares of children and older residents aged 65+). Priority sections have two levels:
  both conditions (disadvantaged profile and zone with IDISE above 100) or only one. The
  scenarios recompute E1 after changing the status of existing Urban Atlas polygons: they are
  what-if upper bounds, not forecasts.
- Every result is an association, not a causal effect.
