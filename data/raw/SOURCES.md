# Raw data sources

Everything in `data/processed/wards.csv`, `heatguard_ward_boundaries.geojson`, `ward_locations.csv` and
`ward_priority_topsis.csv` is rebuilt from these files by:

```bash
python scripts/zonal_stats_from_rasters.py   # satellite ward statistics + ERA5 (needs rasterio, pyarrow)
python scripts/build_ward_data.py
```

All tables are keyed by **BBMP ward number 1–198** (2010 delimitation, used by the 2011 Census).

| File | Content | Original source | Licence |
|---|---|---|---|
| `bbmp_wards_2011_datameet.geojson` | 198 ward polygons, names | BBMP 2010 delimitation, via DataMeet — https://github.com/datameet/Municipal_Spatial_Data (`Bangalore/BBMP_oldWards.geojson`). Its population and area fields are not used (the population is the 2001 base and the area field is malformed). | CC BY-SA 2.5 India |
| `census2011_population.csv` | Ward population, SC and ST population | Census of India 2011 ward-wise Primary Census Abstract, as published by OpenCity (https://data.opencity.in/dataset/bengaluru-census-2011). Transcription from https://github.com/viswateja2727/CM617 (`data/raw/census2011_wardwise.csv`); cross-checked against an independent copy (https://github.com/sahid-alam/heatlens): 198/198 wards identical; totals 8.44 million. | Government of India open data |
| `census2011_housing.csv` | % households with heat-trapping roofs (G.I./metal/asbestos sheets, plastic/polythene, grass/thatch/bamboo/wood/mud), % dilapidated houses | Census of India 2011 Houselisting tables via OpenCity, as compiled in https://github.com/sahid-alam/heatlens (`data/processed/wards.csv`) | Government of India open data |
| `ward_lst_modis_2022_2024.csv` | Mean daytime land surface temperature per ward, °C | NASA MODIS MOD11A2 (LST_Day_1km), 1 Jan 2022 – 31 Dec 2024, ward mean in Google Earth Engine, from https://github.com/Rupali-Gauravaram/bengaluru-uhi-prediction | MIT (see `LICENSE_bengaluru-uhi-prediction.txt`) |
| `ward_landcover_dynamicworld.csv` | Green cover %, built-up %, administrative zone | Sentinel-2 Dynamic World, same repository | MIT |
| `ward_satellite_landsat_canopy.csv` | Per-ward mean of: Landsat 8/9 summer (Mar–May 2022–26 median, ~10:40 IST) daytime surface temperature; MODIS Terra+Aqua night surface temperature; tree canopy ≥ 3 m fraction | 30 m rasters from the open data pack of https://github.com/amanbagrecha/urban-heat-bengaluru (release `data-v1`); zonal means computed by `scripts/zonal_stats_from_rasters.py` | Landsat & MODIS: public domain (USGS/NASA). Canopy: Meta / WRI High Resolution Canopy Height, CC BY 4.0 |
| `era5_daily_bengaluru.csv` | Daily Tmax, Tmin, mean RH for Bengaluru, 1991-01-01 → 2026-09-30 | ERA5 reanalysis (Copernicus Climate Change Service), from the same data pack | Copernicus licence — "Contains modified Copernicus Climate Change Service information" |
| `bengaluru_monthly_mean_temp_1901_2002.csv` | Monthly mean temperature, Bengaluru, 1901–2002 | Open Bangalore data repository — https://github.com/openbangalore/bangalore (`Weather/Temperature`) | ODbL |

## Quality checks done

* Census 2011 population matches the official ward figures for spot-checked wards (e.g. ward 1: 34,783; ward 6: 71,855; ward 10: 36,396; ward 80: 35,228; ward 196: 45,608).
* Green cover agrees closely with two independent Sentinel-2 / NDVI extractions (Spearman ρ = 0.94–0.97).
* The all-season 1 km MODIS LST agrees only moderately with Landsat summer LST (ρ ≈ 0.45), so the app uses the
  30 m Landsat summer temperature as its heat-exposure indicator; the MODIS column is kept for reference.
* ERA5 vs the old NASA POWER-style file (2013–2024): correlation 0.86, ERA5 ~1.75 °C cooler for Tmax. ERA5's
  hottest day, 28 Apr 2024 (37.3 °C), matches the record-breaking April 2024 heat in Bengaluru.

## Not available at ward level

No published, measured ward-level data was found for drinking-water access or elderly population share, so
they are no longer used (the earlier version of this project used generated placeholder values for them).
