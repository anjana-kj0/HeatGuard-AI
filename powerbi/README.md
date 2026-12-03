# Power BI report — updating to the new data

`HeatGuardAI_dashboard.pbix` was built in the Power BI service and imports two tables:

| Table | File | Columns the visuals use |
|---|---|---|
| `ward_priority_topsis` | `data/processed/ward_priority_topsis.csv` | Ward, Pop_Density, Green_Cover, Heat_Intensity, TOPSIS_SCORE, PRIORITY_RANK, ALERT_LEVEL |
| `ward_locations` | `data/processed/ward_locations.csv` | Ward, lat, lon |

`scripts/build_ward_data.py` regenerates both files **with the same column names**, now for all 198 wards
and from measured data:

| Column | Now means |
|---|---|
| `Heat_Intensity` | Summer daytime surface temperature, °C (Landsat, Mar–May 2022–26) — was a 0–100 index |
| `Pop_Density` | Census 2011 people per km² |
| `Green_Cover` | % of ward area that is green (Sentinel-2 Dynamic World) |
| `TOPSIS_SCORE`, `PRIORITY_RANK` | Vulnerability score and rank from the app's TOPSIS (default weights) |
| `ALERT_LEVEL` | Vulnerability class as a colour: RED = Very High, ORANGE = High, YELLOW = Moderate, GREEN = Low |

New columns are added at the end (Heat_Roof_Pct, SCST_Pct, Built_Up, Population, LST_Night_C, Canopy_Pct,
SEVERITY_BAND) for new visuals.

## Refresh steps (Power BI Desktop)

1. Open `HeatGuardAI_dashboard.pbix` in Power BI Desktop (download it from the service first if needed).
2. **Transform data → Data source settings** → for each CSV, **Change Source…** and point it at the file in
   `data/processed/` on your machine.
3. **Close & Apply**, then **Refresh**. All existing visuals keep working because the column names are unchanged.
4. Rename the axis title of any visual using `Heat_Intensity` to "Surface temperature (°C)" — its unit changed.
5. Optional: add `Heat_Roof_Pct` and `SCST_Pct` to the ward table visual.

The `.pbix` data model is stored in a compressed binary format that can only be edited inside Power BI, so these
steps have to be done there.
