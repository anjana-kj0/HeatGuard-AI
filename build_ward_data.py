"""
Build HeatGuard AI's ward dataset from the raw public sources in data/raw/.

    python scripts/build_ward_data.py

Inputs (see data/raw/SOURCES.md for provenance and licences)
  bbmp_wards_2011_datameet.geojson   198 BBMP ward polygons (2010 delimitation)
  census2011_population.csv          Census 2011 ward population, SC, ST
  census2011_housing.csv             Census 2011 Houselisting: roof material, house condition
  ward_lst_modis_2022_2024.csv       MODIS daytime land surface temperature, 2022–2024 all-season mean
  ward_landcover_dynamicworld.csv    Sentinel-2 Dynamic World green / built-up share, zone
  ward_satellite_landsat_canopy.csv  Landsat summer day LST, MODIS night LST, tree canopy
                                     (made by scripts/zonal_stats_from_rasters.py)

Outputs (data/processed/)
  wards.csv                          one row per ward, all indicators (used by the app)
  heatguard_ward_boundaries.geojson  simplified polygons for the map
  ward_locations.csv                 centroids (kept for the Power BI report)
  ward_priority_topsis.csv           scores in the original column layout (Power BI report)
  daily_weather_era5.csv             ERA5 daily Tmax/Tmin/RH for Bengaluru (Climate History, hazard normals)
"""
import json
import math
import sys
from pathlib import Path

import pandas as pd
from shapely.geometry import mapping, shape
import shapely
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

LAT0 = 12.97  # for a local equal-area projection (error < 0.5 % across the city)
KX = 111.320 * math.cos(math.radians(LAT0))  # km per degree longitude
KY = 110.574                                   # km per degree latitude


def area_km2(geom) -> float:
    return shapely.transform(geom, lambda xy: xy * np.array([KX, KY])).area


def main():
    geo = json.loads((RAW / "bbmp_wards_2011_datameet.geojson").read_text())
    rows, features = [], []
    for f in geo["features"]:
        p = f["properties"]
        geom = shape(f["geometry"]).buffer(0)
        ward_no = int(p["WARD_NO"])
        pt = geom.representative_point()
        rows.append({"ward_no": ward_no, "Ward": p["WARD_NAME"].strip(),
                     "lat": round(pt.y, 6), "lon": round(pt.x, 6), "area_km2": area_km2(geom)})
        simple = geom.simplify(0.0003, preserve_topology=True)
        gj = json.loads(json.dumps(mapping(simple)), parse_float=lambda s: round(float(s), 5))
        features.append({"type": "Feature", "geometry": gj, "properties": {"Ward_No": ward_no}})
    wards = pd.DataFrame(rows)

    pop = pd.read_csv(RAW / "census2011_population.csv")
    house = pd.read_csv(RAW / "census2011_housing.csv")
    lst = pd.read_csv(RAW / "ward_lst_modis_2022_2024.csv")
    lc = pd.read_csv(RAW / "ward_landcover_dynamicworld.csv")
    sat = pd.read_csv(RAW / "ward_satellite_landsat_canopy.csv").drop(columns="pixels_30m")

    df = (wards.merge(pop, on="ward_no", validate="1:1")
               .merge(house, on="ward_no", validate="1:1")
               .merge(lst, on="ward_no", validate="1:1")
               .merge(lc, on="ward_no", validate="1:1")
               .merge(sat, on="ward_no", validate="1:1"))
    assert len(df) == 198, f"expected 198 wards, got {len(df)}"

    df["Zone"] = df["Zone"].replace({"Rajarajeshwari Nagar": "Rajarajeswari Nagar"})
    df["Population"] = df["population"]
    df["Pop_Density"] = (df["population"] / df["area_km2"]).round(0)
    df["SCST_Pct"] = ((df["pop_sc"] + df["pop_st"]) / df["population"] * 100).round(2)
    df = df.rename(columns={"Mean_LST_C": "LST_MODIS_C", "Green_Pct": "Green_Cover", "BuiltUp_Pct": "Built_Up",
                            "pct_heat_roof": "Heat_Roof_Pct", "pct_dilapidated": "Dilapidated_Pct"})
    df["area_km2"] = df["area_km2"].round(3)
    cols = ["ward_no", "Ward", "Zone", "lat", "lon", "area_km2", "Population", "Pop_Density",
            "LST_Day_C", "LST_Night_C", "LST_MODIS_C", "Canopy_Pct", "Green_Cover", "Built_Up",
            "Heat_Roof_Pct", "Dilapidated_Pct", "SCST_Pct"]
    df = df[cols].sort_values("ward_no").reset_index(drop=True)
    if df["Ward"].duplicated().any():
        dup = df["Ward"].duplicated(keep=False)
        df.loc[dup, "Ward"] = df.loc[dup, "Ward"] + " (" + df.loc[dup, "ward_no"].astype(str) + ")"
    df.to_csv(OUT / "wards.csv", index=False)

    # Polygons with names/zones attached
    info = df.set_index("ward_no")[["Ward", "Zone"]]
    for f in features:
        n = f["properties"]["Ward_No"]
        f["properties"].update({"Ward_Name": info.loc[n, "Ward"], "Zone": info.loc[n, "Zone"]})
    (OUT / "heatguard_ward_boundaries.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": features}, separators=(",", ":")))

    # Files in the original layout, for the Power BI report
    df[["Ward", "lat", "lon"]].to_csv(OUT / "ward_locations.csv", index=False)
    from heatguard.risk import score_vulnerability
    from heatguard import config
    scored, _ = score_vulnerability(df)
    legacy_alert = {"Very High": "RED", "High": "ORANGE", "Moderate": "YELLOW", "Low": "GREEN"}
    pbi = scored.assign(
        Heat_Intensity=scored["LST_Day_C"],
        TOPSIS_SCORE=scored["VULN_SCORE"].round(4),
        PRIORITY_RANK=scored["VULN_RANK"],
        ALERT_LEVEL=scored["VULN_CLASS"].map(legacy_alert),
        SEVERITY_BAND=scored["VULN_CLASS"].str.lower(),
    ).sort_values("PRIORITY_RANK")
    pbi[["Ward", "Zone", "Pop_Density", "Green_Cover", "Heat_Intensity", "Heat_Roof_Pct", "SCST_Pct",
         "Built_Up", "Population", "LST_Night_C", "Canopy_Pct", "TOPSIS_SCORE", "PRIORITY_RANK", "ALERT_LEVEL", "SEVERITY_BAND"]
        ].to_csv(OUT / "ward_priority_topsis.csv", index=False)

    era5 = pd.read_csv(RAW / "era5_daily_bengaluru.csv")
    era5.rename(columns={"date": "DATE", "tmax": "T2M_MAX", "tmin": "T2M_MIN", "rh_mean": "RH2M"}).to_csv(
        OUT / "daily_weather_era5.csv", index=False)

    print(f"Built {len(df)} wards → {OUT}")
    print(scored["VULN_CLASS"].value_counts().reindex(config.VULN_CLASSES[::-1]).to_string())


if __name__ == "__main__":
    main()
