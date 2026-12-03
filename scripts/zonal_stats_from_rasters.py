"""
Compute per-ward satellite statistics from the 30 m rasters published with the
open "urban-heat-bengaluru" workshop data pack, and export the ERA5 daily table.

    pip install rasterio pyarrow
    python scripts/zonal_stats_from_rasters.py

Downloads (once) from
  https://github.com/amanbagrecha/urban-heat-bengaluru/releases/download/data-v1/wardheat-datapack.zip
  grid30/lst_day.tif      Landsat 8/9 surface temperature, Mar–May 2022–26 median, ~10:40 IST (USGS, public domain)
  grid30/lst_night.tif    MODIS Terra+Aqua night surface temperature median, 1 km resampled to 30 m (NASA, public domain)
  grid30/canopy_frac.tif  Tree canopy ≥ 3 m fraction (Meta / WRI canopy height v1, CC BY 4.0)
  tables/era5_daily.parquet  ERA5 daily Tmax / Tmin / RH for Bengaluru, 1991– (Copernicus C3S)

Writes
  data/raw/ward_satellite_landsat_canopy.csv   ward_no, LST_Day_C, LST_Night_C, Canopy_Pct
  data/raw/era5_daily_bengaluru.csv            date, tmax, tmin, rh_mean
"""
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from rasterio.warp import transform_geom

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CACHE = ROOT / ".cache" / "wardheat"
PACK_URL = "https://github.com/amanbagrecha/urban-heat-bengaluru/releases/download/data-v1/wardheat-datapack.zip"
LAYERS = {"LST_Day_C": "grid30/lst_day.tif", "LST_Night_C": "grid30/lst_night.tif", "Canopy_Pct": "grid30/canopy_frac.tif"}


def ensure_pack() -> Path:
    if (CACHE / "grid30" / "lst_day.tif").exists():
        return CACHE
    CACHE.mkdir(parents=True, exist_ok=True)
    print("Downloading data pack (~14 MB)…")
    data = urllib.request.urlopen(PACK_URL, timeout=300).read()
    zipfile.ZipFile(io.BytesIO(data)).extractall(CACHE)
    return CACHE


def main(pack: Path):
    wards = json.loads((RAW / "bbmp_wards_2011_datameet.geojson").read_text())
    rasters = {k: rasterio.open(pack / p) for k, p in LAYERS.items()}
    arrays = {k: r.read(1) for k, r in rasters.items()}
    ref = rasters["LST_Day_C"]

    rows = []
    for f in wards["features"]:
        geom = transform_geom("EPSG:4326", ref.crs, f["geometry"])
        inside = ~geometry_mask([geom], out_shape=ref.shape, transform=ref.transform)
        row = {"ward_no": int(f["properties"]["WARD_NO"]), "pixels_30m": int(inside.sum())}
        for k, a in arrays.items():
            v = a[inside]
            row[k] = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
        rows.append(row)
    out = pd.DataFrame(rows).sort_values("ward_no")
    out["Canopy_Pct"] *= 100
    out = out.round({"LST_Day_C": 2, "LST_Night_C": 2, "Canopy_Pct": 2})
    assert out[list(LAYERS)].notna().all().all(), "some wards fall outside the rasters"
    out.to_csv(RAW / "ward_satellite_landsat_canopy.csv", index=False)

    era5 = pd.read_parquet(pack / "tables" / "era5_daily.parquet").reset_index()
    era5 = era5.rename(columns={"time": "date"})[["date", "tmax", "tmin", "rh_mean"]]
    era5["date"] = pd.to_datetime(era5["date"]).dt.date
    era5.to_csv(RAW / "era5_daily_bengaluru.csv", index=False)
    print(f"{len(out)} wards, ERA5 {era5['date'].min()} → {era5['date'].max()} ({len(era5)} days)")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ensure_pack())
