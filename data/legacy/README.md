# Legacy files

`early_warning_output.csv` is the original pipeline's daily weather file (2013–2024, NASA POWER-style
`T2M_MAX`, `T2M_MIN`, `RH2M`). It is no longer used by the app: Climate History and the hazard normals now use
ERA5 daily data for 1991–2026 (`data/processed/daily_weather_era5.csv`), which is longer and has a documented source.
Compared with ERA5 over 2013–2024 this file is ~1.75 °C warmer for daily maximum temperature (correlation 0.86).
