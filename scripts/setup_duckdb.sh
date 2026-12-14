#!/usr/bin/env bash
set -euo pipefail

echo "============================================================"
echo "[1/4] Installing Python dependencies for GeoAgentic-RAG..."
echo "============================================================"
pip install -q --upgrade pip
pip install -q -r requirements.txt

echo "[2/4] Preparing data and extracted media directories..."
mkdir -p data/raw data/extracted_media
touch data/raw/.gitkeep data/extracted_media/.gitkeep

echo "[3/4] Installing and validating DuckDB extensions (spatial, vss, fts)..."
python3 - <<'PY'
import duckdb

con = duckdb.connect(":memory:")
for ext in ("spatial", "vss", "fts"):
    con.execute(f"INSTALL {ext};")
    con.execute(f"LOAD {ext};")

version = con.execute("SELECT version();").fetchone()[0]
geom_check = con.execute("SELECT ST_AsText(ST_Point(-34.877, -8.047));").fetchone()[0]
print(f"DuckDB v{version} ready | Extensions loaded: spatial, vss, fts | WGS84 test: {geom_check}")
con.close()
PY

echo "[4/4] Checking available memory in the environment:"
free -h || true
echo "Setup completed successfully!"
