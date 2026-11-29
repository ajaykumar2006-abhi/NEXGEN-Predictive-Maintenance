"""Reproducible acquisition of the UCI AI4I 2020 predictive-maintenance benchmark.

Source: AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository.
DOI: 10.24432/C5HS5C. License: CC BY 4.0. The dataset is a synthetic benchmark,
not live factory telemetry. Run from the NEXGEN project folder:
python data/download_data.py
"""
from __future__ import annotations

import tempfile
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
DESTINATION = PROJECT / "data" / "ai4i2020.csv"

RENAME = {
    "UDI": "udi",
    "Product ID": "product_id",
    "Type": "type",
    "Air temperature [K]": "air_temperature_k",
    "Process temperature [K]": "process_temperature_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
    "Machine failure": "machine_failure",
    "TWF": "twf",
    "HDF": "hdf",
    "PWF": "pwf",
    "OSF": "osf",
    "RNF": "rnf",
}


def download() -> None:
    print("Downloading the UCI AI4I 2020 benchmark...")
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "ai4i.zip"
        request = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0 (NEXGEN dataset acquisition script)"})
        with urllib.request.urlopen(request, timeout=120) as response, archive.open("wb") as target:
            target.write(response.read())
        with zipfile.ZipFile(archive) as zip_ref:
            zip_ref.extractall(tmp)
        source = Path(tmp) / "ai4i2020.csv"
        if not source.exists():
            raise RuntimeError("The expected ai4i2020.csv file was not present in the archive.")
        df = pd.read_csv(source).rename(columns=RENAME)
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DESTINATION, index=False)
    print(f"Wrote {len(df):,} equipment records to {DESTINATION}")


if __name__ == "__main__":
    download()
