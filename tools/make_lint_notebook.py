"""Generate the "Check Your Dataset Metadata Before Upload" Kaggle notebook (kaggle-dataset-lint walkthrough).

Usage: python -I tools/make_lint_notebook.py
Output: notebooks/check-your-dataset-metadata-before-upload/ (.ipynb + kernel-metadata.json).
Public (approved 2026-12-15). It needs internet on Kaggle (pip install).
"""
import json
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1] / "notebooks"
OWNER = "teddybrown414"
SLUG = "check-your-dataset-metadata-before-upload"
TITLE = "Check Your Dataset Metadata Before Upload"
REPO = "https://github.com/tb91117/kaggle-dataset-pipelines"

cells = [
    f"""md:# Check Your Dataset Metadata Before Upload

`kaggle datasets create` and `kaggle datasets version` accept a lot of `dataset-metadata.json` mistakes without a word,
and you only see them on the dataset page, if at all:

- **Column descriptions land on the wrong columns.** Kaggle matches `schema.fields` to the file's columns *by position*,
  so a schema in another order than the file attaches every description to the wrong column.
- **Text in angle brackets disappears.** The page's markdown renderer drops HTML tags it doesn't know, so
  `<pollutant>_ugm3` in a description shows as `_ugm3`.
- **The cover shows only a corner.** The released CLI (2.2.5) crops the top-left 560x280 pixels of the cover for the header
  and a 280x280 square for the thumbnail, whatever the image size.
- **Subfolders are skipped** unless you upload with `--dir-mode zip` or `tar`.
- **A license that worked for `create` fails on `metadata --update`.** 16 of the documented short ids (`CC-BY-4.0`,
  `PDDL`, ...) are rejected there with "You've specified an invalid license".
- **Lengths the API rejects**: title 6-50 characters, subtitle 20-80, slug 6-50.

[`kaggle-dataset-lint`]({REPO}) checks all of these (and the fields that make a page complete) before you upload.
It is one Python file with no dependencies. This notebook builds a small dataset with the usual mistakes, lints it,
fixes each finding and lints again.""",
    "!pip install -q kaggle-dataset-lint\n!kaggle-dataset-lint --version",
    """md:## A dataset folder with the usual mistakes

Daily air quality readings for two cities: one CSV, a `raw/` subfolder, a 1200x600 cover and a metadata file.""",
    '''import json, shutil
from pathlib import Path
from PIL import Image

ds = Path("city-air-quality")
shutil.rmtree(ds, ignore_errors=True)
(ds / "raw").mkdir(parents=True)
(ds / "readings.csv").write_text(
    "city,date,pm25_ugm3,no2_ugm3\\n"
    "Oslo,2026-01-01,7.5,21.0\\n"
    "Lima,2026-01-01,18.2,33.4\\n", encoding="utf-8")
(ds / "raw" / "stations.csv").write_text("station,city\\nOSL-1,Oslo\\nLIM-3,Lima\\n", encoding="utf-8")
Image.new("RGB", (1200, 600), "steelblue").save(ds / "dataset-cover-image.png")

meta = {
    "id": "your-username/city-air-quality",
    "title": "City Air Quality",
    "subtitle": "Daily PM2.5 and NO2",
    "description": "Daily readings. Columns are named <pollutant>_ugm3.",
    "licenses": [{"name": "CC-BY-4.0"}],
    "keywords": ["environment"],
    "expectedUpdateFrequency": "daily",
    "userSpecifiedSources": "City monitoring stations",
    "resources": [{
        "path": "readings.csv",
        "description": "One row per city and day.",
        "schema": {"fields": [
            {"name": "city", "description": "City name.", "type": "string"},
            {"name": "date", "description": "Day of the reading (UTC).", "type": "datetime"},
            {"name": "no2_ugm3", "description": "Daily mean NO2, in micrograms per cubic metre.", "type": "number"},
            {"name": "pm25_ugm3", "description": "Daily mean PM2.5, in micrograms per cubic metre.", "type": "number"},
        ]},
    }],
}
(ds / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
sorted(str(p.relative_to(ds)) for p in ds.rglob("*"))''',
    """md:## Lint it

Run it on the folder (or on the metadata file). It exits with code 1 when there is an error, so it can stop a script
or a CI job before the upload.""",
    "!kaggle-dataset-lint city-air-quality",
    """md:The same checks from Python, as a table:""",
    '''import dataclasses
import pandas as pd
from kaggle_dataset_lint import lint

pd.set_option("display.max_colwidth", None)
pd.DataFrame([dataclasses.asdict(f) for f in lint(ds)])[["level", "code", "message"]]''',
    """md:## Fix each finding

**`subtitle-length`**: the API rejects subtitles outside 20-80 characters, so the upload would fail.

**`schema-mismatch`**: the schema lists `no2_ugm3` before `pm25_ugm3`, but the file has them the other way round.
Kaggle would show the NO2 description on the PM2.5 column and the reverse. The safest fix is to order the fields
from the file's own header.

**`html-stripped`** and **`description-short`**: write `{pollutant}` (or `&lt;pollutant&gt;`) instead of `<pollutant>`,
and say what the data is, where it comes from and how it was cleaned.""",
    '''import csv

meta["subtitle"] = "Daily PM2.5 and NO2 readings for two cities"

with open(ds / "readings.csv", newline="", encoding="utf-8") as f:
    header = next(csv.reader(f))
fields = {fld["name"]: fld for fld in meta["resources"][0]["schema"]["fields"]}
meta["resources"][0]["schema"]["fields"] = [fields[c] for c in header]

meta["description"] = (
    "Daily mean air quality readings for Oslo and Lima, one row per city and day.\\n\\n"
    "Columns are named {pollutant}_ugm3 and hold the daily mean in micrograms per cubic metre. "
    "Values come from the cities' public monitoring stations; days with fewer than 18 hourly readings are left out."
)
(ds / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
header''',
    """md:**`cover-cropped`**: resize the cover to exactly 560x280 (or set the cover in the web editor instead).

**`subfolder-skipped`**: `kaggle datasets create/version` uploads only the top level of the folder. Either upload with
`--dir-mode zip`, or, as here, move the file up and describe it as its own resource.""",
    '''Image.open(ds / "dataset-cover-image.png").resize((560, 280)).save(ds / "dataset-cover-image.png")

(ds / "raw" / "stations.csv").rename(ds / "stations.csv")
(ds / "raw").rmdir()
meta["resources"].append({
    "path": "stations.csv",
    "description": "Monitoring stations and the city each one is in.",
    "schema": {"fields": [
        {"name": "station", "description": "Station code.", "type": "string"},
        {"name": "city", "description": "City name, as in readings.csv.", "type": "string"},
    ]},
})
(ds / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")''',
    """md:**`license-update-name`** is a note, not an error: `CC-BY-4.0` is right for `kaggle datasets create`. If you later
send the same file with `kaggle datasets metadata --update`, use the name the note gives,
`Attribution 4.0 International (CC BY 4.0)`.

## Lint again""",
    '''import subprocess

run = subprocess.run(["kaggle-dataset-lint", str(ds)], capture_output=True, text=True)
print(run.stdout)
print("exit code:", run.returncode)''',
    f"""md:Only the note is left, and the exit code is 0, so the folder is ready for `kaggle datasets create -p city-air-quality`.

## Use it on your own datasets

**Before every upload**, so a failed check stops the upload:

```bash
pip install kaggle-dataset-lint
kaggle-dataset-lint my-dataset/ && kaggle datasets version -p my-dataset/ -m "monthly refresh"
```

`--strict` also fails on warnings, `--no-files` checks only the metadata, and `--ignore cover-missing,...` skips codes
you have decided to live with.

**In GitHub Actions**, findings show up as annotations on the metadata file:

```yaml
- uses: actions/checkout@v4
- uses: tb91117/kaggle-dataset-pipelines@v0
  with:
    paths: data/my-dataset   # empty: every dataset-metadata.json in the repo
```

**An existing dataset's page fields**: `kaggle datasets metadata owner/slug -p meta/` downloads its metadata, and
`kaggle-dataset-lint meta/ --no-files` checks the title, subtitle, description, tags, sources and license. The
downloaded file has no `resources`, so file and column descriptions are checked only on your local folder.

**On Windows**, the Kaggle CLI 2.2.5 reads `dataset-metadata.json` with the system encoding (cp1252 on most machines),
so `µ`, `é` or `—` arrive garbled. The linter warns about it (`upload-encoding`); set `PYTHONUTF8=1` before uploading.

---
*The linter is open source (MIT): [kaggle-dataset-pipelines]({REPO}). Issues and ideas for new checks are welcome there,
especially metadata problems you have run into yourself.*""",
]


def main():
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.cells = [nbf.v4.new_markdown_cell(c[3:]) if c.startswith("md:") else nbf.v4.new_code_cell(c) for c in cells]
    d = ROOT / SLUG
    d.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, d / f"{SLUG}.ipynb")
    meta = {
        "id": f"{OWNER}/{SLUG}", "title": TITLE, "code_file": f"{SLUG}.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": False,
        "enable_gpu": False, "enable_tpu": False, "enable_internet": True,
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": [],
        "keywords": [],
    }
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("wrote", d)


if __name__ == "__main__":
    main()
