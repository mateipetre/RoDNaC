# RoDNaC Parquet migration (Windows + VS Code)

## Setup
Copy this folder into your RoDNaC project root, or run the commands from this folder after adjusting `config.yaml` paths. Paths are relative to the current working directory.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe 01_pilot.py
.\.venv\Scripts\python.exe 02_convert_jsonl.py --file mainstream_2019_2022.jsonl
.\.venv\Scripts\python.exe 02_convert_jsonl.py --file mainstream_2023_2026.jsonl
.\.venv\Scripts\python.exe 02_convert_jsonl.py --file non_mainstream_2019_2022.jsonl
.\.venv\Scripts\python.exe 02_convert_jsonl.py --file non_mainstream_2023_2026.jsonl
.\.venv\Scripts\python.exe 02_convert_jsonl.py --file mainstream_extra.jsonl
.\.venv\Scripts\python.exe 03_validate.py
.\.venv\Scripts\python.exe 04_eda.py
.\.venv\Scripts\python.exe 05_metadata_hashes.py
```

Adapt file names to your real files. `01_pilot.py` expects an existing `articles` table in DuckDB. The other scripts read JSONL directly.

## Safety and reproducibility
- Keep raw JSONL and original DuckDB until backups and output validation are complete.
- Do not delete `.wal` or temporary files while DuckDB is running.
- `02_convert_jsonl.py` fails if output already exists; `--overwrite` deletes that file's previously generated Parquet parts, so use only intentionally.
- The manifest is updated after each completed input file; if a conversion is interrupted, rerun that file with `--overwrite` after checking disk space.
- Preserve `raw_id`, `source_file`, and `source_line` for provenance. SHA-256 of filename + line is a stable ID if filenames and line ordering do not change.
- The conversion accepts missing year, retains the source's group label, and logs invalid JSON lines as counts. Investigate all rejected lines before treating the corpus as complete.
- The raw conversion deliberately does not deduplicate or normalize the text. The metadata hash is only for exact matches after whitespace normalization.
- `04_eda.py` produces four starter tables; connect your existing 12 EDA modules to the same `articles` view for full advanced EDA.
- Avoid putting the DuckDB temporary directory on a nearly full drive. Full-corpus hash and sort operations can consume substantial temporary disk space.
- This is a migration scaffold, not a validated complete narrative-analysis pipeline.
