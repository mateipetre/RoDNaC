# RoDNaC — reproducible corpus preparation and EDA

## Prerequisites
Python 3.11+ (3.12 recommended), VS Code with Python/Jupyter extensions, free disk space.

## Setup (Windows PowerShell)
```powershell
cd RoDNaC_starter
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
Put five `.jsonl` files into `data/raw/`, using the filenames in `config/settings.yaml` (or edit YAML).

## Run (PowerShell)
```powershell
.\.venv\Scripts\python.exe -m src.ingest
.\.venv\Scripts\python.exe -m src.process
.\.venv\Scripts\python.exe -m src.eda
.\.venv\Scripts\python.exe -m src.export
```

## Inspect DB in VS Code
Install a DuckDB-compatible SQL extension, open `database/rodnac.duckdb` using the extension, and run `SELECT * FROM articles LIMIT 10;`.
Or use Python in the VS Code terminal:
```powershell
.\.venv\Scripts\python.exe -c "import duckdb; c=duckdb.connect('database/rodnac.duckdb',read_only=True); print(c.sql('SELECT source_group, COUNT(*) FROM articles GROUP BY 1').df())"
```
Close any writer process before opening a conflicting connection. The database file is generated on ingestion.

## Definitions
- `raw_articles`: all input rows, including duplicates.
- `article_membership`: raw rows with duplicate cluster IDs.
- `articles`: one representative per connected component of exact normalized-URL or exact normalized-text matches.
- `temporal_articles`: year 2019–2026, one nonconflicting year within the cluster, no source-group conflict.
- `analysis_articles`: nonempty articles with >=50 whitespace-delimited words and no source-group conflict.
- `group_conflicts`: duplicate clusters that cross mainstream/non-mainstream.

## Limitations and safeguards
- Never infer year from event mentions in text. This starter recovers year **only** from original year metadata of exact duplicate clusters.
- Conflicting years are flagged; original year values are not independently verified.
- URL normalization is intentionally basic; tracking parameters and canonical redirects require a separate audit.
- Exact duplicate detection is NOT near-duplicate detection. Add MinHash/LSH for paraphrases/republication after profiling.
- A source group is NOT a misinformation label.
- Extra mainstream articles change group balance; use source/year-matched samples for fair comparisons.
- Cluster propagation is iterative and may require tuning for unusually long transitive chains.
- Do not publish copyrighted full-text news articles without checking rights and redistribution conditions.
