"""Run SQL EDA over Parquet without persisting text in DuckDB."""
from pathlib import Path
import duckdb
from common import settings, mkdir

cfg = settings()
mkdir('results/advanced_eda/tables')
con = duckdb.connect()
con.execute(f"SET threads = {int(cfg['threads'])}")
con.execute(f"SET memory_limit = '{cfg['memory_limit']}'")
mkdir(cfg['temp_directory'])
con.execute('SET temp_directory = ?', [cfg['temp_directory']])
files = sorted(str(p) for p in Path(cfg['parquet_dir']).rglob('*.parquet'))
if not files:
    raise RuntimeError('No Parquet files found')
parquet_dir = Path(cfg["parquet_dir"])
files = list(parquet_dir.rglob("*.parquet"))
if not files:
    raise FileNotFoundError(
        f"Nu există fișiere Parquet în {parquet_dir}"
    )
files_sql = "[" + ", ".join(
    "'" + str(f.resolve()).replace("\\", "/").replace("'", "''") + "'"
    for f in files
) + "]"
con.execute(f"""
    CREATE OR REPLACE TEMP VIEW articles AS
    SELECT *
    FROM read_parquet(
        {files_sql},
        union_by_name = true
    )
""")
print(f"View creat pentru {len(files)} fișiere Parquet.")
queries = {
    'overview': '''SELECT source_group, year, COUNT(*) AS articles, COUNT(DISTINCT domain) AS domains,
      AVG(LENGTH(text)) AS mean_chars FROM articles GROUP BY 1,2 ORDER BY 1,2''',
    'source_counts': '''SELECT source_group, domain, COUNT(*) AS articles
      FROM articles GROUP BY 1,2 ORDER BY articles DESC''',
    'quality': '''SELECT source_file, COUNT(*) AS articles,
      COUNT(*) FILTER (WHERE text IS NULL OR LENGTH(TRIM(text))=0) AS missing_text,
      COUNT(*) FILTER (WHERE year IS NULL) AS missing_year,
      COUNT(*) FILTER (WHERE url IS NULL OR TRIM(url)='') AS missing_url,
      COUNT(*) FILTER (WHERE LENGTH(COALESCE(text,''))<200) AS short_text
      FROM articles GROUP BY 1 ORDER BY 1''',
    'year_domain': '''SELECT year, source_group, domain, COUNT(*) AS articles
      FROM articles GROUP BY 1,2,3 ORDER BY 1,2,3'''
}
for name, sql in queries.items():
    dest = f'results/advanced_eda/tables/{name}.csv'
    con.execute("COPY (" + sql + " ) TO '" + dest.replace("'", "''") + "' (HEADER, DELIMITER ',')")
    print('Saved:', dest, flush=True)
