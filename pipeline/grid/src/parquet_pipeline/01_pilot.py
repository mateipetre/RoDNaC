"""Measure representative Parquet compression on existing local DuckDB table."""
import os
from pathlib import Path
import duckdb
from common import settings, mkdir

cfg = settings()
mkdir(cfg['reports_dir'])
con = duckdb.connect(cfg['duckdb_path'], read_only=True)
table = cfg['sample_table']
if not table.replace('_','').isalnum():
    raise ValueError('Unsafe table name')
cols = {r[0] for r in con.execute(f'DESCRIBE SELECT * FROM "{table}"').fetchall()}
print('Available columns:', sorted(cols))
selected = [c for c in ['url','domain','source_group','group','year','text'] if c in cols]
if 'text' not in selected:
    raise ValueError('No text column in sample table')
path = Path(cfg['reports_dir']) / 'pilot_200k.parquet'
con.execute(f'''COPY (SELECT {', '.join('"'+c+'"' for c in selected)} FROM "{table}" LIMIT 200000)
TO ? (FORMAT PARQUET, COMPRESSION ZSTD, COMPRESSION_LEVEL {int(cfg['zstd_level'])})''', [str(path)])
count = con.execute('SELECT COUNT(*) FROM read_parquet(?)', [str(path)]).fetchone()[0]
size = os.path.getsize(path)
print(f'Rows={count:,}; Parquet={size/2**30:.3f} GiB')
print(f'Extrapolation for 4,870,000 rows: {size/count*4870000/2**30:.2f} GiB (only if representative)')
