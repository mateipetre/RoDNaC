import csv
from pathlib import Path
import duckdb
from common import settings

cfg = settings()
manifest = Path(cfg['reports_dir']) / 'conversion_manifest.csv'
if not manifest.exists():
    raise FileNotFoundError(manifest)
con = duckdb.connect()
with manifest.open(newline='', encoding='utf-8') as f:
    rows = list(csv.DictReader(f))
total = 0
for entry in rows:
    folder = Path(cfg['parquet_dir']) / Path(entry['source_file']).stem
    files = sorted(folder.glob('part-*.parquet'))
    if len(files) != int(entry['parts']):
        raise RuntimeError(f'Part count mismatch: {folder}')
    count = con.execute('SELECT COUNT(*) FROM read_parquet(?)', [[str(p) for p in files]]).fetchone()[0] if files else 0
    if count != int(entry['valid_rows']):
        raise RuntimeError(f'Row mismatch: {folder}: {count} != {entry["valid_rows"]}')
    total += count
    print(f'{folder}: {count:,} rows; rejected={entry["invalid_rows"]}')
print(f'TOTAL VERIFIED: {total:,} rows')
print('WARNING: Row counts do not prove text-level integrity. Keep originals and audit samples.')
