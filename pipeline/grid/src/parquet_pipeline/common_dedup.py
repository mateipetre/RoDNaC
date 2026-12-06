from pathlib import Path
import duckdb
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).resolve().parent / 'config.yaml'

def settings():
    with CONFIG.open(encoding='utf-8') as f:
        c = yaml.safe_load(f)
    for k in ('raw_dir','parquet_dir','metadata_dir','reports_dir','duckdb_path','temp_directory'):
        if c.get(k):
            p = Path(c[k]); c[k] = str((p if p.is_absolute() else ROOT / p).resolve())
    return c

def literal(value):
    return "'" + str(value).replace("'", "''") + "'"

def path_sql(p):
    return literal(Path(p).resolve().as_posix())

def file_sql(files):
    if not files:
        raise FileNotFoundError('No Parquet files found')
    return '[' + ','.join(path_sql(f) for f in files) + ']'

def connect(c):
    temp = Path(c['temp_directory']); temp.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit = {literal(c['memory_limit'])}")
    con.execute(f"SET threads = {int(c['threads'])}")
    con.execute(f"SET temp_directory = {path_sql(temp)}")
    return con

def parquet_files(folder):
    return sorted(Path(folder).rglob('*.parquet'))

def copy(con, query, dest):
    dest = Path(dest); dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(f'Output exists; move/delete after reviewing before rerun: {dest}')
    con.execute(f"COPY ({query}) TO {path_sql(dest)} (FORMAT PARQUET, COMPRESSION ZSTD)")
    print(f'Wrote {dest} ({dest.stat().st_size/1024**2:.1f} MiB)', flush=True)
