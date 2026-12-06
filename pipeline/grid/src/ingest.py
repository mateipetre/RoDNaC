"""Import JSONL preserving source rows; run: python -m src.ingest"""
from pathlib import Path
from .common import ROOT, settings, connect

def main():
    cfg = settings()
    con = connect()
    con.execute('DROP TABLE IF EXISTS raw_articles')
    con.execute('''CREATE TABLE raw_articles (
        raw_id BIGINT, source_file VARCHAR, source_period VARCHAR,
        url VARCHAR, domain VARCHAR, source_group VARCHAR,
        original_year INTEGER, text VARCHAR
    )''')
    con.execute('DROP SEQUENCE IF EXISTS raw_seq CASCADE')
    con.execute('CREATE SEQUENCE raw_seq START 1')
    for spec in cfg['files']:
        path = ROOT / spec['path']
        if not path.exists():
            raise FileNotFoundError(f'Missing JSONL: {path}')
        # DuckDB reads JSONL in batches, without pandas loading every article into RAM.
        con.execute('''INSERT INTO raw_articles
            SELECT nextval('raw_seq'), ?, ?,
                TRY_CAST(url AS VARCHAR), TRY_CAST(domain AS VARCHAR), ?,
                TRY_CAST(year AS INTEGER), TRY_CAST(text AS VARCHAR)
            FROM read_json(?, format='newline_delimited',
                columns={'url':'VARCHAR', 'domain':'VARCHAR',
         'group':'VARCHAR', 'year':'INTEGER',
         'text':'VARCHAR'},
                ignore_errors=false, maximum_object_size=67108864)''',
            [path.name, spec['period'], spec['group'], str(path)])
        n = con.execute('SELECT COUNT(*) FROM raw_articles WHERE source_file=?', [path.name]).fetchone()[0]
        print(f'{path.name}: {n:,} rows')
    print('TOTAL:', con.execute('SELECT COUNT(*) FROM raw_articles').fetchone()[0])
    con.close()

if __name__ == '__main__':
    main()
