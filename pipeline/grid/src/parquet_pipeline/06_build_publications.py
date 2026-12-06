"""Create a unique-publication metadata index and raw-to-publication membership.

Technical duplicates: same normalised URL + domain + exact whitespace-normalised
text hash. Rows with missing URLs are NOT merged, to avoid accidental collapsing.
Same URL with changed text remains distinct. Cross-domain republications remain distinct.
Requires metadata from 05_metadata_hashes.py; no full text copied.
"""
from pathlib import Path
from common_dedup import settings, connect, parquet_files, file_sql, copy, path_sql


def main():
    c = settings()
    files = parquet_files(c['metadata_dir'])
    # exclude any non-source metadata outputs
    files = [f for f in files if f.parent.resolve() == Path(c['metadata_dir']).resolve()]
    if not files:
        raise FileNotFoundError('Run 05_metadata_hashes.py first')
    out = Path(c['parquet_dir']).parent / 'publications'
    out.mkdir(parents=True, exist_ok=True)
    con = connect(c)
    try:
        con.execute(f"CREATE TEMP VIEW meta AS SELECT * FROM read_parquet({file_sql(files)}, union_by_name=true)")
        required = {'raw_id','source_file','source_line','domain','source_group','year','canonical_url','text_hash','text_length'}
        actual = {r[0] for r in con.execute('DESCRIBE meta').fetchall()}
        if required - actual:
            raise ValueError(f'Missing columns: {sorted(required-actual)}')
        # source_file + source_line uniquely identifies a raw observation; check before processing
        stats = con.execute('''SELECT COUNT(*) n, COUNT(DISTINCT (source_file,source_line)) u FROM meta''').fetchone()
        if stats[0] != stats[1]:
            raise ValueError('source_file/source_line is not unique in metadata; inspect ingestion before deduplication')
        # exact technical capture key; missing URL gets a per-observation fallback
        con.execute('''CREATE TEMP VIEW ranked AS
          SELECT *,
          CASE WHEN canonical_url IS NOT NULL AND TRIM(canonical_url) <> ''
               THEN md5(concat_ws(chr(31), lower(coalesce(domain,'')), canonical_url, text_hash))
               ELSE md5(concat_ws(chr(31),'no-url',source_file,cast(source_line as varchar)))
          END AS publication_id,
          row_number() OVER (
            PARTITION BY CASE WHEN canonical_url IS NOT NULL AND TRIM(canonical_url) <> ''
              THEN md5(concat_ws(chr(31),lower(coalesce(domain,'')),canonical_url,text_hash))
              ELSE md5(concat_ws(chr(31),'no-url',source_file,cast(source_line as varchar))) END
            ORDER BY (year IS NULL), year, source_file, source_line
          ) AS capture_rank
          FROM meta''')
        copy(con, '''SELECT raw_id,source_file,source_line,publication_id,
                 capture_rank=1 AS is_representative FROM ranked''', out/'capture_membership.parquet')
        copy(con, '''SELECT r.publication_id,r.raw_id,r.source_file,r.source_line,r.domain,
                 r.source_group,r.year,r.canonical_url,r.text_hash,r.text_length,
                 n.n_captures FROM ranked r
                 JOIN (SELECT publication_id,count(*) n_captures FROM ranked GROUP BY 1) n USING(publication_id)
                 WHERE r.capture_rank=1''', out/'publications.parquet')
        n_pub = con.execute('SELECT count(DISTINCT publication_id) FROM ranked').fetchone()[0]
        print(f'Raw captures: {stats[0]:,}; unique publications: {n_pub:,}')
    finally:
        con.close()

if __name__ == '__main__':
    main()
