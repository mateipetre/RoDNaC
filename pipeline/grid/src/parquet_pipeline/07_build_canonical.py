"""Exact-text canonical corpus from unique publications.

Writes cluster membership and cluster statistics, plus ONE full-text copy per
text_hash. Cross-domain reuse is retained in membership. This is NOT near-dedup.
"""
from pathlib import Path
from common_dedup import settings, connect, parquet_files, file_sql, copy, path_sql


def main():
    c = settings()
    base = Path(c['parquet_dir']).parent
    publications = base/'publications'/'publications.parquet'
    if not publications.exists():
        raise FileNotFoundError('Run 06_build_publications.py first')
    raw_files = parquet_files(c['parquet_dir'])
    if not raw_files:
        raise FileNotFoundError('Raw Parquet files not found')
    out = base/'canonical'; (out/'articles').mkdir(parents=True,exist_ok=True)
    con = connect(c)
    try:
        con.execute(f'CREATE TEMP VIEW pubs AS SELECT * FROM read_parquet({path_sql(publications)})')
        # Treat empty text as non-mergeable, to avoid grouping all empty records.
        con.execute('''CREATE TEMP VIEW clustered AS SELECT *,
            CASE WHEN text_length > 0 THEN text_hash
                 ELSE md5(concat_ws(chr(31),'empty',publication_id)) END AS cluster_id
            FROM pubs''')
        con.execute('''CREATE TEMP VIEW ranked AS SELECT *,
          row_number() OVER (PARTITION BY cluster_id ORDER BY text_length DESC,
             (year IS NULL),year,source_file,source_line,publication_id) AS rank_in_cluster
          FROM clustered''')
        copy(con, '''SELECT publication_id,cluster_id,rank_in_cluster=1 AS is_representative,
          domain,source_group,year,source_file,source_line,raw_id
          FROM ranked''', out/'duplicate_membership.parquet')
        copy(con, '''SELECT cluster_id,count(*) AS n_publications,
          count(DISTINCT domain) AS n_domains,
          count(DISTINCT source_group) AS n_source_groups,
          min(year) AS min_year,max(year) AS max_year
          FROM clustered GROUP BY 1''', out/'cluster_statistics.parquet')
        # Only canonical representatives are joined to the raw texts.
        # Prefer the immutable (source_file, source_line) locator, not raw_id alone.
        con.execute(f'CREATE TEMP VIEW raw_data AS SELECT * FROM read_parquet({file_sql(raw_files)}, union_by_name=true)')
        raw_cols = {r[0] for r in con.execute('DESCRIBE raw_data').fetchall()}
        for required in ('source_file','source_line','text','url'):
            if required not in raw_cols:
                raise ValueError(f'Raw Parquet missing {required}')
        copy(con, '''SELECT r.cluster_id AS canonical_id,r.cluster_id,
          r.publication_id,r.raw_id,r.source_file,r.source_line,
          r.domain,r.source_group,r.year,r.text_hash,
          d.url,d.text
          FROM ranked r
          JOIN raw_data d ON r.source_file=d.source_file AND r.source_line=d.source_line
          WHERE r.rank_in_cluster=1''', out/'articles'/'canonical_exact.parquet')
        expected = con.execute('SELECT COUNT(DISTINCT cluster_id) FROM ranked').fetchone()[0]
        print(f'Expected canonical texts: {expected:,}')
        print('Verify exported count before relying on output.')
    finally:
        con.close()

if __name__ == '__main__':
    main()
