"""Canonicalize, exact-deduplicate, reconcile years and create analysis views."""
from .common import connect, settings

def main():
    cfg = settings()['analysis']
    con = connect()
    con.execute('''CREATE OR REPLACE TABLE staging AS
      SELECT *,
        NULLIF(LOWER(REGEXP_REPLACE(REGEXP_REPLACE(TRIM(COALESCE(url,'')),
             '[?#].*$', ''), '/+$', '')), '') AS canonical_url,
        NULLIF(TRIM(REGEXP_REPLACE(COALESCE(text,''), '\\s+', ' ', 'g')), '') AS clean_text
      FROM raw_articles''')
    con.execute('''CREATE OR REPLACE TABLE staging_hashed AS
      SELECT *, CASE WHEN clean_text IS NOT NULL THEN MD5(clean_text) END AS text_hash
      FROM staging''')
    # Exact duplicate matching: shared normalized URL or shared exact text.
    # A shared URL and shared text can connect multiple rows transitively.
    # Recursive connected components retain one canonical row per cluster.
    # Build graph edges using group IDs and recursive label propagation.
    con.execute('''CREATE OR REPLACE TABLE duplicate_edges AS
      WITH u AS (
        SELECT raw_id, MIN(raw_id) OVER (PARTITION BY canonical_url) AS anchor
        FROM staging_hashed WHERE canonical_url IS NOT NULL
      ), t AS (
        SELECT raw_id, MIN(raw_id) OVER (PARTITION BY text_hash) AS anchor
        FROM staging_hashed WHERE text_hash IS NOT NULL
      )
      SELECT raw_id AS a, anchor AS b FROM u WHERE raw_id <> anchor
      UNION ALL SELECT raw_id, anchor FROM t WHERE raw_id <> anchor''')
    # Iterative min-label propagation: handles transitive matches without
    # generating all pairwise edges for very large duplicate groups.
    con.execute('CREATE OR REPLACE TABLE labels AS SELECT raw_id, raw_id AS cluster_id FROM staging_hashed')
    for iteration in range(100):
        con.execute('''CREATE OR REPLACE TEMP TABLE new_labels AS
          WITH neighbor_labels AS (
            SELECT e.a AS raw_id, l.cluster_id FROM duplicate_edges e
              JOIN labels l ON e.b=l.raw_id
            UNION ALL
            SELECT e.b AS raw_id, l.cluster_id FROM duplicate_edges e
              JOIN labels l ON e.a=l.raw_id
          ), candidates AS (
            SELECT raw_id, MIN(cluster_id) AS min_id
            FROM neighbor_labels GROUP BY raw_id
          )
          SELECT l.raw_id, LEAST(l.cluster_id, COALESCE(c.min_id,l.cluster_id)) AS cluster_id
          FROM labels l LEFT JOIN candidates c USING(raw_id)''')
        changed = con.execute('''SELECT COUNT(*) FROM labels a JOIN new_labels b USING(raw_id)
                                  WHERE a.cluster_id<>b.cluster_id''').fetchone()[0]
        con.execute('CREATE OR REPLACE TABLE labels AS SELECT * FROM new_labels')
        if changed == 0:
            break
    else:
        raise RuntimeError('Duplicate clusters did not converge in 100 passes')
    con.execute('''CREATE OR REPLACE TABLE article_membership AS
        SELECT s.*, l.cluster_id
        FROM staging_hashed s JOIN labels l USING(raw_id)''')
    # Year resolution: conflicting original years are NOT silently overwritten.
    con.execute('''CREATE OR REPLACE TABLE year_evidence AS
      SELECT cluster_id,
        COUNT(DISTINCT original_year) FILTER (WHERE original_year IS NOT NULL) AS year_variants,
        MIN(original_year) FILTER (WHERE original_year IS NOT NULL) AS candidate_year,
        COUNT(*) AS n_versions,
        STRING_AGG(DISTINCT source_file, '; ') AS source_files
      FROM article_membership GROUP BY cluster_id''')
    con.execute('''CREATE OR REPLACE TABLE articles AS
      WITH ranked AS (
        SELECT m.*, e.year_variants, e.candidate_year, e.n_versions, e.source_files,
          ROW_NUMBER() OVER (PARTITION BY m.cluster_id ORDER BY
            CASE WHEN m.original_year IS NOT NULL THEN 0 ELSE 1 END,
            LENGTH(COALESCE(m.clean_text,'')) DESC, m.raw_id) AS rn
        FROM article_membership m JOIN year_evidence e USING(cluster_id)
      )
      SELECT cluster_id AS article_id, canonical_url AS url, domain, source_group,
        CASE WHEN year_variants=1 THEN candidate_year END AS year,
        CASE WHEN year_variants=0 THEN 'unknown'
             WHEN year_variants=1 AND original_year IS NOT NULL THEN 'original_metadata'
             WHEN year_variants=1 THEN 'duplicate_match'
             ELSE 'conflict' END AS year_source,
        year_variants, n_versions, source_files, clean_text AS text,
        LENGTH(clean_text) AS n_characters,
        CASE WHEN clean_text IS NULL THEN 0 ELSE
          LENGTH(TRIM(clean_text))-LENGTH(REPLACE(TRIM(clean_text),' ',''))+1 END AS n_words_approx
      FROM ranked WHERE rn=1''')
    # Flag group inconsistencies for audit rather than assuming source group is truth.
    con.execute('''CREATE OR REPLACE TABLE group_conflicts AS
      SELECT cluster_id, COUNT(DISTINCT source_group) AS n_groups,
        STRING_AGG(DISTINCT source_group, '; ') AS groups
      FROM article_membership GROUP BY cluster_id
      HAVING COUNT(DISTINCT source_group)>1''')
    con.execute(f'''CREATE OR REPLACE VIEW temporal_articles AS
      SELECT * FROM articles
      WHERE year BETWEEN {int(cfg['min_year'])} AND {int(cfg['max_year'])}
        AND year_variants=1
        AND article_id NOT IN (SELECT cluster_id FROM group_conflicts)''')
    con.execute('''CREATE OR REPLACE VIEW analysis_articles AS
      SELECT * FROM articles
      WHERE text IS NOT NULL AND n_words_approx>=50
        AND article_id NOT IN (SELECT cluster_id FROM group_conflicts)''')
    print('Unique articles:', con.execute('SELECT COUNT(*) FROM articles').fetchone()[0])
    print('Temporal subset:', con.execute('SELECT COUNT(*) FROM temporal_articles').fetchone()[0])
    print('Conflicting source groups:', con.execute('SELECT COUNT(*) FROM group_conflicts').fetchone()[0])
    print('Conflicting years:', con.execute('SELECT COUNT(*) FROM articles WHERE year_variants>1').fetchone()[0])
    con.close()

if __name__ == '__main__':
    main()
