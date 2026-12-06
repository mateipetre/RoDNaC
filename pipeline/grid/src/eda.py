"""Reproducible corpus EDA. Run: python -m src.eda"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from .common import ROOT, connect

TABLES = ROOT/'results/tables'
FIGS = ROOT/'results/figures'
REPORTS = ROOT/'results/reports'

def query_csv(con, sql, filename):
    df = con.execute(sql).df()
    df.to_csv(TABLES/filename, index=False, encoding='utf-8-sig')
    return df

def main():
    for p in (TABLES, FIGS, REPORTS): p.mkdir(parents=True, exist_ok=True)
    con = connect()
    overview = query_csv(con, '''SELECT source_group, year, COUNT(*) AS articles,
      COUNT(DISTINCT domain) AS domains, MEDIAN(n_words_approx) AS median_words,
      AVG(n_words_approx) AS mean_words, MEDIAN(n_characters) AS median_characters
      FROM articles GROUP BY 1,2 ORDER BY 2,1''', 'overview.csv')
    annual = query_csv(con, '''SELECT year, source_group, COUNT(*) AS articles
      FROM temporal_articles GROUP BY 1,2 ORDER BY 1,2''', 'annual_counts.csv')
    domains = query_csv(con, '''SELECT source_group, domain, COUNT(*) AS articles
      FROM articles GROUP BY 1,2 ORDER BY articles DESC''', 'domain_counts.csv')
    lengths = query_csv(con, '''SELECT source_group,
      COUNT(*) AS articles,
      QUANTILE_CONT(n_words_approx,0.05) AS p05_words,
      QUANTILE_CONT(n_words_approx,0.25) AS p25_words,
      MEDIAN(n_words_approx) AS median_words,
      QUANTILE_CONT(n_words_approx,0.75) AS p75_words,
      QUANTILE_CONT(n_words_approx,0.95) AS p95_words
      FROM articles WHERE text IS NOT NULL GROUP BY 1''', 'length_statistics.csv')
    quality = query_csv(con, '''SELECT source_group, COUNT(*) AS unique_articles,
      SUM(CASE WHEN text IS NULL THEN 1 ELSE 0 END) AS empty_text,
      SUM(CASE WHEN year IS NULL THEN 1 ELSE 0 END) AS missing_or_conflicting_year,
      SUM(CASE WHEN n_words_approx<50 THEN 1 ELSE 0 END) AS short_under_50_words,
      SUM(CASE WHEN n_versions>1 THEN 1 ELSE 0 END) AS duplicate_clusters,
      SUM(n_versions-1) AS duplicate_excess
      FROM articles GROUP BY 1''', 'quality.csv')
    raw_files = query_csv(con, '''SELECT source_file, source_group, source_period,
      COUNT(*) AS rows, COUNT(*) FILTER (WHERE original_year IS NULL) AS missing_year,
      COUNT(*) FILTER (WHERE text IS NULL OR TRIM(text)='') AS missing_text
      FROM raw_articles GROUP BY 1,2,3 ORDER BY 1''', 'raw_files.csv')
    conflicts = query_csv(con, '''SELECT article_id, year_variants, source_files
      FROM articles WHERE year_variants>1 ORDER BY year_variants DESC LIMIT 1000''', 'year_conflicts_sample.csv')
    query_csv(con, '''SELECT * FROM group_conflicts ORDER BY cluster_id LIMIT 1000''', 'group_conflicts_sample.csv')
    query_csv(con, '''SELECT source_group, year, domain, COUNT(*) AS articles
      FROM temporal_articles GROUP BY 1,2,3 ORDER BY 2,1,4 DESC''', 'domain_year_matrix.csv')
    query_csv(con, '''SELECT source_group, COUNT(*) AS n_articles,
      SUM(n_words_approx) AS approximate_words,
      COUNT(DISTINCT domain) AS n_domains
      FROM analysis_articles GROUP BY 1''', 'analysis_subset.csv')

    if not annual.empty:
        pivot = annual.pivot(index='year',columns='source_group',values='articles').fillna(0)
        ax = pivot.plot(kind='bar', figsize=(11,5), width=.82)
        ax.set(title='RoDNaC: annual article counts (validated years)',xlabel='Year',ylabel='Unique articles')
        ax.tick_params(axis='x',rotation=0)
        plt.tight_layout()
        plt.savefig(FIGS/'annual_counts.svg')
        plt.savefig(FIGS/'annual_counts.png',dpi=250)
        plt.close()
    if not domains.empty:
        for group, df in domains.groupby('source_group'):
            top = df.nlargest(15,'articles').sort_values('articles')
            fig,ax=plt.subplots(figsize=(10,6))
            ax.barh(top['domain'].fillna('(missing)'),top['articles'])
            ax.set(title=f'Top domains: {group}',xlabel='Unique articles')
            fig.tight_layout()
            safe=''.join(c if c.isalnum() or c=='_' else '_' for c in group)
            fig.savefig(FIGS/f'top_domains_{safe}.svg')
            plt.close(fig)
    report = [
        '# RoDNaC: EDA and corpus quality report', '',
        f'Raw rows: {con.execute("SELECT COUNT(*) FROM raw_articles").fetchone()[0]:,}',
        f'Canonical articles: {con.execute("SELECT COUNT(*) FROM articles").fetchone()[0]:,}',
        f'Validated temporal subset: {con.execute("SELECT COUNT(*) FROM temporal_articles").fetchone()[0]:,}',
        f'Analysis subset (>=50 approximate words): {con.execute("SELECT COUNT(*) FROM analysis_articles").fetchone()[0]:,}',
        f'Year conflicts: {len(conflicts):,} (sample max 1000)',
        '', 'Note: missing year is not inferred from the article content.',
        'Note: approximate word counts split on whitespace; not linguistic tokenization.',
        'Note: exact URL/text duplicates only; near-duplicates require a separate pass.',
        'Note: raw year metadata may be incorrect; temporal validity means nonconflicting, not externally verified.',
        'Note: source_group reflects the input file, not article truthfulness.'
    ]
    (REPORTS/'eda_summary.md').write_text('\n'.join(report),encoding='utf-8')
    print('\n'.join(report))
    con.close()

if __name__ == '__main__':
    main()
