"""Export analysis subsets to Parquet. Run: python -m src.export"""
from .common import ROOT, connect

def main():
    out=ROOT/'data/processed'
    out.mkdir(parents=True,exist_ok=True)
    con=connect()
    for name in ('articles','analysis_articles','temporal_articles','article_membership','group_conflicts'):
        path=(out/f'{name}.parquet').as_posix()
        con.execute(f"COPY (SELECT * FROM {name}) TO '{path}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        print(path)
    con.close()

if __name__=='__main__': main()
