
"""Build a compact metadata index without copying article text.

Text hashes use whitespace-normalised text (case preserved).
This is exact hashing after normalisation, not semantic near-deduplication.
"""

from pathlib import Path
import duckdb
from common import settings, mkdir


def sql_literal(value):
    """Escape a string for use as a DuckDB SQL literal."""
    return "'" + str(value).replace("'", "''") + "'"


def sql_path(path):
    """Convert a local filesystem path to a DuckDB SQL literal."""
    return sql_literal(Path(path).resolve().as_posix())


def parquet_file_list(files):
    """Build a DuckDB SQL list of Parquet file paths."""
    return "[" + ", ".join(sql_path(f) for f in files) + "]"


def main():
    cfg = settings()

    parquet_dir = Path(cfg["parquet_dir"])
    metadata_dir = Path(cfg["metadata_dir"])
    temp_dir = Path(cfg["temp_directory"])

    if not parquet_dir.is_dir():
        raise FileNotFoundError(
            f"Parquet directory not found: {parquet_dir}"
        )

    mkdir(metadata_dir)
    mkdir(temp_dir)

    con = duckdb.connect()

    try:
        con.execute(
            f"SET memory_limit = {sql_literal(cfg['memory_limit'])}"
        )

        con.execute(
            f"SET threads = {int(cfg['threads'])}"
        )

        con.execute(
            f"SET temp_directory = {sql_path(temp_dir)}"
        )

        total_files = 0

        for folder in sorted(parquet_dir.iterdir()):

            if not folder.is_dir():
                continue

            files = sorted(folder.glob("*.parquet"))

            if not files:
                print(f"Skipping empty folder: {folder.name}")
                continue

            dest = metadata_dir / f"{folder.name}.parquet"

            print(
                f"Processing {folder.name}: "
                f"{len(files)} Parquet files...",
                flush=True
            )

            input_files_sql = parquet_file_list(files)
            output_file_sql = sql_path(dest)

            query = f"""
                COPY (
                    SELECT
                        raw_id,
                        source_file,
                        source_line,
                        domain,
                        source_group,
                        year,

                        NULLIF(
                            LOWER(
                                REGEXP_REPLACE(
                                    REGEXP_REPLACE(
                                        TRIM(COALESCE(url, '')),
                                        '[?#].*$',
                                        ''
                                    ),
                                    '/+$',
                                    ''
                                )
                            ),
                            ''
                        ) AS canonical_url,

                        MD5(
                            REGEXP_REPLACE(
                                TRIM(COALESCE(text, '')),
                                '\\s+',
                                ' ',
                                'g'
                            )
                        ) AS text_hash,

                        LENGTH(
                            COALESCE(text, '')
                        ) AS text_length

                    FROM read_parquet(
                        {input_files_sql},
                        union_by_name = true
                    )
                )
                TO {output_file_sql}
                (
                    FORMAT PARQUET,
                    COMPRESSION ZSTD
                )
            """

            con.execute(query)

            total_files += 1

            size_mb = dest.stat().st_size / (1024 ** 2)

            print(
                f"Saved: {dest} ({size_mb:.2f} MB)",
                flush=True
            )

        if total_files == 0:
            print(
                "No Parquet subdirectories containing files were found."
            )
        else:
            print(
                f"\nMetadata index generated for "
                f"{total_files} source folders."
            )

        print(
            "Note: text_hash identifies exact matches after "
            "whitespace normalisation, not semantic duplicates."
        )

    finally:
        con.close()


if __name__ == "__main__":
    main()
