"""Convert JSONL files incrementally to ZSTD Parquet; resumable at file level.
Each row receives a stable source_file and source_line. Does not deduplicate.
"""
import argparse
import csv
import json
import hashlib
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from common import settings, mkdir

SCHEMA = pa.schema([
    ('raw_id', pa.string()), ('source_file', pa.string()), ('source_line', pa.int64()),
    ('url', pa.string()), ('domain', pa.string()), ('source_group', pa.string()),
    ('year', pa.int32()), ('text', pa.string())
])

def clean_year(value):
    try:
        y = int(value)
        return y if 1900 <= y <= 2100 else None
    except (TypeError, ValueError):
        return None

def convert_file(src, cfg, overwrite=False):
    out = Path(cfg['parquet_dir']) / src.stem
    mkdir(out)
    existing = list(out.glob('part-*.parquet'))
    if existing:
        if not overwrite:
            raise RuntimeError(f'{out} already contains Parquet parts; use --overwrite to regenerate')
        for p in existing:
            p.unlink()
    batch = []
    part = 0
    valid = 0
    invalid = 0
    total_bytes = 0
    def flush():
        nonlocal part, total_bytes
        if not batch:
            return
        destination = out / f'part-{part:05d}.parquet'
        table = pa.Table.from_pylist(batch, schema=SCHEMA)
        pq.write_table(table, destination, compression='zstd', compression_level=int(cfg['zstd_level']), row_group_size=len(batch))
        total_bytes += destination.stat().st_size
        batch.clear()
        part += 1
    with src.open('r', encoding='utf-8-sig') as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                invalid += 1
                continue
            try:
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise ValueError('JSON is not an object')
                value = obj.get('group', obj.get('source_group'))
                batch.append({
                    'raw_id': hashlib.sha256(f'{src.name}:{line_no}'.encode()).hexdigest()[:24],
                    'source_file': src.name, 'source_line': line_no,
                    'url': str(obj['url']) if obj.get('url') is not None else None,
                    'domain': str(obj['domain']) if obj.get('domain') is not None else None,
                    'source_group': str(value) if value is not None else None,
                    'year': clean_year(obj.get('year')),
                    'text': str(obj['text']) if obj.get('text') is not None else None,
                })
                valid += 1
            except (ValueError, TypeError, json.JSONDecodeError):
                invalid += 1
            if len(batch) >= int(cfg['batch_rows']):
                flush()
                if part % 10 == 0:
                    print(f'{src.name}: {valid:,} valid rows; {part} parts', flush=True)
    flush()
    return {'source_file': src.name, 'valid_rows': valid, 'invalid_rows': invalid, 'parts': part, 'bytes': total_bytes}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--file', help='Convert only one JSONL file (name or full path)')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    cfg = settings()
    mkdir(cfg['reports_dir'])
    sources = [Path(args.file)] if args.file else sorted(Path(cfg['raw_dir']).glob('*.jsonl'))
    if args.file and not sources[0].exists():
        sources = [Path(cfg['raw_dir']) / args.file]
    if not sources or not all(p.exists() for p in sources):
        raise FileNotFoundError('No matching JSONL files')
    manifest = Path(cfg['reports_dir']) / 'conversion_manifest.csv'
    old = {}
    if manifest.exists():
        with manifest.open(newline='', encoding='utf-8') as f:
            old = {r['source_file']: r for r in csv.DictReader(f)}
    for src in sources:
        print('Converting:', src, flush=True)
        result = convert_file(src, cfg, args.overwrite)
        old[src.name] = result
        with manifest.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['source_file','valid_rows','invalid_rows','parts','bytes'])
            writer.writeheader()
            writer.writerows(old.values())
        print(result, flush=True)

if __name__ == '__main__':
    main()
