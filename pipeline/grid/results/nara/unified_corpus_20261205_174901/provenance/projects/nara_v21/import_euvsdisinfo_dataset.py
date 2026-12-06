import pandas as pd
import json
import hashlib
from pathlib import Path

ROOT = Path("input/euvsdisinfo")
TARGET = 100
SEED = 42

# 1. Identify the downloaded dataset.
files = list(ROOT.rglob(
    "euvsdisinfo_all_texts_rename.csv"
))

if not files:
    files = list(ROOT.rglob("*.csv"))

if len(files) != 1:
    raise RuntimeError(
        f"Expected exactly one source CSV. Found: {files}"
    )

path = files[0]

print("Input:", path)

df = pd.read_csv(
    path,
    encoding="utf-8-sig",
    sep=None,
    engine="python",
    dtype=str
).fillna("")

df.columns = [
    c.strip().lower()
    for c in df.columns
]

print("Original rows:", len(df))
print("Columns:", df.columns.tolist())

# 2. Validate the dataset schema.
required = {
    "date",
    "links",
    "title",
    "outlets",
    "country",
    "disinformation",
    "information"
}

missing = required - set(df.columns)

if missing:
    raise ValueError(
        f"Missing columns: {missing}"
    )

# 3. Remove incomplete and duplicate records.
for col in required:
    df[col] = df[col].str.strip()

df = df[
    df["links"].ne("")
    & df["disinformation"].ne("")
    & df["information"].ne("")
].copy()

df = df.drop_duplicates(
    subset=["links"]
)

print("Complete unique cases:", len(df))

# 4. Identify Romanian-related cases.
pattern = r"\b(?:romania|romanian|românia|românesc)\b"

df["romania_country"] = (
    df["country"].str.contains(
        pattern,
        case=False,
        regex=True,
        na=False
    )
)

df["romania_mention"] = (
    df[
        ["title", "disinformation", "information"]
    ]
    .agg(" ".join, axis=1)
    .str.contains(
        pattern,
        case=False,
        regex=True,
        na=False
    )
)

df["case_date"] = pd.to_datetime(
    df["date"],
    format="mixed",
    dayfirst=True,
    errors="coerce"
)

df["year"] = df["case_date"].dt.year

print("\n=== ROMANIAN RELEVANCE ===")
print("Country matches:", df["romania_country"].sum())
print("Text matches:", df["romania_mention"].sum())
print("Unparsed dates:", df["case_date"].isna().sum())

# 5. Restrict selection to the overlapping period.
eligible = df[
    (df["romania_country"] | df["romania_mention"])
    & df["year"].between(2019, 2022)
].copy()

print("Eligible 2019-2022 cases:", len(eligible))

# Prioritise cases explicitly targeting Romania.
primary = eligible[
    eligible["romania_country"]
]

secondary = eligible[
    ~eligible["romania_country"]
]

selected_primary = primary.sample(
    n=min(TARGET, len(primary)),
    random_state=SEED
)

remaining = TARGET - len(selected_primary)

selected_secondary = secondary.sample(
    n=min(remaining, len(secondary)),
    random_state=SEED
)

selected = pd.concat(
    [selected_primary, selected_secondary],
    ignore_index=True
)

# 6. Export full case content.
out = ROOT / "cases.jsonl"

with out.open("w", encoding="utf-8") as f:
    for _, row in selected.iterrows():

        case_id = "EU_" + hashlib.sha256(
            row["links"].encode("utf-8")
        ).hexdigest()[:16]

        record = {
            "id": case_id,
            "source": "EUvsDisinfo",
            "factcheck_url": row["links"],
            "title": row["title"],
            "date_original": row["date"],
            "year": int(row["year"]),
            "outlets": row["outlets"],
            "country": row["country"],
            "summary_original": row["disinformation"],
            "response_original": row["information"],
            "summary_links": [],
            "evidence_links": [],
            "romania_country": bool(
                row["romania_country"]
            ),
            "dataset_doi": "10.17632/yhdtkszvgp.2",
            "review_status": "pending"
        }

        f.write(
            json.dumps(
                record,
                ensure_ascii=False
            ) + "\n"
        )

selected.to_csv(
    ROOT / "selected_cases.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n=== IMPORT FINISHED ===")
print("Selected cases:", len(selected))
print("Output:", out)
print("Review status: pending")

print("\nYear distribution:")
print(
    selected["year"]
    .value_counts()
    .sort_index()
    .to_string()
)

if len(selected) < TARGET:
    print("WARNING: Target of 100 cases not reached.")

if selected.empty:
    raise SystemExit("ERROR: No eligible cases.")
