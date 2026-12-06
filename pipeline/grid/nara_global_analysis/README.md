# NARA Global Narrative Analysis — RoDNaC

Researcher: Alexandru-Petrut Matei. Input: frozen NARA 2.4 + 2.5 unified corpus. No new claim extraction. All paths are on Grid; use the existing NARA 2.4 Python environment and local Ollama/Hugging Face caches.

## Run on FEP

```bash
cd ~/rodnac/nara_global_analysis
BASE="$HOME/rodnac/nara_v21"
CORPUS=$(find "$HOME/rodnac/results/nara" -maxdepth 1 -type d -name 'unified_corpus_*' | sort | tail -n 1)
BASELINE=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["baseline"])' "$CORPUS/summary.json")
OUT="$HOME/rodnac/results/nara/global_$(date +%Y%m%d_%H%M%S)"
source "$BASE/.venv/bin/activate"
mkdir -p "$OUT"
printf 'CORPUS=%q\nOUT=%q\nBASE=%q\nBASELINE=%q\n' "$CORPUS" "$OUT" "$BASE" "$BASELINE" > analysis_paths.env
python -m py_compile global_analysis.py
bash -n prepare.sbatch && bash -n synthesis.sbatch
python global_analysis.py audit --corpus "$CORPUS" --out "$OUT" --base "$BASE" --baseline "$BASELINE"
PREP=$(sbatch --parsable prepare.sbatch "$CORPUS" "$OUT" "$BASE" "$BASELINE" 50)
PREP=${PREP%%;*}
NARR=$(sbatch --parsable --dependency=afterok:"$PREP" synthesis.sbatch "$CORPUS" "$OUT" "$BASE" "$BASELINE")
printf 'PREP=%s\nNARR=%s\nOUT=%s\n' "$PREP" "$NARR" "$OUT"
```

The prepare job requests 1 H100, 16 logical CPUs, 96 GB, up to 12 h. The synthesis job requests 2 H100, 16 CPUs, 96 GB, up to 12 h with 10.5 h inference budget. It runs only if preparation succeeds. These are limits, not duration estimates. Confirm no prior NARA job or autosubmitter remains active. GPU allocation is decided by SLURM. A fixed pair of local Ollama ports (11651,11652) is checked before use, no reuse of other servers.

## Inputs and provenance

`claims_all_valid.jsonl` and `articles.jsonl` are read in full. The full annotation inventory is joined by the exact unified collector claim ID; all claim records map back to original IDs. `closed_claim_tasks.jsonl` is used for paired McNemar tests, using actual discordant article pairs, Holm correction. Input hashes, frozen source hashes, package versions, settings and taxonomy are recorded. The original source of NARA 2.4 must still match its SQLite metadata; model digests are checked before synthesis. No downloads or changes to the existing corpus.

The original deduplicated claim inventory is preserved. For clustering we additionally collapse records with identical normalised wording and stance within each publication; do not merge across articles or collapse different stances. All original IDs receive a membership label. Full BGE-M3 window embeddings use the existing NARA `Encoder.full` (768 token windows, 96 overlap, or frozen values if different). A separate BGE-M3 article representation limited to 128 tokens is a controlled comparison only, not the primary analysis. Embedding cache files are generated atomically after each entire representation; a failure during one embedding pass may require repeating that pass. CPU UMAP on the entire claim inventory can take substantial time; no real runtime benchmark has been performed. Primary UMAP cosine, 15 neighbours, 10 dimensions; HDBSCAN size=5, samples=3; sensitivity (10,3) and (20,5); two seeds for primary stability. Silhouette uses at most 3000 non-noise points in UMAP coordinates, not semantic gold validity. Recurrence: distinct articles and domains, not count of model outputs. Noise remains -1. No forced assignment.

BERTopic is article-level (all recovered articles), with BGE-M3 full text, size grid 15,30,50,100; primary size 30 and second-seed ARI; BGE-128 comparison at size 30. Coherence c_v and c_npmi, topic diversity and outlier share. Romanian stopwords recorded. Cluster-to-topic links count distinct articles. Closed cohort sensitivity is restriction of the same fit, not a separate clustering fit. This is a sample analysis, not a prevalence estimate for the entire Romanian press.

Narrative synthesis: default **50 windows** (target 40 semantic and 10 mixed-cluster controls), up to 8 claims per window, unique publication and wording, prioritize one window per cluster; deterministic sampling. Full evidence retained for selected windows; records above 450 UTF-8 bytes claim / 900 bytes evidence are excluded from synthesis only (not clustering). Both prompt budgets checked. Controls are not gold negatives. All 4 frozen model tags x 2 prompt variants; original NARA compact prompt, schema, retries, validation and SQLite storage reused. Narrative outputs are candidates, not verified disinformation; factual status mixed_or_unverified, no external evidence verification. Outputs of multiple models are not unique narratives. This samples global clusters, does not exhaustively annotate every cluster. Human review still required; the narrative review JSONL is separate from the claim HTML workflow.

## Monitor / recover

```bash
source analysis_paths.env
squeue -u "$USER"
cat "$OUT/compute_status.json"
ls -lh "$OUT"
tail -n 30 "$OUT"/prepare-*.log
```

After synthesis begins, monitor `synthesis-*.log`. On interruption, stop the job through SLURM, wait until it leaves the queue, then export committed narrative task results (no GPU or inference):

```bash
source analysis_paths.env
source "$BASE/.venv/bin/activate"
flock -n "$OUT/.global.lock" python global_analysis.py export --corpus "$CORPUS" --out "$OUT" --base "$BASE" --baseline "$BASELINE"
```

If prep fails, inspect the log, and resubmit the same prepare job with identical inputs and output directory; completed embedding passes are cached. Submit a new dependent synthesis job only after cancelling the old dependent job if still pending. Do not resume with modified code/config in the same output. Synthesis resumes through the same Store and fixed config. Any `CONTEXT_WARNING_REVIEW_REQUIRED` must be investigated before reporting narrative results. GPU resident verification is inherited from NARA.

## Key outputs

- `paired_prompting.csv`: actual one/few discordance counts and corrected p-values.
- `claim_cluster_membership.jsonl`, `representative_links.jsonl`, `representatives.jsonl`, `embedding_row_ids.json`: auditable relations and all IDs.
- `claim_cluster_metrics.csv`, `cluster_summary.csv`, `cluster_year.csv`, `cluster_source.csv`, `cluster_annotation_labels.csv`, `cluster_closed_sensitivity.csv`: structural/semantic analysis.
- `topic_metrics.csv`, `article_topics.csv`, `topic_sizes.csv`, `article_topics_128.csv`, `topic_sizes_128.csv`, `cluster_topic_links.csv`: topic analysis.
- `candidate_sampling.json`, `narrative_items.jsonl`, `global_narrative.sqlite`, `global_narrative_tasks.jsonl`, `global_narratives.jsonl`, `candidate_agreement.csv`, `narrative_coverage.csv`, `narrative_taxonomy.csv`, `narrative_scope.csv`, `narrative_support.csv`, `narrative_topic_links.csv`: sampled narrative synthesis, full task statuses, actual support.
- `narrative_human_review.jsonl` + private key: blinded outputs for subsequent separate evaluation; not compatible with claim-only HTML.
- `analysis_manifest.json`, `config_snapshot.json`, `taxonomy_snapshot.json`, logs and `compute_status.json`: audit.

## Verification

Local checks performed: Python compilation, Bash syntax; input preview parse and evidence/ID matching using actual three preview records; exact paired test on synthetic complete cohort, rejection of missing condition; candidate generation against archived compact prompt code with synthetic clusters and taxonomy; export of committed SQLite record on simulated interruption. No actual Grid/GPU execution or full UMAP/BERTopic validation was possible in the local environment, which lacks the relevant libraries/model cache. No new empirical results are claimed by this package.
