# NARA v2.4 — production robustness (24h)

Patch based on the exact source archive `nara_code_315673.tar.gz` and the diagnostic for job 315673, not an earlier version of NARA. Install from FEP only when no jobs use this project. Do not mix output from the old wire protocol with the new one as one homogeneous experiment. It creates a new run through the existing launcher, leaving corpus, model cache, taxonomy, environment and earlier runs unchanged.

## Install

```bash
cd ~/rodnac/nara_v21
unzip -o NARA_v2_4_robust24.zip -d nara24_v24_patch
source .venv/bin/activate
python nara24_v24_patch/install.py --root .
python -m compileall -q nara tests
python -m unittest discover -s tests -v
bash -n launch_nara24.sh && bash -n slurm/run_nara24.sbatch
```

The installer checks hashes against the supplied archive, backs up replaced files, and refuses unexpected source changes. The test suite contains 14 existing tests and 10 new tests. Tests use synthetic inputs, mocked HTTP, CPU-side orchestration and SQLite, not actual GPU inference. The original `config.json` is not overwritten (the existing legacy tests need it). The production launcher uses `config.nara24.template.json`.

## Launch

```bash
export OLLAMA_MODELS="$HOME/rodnac/models/ollama"
# Optional: exclude the actual node of the prior CUDA/ECC failure, job 315665.
BAD_NODE=$(sacct -X -n -j 315665 --format=NodeList%80 | awk 'NF {print $1; exit}')
# Inspect this value before submitting; don't exclude job 315673's healthy node on account of LLM format errors.
echo "$BAD_NODE"
NARA_EXCLUDE_NODE="$BAD_NODE" bash launch_nara24.sh
```

Production skips synthetic smoke and external factchecks; it retains CUDA preflight and real-data pilot. If the previous hardware-problem node is unknown or has been repaired, omit the exclusion. No GPU allocation manually needed.

```bash
RUN=$(cat .nara24_latest)
JOB=$(cat "$RUN/job_id.txt")
watch -n 10 "python -m nara.monitor24 --run '$RUN'"
# another terminal:
tail -F "$RUN/events.jsonl"
# another terminal:
watch -n 10 'squeue -u "$USER" -o "%.10i %.12a %.12P %.15j %.3t %.12M %.12l %.12L %R"'
```

## Design changes and trade-offs

- Four cached model tags and their quantisation/digests unchanged. One-shot has one demonstration; few-shot has five, with the same task rules and segment inputs across models. Thinking is disabled where the model exposes a supported control. Two concurrent requests per GPU initially (was four); not a measured optimal throughput setting. Context requested 32768, conservative input+output safety budget 24576. Common article segments max 2400 UTF-8 bytes (was up to 9000 on long articles); segmentation now also applies when full article would fit context but might produce excessive output. Whole article for short articles. Boundary overlap repeats one complete fragment, up to 480 bytes; all source characters covered. This loses some simultaneous global context on long articles, not text. Quotes and claim spans are reconstructed from selected contiguous source fragment IDs, so extraction granularity changes from free-form exact substring to source-fragment ranges. Original article and slice/fragment offsets are stored. Entity mentions must remain grounded. The exact-copy rate is guaranteed by construction for accepted reconstructed spans and is no longer an independent model-quality metric. Human grounding and semantic recall still require review.
- Canonical claim and narrative fields retained. Compact LLM wire uses short keys, source IDs, short narrative claim aliases and taxonomy aliases, and reconstructs redundant fields deterministically. External veracity is not assessed; narrative factual status stays `mixed_or_unverified`. No model replacements and no truth labels without evidence. Raw wire JSON and prompt hashes are stored. Evidence reconstruction does not prove semantic correctness.
- Claim generation first attempt up to 3072 tokens, retry up to 6144. Narrative first 2048, retry up to 4096. Two attempts, first temperature 0, second 0.1 and seed+1, fixed correction instruction (same number of demonstrations). Timeout 360 seconds capped by remaining budget where possible. Requests reaching length still invalid: complete JSON list elements may be preserved separately as partial records; no invented completion or coercion of invalid output into valid. Invalid IDs/roles still rejected; partial records kept with invalid parent status. A real technical failure streak can still trip the infrastructure breaker. Do not suppress errors from logs.
- 12 real pilot articles (96 tasks), blocks of six articles. Target remains 300 articles, 2400 tasks, not a guarantee. Pilot estimates throughput but does not hard-fail just because projected sample is small. A no-useful-output pilot stops new LLM calls intentionally rather than burning the whole budget; other quality shortfalls are recorded. 14h claim budget, 5h narrative budget, reporting/topic reserve and hard watchdog retained. The stage budget may end early; pending tasks explicitly remain pending. Only closed matched items enter primary consolidated claim inventory; individually recoverable partial records are available in task results and CSV with status, not promoted to valid. Independent supplementary topic errors are recorded and do not erase LLM annotations.
- Strict early export `evaluatori_200.jsonl` remains 25 common valid nonempty articles x 8. Separate `evaluatori_200_all_attempts.jsonl` is 25 common terminal articles x 8 including invalid, failed, empty or partial results. The latter is not 200 successful annotations. Both are blinded; private keys stay private. It is an alternative evaluation dataset for measuring missingness/selection bias, not a substitute for fully valid outputs. Original text kept. Full scope and statuses are recorded.
- `compute_finished` = goals met; `compute_finished_partial` = controlled end with explicit issues (can have SLURM COMPLETED); `incomplete` = unhandled failure, `context_warning_requires_review` = backend context warnings. Inspect `completion_summary.json`, `experiment_audit.json`, task/attempt logs and `sacct`, not SLURM alone. Existing SQLite writes/checkpoints preserve completed calls. A new job after hard hardware failure or time limit is not automatically requeued; resume/extend across allocations has not been validated. Do not modify source during an active run.

No local tests can guarantee behavior of the four installed Ollama models, actual throughput, no runtime failure, or 100% semantic accuracy on the cluster. First real pilot is the operational validation. Keep logs and do not silently relabel failures. A 24h job can finish earlier if work is finished or no useful results are being produced. 
