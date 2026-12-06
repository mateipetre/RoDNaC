# RoDNaC / NARA v2.1 — controlled revision experiment

**From Claims to Narratives: Exploring Romanian Disinformation**  
Pachet independent pentru SLURM, două GPU-uri, maximum 72 h de walltime per job de producție. Nu modifică pipeline-ul anterior sau corpusul sursă. Versiunea include protocolul uman v4, codul Python, configurarea, prompturile, schemele JSON, testele și scripturile de rulare.

## 0. Ce este implementat și ce trebuie furnizat

Implementarea nu conține articolele RoDNaC, checkpoint-uri LLM, gold fact-checks sau rezultate inventate. **Nu a fost executată pe clusterul tău.** Testele locale folosesc fixture-uri sintetice și backend simulat. Testul real GPU este obligatoriu; analiza umană și verificarea licențelor rămân activități separate de jobul de 72h. Nu există garanție de calitate semantică sau de finalizare în 72h pentru un volum fix. Pilotul dimensionează benchmark-ul; un eșec persistent oprește experimentul, în loc de a produce o comparație dezechilibrată.

Configurarea implicită folosește `qwen3:8b`, `gemma4:e4b`, `ministral-3:8b`, `llama3.1:8b`. Confirmă că acestea sunt exact tagurile/cache-urile tale; identificatorii efectivi și digesturile sunt înregistrate. Nu presupune că tagurile implicite sunt BF16. Sunt preferate cuantizări identice; `allow_mixed_quantization: false` respinge o diferență între modele. Dacă alegi să permiți diferența, documentează confounding-ul model–cuantizare; nu prezenta efectul drept efect pur al arhitecturii.

### Inputuri necesare

- Un Parquet (sau glob de Parquet-uri) de publicații deduplicate: `publication_id`, `text`, `url`, `domain`, `source_group`, `publication_date`, `title`. Doar `text`, `url`, `source_group` sunt strict obligatorii; ID-ul se derivă dacă lipsește. Adaptează `columns` din config la numele reale. Folosește nivelul canonizat *publications*, nu capturi brute WARC repetate. Data colectării/anul fișierului NU trebuie mapate ca dată de publicare. Pentru articole cu date incerte păstrează NULL. `text` trebuie să fie textul integral disponibil, nu un câmp deja scurtat.
- `input/factchecks.jsonl`: minimum 50 de cazuri curate, cu dovezi primare și verdict mapat verificat manual. Folosește sursele indicate de revieweri; nu transforma automat articolele de demontare în exemple false.
- `input/taxonomy.json`: taxonomia SemEval-2025 Task 10 importată din resursa oficială, verificată și versionată. Se păstrează etichetele originale, iar explicațiile/narațiunile sunt în română. Nu forțăm maparea în afara domeniilor SemEval.

## 1. Instalare pe host cu internet și cache comun

```bash
unzip NARA_v2_1_SLURM.zip
cd nara_v21
bash setup.sh
source .venv/bin/activate
# Ollama trebuie instalat de administrator sau disponibil ca binar în PATH.
command -v ollama
ollama --version
# pornește serverul/cache-ul conform regulilor clusterului; nu pe login node dacă este interzis.
export OLLAMA_MODELS=/cale/catre/cache/ollama/models
export HF_HOME=/cale/catre/cache/huggingface
bash cache_models.sh
mkdir -p input
```

`setup.sh` instalează bibliotecile și rulează testele. Instalează PyTorch cu versiunea CUDA compatibilă cu clusterul conform documentației site-ului înainte de setup, dacă mediul implicit nu o furnizează. Pachetul freezează mediul efectiv în `runtime.json`; intervalele din `requirements.txt` sunt orientative de compatibilitate, nu o validare a tuturor combinațiilor. Folosește un Ollama actual compatibil cu tagurile, structured outputs și parametrul `think`. Verifică `OLLAMA_MODELS` și `HF_HOME` pe compute node. Nu se descarcă modele în timpul jobului.

## 2. Pregătirea resurselor

### Corpus

```bash
ln -s /cale/catre/publications.parquet input/articles.parquet
# sau editează paths.corpus pentru globul existent; verifică columns.* din config.json
python - <<'PY'
import duckdb
con=duckdb.connect()
print(con.execute("DESCRIBE SELECT * FROM read_parquet('input/articles.parquet')").fetchdf())
PY
```

Dacă ai doar DuckDB, din proiectul original exportă tabela/view-ul de publicații canonizate (înlocuiește numele `publications` cu numele real):

```bash
python - <<'PY'
import duckdb
con=duckdb.connect('/cale/catre/rodnac.duckdb',read_only=True)
print(con.execute('SHOW TABLES').fetchall())
# După confirmarea view-ului și a spațiului disponibil, adaptează această comandă:
# con.execute("COPY (SELECT * FROM publications) TO '/cale/publications.parquet' (FORMAT PARQUET, COMPRESSION ZSTD)")
PY
```

Auditul pe întreaga tabelă exportă missing dates și mediane separate pentru dated/undated; benchmark-ul folosește un pool determinist și include separat potrivirile URL de fact-check căutate în întregul corpus. Domeniile editoriale general-interest şi specialised-and-other nu sunt etichete de veridicitate. Pool-ul implicit este 6.000; dacă resursele externe nu au suficientă suprapunere, jobul oprește înainte de inferență. Mărește `candidate_pool` sau îmbunătățește URL-urile originale **înainte de o nouă rulare**, nu coborî pragul arbitrar. Potrivirile semantice sunt candidați, nu etichete gold. Nu se pretinde reprezentativitate pentru 4.37M publicații.

### Taxonomie SemEval

```bash
python -m nara.import_taxonomy --reviewed-by 'Petre Matei' --out input/taxonomy.json
# Dacă hostul nu accesează PDF-ul: descarcă PDF-ul oficial manual, apoi
python -m nara.import_taxonomy --pdf /cale/NARRATIVE-TAXONOMIES.pdf --reviewed-by 'Petre Matei' --out input/taxonomy.json
```

Verifică TSV-ul rezultat față de figurile 1–2 ale PDF-ului oficial. Parserul refuză extragerea dacă nu recunoaște 38 subnarațiuni URW și 36 CC. Include și fallback `parent: Other` conform convenției oficiale; cazurile fără narațiune specifică sunt `unmapped/out_of_scope`. Dacă PDF-ul are layout incompatibil, completează `resources/taxonomy_template.tsv` cu etichetele oficiale și rulează:

```bash
python -m nara.resources taxonomy --labels input/taxonomy.tsv --reviewed-by 'Petre Matei' --out input/taxonomy.json
```

### Fact-checks

Folosește `resources/factchecks_template.csv`; completează ID, afirmație în română, citatul extern relevant, URL dovadă, URL fact-check, verdict, sursă, persoana care a verificat și URL-urile publicațiilor originale separate de `|`. Păstrează verdictul original într-o coloană suplimentară. Nu pune verdictul explicit al fact-checkerului în `evidence_text` dacă testezi predicția independentă a verdictului. Un articol neutru ori care infirmă afirmația nu este echivalent cu promovarea sa.

Opțional, pregătește `input/factcheck_urls.txt` cu URL-urile publice selectate și extrage metadata ClaimReview unde este disponibilă:

```bash
python -m nara.collect_candidates --urls input/factcheck_urls.txt --out input/factcheck_candidates.csv
# Revizuiește manual afirmațiile, dovezile primare și verdictul; salvează input/factchecks.csv.
python -m nara.resources factchecks --csv input/factchecks.csv --out input/factchecks.jsonl
```

Nu există un gold verificat livrat în ZIP; această etapă nu poate fi înlocuită cu output LLM sau ghicire. Verifică drepturile de acces, utilizare și redistribuire. Vezi `resources/SOURCES.md`.

## 3. Preflight / smoke / producție

În `slurm/run.sbatch` confirmă `--partition`, `--account`, GPU-urile, RAM și limita de walltime de 3 zile. Dacă partiția acceptă mai puțin, folosește joburi reluabile; timpul total efectiv consumat pe GPU va trebui contabilizat separat. Rulează din directorul `nara_v21`.

```bash
source .venv/bin/activate
python -m unittest discover -s tests -v
# Opțional, job scurt de smoke cu modele reale; aceeași configurație și aceleași inputuri:
sbatch --time=02:00:00 slurm/run.sbatch --smoke-only
# După verificarea smoke_results.jsonl, rulează producția:
sbatch slurm/run.sbatch
# Sau direct producția: execută automat smoke dacă nu a fost rulat în acest director.
```

Nu rula două joburi simultan cu același `paths.output`. Lock-ul flock previne scrierea concurentă. Folosește storage persistent cu suport SQLite locking și spațiu suficient pentru raw outputs. Un job pornește două servere Ollama, fiecare legat la GPU-ul alocat de SLURM, un model încărcat per server, până la patru cereri concurente per GPU. GPU 0 deservește modelele 1/3; GPU 1 modelele 2/4. Dacă OOM, înainte de un run nou redu `parallel_requests_per_gpu` la 2 sau 1 și rerulează smoke. Nu modifica parametrii într-un run existent. Se păstrează aceeași configurație de decodare (temperature 0, top_p 1, seed, schema). Chat template nativ fiecărui checkpoint; nu pretindem reproducibilitate bitwise.

### Configurația de 72 ore

| Element | Configurație |
|---|---|
| Modele × prompting | 4 × 2 = 8 condiții; one-shot 1 exemplu, few-shot 5 (primul comun) |
| Benchmark principal | target 1.500 articole, minimum 100; pilot 12, blocuri 50; dimensiunea finală determinată din throughput pilot |
| Task-uri claim | până la 12.000 pentru target; apelurile pot fi mai multe din cauza segmentelor și retry-urilor |
| Verificare | până la 150 claims comune (gold extern + extrase) × 8 |
| Narațiuni | până la 100 clustere comune × 8; candidați semantici și controale mixte |
| Buget | maximum 42h claim stage, 7h verify, 8h narrative, rezerve pentru pregătire, topic modelling, export |
| Quality gates | canary sintetic pentru cele 3 task-uri + canary context lung, 85% valid per condiție/blocuri închise, 75% ieșiri pilot cu claims, circuit breaker 8 eșecuri consecutive per model, maximum 3 încercări per apel |
| Human | prima livrare 200 ieșiri; evaluare extinsă până la 100 claims de verificare și 50 clustere, toate 8 condițiile comune |

Regulile de oprire și pilotul depind de bugetul și validitatea structurală, nu de un scor factual favorabil. Un bloc se închide doar după stări terminale în toate condițiile. Înregistrăm și task-urile planificate dar neîncercate. Dacă nu se atinge minimum-ul, jobul este incomplet; nu raporta succes. Nu confunda plafonul de 72h cu o predicție de finalizare; timpul în coada SLURM și evaluarea umană nu sunt incluse.

## 4. Context: fără trimming intenționat

- `num_ctx=32768` pentru toate modelele; plafon conservator de planificare 16.384, inclusiv instrucțiuni, demonstrații, buget de șablon 1.024 și răspuns de 4.096 tokeni pentru claims (512 verify, 2.048 narrative). Estimarea folosește numărul de octeți UTF-8 ai promptului serializat, nu numărul exact de tokeni. Cu schema/rolurile curente, promptul few-shot gol + rezervă șablon ocupă circa 5.038 unități din buget; pragul textului articolului este deci circa 7.250 octeți UTF-8, minus costul de escaping, **nu o limită de caractere sau de tokeni**.
- Dacă încape în bugetul comun, întregul text stocat intră într-un singur apel. Dacă nu, segmentele pornesc de la maximum 9.000 octeți, cu overlap până la 350 caractere, apoi se micșorează adaptiv. Se verifică ambele prompturi înainte de a trimite. Același plan se aplică tuturor modelelor. Toate segmentele sunt adnotate; acoperirea caracterelor sursă se calculează explicit. Dacă un segment eșuează, task-ul este invalid, nu se consideră complet. Agregarea elimină duplicate exacte după text normalizat și poziții. Nu înseamnă acces simultan la întregul articol în cazul segmentării; interpretarea relațiilor inter-segmente rămâne o limitare.
- API-ul nu oferă în toate versiunile Ollama un flag cert de non-truncation. Folosim buget conservator, contoare backend, canary început/final și detectarea warning-urilor serverului. Aceste măsuri nu constituie dovadă absolută că backend-ul nu a trunchiat niciodată. Un warning de context invalidează starea de succes până la investigare. Nu raporta textul drept integral față de pagina web dacă Common Crawl l-a stocat trunchiat.
- BGE-M3 full text: ferestre tokenizer-aware de maximum 768 tokeni, overlap 96, verificare efectivă a lungimii și pooling ponderat. E5 folosește ferestre ajustate contextului de 512. MiniLM 128 rămâne *doar baseline trunchiat intenționat* pentru comparația BERTopic, niciodată contextul principal de claim annotation. Nu impunem K=75. Raportăm coherence c_v/c_npmi, diversity, outliers, sensitivity și stability; asociem topicurile și claim clusters pe documente comune.
- Task B vede afirmația și dovezile externe selectate (extrase, maximum 3.000 octeți fiecare, curate explicit). Task C vede afirmațiile, citatele, stance și metadate de verificare provizorii, nu toate articolele întregi simultan. Clusterele care nu încap în buget sunt excluse explicit din benchmark-ul narativ; motivele sunt raportate. Evaluatorii primesc aceste intrări plus articolele integrale disponibile ca audit suplimentar.

## 5. Monitorizare fără intervenție manuală continuă

```bash
squeue -u "$USER"
tail -f runs/nara_v21/events.jsonl
# într-un terminal separat (read-only, nu afectează producția)
watch -n 30 'source .venv/bin/activate; python -m nara.monitor --run runs/nara_v21'
# log server GPU / erori SLURM:
tail -n 100 slurm-JOBID.err
```

`events.jsonl` conține `model_start`, `inference_attempt`, `model_progress`, `task_complete`, `coverage`, `heartbeat`, `circuit_breaker`, `early_human_ready`, `topic_result` și `compute_finished`/`run_failed`. Include model, prompt, item ID, număr task-uri, timp per apel, ETA model/bloc și ETA aproximativă a etapei, tokeni, validare, eroare. ETA este din throughput observat, nu promisiune; încărcarea modelelor, alte etape și durata SLURM sunt distincte. `attempts_raw.jsonl` și SQLite păstrează și răspunsuri respinse. `context_coverage.csv` documentează input și segmente. Consolele GPU sunt `ollama_gpu0_JOBID.log`, `ollama_gpu1_JOBID.log`.

### Reluare și audit

```bash
# după o întrerupere reală, aceeași configurație, același run, cod și checkpoint-uri:
sbatch slurm/run.sbatch
# pentru export read-only după oprirea jobului:
python -m nara.run --config config.json --audit-only
```

Task-urile terminale nu sunt duplicate; apelurile valide deja comise pot fi restaurate. SQLite păstrează stările și retry-urile. Dacă o condiție eșuează repetat, nu reseta automat stările ca și cum nu ar fi existat; investighează eroarea și fă un run nou dacă schimbi codul/modelul/promptul. Pentru faze închise, reluarea nu extinde post-hoc benchmark-ul. `compute_status.json` trebuie verificat: `compute_finished` înseamnă numai finalizare computațională, nu validare umană.

## 6. Evaluarea umană — prima livrare în timpul rulării

După ce sunt disponibile 25 de articole procesate valid și nevid de toate cele 8 condiții, se scriu atomic:

```
runs/nara_v21/early_human/evaluatori_200.jsonl
runs/nara_v21/early_human/researcher_key_200.jsonl
```

Primul este pentru cei trei evaluatori, al doilea este privat. Sunt **200 ieșiri LLM = 25 articole × 8 condiții**, 25 per condiție. Fiecare ieșire conține toate claims extrase, un claim focal ales determinist și textul original integral, URL-ul, segmentele și pozițiile exacte. Nu sunt 200 afirmații distincte; o afirmație poate apărea în mai multe condiții. Designul permite comparație pereche la nivel de articol, nu comparație pereche a afirmațiilor focale diferite. Alegerea se face din intersecția complet validă și se îngheață; statisticile end-to-end raportează separat eșecurile. Nu trimite cheia privată și nu o consulta înainte de evaluare dacă ești și al treilea evaluator. Dacă 25 de articole comune nu sunt disponibile la sfârșitul etapei, se raportează eșecul; nu se fabrică 200 rânduri.

Trimite fiecare evaluator o copie a JSONL și `protocol/reviewer.html`, plus PDF-ul v4. Deschide HTML local în browser, încarcă fișierul anonim, evaluează claim-ul focal și exportă periodic `ratings_focal.jsonl`. Browserul nu transmite datele pe internet; salvarea este manuală prin export. Fă un pilot separat de 15–20 exemple înainte de blocarea rubricii, fără a-l include în test. Toți evaluatorii caută dovezi externe pentru cele 200 de afirmații focale; la opinii și lipsă de dovezi sunt permise abstentions documentate. Nu deschide fișierul de text integral în Excel (limită de celulă). Rulează după primirea celor trei fișiere:

```bash
python -m nara.early_metrics --run runs/nara_v21 --ratings evaluator_A.jsonl evaluator_B.jsonl evaluator_C.jsonl
```

Rezultate `early_focal_quality.csv`, `early_focal_agreement.csv`, `early_factcheck_adjudication_queue.csv`. Nu reprezintă recall sau acuratețe factuală LLM: faza inițială extrage claims, nu prezice adevărul lor.

### Evaluare extinsă pentru articol

După fazele claim/verify/narrative, folderul `human/` include `blind_tasks.jsonl` (intrări, articole originale, predicții), `reference_inputs.jsonl` (fără predicții), `R1/2/3_ratings.csv`, `R1/2/3_reference_template.jsonl`, `adjudicated_matches_template.jsonl`, `external_evidence_links.json`, `sample_counts.json`, cheia privată `private_key.jsonl`. Folosește referințele independente înainte de predicții; aceiași evaluatori judecă aceleași ID-uri. Pentru recall, extrag independent toate claims eligibile din articole și apoi se adjudecă. Pentru verificare, `gold_veracity` este eticheta adjudecată. Pentru narațiuni, `gold_narratives` conține lista de narațiuni de referință cu `taxonomy_mapping` (listă de etichete) sau listă goală. În `gold_claims`, fiecare referință conține `normalised_claim_ro`, `check_worthy` boolean, `publisher_stance`, `entity_framing` listă de obiecte `entity_mention`, `fine_grained_roles`. Toate rândurile adjudecate au `reviewed: true`. În matches, `claim_pairs` este lista de obiecte `{gold_index:0,pred_index:0}` (indici de la zero, aliniere unu-la-unu); `narratives` este lista (în ordinea predicțiilor) cu `valid_member_ids`, `grounded_member_ids`, `accepted` boolean. Completează rațiunile separat. Pentru un output fără narațiuni, `narratives` este []. Nu deduce gold de la majoritatea LLM-urilor. Fiecare rating aplicabil 0/1/2 sau N/A; valorile lipsă sunt respinse.

```bash
python -m nara.human --run runs/nara_v21 \
  --gold adjudicated_gold.jsonl --matches adjudicated_matches.jsonl \
  --r1 ratings_A.csv --r2 ratings_B.csv --r3 ratings_C.csv
```

Scorurile extinse sunt la nivel de ieșire completă, nu doar claim-ul focal. Se raportează F1 al extragerii, checkworthiness F1 pe claims aliniate, stance, entity roles, verificare, prezența narațiunii, membership precision, grounding rate, acceptance rate, taxonomy micro-F1, rubrici umane, alpha ordinal pentru trei evaluatori, kappa perechi și bootstrap pereche al diferențelor one/few-shot. Unele metrici (ex. F1 pe clasă rară) necesită calcul suplimentar după adjudecare; eșantionul real poate fi mai mic decât targetul, în funcție de intersecția comună. Nu interpreta metricile de validitate JSON drept acuratețe semantică. În cazul în care aceeași afirmație focală nu apare în toate condițiile, nu raporta kappa inter-model pe ea; comparația factuală comună are itemi fixați separat.

## 7. Outputs pentru paper / verificare finală

| Output | Interpretare |
|---|---|
| `model_metadata.json`, `runtime.json`, `config_snapshot.json`, `demonstrations.json`, `schemas.json` | checkpoint/digest/quantisation, versiuni, hardware, context, prompt & schema |
| `corpus_audit.csv`, `corpus_yearly.csv` | dated/undated, mediane, grupuri editoriale |
| `tables/coverage.csv`, `common_coverage.csv`, `task_manifest.csv` | planned/attempted/terminal/valid/failed/pending; numitorii expliciți |
| `experiment_audit.json`, `attempts_raw.jsonl`, `attempts_diagnostics.csv` | reconciliere task-uri vs apeluri vs retry-uri vs afirmații |
| `tables/context_coverage.csv` | context integral/segmente, acoperire, caractere, bytes, tokeni raportați |
| `claim_annotations.parquet`, `tables/claim_structural_quality.csv`, `label_distribution.csv` | claims, strict/normalised match, distribuții structurale (nu gold) |
| `factcheck_alignment_candidates.jsonl`, `verification_items.jsonl`, `verification_annotations.parquet` | matching candidați și verificare externă; gold privat separat |
| `tables/verification_gold_metrics.csv`, `inter_model_veracity_agreement.csv` | benchmark comun al verificării, numai unde există referință independentă |
| `claim_clusters.jsonl`, `narrative_items.jsonl`, `narrative_annotations.parquet` | clustere, narațiuni candidate, membership, domenii/publicații, stance și mapări |
| `narrative_budget_exclusions.json` | inputuri narative care nu încap în buget |
| `topic_metrics.csv`, `topic_sizes.csv`, `topic_source_comparison.csv`, `claim_topic_links.csv` | MiniLM vs E5 vs BGE, coherence și asocierea BERTopic–NARA |
| `tables/human_metrics.csv`, `human_agreement.csv`, `paired_prompt_bootstrap.csv` | după completarea și adjudecarea manuală |

În Results menționează **numărul efectiv** de articole, task-uri și apeluri, câte au rămas pending, câte au eșuat, câte au fost segmentate, proporția contextului acoperit și gold-ul uman efectiv. Cele 24.000 vs 3.353 din studiul vechi necesită auditul logurilor vechi; noul pipeline previne confuzia, nu explică retrospectiv cifrele. SemEval Task 10 și CLEF CheckThat! sunt adaptări metodologice; nu pretinde rezultate pe benchmark-ul lor oficial dacă nu l-ai rulat. Nu prezenta narațiunile candidate ca identificate factual până la validare umană. Răspunsurile LLM nu sunt verificatori independenți ai propriei corectitudini.

## 8. Licențe și limitări

Corpusul brut rămâne privat până la verificarea drepturilor. Pentru materialele de reproducere, publică metadate/URL-uri, identificatori de captură, cod, prompturi și adnotări derivate unde este permis; nu presupune că accesul Common Crawl permite redistribuirea textelor integrale. NARA folosește textul stocat, deduplicare exactă pe URL/text, nu detectare perfectă a sindicalizării. Clustering-ul și maparea pot genera false positives; narațiunile sunt candidați, nu dovezi de intenție. Exemplarele sintetice de prompting/canary trebuie revizuite înainte de studiu. Stage-wise controlled comparison folosește același pool de claims/clustere, nu constituie o ablație end-to-end completă pe fiecare model în parte. Planul real de 72h are prioritate pentru experimentul comun. Acoperirea semantică, rater agreement și validarea factuală nu sunt garantate automat.
