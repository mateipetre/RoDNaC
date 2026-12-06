# NARA v2.5 — multi-GPU / claims-first

Extensie izolată pentru instalarea NARA v2.4 existentă. Nu reinstalează modelele și nu modifică proiectele, bazele SQLite sau joburile anterioare. H100 exclusiv, 2/4/6/8 GPU per job; câte un step SLURM de 2 GPU, 16 CPU, 96 GB pentru fiecare worker. Limita QoS de două joburi este respectată conservator (lansatorul refuză dacă `squeue` indică deja două intrări, inclusiv pending).

## Metodologie

Aceleași 4 modele și 2 variante de prompting, seed, parametri de inferență, segmentare, validare, retry, block size, pilot și schemă NARA v2.4; sunt verificate digesturile modelelor din toate execuțiile precedente. Selecția folosește aceeași funcție corpus și ordonare stratificată ca v2.4; fiecare pool este rezervat integral înaintea oricărei inferențe. Excludere după ID, URL fără fragment și hash de text normalizat. Nu este deduplicare semantică. Pool-urile sunt obținute succesiv sub `flock`, inclusiv între joburi. Păstrați **un singur workspace** pentru toate execuțiile v2.5 și nu mai porniți extensii v2.4 concurente după inițializare; acestea nu consultă noul registru. Pool-urile rezervate nu sunt reutilizate automat nici la eșec.

Modul claims-first: țintă implicită 600 articole/worker (poate fi schimbată între 30 și 1200), buget nominal claims 20h, wall intern 23.5h, cu rezervă de raportare; pregătirea și pornirea consumă din bugetul comun al jobului. Se păstrează pilotul de 12 articole, condițiile balansate și stop-ul pe blocuri. Nu se calculează embeddings ale pool-ului la această etapă deoarece nu sunt folosite la selecția reference-free; clustering, narațiuni și BERTopic sunt **amânate**, nu declarate finalizate. Nu există verificare factuală automată. Exporturile early_human existente rămân compatibile cu interfața HTML; fiecare worker poate genera propriul export de 200 rezultate dacă îndeplinește condițiile. Nu distribuiți cheile cercetătorului. `compute_finished_partial` este normal pentru workers claims-first, dar consultați și calitatea/numărul efectiv de articole, avertismentele și batch_summary.

## Inițializare (FEP, o singură dată)

```bash
cd ~/rodnac/nara_v21
source .venv/bin/activate
unzip -o ~/rodnac/NARA_v2_5_multigpu.zip -d ~/rodnac/nara25_install
python ~/rodnac/nara25_install/nara25.py init \
 --root "$HOME/rodnac/nara_v21" \
 --prior "$HOME/rodnac/nara_v21" 315807 \
 --prior "$HOME/rodnac/nara_v24_parallel_315807" 315844 \
 --prior "$HOME/rodnac/nara_v24_extension_315807_315844" 316033 \
 --prior "$HOME/rodnac/nara_v24_extension_315807_315844_316033" 316177 \
 --workspace "$HOME/rodnac/nara_v25_multigpu"
```

Necesită pool.jsonl, article_order.jsonl, config_snapshot, taxonomy_snapshot și model_metadata din fiecare job anterior. Dacă un job nu le-a scris încă, așteptați să apară; dacă există discrepanțe, nu ocoliți verificarea. Inițializarea refuză destinația existentă.

```bash
WS="$HOME/rodnac/nara_v25_multigpu"
cd "$WS/base"
source .venv/bin/activate
python -m unittest discover -s tests -v
cd "$WS"
python -m unittest -v test_nara25
bash -n batch.sbatch
bash -n base/slurm/run_nara24.sbatch
```

## Lansare (doar după eliberarea slotului)

Verificați `squeue -u "$USER"` și `scontrol show node ...` înaintea fiecărei lansări. `--dry-run` afișează comanda fără submit. `--gpus auto` citește CfgTRES/AllocTRES și alege cel mai mare număr par nealocat, până la 8; dacă sunt sub 2, refuză. Alegeți cel mai mare număr par de GPU-uri efectiv disponibile (max 8); dacă sunt doar 2, solicitați 2. Nu sunt garantate pornirea imediată sau resursele nealocate.

```bash
WS="$HOME/rodnac/nara_v25_multigpu"
cd "$WS"
source base/.venv/bin/activate
export OLLAMA_MODELS="$HOME/rodnac/models/ollama"
python nara25.py submit --workspace "$WS" --node dgxh100-precis-wn02 --gpus auto --dry-run
python nara25.py submit --workspace "$WS" --node dgxh100-precis-wn02 --gpus auto
# La eliberarea celuilalt slot, după reverificarea resurselor:
python nara25.py submit --workspace "$WS" --node dgxh100-precis-wn03 --gpus auto
```

Nu solicitați 8 GPU într-un job dacă doriți pornire imediată și nu sunt disponibile toate. Stepurile primesc CUDA_VISIBLE_DEVICES de la SLURM; guardul real CUDA și verificarea Ollama din v2.4 sunt păstrate. Porturile locale sunt alese dinamic și diferit per worker; dacă se ocupă înainte de pornire, workerul eșuează fără a reutiliza serverul existent. Model manifests trebuie să fie disponibile și Ollama în PATH pe nod. Un worker eșuat nu întrerupe workerii deja porniți. Dacă pregătirea/registrul eșuează, nu se pornesc alți workeri. Pornirea rezervării fiecărui worker are limită de o oră de la startul jobului; workerii deja porniți continuă. Verificarea pe Grid este necesară; testele locale folosesc date și inferență simulate. `flock` trebuie să funcționeze între noduri pe filesystem-ul partajat, la fel ca lock-ul original v2.4; nu utilizați dacă administratorii confirmă că nu este suportat.

## Monitorizare / rezultate

```bash
cd ~/rodnac/nara_v25_multigpu
watch -n 15 'python nara25.py monitor --workspace .'
find batches -name step.log -o -name batch_summary.json
find batches -name evaluatori_200_all_attempts.jsonl
find batches -name researcher_key_200_all_attempts.jsonl
```

Fiecare worker: `batches/batch_.../worker_XX/run/` cu aceleași fișiere v2.4. `step.log` conține guard, servere și logul execuției. `batch_summary.json` conține status individual și aggregate. Nu ștergeți registry sau workspace. Dacă un worker eșuează, rezultatele existente sunt păstrate; nu există relansare automată a aceluiași pool. Nu se modifică joburile aflate deja în execuție.

## Consolidare după terminarea joburilor

```bash
cd ~/rodnac/nara_v25_multigpu
source base/.venv/bin/activate
python nara25.py collect --workspace . --dest "merged_$(date +%Y%m%d_%H%M%S)"
```

Consolidarea verifică digesturile și duplicarea taskurilor/articolelor; exclude execuțiile încă în coadă, nefinalizate sau cu avertismente de context (lista în summary.json). `closed_claim_tasks.jsonl` cu toate 8 rezultate terminale per articol (inclusiv invalid/failed); `all_terminal_claim_tasks.jsonl` include și rezultate terminale ale articolelor incomplete, pentru diagnostic; `claims.jsonl` conține afirmațiile structurale valide din articole închise, nu verdicturi factuale; `coverage.csv` distinge denominatorul all de closed. Aceasta este baza pentru etapa globală ulterioară de clustering/narațiuni/BERTopic și calculul metricilor umane; pachetul nu implementează încă această etapă globală. Nu combinați clusterele locale prin simpla concatenare.
