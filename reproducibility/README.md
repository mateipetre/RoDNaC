# RoDNaC — local paper assets

Pachet local pentru articolul `RoDNaC: A Large-Scale Corpus and LLM-Assisted Annotation Pipeline for Exploring Romanian Disinformation`. Nu relansează inferenţa LLM, colectarea Common Crawl, deduplicarea integrală sau BERTopic. Produce tabele/figuri din exporturile reale şi recalculează opţional metricile umane din JSONL. Pachetul este un workspace privat, nu un release public al corpusului.

## 1. Windows / VS Code

Dezarhivează `RoDNaC_Local_Paper.zip`, deschide folderul `RoDNaC_Local_Paper` în VS Code (File > Open Folder), apoi Terminal > New Terminal (PowerShell). Python 3.11 sau 3.12 recomandat.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\build_paper_assets.py
```

Dacă nu ai 3.12, verifică `py -0p` şi foloseşte `py -3.11`, sau `python -m venv .venv`. Nu este necesară activarea mediului, nici schimbarea execution policy. Selectează interpreterul `.venv\Scripts\python.exe` din VS Code. Nu sunt necesare CUDA/Ollama/SLURM. Instalarea bibliotecilor necesită acces la PyPI dacă nu sunt deja instalate.

## 2. Recalculare de la evaluările umane originale

Copiază în `private/` cele patru fişiere descrise în `private/README.txt`. Nu le modifica, nu le deschide/salva în Excel. Cheia provine din arhiva `paper_missing_artifacts.tar.gz`, iar inputul este exact setul JSONL distribuit evaluatorilor (nu varianta `(1)`).

```powershell
.\.venv\Scripts\python.exe scripts\recompute_human.py
.\.venv\Scripts\python.exe scripts\build_paper_assets.py --human private\human_recomputed
```

Primul script verifică fingerprint, ID-uri, perechile şi reface cele două scripturi anterioare; compară conținutul agregatelor cu snapshot-ul (ignorând diferenţele CRLF/LF între Windows şi Linux). `private/human_recomputed/external_sources_as_recorded.csv` conţine sursele consemnate de evaluatori; acestea nu sunt verificate automat. Nu include directorul privat într-un release. Pentru rulare separată:

```powershell
.\.venv\Scripts\python.exe scripts\rodnac_human_metrics.py private\E01.jsonl private\E02.jsonl --input private\input.jsonl --key private\key.jsonl --out private\human_recomputed
.\.venv\Scripts\python.exe scripts\rodnac_human_coverage.py private\E01.jsonl private\E02.jsonl --input private\input.jsonl --key private\key.jsonl --out private\human_recomputed
```

## 3. Ce se generează şi unde

- `output/RoDNaC_Paper_Tables.docx`: şase tabele Word native, nu imagini. Document-suport, 3 pagini; copiază individual tabelele, nu toate paginile.
- `output/tables/`: aceleaşi tabele în CSV şi TSV UTF-8 BOM. Pentru Word: copiază un tabel din DOCX. Alternativ copiază textul TSV, selectează-l şi Insert > Table > Convert Text to Table, Separate text at Tabs.
- `output/figures/`: două figuri monocrome PNG (400 dpi) şi SVG. Insert > Pictures > This Device, selectează SVG dacă Word îl suportă sau PNG; In Line with Text, lăţime maxim 16 cm, păstrează proporţiile, caption dedesubt (11 pt).
- `output/captions.txt`: caption-uri şi note de metodologie pentru verificare şi adaptare.
- `output/paper_numbers.json`: registru numeric cu numitori; nu copia câmpurile de narrative legacy în articolul actual.
- `output/supplement/`: distribuţii ale etichetelor, categorii editoriale, numere anuale, recalcul McNemar/Holm, distribuţii ale verdictelor individuale; şablon GOL `published_factcheck_alignment_TEMPLATE.csv`. Nu conţine fact-check-uri fabricate.
- `data/`: exporturi originale separate în `corpus`, `experiments`, `human_snapshot`. `SHA256SUMS.txt` permite verificarea fişierelor. `context_coverage.csv` conţine identificatori tehnici; fişierele de metadata pot include căi interne. Nu distribui automat data/ public.

## 4. Ce include articolul (maximum 12 pagini cu referinţe)

| Secţiune | Elemente | Buget orientativ |
|---|---|---:|
| Titlu, abstract, 1 Introduction | titlu, autori, abstract <=200 cuvinte; contribuţii concise | 1.25 |
| 2 Related Work | CoRoLa, resurse româneşti, claim annotation, CheckThat!, SemEval 2025 Task 10 | 1.0 |
| 3 The RoDNaC Corpus | Table 1, Figure 1 (opţională dacă lipsă spaţiu); raw/publications/canonical; 3 mediane | 1.5 |
| 4 The LLM-Assisted Annotation Pipeline | descriere compactă a schemei, sampling, 4 modele, 2 prompturi, validare; parametri în text | 1.5 |
| 5 Experimental Results | Table 2, Table 3, label distributions în text; numitori | 1.5 |
| 6 Human Evaluation and External Evidence | Tables 4–6, Figure 2, fact-check matches confirmate (opţional tabel separat) | 2.25 |
| 7 Discussion, Limitations and Resource Availability | bias, exact quote vs truth, acord, release | 0.75 |
| 8 Conclusions and Future Work; AI Use Statement | narrative analysis ca direcţie viitoare | 0.5 |
| References | doar referinţe citate | 1.75 |
| Total | | 12.0 |

Dacă depăşeşti: Figure 1 poate fi eliminată (Table 1 şi text suficiente); Table 6 poate fi condensată în proză; nu elimina Table 4 şi Table 2. Dacă elimini un tabel, renumerotează caption-urile. Table 3 este o analiză exploratorie, nu un benchmark de naraţiuni; păstreaz-o pentru a răspunde reviewerului privind trunchierea şi coerenţa. Figure 2 este recomandată pentru diferenţa dintre evaluatori. Nu folosi vechile figuri 3–6 sau vechiul Table 2. Nu înghesui textul sau reduce dimensiunile sub template. Verifică paginarea reală din Word şi PDF, 10 sau 12 pagini; numărul nu poate fi garantat înainte de editarea finală.

## 5. Limite de interpretare şi verificări

- Totalul capturilor brute este cel raportat în PDF-ul original, nu recalculat din fişierele brute. Publicaţiile şi textele canonice sunt verificate din audituri. Nu confunda raw captures, publications, canonical texts.
- Label counts sunt pe 208,494 adnotări valide înainte de deduplicare, nu pe 154,470 înregistrări auditate. În cazul etichetelor multi-valued, procentul din `label_distribution_totals.csv` este pondere în numărul de asocieri din dimensiunea respectivă, nu prevalenţă de documente.
- 17,808 sarcini echilibrate = 2,226 articole x 4 modele x 2 prompturi. Cele 10,901 rezultate structural valide se referă la toate sarcinile terminale, nu doar cohorta echilibrată. 57,149 apeluri de inferenţă includ segmente şi retry. Pe cohorta echilibrată, 10,861 rezultate valide (4,917 one-shot, 5,944 few-shot). Nu sunt 57,149 afirmaţii.
- BERTopic: 2,242 articole cu >=1 output valid; baseline BGE-M3 128 tokens, nu MiniLM. HDBSCAN, nu K=75. C_v şi C_NPMI măsurate; un singur seed, probleme de tokenizare a diacriticelor. Nu se reexecută topic modelling local din aceste CSV-uri.
- 200 instanţe / 25 articole, 117 valide + 83 invalide cu afirmaţii recuperabile; 4,347 afirmaţii per evaluator. Kappa ponderat pentru scoruri 0/1/2, nominal pentru statut şi verdict. N/A eliminat pereche-cu-pereche. Fără gold standard comun adjudecat; coverage şi Jaccard nu sunt F1 sau factual accuracy.
- Există 1,125 publicaţii de pe Factual.ro, Veridica.ro, Misreport.ro; prezenţa lor nu confirmă echivalenţa cu afirmaţiile evaluate. Completează şablonul numai după verificarea umană a unui fact-check autentic, cu URL, verdict original şi corespondenţă de afirmaţie. Dacă nu se identifică o corespondenţă, raportează asta transparent.
- Documentează criteriile reale de clasificare editorială şi planul de release/licenţiere, nu inventa o licenţă sau DOI. Separă licenţa articolului de drepturile textelor sursă.
- Verifică independent rezultatele şi respectă politica ConsILR privind AI; rescrierea stilistică nu schimbă tipul de asistenţă utilizată. Scripturile sunt ajutor reproductibil, nu înlocuiesc evaluarea ştiinţifică a autorilor.
