reader = csv.DictReader(f); rows = list(reader); fields = list(reader.fieldnames)
    fields += [x for x in EXTRA if x not in fields]
    articles = {a["id"]: a for line in (root / "source_articles.jsonl").read_text(encoding="utf-8").splitlines() if line.strip() for a in [json.loads(line)]}
    done = {}
    if out.exists():
        with out.open(encoding="utf-8-sig", newline="") as f:
            done = {r["id"]: r for r in csv.DictReader(f)}
    session = requests.Session(); host = args.host.rstrip("/")
    session.get(host + "/api/version", timeout=10).raise_for_status()
    order = list(rows); random.Random(args.seed).shuffle(order)
    def save():
        tmp = out.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(done.get(r["id"], r) for r in rows)
        tmp.replace(out)
    for i, row in enumerate(order[:args.limit], 1):
        rid = row["id"]; prev = done.get(rid, row)
        if prev.get("reviewed_by", "").strip() or prev.get("review_status") == "pending_human_review":
            done[rid] = prev; continue
        r = dict(row); r["extraction_model"] = args.model; r["reviewed_by"] = ""
        try:
            a = articles[rid]; text = a["text"]
            # Conservative byte budget; skip entire oversized articles rather than trim.
            if len((PROMPT + text).encode("utf-8")) > 24000:
                raise ValueError("article exceeds conservative context budget; review separately")
            resp = session.post(host + "/api/chat", json={"model": args.model, "stream": False, "format": SCHEMA,
                "messages": [{"role": "system", "content": PROMPT}, {"role": "user", "content": text}],
                "options": {"temperature": 0, "seed": args.seed, "num_ctx": 32768, "num_predict": 4096}}, timeout=300)
            resp.raise_for_status(); result = json.loads(resp.json()["message"]["content"])
            r.update(candidate(a, result)); r["extraction_error"] = ""
        except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError) as e:
            r["review_status"] = "extraction_failed"; r["extraction_error"] = str(e)
        done[rid] = r; save()
        print(f"[{i}/{min(args.limit,len(order))}] {rid}: {r['review_status']} {r.get('verdict','')} {r.get('extraction_error','')}", flush=True)
    save()
    ready = sum(all(r.get(k, "").strip() for k in ("claim_ro", "verdict", "evidence_text", "evidence_url")) for r in done.values())
    print(f"Structurally complete candidates (NOT validated): {ready}; output: {out}")

if __name__ == "__main__":
    main()
