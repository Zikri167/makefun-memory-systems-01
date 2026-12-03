#!/usr/bin/env python3
# Memory retrieval SUT for the memeval PMB protocol (make.fun one-file form).
# Eligibility filter (PMB gold rule) + field-weighted BM25 + typo-tolerant
# fuzzy matching + supersession/relation expansion + evidence gate.
import json, math, os, re, sys

STOP = set("a an the is are was were be been being to of for from in on at and or as by with my me i we our you your it this that these those how what why when where which who should would can could do does did about any all so use using us its into has have had tell give please ok okay like just really know think thinking wondering while talk talked talking got get one ones there here then than too very if but not no yes will shall may might must am".split())
TRE = re.compile(r"[a-z0-9]+")


def stem(w):
    if len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 4 and w.endswith("ing"):
        w = w[:-3]
        if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "aeiou":
            w = w[:-1]
    elif len(w) > 4 and w.endswith("ed"):
        w = w[:-2]
        if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "aeiou":
            w = w[:-1]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    if len(w) > 4 and w.endswith("e"):
        w = w[:-1]
    return w


def toks(text):
    return [stem(t) for t in TRE.findall((text or "").lower()) if t not in STOP]


def lcs(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0] * (len(b) + 1)
        for j, cb in enumerate(b):
            cur[j + 1] = prev[j] + 1 if ca == cb else max(prev[j + 1], cur[j])
        prev = cur
    return prev[len(b)]


def fuzzy(q, t):
    # Typos by insertion/deletion/transposition only; substitutions rejected
    # (eror->error passes, mango->mongo and k9s->k8s do not).
    if q == t or min(len(q), len(t)) < 3:
        return q == t
    lim = 2 if max(len(q), len(t)) >= 8 else 1
    if abs(len(q) - len(t)) > lim:
        return False
    if len(q) + len(t) - 2 * lcs(q, t) <= lim:
        return True
    if len(q) == len(t):
        d = [i for i in range(len(q)) if q[i] != t[i]]
        return len(d) == 2 and d[1] == d[0] + 1 and q[d[0]] == t[d[1]] and q[d[1]] == t[d[0]]
    return False


def eligible(e, req):
    if e.get("owner") != req.get("user"):
        return False
    a = e.get("attributes") or {}
    if a.get("pinned") or a.get("superseded_by") or a.get("resolved_at"):
        return False
    if a.get("epistemic_status") in ("superseded", "archived"):
        return False
    if a.get("type") == "open_question":
        return False
    scope = a.get("scope") or []
    if "user:universal" in scope:
        return False
    qs = req.get("scope") or []
    return not (scope and qs and not (set(scope) & set(qs)))


def name_terms(e):
    a = e.get("attributes") or {}
    out = toks((a.get("canonical_name") or "").replace("_", " "))
    for al in a.get("aliases") or []:
        out += toks(al)
    return out


def phrases(e):
    a = e.get("attributes") or {}
    out = []
    for tx in [(a.get("canonical_name") or "").replace("_", " ")] + list(a.get("aliases") or []):
        t = toks(tx)
        if len(t) >= 2:
            out.append(tuple(t))
    return out


def entity(e):
    a = e.get("attributes") or {}
    out = set(toks((a.get("canonical_name") or "").replace("_", " ")))
    for al in a.get("aliases") or []:
        t = toks(al)
        if len(t) == 1:
            out.add(t[0])
    return out


SYN = {}
for _g in [("city", "live", "home", "reside", "located", "town", "moved", "move", "relocated"),
           ("name", "called"), ("job", "work", "occupation", "profession"),
           ("buy", "purchase"), ("price", "cost"), ("schedule", "calendar"),
           ("photo", "picture", "image"), ("kid", "child")]:
    for _w in _g:
        SYN.setdefault(stem(_w), set()).update(stem(x) for x in _g if x != _w)


def solve(case):
    events = case.get("events") or []
    req = case.get("request") or {}
    query = req.get("query") or ""
    top_k = int((req.get("budget") or {}).get("top_k") or 10)
    qtoks = toks(query)
    if not qtoks:
        return []
    by_id = {e.get("id"): e for e in events}
    docs = []
    for e in events:
        if eligible(e, req):
            a = e.get("attributes") or {}
            docs.append({"id": e.get("id"), "seq": e.get("sequence") or 0, "type": a.get("type"),
                         "name": name_terms(e), "content": toks(e.get("content") or ""),
                         "phrases": phrases(e), "entity": entity(e), "inherited": [],
                         "participants": a.get("participants") or []})
    if not docs:
        return []
    db = {d["id"]: d for d in docs}
    for e in events:  # active successor inherits replaced beliefs' names
        tgt = (e.get("attributes") or {}).get("superseded_by")
        seen = set()
        while tgt and tgt not in seen:
            seen.add(tgt)
            if tgt in db:
                db[tgt]["inherited"] += name_terms(e)
                db[tgt]["entity"] |= entity(e)
                break
            nx = by_id.get(tgt)
            tgt = (nx.get("attributes") or {}).get("superseded_by") if nx else None
    df = {}
    for d in docs:
        tf = {}
        for f, w in (("name", 2.4), ("content", 1.0), ("inherited", 1.5)):
            for t in d[f]:
                tf[t] = tf.get(t, 0.0) + w
        d["tf"] = tf
        d["dl"] = sum(tf.values()) or 1.0
        d["vocab"] = set(tf)
        for t in tf:
            df[t] = df.get(t, 0) + 1
    n = len(docs)
    avg = sum(d["dl"] for d in docs) / n or 1.0

    def idf(t):
        return math.log(1.0 + (n - df.get(t, 0) + 0.5) / (df.get(t, 0) + 0.5))

    qterms = list(dict.fromkeys(qtoks))
    qset = set(qterms)
    qjoined = " " + " ".join(qtoks) + " "
    vocab = set(df)
    by_len = {}
    for t in vocab:
        by_len.setdefault(len(t), []).append(t)
    tm = {}
    for q in qterms:
        if q in vocab:
            cands = [(q, 1.0)]
        else:
            cands = []
            span = 2 if len(q) >= 6 else 1
            for ln in range(len(q) - span, len(q) + span + 1):
                for t in by_len.get(ln, ()):
                    if fuzzy(q, t):
                        cands.append((t, 0.85))
        for s in SYN.get(q, ()):
            if s in vocab and all(t != s for t, _ in cands):
                cands.append((s, 0.55))
        tm[q] = cands
    for d in docs:
        score = 0.0
        matched = []
        for q in qterms:
            best = 0.0
            for t, f in tm[q]:
                tf = d["tf"].get(t, 0.0)
                if tf > 0:
                    v = idf(t) * (tf * 2.3 / (tf + 1.3 * (0.55 + 0.45 * d["dl"] / avg))) * f
                    best = max(best, v)
            if best > 0:
                score += best
                matched.append(q)
        ph = False
        for p in d["phrases"]:
            if " " + " ".join(p) + " " in qjoined:
                score += 1.6 * sum(idf(t) for t in p) / len(p) + 1.2
                ph = True
                for t in p:
                    if t in qset and t not in matched:
                        matched.append(t)
        d["score"], d["matched"], d["ph"] = score, matched, ph
    for d in docs:
        d["boost"] = 0.0
    for d in docs:
        if d["score"] <= 0:
            continue
        for pid in d["participants"]:
            if pid in db:
                db[pid]["boost"] += 0.45 * d["score"]
        if d["type"] == "relation":
            for pid in d["participants"]:
                if pid in db and db[pid]["score"] > 0:
                    d["boost"] += 0.30 * db[pid]["score"]
    hood = set()
    for d in docs:
        if d["score"] > 0:
            hood |= d["vocab"]
    hood -= qset
    for d in docs:
        near = sum(idf(t) for t in d["vocab"] & hood) if d["score"] <= 0 else 0.0
        d["final"] = d["score"] + d["boost"] + 0.04 * near
    ranked = sorted(docs, key=lambda d: (-d["final"], -d["score"], d["seq"], str(d["id"])))
    if " open question " in qjoined or " unresolv " in qjoined:
        return []
    best = max(docs, key=lambda d: (d["score"], -d["seq"]))
    ent = any(t in best["entity"] and df.get(t, 99) <= 4 for q in best["matched"] for t, _ in tm[q])
    rare = sum(1 for q in best["matched"] if any(df.get(t, 99) <= 3 for t, _ in tm[q]))
    strong = (ent or best["ph"] or len(best["matched"]) >= 3
              or (len(best["matched"]) >= 2 and rare >= 2)
              or (len(best["matched"]) >= 2 and rare >= 1 and best["score"] >= 5.0))
    if not strong and len(best["matched"]) == 1:
        q = best["matched"][0]
        present = [t for t in qterms if tm[t]]
        absent = [t for t in qterms if not tm[t]]
        domains = {stem(s.split(":", 1)[1]) for e in events for s in (e.get("attributes") or {}).get("scope") or [] if s.startswith("domain:")}
        asked = {stem(s.split(":", 1)[1]) for s in (req.get("scope") or []) if ":" in s}
        strong = (any(t == q for t, _ in tm[q]) and df.get(q, 99) <= 2 and len(qterms) <= 4
                  and len(absent) <= 1 and all(t in best["matched"] for t in present)
                  and not ((domains - asked) & qset))
    if best["score"] <= 0 or not strong:
        return []
    out = [d["id"] for d in ranked if d["final"] > 0][:top_k]
    for d in ranked:
        if len(out) >= top_k:
            break
        if d["id"] not in out:
            out.append(d["id"])
    return out[:top_k]


def main():
    if len(sys.argv) >= 3 and os.path.isfile(sys.argv[1]):
        in_path, out_path = sys.argv[1], sys.argv[2]
    else:
        names = [f for f in os.listdir("/input") if f.endswith(".in")]
        if not names:
            return
        name = sorted(names)[0]
        in_path = os.path.join("/input", name)
        os.makedirs("/output", exist_ok=True)
        out_path = os.path.join("/output", name[:-3] + ".out")
    with open(in_path, encoding="utf-8") as fh:
        case = json.load(fh)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(solve(case)))


if __name__ == "__main__":
    main()
