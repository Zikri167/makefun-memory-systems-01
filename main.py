#!/usr/bin/env python3
"""Memory retrieval SUT for the memeval PMB protocol (make.fun one-file form).

Reads one case JSON from /input/<id>.in and writes a ranked JSON array of
evidence ids (best first, at most top_k) to /output/<id>.out, or [] when no
eligible belief supports the query.

Method: hard eligibility filter following the PMB relevantBeliefs gold rule
(owner, supersession, resolved, open-question, pinned, universal scope and
domain-scope overlap), then field-weighted BM25 over content, canonical name
and aliases with light stemming, typo-tolerant fuzzy matching that accepts
insertions, deletions and transpositions but not substitutions, alias phrase
bonuses, supersession-chain name inheritance, relation-graph score
propagation, and an evidence gate that returns [] for unsupported queries.
Deterministic, standard library only, no network.
"""
import json
import math
import os
import re
import sys

STOP = set(
    "a an the is are was were be been being to of for from in on at and or as by with "
    "my me i we our you your it this that these those how what why when where which who "
    "should would can could do does did about any all so use using us its into has have "
    "had tell give please ok okay so like just really know think thinking wondering "
    "been while talk talked talking been got get one ones there here then than too very "
    "if but not no yes will shall may might must am an".split()
)
TOKEN_RE = re.compile(r"[a-z0-9]+")


def raw_tokens(text):
    return TOKEN_RE.findall((text or "").lower())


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


def tokens(text):
    return [stem(t) for t in raw_tokens(text) if t not in STOP]


def lcs_len(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0] * (len(b) + 1)
        for j, cb in enumerate(b):
            cur[j + 1] = prev[j] + 1 if ca == cb else max(prev[j + 1], cur[j])
        prev = cur
    return prev[len(b)]


def fuzzy_ok(q, t):
    """Typo match: insertions/deletions/transpositions only, no substitutions.

    Accepts eror->error, typsecript->typescript, Reedis->redis, mongod->mongo;
    rejects mango->mongo and k9s->k8s (single substitutions).
    """
    if q == t or min(len(q), len(t)) < 3:
        return q == t
    limit = 2 if max(len(q), len(t)) >= 8 else 1
    if abs(len(q) - len(t)) > limit:
        return False
    dist = len(q) + len(t) - 2 * lcs_len(q, t)
    if dist <= limit:
        return True
    # adjacent transposition counts as one typo even when LCS distance is 2
    if dist == 2 and len(q) == len(t):
        diffs = [i for i in range(len(q)) if q[i] != t[i]]
        if len(diffs) == 2 and diffs[1] == diffs[0] + 1 and q[diffs[0]] == t[diffs[1]] and q[diffs[1]] == t[diffs[0]]:
            return True
    return False


def eligible(event, request):
    if event.get("owner") != request.get("user"):
        return False
    attrs = event.get("attributes") or {}
    if attrs.get("pinned"):
        return False
    if attrs.get("superseded_by"):
        return False
    if attrs.get("epistemic_status") in ("superseded", "archived"):
        return False
    if attrs.get("resolved_at"):
        return False
    if attrs.get("type") == "open_question":
        return False
    scope = attrs.get("scope") or []
    if "user:universal" in scope:
        return False
    qscope = request.get("scope") or []
    if scope and qscope and not (set(scope) & set(qscope)):
        return False
    return True


def name_terms(event):
    attrs = event.get("attributes") or {}
    terms = []
    canonical = attrs.get("canonical_name") or ""
    terms.extend(tokens(canonical.replace("_", " ")))
    for alias in attrs.get("aliases") or []:
        terms.extend(tokens(alias))
    return terms


def phrases_of(event):
    attrs = event.get("attributes") or {}
    out = []
    canonical = (attrs.get("canonical_name") or "").replace("_", " ")
    for text in [canonical] + list(attrs.get("aliases") or []):
        toks = tokens(text)
        if len(toks) >= 2:
            out.append(tuple(toks))
    return out


def entity_tokens(event):
    """Tokens that name the belief itself: canonical-name words and
    single-token aliases. A query matching one of these names the topic."""
    attrs = event.get("attributes") or {}
    out = set(tokens((attrs.get("canonical_name") or "").replace("_", " ")))
    for alias in attrs.get("aliases") or []:
        toks = tokens(alias)
        if len(toks) == 1:
            out.add(toks[0])
    return out


# Small generic synonym groups for paraphrased queries (stemmed forms).
SYNONYMS = {}
for _group in [
    ("city", "live", "home", "reside", "located", "town", "moved", "move", "relocated"),
    ("name", "called"),
    ("job", "work", "occupation", "profession"),
    ("buy", "purchase"),
    ("price", "cost"),
    ("schedule", "calendar"),
    ("photo", "picture", "image"),
    ("kid", "child"),
]:
    for _w in _group:
        SYNONYMS.setdefault(stem(_w), set()).update(stem(x) for x in _group if x != _w)


def solve(case):
    events = case.get("events") or []
    request = case.get("request") or {}
    query = request.get("query") or ""
    top_k = int((request.get("budget") or {}).get("top_k") or 10)
    qtoks = tokens(query)
    if not qtoks:
        return []
    by_id = {e.get("id"): e for e in events}
    docs = []
    for e in events:
        if not eligible(e, request):
            continue
        docs.append(
            {
                "id": e.get("id"),
                "seq": e.get("sequence") or 0,
                "type": (e.get("attributes") or {}).get("type"),
                "name": name_terms(e),
                "content": tokens(e.get("content") or ""),
                "phrases": phrases_of(e),
                "entity": entity_tokens(e),
                "inherited": [],
                "participants": (e.get("attributes") or {}).get("participants") or [],
            }
        )
    if not docs:
        return []
    doc_by_id = {d["id"]: d for d in docs}
    # Supersession chains: an active successor inherits the names of every
    # belief it replaced, so a query naming the old tool finds the successor.
    for e in events:
        target = (e.get("attributes") or {}).get("superseded_by")
        seen = set()
        while target and target not in seen:
            seen.add(target)
            if target in doc_by_id:
                doc_by_id[target]["inherited"].extend(name_terms(e))
                doc_by_id[target]["entity"] |= entity_tokens(e)
                break
            nxt = by_id.get(target)
            target = (nxt.get("attributes") or {}).get("superseded_by") if nxt else None
    # Field-weighted term frequencies and document frequencies.
    field_w = {"name": 2.4, "content": 1.0, "inherited": 1.5}
    df = {}
    for d in docs:
        tf = {}
        for field, w in field_w.items():
            for t in d[field]:
                tf[t] = tf.get(t, 0.0) + w
        d["tf"] = tf
        d["dl"] = sum(tf.values()) or 1.0
        d["vocab"] = set(tf)
        for t in tf:
            df[t] = df.get(t, 0) + 1
    n = len(docs)
    avgdl = sum(d["dl"] for d in docs) / n or 1.0

    def idf(t):
        return math.log(1.0 + (n - df.get(t, 0) + 0.5) / (df.get(t, 0) + 0.5))

    max_idf = idf("__absent__")
    qterms = []
    seen_q = set()
    for t in qtoks:
        if t not in seen_q:
            seen_q.add(t)
            qterms.append(t)
    qset = set(qterms)
    qjoined = " " + " ".join(qtoks) + " "
    vocab_all = set(df)
    # Resolve each query term to matched vocabulary terms (exact or fuzzy).
    by_len = {}
    for t in vocab_all:
        by_len.setdefault(len(t), []).append(t)
    term_matches = {}
    for q in qterms:
        if q in vocab_all:
            cands = [(q, 1.0)]
        else:
            cands = []
            span = 2 if len(q) >= 6 else 1
            for ln in range(len(q) - span, len(q) + span + 1):
                for t in by_len.get(ln, ()):
                    if fuzzy_ok(q, t):
                        cands.append((t, 0.85))
        for syn in SYNONYMS.get(q, ()):
            if syn in vocab_all and all(t != syn for t, _f in cands):
                cands.append((syn, 0.55))
        term_matches[q] = cands
    k1, b = 1.3, 0.45
    for d in docs:
        score = 0.0
        matched = []
        name_hit = False
        for q in qterms:
            best = 0.0
            for t, factor in term_matches[q]:
                tf = d["tf"].get(t, 0.0)
                if tf > 0:
                    sat = tf * (k1 + 1.0) / (tf + k1 * (1.0 - b + b * d["dl"] / avgdl))
                    val = idf(t) * sat * factor
                    if val > best:
                        best = val
                    if t in d["name"] or t in d["inherited"]:
                        name_hit = True
            if best > 0:
                score += best
                matched.append(q)
        phrase_hit = False
        for ph in d["phrases"]:
            if " " + " ".join(ph) + " " in qjoined:
                score += 1.6 * sum(idf(t) for t in ph) / len(ph) + 1.2
                phrase_hit = True
                for t in ph:
                    if t in qset and t not in matched:
                        matched.append(t)
        d["score"] = score
        d["matched"] = matched
        d["name_hit"] = name_hit
        d["phrase_hit"] = phrase_hit
    # Relation-graph propagation: participants of a matched relation belief
    # (and the relation belief of a matched participant) gain support.
    for d in docs:
        d["boost"] = 0.0
    for d in docs:
        if d["score"] <= 0:
            continue
        for pid in d["participants"]:
            if pid in doc_by_id:
                doc_by_id[pid]["boost"] += 0.45 * d["score"]
        if d["type"] == "relation":
            for pid in d["participants"]:
                if pid in doc_by_id and doc_by_id[pid]["score"] > 0:
                    d["boost"] += 0.30 * doc_by_id[pid]["score"]
    # Neighborhood support for ordering: beliefs sharing vocabulary with a
    # matched belief (relation partners, co-mentioned entities) rank above
    # unrelated fillers, without affecting the evidence gate.
    hood = set()
    for d in docs:
        if d["score"] > 0:
            hood |= d["vocab"]
    hood -= qset
    for d in docs:
        near = sum(idf(t) for t in d["vocab"] & hood) if d["score"] <= 0 else 0.0
        d["final"] = d["score"] + d["boost"] + 0.04 * near
    ranked = sorted(docs, key=lambda d: (-d["final"], -d["score"], d["seq"], str(d["id"])))
    # Evidence gate, judged on the strongest base-scoring belief: a query is
    # supported when it names the belief (rare entity/alias token), matches
    # an alias phrase, or matches several rare terms. A lone generic content
    # word (a verb or common noun shared by chance) is not evidence.
    qnorm = " " + " ".join(qtoks) + " "
    if " open question " in qnorm or " unresolv " in qnorm:
        return []
    best = max(docs, key=lambda d: (d["score"], -d["seq"]))
    entity_hit = any(
        t in best["entity"] and df.get(t, 99) <= 4
        for q in best["matched"]
        for t, _f in term_matches[q]
    )
    rare_terms = sum(
        1
        for q in best["matched"]
        if any(df.get(t, 99) <= 3 for t, _f in term_matches[q])
    )
    strong = (
        entity_hit
        or best["phrase_hit"]
        or len(best["matched"]) >= 3
        or (len(best["matched"]) >= 2 and rare_terms >= 2)
        or (len(best["matched"]) >= 2 and rare_terms >= 1 and best["score"] >= 5.0)
    )
    if not strong and len(best["matched"]) == 1:
        # Single-term fallback: one exact rare content match can be evidence
        # when the query is short, every corpus-present term matched, at most
        # one query term is absent from the corpus, and the query does not
        # name a different domain than the one it is asked in.
        q = best["matched"][0]
        exact = any(t == q for t, _f in term_matches[q])
        present = [t for t in qterms if term_matches[t]]
        absent = [t for t in qterms if not term_matches[t]]
        domains = set()
        for e in events:
            for s in (e.get("attributes") or {}).get("scope") or []:
                if s.startswith("domain:"):
                    domains.add(stem(s.split(":", 1)[1]))
        asked = {stem(s.split(":", 1)[1]) for s in (request.get("scope") or []) if ":" in s}
        domain_mismatch = bool((domains - asked) & qset)
        strong = (
            exact
            and df.get(q, 99) <= 2
            and len(qterms) <= 4
            and len(absent) <= 1
            and all(t in best["matched"] for t in present)
            and not domain_mismatch
        )
    if best["score"] <= 0 or not strong:
        return []
    out = [d["id"] for d in ranked if d["final"] > 0][:top_k]
    if len(out) < top_k:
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
        in_dir = "/input"
        out_dir = "/output"
        names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
        if not names:
            return
        name = sorted(names)[0]
        in_path = os.path.join(in_dir, name)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, name[: -len(".in")] + ".out")
    with open(in_path, "r", encoding="utf-8") as fh:
        case = json.load(fh)
    answer = solve(case)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(answer))


if __name__ == "__main__":
    main()
