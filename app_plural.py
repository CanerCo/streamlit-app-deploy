#!/usr/bin/env python3
"""
EXMARaLDA Search UI (Streamlit)
- File-level results (best doc per file)
- Sentence-complete overview snippets (merged), all occurrences
- Frequency count per file
- Dynamic UD columns (ud:<key>)
- Reference file name (from <meta-information> only; e.g., .wav path/URL)
- Detailed snippets show event-level context bundles; each line has its timeline.
- NEW: Optional plural/inflection matching (toggle). When ON, single-word terms also match common German plural/inflection suffixes.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import heapq
from typing import Dict, Iterable, List, Tuple, Set
import re
import sqlite3
from functools import lru_cache
import streamlit as st

# ---------- Tokenizer ----------
TOK_RE = re.compile(r"\w+", re.UNICODE)
def tokenize(s: str) -> List[str]:
    return TOK_RE.findall((s or "").lower())

def iter_ngrams(tokens: List[str], nmax: int) -> Iterable[str]:
    L = len(tokens)
    for n in range(1, nmax + 1):
        if L < n: break
        for i in range(0, L - n + 1):
            yield " ".join(tokens[i : i + n])

# ---------- Backends ----------
class JsonIndex:
    def __init__(self, root: Path):
        self.root = root
        with gzip.open(root / "postings.json.gz", "rt", encoding="utf-8") as f:
            self.postings: Dict[str, Dict[int, float]] = json.load(f)
        with gzip.open(root / "doclen.json.gz", "rt", encoding="utf-8") as f:
            self.doclen: Dict[int, int] = {int(k): int(v) for k, v in json.load(f).items()}
        meta = json.loads((root / "idf.json").read_text(encoding="utf-8"))
        self.N = int(meta["N"]); self.avgdl = float(meta["avgdl"])
        self.idf: Dict[str, float] = {k: float(v) for k, v in meta["idf"].items()}
        self.docstore: Dict[int, dict] = {}
        with gzip.open(root / "docstore.jsonl.gz", "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    self.docstore[int(rec["doc_id"])] = rec
        self._file_text_cache: Dict[str, str] = {}

    def get_postings(self, term: str) -> Dict[int, float]:
        return self.postings.get(term) or {}

    def get_doc(self, doc_id: int) -> dict:
        return self.docstore.get(doc_id, {})

    def doc_length(self, doc_id: int) -> int:
        return self.doclen.get(doc_id, 0)

    def file_text(self, file_name: str) -> str:
        v = self._file_text_cache.get(file_name)
        if v is not None: return v
        joined = "\n".join(rec.get("text","") for rec in self.docstore.values() if rec.get("file")==file_name)
        self._file_text_cache[file_name] = joined
        return joined

    def docs_for_file(self, file_name: str) -> List[dict]:
        # stable order by start_time then doc_id
        def keyf(r):
            st = r.get("start_time")
            return (float(st) if st is not None else float("inf"), r.get("doc_id", 0))
        return [rec for rec in sorted(self.docstore.values(), key=keyf) if rec.get("file") == file_name]

class SqliteIndex:
    def __init__(self, db_path: Path):
        self.con = sqlite3.connect(str(db_path), check_same_thread=False)
        self.con.row_factory = sqlite3.Row
        kv = dict(self.con.execute("SELECT key, val FROM meta").fetchall())
        self.N = int(kv.get("N","0")); self.avgdl = float(kv.get("avgdl","0"))
        self.idf: Dict[str, float] = {}
        if "idf_json" in kv:
            self.idf = {k: float(v) for k, v in json.loads(kv["idf_json"]).items()}

    def get_postings(self, term: str) -> Dict[int, float]:
        rows = self.con.execute("SELECT doc_id, tf FROM postings WHERE term = ?", (term,)).fetchall()
        return {int(r["doc_id"]): float(r["tf"]) for r in rows}

    def get_doc(self, doc_id: int) -> dict:
        row = self.con.execute(
            "SELECT doc_id, file, speaker, tier_id, tier_category, schlagworte, udmeta_json, reference, start_id, start_time, end_id, end_time, text "
            "FROM documents WHERE doc_id = ?",
            (doc_id,),
        ).fetchone()
        if not row: return {}
        udmeta_kv = {}
        try:
            if row["udmeta_json"]:
                udmeta_kv = json.loads(row["udmeta_json"])
        except Exception:
            udmeta_kv = {}
        return {
            "doc_id": int(row["doc_id"]),
            "file": row["file"],
            "speaker": row["speaker"],
            "tier_id": row["tier_id"],
            "tier_category": row["tier_category"],
            "keywords": row["schlagworte"],
            "udmeta_kv": udmeta_kv,
            "reference": row["reference"],
            "start_id": row["start_id"],
            "start_time": row["start_time"],
            "end_id": row["end_id"],
            "end_time": row["end_time"],
            "text": row["text"],
        }

    def doc_length(self, doc_id: int) -> int:
        row = self.con.execute("SELECT length FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        return int(row["length"]) if row else 0

    @lru_cache(maxsize=2048)
    def file_text(self, file_name: str) -> str:
        rows = self.con.execute("SELECT text FROM documents WHERE file = ? ORDER BY start_time ASC, doc_id ASC", (file_name,)).fetchall()
        return "\n".join(r["text"] for r in rows)

    def docs_for_file(self, file_name: str) -> List[dict]:
        rows = self.con.execute(
            "SELECT doc_id, file, speaker, tier_id, tier_category, schlagworte, udmeta_json, reference, start_id, start_time, end_id, end_time, text "
            "FROM documents WHERE file = ? ORDER BY start_time ASC, doc_id ASC",
            (file_name,),
        ).fetchall()
        out = []
        for r in rows:
            ud = {}
            try:
                if r["udmeta_json"]:
                    ud = json.loads(r["udmeta_json"])
            except Exception:
                ud = {}
            out.append({
                "doc_id": int(r["doc_id"]),
                "file": r["file"],
                "speaker": r["speaker"],
                "tier_id": r["tier_id"],
                "tier_category": r["tier_category"],
                "keywords": r["schlagworte"],
                "udmeta_kv": ud,
                "reference": r["reference"],
                "start_id": r["start_id"],
                "start_time": r["start_time"],
                "end_id": r["end_id"],
                "end_time": r["end_time"],
                "text": r["text"],
            })
        return out

# ---------- Scoring & snippets ----------
def bm25_score(doc_id: int, q_terms: List[str], get_postings, get_idf, get_doclen, N: int, avgdl: float,
               k1: float=1.2, b: float=0.75) -> float:
    dl = get_doclen(doc_id) or 1
    norm = k1 * (1.0 - b + b * (dl / (avgdl or 1.0)))
    score = 0.0
    for t in q_terms:
        p = get_postings(t); tf = p.get(doc_id)
        if not tf: continue
        idf = get_idf(t)
        score += idf * ((k1 + 1.0) * tf) / (tf + norm)
    return score

def _build_plural_regex_piece(token: str) -> str:
    base = re.escape(token)
    if token.endswith("in"):
        suf = r"(?:nen|en|e|n|s|er)?"
    else:
        suf = r"(?:e|en|er|ern|es|n|s|ens)?"
    return f"{base}{suf}"

def make_highlighter(tokens: List[str], plural_mode: bool) -> re.Pattern:
    base_terms = [t for t in tokens if t]
    if not base_terms:
        return re.compile(r"(?!x)x")
    if not plural_mode:
        pat = r"(\b(?:%s)\b)" % "|".join(sorted({re.escape(t) for t in base_terms}, key=len, reverse=True))
        return re.compile(pat, re.IGNORECASE | re.UNICODE)
    else:
        pieces = [_build_plural_regex_piece(t) for t in set(base_terms)]
        pat = r"(\b(?:%s)\b)" % "|".join(sorted(set(pieces), key=len, reverse=True))
        return re.compile(pat, re.IGNORECASE | re.UNICODE)

def find_spans(text: str, pattern: re.Pattern) -> List[Tuple[int,int]]:
    return [m.span() for m in pattern.finditer(text or "")]

SENT_END_CHARS = ".!?…\n"

def _prev_boundary(text: str, idx: int) -> int:
    best = -1
    for ch in SENT_END_CHARS:
        pos = text.rfind(ch, 0, idx)
        if pos > best:
            best = pos
    return best

def _next_boundary(text: str, idx: int) -> int:
    best = len(text) - 1
    found = False
    for ch in SENT_END_CHARS:
        pos = text.find(ch, idx)
        if pos != -1:
            best = min(best, pos)
            found = True
    return best if found else (len(text) - 1)

def _window_for_match(text: str, start: int, end: int, extra_sentences: int = 0) -> Tuple[int,int]:
    a = _prev_boundary(text, start)
    b = _next_boundary(text, end)
    a = 0 if a == -1 else a + 1
    b = min(len(text), b + 1)
    for _ in range(extra_sentences):
        pa = _prev_boundary(text, a)
        if pa != -1:
            a = pa + 1
        nb = _next_boundary(text, b)
        if nb < len(text) - 1:
            b = min(len(text), nb + 1)
    while a > 0 and not text[a].isspace():
        a -= 1
    while b < len(text) and not text[b - 1].isspace():
        b += 1
        if b >= len(text):
            b = len(text)
            break
    return (max(0, a), min(len(text), b))

def _merge_ranges(ranges: List[Tuple[int,int]]) -> List[Tuple[int,int]]:
    if not ranges: return []
    ranges.sort()
    merged = [ranges[0]]
    for a,b in ranges[1:]:
        la, lb = merged[-1]
        if a <= lb + 1:
            merged[-1] = (la, max(lb, b))
        else:
            merged.append((a,b))
    return merged

def make_all_snippets_sentence_complete(text: str, hilite: re.Pattern, extra_sentences: int = 0) -> List[str]:
    if not text:
        return []
    spans = find_spans(text, hilite)
    if not spans:
        return []
    windows = [_window_for_match(text, s, e, extra_sentences=extra_sentences) for (s,e) in spans]
    merged = _merge_ranges(windows)
    out = []
    for a,b in merged:
        frag = text[a:b]
        frag = hilite.sub(r"**\1**", frag)
        prefix = "… " if a > 0 else ""
        suffix = " …" if b < len(text) else ""
        out.append(prefix + frag + suffix)
    return out

def count_occurrences(text: str, pattern: re.Pattern) -> int:
    return len(find_spans(text, pattern))

def _sec_to_hhmmss(val) -> str:
    '''
    Convert seconds (float/str) to HH:MM:SS
    '''
    secs = int(round(float(val)))
    h = secs // 3600
    m = (secs % 3600) // 60
    s = secs % 60
    
    return f"{h:02d}:{m:02d}:{s:02d}"

# ---- NEW VERSION TIMES IN HH:MM:SS ----
def _fmt_time(val) -> str:
    """
    Format time values as HH:MM:SS (or empty if no value)
    """
    if val is None or val == "":
        return ""
    try:
        return _sec_to_hhmmss(val)
    except Exception:
        return str(val)


## ---- OLD VERSIN TIMES IN SECONDS ----
#def _fmt_time(val) -> str:
#    """Format time value (float-like) neatly without trailing zeros.
#    Why: show compact timeline times; Returns: string or empty.
#    """
#    if val is None or val == "":
#        return ""  # no value -> empty string
#    try:
#        return f"{float(val):.9f}".rstrip("0").rstrip(".")  # format and trim
#    except Exception:
#        return str(val)  # fallback to raw string

def _fmt_timeline_range(start_id: str, end_id: str, start_time, end_time) -> str:
    sid = start_id or "?"
    eid = end_id or ""
    id_part = f"{sid}–{eid}" if eid and eid != sid else sid

    st = _fmt_time(start_time)
    et = _fmt_time(end_time)
    if st or et:
        if et and et != st:
            time_part = f"{st}–{et}" if st else et
        else:
            time_part = st or et
        return f" (id: {id_part}, time: {time_part})"
    else:
        return f" (id: {id_part})"

# ---------- Query expansion for plural mode ----------
GERMAN_PLURAL_SUFFIXES = ("e","en","er","ern","es","n","s","ens")
def expand_variants(token: str) -> Set[str]:
    forms: Set[str] = {token}
    for suf in GERMAN_PLURAL_SUFFIXES:
        forms.add(token + suf)
    if token.endswith("in"):
        forms.add(token + "nen")
    return forms

# ---------- Args & setup ----------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--index", required=True, help="Index dir (JSON) or .db (SQLite)")
    ap.add_argument("--ngrams", type=int, default=3)
    ap.add_argument("--topk", type=int, default=50)
    ap.add_argument("--extra-sentences", type=int, default=0, help="Include this many extra sentences on each side of a match in overview snippets.")
    return ap.parse_args()

st.set_page_config(page_title="EXMARaLDA Search", layout="wide")

@st.cache_resource(show_spinner=False)
def load_index(index_path: str):
    p = Path(index_path)
    if p.is_file() and p.suffix.lower()==".db":
        idx = SqliteIndex(p); backend="sqlite"
        return {
            "backend": backend,
            "postings_fn": idx.get_postings,
            "idf_fn": idx.get_idf,
            "doclen_fn": idx.doc_length,
            "get_doc": idx.get_doc,
            "get_file_text": idx.file_text,
            "get_docs_for_file": idx.docs_for_file,
            "N": idx.N, "avgdl": idx.avgdl,
        }
    else:
        idx = JsonIndex(p); backend="json"
        return {
            "backend": backend,
            "postings_fn": idx.get_postings,
            "idf_fn": lambda t: idx.idf.get(t, 0.0),
            "doclen_fn": idx.doc_length,
            "get_doc": idx.get_doc,
            "get_file_text": idx.file_text,
            "get_docs_for_file": idx.docs_for_file,
            "N": idx.N, "avgdl": idx.avgdl,
        }

def _build_context_bundles(events: List[dict], hilite: re.Pattern, extra: int) -> List[str]:
    """Return formatted bundles. Each bundle is a block of lines:
    - prev context events (up to `extra`), highlighted if match exists
    - the hit event(s) (where regex matches)
    - next context events (up to `extra`)
    Each **line** gets its own (id/time) suffix.
    """
    bundles = []
    windows_seen = set()
    hit_idxs = [i for i, ev in enumerate(events) if hilite.search(ev.get("text", "") or "")]
    for i in hit_idxs:
        start = max(0, i - extra)
        end   = min(len(events) - 1, i + extra)
        win_key = (start, end)
        if win_key in windows_seen:
            continue
        windows_seen.add(win_key)

        lines = []
        for j in range(start, end + 1):
            ev = events[j]
            txt = (ev.get("text", "") or "").strip()
            if not txt:
                continue
            txt = hilite.sub(r"**\1**", txt)
            sid = ev.get("start_id") or ev.get("start") or "?"
            eid = ev.get("end_id") or ev.get("end") or ""
            stime = ev.get("start_time")
            etime = ev.get("end_time")
            suffix = _fmt_timeline_range(sid, eid, stime, etime)
            lines.append(f"- {txt}{suffix}")
        if lines:
            bundles.append("\n".join(lines))
    return bundles

def run_ui():
    args = parse_args()
    idx = load_index(args.index)

    st.title("EXMARaLDA Search")


    with st.sidebar:
        st.subheader("Options")
        ngrams = st.slider("Max n-gram size", 1, 5, args.ngrams, help="Number of words to search together.")
        topk = st.slider("Top K files", 5, 200, args.topk, help="How many top results to show (Top 10, Top 20 Top 100 etc.)")
        extra = st.slider("Extra context (event lines)", 0, 10, 0, help="Context provider; how much surrounding context (sentences, phrases) to include")
        plural_mode = st.checkbox("Include plural/inflected forms", value=False, help="When ON, single-word terms will match common plural/inflected variants (heuristic)." )

    q = st.text_input("Query", placeholder="e.g., arbeit kugel feldarbeit").strip()
    if not q: st.stop()

    q_tokens = tokenize(q)
    # For highlighter, use (possibly expanded) 1-gram tokens
    hilite = make_highlighter(q_tokens, plural_mode=plural_mode)

    # For retrieval/scoring, combine original n-grams + (optional) expanded 1-gram variants
    q_terms = list(iter_ngrams(q_tokens, min(ngrams, max(1, len(q_tokens)))))
    if plural_mode:
        expanded: Set[str] = set()
        for t in q_tokens:
            expanded.update(expand_variants(t))
        # add expanded 1-grams alongside existing terms
        q_terms = list(set(q_terms) | expanded)

    postings_fn = idx["postings_fn"]; idf_fn = idx["idf_fn"]
    doclen_fn  = idx["doclen_fn"];  get_doc = idx["get_doc"]
    get_file_text = idx["get_file_text"]
    get_docs_for_file = idx["get_docs_for_file"]
    N = idx["N"]; avgdl = idx["avgdl"]

    if not q_terms:
        st.warning("Empty query."); st.stop()

    candidates: set[int] = set()
    for t in q_terms:
        p = postings_fn(t)
        if p: candidates.update(p.keys())
    if not candidates:
        st.warning("No matches."); st.stop()

    best_per_file: Dict[str, Tuple[float,int]] = {}
    for did in candidates:
        sc = bm25_score(did, q_terms, postings_fn, idf_fn, doclen_fn, N, avgdl)
        doc = get_doc(int(did))
        fn = doc.get("file")
        if not fn: continue
        prev = best_per_file.get(fn)
        if (prev is None) or (sc > prev[0]):
            best_per_file[fn] = (sc, did)

    if not best_per_file:
        st.warning("No files to show."); st.stop()

    top_files = heapq.nlargest(topk, best_per_file.items(), key=lambda kv: kv[1][0])

    rows = []
    all_ud_keys: set[str] = set()

    for file_name, (score, did) in top_files:
        doc = get_doc(int(did))
        full_text = get_file_text(file_name)

        frequency = count_occurrences(full_text, hilite)

        snippets = make_all_snippets_sentence_complete(full_text, hilite, extra_sentences=0)
        snippet_field = "\n\n".join([f"{i+1}. {s}" for i, s in enumerate(snippets)]) if snippets else ""

        kw = doc.get("keywords") or ""
        keywords_display = hilite.sub(r"**\1**", kw) if (kw and hilite.search(kw)) else kw

        ref_url = doc.get("reference") or ""

        row = {
            "doc_id":   did,
            "score":    round(score, 4),
            "file":     file_name,
            "speaker":  doc.get("speaker"),
            "keywords": keywords_display,
            "snippet":  snippet_field,
            "frequency": frequency,
            "reference-file-name": ref_url,
        }

        ud = doc.get("udmeta_kv") or {}
        for k, v in ud.items():
            col_name = f"{k}".capitalize()
            row[col_name] = v
            all_ud_keys.add(col_name)

        rows.append(row)

    st.caption(f"Showing {len(rows)} file(s).")
    st.dataframe(rows, use_container_width=True)

    st.markdown("""
---
### Detailed snippets
Event-level context bundles. Each line has its own timeline.
""")
    for row in rows:
        file_name = row["file"]
        events = get_docs_for_file(file_name)  # already sorted by start_time
        bundles = _build_context_bundles(events, hilite, extra)
        if not bundles:
            continue
        with st.expander(f"{file_name} — {len(bundles)} bundle(s), {row['frequency']} total hit(s)"):
            if row.get("reference-file-name"):
                st.markdown(f"**Reference:** {row['reference-file-name']}")
            for i, block in enumerate(bundles, 1):
                st.markdown(f"**Bundle {i}**:")  # numbered bundles
                st.markdown(block)

if __name__ == "__main__":
    run_ui()
