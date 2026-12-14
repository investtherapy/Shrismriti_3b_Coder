# Library retriever for ShriSmriti — Phase 5 (agent loop)
# Given a user request, find the 3-5 most relevant ShriSmriti-Library files so the
# model can use them as reference (instead of generating every word from
# its small vocab). Stdlib only — no model, no network.
#
# Approach (same idea as Phase 1's retriever.py, scaled to 6,500 files):
# keyword overlap between the query and each file's header keywords +
# title + body words, with a category bonus when the query names a
# category. The index builds once, saves as JSON, and is reused.
#
# Usage:
#   python retriever.py --library <dir> --query "landing page hero" --top-k 5
#   python retriever.py --library <dir> --rebuild --query "flexbox row"
#   python retriever.py --test

import argparse
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_INDEX = os.path.join(HERE, "retriever_index.json")
DEFAULT_LIBRARY = os.path.normpath(os.path.join(HERE, "ShriSmriti-Library"))
INDEX_VERSION = 1
HEADER_LINES = 30
MAX_BODY_WORDS = 60
INDEX_EXTS = {".html", ".css", ".js", ".py"}

# Words too common to be useful as keywords (excluded everywhere).
STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "for", "on", "with",
    "is", "are", "was", "were", "be", "by", "at", "as", "from", "it",
    "this", "that", "these", "those", "i", "me", "my", "we", "you", "your",
    "how", "do", "does", "can", "could", "please", "want", "need", "make",
    "create", "build", "give", "show", "simple", "using", "use", "used",
    "add", "get", "one", "two", "also", "into", "over", "under", "new",
    "example", "file", "code", "page", "complete", "working", "self",
    "contained",
}

# Query words that signal a category (matching files get a bonus).
CATEGORY_WORDS = {
    "html": {"html", "webpage", "web", "markup"},
    "css": {"css", "style", "styling", "stylesheet"},
    "js": {"js", "javascript", "script", "interactive", "dynamic"},
    "python": {"python", "py"},
    "projects": {"project", "website", "site", "app", "landing"},
    "motion-3d": {"3d", "animation", "animated", "motion", "threejs",
                  "three", "gsap", "webgl", "particle", "scroll",
                  "parallax", "svg"},
}


def tokenise(text):
    """Lowercase [a-z0-9] words, minus stopwords."""
    return {w for w in re.findall(r"[a-z0-9]+", text.lower())
            if w not in STOPWORDS}


def _read_lines(path, n):
    """First n lines of a file (safe for short files)."""
    lines = []
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for _ in range(n):
                line = f.readline()
                if not line:
                    break
                lines.append(line)
    except OSError:
        pass
    return lines


def _clean(line):
    line = line.strip()
    for m in ("<!--", "-->", "/*", "*/", "//", "#"):
        line = line.replace(m, " ")
    return re.sub(r"\s+", " ", line).strip(" -|*")


def _parse_header(lines):
    """Title + keyword phrases from a file's header lines.

    Library headers carry e.g. `name: Navbar — ...` and
    `keywords: navbar, navigation, header, menu`; projects/ use a
    `Project: Name | ... | Keywords: a, b` line; fallback is <title>,
    then the first meaningful header line.
    """
    title, keywords, first_text = "", [], ""
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        m = re.search(r"(?i)\bname\s*:\s*(.+)$", line)
        if m and not title:
            title = _clean(m.group(1))
        m = re.search(r"(?i)\bproject\s*:\s*(.+)$", line)
        if m:
            parts = m.group(1).split("|")
            if not title and parts:
                title = _clean(parts[0])
            for part in parts:
                km = re.search(r"(?i)\bkeywords\s*:\s*(.+)$", part)
                if km:
                    keywords += [k.strip() for k in km.group(1).split(",")]
        m = re.search(r"(?i)\bkeywords\s*:\s*(.+)$", line)
        if m:
            keywords += [k.strip() for k in m.group(1).split(",")]
        m = re.search(r"(?i)<title>([^<]+)</title>", line)
        if m and not title:
            title = _clean(m.group(1))
        if not first_text:
            c = _clean(line)
            if len(c) > 3:
                first_text = c
    phrases = sorted({p.lower() for p in keywords if p.strip()})
    kw_words = set()
    for p in phrases:
        kw_words |= tokenise(p)
    return (title or first_text), phrases, kw_words


def _category(relpath):
    parts = relpath.replace(os.sep, "/").split("/")
    if parts[0] == "motion-3d" and len(parts) > 2:
        return "motion-3d-" + parts[1]
    return parts[0]


def _index_file(fullpath, relpath):
    lines = _read_lines(fullpath, HEADER_LINES)
    title, phrases, kw_words = _parse_header(lines)
    stem = os.path.splitext(os.path.basename(relpath))[0]
    body = tokenise(" ".join(lines)) | tokenise(re.sub(r"[^a-z0-9]+", " ", stem))
    body -= kw_words
    return {
        "path": relpath.replace(os.sep, "/"),
        "category": _category(relpath),
        "title": (title or stem)[:100],
        "keywords": sorted(kw_words),
        "phrases": phrases,
        "words": sorted(body)[:MAX_BODY_WORDS],
    }


def build_index(library_dir):
    """Walk the library and index every example file.

    Skips libs/ (vendored Three.js/GSAP), MANIFEST.txt, about-me.txt,
    and root-level .py generator/verifier scripts (tooling, not
    examples). Prints file count and build time.
    """
    library_dir = os.path.abspath(library_dir)
    t0 = time.time()
    entries = []
    for root, dirs, files in os.walk(library_dir):
        dirs[:] = sorted(d for d in dirs if d not in ("libs", "__pycache__"))
        for name in sorted(files):
            rel = os.path.relpath(os.path.join(root, name), library_dir)
            if name in ("MANIFEST.txt", "about-me.txt"):
                continue
            if os.path.dirname(rel) == "" and name.endswith(".py"):
                continue
            if os.path.splitext(name)[1].lower() not in INDEX_EXTS:
                continue
            entries.append(_index_file(os.path.join(root, name), rel))
    index = {"version": INDEX_VERSION, "library_dir": library_dir,
             "files": entries}
    print(f"Indexed {len(entries)} files in {time.time() - t0:.1f}s "
          f"from {library_dir}")
    return index


def save_index(index, path=DEFAULT_INDEX):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(index, f)
    print(f"Index saved to {path} ({os.path.getsize(path) / 1e6:.1f} MB)")


def load_index(path=DEFAULT_INDEX):
    with open(path, "r", encoding="utf-8") as f:
        index = json.load(f)
    if index.get("version") != INDEX_VERSION:
        raise ValueError("Index version mismatch; rebuild with --rebuild")
    return index


def _score(entry, query_words, query_lower):
    """score = 2*header-keyword overlap + 1*title overlap + 1*body overlap
    + 2 per keyword phrase appearing verbatim in the query
    + 3 if the query names the file's category."""
    score = 2 * len(query_words & set(entry["keywords"]))
    score += len(query_words & tokenise(entry["title"]))
    score += len(query_words & set(entry["words"]))
    score += sum(2 for p in entry.get("phrases", []) if p in query_lower)
    for cat, words in CATEGORY_WORDS.items():
        if query_words & words and (entry["category"] == cat
                                    or entry["category"].startswith(cat + "-")):
            score += 3
            break
    return score


def search(index, query, top_k=5):
    """Top-k matches as {path, category, title, score}. Empty query,
    stopword-only query, no matches, or top_k <= 0 returns []."""
    if not query or not query.strip() or top_k <= 0:
        return []
    query_words = tokenise(query)
    if not query_words:
        return []
    query_lower = query.lower()
    scored = [( _score(e, query_words, query_lower), e)
              for e in index["files"]]
    scored = [(s, e) for s, e in scored if s > 0]
    scored.sort(key=lambda x: (-x[0], x[1]["path"]))
    return [{"path": e["path"], "category": e["category"],
             "title": e["title"], "score": s}
            for s, e in scored[:top_k]]


def read_snippet(path, max_lines=60):
    """First max_lines of a file (for the model prompt); '' if unreadable."""
    return "".join(_read_lines(path, max_lines))


def read_file(path, max_chars=2500):
    """Whole file (for the model prompt); '' if unreadable.

    The loop gives the model whole files to ANALYSE, not snippets
    (user, 6 Dec 2026): the model studies the full file to understand
    how it is written and how it works, then writes new code from
    what it learned. Files longer than max_chars are truncated with
    a note, so the prompt never blows its budget on one file.
    """
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return ""
    if len(text) > max_chars:
        return text[:max_chars] + "\n... [file truncated]"
    return text


def test_retriever():
    """Self-test against a tiny temp library."""
    import tempfile
    n = [0]

    def check(cond, msg):
        n[0] += 1
        assert cond, msg

    with tempfile.TemporaryDirectory() as tmp:
        for sub in ("html", "css", "js", "python"):
            os.mkdir(os.path.join(tmp, sub))
        files = {
            "html/landing.html": "<!--\n  name: Bakery Landing Page\n"
            "  keywords: landing page, bakery, hero, menu\n-->\n"
            "<div class=\"hero\">Fresh bread</div>\n",
            "css/flexbox.css": "/* Name: Flexbox row layout\n"
            "   Keywords: flexbox, row, layout, gap\n */\n.row { display: flex; }\n",
            "js/slider.js": "// Name: Image Slider\n"
            "// Keywords: slider, carousel, images\nfunction show(i) {}\n",
            "python/slug.py": "# slugify.py — Convert a title to a slug.\n"
            "# Keywords: string, slug, url\nimport re\n",
        }
        for rel, content in files.items():
            with open(os.path.join(tmp, rel), "w") as f:
                f.write(content)
        index = build_index(tmp)
        check(len(index["files"]) == 4, "index finds all 4 files")
        check({e["category"] for e in index["files"]}
              == {"html", "css", "js", "python"}, "categories right")
        check(any("Bakery Landing" in e["title"] for e in index["files"]),
              "title parsed from header")
        res = search(index, "bakery landing page hero", top_k=5)
        check(len(res) >= 1, "bakery query matches")
        check(res[0]["path"] == "html/landing.html",
              f"best match is landing.html, got {res[0]['path']}")
        check(res[0]["score"] > 0, "score positive")
        res = search(index, "flexbox row layout", top_k=1)
        check(len(res) == 1 and res[0]["path"] == "css/flexbox.css",
              "css query returns flexbox file")
        check(search(index, "", top_k=5) == [], "empty query -> []")
        check(search(index, "   ", top_k=5) == [], "blank query -> []")
        check(search(index, "quantum entanglement", top_k=5) == [],
              "no-match query -> []")
        check(len(search(index, "slider", top_k=1)) == 1,
              "top_k=1 returns exactly 1")
        check(search(index, "the", top_k=5) == [],
              "stopword-only query -> []")
        check("Bakery Landing Page" in read_snippet(
            os.path.join(tmp, "html/landing.html"), 2), "snippet reads lines")
        check(read_snippet(os.path.join(tmp, "nope.html")) == "",
              "missing file -> empty snippet")
        # read_file (whole-file, 6 Dec 2026): the full file, not 60 lines.
        _long = os.path.join(tmp, "python/slug.py")
        with open(_long, "a") as f:
            f.write("x = 1\n" * 100)
        _whole = read_file(_long)
        check("x = 1" in _whole and _whole.count("x = 1") == 100,
              "read_file returns the whole file")
        check(read_file(_long, max_chars=50).endswith("[file truncated]"),
              "long file truncated with a note")
        check(read_file(os.path.join(tmp, "nope.py")) == "",
              "missing file -> empty string")
        idx_path = os.path.join(tmp, "index.json")
        save_index(index, idx_path)
        loaded = load_index(idx_path)
        check(len(loaded["files"]) == 4, "loaded index keeps 4 files")
        res = search(loaded, "slug url string", top_k=5)
        check(res and res[0]["path"] == "python/slug.py",
              "search works on loaded index")
    print(f"test_retriever: all {n[0]} asserts passed")
    return True


def main(argv=None):
    p = argparse.ArgumentParser(description="ShriSmriti library retriever.")
    p.add_argument("--library", default=DEFAULT_LIBRARY)
    p.add_argument("--index", default=DEFAULT_INDEX)
    p.add_argument("--query", default="")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--test", action="store_true")
    args = p.parse_args(argv)
    if args.test:
        test_retriever()
        return 0
    if args.rebuild or not os.path.exists(args.index):
        index = build_index(args.library)
        save_index(index, args.index)
    else:
        index = load_index(args.index)
        print(f"Loaded index: {len(index['files'])} files from {args.index}")
    if not args.query:
        print("No --query given. Index ready; pass --query to search.")
        return 0
    results = search(index, args.query, top_k=args.top_k)
    if not results:
        print(f"No match found in the library for: {args.query!r}")
        return 0
    print(f"Query: {args.query!r}  (top {args.top_k})")
    for i, r in enumerate(results, 1):
        print(f"{i}. [{r['category']}] {r['title']} "
              f"(score {r['score']}) — {r['path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
