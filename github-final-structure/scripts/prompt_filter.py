# ShriSmriti Phase 5 — Prompt Filter
# Sits BETWEEN the user and the model: splits a long request into pieces,
# keeps only what is relevant for the current step, so the model sees a
# short clean input. Stdlib only, keyword matching, no ML model.
# Pipeline: prompt -> split_prompt -> classify_piece -> filter_prompt
# (scores pieces and keeps the top `max_pieces`).
#
# Scoring (per piece): +2.0 per domain keyword hit; +3.0 per explicit
# marker ("important", "must", "first", "required", ...); +1.5 if first
# piece, +0.5 if second (the opening states the goal); +1.0 per intent
# keyword hit; -1.0 if the piece is only filler ("hi", "thanks").

import re

DOMAIN_KEYWORDS = {
    "coding": ["website", "webpage", "html", "css", "javascript", "js", "python",
               "code", "function", "button", "form", "page", "app", "api", "bug",
               "error", "script", "div", "nav", "header", "footer", "layout",
               "responsive", "database", "login", "signup", "deploy", "server",
               "frontend", "backend", "component", "style", "class", "variable"],
    "images": ["image", "photo", "picture", "video", "thumbnail", "gallery",
               "animation", "3d", "graphic", "logo", "banner", "poster", "draw",
               "render", "pixel", "crop", "resize", "wallpaper", "icon"],
    "novel": ["novel", "story", "chapter", "character", "plot", "scene", "book",
              "dialogue", "protagonist", "villain", "hero", "cliffhanger",
              "manuscript", "draft", "narrative", "thriller", "romance"],
    "finance": ["money", "price", "cost", "budget", "invest", "crypto", "stock",
                "profit", "income", "expense", "payment", "bank", "loan", "tax",
                "salary", "rupees", "dollar", "airdrop", "nft", "trading"],
    "language": ["translate", "translation", "hindi", "english", "bengali",
                 "language", "grammar", "meaning", "word", "sentence", "spell",
                 "pronunciation", "speak", "write in"],
    "math": ["calculate", "calculation", "math", "equation", "formula", "sum",
             "average", "percentage", "number", "add", "subtract", "multiply",
             "divide", "statistics", "probability", "geometry", "algebra"],
    "general": ["what", "how", "why", "when", "where", "who", "explain",
                "tell me", "help", "idea", "plan", "advice", "suggest",
                "recommend", "list", "compare", "review", "learn", "guide",
                "tutorial"],
}

INTENT_KEYWORDS = {
    "build": ["build", "create", "make", "write", "generate", "design",
              "develop", "add", "implement", "code"],
    "fix": ["fix", "bug", "error", "broken", "not working", "doesn't work",
            "fails", "crash", "debug", "wrong", "issue", "problem"],
    "explain": ["explain", "what is", "what does", "how does", "why",
                "meaning", "understand", "teach", "describe"],
    "ask": ["?", "can you", "could you", "is it", "should i", "which",
            "what", "how many", "when", "where"],
}

EXPLICIT_MARKERS = ["important", "must", "first", "required", "essential",
                    "do not", "don't", "never", "always", "critical",
                    "please note", "remember", "key", "main", "priority"]
FILLER_WORDS = ["hi", "hello", "hey", "thanks", "thank you", "please",
                "dear", "good morning", "good evening"]
_STOPWORDS = set("a an the and or but of to in on for with is are was were be "
                 "been it its this that these those i you he she we they my "
                 "your his her our their me him us them at by from as do "
                 "does did can could will would should not no yes so if "
                 "then than".split())


def _words(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def split_prompt(prompt):
    """Split a long request into self-contained pieces.

    Splits on blank lines, numbered/bulleted list items (line-start or
    inline "1. ... 2. ..."), sequence words (first/then/next/finally),
    and sentence boundaries for any remaining long piece.
    """
    if not prompt or not prompt.strip():
        return []
    pieces = []
    for block in re.split(r"\n\s*\n", prompt.strip()):
        block = block.strip()
        if not block:
            continue
        # Inline numbered items: "Build a site. 1. Add a hero. 2. Add a form."
        block = re.sub(r"\s+(?=\d+[.)]\s)", "\n", block)
        current = []
        for line in block.splitlines():
            line = line.strip()
            if not line:
                continue
            m = re.match(r"^(?:\d+[.)]\s+|[-*\u2022]\s+)(.+)$", line)
            if m:
                if current:
                    pieces.append(" ".join(current).strip())
                    current = []
                pieces.append(m.group(1).strip())
            else:
                current.append(line)
        if current:
            pieces.append(" ".join(current).strip())
    # Sequence words: first / then / next / after that / finally / also.
    seq = []
    for piece in pieces:
        parts = re.split(r"(?i)\b(?=first\b|then\b|next\b|after that\b|"
                         r"finally\b|also\b)", piece)
        seq.extend(p.strip(" ,;") for p in parts if p.strip(" ,;"))
    # Sentence boundaries: any piece holding 2+ sentences splits further.
    out = []
    for piece in seq:
        sents = re.split(r"(?<=[.!?])\s+", piece)
        sents = [s.strip() for s in sents if s.strip()]
        out.extend(sents if len(sents) > 1 else [piece])
    return [p for p in out if p]


def classify_piece(piece):
    """Classify one piece: domain, intent, keywords (keyword matching)."""
    low = piece.lower()
    words = _words(piece)
    scores = {}
    for domain, kws in DOMAIN_KEYWORDS.items():
        s = 0
        for kw in kws:
            if " " in kw:
                if kw in low:
                    s += 2
            elif kw in words:
                s += 1
        scores[domain] = s
    best = max(scores, key=scores.get)
    domain = best if scores[best] > 0 else "other"
    intent = "other"
    for name in ("fix", "build", "explain", "ask"):
        if any(kw in low for kw in INTENT_KEYWORDS[name]):
            intent = name
            break
    seen, keywords = set(), []
    for w in words:
        if w in _STOPWORDS or len(w) < 3 or w in seen:
            continue
        seen.add(w)
        keywords.append(w)
        if len(keywords) == 8:
            break
    return {"domain": domain, "intent": intent, "keywords": keywords}


def _score_piece(piece, position):
    low = piece.lower()
    words = _words(piece)
    score = 0.0
    for kws in DOMAIN_KEYWORDS.values():
        for kw in kws:
            if (" " in kw and kw in low) or kw in words:
                score += 2.0
    for marker in EXPLICIT_MARKERS:
        if marker in low:
            score += 3.0
    if position == 0:
        score += 1.5
    elif position == 1:
        score += 0.5
    for kws in INTENT_KEYWORDS.values():
        for kw in kws:
            if kw in low:
                score += 1.0
    if not [w for w in words if w not in _STOPWORDS and len(w) > 2]:
        score -= 1.0
    return score


def _has_signal(piece):
    """True if the piece carries a domain keyword, an intent keyword,
    or an explicit marker — i.e. it is a real instruction, not filler
    ("Hi." / "Thanks."). Used to decide whether the opening piece
    (the goal) must be kept."""
    low = piece.lower()
    words = _words(piece)
    for kws in DOMAIN_KEYWORDS.values():
        for kw in kws:
            if (" " in kw and kw in low) or kw in words:
                return True
    for kws in INTENT_KEYWORDS.values():
        for kw in kws:
            if kw in low:
                return True
    for marker in EXPLICIT_MARKERS:
        if marker in low:
            return True
    return False


def filter_prompt(prompt, max_pieces=3):
    """Split, classify, keep the top `max_pieces` pieces by relevance.

    The opening piece states the goal ("Build a website for ...") and
    is always kept when it carries signal — the old scoring favoured
    keyword-dense detail pieces and dropped the goal itself (6 Dec
    2026: "Build a complete website for Maa Kali Sweets" was dropped
    from the sweet-shop steps). A first piece that is pure filler
    ("Hi." / "Thanks.") carries no signal and is still dropped. The
    primary domain and the library-search keywords still come from
    the top-scored pieces only, so forcing the goal into the steps
    does not crowd the shop name into the search query or change
    which requests get refused.
    """
    pieces = split_prompt(prompt)
    if not pieces:
        return {"pieces": [], "primary_domain": "other", "all_domains": [],
                "keywords": [], "dropped": []}
    classified = [classify_piece(p) for p in pieces]
    scored = sorted(((_score_piece(p, i), i) for i, p in enumerate(pieces)),
                    key=lambda t: (-t[0], t[1]))
    # Top pieces by score — these drive the primary domain and the
    # library-search keywords, exactly as before the goal fix.
    top_idx = sorted(i for _, i in scored[:max_pieces])
    # Kept pieces for the plan steps: the opening goal (piece 0, when
    # it carries signal) plus the top-scoring other pieces, up to
    # max_pieces in total.
    kept_idx = set()
    if max_pieces >= 1 and _has_signal(pieces[0]):
        kept_idx.add(0)
    for _, i in scored:
        if len(kept_idx) >= max_pieces:
            break
        kept_idx.add(i)
    kept_idx = sorted(kept_idx)
    kept = [pieces[i] for i in kept_idx]
    dropped = [pieces[i] for i in range(len(pieces)) if i not in kept_idx]
    domains = [classified[i]["domain"] for i in top_idx]
    primary = max(set(domains), key=domains.count)
    keywords = []
    for i in top_idx:
        for kw in classified[i]["keywords"]:
            if kw not in keywords:
                keywords.append(kw)
    return {"pieces": kept, "primary_domain": primary,
            "all_domains": sorted(set(c["domain"] for c in classified)),
            "keywords": keywords[:10], "dropped": dropped}


def test_filter():
    parts = split_prompt("Build a site. 1. Add a hero section. 2. Add a form.")
    assert len(parts) >= 3, parts
    assert split_prompt("") == [] and split_prompt("   ") == []
    assert classify_piece("Build a website with HTML and CSS")["domain"] == "coding"
    assert classify_piece("What is the price of bitcoin today?")["domain"] == "finance"
    assert classify_piece("My button is broken, fix this error")["intent"] == "fix"
    long_prompt = ("Build a landing page. Add a hero section. Add a contact "
                   "form. Add a photo gallery. Add a footer. Add a blog.")
    res = filter_prompt(long_prompt, max_pieces=2)
    assert len(res["pieces"]) == 2 and len(res["dropped"]) >= 3, res
    res = filter_prompt("")
    assert res["pieces"] == [] and res["primary_domain"] == "other"
    res = classify_piece("Create a responsive navigation bar with a logo")
    assert "navigation" in res["keywords"] or "responsive" in res["keywords"]
    # Goal piece is always kept (6 Dec 2026): the old scoring dropped
    # the opening goal ("Build a complete website for Maa Kali Sweets")
    # from the steps because keyword-dense detail pieces outscored it.
    goal_prompt = ("Build a complete website for a sweet shop called Maa Kali "
                   "Sweets in Kolkata. The website has 4 files: index.html, "
                   "style.css, script.js, order.py. index.html has a header "
                   "with the shop name and a navigation menu (Home, Menu, "
                   "About, Contact); a hero section with the heading 'Fresh "
                   "Sweets, Made Every Morning' and a red 'Order Now' button; "
                   "a menu section with 4 sweets and their prices, each in a "
                   "card with a photo, a name, a price and an 'Add' button; an "
                   "about section; a contact form (name, phone, message); a "
                   "footer with the address and phone. Use these exact class "
                   "names and ids in all files so they link together: header."
                   "site, h1.logo, nav, section.hero, a.btn, section#menu, "
                   "div.menu-grid, div.card, span.price, button.add-btn, "
                   "section#about, section#contact, form#contact-form, "
                   "footer.footer. Write COMPACT code: no comments, short CSS "
                   "rules, one short line of description per sweet, no extra "
                   "blank lines. Use red and gold colours and make it look "
                   "like a real sweet shop website, not a plain page.")
    res = filter_prompt(goal_prompt)
    assert res["pieces"][0].startswith("Build a complete website"), res["pieces"]
    assert res["primary_domain"] == "coding", res["primary_domain"]
    # The library-search keywords still come from the detail pieces,
    # not the shop name — "html"/"css" must survive, "maa"/"kali"
    # must not crowd them out.
    assert "html" in res["keywords"] and "css" in res["keywords"], res["keywords"]
    assert "maa" not in res["keywords"] and "kali" not in res["keywords"], res["keywords"]
    # A first piece that is pure filler is still dropped, not forced in.
    # ("Build a landing page." scores lower than the "Add ..." pieces
    # here because "add" is also a maths keyword — that is the old
    # scoring, not the goal fix — so this test only checks the filler.)
    filler_first = filter_prompt("Hi. Build a landing page. Add a hero section. "
                                 "Add a contact form. Add a footer. Thanks!")
    assert not any(p == "Hi." for p in filler_first["pieces"]), filler_first["pieces"]
    assert not any(p == "Thanks!" for p in filler_first["pieces"]), filler_first["pieces"]
    print("test_filter: all asserts passed.")


def _demo():
    examples = [
        ("Long website request",
         "Hi, I need a website for my bakery. First, build a landing page "
         "with a hero section and our shop name. Then add a menu page with "
         "prices for bread and cakes. Also add a contact form with name, "
         "email and message. It is important that the site works on phones. "
         "Thanks!"),
        ("Bug-fix request",
         "My login button does nothing when I click it. The form is broken "
         "and shows an error in the console. Please fix the JavaScript so "
         "the button submits the form. This is important, users cannot log in."),
        ("Mixed request",
         "Write a short story chapter about a detective in Kolkata. Also, "
         "what is the price of gold today? And build a simple HTML page to "
         "show the story online."),
    ]
    for title, prompt in examples:
        print("=" * 64)
        print(title)
        print("-" * 64)
        res = filter_prompt(prompt)
        print("Primary domain:", res["primary_domain"])
        print("All domains:  ", ", ".join(res["all_domains"]))
        print("Keywords:     ", ", ".join(res["keywords"]))
        print("Kept pieces:")
        for i, p in enumerate(res["pieces"], 1):
            print(f"  {i}. {p}")
        if res["dropped"]:
            print("Dropped:")
            for p in res["dropped"]:
                print(f"  - {p}")


if __name__ == "__main__":
    test_filter()
    print()
    _demo()
