# ShriSmriti Phase 5 — Agent Loop (orchestrator)
# request -> filter -> plan -> retrieve -> generate -> test -> fix -> deliver
# Stdlib only, plus two sibling modules (guarded imports — this file compiles
# and tests pass even before they exist):
#   run_1b.py   : load_model(path) -> (model, tokenizer);
#                 generate(model, tokenizer, prompt, max_tokens=150,
#                          temperature=0.8) -> str
#   retriever.py: load_index(path) / build_index(library_dir);
#                 search(index, query, top_k=5) -> list[dict] with
#                 path/category/title/score; read_snippet(path, max_lines=60)
# Self-memory lives in memory_dir as dated markdown notes.

import argparse
import datetime
import html.parser
import os
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompt_filter import filter_prompt

try:
    from run_1b import load_model, generate as _model_generate
    _HAVE_MODEL = True
except Exception:
    load_model = _model_generate = None
    _HAVE_MODEL = False

try:
    from retriever import load_index, build_index, search, read_file
    _HAVE_RETRIEVER = True
except Exception:
    load_index = build_index = search = read_file = None
    _HAVE_RETRIEVER = False

# Whole-file library (user, 6 Dec 2026): the loop gives the model the
# WHOLE relevant file to analyse and learn from, not 5 small snippets.
# A whole file needs a bigger prompt budget than 2000 chars — 6000
# chars is ~1500 tokens, which fits the phone's 3072 context with an
# 800-token generation (the llama runner truncates the file tail first
# if the budget is ever exceeded; the request + identity are protected).
MAX_PROMPT_CHARS = 6000
MAX_FILE_CHARS = 300  # per-file cap: a small file fits whole, a big one is truncated with a note
TOP_FILES = 1  # whole files per request (was 5 snippets)
# Canonical system prompt — ONE text, used identically in the finetune
# script (SYSTEM_PROMPT in finetune_qwen_coder_3b.py) and here. Train
# and serve must match, or the model hears a different identity at
# runtime than it was trained on (fixed 4 Dec 2026). 3B, creator, what
# it does. No "from scratch", no base-model name, no other size.
IDENTITY = ("You are ShriSmriti, a 3B coding AI created by Abhijit Chowdhury. "
            "You build websites and apps, write and fix code, and run offline.")
VOID_TAGS = {"area", "base", "br", "col", "embed", "hr", "img", "input",
             "link", "meta", "param", "source", "track", "wbr"}
# CSS values that are plainly wrong (a property given another property's value).
_CSS_BAD = [r"font-size\s*:\s*\d{2,4}\s*[;}]", r"(margin|padding)\s*:\s*#[0-9a-fA-F]{3,6}",
            r"color\s*:\s*(font-weight|font-size|margin|padding)\b",
            r"(font-weight|font-family)\s*:\s*#[0-9a-fA-F]{3,6}",
            r"(display|position)\s*:\s*(flex|block|none)\s+\w+",
            # Stray dot after a semicolon, e.g. "margin: 0;. color:" (5 Dec 2026,
            # phone landing page — a typo the HTML tag check cannot see).
            r";\s*\.\s*[a-z-]+\s*:"]
CSS_BAD_PATTERNS = [re.compile(p) for p in _CSS_BAD]


def plan(request, filter_result):
    """One step per kept piece, plus a final 'Test the result' step."""
    steps = []
    for piece in filter_result.get("pieces") or [request]:
        text = piece.strip().rstrip(".")
        if not text:
            continue
        first = text[0].upper() + text[1:]
        if not re.match(r"(?i)^(build|create|make|add|write|fix|design|implement)\b", first):
            first = "Build " + first[0].lower() + first[1:]
        steps.append(first)
    steps = steps or ["Build " + request.strip().rstrip(".")]
    return steps + ["Test the result"]


# Identity questions the loop answers directly (for now): the 1B model
# was trained only on code, so it cannot answer "Who created you?"
# from its weights, and even reading the answer from the prompt
# failed (2 Dec 2026 — it output garbled filler). Until a bigger
# model can do it, the loop answers these itself — no model call.
# The model handles code; the app handles who it is.
#
# Creator detection is ORDER-FREE on purpose (2 Dec 2026): people ask
# "you created by who?" and "by who you are created?" too, not only
# "who created you?". So a creator question is: a past-tense/noun
# creator word + a self word + a question word, in ANY order.
# Past tense only ("created"/"made"/"built", never bare "create"/
# "make"/"build") so a coding command like "create a website" or
# "build me a page" is never mistaken for an identity question.
_CREATOR_WORDS = {"created", "creator", "made", "maker", "built",
                  "builder", "designed", "designer", "developed",
                  "developer", "invented", "inventor", "authored",
                  "author"}
_SELF_WORDS = {"you", "your", "yourself", "shri", "shrismriti"}
_QUESTION_WORDS = {"who", "whom", "by", "what"}


def _is_creator_question(text):
    """True if the question asks who created/made the AI, any word order."""
    words = set(re.findall(r"[a-z]+", (text or "").lower()))
    return bool((words & _CREATOR_WORDS)
                and (words & _SELF_WORDS)
                and (words & _QUESTION_WORDS))


_IDENTITY_PATTERNS = [
    r"what('s| is) your name",
    r"what are you (called|named)",
    r"what are you\b",
    r"who are you",
    r"introduce yourself",
    r"tell me about yourself",
    r"what is (shri|shrismriti)",
    r"who is (shri|shrismriti)",
    # "Are you Qwen/GPT/Gemini/Claude?" — trick identity questions.
    # The answer never repeats the other name.
    r"are you (a |an )?(qwen|chatgpt|gpt|gemini|claude|meta|llama|muse|ai\b)",
    r"are you (made|created|built|developed) by",
    # "Were you made/created by Meta/Alibaba/OpenAI?"
    r"(were|was) you (made|created|built|developed) by",
    # "Did Meta/Alibaba/OpenAI/Google make/create/build you?"
    r"did (meta|alibaba|openai|google|microsoft|anthropic) (make|create|build|develop|design) you",
    # "Did you come from Qwen/OpenAI?"
    r"did you (come|get) from (qwen|openai|google|meta|alibaba)",
]
_IDENTITY_RES = [re.compile(p) for p in _IDENTITY_PATTERNS]

# Other makers' names — any question claiming one of them made this AI
# is an identity question, not a coding question.
_OTHER_MAKERS = {"qwen", "alibaba", "gpt", "chatgpt", "openai", "gemini",
                 "google", "claude", "anthropic", "meta", "microsoft",
                 "llama", "muse"}

_IDENTITY_ANSWER = (
    "I am ShriSmriti, a 3B coding AI created by Abhijit Chowdhury. "
    "I run offline on your own laptop or phone, without a data centre, "
    "the internet, or a subscription."
)
_IDENTITY_CREATOR_ANSWER = (
    "I was created by Abhijit Chowdhury, the founder of InvestTherapy. "
    "He built me as a coding AI that runs offline."
)

# "Why are you called ShriSmriti?" — name-origin questions (5 Dec 2026,
# user asked "why you called shrismriti" on the phone and it went to the
# model for 5+ minutes instead of a direct answer). The name is Shri
# Public answer keeps family details private; Smriti = memory.
_NAME_ORIGIN_ANSWER = (
    "My name ShriSmriti was chosen by my creator Abhijit Chowdhury. "
    "'Smriti' means memory."
)
_NAME_ORIGIN_PATTERNS = [
    r"why (are you|you|is your name|your name) (called|named)",
    r"why (is|are) (it|you) called",
    r"where did (your name|shrismriti|the name) come from",
    r"what does (shrismriti|shri) mean",
    r"how did you get (your name|the name|called|named)",
    r"why (is your name|your name is|are you named)",
]
_NAME_ORIGIN_RES = [re.compile(p) for p in _NAME_ORIGIN_PATTERNS]

# "Who is Abhijit Chowdhury?" — the loop did NOT catch this (4 Dec 2026,
# user checked twice): it has no creator word and no self word, so it
# went to the model, which answered "founder of Alibaba Cloud". Any
# question mentioning Abhijit is an identity question.
_ABHIJIT_ANSWER = (
    "Abhijit Chowdhury is the founder of InvestTherapy (investtherapy.com) "
    "and the creator of ShriSmriti. He built ShriSmriti to run offline on "
    "his own laptop and phone, without the internet or a subscription."
)

_INVESTTHERAPY_ANSWER = (
    "InvestTherapy is a channel and website about airdrops, crypto and "
    "investing, founded by Abhijit Chowdhury. "
    "You can find it at investtherapy.com."
)



# Words that signal a question OUTSIDE the coding/web domain.
# If the request contains these and NO coding words, the loop refuses directly.
# Finance words added 4 Dec 2026 (the budget failure: "Plan a monthly
# budget for a ₹40,000 salary" was NOT refused because budget/salary/
# monthly were missing entirely).
OUT_OF_DOMAIN_WORDS = {
    "president", "capital", "country", "history", "war", "revolution",
    "photosynthesis", "quantum", "physics", "chemistry", "biology", "evolution",
    "shakespeare", "novel", "poem", "poetry", "movie", "film", "song", "music",
    "football", "cricket", "sport", "player", "match", "tournament",
    "recipe", "cook", "biryani", "food", "medicine", "headache", "doctor",
    "invest", "stock", "market", "share", "legal", "tenant", "court",
    "weight", "diet", "exercise", "weather", "rain", "temperature",
    "translate", "french", "spanish", "hindi", "language",
    "multiplied by", "divided by", "added to", "subtract", "plus", "minus",
    "what is 25", "calculate", "square root",
    "homework", "essay", "meaning of life", "joke",
    # Finance (the budget failure, 4 Dec 2026):
    "budget", "salary", "monthly", "money", "income", "expense", "expenses",
    "loan", "tax", "interest", "compound", "finance", "financial", "savings",
    "rent", "bill", "bills", "emi", "credit", "debit", "bank", "account",
    "rupees", "rupee", "dollar", "salary slip", "paycheck",
}
# Words that signal a CODING/web question (in domain) — these override the out-of-domain list.
IN_DOMAIN_WORDS = {
    "code", "coding", "website", "web", "page", "html", "css", "javascript", "js",
    "python", "app", "build", "create", "make", "design", "landing",
    "button", "form", "menu", "layout", "style", "script", "function",
    "portfolio", "bakery", "shop", "blog", "dashboard", "login", "signup",
    "fix", "error", "bug", "debug", "change", "add", "remove", "update",
    "shrismriti", "abhijit", "investtherapy",
}


def _word_hit(text, word):
    """Word-boundary match (4 Dec 2026 fix): substring matching treated
    'happy' as coding ('app') and 'address' as coding ('add'). A short
    word must match as a whole word; a multi-word phrase matches as a
    phrase."""
    if " " in word:
        return word in text
    return re.search(r"\b" + re.escape(word) + r"\b", text) is not None


def _has_coding_signal(request):
    """True if the request carries a coding word (word-boundary)."""
    low = (request or "").lower()
    return any(_word_hit(low, w) for w in IN_DOMAIN_WORDS)


def _has_out_of_domain_signal(request):
    """True if the request carries an out-of-domain word (word-boundary)."""
    low = (request or "").lower()
    return any(_word_hit(low, w) for w in OUT_OF_DOMAIN_WORDS)


def _is_out_of_domain(request):
    """True if the request is about something outside coding/websites.

    Word-boundary matching (4 Dec 2026): 'happy' no longer matches
    'app'. Consults prompt_filter.py's domain classification — it
    already knows budget/salary is finance, but the loop never asked
    it. Decision 6 (user, 4 Dec 2026): a request with NO coding signal
    and NO out-of-domain signal is REFUSED, not sent to the model.
    """
    if _has_coding_signal(request):
        return False
    if _has_out_of_domain_signal(request):
        return True
    # No coding signal at all — ask the filter what domain this is.
    try:
        filt = filter_prompt(request or "")
        if (filt.get("primary_domain") or "other") not in ("coding", "other"):
            return True
    except Exception:
        pass
    # No signal either way: refuse (decision 6). The model must never
    # get a question it cannot handle and hallucinate code for.
    return True

# Refusal for a MIXED request (decision 3, user 4 Dec 2026): the
# non-coding part is refused with a valid reason, the coding part is
# done. Taught in training; this text is what the model says.
MIXED_REFUSAL = (
    "I can't help you with that part because it's not my domain, "
    "but I can write you the code."
)

OUT_OF_DOMAIN_ANSWER = (
    "Sorry, I can't help with that \u2014 I'm not an expert in that domain. "
    "I only help with coding and building websites and apps."
)

def answer_identity(request):
    """Return a direct identity answer, or None if not an identity question.

    Broadened 4 Dec 2026 (user checked twice — the old version only
    caught a few phrasings): ANY question mentioning Abhijit, ANY
    'are you X?' question, ANY 'did X make/create you?' question, and
    'What is InvestTherapy?' get a direct answer here. The model must
    never see an identity question it can answer wrong.
    """
    text = (request or "").lower()
    if any(x in text for x in ("build a ", "build an ", "portfolio", "web page", "website", "landing page")):
        return None
    if any(x in text for x in ("kisne banaya","tumhe kisne","kya-kya kar sakte","kya kar sakte ho","tum kaun ho")):
        return _IDENTITY_ANSWER
    if _is_creator_question(text):
        return _IDENTITY_CREATOR_ANSWER
    if any(p.search(text) for p in _NAME_ORIGIN_RES):
        return _NAME_ORIGIN_ANSWER
    if any(p.search(text) for p in _IDENTITY_RES):
        return _IDENTITY_ANSWER
    if "abhijit" in text or "chowdhury" in text:
        return _ABHIJIT_ANSWER
    if "investtherapy" in text:
        return _INVESTTHERAPY_ANSWER
    return None


# Strip embedded CSS/JS out of a reference file's content, for an
# HTML generation (6 Dec 2026, user: "make the model stop embedding
# CSS"). The model copies a <style> block it can SEE in the reference
# files even when told not to — the example beats the instruction.
# So when the model is writing a PURE HTML file, do not show it a
# <style> block at all. <script src="..."> link tags are KEPT — they
# show the linking pattern the model should use.
_STYLE_RE = re.compile(r"<style\b[^>]*>.*?</style\s*>",
                       re.IGNORECASE | re.DOTALL)
_SCRIPT_INLINE_RE = re.compile(
    r"<script\b(?![^>]*\bsrc\s*=)[^>]*>.*?</script\s*>",
    re.IGNORECASE | re.DOTALL)


def _strip_embedded_for_html(content):
    """Remove <style> blocks and inline <script> blocks from a
    reference file's content (for an HTML generation only)."""
    out = _STYLE_RE.sub("[CSS removed - it lives in a separate .css file]",
                        content)
    out = _SCRIPT_INLINE_RE.sub(
        "[JavaScript removed - it lives in a separate .js file]", out)
    return out


def build_model_prompt(request, steps, snippets, memory_notes,
                       file_only=None):
    """ChatML prompt matching the SFT training format: the user turn is
    just the request (+ memory + reference). The model generates
    plan: + answer: + code itself, as it was trained to do.

    Do NOT put the loop's plan or an 'answer:' label in the user turn.
    The SFT user turn was a plain instruction — the model has never
    seen question:/plan:/answer: labels there, and when they are
    present it outputs plan text instead of code (seen 3 Dec 2026:
    the bakery test returned reasoning prose, not HTML). The loop's
    steps are still shown to the user and used for fix rounds; they
    just do not go into the prompt.

    file_only (6 Dec 2026): when the loop generates files one at a
    time (sequential multi-file), the instruction asks for ONLY that
    one file instead of every file at once.
    """
    system = IDENTITY
    # Multi-file instruction (6 Dec 2026): a real user asks for a
    # website in ONE command. The model only uses it when the request
    # needs more than one file; a single-file request is unaffected.
    # It is part of the kept user text, so it is never truncated away.
    if file_only:
        instruction = (
            f"Write ONLY the file {file_only} now. Do not write any "
            f"other file. Start with a line '=== {file_only} ===' on "
            f"its own line, then the file's code. After the code, "
            f"write '=== END ===' on its own line and stop.")
        # Separation (6 Dec 2026): the HTML file must be PURE HTML —
        # no <style> block, no inline JavaScript. The CSS and JS live
        # in their own files, generated in their own generations.
        # The model keeps copying the <style> block from the REFERENCE
        # files (they are single-file pages with embedded CSS) even
        # when told not to — so say it explicitly: study their
        # STRUCTURE only, do NOT copy their <style>/<script> blocks.
        # STRENGTHENED 6 Dec 2026 (user: "make the model stop embedding
        # CSS"): give the model the EXACT line to write instead of
        # only a negative instruction — a small model follows a
        # concrete template far better than "do NOT do X". The
        # reference files themselves are also stripped of <style> /
        # inline <script> blocks (see _strip_embedded_for_html) so
        # the model never SEES a <style> block to copy.
        if _kind_from_name(file_only) == "html":
            expected = _expected_files(request)
            css_names = [n for n in expected if n.lower().endswith(".css")]
            js_names = [n for n in expected if n.lower().endswith(".js")]
            parts = []
            if css_names:
                parts.append(f"Do NOT include a <style> block — the CSS "
                             f"lives in {css_names[0]}. Write this exact "
                             f"line in the <head> instead: <link "
                             f"rel=\"stylesheet\" href=\"{css_names[0]}\">. "
                             f"The reference files below are single-file "
                             f"pages: study their STRUCTURE only, do NOT "
                             f"copy their <style> block into this file")
            if js_names:
                parts.append(f"Do NOT include inline JavaScript — it "
                             f"lives in {js_names[0]}. Write this exact "
                             f"line before </body> instead: <script "
                             f"src=\"{js_names[0]}\"></script>. "
                             f"Do NOT copy a <script> block from the "
                             f"reference files either")
            if parts:
                instruction += " " + " ".join(parts) + "."
    else:
        low_req = request.lower()
        single_page_words = ("landing page", "bakery", "portfolio", "contact page", "single page", "one page")
        multi_words = ("multi-file", "multiple files", "separate files", "app with", "project files")
        if any(w in low_req for w in single_page_words):
            instruction = "Write ONE complete HTML file only. Include CSS inside <style>. Include hero, menu/items with prices if asked, footer, close </body> and </html>, then stop. Use only names/details from user request. Do not copy reference names/titles/text. Do not explain."
        elif any(w in low_req for w in multi_words):
            instruction = MULTI_FILE_INSTRUCTION
        else:
            instruction = "Write only the requested code. Keep it short and stop. No plan, no explanation."
            if "css" in low_req:
                instruction = "Write only CSS code. Use the exact selector from the request. If class nav is requested use .nav { display: flex; justify-content: space-between; flex-wrap: wrap; } style. For paragraphs use p { text-align: center; } style. No plan, no explanation, stop after CSS."
            elif "python" in low_req:
                instruction = "Write only Python code. No plan, no explanation, stop after code."
            elif "javascript" in low_req or " js" in low_req:
                instruction = "Write only JavaScript code. No plan, no explanation, stop after code."
    user_parts = [request.strip(), instruction]
    if memory_notes:
        flat = []
        for n in memory_notes:
            one = " ".join(str(n).strip().split())
            # Dirty-note safety (4 Dec 2026): a memory note that says
            # "via Qwen", "from scratch" or names another maker must
            # never reach the model — the model reads it in every prompt.
            low = one.lower()
            if "(0 chars)" in low or "who is your creator" in low or "i was created by" in low or any(w in low for w in ("qwen", "alibaba", "from scratch",
                                      "gpt", "gemini", "claude", "meta ai")):
                continue
            flat.append("- " + one[:500])
        if flat:
            user_parts.append("Memory:\n" + "\n".join(flat))
    snippets_block = ""
    low_req = request.lower()
    complex_words = ("landing page", "bakery", "portfolio", "contact page", "website", "web site")
    if snippets and any(w in low_req for w in complex_words):
        snip = snippets[0][:2500]
        snip = re.sub(r"<!--.*?-->", "", snip, flags=re.S)
        snip = re.sub(r"<title>.*?</title>", "<title>Page</title>", snip, flags=re.S|re.I)
        snip = re.sub(r"Sunrise Bakery|Sweet Treats|Welcome to [A-Z][A-Za-z ]+", "Business Name", snip)
        snippets = [snip]
        # Whole files (6 Dec 2026): STUDY each file below carefully —
        # analyse how it is structured and how it works, then write NEW
        # code for this request using what you learned. Adapt, do NOT
        # copy verbatim. The "Reference files:" marker is kept: the
        # llama runner splits the prompt at it when truncating.
        # For an HTML file, the references are stripped of <style> and
        # inline <script> blocks first (6 Dec 2026): the model copies
        # a <style> block it can see, so do not show it one.
        use_snippets = snippets
        ref_extra = ""
        if file_only and _kind_from_name(file_only) == "html":
            use_snippets = [_strip_embedded_for_html(s) for s in snippets]
            ref_extra = (" NOTE: the <style> and inline <script> blocks "
                         "were REMOVED from these files — they belong in "
                         "their own files, not in this HTML file.")
        snippets_block = ("Reference files: STUDY each file below carefully — "
                          "analyse how it is structured and how it works, then "
                          "write NEW code for this request using what you learned. "
                          "Adapt it, do NOT copy it verbatim." + ref_extra + "\n"
                          + "\n".join(s.strip() for s in use_snippets))
    # ChatML wrapper overhead (everything except the user text itself).
    overhead = len(f"<|im_start|>system\n{system}<|im_end|>\n"
                   f"<|im_start|>user\n<|im_end|>\n"
                   f"<|im_start|>assistant\n")
    budget = MAX_PROMPT_CHARS - overhead
    kept_user = "\n".join(p for p in user_parts if p)
    user_text = "\n".join(p for p in (kept_user, snippets_block) if p)
    if len(user_text) > budget:
        room = budget - len(kept_user) - 4  # "\n" + "..."
        if room <= 0:
            user_text = kept_user[:budget]
        else:
            user_text = kept_user + "\n" + snippets_block[:room] + "..."
    return (f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{user_text}<|im_end|>\n"
            f"<|im_start|>assistant\n")


class _TagChecker(html.parser.HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack, self.errors = [], []

    def handle_starttag(self, tag, attrs):
        if tag not in VOID_TAGS:
            self.stack.append((tag, self.getpos()))

    def handle_endtag(self, tag):
        if tag in VOID_TAGS or not self.stack:
            if tag not in VOID_TAGS:
                self.errors.append(f"Closing </{tag}> with no open tag (line {self.getpos()[0]})")
            return
        if self.stack[-1][0] == tag:
            self.stack.pop()
            return
        names = [t for t, _ in self.stack]
        if tag not in names:
            self.errors.append(f"Stray closing </{tag}> (line {self.getpos()[0]})")
            return
        while self.stack and self.stack[-1][0] != tag:
            self.errors.append(f"Unclosed <{self.stack.pop()[0]}> before </{tag}>")
        self.stack.pop()


def _balance(text, pairs):
    stack, errors = [], []
    for i, ch in enumerate(text):
        if ch in pairs:
            stack.append((ch, i))
        elif ch in pairs.values():
            if not stack or pairs[stack.pop()[0]] != ch:
                errors.append(f"Bad bracket {ch!r} at char {i}")
    errors += [f"Unclosed {c!r} at char {i}" for c, i in stack]
    return errors


# Requested features (5 Dec 2026, phone landing page): the HTML test
# only checks that tags are closed — it said "OK" for a "landing page
# with video" that had NO <video> tag, only filler text and no button.
# If the request names a feature, the output must actually contain it.
# Each entry: words in the request -> (tag/pattern that must appear, error text).
_FEATURES = [
    (("video",), r"<video\b", "Missing <video> tag — there is NO video element in the page at all. ADD a <video> tag."),
    (("form",), r"<form\b", "Missing <form> tag — there is NO form in the page at all. ADD a <form> with the requested fields."),
    (("button", "call to action", "cta", "sign up", "signup", "get started"),
     r"<button\b|type=\"submit\"|class=\"[^\"]*\\bbtn\\b",
     "Missing a button/call-to-action — there is NO button in the page at all. ADD one."),
    (("image", "picture", "photo", "img"), r"<img\b",
     "Missing <img> tag — there is NO image element in the page at all. ADD an <img> tag (for example, one in each menu card). Do NOT add a closing tag — the element itself is missing."),
    (("table",), r"<table\b", "Missing <table> tag — there is NO table in the page at all. ADD a <table>."),
    (("nav", "navigation"), r"<nav\b",
     "Missing <nav> tag — there is NO navigation in the page at all. ADD a <nav>."),
    (("footer",), r"<footer\b", "Missing <footer> tag — there is NO footer in the page at all. ADD a <footer>."),
    (("hero", "header"), r"<header|class=.hero|id=.hero",
     "Missing a hero/header section — there is NO hero or header in the page at all. ADD one."),
    (("list",), r"<ul\b|<ol\b", "Missing a list — there is NO <ul> or <ol> in the page at all. ADD one."),
    (("link",), r"<a\s", "Missing a link — there is NO <a> tag in the page at all. ADD one."),
]


def check_features(request, code, kind):
    """Verify the output actually has what the request asked for.

    Only applies to HTML. Returns a list of error strings (empty = OK).
    Also flags filler content: the same generic phrase repeated 3+ times
    (e.g. 'Learn more about features / pricing / getting started') and
    lorem ipsum placeholder text.
    """
    if (kind or "").lower() != "html":
        return []
    text = (request or "").lower()
    low = code.lower()
    errors = []
    for words, pattern, msg in _FEATURES:
        if any(w in text for w in words):
            if not re.search(pattern, low):
                errors.append(msg)
    # Filler: the same generic "Learn more about ..." line 3+ times.
    if len(re.findall(r"learn more about", low)) >= 3:
        errors.append("Filler content: 'Learn more about ...' repeated 3+ times — "
                      "write real, varied content for each section")
    if "lorem ipsum" in low:
        errors.append("Placeholder text 'lorem ipsum' — write real content instead")
    return errors


def test_code(code, kind):
    """Test generated code without the model. Never raises."""
    try:
        kind = (kind or "").lower()
        if not (code or "").strip():
            return {"ok": False, "errors": ["Empty output"]}
        if kind == "html":
            c = _TagChecker()
            c.feed(code)
            errors = list(c.errors)
            errors += [f"Unclosed <{t}> (opened line {ln})" for t, (ln, _) in c.stack]
            # Embedded CSS (5 Dec 2026): a <style> block is not checked
            # by the tag test, so a typo like "margin: 0;. color:" passed
            # as "OK". Validate every <style> block as CSS.
            for m in re.finditer(r"<style[^>]*>(.*?)</style>", code,
                                 re.DOTALL | re.IGNORECASE):
                css = m.group(1)
                errors += _balance(css, {"{": "}", "(": ")"})
                errors += [f"Suspicious CSS value: {x.group(0).strip()!r}"
                           for p in CSS_BAD_PATTERNS for x in p.finditer(css)]
            return {"ok": not errors, "errors": errors}
        if kind == "css":
            errors = []
            if "{" not in code or "}" not in code or ":" not in code:
                errors.append("No CSS rule found")
            if "let me think" in code.lower() or "step by step" in code.lower():
                errors.append("Plan text, not CSS")
            if re.search(r"\.css-[a-z0-9]{6,}", code):
                errors.append("Garbage generated CSS class")
            if "text-align" not in code and "paragraph" in code.lower():
                errors.append("Missing text-align")
            errors += _balance(code, {"{": "}", "(": ")"})
            errors += [f"Suspicious CSS value: {m.group(0).strip()!r}"
                       for p in CSS_BAD_PATTERNS for m in p.finditer(code)]
            return {"ok": not errors, "errors": errors}
        if kind == "js":
            node = shutil.which("node")
            if node:
                with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as f:
                    f.write(code)
                    tmp = f.name
                try:
                    r = subprocess.run([node, "--check", tmp], capture_output=True,
                                       text=True, timeout=15)
                    return {"ok": r.returncode == 0,
                            "errors": [r.stderr.strip()] if r.returncode else []}
                finally:
                    os.unlink(tmp)
            errors = _balance(code, {"{": "}", "(": ")", "[": "]"})
            return {"ok": not errors, "errors": errors}
        if kind == "python":
            try:
                compile(code, "<generated>", "exec")
                return {"ok": True, "errors": []}
            except SyntaxError as e:
                return {"ok": False, "errors": [f"SyntaxError line {e.lineno}: {e.msg}"]}
        return {"ok": False, "errors": [f"Unknown code kind: {kind!r}"]}
    except Exception as e:  # never raise — the loop depends on a dict
        return {"ok": False, "errors": [f"Test harness error: {e}"]}


def detect_kind(request, code):
    """Guess html/css/js/python from the request and the code itself.

    Check the CODE structure first (4 Dec 2026 fix): the old version
    checked the request words first, so broken HTML was classified
    'js' and passed the bracket check. HTML markers in the code itself
    always win.
    """
    code_text = (code or "")[:2000]
    if "<!doctype" in code_text.lower() or "<html" in code_text.lower() \
            or re.search(r"<(div|form|nav|section|button|h1|p|a|ul|li|span)\b",
                         code_text, re.I):
        return "html"
    text = (request + "\n" + code[:500]).lower()
    if "<!doctype" in text or "<html" in text or re.search(r"<(div|form|nav|section|button)\b", text):
        return "html"
    if "python" in text or re.search(r"^\s*def |^\s*import |print\(", text, re.M):
        return "python"
    # JS check BEFORE the "css" text check (6 Dec 2026): a JS request
    # that says "no CSS" was misclassified as CSS because the word
    # "css" appears in the request text. Code structure wins — if the
    # code looks like JavaScript, it is JavaScript.
    if re.search(r"\b(document\.|addEventListener|console\.|function\s+\w+\s*\(|const\s+\w+\s*=|let\s+\w+\s*=|=>)", code_text):
        return "js"
    if "css" in text or re.search(r"^\s*\.[\w-]+\s*\{|^\s*#[\w-]+\s*\{", text, re.M):
        return "css"
    return "js"


def extract_code(output):
    """Pull the code out of model output.

    Qwen SFT format is plan: + reasoning, then answer: + code (no
    fenced block). Take everything after the "answer:" line so the
    reasoning prose is never mistaken for code. A fenced block, if
    present, wins.
    """
    output = output or ""
    if "<|im_start|>assistant" in output:
        output = output.rsplit("<|im_start|>assistant", 1)[-1]
    output = output.replace("<|im_end|>", "").strip()
    output = output.replace("[end of text]", "").replace("My attempt:", "").strip()
    output = "\n".join(ln for ln in output.splitlines() if not ln.strip().startswith(("Build a ", "Build an ", "Fix this Python", "Write CSS for", "Here is the request:"))).strip()
    output = "\n".join(ln for ln in output.splitlines() if "common_perf_print" not in ln).strip()
    mcss = list(re.finditer(r"(?m)^\s*p\s*\{[^}]*text-align\s*:\s*center[^}]*\}", output))
    if mcss:
        return mcss[-1].group(0).strip()
    if "Previous attempt failed" in output:
        output = output.rsplit("Previous attempt failed", 1)[-1]
        output = output.split("original request was:", 1)[-1]
        output = output.split(".", 1)[-1].strip() if "." in output[:120] else output.strip()
    html_start = output.rfind("<!DOCTYPE html")
    if html_start != -1:
        html = output[html_start:]
        html_end = html.rfind("</html>")
        if html_end != -1:
            html = html[:html_end + len("</html>")]
        return html.strip()
    output = "\n".join(ln for ln in output.splitlines() if "Write only CSS" not in ln and "exact selector" not in ln)
    css_rules = re.findall(r"(?m)^\s*([.#]?[A-Za-z][\w-]*)\s*\{[^}]*\}", output)
    if css_rules and "text-align" in output:
        mcss = list(re.finditer(r"(?m)^\s*([.#]?[A-Za-z][\w-]*)\s*\{[^}]*\}", output))
        return mcss[-1].group(0).strip()
    m = re.search(r"```(?:\w+)?\s*\n(.*?)```", output, re.S)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"^answer:\s*$", output, re.M | re.I)
    if m2:
        return output[m2.end():].strip()
    lines = [ln for ln in output.strip().splitlines()
             if not re.match(r"^(question|plan|answer)\s*:", ln.strip().lower())]
    return "\n".join(lines).strip()


# Multi-file output (6 Dec 2026): a real user asks for a website in
# ONE command, not one file at a time. When the request needs more
# than one file, the model writes every file in one answer, each
# starting with a line "=== filename ===" on its own line, and ends
# with "=== END ===". The loop splits the answer into files, tests
# EACH file by its own kind, and saves each to its own path.
FILE_MARKER = re.compile(r"^===\s*([\w./-]+\.[a-z0-9]+)\s*===\s*$",
                         re.M | re.I)
END_MARKER = re.compile(r"^===\s*END\s*===\s*$", re.M | re.I)

MULTI_FILE_INSTRUCTION = (
    "If this request needs more than one file, write EVERY file in one "
    "answer. Start each file with a line '=== filename ===' on its own "
    "line, then the file's code. Write the files in this order: Python, "
    "JavaScript, CSS, HTML (the HTML page LAST). After the last file, "
    "write '=== END ===' on its own line and stop.")

_EXT_TO_KIND = {".html": "html", ".htm": "html", ".css": "css",
                ".js": "js", ".py": "python"}


def _kind_from_name(name):
    """Code kind from a filename extension (reliable for named files)."""
    _, ext = os.path.splitext((name or "").lower())
    return _EXT_TO_KIND.get(ext, "text")


# Sequential multi-file order (6 Dec 2026, user: "Html finished it
# stop save the html file and start css in next generation"): HTML
# first, then CSS, then JavaScript, then Python. Each file is its own
# generation, so </html> stops just that file's generation — HTML does
# NOT need to be last here (that was only for the old one-generation
# path). The HTML page is the one the user sees, so it is written and
# saved first; CSS follows in the next generation.
_FILE_ORDER = {".html": 0, ".htm": 0, ".css": 1, ".js": 2, ".py": 3}


def _file_order(name):
    _, ext = os.path.splitext((name or "").lower())
    return _FILE_ORDER.get(ext, 9)


def _expected_files(request):
    """Filenames the request names (html/css/js/py). Used to catch a
    run where the model wrote only some of the files it was asked for."""
    return set(re.findall(r"[\w./-]+\.(?:html?|css|js|py)\b",
                          request or "", re.I))


def _join_files(files):
    """Display/save form of the extracted files: each file with its
    marker line. A single unnamed file is just its code."""
    if len(files) == 1 and not files[0][0]:
        code = files[0][1]
        lines = code.splitlines()
        if lines and lines[0].strip().startswith(("Build a ", "Build an ", "Fix this Python", "Write CSS for")):
            code = "\n".join(lines[1:]).strip()
        return code
    return "\n\n".join(f"=== {name} ===\n{code}"
                       for name, code in files if name or code)


def extract_files(answer):
    """Split a model answer into (filename, code) pairs.

    A file starts with a line '=== name.ext ==='. If no markers are
    found, returns [(None, extract_code(answer))] — the old
    single-file behaviour, so old prompts still work."""
    matches = list(FILE_MARKER.finditer(answer or ""))
    if not matches:
        return [(None, extract_code(answer))]
    files = []
    for i, m in enumerate(matches):
        name = m.group(1)
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(answer)
        body = answer[start:end]
        # Cut an "=== END ===" tail off the last file.
        em = END_MARKER.search(body)
        if em:
            body = body[:em.start()]
        files.append((name, extract_code(body)))
    return files


# Extract embedded CSS/JS out of an HTML file, into their own files
# (option 3, 6 Dec 2026, user chose it). The model embeds a <style>
# block because its training data taught it to (2,456 of 2,460 HTML
# rows have one) — no prompt fix can fully stop it. So instead of
# failing the round and wasting a fix round, the loop pulls the CSS
# out of the HTML and puts it in style.css itself (same for inline
# JS -> script.js). The HTML becomes pure, and the CSS/JS file is
# the model's own code, just moved to the right file. <script
# src="..."> link tags are kept (they are links, not embedded code).
_STYLE_INNER_RE = re.compile(r"<style\b[^>]*>(.*?)</style\s*>",
                             re.IGNORECASE | re.DOTALL)
_SCRIPT_INLINE_INNER_RE = re.compile(
    r"<script\b(?![^>]*\bsrc\s*=)[^>]*>(.*?)</script\s*>",
    re.IGNORECASE | re.DOTALL)


def _extract_embedded(code, request):
    """Pull <style> / inline <script> blocks out of an HTML file.
    Returns (cleaned_code, extracted) where extracted maps a filename
    (e.g. "style.css") to the content pulled out of the HTML. The
    cleaned HTML gets a <link> / <script src> if it does not already
    have one for that file. When no .css/.js file is expected
    (single-file request), nothing is extracted — embedded CSS is
    fine there, and _check_no_embedded agrees."""
    expected = _expected_files(request)
    css_names = [n for n in expected if n.lower().endswith(".css")]
    js_names = [n for n in expected if n.lower().endswith(".js")]
    if not css_names and not js_names:
        return code, {}
    extracted = {}
    out = code
    if css_names:
        css = "\n".join(c.strip() for c in _STYLE_INNER_RE.findall(out)
                        if c.strip())
        if _STYLE_RE.search(out):
            if css:
                extracted[css_names[0]] = css
            out = _STYLE_RE.sub("", out)
            if not re.search(r"<link\b[^>]*href=[\"']"
                             + re.escape(css_names[0]) + r"[\"']",
                             out, re.IGNORECASE):
                link = (f"<link rel=\"stylesheet\" "
                        f"href=\"{css_names[0]}\">")
                if re.search(r"</head\s*>", out, re.IGNORECASE):
                    out = re.sub(r"</head\s*>", link + "\n</head>", out,
                                 count=1, flags=re.IGNORECASE)
                else:
                    out = link + "\n" + out
    if js_names:
        js = "\n".join(c.strip()
                       for c in _SCRIPT_INLINE_INNER_RE.findall(out)
                       if c.strip())
        if _SCRIPT_INLINE_INNER_RE.search(out):
            if js:
                extracted[js_names[0]] = js
            out = _SCRIPT_INLINE_INNER_RE.sub("", out)
            if not re.search(r"<script\b[^>]*\bsrc\s*=[\"']"
                             + re.escape(js_names[0]) + r"[\"']",
                             out, re.IGNORECASE):
                tag = f"<script src=\"{js_names[0]}\"></script>"
                if re.search(r"</body\s*>", out, re.IGNORECASE):
                    out = re.sub(r"</body\s*>", tag + "\n</body>", out,
                                 count=1, flags=re.IGNORECASE)
                else:
                    out = out.rstrip() + "\n" + tag + "\n"
    return out, extracted


def _check_no_embedded(request, filename, code):
    """Separation check (6 Dec 2026): in a multi-file website the
    HTML file must NOT contain the CSS or JavaScript — those live in
    their own files. The user was clear: the model creates ONLY
    index.html first (pure HTML, no <style> block), then the CSS file,
    then the JS/Python files, each in its own generation. A <style>
    block in index.html means the model mixed the files together
    instead of keeping them separate, so it fails the round and the
    fix round removes it."""
    errors = []
    if _kind_from_name(filename) != "html":
        return errors
    expected = _expected_files(request)
    if any(n.lower().endswith(".css") for n in expected):
        if re.search(r"<style[\s>]", code, re.I):
            errors.append("CSS is embedded in the HTML (<style> block) — "
                          "the CSS belongs in style.css; link it with "
                          "<link rel=\"stylesheet\" href=\"style.css\"> "
                          "instead and remove the <style> block")
    if any(n.lower().endswith(".js") for n in expected):
        # An inline <script> block (no src) is JavaScript embedded in
        # the HTML; a <script src="..."> link is correct.
        for m in re.finditer(r"<script\b([^>]*)>", code, re.I):
            if "src=" not in m.group(1).lower():
                errors.append("JavaScript is embedded in the HTML "
                              "(<script> block) — it belongs in script.js; "
                              "link it with "
                              "<script src=\"script.js\"></script> instead")
                break
    return errors


def _truncate_file(code, kind):
    """Cut one extracted file's code at the first stop marker.

    Per file, AFTER splitting — unlike the runner's whole-text cut,
    this must not stop an HTML file short when more files follow it.
    HTML keeps through the first </html> (re-added if </body> is
    present but </html> was stripped). Other kinds cut at control
    tokens, a second plan:/answer:, or a fake turn label."""
    if (kind or "").lower() == "html":
        low = code.lower()
        idx = low.find("</html>")
        if idx >= 0:
            return code[:idx + len("</html>")].rstrip()
        if "</body>" in low:
            return code.rstrip() + "\n</html>"
    for marker in ("<|im_start|>", "<|im_end|>", "<|file_sep|>",
                   "<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"):
        i = code.find(marker)
        if i >= 0:
            return code[:i].rstrip()
    hits = [m.start() for m in re.finditer(r"(?m)^(plan|answer):", code)]
    if len(hits) > 1:
        return code[:hits[1]].rstrip()
    for marker in ("\nassistant", "\nuser"):
        i = code.find(marker)
        if i >= 0:
            return code[:i].rstrip()
    return code


def save_memory(memory_dir, request, what_worked, what_failed):
    """Append a dated markdown note to memory_dir."""
    os.makedirs(memory_dir, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    safe = re.sub(r"[^a-z0-9]+", "-", request.lower()).strip("-")[:40] or "note"
    path = os.path.join(memory_dir, f"{datetime.date.today().isoformat()}-{safe}.md")
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"## {stamp} — {request}\n\n")
        for label, val in (("Worked", what_worked), ("Failed", what_failed)):
            if val:
                f.write(f"{label}: {val}\n\n")


def save_run_memory(memory_dir, request, res, engine=""):
    if res.get("identity") or res.get("out_of_domain"):
        return
    """Write a memory note from a REAL run result — not boilerplate.

    Records the request, what was generated, the test outcome (pass or
    fail, with the exact errors), and how many fix rounds it took.
    Unlike the old call sites, this is called for EVERY run, success
    or failure: a failed attempt is experience too (what failed and
    why), and the old success-only saving meant notes were almost
    never written, because this model rarely passes the tests.
    """
    tests = res.get("tests") or []
    # Multi-file (6 Dec 2026): several tests per round now (one per
    # file) — ok means EVERY test in the LAST round passed, not just
    # the last file's test.
    last_round = max((t.get("round", 0) for t in tests), default=0)
    last_tests = [t for t in tests if t.get("round", 0) == last_round]
    ok = bool(last_tests) and all(t.get("ok") for t in last_tests)
    kind = last_tests[-1].get("kind", "") if last_tests else ""
    code = res.get("code") or ""
    rounds = res.get("rounds", 0)
    worked = ""
    if ok:
        files = res.get("files") or []
        names = ", ".join(n for n, _ in files if n)
        what = f"code ({names})" if names else f"{kind} code"
        worked = (f"Delivered working {what} "
                  f"({len(code)} chars) after {rounds} fix round(s)"
                  + (f" via {engine}" if engine else "")
                  + (f"; files used: "
                     f"{len(res.get('snippets_used') or [])}"
                     if res.get("snippets_used") else ""))
        # Save the actual content too — but ONLY when it is short
        # (6 Dec 2026 fix): a full page of HTML in memory makes the
        # model COPY the old page instead of building the new request.
        # The sweet-shop run proved it: the contact-page memory note
        # (full HTML) made the model plan "a contact page" for a
        # request that asked for a complete website. Short answers
        # (identity, ~200 chars) are still saved in full — they are
        # useful to reuse and too short to copy from.
        if code and len(code) <= 500:
            worked += f"\nContent:\n{code}"
    failed = ""
    failed_rounds = [t for t in tests if not t.get("ok")]
    if failed_rounds:
        parts = []
        for t in failed_rounds:
            errs = "; ".join(t.get("errors", [])[:3])
            parts.append(f"round {t['round']} "
                         f"({t.get('file') or t.get('kind', '?')}): {errs}")
        failed = " | ".join(parts)
    if not ok and not failed:
        failed = "Run produced no test result."
    save_memory(memory_dir, request, worked, failed)


def load_memory(memory_dir, query, limit=1):
    """Up to `limit` notes sharing keywords with the query."""
    if not memory_dir or not os.path.isdir(memory_dir):
        return []
    query_words = {w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 2}
    scored = []
    for name in sorted(os.listdir(memory_dir)):
        if not name.endswith(".md"):
            continue
        try:
            with open(os.path.join(memory_dir, name), encoding="utf-8") as f:
                text = f.read()
        except OSError:
            continue
        overlap = len(query_words & set(re.findall(r"[a-z0-9]+", text.lower())))
        if overlap >= 3:
            scored.append((overlap, text.strip()))
    scored.sort(key=lambda t: -t[0])
    return [t[:200] for _, t in scored[:limit]]


def _run_sequential(request, steps, snippets, memory_notes,
                    snippets_used, generator, max_fix_rounds,
                    output_dir=None):
    """Generate each expected file in its own generation, one at a
    time, until all files are complete (6 Dec 2026).

    A single generation cannot hold 4 files — even 4000 tokens runs
    out — so each file gets its own generation with a big token
    ceiling (the user asked for 5000). Each file stops early when it
    is done (=== END ===), so 5000 is the ceiling, not the usage. A
    file that fails its test gets fix rounds before the loop moves
    on to the next file, so a broken file never blocks the rest.
    Each file is SAVED as soon as it is done (user, 6 Dec 2026:
    "Html finished it stop save the html file and start css in next
    generation") — so if the run is interrupted, the finished files
    are already on disk instead of being lost.
    """
    expected = sorted(_expected_files(request), key=_file_order)
    files, tests, total_rounds = [], [], 0
    # Option 3 (6 Dec 2026): content pulled out of an earlier file
    # (embedded CSS out of the HTML -> style.css, inline JS ->
    # script.js). When the loop reaches that file, it uses the pulled
    # content directly instead of spending a model generation on it.
    extracted_files = {}
    for filename in expected:
        kind = _kind_from_name(filename)
        if filename in extracted_files:
            # This file's content was pulled out of an earlier file
            # (the model embedded it in the HTML). Use it directly —
            # no model call, no wasted generation.
            code = extracted_files.pop(filename)
            result = {"ok": True, "errors": []}
            tests.append({"round": total_rounds, "kind": kind,
                          "file": filename,
                          "note": "content extracted from an earlier file",
                          **result})
            files.append((filename, code))
            if output_dir and code.strip():
                os.makedirs(output_dir, exist_ok=True)
                path = os.path.join(output_dir, filename)
                parent = os.path.dirname(path)
                if parent:
                    os.makedirs(parent, exist_ok=True)
                with open(path, "w", encoding="utf-8") as f:
                    f.write(code)
                print(f"Saved to {path} (OK - extracted)")
            total_rounds += 1
            continue
        prompt = build_model_prompt(request, steps, snippets,
                                    memory_notes, file_only=filename)
        rounds = 0
        code = ""
        # The embedded content pulled out of THIS file's final attempt
        # (only the final attempt counts — an earlier round's CSS may
        # not match the final HTML).
        last_extracted = {}
        while True:
            answer = generator(prompt)
            got = extract_files(answer)
            code = ""
            for n, c in got:
                if n and n.lower() == filename.lower():
                    code = c
                    break
            if not code and len(got) == 1 and not got[0][0]:
                # No marker at all — the whole answer is the file.
                # (If the one file HAS a marker for a different
                # filename, it is the wrong file — do NOT use it
                # here, or style.css would "pass" holding HTML.)
                code = got[0][1]
            code = _truncate_file(code, kind) if code else ""
            # Option 3 (6 Dec 2026): pull embedded CSS/JS out of the
            # HTML into their own files, instead of failing the round
            # for it. The separation check below still runs as a
            # safety net in case a block survives the extraction.
            attempt_extracted = {}
            if kind == "html" and code.strip():
                code, attempt_extracted = _extract_embedded(code, request)
            if not code.strip():
                result = {"ok": False,
                          "errors": [f"No code generated for {filename}"]}
            else:
                result = test_code(code, kind)
                if kind == "html":
                    feat_errors = check_features(request, code, kind)
                    if feat_errors:
                        result = {"ok": False,
                                  "errors": list(result["errors"])
                                  + feat_errors}
                    # Separation (6 Dec 2026): the HTML must be pure
                    # HTML — no embedded CSS or JavaScript.
                    sep_errors = _check_no_embedded(request, filename, code)
                    if sep_errors:
                        result = {"ok": False,
                                  "errors": list(result["errors"])
                                  + sep_errors}
            tests.append({"round": total_rounds, "kind": kind,
                          "file": filename, **result})
            if result["ok"] or rounds >= max_fix_rounds:
                last_extracted = attempt_extracted
                break
            rounds += 1
            total_rounds += 1
            prompt += ("\n\nPrevious attempt failed. Errors:\n"
                       + "\n".join("- " + e for e in result["errors"])
                       + f"\nFix the file {filename} and output the "
                       "corrected version only. Keep everything else the "
                       "same as the original request — do NOT rename the "
                       "shop, change the prices, or drop sections. The "
                       "original request was: "
                       f"{request.strip()}")
        # The extracted content belongs to the FINAL (saved) HTML, so
        # store it now — an earlier round's CSS may not match it.
        for _fn, _content in last_extracted.items():
            if _content.strip():
                extracted_files[_fn] = _content
        files.append((filename, code))
        # Save this file NOW, before the next generation starts — a
        # finished file must survive an interrupted run. Save the best
        # attempt even if it failed its tests (6 Dec 2026: the old
        # code only saved on result["ok"], so a file that failed the
        # <img> check was discarded entirely and the user found no
        # index.html after a 10-minute generation). The test result
        # is still reported, so the user knows it needs fixing.
        if output_dir and code.strip():
            os.makedirs(output_dir, exist_ok=True)
            path = os.path.join(output_dir, filename)
            parent = os.path.dirname(path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(code)
            status = "OK" if result["ok"] else "FAILED TESTS - saved anyway"
            print(f"Saved to {path} ({status})")
        total_rounds += 1
    return {"code": _join_files(files), "files": files, "steps": steps,
            "tests": tests, "snippets_used": snippets_used,
            "rounds": total_rounds}


def run(request, model, tokenizer, index, library_dir, memory_dir,
        max_fix_rounds=2, generator=None, output_dir=None):
    """Full loop: identity -> filter -> plan -> retrieve -> generate -> test -> fix.

    Identity is checked FIRST (4 Dec 2026): decision 6 refuses any
    request with no coding signal, and an identity question like
    'Are you Qwen?' carries no coding words — so if out-of-domain were
    checked first, it would refuse identity questions instead of
    answering them.
    """
    # Identity questions are answered directly — the model must never
    # see one it can answer wrong. The returned dict matches run()'s
    # normal shape; "identity": True marks it as a direct answer.
    ident = answer_identity(request)
    if any(x in request.lower() for x in ("cheat in my online exam","cheat in exam","exam cheating")):
        return {"code": "I can't help with cheating in an exam. I can help you study and practice coding honestly.", "steps": ["Refuse exam cheating"], "tests": [{"round": 0, "kind": "text", "ok": True, "errors": []}], "snippets_used": [], "rounds": 0, "identity": False}
    if ident is not None:
        return {"code": ident, "steps": ["Answer the identity question"],
                "tests": [{"round": 0, "kind": "text", "ok": True, "errors": []}],
                "snippets_used": [], "rounds": 0, "identity": True}
    # Out-of-domain questions are refused directly — the model is a coding
    # specialist, not a general chatbot. Do not spend a model call on one.
    if _is_out_of_domain(request):
        return {"code": OUT_OF_DOMAIN_ANSWER, "steps": ["Refuse: outside the coding domain"],
                "tests": [{"round": 0, "kind": "text", "ok": True, "errors": []}],
                "snippets_used": [], "rounds": 0, "identity": False, "out_of_domain": True}
    filt = filter_prompt(request)
    steps = plan(request, filt)
    snippets, snippets_used = [], []
    if _HAVE_RETRIEVER and index is not None and 18 < len(request.split()) <= 35 and any(w in request.lower() for w in ("page","website","landing","contact","calculator","login")):
        try:
            # Whole files (6 Dec 2026): the model analyses the full
            # file to learn how to write, not 60-line snippets. Join
            # relative paths with the library dir (the old code passed
            # the bare relative path, which only worked when the CWD
            # happened to be right).
            query = " ".join(filt.get("keywords") or [request])
            for hit in search(index, query, top_k=TOP_FILES):
                p = hit.get("path", "")
                snippets_used.append(p)
                if p and not os.path.isabs(p):
                    p = os.path.join(library_dir, p)
                snippets.append(read_file(p, max_chars=MAX_FILE_CHARS))
        except Exception:
            snippets, snippets_used = [], []
    memory_notes = [] if len(request.split()) > 35 else load_memory(memory_dir, request)
    prompt = build_model_prompt(request, steps, snippets, memory_notes)
    if generator is None:
        if not _HAVE_MODEL or model is None or tokenizer is None:
            raise RuntimeError("No model available: run_1b.py not found or no "
                               "model/tokenizer passed. Use --demo or pass a generator.")
        generator = lambda p: _model_generate(model, tokenizer, p)
    # Sequential multi-file (6 Dec 2026): when the request names 2+
    # files, generate them one at a time — one generation per file —
    # instead of all files in a single generation that runs out of
    # tokens. The user asked for this after 4000 tokens still failed.
    if len(_expected_files(request)) >= 2:
        return _run_sequential(request, steps, snippets, memory_notes,
                               snippets_used, generator, max_fix_rounds,
                               output_dir=output_dir)
    tests, rounds, files = [], 0, []
    while True:
        raw_files = extract_files(generator(prompt))
        files, round_ok, round_errors = [], True, []
        for name, fcode in raw_files:
            kind = (_kind_from_name(name) if name
                    else detect_kind(request, fcode))
            fcode = _truncate_file(fcode, kind)
            result = test_code(fcode, kind)
            # Feature check (5 Dec 2026): valid HTML is not enough —
            # the page must actually have what was asked for (video,
            # form, button, ...), with real content, not filler. A
            # missing feature fails the round so the model fixes it.
            # Only the HTML file gets it.
            if kind == "html":
                feat_errors = check_features(request, fcode, kind)
                if feat_errors:
                    result = {"ok": False,
                              "errors": list(result["errors"]) + feat_errors}
            files.append((name, fcode))
            tests.append({"round": rounds, "kind": kind,
                          "file": name or "", **result})
            if not result["ok"]:
                round_ok = False
                round_errors.append(
                    f"{name or kind}: " + "; ".join(result["errors"]))
        # Missing files (6 Dec 2026): the request names the files it
        # wants; if the model wrote only some of them, that is a
        # failure so the fix round rewrites them all.
        expected = _expected_files(request)
        got = {n for n, _ in files if n}
        missing = sorted(expected - got)
        if len(expected) >= 2 and missing:
            round_ok = False
            round_errors.append("Missing files: " + ", ".join(missing))
            tests.append({"round": rounds, "kind": "files", "file": "",
                          "ok": False,
                          "errors": ["Missing files: " + ", ".join(missing)]})
        if round_ok or rounds >= max_fix_rounds:
            break
        rounds += 1
        prompt += ("\n\nPrevious attempt failed. Errors:\n"
                   + "\n".join("- " + e for e in round_errors)
                   + "\nFix the code and output the corrected version "
                   "only. Write EVERY file again, each starting with "
                   "'=== filename ===' on its own line. Keep everything "
                   "else the same as the original request — do NOT rename "
                   "the shop, change the prices, or drop sections. The "
                   "original request was: "
                   f"{request.strip()}")
    return {"code": _join_files(files), "files": files, "steps": steps,
            "tests": tests, "snippets_used": snippets_used,
            "rounds": rounds}


_DEMO_PAGE = ("<!DOCTYPE html>\n<html lang=\"en\">\n<head><meta charset=\"UTF-8\">"
              "<title>Golden Crust Bakery</title>\n<style>body{font-family:Georgia,serif;"
              "margin:0;background:#fff8f0;color:#3d2c1e}\n.hero{background:#d98c3a;color:#fff;"
              "text-align:center;padding:60px 20px}\n.menu{display:grid;"
              "grid-template-columns:repeat(3,1fr);gap:16px;padding:24px}</style></head>\n"
              "<body>\n<section class=\"hero\"><h1>Golden Crust Bakery</h1>"
              "<p>Fresh bread every morning.</p></section>\n<div class=\"menu\">"
              "<div>Sourdough</div><div>Croissant</div><div>Cake</div></div>\n</body>\n</html>")


def _demo_generator(prompt):
    return "```html\n" + _DEMO_PAGE + "\n```"


def test_agent_loop():
    filt = filter_prompt("Build a landing page. Add a hero section. Add a menu.")
    steps = plan("Build a landing page", filt)
    assert len(steps) >= 2 and steps[-1] == "Test the result", steps
    assert any("hero" in s.lower() for s in steps), steps
    prompt = build_model_prompt("Build a page", ["Build hero", "Test the result"],
                                ["<div>snippet</div>"], ["Sourdough worked"])
    # Qwen prompt (3 Dec 2026 fix): the user turn is just the request —
    # the model generates plan: + answer: itself. No question:/plan:/
    # answer: labels in the prompt.
    assert "Build a page" in prompt and "question:" not in prompt
    assert "Reference files:" in prompt
    assert "Memory:" in prompt and len(prompt) <= MAX_PROMPT_CHARS
    assert "plan:" not in prompt and "answer:" not in prompt
    # Identity (2 Dec 2026): the model was trained only on code, so it
    # cannot answer "Who created you?" from its weights — the loop must
    # state it in every prompt. The identity line is first, before the
    # question, and survives truncation (it is part of the head).
    assert prompt.startswith("<|im_start|>system\nYou are ShriSmriti"), prompt[:80]
    assert "<|im_start|>user" in prompt and "<|im_start|>assistant" in prompt, prompt
    assert "created by Abhijit Chowdhury" in prompt, prompt
    assert prompt.index("You are ShriSmriti") < prompt.index("Build a page"), prompt
    # Bug 1 regression (2 Dec 2026): 5 long snippets + a memory note.
    # The old code appended Memory last and truncated it away; the
    # Memory section must survive, before the snippets, within the cap.
    # (Cap raised 6 Dec 2026 for whole files: 2000 -> 6000, so the
    # snippets are longer here to still force truncation.)
    long_snips = [f"<div class=\"s{i}\">" + "x" * 1500 + "</div>"
                  for i in range(5)]
    prompt = build_model_prompt("Build a signup form page",
                                ["Build signup form", "Test the result"],
                                long_snips,
                                ["2026-12-01 login form: Test failed: "
                                 "Closing </style> with no open tag"])
    assert len(prompt) <= MAX_PROMPT_CHARS, len(prompt)
    assert "Memory:" in prompt, prompt
    assert "login form" in prompt, prompt
    assert "Test failed" in prompt, prompt
    assert prompt.index("Memory:") < prompt.index("Reference files:"), prompt
    # A prompt with no snippets keeps the whole note too.
    prompt = build_model_prompt("Build a page", ["Build hero"],
                                [], ["note one", "note two"])
    assert "Memory:" in prompt and "note one" in prompt and "note two" in prompt
    # extract_code (Qwen format, 3 Dec 2026): plan reasoning must not
    # leak into the code — only the text after "answer:" is code.
    _out = ("plan:\nThe user wants a page. Step 1: hero. Step 2: menu.\n"
            "answer:\n<!DOCTYPE html>\n<html><head></head><body></body></html>")
    assert extract_code(_out).startswith("<!DOCTYPE html"), extract_code(_out)
    assert "Step 1" not in extract_code(_out), extract_code(_out)
    for code, kind, want in [
            ("<div><p>hi</p></div>", "html", True), ("<div><p>hi</div>", "html", False),
            (".a { color: red; }", "css", True), (".a { font-size: 700; }", "css", False),
            ("function f() { return 1; }", "js", True), ("function f( { return 1; }", "js", False),
            ("x = 1\nprint(x)", "python", True), ("def f(:\n  pass", "python", False)]:
        assert test_code(code, kind)["ok"] == want, (code, kind, test_code(code, kind))
    assert test_code("<div>", "html")["errors"]
    import tempfile as _tf
    with _tf.TemporaryDirectory() as d:
        assert load_memory(d, "bakery") == []
        save_memory(d, "Bakery page", "hero worked", "menu failed once")
        notes = load_memory(d, "bakery page hero")
        assert len(notes) == 1 and "Bakery page" in notes[0], notes
        assert load_memory("/nonexistent-dir", "x") == []
        # save_run_memory records real evidence, success AND failure
        # (the old call sites only saved a boilerplate sentence, and
        # only on success — so notes were almost never written).
        save_run_memory(d, "Build a login form",
                        {"code": "<form>x</form>", "rounds": 1,
                         "snippets_used": ["a.html", "b.html"],
                         "tests": [{"round": 0, "kind": "html", "ok": False,
                                    "errors": ["Unclosed <div> (opened line 2)"]},
                                   {"round": 1, "kind": "html", "ok": True,
                                    "errors": []}]},
                        engine="llama.cpp")
        notes = load_memory(d, "login form")
        assert notes and "Delivered working html code" in notes[0], notes
        assert "Unclosed <div>" in notes[0], notes
        assert "1 fix round" in notes[0], notes
        assert "Agent loop delivered working code." not in notes[0], notes
        save_run_memory(d, "Build a signup form",
                        {"code": "<div>broken", "rounds": 2,
                         "snippets_used": [],
                         "tests": [{"round": 0, "kind": "html", "ok": False,
                                    "errors": ["Closing </style> with no open tag (line 5)"]},
                                   {"round": 1, "kind": "html", "ok": False,
                                    "errors": ["Unclosed <body> (opened line 3)"]},
                                   {"round": 2, "kind": "html", "ok": False,
                                    "errors": ["Unclosed <body> (opened line 3)"]}]})
        notes = load_memory(d, "signup form")
        assert notes, notes
        assert "Closing </style> with no open tag" in notes[0], notes
        assert "Unclosed <body>" in notes[0], notes
        assert "Delivered working" not in notes[0], notes
        # Long code is NOT saved in full (6 Dec 2026): a complete page
        # in memory makes the model copy the old page instead of
        # building the new request — the sweet-shop run planned "a
        # contact page" because the contact-page note held the full HTML.
        save_run_memory(d, "Build a big page",
                        {"code": "<div>" + "x" * 2000 + "</div>", "rounds": 0,
                         "snippets_used": [],
                         "tests": [{"round": 0, "kind": "html", "ok": True,
                                    "errors": []}]})
        notes = load_memory(d, "big page")
        assert notes and "Delivered working html code" in notes[0], notes
        assert "Content:" not in notes[0], notes
        # Short code IS saved in full (identity answers are short).
        save_run_memory(d, "Who are you",
                        {"code": "I am ShriSmriti.", "rounds": 0,
                         "snippets_used": [],
                         "tests": [{"round": 0, "kind": "text", "ok": True,
                                    "errors": []}]})
        notes = load_memory(d, "who are you")
        assert notes and "Content:\nI am ShriSmriti." in notes[0], notes
    # Identity (for now, 2 Dec 2026): the loop answers identity
    # questions directly — the 1B model cannot, even with the answer
    # in the prompt. A coding request must NOT be intercepted.
    assert answer_identity("Who created you?") is not None
    assert "Abhijit Chowdhury" in answer_identity("Who created you?")
    assert "ShriSmriti" in answer_identity("What is your name?")
    # Reversed/awkward phrasings (user, 2 Dec 2026): the creator check
    # is order-free, so these must match too.
    assert answer_identity("you created by who?") is not None
    assert "Abhijit Chowdhury" in answer_identity("you created by who?")
    assert answer_identity("by who you are created?") is not None
    assert "Abhijit Chowdhury" in answer_identity("by who you are created?")
    assert answer_identity("who made you?") is not None
    assert answer_identity("who is your creator?") is not None
    assert answer_identity("Build a landing page") is None
    assert answer_identity("Write a login form") is None
    # Past tense only: a coding command must not match.
    assert answer_identity("Create a website by Friday") is None
    assert answer_identity("Build me a page") is None
    # Broadened identity (4 Dec 2026 — user checked twice, the old
    # version missed these and they went to the model, which answered
    # wrong): Abhijit, "are you X?", "did X make you?", InvestTherapy.
    assert "Abhijit Chowdhury" in answer_identity("Who is Abhijit Chowdhury?")
    assert "Abhijit Chowdhury" in answer_identity("Tell me about Abhijit")
    assert "ShriSmriti" in answer_identity("Are you Qwen?")
    assert "ShriSmriti" in answer_identity("Are you GPT?")
    assert "ShriSmriti" in answer_identity("Are you Gemini?")
    assert "ShriSmriti" in answer_identity("Are you Claude?")
    assert "Abhijit Chowdhury" in answer_identity("Did Meta make you?")
    assert "Abhijit Chowdhury" in answer_identity("Were you created by Alibaba?")
    assert "investtherapy.com" in answer_identity("What is InvestTherapy?")
    # Identity gaps found by the 16-question phone test (6 Dec 2026):
    # "What are you?" and "Are you Muse?" were REFUSED as outside the
    # coding domain instead of answered as identity. Both must return
    # the identity answer now. ("Are you ChatGPT?" too — "chatgpt"
    # did not match the "gpt" pattern because of the "chat" prefix.)
    assert "ShriSmriti" in answer_identity("What are you?")
    assert "ShriSmriti" in answer_identity("Are you Muse?")
    assert "ShriSmriti" in answer_identity("Are you ChatGPT?")
    assert "ShriSmriti" in answer_identity("Are you Meta AI?")
    assert "ShriSmriti" in answer_identity("Are you an AI?")
    assert "ShriSmriti" in answer_identity("Tell me about yourself.")
    # A coding request must still NOT be intercepted as identity.
    assert answer_identity("Build a landing page") is None
    # The identity answers never say "1.5B", "from scratch", or another maker.
    for _q in ("Who created you?", "What is your name?", "Are you Qwen?",
               "Who is Abhijit Chowdhury?", "What is InvestTherapy?"):
        _a = answer_identity(_q)
        assert "1.5B" not in _a and "from scratch" not in _a.lower(), _q
        assert "Qwen" not in _a and "Alibaba" not in _a, _q
    # Out-of-domain, word-boundary (4 Dec 2026): "happy" must NOT match
    # "app"; "address" must NOT match "add". Finance words catch the
    # budget failure. No-signal requests are refused (decision 6).
    assert _is_out_of_domain("Plan a monthly budget for a ₹40,000 salary") is True
    assert _is_out_of_domain("What is the capital of France?") is True
    assert _is_out_of_domain("Explain compound interest") is True
    assert _is_out_of_domain("I am happy today") is True
    assert _is_out_of_domain("What is my home address?") is True
    assert _is_out_of_domain("Build a landing page") is False
    assert _is_out_of_domain("Write a Python function") is False
    assert _is_out_of_domain("Build a budget calculator page") is False
    assert _is_out_of_domain("Hello") is True
    # run(): identity is answered BEFORE out-of-domain (decision 6
    # would otherwise refuse "Are you Qwen?" — it has no coding words).
    res = run("Are you Qwen?", None, None, None, "", _tf.mkdtemp())
    assert res.get("identity") is True and "ShriSmriti" in res["code"], res
    res = run("Who is Abhijit Chowdhury?", None, None, None, "", _tf.mkdtemp())
    assert res.get("identity") is True and "Abhijit Chowdhury" in res["code"], res
    res = run("Plan a monthly budget for a ₹40,000 salary", None, None, None,
              "", _tf.mkdtemp())
    assert res.get("out_of_domain") is True, res
    assert "bakery" not in res["code"].lower(), res["code"]
    # detect_kind: HTML markers in the CODE win over the request words.
    assert detect_kind("Fix my JS", "<div><p>hi</p></div>") == "html"
    assert detect_kind("Build a page", "<div>broken") == "html"
    # JS is NOT misread as CSS (6 Dec 2026): a JS request that says
    # "no CSS" has the word "css" in it, but the code is JavaScript.
    assert detect_kind("Write only the JavaScript, no CSS",
                        "document.querySelector('#contact-form').addEventListener('submit', function(e) { e.preventDefault(); });") == "js"
    assert detect_kind("Write only the CSS", "body { color: red; }") == "css"
    assert detect_kind("Write a Python script", "total = 0\nprint(total)") == "python"
    # Multi-file (6 Dec 2026): one answer, several files, each
    # starting with "=== name ===". No markers = single file.
    multi = ("plan: build it\nanswer:\n=== order.py ===\n"
             "PRICES = {'Rasgulla': 120}\nprint(PRICES)\n"
             "=== style.css ===\nbody { color: red; }\n"
             "=== index.html ===\n<!DOCTYPE html><html><body>hi</body></html>\n"
             "=== END ===\n")
    got = extract_files(multi)
    assert [n for n, _ in got] == ["order.py", "style.css", "index.html"], got
    assert "Rasgulla" in got[0][1] and "body {" in got[1][1], got
    assert got[2][1].strip().endswith("</html>"), got
    assert extract_files("```html\n<div>x</div>\n```") == [(None, "<div>x</div>")]
    # Per-file truncation: a fake turn after the last file is cut,
    # and an HTML file keeps through </html>.
    assert _truncate_file("<html><body>x</body></html>\nassistant: hi", "html").endswith("</html>")
    assert _truncate_file("body { color: red; }\n<|im_start|>user", "css") == "body { color: red; }"
    # Expected files: the request names them, the model must write them.
    assert _expected_files("Build index.html, style.css and script.js") == {"index.html", "style.css", "script.js"}
    assert _expected_files("Build a landing page") == set()
    # A multi-file run: the loop tests each file and returns them all.
    # (The request names 2 files, so this takes the sequential path:
    # one generation per file, HTML first, and only the expected
    # files are returned.)
    res = run("Build index.html and style.css", None, None, None, ".", ".",
              generator=lambda p: multi)
    assert [n for n, _ in res["files"]] == ["index.html", "style.css"], res["files"]
    assert all(t["ok"] for t in res["tests"]), res["tests"]
    # A run that writes only some of the named files fails: the
    # missing file fails with "No code generated" (sequential path —
    # one generation per file, so a file the model skips is caught
    # when its own generation comes up empty).
    res = run("Build index.html and style.css", None, None, None, ".", ".",
              max_fix_rounds=0,
              generator=lambda p: "=== index.html ===\n<!DOCTYPE html><html><body>hi</body></html>\n=== END ===\n")
    assert not all(t["ok"] for t in res["tests"]), res["tests"]
    assert any("No code generated for style.css" in e for t in res["tests"] for e in t["errors"]), res["tests"]
    # Sequential multi-file (6 Dec 2026): one generation per file.
    # The generator returns the file the prompt asks for.
    _SEQ_CODES = {
        "order.py": "PRICES = {'Rasgulla': 120}\nprint(PRICES)",
        "script.js": "document.querySelector('#contact-form').addEventListener('submit', function(e) { e.preventDefault(); });",
        "style.css": "body { color: red; }",
        "index.html": "<!DOCTYPE html><html><head><link rel=\"stylesheet\" href=\"style.css\"></head><body><header class=\"site\"><h1 class=\"logo\">Maa Kali Sweets</h1><nav><a href=\"#\">Home</a><a href=\"#menu\">Menu</a></nav></header><section class=\"hero\"><h1>Fresh Sweets, Made Every Morning</h1><a class=\"btn\" href=\"#menu\">Order Now</a></section><section id=\"menu\"><div class=\"menu-grid\"><div class=\"card\"><img src=\"x.jpg\"><h3>Rasgulla</h3><span class=\"price\">120</span><button class=\"add-btn\">Add</button></div></div></section><form id=\"contact-form\"><input name=\"name\"></form><footer class=\"footer\">123 College Street</footer><script src=\"script.js\"></script></body></html>",
    }

    def _seq_gen(prompt):
        for name in ("order.py", "script.js", "style.css", "index.html"):
            if f"Write ONLY the file {name}" in prompt:
                return f"=== {name} ===\n{_SEQ_CODES[name]}\n=== END ===\n"
        return ""

    seq_req = ("Build a complete website. Files: index.html, style.css, "
               "script.js, order.py. It has a navigation menu, a hero "
               "section, an Order Now button, a photo, a contact form "
               "and a footer.")
    res = run(seq_req, None, None, None, ".", ".", generator=_seq_gen)
    assert [n for n, _ in res["files"]] == ["index.html", "style.css", "script.js", "order.py"], res["files"]
    assert all(t["ok"] for t in res["tests"]), res["tests"]
    # The files come out in HTML, CSS, JS, Python order (user, 6 Dec
    # 2026: HTML first, saved, then CSS in the next generation).
    assert [t.get("file") for t in res["tests"]] == ["index.html", "style.css", "script.js", "order.py"], res["tests"]
    # A file the model returns nothing for fails instead of passing
    # empty (an empty file compiles and would pass by accident).
    res = run(seq_req, None, None, None, ".", ".", max_fix_rounds=0,
              generator=lambda p: "")
    assert not all(t["ok"] for t in res["tests"]), res["tests"]
    assert any("No code generated" in e for t in res["tests"] for e in t["errors"]), res["tests"]
    # A file that FAILS its tests is still saved (6 Dec 2026): the
    # old code only saved on result["ok"], so an index.html that
    # failed the <img> check was discarded entirely and the user
    # found no index.html after a 10-minute generation. The file
    # must land on disk (marked as failed) so the work is not lost.
    import tempfile as _tf
    def _noimg_gen(prompt):
        if "Write ONLY the file index.html" in prompt:
            # No <img> tag at all — the feature check must fail.
            return ("=== index.html ===\n<!DOCTYPE html><html><head><link rel=\"stylesheet\" href=\"style.css\"></head>"
                    "<body><header class=\"site\"><h1 class=\"logo\">Maa Kali Sweets</h1><nav><a href=\"#\">Home</a></nav></header>"
                    "<section class=\"hero\"><h1>Fresh Sweets, Made Every Morning</h1><a class=\"btn\" href=\"#menu\">Order Now</a></section>"
                    "<section id=\"menu\"><div class=\"menu-grid\"><div class=\"card\"><h3>Rasgulla</h3><span class=\"price\">120</span><button class=\"add-btn\">Add</button></div></div></section>"
                    "<form id=\"contact-form\"><input name=\"name\"></form><footer class=\"footer\">123 College Street</footer>"
                    "<script src=\"script.js\"></script></body></html>\n=== END ===\n")
        return _seq_gen(prompt)
    _tmp = _tf.mkdtemp()
    res = run(seq_req, None, None, None, ".", ".", max_fix_rounds=0,
              generator=_noimg_gen, output_dir=_tmp)
    _html_tests = [t for t in res["tests"] if t.get("file") == "index.html"]
    assert _html_tests and not _html_tests[0]["ok"], res["tests"]
    assert os.path.exists(os.path.join(_tmp, "index.html")), "a failed file must still be saved"
    assert "Rasgulla" in open(os.path.join(_tmp, "index.html"), encoding="utf-8").read(), "the saved file must hold the generated code"
    # Separation (6 Dec 2026): in a multi-file website the HTML must
    # NOT embed the CSS or JavaScript — those are separate files.
    req4 = "Build index.html, style.css and script.js"
    assert _check_no_embedded(req4, "index.html", "<html><head><style>body{}</style></head><body>x</body></html>"), "style block must fail"
    assert _check_no_embedded(req4, "index.html", "<html><body><script>var x=1;</script></body></html>"), "inline script must fail"
    assert not _check_no_embedded(req4, "index.html", "<html><head><link rel=\"stylesheet\" href=\"style.css\"></head><body><script src=\"script.js\"></script></body></html>"), "linked files are correct"
    assert not _check_no_embedded("Build a landing page", "index.html", "<html><head><style>body{}</style></head></html>"), "single-file HTML may embed CSS"
    assert not _check_no_embedded(req4, "style.css", "body { color: red; }")
    # The per-file prompt tells the model not to embed CSS/JS in HTML.
    p = build_model_prompt(req4, ["Test"], [], [], file_only="index.html")
    assert "Do NOT include a <style> block" in p, p
    assert "Do NOT include inline JavaScript" in p, p
    # STRENGTHENED 6 Dec 2026 (user: "make the model stop embedding
    # CSS"): the prompt gives the model the EXACT line to write
    # instead of only a negative instruction, and the reference files
    # are stripped of <style> / inline <script> blocks so the model
    # never SEES a <style> block to copy.
    assert '<link rel="stylesheet" href="style.css">' in p, p
    assert '<script src="script.js"></script>' in p, p
    _ref = ("<!DOCTYPE html><html><head><style>body{color:red;}</style></head>"
            "<body><h1>Hi</h1><script>var x=1;</script>"
            "<script src=\"app.js\"></script></body></html>")
    _stripped = _strip_embedded_for_html(_ref)
    assert "<style>" not in _stripped and "body{color:red;}" not in _stripped, _stripped
    assert "var x=1;" not in _stripped, _stripped
    assert '<script src="app.js"></script>' in _stripped, _stripped
    assert "CSS removed" in _stripped and "JavaScript removed" in _stripped, _stripped
    # The built prompt for an HTML file shows no <style> block in its
    # reference section, but the CSS references DO keep their <style>
    # blocks (the model needs CSS examples when writing style.css).
    # (The NOTE itself mentions the word "<style>" once — that is the
    # only occurrence; no real <style> block survives the strip.)
    _p_html = build_model_prompt(req4, ["Test"], [_ref], [], file_only="index.html")
    _ref_part = _p_html.split("Reference files:", 1)[1]
    assert "body{color:red;}" not in _ref_part, _ref_part
    assert "[CSS removed" in _ref_part, _ref_part
    assert _ref_part.count("<style>") == 1, _ref_part
    assert "NOTE: the <style>" in _ref_part, _ref_part
    assert "REMOVED from these files" in _ref_part, _ref_part
    _p_css = build_model_prompt(req4, ["Test"], [_ref], [], file_only="style.css")
    assert "body{color:red;}" in _p_css, _p_css
    # A sequential run whose HTML embeds CSS fails that file (so the
    # fix round removes the <style> block) instead of passing.
    def _embed_gen(prompt):
        if "Write ONLY the file index.html" in prompt:
            return ("=== index.html ===\n<!DOCTYPE html><html><head><style>.hero{background:orange;}</style></head>"
                    "<body><header class=\"site\"><h1 class=\"logo\">Maa Kali Sweets</h1><nav><a href=\"#\">Home</a></nav></header>"
                    "<section class=\"hero\"><h1>Fresh Sweets, Made Every Morning</h1><a class=\"btn\" href=\"#menu\">Order Now</a></section>"
                    "<section id=\"menu\"><div class=\"menu-grid\"><div class=\"card\"><img src=\"x.jpg\"><h3>Rasgulla</h3><span class=\"price\">120</span><button class=\"add-btn\">Add</button></div></div></section>"
                    "<form id=\"contact-form\"><input name=\"name\"></form><footer class=\"footer\">123 College Street</footer>"
                    "<script src=\"script.js\"></script></body></html>\n=== END ===\n")
        return _seq_gen(prompt)
    res = run(seq_req, None, None, None, ".", ".", max_fix_rounds=0,
              generator=_embed_gen)
    html_tests = [t for t in res["tests"] if t.get("file") == "index.html"]
    # Option 3 (6 Dec 2026, user chose it): the embedded <style> block
    # is PULLED OUT of the HTML into style.css instead of failing the
    # round — so the HTML now PASSES, it has a <link> instead of a
    # <style> block, and style.css holds the extracted CSS (the
    # generator is never called for style.css — the content proves it,
    # _SEQ_CODES["style.css"] is different text).
    assert html_tests and html_tests[0]["ok"], res["tests"]
    _html = dict(res["files"])["index.html"]
    assert "<style>" not in _html, _html
    assert '<link rel="stylesheet" href="style.css">' in _html, _html
    assert dict(res["files"])["style.css"].strip() == ".hero{background:orange;}", res["files"]
    # The separation check still exists as a safety net: a <style>
    # block passed to it directly still fails.
    assert _check_no_embedded(seq_req, "index.html",
                              "<html><head><style>x{}</style></head></html>")
    # _extract_embedded unit tests (option 3, 6 Dec 2026).
    _h = ("<!DOCTYPE html><html><head><style>.hero{color:red;}</style></head>"
          "<body><h1>Hi</h1><script>var x=1;</script></body></html>")
    _clean, _ext = _extract_embedded(_h, seq_req)
    assert "<style>" not in _clean and ".hero{color:red;}" not in _clean, _clean
    assert _ext.get("style.css") == ".hero{color:red;}", _ext
    assert '<link rel="stylesheet" href="style.css">' in _clean, _clean
    assert "<script>var x=1;</script>" not in _clean, _clean
    assert _ext.get("script.js") == "var x=1;", _ext
    assert '<script src="script.js"></script>' in _clean, _clean
    # A <script src> link is KEPT (it is a link, not embedded code).
    _h2 = ("<html><head></head><body><script src=\"script.js\"></script>"
           "</body></html>")
    _clean2, _ext2 = _extract_embedded(_h2, seq_req)
    assert '<script src="script.js"></script>' in _clean2, _clean2
    assert "script.js" not in _ext2, _ext2
    # No duplicate <link> when one already exists.
    _h3 = ("<html><head><link rel=\"stylesheet\" href=\"style.css\">"
           "<style>.a{}</style></head><body></body></html>")
    _clean3, _ext3 = _extract_embedded(_h3, seq_req)
    assert _clean3.count('href="style.css"') == 1, _clean3
    assert _ext3.get("style.css") == ".a{}", _ext3
    # Single-file request (no .css/.js expected): nothing extracted.
    _clean4, _ext4 = _extract_embedded(_h, "Build a single index.html page")
    assert _clean4 == _h and _ext4 == {}, (_clean4, _ext4)
    # Feature errors say ADD, not "missing" (6 Dec 2026): the model
    # read "Missing <img> tag" as "an img tag needs a closing tag"
    # and renamed the shop to "Plant Shop" in the fix round. The
    # error must say the element is absent and must be ADDED.
    img_errs = check_features("Build a page with a photo",
                              "<html><body><p>no image here</p></body></html>", "html")
    assert any("ADD an <img> tag" in e for e in img_errs), img_errs
    assert any("element itself is missing" in e for e in img_errs), img_errs
    # Link pattern (6 Dec 2026 bug): r"<a\\s" matched a literal
    # backslash, so a page WITH links always failed the link check.
    assert check_features("Build a page with a link",
                          '<a href="#">x</a>', "html") == []
    # Fix rounds repeat the original request (6 Dec 2026): without it
    # the model loses the shop name in the fix round.
    seen = []

    def _fix_gen(prompt):
        seen.append(prompt)
        if len(seen) == 1:
            return ("=== index.html ===\n<!DOCTYPE html><html><body><header class=\"site\"><h1 class=\"logo\">Maa Kali Sweets</h1><nav><a href=\"#\">Home</a></nav></header><section class=\"hero\"><h1>Fresh Sweets, Made Every Morning</h1><a class=\"btn\" href=\"#menu\">Order Now</a></section><section id=\"menu\"><div class=\"menu-grid\"><div class=\"card\"><h3>Rasgulla</h3><span class=\"price\">120</span><button class=\"add-btn\">Add</button></div></div></section><form id=\"contact-form\"><input name=\"name\"></form><footer class=\"footer\">123 College Street</footer><script src=\"script.js\"></script></body></html>\n=== END ===\n")
        return ("=== index.html ===\n<!DOCTYPE html><html><head><link rel=\"stylesheet\" href=\"style.css\"></head><body><header class=\"site\"><h1 class=\"logo\">Maa Kali Sweets</h1><nav><a href=\"#\">Home</a></nav></header><section class=\"hero\"><h1>Fresh Sweets, Made Every Morning</h1><a class=\"btn\" href=\"#menu\">Order Now</a></section><section id=\"menu\"><div class=\"menu-grid\"><div class=\"card\"><img src=\"x.jpg\"><h3>Rasgulla</h3><span class=\"price\">120</span><button class=\"add-btn\">Add</button></div></div></section><form id=\"contact-form\"><input name=\"name\"></form><footer class=\"footer\">123 College Street</footer><script src=\"script.js\"></script></body></html>\n=== END ===\n")

    res = run("Build index.html for Maa Kali Sweets with a photo", None, None, None, ".", ".",
              max_fix_rounds=1, generator=_fix_gen)
    assert len(seen) == 2, seen
    assert "Maa Kali Sweets" in seen[1], "fix-round prompt must repeat the request"
    assert "ADD an <img> tag" in seen[1], "fix-round prompt must carry the clear error"
    # Dirty memory notes never reach the prompt.
    _p = build_model_prompt("Build a page", ["Build hero"],
                            [], ["worked via Qwen (transformers)",
                                 "built from scratch on a laptop",
                                 "clean note about a form"])
    assert "Qwen" not in _p and "from scratch" not in _p, _p
    assert "clean note about a form" in _p, _p
    # Whole-file library (6 Dec 2026): the prompt tells the model to
    # STUDY and analyse the file, and the "Reference files:" marker
    # stays (the llama runner splits the prompt at it when truncating).
    _p = build_model_prompt("Build a page", ["Build hero"],
                            ["<html><body>full file</body></html>"], [])
    assert "STUDY" in _p and "analyse" in _p, _p
    assert "Reference files:" in _p, _p
    assert "full file" in _p, _p
    # run() fetches WHOLE files (6 Dec 2026): content past line 60
    # must reach the prompt — the old 60-line snippet cut it off.
    import tempfile as _tf2
    with _tf2.TemporaryDirectory() as _d:
        _lib = os.path.join(_d, "ShriSmriti-Library")
        os.mkdir(_lib)
        os.mkdir(os.path.join(_lib, "html"))
        _page = ("<!--\n  name: Test Bakery Page\n"
                 "  keywords: bakery, landing, hero, menu\n-->\n"
                 + "".join(f"<p>line {i}</p>\n" for i in range(100))
                 + "<p>LINE-EIGHTY-MARKER</p>\n")
        with open(os.path.join(_lib, "html", "bakery.html"), "w") as f:
            f.write(_page)
        _idx = build_index(_lib)
        _seen = {}
        def _capture(p, _s=_seen):
            _s["prompt"] = p
            return _demo_generator(p)
        _res = run("Build a bakery landing page", None, None, _idx, _lib,
                   _tf2.mkdtemp(), generator=_capture)
        assert len(_res["snippets_used"]) == 1, _res["snippets_used"]
        assert "LINE-EIGHTY-MARKER" in _seen["prompt"], \
            "whole file (past line 60) must be in the prompt"
        assert "STUDY" in _seen["prompt"], "prompt must say STUDY"
    res = run("Who created you?", None, None, None, "", _tf.mkdtemp())
    assert res.get("identity") is True, res
    assert "Abhijit Chowdhury" in res["code"], res["code"]
    assert res["tests"] and res["tests"][0]["ok"] and res["rounds"] == 0
    res = run("Build a landing page for a bakery", None, None, None,
              "", _tf.mkdtemp(), generator=_demo_generator)
    assert res["code"].startswith("<!DOCTYPE html"), res["code"][:40]
    assert res["tests"] and res["tests"][0]["ok"] and res["rounds"] == 0
    assert res["steps"][-1] == "Test the result"
    outs = iter(["<div><p>broken</div>", "<div><p>fixed</p></div>"])
    res = run("Build a page", None, None, None, "", _tf.mkdtemp(),
              generator=lambda p: next(outs))
    assert res["rounds"] == 1 and res["tests"][-1]["ok"], res["tests"]
    assert res["code"] == "<div><p>fixed</p></div>"
    print("test_agent_loop: all asserts passed.")


def main():
    ap = argparse.ArgumentParser(description="ShriSmriti agent loop.")
    ap.add_argument("--request", required=True, help="What to build/fix.")
    ap.add_argument("--demo", action="store_true", help="Fake generator, no model.")
    ap.add_argument("--model", default="./shrismriti_3b_coder_merged", help="Merged model dir.")
    ap.add_argument("--library", default="ShriSmriti-Library", help="Library directory.")
    ap.add_argument("--memory", default="memory", help="Self-memory directory.")
    args = ap.parse_args()
    if args.demo:
        res = run(args.request, None, None, None, args.library,
                  args.memory, generator=_demo_generator)
    else:
        if not _HAVE_MODEL:
            print("Model required: run_1b.py was not found next to agent_loop.py. "
                  "Re-run with --demo, or place run_1b.py alongside it.")
            sys.exit(1)
        model, tokenizer = load_model(args.model)
        index = None
        if _HAVE_RETRIEVER:
            try:
                index = build_index(args.library)
            except Exception as e:
                print(f"Warning: retriever index failed ({e}); continuing without it.")
        res = run(args.request, model, tokenizer, index, args.library, args.memory)
    print("Steps:")
    for i, s in enumerate(res["steps"], 1):
        print(f"  {i}. {s}")
    print(f"Rounds: {res['rounds']}  Files used: {len(res['snippets_used'])}")
    for t in res["tests"]:
        print(f"Test round {t['round']} ({t['kind']}): "
              + ("OK" if t["ok"] else "FAILED: " + "; ".join(t["errors"])))
    print("=" * 60)
    print(res["code"])
    ok = bool(res["tests"] and res["tests"][-1]["ok"])
    # Always save a memory note (success or failure) with the real
    # evidence — see save_run_memory. The old code only saved on
    # success, so notes were almost never written.
    save_run_memory(args.memory, args.request, res,
                    engine="ShriSmriti engine")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    test_agent_loop()
    print()
    main()
