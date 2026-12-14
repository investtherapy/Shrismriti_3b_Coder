#!/usr/bin/env python3
"""ShriSmriti 3B Coder agent loop on laptop/phone (llama.cpp).

Wires the Qwen agent loop (Shrismriti_agent_loop.py — ChatML prompt,
direct identity answers, out-of-domain refusal, plan->answer
extraction) to llama-cli, so it runs the Q4_K_M GGUF offline on the
user's laptop (Pentium, ~1.5 tok/s) or phone (Termux, ~2.3 tok/s).

Stdlib only. No torch, no transformers. llama.cpp does the
tokenizing — this script only estimates prompt length (chars/4)
to keep the prompt inside the context.

Folder layout (everything in ONE folder, e.g. ShriSmriti-v4):
  ShriSmriti-3B-Coder-Lite-Q4_K_M.gguf  (the GGUF model file)
  Shrismriti_run_agent.py  Shrismriti_agent_loop.py  prompt_filter.py  retriever.py
  retriever_index.json  ShriSmriti-Library/  (extracted)
  memory/  (created on first successful run)

Usage (laptop CMD, from inside that folder):
  python Shrismriti_run_agent.py --request "Who created you?"
  python Shrismriti_run_agent.py --request "Build a landing page for a bakery called Sweet Treats with a hero section, a menu of 3 items with prices, and a footer" --max-tokens 1500 --context 3072 --output bakery.html
  python Shrismriti_run_agent.py --demo --request "Build a landing page for a bakery"
      (no model: exercises filter -> plan -> retrieve -> test with the
       built-in demo page; use it to check the wiring before a real run)
  python Shrismriti_run_agent.py --test
      (wiring self-test, no model needed; uses a fake llama-cli to
       check the subprocess + parsing logic)

Context: the laptop loop uses -c 2048 by default. A bakery page needs
~700 prompt tokens + 1500 generation tokens = ~2200 total, over 2048
— so pass --context 3072 for the bakery test. The Q4_K_M GGUF is
1.93 GB (Lite) / 2.19 GB (Pro) and the KV cache for 3072 tokens is ~86 MB, so it fits in the
laptop's 2.8 GB free RAM. On the phone (6 GB RAM) 3072 is fine too.
For a quick 50-token test, -c 2048 is plenty.

Speed: on the laptop (~1.5 tok/s) a 1500-token bakery generation is
~17 minutes; on the phone (~2.3 tok/s) ~11 minutes. A 50-token test
is ~1-2 minutes on either. Progress lines print while llama-cli works.
"""

import argparse
import os
import re
import select
import subprocess
import sys
import tempfile
import time

try:
    import pty as _pty
    _HAVE_PTY = True
except ImportError:
    # Windows has no pty module — the pipe path is used there.
    _pty = None
    _HAVE_PTY = False

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import Shrismriti_agent_loop as _al
from retriever import load_index, build_index, save_index

DEFAULT_MODEL = "ShriSmriti-3B-Coder-Lite-Q4_K_M.gguf"
DEFAULT_LIBRARY = "ShriSmriti-Library"
DEFAULT_INDEX = "retriever_index.json"
DEFAULT_MEMORY = "memory"
DEFAULT_MAX_TOKENS = 100
DEFAULT_TEMPERATURE = 0.2
DEFAULT_CONTEXT = 2048
DEFAULT_TIMEOUT = 1800  # seconds per llama-cli call (load + prompt + gen)
DEFAULT_LLAMA_CLI = "llama-completion"

# Token estimate: Qwen BPE averages ~4 chars/token on code/English.
# The prompt budget is 80% of (context - max_tokens) so framing
# tokens (ChatML tags, BOS) never push it over the context.
CHARS_PER_TOKEN = 4.0
PROMPT_TOKEN_SAFETY = 0.80
MAX_GENERATE_ATTEMPTS = 3  # initial try + 2 shorter retries
CONTEXT_ERROR_RE = re.compile(r"exceeds the available context size", re.I)


def estimate_tokens(text):
    """Rough token count for Qwen BPE (chars / 4)."""
    return max(1, int(len(text) / CHARS_PER_TOKEN))


def prompt_token_budget(context, max_tokens):
    """Prompt token budget (see PROMPT_TOKEN_SAFETY)."""
    return max(1, int((context - max_tokens) * PROMPT_TOKEN_SAFETY))


# Phone-measured speeds (2 Dec 2026, llama-cli on the user's phone):
# prompt processing 5.0 t/s, generation 2.3 t/s. Laptop (Pentium):
# ~1.5 t/s generation. Used only for the up-front time estimate.
PHONE_PROMPT_TPS = 5.0
PHONE_GEN_TPS = 2.3
LAPTOP_GEN_TPS = 1.5
LOAD_S = 30.0


def _truncate_prompt(prompt, budget_tokens):
    """Cut the prompt to <= budget_tokens (estimated).

    Keeps the head (system + user request + Memory) and the TAIL of
    the reference snippets, dropping middle snippets first.
    Truncating from the left would cut the system/identity line off.
    """
    if estimate_tokens(prompt) <= budget_tokens:
        return prompt
    # Split at the "Reference files:" marker: head stays, tail is cut.
    marker = "Reference files:"
    head, sep, tail = prompt.partition(marker)
    if not sep:
        # No snippets — plain left truncation (keep the end).
        max_chars = int(budget_tokens * CHARS_PER_TOKEN)
        print(f"NOTE: prompt is ~{estimate_tokens(prompt)} tokens, over "
              f"the {budget_tokens}-token budget — truncating from the left.")
        return prompt[-max_chars:]
    head_tokens = estimate_tokens(head + sep)
    keep_tail = budget_tokens - head_tokens
    if keep_tail <= 0:
        return (head + sep)[:int(budget_tokens * CHARS_PER_TOKEN)]
    keep_chars = int(keep_tail * CHARS_PER_TOKEN)
    print(f"NOTE: prompt is ~{estimate_tokens(prompt)} tokens, over the "
          f"{budget_tokens}-token budget — keeping the request header "
          f"and the last {keep_tail} reference tokens.")
    return head + sep + tail[-keep_chars:]


# ---------------------------------------------------------------------------
# llama-cli output parsing (same shapes as run_agent_llama_v3.py).
# ---------------------------------------------------------------------------

_STATS_RE = re.compile(
    r"\[\s*Prompt:\s*([\d.]+)\s*t/s\s*\|\s*Generation:\s*([\d.]+)\s*t/s\s*\]")

_HEADER_RES = [
    re.compile(r"^\s*$"),
    re.compile(r"Loading model"),
    re.compile(r"^[\s\x08█▄▀]+$"),
    re.compile(r"^(build|model|ftype|modalities)\s*:"),
    re.compile(r"^available commands:"),
    re.compile(r"^\s*/(exit|regen|clear|read|glob|help|save|load)\b"),
    re.compile(r"^(main|common|llama_model|ggml|system_info)\s*:"),
]


def _strip_llama_header(body):
    """Drop the leading banner/header lines; return the rest."""
    lines = body.splitlines()
    i = 0
    while i < len(lines):
        clean = lines[i].replace("\x08", "")
        if any(p.search(clean) for p in _HEADER_RES):
            i += 1
            continue
        break
    return "\n".join(lines[i:]).strip()


def _truncate_at_stop(text):
    """Cut the generation at the first stop marker — the llama.cpp
    equivalent of the transformers StopOnComplete. The model does not
    reliably emit <|im_end|>, so it keeps writing after the page is
    done: stray foreign words, a fake 'assistant' turn, a second
    plan:/answer: (seen 5 Dec 2026, phone landing page — the page was
    complete but the model kept going with Chinese text + a new plan).
    Cut everything after the first marker so the loop gets a clean
    page. Returns the truncated text."""
    # Multi-file (6 Dec 2026): if the answer has === file === markers,
    # do NOT cut at the first </html> — more files follow it. Cut at
    # "=== END ===" if present, else at the first fake-turn / control
    # token after the last file marker (anything there is garbage
    # after the files, since the real plan:/answer: came before them).
    if re.search(r"(?m)^===\s*[\w./-]+\.[a-z0-9]+\s*===\s*$", text):
        m = re.search(r"(?m)^===\s*END\s*===\s*$", text)
        if m:
            return text[:m.start()].rstrip()
        markers = list(re.finditer(
            r"(?m)^===\s*[\w./-]+\.[a-z0-9]+\s*===\s*$", text))
        tail_start = markers[-1].end()
        tail = text[tail_start:]
        for marker in ("<|im_start|>", "<|im_end|>", "<|file_sep|>",
                       "<|fim_prefix|>", "<|fim_suffix|>",
                       "<|fim_middle|>"):
            i = tail.find(marker)
            if i >= 0:
                return text[:tail_start + i].rstrip()
        hits = [m.start() for m in re.finditer(r"(?m)^(plan|answer):", tail)]
        if hits:
            return text[:tail_start + hits[0]].rstrip()
        for marker in ("\nassistant", "\nuser"):
            i = tail.find(marker)
            if i >= 0:
                return text[:tail_start + i].rstrip()
        return text
    # 1. Complete HTML page: keep through the first </html>.
    low = text.lower()
    idx = low.find("</html>")
    if idx >= 0:
        return text[:idx + len("</html>")].rstrip()
    # 1b. The reverse-prompt may have stripped </html>: if the body is
    # closed (</body> present) but </html> is missing, re-add it so
    # the page is complete instead of failing the unclosed-tag test.
    if "</body>" in low:
        return text.rstrip() + "\n</html>"
    # 2. Fake turn / control tokens written as text.
    for marker in ("<|im_start|>", "<|im_end|>", "<|file_sep|>",
                   "<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"):
        i = text.find(marker)
        if i >= 0:
            return text[:i].rstrip()
    # 3. A second plan:/answer: block (the first is the real one).
    hits = [m.start() for m in re.finditer(r"(?m)^(plan|answer):", text)]
    if len(hits) > 1:
        return text[:hits[1]].rstrip()
    # 4. A fake turn label on its own line.
    for marker in ("\nassistant", "\nuser"):
        i = text.find(marker)
        if i >= 0:
            return text[:i].rstrip()
    return text


def parse_llama_output(stdout, prompt):
    """Extract (generated_text, prompt_tps, gen_tps) from llama-cli stdout."""
    stats = _STATS_RE.search(stdout)
    prompt_tps = float(stats.group(1)) if stats else None
    gen_tps = float(stats.group(2)) if stats else None
    body = stdout[:stats.start()] if stats else stdout
    body = body.split("Exiting...")[0]

    # 1. The prompt is echoed verbatim (after "> " on some builds).
    idx = body.find(prompt)
    if idx >= 0:
        return body[idx + len(prompt):].strip(), prompt_tps, gen_tps

    lines = body.splitlines()
    prompt_lines = prompt.splitlines()

    # 2. "> " echo line.
    for i, ln in enumerate(lines):
        if not ln.startswith("> "):
            continue
        rest = lines[i + 1:]
        first_ok = bool(prompt_lines) and ln[2:] == prompt_lines[0]
        k = 0
        while (k < len(rest) and k + 1 < len(prompt_lines)
               and rest[k] == prompt_lines[k + 1]):
            k += 1
        if not first_ok and k == 0:
            continue
        j = k
        while j < len(rest) and rest[j] == "":
            j += 1
        return "\n".join(rest[j:]).strip(), prompt_tps, gen_tps

    # 3. Echo present but slightly altered: match the prompt tail.
    if len(prompt) > 150:
        tail = prompt[-150:]
        if "\n" in tail:
            j = body.find(tail)
            if j >= 0:
                return body[j + len(tail):].strip(), prompt_tps, gen_tps

    # 4. No echo at all (--no-display-prompt suppresses it on the
    #    Termux package): the whole cleaned stdout is the generation.
    return _strip_llama_header(body), prompt_tps, gen_tps


# ---------------------------------------------------------------------------
# The generator: one llama-cli call per generation.
# ---------------------------------------------------------------------------

# ANSI escape sequences (colour/formatting) — a TTY build of
# llama-cli can emit them; they must be stripped before parsing.
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]|\x1b\][^\x07]*\x07|\x1b[@-_]")

# Termux llama-cli (proven 4 Dec 2026, phone diagnostic): it writes
# the generation, the timing line AND "Exiting..." straight to the
# TERMINAL, bypassing stdout and stderr pipes entirely — a direct
# `llama-cli ... > out.txt 2> err.txt` leaves BOTH files at 0 bytes
# while the text still appears on screen. A pipe capture therefore
# returns an empty generation and the loop saves just the prompt as
# "code". The fix is to run it under a pseudo-TTY (pty): the child
# sees a terminal, writes everything to it, and the parent reads it
# from the pty master. Used on POSIX; Windows has no pty module and
# its llama-cli writes to the pipes normally, so the pipe path is
# used there.
def _echo_live(chunk):
    """Show a llama-cli output chunk on screen as it streams, so the
    user watches the code being written live. Same cleaning as the
    final text (strip ANSI, normalise CRLF) but per-chunk; a UTF-8
    character split across chunks shows as one replacement char in
    the live view only — the returned full text is unaffected."""
    try:
        text = chunk.decode("utf-8", "replace")
        text = _ANSI_RE.sub("", text)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        sys.stdout.write(text)
        sys.stdout.flush()
    except Exception:
        pass


def _run_llama_cli_pty(cmd, timeout):
    """Run cmd under a pseudo-TTY; return (combined_text, returncode).

    Uses pty.fork() (not openpty + Popen): the child becomes a session
    leader and OPENS the pty slave itself, which makes the slave its
    CONTROLLING terminal — so a write to /dev/tty lands in the pty
    master, not on the user's real terminal. Passing an already-open
    slave fd to Popen does NOT do this (the open happened in the
    parent's session), which is why the first pty version still let
    the generation escape to the screen. All three streams go to the
    slave, so whatever the build writes — stdout, stderr, or straight
    to the terminal — lands in the master and is captured. ANSI codes
    are stripped and CRLF is normalised to LF before returning.
    """
    import signal
    pid, master_fd = _pty.fork()
    if pid == 0:
        # Child: replace ourselves with the command. If exec fails,
        # exit nonzero (127) so the parent reports it instead of
        # hanging on an empty pty.
        try:
            os.execvpe(cmd[0], cmd, os.environ)
        except Exception:
            os._exit(127)
    output = bytearray()
    start = time.time()
    status = None
    try:
        while True:
            if time.time() - start > timeout:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                raise RuntimeError(
                    f"llama-cli timed out after {timeout}s — try fewer "
                    f"--max-tokens or a longer --timeout")
            r, _, _ = select.select([master_fd], [], [], 1.0)
            chunk = b""
            if r:
                try:
                    chunk = os.read(master_fd, 65536)
                except OSError:
                    chunk = b""  # EIO: slave closed, buffer drained
            if chunk:
                output.extend(chunk)
                _echo_live(chunk)
                continue
            # No data this round — check whether the child exited.
            wpid, st = os.waitpid(pid, os.WNOHANG)
            if wpid == pid:
                status = st
                # Drain whatever is still in the pty buffer.
                while True:
                    r, _, _ = select.select([master_fd], [], [], 0.5)
                    if not r:
                        break
                    try:
                        chunk = os.read(master_fd, 65536)
                    except OSError:
                        break
                    if not chunk:
                        break
                    output.extend(chunk)
                    _echo_live(chunk)
                break
            # Child still running and no data ready — loop and wait.
    finally:
        os.close(master_fd)
        if status is None:
            try:
                _, status = os.waitpid(pid, 0)
            except ChildProcessError:
                status = 0
    returncode = (os.waitstatus_to_exitcode(status)
                  if status is not None else 1)
    text = output.decode("utf-8", "replace")
    text = _ANSI_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text, returncode


def _run_llama_cli_pipe(cmd, timeout):
    """Run cmd with pipes; return (combined_text, returncode).

    Used on Windows (no pty module). stdout + stderr are combined
    with "Exiting..." stripped per-stream first, for the same reason
    as in _run_llama_cli_pty's caller: a stream's "Exiting..." can
    sit before the other stream's generation in the combined text.
    """
    proc = subprocess.run(cmd, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE,
                          timeout=timeout)
    stdout = proc.stdout.decode("utf-8", "replace")
    stderr = proc.stderr.decode("utf-8", "replace")
    combined = (stdout.split("Exiting...")[0] + "\n"
                + stderr.split("Exiting...")[0])
    return combined, proc.returncode


def _run_llama_cli(cmd, timeout):
    """Run llama-cli once; return (combined_text, returncode)."""
    if _HAVE_PTY:
        return _run_llama_cli_pty(cmd, timeout)
    return _run_llama_cli_pipe(cmd, timeout)


def llama_generate(model_path, prompt,
                   max_tokens=DEFAULT_MAX_TOKENS,
                   temperature=DEFAULT_TEMPERATURE,
                   context=DEFAULT_CONTEXT,
                   llama_cli=DEFAULT_LLAMA_CLI,
                   threads=0,
                   timeout=DEFAULT_TIMEOUT,
                   extra_args=None):
    """Run llama-cli once (non-interactive) and return the full text.

    Returns the truncated prompt + the generated continuation — the
    same contract as the transformers generator, so Shrismriti_agent_loop.run()
    can use it unchanged.

    Flags used (verified against llama-cli --help):
      -st / --single-turn : one turn, then exit (never interactive)
      --no-display-prompt, --log-disable : keep stdout to banner +
                            generated text + timings.
      -c <context>        : the GGUF's context (32768 max; 2048/3072 here)
      stdin=DEVNULL       : an interactive session would exit on EOF.
    The prompt goes via -f (a temp file) so long prompts with quotes
    and newlines never hit argv quoting or length limits.
    llama-cli stops at the GGUF's EOS token (<|im_end|> 151645) on its
    own — no --ignore-eos, no --reverse-prompt needed.
    CORRECTION 5 Dec 2026 (phone landing page): the model does NOT
    reliably emit <|im_end|>, so it keeps writing after the page is
    done (repeated Disclaimer lines, fake turns) until --max-tokens
    runs out. --reverse-prompt stops it the moment the page is
    complete: </html> for HTML, <|im_start|> for a fake new turn.
    The reverse-prompt text itself stays in the output (llama.cpp
    stops AFTER generating it); _truncate_at_stop is the safety net
    that also re-adds a stripped </html>.
    Multi-file (6 Dec 2026): the model writes the HTML page LAST and
    ends with "=== END ===", so </html> still stops a complete run
    and "=== END ===" is the backup stop.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"model not found: {model_path}")
    budget = prompt_token_budget(context, max_tokens)
    start = time.time()
    # No periodic "[gen] generating... Xs elapsed" lines (removed 5 Dec
    # 2026): with live code echo the code itself is the heartbeat, and
    # the progress lines interrupt it on screen. The "[gen] done" line
    # at the end still reports the time and speed.
    for attempt in range(1, MAX_GENERATE_ATTEMPTS + 1):
        truncated_prompt = _truncate_prompt(prompt, budget)
        with tempfile.NamedTemporaryFile("w", suffix=".txt",
                                        delete=False,
                                        encoding="utf-8") as f:
            f.write(truncated_prompt)
            prompt_file = f.name
        cmd = [llama_cli, "-m", model_path, "-f", prompt_file,
               "-n", str(max_tokens), "--temp", str(temperature),
               "--no-display-prompt", "--log-disable",
               "-st", "-c", str(context),
               "--reverse-prompt", "</html>",
               "--reverse-prompt", "<|im_start|>",
               "--reverse-prompt", "<|im_end|>",
               "--reverse-prompt", "=== END ==="]
        if threads and threads > 0:
            cmd += ["-t", str(threads)]
        if extra_args:
            cmd += list(extra_args)
        try:
            combined, returncode = _run_llama_cli(cmd, timeout)
        except FileNotFoundError:
            raise RuntimeError(
                f"llama-cli not found: {llama_cli!r} — install it with "
                f"'pkg install llama-cpp' (Termux) or get llama.cpp "
                f"for Windows")
        except subprocess.TimeoutExpired:
            raise RuntimeError(
                f"llama-cli timed out after {timeout}s — try fewer "
                f"--max-tokens or a longer --timeout")
        finally:
            try:
                os.unlink(prompt_file)
            except OSError:
                pass
        if (CONTEXT_ERROR_RE.search(combined)):
            last_error = combined.strip()[-300:]
            if attempt < MAX_GENERATE_ATTEMPTS:
                new_budget = max(1, int(budget * 0.7))
                print(f"  [gen] prompt exceeded the context "
                      f"(attempt {attempt}); retrying with a shorter "
                      f"prompt ({budget} -> {new_budget} tokens)",
                      flush=True)
                budget = new_budget
                continue
            raise RuntimeError(
                "llama-cli context overflow: prompt still exceeds "
                "the context after "
                f"{MAX_GENERATE_ATTEMPTS} attempts "
                f"(last: {last_error})")
        if returncode != 0:
            detail = combined.strip()
            raise RuntimeError(
                f"llama-cli failed (exit {returncode}): "
                f"{detail[-500:]}")
        generated, prompt_tps, gen_tps = parse_llama_output(
            combined, truncated_prompt)
        generated = _truncate_at_stop(generated)
        elapsed = time.time() - start
        if gen_tps is not None:
            print(f"  [gen] done in {elapsed:.1f}s "
                  f"(prompt {prompt_tps:.1f} t/s, generation "
                  f"{gen_tps:.2f} t/s)", flush=True)
        else:
            print(f"  [gen] done in {elapsed:.1f}s "
                  f"(no timing line parsed)", flush=True)
        return truncated_prompt + generated
    raise RuntimeError("llama_generate: no attempt produced output")


def make_generator(model_path, max_tokens, temperature,
                   context=DEFAULT_CONTEXT,
                   llama_cli=DEFAULT_LLAMA_CLI, threads=0,
                   timeout=DEFAULT_TIMEOUT):
    """Closure matching Shrismriti_agent_loop.run()'s generator(prompt) -> str."""
    def _gen(prompt):
        return llama_generate(model_path, prompt,
                              max_tokens=max_tokens,
                              temperature=temperature,
                              context=context,
                              llama_cli=llama_cli, threads=threads,
                              timeout=timeout)
    return _gen


# ---------------------------------------------------------------------------
# Index helpers.
# ---------------------------------------------------------------------------

def _absolutise_index(index, library_dir):
    """Rewrite index entry paths to absolute paths (in memory only)."""
    lib = os.path.abspath(library_dir)
    fixed = 0
    for entry in index.get("files", []):
        path = entry.get("path", "")
        if path and not os.path.isabs(path):
            entry["path"] = os.path.join(lib, path.replace("/", os.sep))
            fixed += 1
    if fixed:
        print(f"Index paths made absolute ({fixed} entries, library {lib}).")
    return index


def load_or_build_index(library_dir, index_path):
    """Load the prebuilt index; rebuild it if missing or unreadable."""
    if not os.path.isdir(library_dir):
        print(f"Warning: library dir {library_dir!r} not found — "
              f"running without reference snippets.")
        return None
    if index_path and os.path.exists(index_path):
        try:
            index = load_index(index_path)
            print(f"Loaded index: {len(index['files'])} files "
                  f"from {index_path}")
            return _absolutise_index(index, library_dir)
        except Exception as e:
            print(f"Warning: index {index_path!r} unreadable ({e}); "
                  f"rebuilding.")
    print(f"Building index from {library_dir} (one-time, ~a minute)...")
    index = build_index(library_dir)
    if index_path:
        try:
            save_index(index, index_path)
        except OSError as e:
            print(f"Warning: could not save index ({e}); continuing.")
    return _absolutise_index(index, library_dir)


# ---------------------------------------------------------------------------
# Self-test (no model needed — a fake llama-cli checks the subprocess +
# parsing logic).
# ---------------------------------------------------------------------------

_FAKE_CLI = '''#!/usr/bin/env python3
"""Fake llama-cli for Shrismriti_run_agent.py --test."""
import os
import sys

argv_file = sys.argv[sys.argv.index("--argv-file") + 1] \\
    if "--argv-file" in sys.argv else None
prompt_file = None
no_echo = "--no-echo" in sys.argv
stderr_gen = "--stderr-gen" in sys.argv
tty_only = "--tty-only" in sys.argv
tty_dev = "--tty-dev" in sys.argv
args = sys.argv[1:]
for i, a in enumerate(args):
    if a == "-f" and i + 1 < len(args):
        prompt_file = args[i + 1]
prompt = ""
if prompt_file:
    with open(prompt_file, encoding="utf-8") as f:
        prompt = f.read()
if argv_file:
    with open(argv_file, "w", encoding="utf-8") as f:
        f.write(" ".join(args))
if "--context-error" in sys.argv:
    print("Error: request (534 tokens) exceeds the available context "
          "size (512 tokens), try increasing it")
    sys.exit(0)
if "--context-error-once" in sys.argv:
    state_file = (sys.argv[sys.argv.index("--state-file") + 1]
                  if "--state-file" in sys.argv else None)
    if state_file and not os.path.exists(state_file):
        with open(state_file, "w", encoding="utf-8") as f:
            f.write("errored once")
        print("Error: request (534 tokens) exceeds the available "
              "context size (512 tokens), try increasing it")
        sys.exit(0)
print()
print("Loading model... |")
print("build      : b0-fake")
print("model      : ShriSmriti-3B-Coder-Lite-Q4_K_M.gguf")
print("ftype      : Q4_K_M")
print("modalities : text")
print()
print("available commands:")
print("  /exit or Ctrl+C     stop or exit")
print()
print()
if tty_dev:
    # Termux shape (4 Dec 2026, phone): the real llama-cli writes the
    # generation to /dev/tty — its CONTROLLING terminal — not to
    # stdout/stderr. Under the pty path with start_new_session=True
    # the pty slave IS the child's controlling terminal, so /dev/tty
    # is the pty and the parent captures it. Under the pipe path the
    # controlling terminal is the user's real terminal, so the text
    # goes to the screen and the parent captures nothing. If /dev/tty
    # cannot be opened (no controlling terminal), write nothing.
    try:
        with open("/dev/tty", "w", encoding="utf-8") as tty:
            tty.write("<div>fake generated code</div>\\n")
            tty.write("[ Prompt: 3.2 t/s | Generation: 4.3 t/s ]\\n")
            tty.flush()
    except OSError:
        pass
elif tty_only:
    # Termux shape (4 Dec 2026 phone diagnostic): the real llama-cli
    # writes the generation straight to the TERMINAL, bypassing both
    # pipes — `> out.txt 2> err.txt` leaves BOTH files at 0 bytes.
    # Simulate that: write the generation only when stdout IS a TTY
    # (the pty path), and write nothing at all when it is a pipe
    # (the pipe path) — the pipe path then returns an empty
    # generation, reproducing the bug.
    if sys.stdout.isatty():
        print("<div>fake generated code</div>")
        print("[ Prompt: 3.2 t/s | Generation: 4.3 t/s ]")
elif stderr_gen:
    # Termux shape (3 Dec 2026 phone bakery test): the generation and
    # the timing line land on STDERR, stdout has only the banner.
    print("<div>fake generated code</div>", file=sys.stderr)
    print("[ Prompt: 22.7 t/s | Generation: 1.8 t/s ]", file=sys.stderr)
elif no_echo:
    print("<div>fake generated code</div>")
else:
    print("> " + prompt, end="")
    print("<div>fake generated code</div>")
print()
if not stderr_gen and not tty_only and not tty_dev:
    print("[ Prompt: 5.0 t/s | Generation: 2.3 t/s ]")
print()
print()
print("Exiting...")
'''


def test_qwen_llama_wiring():
    """Wiring self-test, no model needed. Run with --test."""
    import tempfile
    print("test_qwen_llama_wiring: checking imports...")
    assert hasattr(_al, "run") and hasattr(_al, "test_code")
    assert callable(llama_generate) and callable(make_generator)
    assert callable(parse_llama_output)
    print("  imports OK (Shrismriti_agent_loop, retriever, prompt_filter)")

    print("test_qwen_llama_wiring: prompt token budget...")
    assert prompt_token_budget(2048, 50) == 1598, prompt_token_budget(2048, 50)
    assert prompt_token_budget(3072, 1500) == 1257, prompt_token_budget(3072, 1500)
    assert prompt_token_budget(2048, 1500) == 438, prompt_token_budget(2048, 1500)
    print("  budget OK (2048/50 -> 1598, 3072/1500 -> 1257, "
          "2048/1500 -> 438 — this is why the bakery test needs -c 3072)")

    # --prompt flag (6 Dec 2026): the runner had NO --prompt, only
    # --request and --prompt-file. argparse's prefix matching silently
    # turned `--prompt "Who created you?"` into `--prompt-file`, which
    # then tried to open the question as a file (FileNotFoundError).
    # --prompt is now a real alias for --request, and abbreviation is
    # off so a mistyped flag errors loudly instead of doing the
    # wrong thing silently.
    src = open(__file__, encoding="utf-8").read()
    assert '"--request", "--prompt"' in src, "--prompt must be an alias of --request"
    assert "allow_abbrev=False" in src, "abbreviation must be off"

    print("test_qwen_llama_wiring: prompt truncation keeps the head...")
    long_prompt = ("<|im_start|>system\nYou are ShriSmriti, a 3B coding AI "
                   "created by Abhijit Chowdhury that runs offline.<|im_end|>\n"
                   "<|im_start|>user\nBuild a landing page for a bakery\n"
                   "Reference files:\n" + "<div>x</div>\n" * 400
                   + "<|im_end|>\n<|im_start|>assistant\n")
    truncated = _truncate_prompt(long_prompt, 200)
    assert estimate_tokens(truncated) <= 200, estimate_tokens(truncated)
    assert truncated.startswith("<|im_start|>system\nYou are ShriSmriti"), truncated[:80]
    assert "Reference files:" in truncated, truncated[:200]
    print(f"  truncation OK (~{estimate_tokens(long_prompt)} -> "
          f"~{estimate_tokens(truncated)} tokens, identity head kept)")

    print("test_qwen_llama_wiring: parse_llama_output on canned outputs...")
    canned = ("\n\nLoading model... |\nbuild      : b0-fake\nmodel      : m\n"
              "ftype      : Q4_K_M\nmodalities : text\n\navailable commands:\n"
              "  /exit or Ctrl+C     stop or exit\n\n\n\n"
              "> <|im_start|>user\nBuild a page<|im_end|>\n<section>gen</section>\n\n"
              "[ Prompt: 25.9 t/s | Generation: 12.8 t/s ]\n\n\nExiting...\n")
    gen, pt, gt = parse_llama_output(
        canned, "<|im_start|>user\nBuild a page<|im_end|>")
    assert gen == "<section>gen</section>", repr(gen)
    assert pt == 25.9 and gt == 12.8, (pt, gt)
    print("  parsing OK (echo shape, timings read)")

    print("test_qwen_llama_wiring: parse_llama_output, no-echo shape...")
    no_echo = ("\n\nLoading model... |\nbuild      : b0-unknown\nmodel      : m\n"
               "ftype      : Q4_K_M\nmodalities : text\n\navailable commands:\n"
               "  /exit or Ctrl+C     stop or exit\n\n\n\n"
               "<div>fake generated code</div>\n\n"
               "[ Prompt: 22.4 t/s | Generation: 4.5 t/s ]\n\n\nExiting...\n")
    gen, pt, gt = parse_llama_output(no_echo, "<|im_start|>user\nBuild a page<|im_end|>")
    assert gen == "<div>fake generated code</div>", repr(gen)
    assert pt == 22.4 and gt == 4.5, (pt, gt)
    print("  no-echo OK (banner stripped, generation + timings read)")

    print("test_qwen_llama_wiring: _truncate_at_stop, multi-file...")
    # Multi-file (6 Dec 2026): do NOT cut at the first </html> when
    # more files follow it. Cut at === END ===, or at the first fake
    # turn after the last file marker.
    multi = ("plan: build it\nanswer:\n=== style.css ===\nbody { color: red; }\n"
             "=== index.html ===\n<html><body>x</body></html>\n=== END ===\n"
             "assistant: more text\n")
    out = _truncate_at_stop(multi)
    assert "</html>" in out and "=== END ===" not in out, repr(out)
    assert "assistant: more" not in out, repr(out)
    multi2 = ("=== style.css ===\nbody { color: red; }\n"
              "=== index.html ===\n<html><body>x</body></html>\n"
              "<|im_start|>user\nfake turn\n")
    out2 = _truncate_at_stop(multi2)
    assert "</html>" in out2 and "<|im_start|>" not in out2, repr(out2)
    # Single file still cuts at the first </html>.
    single = "<html><body>x</body></html>\n" + "junk" * 5
    assert _truncate_at_stop(single).endswith("</html>"), repr(single)
    print("  multi-file truncation OK (END marker, fake turn, single-file)")

    print("test_qwen_llama_wiring: llama_generate against a fake llama-cli...")
    with tempfile.TemporaryDirectory() as tmp:
        fake = os.path.join(tmp, "fake-llama-cli")
        with open(fake, "w", encoding="utf-8") as f:
            f.write(_FAKE_CLI)
        os.chmod(fake, 0o755)
        if os.name == "nt":
            bat = fake + ".bat"
            with open(bat, "w", encoding="utf-8") as f:
                f.write("@set PYTHONIOENCODING=utf-8\n")
                f.write(f'@"{sys.executable}" "{fake}" %*\n')
            fake = bat
        argv_file = os.path.join(tmp, "argv.txt")
        model = os.path.join(tmp, "model.gguf")
        with open(model, "w", encoding="utf-8") as f:
            f.write("fake")
        out = llama_generate(model, "<|im_start|>user\nBuild a page<|im_end|>",
                             max_tokens=10, temperature=0.2,
                             llama_cli=fake, timeout=60,
                             extra_args=["--argv-file", argv_file])
        assert out == ("<|im_start|>user\nBuild a page<|im_end|>"
                       "<div>fake generated code</div>"), repr(out)
        argv = open(argv_file, encoding="utf-8").read()
        assert "-st" in argv, argv
        assert "-c 2048" in argv and "-n 10" in argv, argv
        assert "--ignore-eos" not in argv, argv
        print("  fake llama-cli OK (prompt echoed, continuation parsed, "
              "flags -st/-c/-n passed, --ignore-eos off — GGUF EOS stops it)")
        out = llama_generate(model, "<|im_start|>user\nBuild a page<|im_end|>",
                             max_tokens=10, temperature=0.2,
                             llama_cli=fake, timeout=60,
                             extra_args=["--no-echo", "--argv-file", argv_file])
        assert out == ("<|im_start|>user\nBuild a page<|im_end|>"
                       "<div>fake generated code</div>"), repr(out)
        print("  fake llama-cli OK (no-echo shape: banner stripped, "
              "continuation parsed)")
        # Termux shape (3 Dec 2026 phone bakery test): the generation
        # and the timing line land on STDERR, stdout has only the
        # banner. The runner must parse the combined output, or it
        # returns an empty generation and saves just the prompt.
        out = llama_generate(model, "<|im_start|>user\nBuild a page<|im_end|>",
                             max_tokens=10, temperature=0.2,
                             llama_cli=fake, timeout=60,
                             extra_args=["--stderr-gen", "--argv-file", argv_file])
        assert out == ("<|im_start|>user\nBuild a page<|im_end|>"
                       "<div>fake generated code</div>"), repr(out)
        print("  fake llama-cli OK (stderr-gen shape: generation on "
              "stderr found via combined output, timing parsed)")
        # Termux shape (4 Dec 2026 phone diagnostic): the real
        # llama-cli writes the generation straight to the TERMINAL,
        # bypassing BOTH pipes — `> out.txt 2> err.txt` leaves both
        # files at 0 bytes. The pipe path therefore returns an empty
        # generation (reproducing the bug), while the pty path gives
        # the child a terminal, so it writes there and the parent
        # captures it. Prove both halves.
        prompt_file = os.path.join(tmp, "p.txt")
        with open(prompt_file, "w", encoding="utf-8") as f:
            f.write("<|im_start|>user\nBuild a page<|im_end|>")
        combined_pipe, _rc = _run_llama_cli_pipe(
            [fake, "-m", model, "-f", prompt_file,
             "-n", "10", "--temp", "0.2", "--no-display-prompt",
             "--log-disable", "-st", "-c", "2048",
             "--tty-only", "--argv-file", argv_file], timeout=60)
        gen_pipe, _, _ = parse_llama_output(combined_pipe,
                                            "<|im_start|>user\nBuild a page<|im_end|>")
        assert gen_pipe == "", repr(gen_pipe)
        print("  pipe path OK (--tty-only fake writes nothing to a pipe: "
              "empty generation, the Termux bug reproduced)")
        if _HAVE_PTY:
            out = llama_generate(model, "<|im_start|>user\nBuild a page<|im_end|>",
                                 max_tokens=10, temperature=0.2,
                                 llama_cli=fake, timeout=60,
                                 extra_args=["--tty-only", "--argv-file", argv_file])
            assert out == ("<|im_start|>user\nBuild a page<|im_end|>"
                           "<div>fake generated code</div>"), repr(out)
            print("  pty path OK (--tty-only fake writes to the pty: "
                  "generation captured, timing 3.2/4.3 parsed — the fix)")
            # /dev/tty shape (4 Dec 2026, phone): the real llama-cli
            # writes to /dev/tty — its CONTROLLING terminal. Without
            # start_new_session=True the child's controlling terminal
            # stays the user's real terminal, so the text goes to the
            # screen and the parent captures nothing. With it, the
            # pty slave becomes the controlling terminal, so /dev/tty
            # IS the pty and the parent captures it.
            out = llama_generate(model, "<|im_start|>user\nBuild a page<|im_end|>",
                                 max_tokens=10, temperature=0.2,
                                 llama_cli=fake, timeout=60,
                                 extra_args=["--tty-dev", "--argv-file", argv_file])
            assert out == ("<|im_start|>user\nBuild a page<|im_end|>"
                           "<div>fake generated code</div>"), repr(out)
            print("  pty path OK (--tty-dev fake writes to /dev/tty: "
                  "generation captured via the pty slave as controlling "
                  "terminal — start_new_session fix)")
        state_file = os.path.join(tmp, "ctx-state.txt")
        out = llama_generate(model, "<|im_start|>user\nBuild a page<|im_end|>",
                             max_tokens=10, temperature=0.2,
                             llama_cli=fake, timeout=60,
                             extra_args=["--context-error-once",
                                         "--state-file", state_file,
                                         "--argv-file", argv_file])
        assert out == ("<|im_start|>user\nBuild a page<|im_end|>"
                       "<div>fake generated code</div>"), repr(out)
        assert os.path.exists(state_file), "retry never happened"
        assert "exceeds the available context size" not in out, repr(out)
        print("  fake llama-cli OK (context error once: retried shorter, "
              "then succeeded; error text never returned as code)")
        try:
            llama_generate(model, "<|im_start|>user\nBuild a page<|im_end|>",
                           max_tokens=10, temperature=0.2,
                           llama_cli=fake, timeout=60,
                           extra_args=["--context-error"])
        except RuntimeError as e:
            assert "context overflow" in str(e), str(e)
        else:
            raise AssertionError(
                "llama_generate must raise on a permanent context "
                "overflow, not return the error text as code")
        print("  fake llama-cli OK (permanent context error: raises "
              "RuntimeError after retries)")

    print("test_qwen_llama_wiring: agent loop with demo generator...")
    with tempfile.TemporaryDirectory() as tmp:
        mem = os.path.join(tmp, "memory")
        res = _al.run("Build a landing page for a bakery", None, None,
                      None, "", mem, generator=_al._demo_generator)
        assert res["code"].startswith("<!DOCTYPE html"), res["code"][:40]
        assert res["tests"] and res["tests"][0]["ok"] and res["rounds"] == 0
        assert res["steps"][-1] == "Test the result"
        print("  agent loop OK (demo generator, test passed)")
    print("test_qwen_llama_wiring: all asserts passed.")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="ShriSmriti 3B Coder agent loop on laptop/phone "
                    "(Termux + llama.cpp).",
        allow_abbrev=False)
    ap.add_argument("--request", "--prompt", default=None,
                    help="What to build/fix (e.g. 'build me a landing "
                         "page for a bakery'). --prompt is an alias.")
    ap.add_argument("--prompt-file", default=None,
                    help="Read the request from a file instead.")
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help="GGUF model file (default: %(default)s).")
    ap.add_argument("--library", default=DEFAULT_LIBRARY,
                    help="Library directory (default: %(default)s).")
    ap.add_argument("--index", default=DEFAULT_INDEX,
                    help="Prebuilt retriever index (default: %(default)s).")
    ap.add_argument("--memory", default=DEFAULT_MEMORY,
                    help="Self-memory directory (default: %(default)s).")
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS,
                    help="Tokens per generation (default: %(default)s). "
                         "A bakery page needs 1500 (plan ~300 + code "
                         "~800-1000). A quick test: 50.")
    ap.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE,
                    help="Sampling temperature (default: %(default)s).")
    ap.add_argument("--context", type=int, default=DEFAULT_CONTEXT,
                    help="llama-cli context -c (default: %(default)s). "
                         "Use 3072 for the 1500-token bakery test "
                         "(prompt ~700 + 1500 gen = ~2200 > 2048).")
    ap.add_argument("--max-fix-rounds", type=int, default=2,
                    help="Regenerations after a failed test "
                         "(default: %(default)s).")
    ap.add_argument("--threads", type=int, default=0,
                    help="llama-cli threads (0 = all cores, "
                         "e.g. -t 4 to keep the phone responsive).")
    ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT,
                    help="Seconds allowed per llama-cli call "
                         "(default: %(default)s).")
    ap.add_argument("--llama-cli", default=DEFAULT_LLAMA_CLI,
                    help="llama-cli binary (default: %(default)s).")
    ap.add_argument("--output", default=None,
                    help="Write the delivered code to this file "
                         "(e.g. bakery.html). For a single file.")
    ap.add_argument("--output-dir", default=None,
                    help="Write each delivered file into this folder, "
                         "using its own filename (e.g. sweets-website). "
                         "Use this for a multi-file website — one "
                         "command, all files out.")
    ap.add_argument("--demo", action="store_true",
                    help="No model: demo generator, exercises the loop.")
    ap.add_argument("--test", action="store_true",
                    help="Wiring self-test, no model needed.")
    args = ap.parse_args(argv)

    if args.test:
        test_qwen_llama_wiring()
        return 0

    request = args.request
    if args.prompt_file:
        with open(args.prompt_file, encoding="utf-8") as f:
            request = f.read().strip()
    if not request:
        ap.error("--request is required (or --prompt-file).")

    # Rough time estimate at the phone's/laptop's measured llama.cpp
    # speed, so the user knows what they signed up for.
    n_files = len(_al._expected_files(request))
    if n_files >= 2:
        # Sequential multi-file (6 Dec 2026): one generation per
        # file, each with its own fix rounds.
        worst_gens = n_files * (1 + args.max_fix_rounds)
    else:
        worst_gens = 1 + args.max_fix_rounds
    prompt_tokens = prompt_token_budget(args.context, args.max_tokens)
    per_gen_phone = (LOAD_S + prompt_tokens / PHONE_PROMPT_TPS
                     + args.max_tokens / PHONE_GEN_TPS)
    per_gen_laptop = (LOAD_S + prompt_tokens / PHONE_PROMPT_TPS
                      + args.max_tokens / LAPTOP_GEN_TPS)
    print(f"Request: {request}")
    print(f"Plan: up to {worst_gens} generation(s) x {args.max_tokens} "
          f"tokens, context {args.context}. At ~{PHONE_GEN_TPS} tok/s on "
          f"the phone that is up to ~{worst_gens * per_gen_phone / 60:.0f} "
          f"minutes; on the laptop (~{LAPTOP_GEN_TPS} tok/s) up to "
          f"~{worst_gens * per_gen_laptop / 60:.0f} minutes. "
          f"Progress lines print while it works.")

    index = load_or_build_index(args.library, args.index)

    if args.demo:
        print("Demo mode: no model, built-in demo page as the generator.")
        generator = _al._demo_generator
    else:
        if not os.path.exists(args.model):
            print(f"ERROR: model not found: {args.model}")
            print("It must be in this folder, or pass its path with --model.")
            return 1
        print(f"Model: {args.model} "
              f"({os.path.getsize(args.model) / 1e9:.2f} GB)")
        print(f"llama-cli: {args.llama_cli} "
              f"(threads: {args.threads or 'all'}, "
              f"context: {args.context})")
        generator = make_generator(args.model, args.max_tokens,
                                   args.temperature,
                                   context=args.context,
                                   llama_cli=args.llama_cli,
                                   threads=args.threads,
                                   timeout=args.timeout)

    t0 = time.time()
    res = _al.run(request, None, None, index, args.library, args.memory,
                  max_fix_rounds=args.max_fix_rounds, generator=generator,
                  output_dir=args.output_dir)
    total = time.time() - t0

    print("=" * 60)
    print("Steps:")
    for i, s in enumerate(res["steps"], 1):
        print(f"  {i}. {s}")
    print(f"Rounds: {res['rounds']}  "
          f"Files used: {len(res['snippets_used'])}")
    for t in res["tests"]:
        print(f"Test round {t['round']} ({t.get('file') or t['kind']}): "
              + ("OK" if t["ok"] else "FAILED: " + "; ".join(t["errors"])))
    print(f"Total time: {total:.1f}s")
    print("=" * 60)
    print(res["code"])
    files = res.get("files") or []
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        for name, fcode in files:
            if not name:
                continue
            path = os.path.join(args.output_dir, name)
            parent = os.path.dirname(path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(fcode)
            print(f"Saved to {path}")
        if not files:
            print("No files to save.")
    elif args.output:
        if len(files) == 1:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(files[0][1])
            print(f"\nSaved to {args.output}")
        elif len(files) > 1:
            # Multi-file result but only --output given: save each
            # file beside it, using its own filename.
            outdir = os.path.dirname(args.output) or "."
            for name, fcode in files:
                if not name:
                    continue
                path = os.path.join(outdir, name)
                with open(path, "w", encoding="utf-8") as f:
                    f.write(fcode)
                print(f"Saved to {path}")
            print("Tip: use --output-dir for a multi-file website.")
        else:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(res["code"])
            print(f"\nSaved to {args.output}")
    # Multi-file (6 Dec 2026): several tests per round (one per file)
    # — ok means EVERY test in the LAST round passed.
    tests = res.get("tests") or []
    last_round = max((t.get("round", 0) for t in tests), default=0)
    last_tests = [t for t in tests if t.get("round", 0) == last_round]
    ok = bool(last_tests) and all(t.get("ok") for t in last_tests)
    # Always save a memory note (success or failure) with the real
    # evidence — see save_run_memory in Shrismriti_agent_loop.py.
    _al.save_run_memory(args.memory, request, res, engine="llama.cpp")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
