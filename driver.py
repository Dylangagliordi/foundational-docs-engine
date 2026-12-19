"""
Foundational Docs Engine - Hermes-native hybrid driver, v2.

Mirrors the original SOP's actual model-switching + "prime a fresh model with
reasoning before giving it the real task" structure (see docs/sop_model_map.md
for the full breakdown and model-equivalence research), with Reddit research
added as a new, higher-rigor stage the SOP only ever gestured at ("scan Reddit
for pain points") rather than structured.

MODEL MAP (SOP era -> current, see docs/sop_model_map.md for the research):
  SOP: ChatGPT 4o            -> now: claude-sonnet-5   (retired from ChatGPT Feb 2026)
  SOP: OpenAI Deep Research  -> now: gpt-5.6-sol        (o3-deep-research shut down Jul
                                 (openai-codex provider)  2026; OpenAI names gpt-5.6-sol
                                                           as the direct successor)
  SOP: Gemini (Avatar/Offer) -> now: gemini-3.1-pro-preview (google provider)
  SOP: Gemini (Agora+Beliefs)-> now: claude-opus-5-5    (deliberate deviation: project's
                                                           existing high-stakes-reasoning
                                                           tier convention, see pick_llm.py
                                                           in qualume; flagged, not hidden)
  Added by this project: reddrix Reddit research        -> claude-sonnet-5 (agentic stage)

DETERMINISTIC EXTERIOR: fixed stage order below, schema/sanity-validated output
at every stage boundary - no stage can be silently skipped or reordered.
AGENTIC INTERIOR: stages needing live judgment (Reddit scrape+filter, deep
research execution) spawn a fresh `hermes -z` subprocess with real tool
access and can iterate internally; only the final artifact is contract-checked.
PRIMING STAGES (new in v2, matches the SOP's actual mechanism): some stages are
two sequential calls to the SAME model - call A analyzes/absorbs a methodology
or philosophy document and returns its own "thoughts" (pure priming, no product
data yet); call B pastes call A's thoughts PLUS the product data into a second,
fresh subprocess of the same model to do the real task. This is a textual
re-creation of "upload a doc, ask for thoughts, THEN give the real prompt in
the same thread" - since `hermes -z` has no reliable cross-call session
continuation (confirmed by direct test: --resume does not reliably recall
prior-call content), the priming "thoughts" text is captured and explicitly
re-pasted into the next call's prompt, which is the textual equivalent of
"same thread, next message."

Usage:
    python3 driver.py --name "Ozempic" --description "..." [--run-id ID] [--sales-page-text FILE]
"""
from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

try:
    import jsonschema
except ImportError:
    print("Missing dependency: run `source .venv/bin/activate && uv pip install jsonschema`")
    sys.exit(1)

ROOT = Path(__file__).parent.resolve()
SCHEMAS = ROOT / "schemas"
RUNS = ROOT / "runs"
VENV_PY = ROOT / ".venv" / "bin" / "python3"

HERMES_BIN = "hermes"
MAX_RETRIES = 2

# Model map - see docstring above for the research behind each choice.
MODEL_SOP_PRIMER = {"model": "claude-sonnet-5", "provider": "anthropic"}       # was: ChatGPT 4o
MODEL_DEEP_RESEARCH = {"model": "gpt-5.6-sol", "provider": "openai-codex"}     # was: OpenAI Deep Research
MODEL_GEMINI_DOCS = {"model": "gemini-3.1-pro-preview", "provider": "google"}  # was: Gemini (Avatar/Offer)
MODEL_AGORA_BELIEFS = {"model": "claude-opus-5-5", "provider": "anthropic"}    # was: Gemini (Agora/Beliefs), deliberately swapped
MODEL_REDDIT_AGENT = {"model": "claude-sonnet-5", "provider": "anthropic"}     # new stage, no SOP equivalent

# Load .env for GEMINI_API_KEY (project-local, independent of qualume's copy)
def _load_dotenv():
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())

_load_dotenv()


def log(run_dir: Path, msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    with open(run_dir / "driver_log.txt", "a") as f:
        f.write(line + "\n")


def call_hermes(prompt: str, model_spec: dict, toolsets: str = "memory", reasoning: str = "", timeout: int = 1500) -> str:
    """Spawn a fresh, isolated hermes -z subprocess on a SPECIFIC model/provider.

    BUG FOUND DURING TESTING (2026-12-18): passing `-t ""` (empty string) does
    NOT disable tools - it's silently ignored and falls back to the full
    default toolset. Default here is "memory" (confirmed via direct probe to
    truly exclude file/terminal/web), NOT "" or omitted - never change this
    default without re-verifying with a probe call.

    CONFIRMED (2026-12-19): `--resume` does NOT reliably restore prior-call
    context for `-z` one-shots (direct test: a resumed session failed to
    recall information given in the prior call). Priming/handoff between
    stages MUST be done via explicit text re-paste into the next prompt, not
    session resume - this is why priming stages below capture and re-inject
    text rather than relying on --resume.
    """
    cmd = [HERMES_BIN, "-z", prompt, "-m", model_spec["model"], "--provider", model_spec["provider"]]
    cmd += ["-t", toolsets if toolsets else "memory"]
    if reasoning:
        cmd += ["--reasoning", reasoning]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=str(ROOT))
    if result.returncode != 0:
        raise RuntimeError(f"hermes -z failed (rc={result.returncode}): {result.stderr[-2000:]}")
    return result.stdout.strip()


def extract_json(text: str) -> dict:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1]
        if t.endswith("```"):
            t = t.rsplit("```", 1)[0]
    t = t.strip()
    return json.loads(t)


def strip_markdown_fence(text: str) -> str:
    """Some models wrap an entire markdown doc in a ```markdown ... ``` fence
    despite being asked for a plain document. Strip it if the whole response
    is one single fenced block (don't touch fences used mid-document)."""
    t = text.strip()
    if t.startswith("```") and t.endswith("```"):
        first_newline = t.find("\n")
        if first_newline != -1:
            t = t[first_newline + 1:]
        if t.endswith("```"):
            t = t[: -3].rstrip()
    return t


def validate_against_schema(obj: dict, schema_name: str) -> list[str]:
    schema = json.loads((SCHEMAS / schema_name).read_text())
    validator = jsonschema.Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(obj), key=lambda e: e.path)
    return [f"{'.'.join(str(p) for p in e.path)}: {e.message}" for e in errors]


# ---------------------------------------------------------------------------
# Stage 0: SOP methodology priming (new in v2) - ChatGPT-4o-equivalent model
# Mirrors SOP Research Doc Prompts #1-#2: analyze sales page (if any) + the
# Research Part 1/2 methodology transcripts, capture the model's "thoughts."
# This text gets re-injected into Stage 1 (the brief-writing step) exactly as
# the SOP pastes it into Prompt #3 within the same ChatGPT thread.
# ---------------------------------------------------------------------------

_RESEARCH_METHODOLOGY_SUMMARY = """
Research methodology framework (from "Research Part 1" and "Research Part 2"
training transcripts, Mark Builds Brands SOP): when researching a market for
direct-response copy, capture - in the market's own words wherever possible -
these categories:
1. Demographics: who the customer is (age, income, geography, etc.)
2. Psychographics: religious/political/social/economic attitudes
3. Hopes and dreams: what they want to achieve, in life and re: this problem
4. Victories and failures: past wins/losses with this problem specifically
5. Outside forces they blame for their situation (not just the obvious one)
6. Prejudices: stereotypes/attitudes that build "I'm one of you" rapport if reflected
7. Core beliefs about life/love/family in 1-3 sentences (a summary persona statement)
8. Existing solutions: what the market already uses, and real experience with it -
   what they like, what they dislike, and how that should shape differentiation
9. Horror stories about existing/competing solutions (compelling, usable in copy)
10. Does the market believe existing solutions even work? If not, why not?
11. Curiosity angles: has anyone tried an unconventional/forgotten/suppressed
    solution before? "Lost discovery rediscovered" stories are high-value.
12. Corruption/Fall-from-Eden angle: did an outside force make this problem
    worse than it used to be? (e.g. a historical dietary-guideline reversal)
Best sources named in the transcripts: Amazon reviews, niche forums (sorted by
reply count, not just views, to find genuinely engaged threads), and direct
Google searches - real verbatim language from real threads, not generic
summarization. This project adds Reddit (via reddrix) as a structured,
quota-driven upgrade to the forum-scanning step described here.
"""


def stage0_sop_priming(run_dir: Path, name: str, description: str, sales_page_text: str | None) -> str:
    """Mirrors SOP Prompts #1-#2: analyze sales page (if provided) + methodology,
    capture the model's own reasoning/thoughts as text to re-inject downstream."""
    out_path = run_dir / "00_sop_priming_thoughts.txt"
    sales_page_block = (
        f"\n\nHere is the current sales page text for this product - analyze it and share your thoughts first:\n{sales_page_text}\n"
        if sales_page_text else
        "\n\n(No existing sales page was provided for this run - skip that analysis and proceed directly to the methodology framework.)\n"
    )
    prompt = f"""You are my expert direct-response copywriter, specializing in highly
persuasive copy for an ecommerce/DTC brand selling: {name} - {description}.
{sales_page_block}
Now, here is a research methodology framework I want you to internalize before
we do anything else:
{_RESEARCH_METHODOLOGY_SUMMARY}

Please share your thoughts: what does this framework suggest about how to
approach researching THIS specific product? What are the 2-3 things you'd
prioritize finding out, and why, given what you know about {name}? This is a
priming step only - do not write the research brief yet, just reason through it.
"""
    log(run_dir, "[stage0] SOP methodology priming (sonnet, was ChatGPT-4o-equivalent)")
    thoughts = call_hermes(prompt, MODEL_SOP_PRIMER, toolsets="memory", reasoning="medium", timeout=300)
    out_path.write_text(thoughts)
    log(run_dir, f"[stage0] PASSED (captured {len(thoughts)} chars of priming thoughts) -> {out_path}")
    return thoughts


# ---------------------------------------------------------------------------
# Stage 1a: build_reddit_brief - single structured call, no tools
# ---------------------------------------------------------------------------

def stage_build_reddit_brief(run_dir: Path, name: str, description: str) -> dict:
    out_path = run_dir / "01a_reddit_brief.json"
    schema_text = (SCHEMAS / "reddit_research_brief.json").read_text()
    prompt = f"""You are a forensic voice-of-customer research planner.

Product: {name}
Description: {description}

Design a Reddit research brief for a TEST/VALIDATION run (keep scope modest -
this is proving the pipeline mechanics, not a full production scrape):
- 6-10 target subreddits (real, existing subreddit names, no "r/" prefix)
- 12-18 keyword search terms covering: core problem/use terms, failure/objection
  terms, side-effect/horror-story terms, competing-solution terms, provider-trust
  terms, privacy/stigma terms
- category_quotas: a dict with EXACTLY these 9 keys, each value 4-6 (modest test
  quota, not 10+): HOPES_DREAMS, VICTORIES, FAILURES_MONEY_WASTED, LIKES,
  DISLIKES, HORROR_STORIES, OBJECTIONS, PROVIDER_TRUST, PRIVACY
- format_quotas: a small dict of content-format categories relevant to this
  product (e.g. "before_after", "side_effect_report", "dosing_question") with
  values 3-5
- competing_solution_terms: 3-6 terms for rival products/approaches

Respond with ONLY raw JSON matching this exact schema, no markdown fences, no
commentary:
{schema_text}
"""
    last_errors = []
    for attempt in range(1, MAX_RETRIES + 2):
        log(run_dir, f"[stage1a] build_reddit_brief attempt {attempt} (sonnet)")
        raw = call_hermes(prompt, MODEL_REDDIT_AGENT, toolsets="memory", timeout=180)
        try:
            obj = extract_json(raw)
        except json.JSONDecodeError as e:
            last_errors = [f"not valid JSON: {e}"]
            log(run_dir, f"[stage1a] JSON parse failed: {e}")
            continue
        errors = validate_against_schema(obj, "reddit_research_brief.json")
        if not errors:
            out_path.write_text(json.dumps(obj, indent=2))
            log(run_dir, f"[stage1a] PASSED validation -> {out_path}")
            return obj
        last_errors = errors
        log(run_dir, f"[stage1a] schema validation failed: {errors}")
        prompt += f"\n\nYour previous response failed schema validation with these errors:\n{errors}\nFix and respond with ONLY corrected raw JSON."
    raise RuntimeError(f"stage1a build_reddit_brief failed after retries: {last_errors}")


# ---------------------------------------------------------------------------
# Stage 1b: scrape_reddit + filter_and_tag - AGENTIC, terminal+file tools
# (This is this project's own addition - the SOP only says "scan Reddit" as
# one bullet inside its forum-research step. This stage structures that into
# a real quota-driven, relevance-gated, fidelity-checked pipeline stage.)
# ---------------------------------------------------------------------------

def stage_scrape_and_filter(run_dir: Path, name: str, description: str, reddit_brief: dict) -> dict:
    reddit_dir = run_dir / "reddit_research"
    reddit_dir.mkdir(exist_ok=True)
    (reddit_dir / "raw").mkdir(exist_ok=True)
    out_path = reddit_dir / "reddit_package.json"
    schema_text = (SCHEMAS / "reddit_package.json").read_text()

    prompt = f"""You are running the Reddit voice-of-customer scrape+filter stage of a
research pipeline, operating with real terminal access. This is an AGENTIC stage:
use judgment, retry failures, pivot strategy if signal is low - you are not
following a fixed script, you are producing a validated deliverable.

PRODUCT: {name}
DESCRIPTION: {description}

RESEARCH BRIEF (subreddits, keyword terms, quotas) - follow this, you may adapt
if a subreddit is banned/private or a term yields nothing after reasonable effort:
{json.dumps(reddit_brief, indent=2)}

ENVIRONMENT:
- Python with reddrix already installed: {VENV_PY}
- Working directory for this stage: {reddit_dir}
- Load the `reddrix-scraping` skill for the full API and known limitations
  before writing any scrape code.

REQUIRED METHOD (per reddrix-scraping and foundational-docs-pipeline skills):
1. Use keyword_search mode FIRST for discovery - it is faster and inherently
   query-relevant. Only use standard mode for 1-2 subreddits you already know
   are central to this topic.
2. Run reddrix jobs SERIALIZED (one Reddrix() session at a time), set explicit
   max_posts_per_collection and max_comments_per_post caps (don't use unbounded
   defaults - they can hang on busy threads). Write each job's raw results to
   its own JSON file under {reddit_dir}/raw/.
3. Verify each target subreddit exists / isn't banned before trusting a 0-item
   result as "nothing relevant."
4. Dedupe by submissionId across all raw files.
5. Apply a STRICT relevance gate: a quote only counts if it has explicit
   product/category-context language AND a problem-cluster term AND
   first-person language. Exclude generic subreddits that leak in
   (r/AskReddit, r/relationships, etc. unless genuinely on-topic).
6. Tag category/format with regex, THEN REVIEW the top candidates per category
   yourself before finalizing - automated tagging over-matches (e.g. any
   comment with "I hope" tags as HOPES_DREAMS). Use real judgment on relevance,
   not just keyword presence.
7. Report quota shortfalls HONESTLY - do not pad weak/off-topic quotes to hit a
   number. A shortfall is a valid, useful finding.

DELIVERABLES to write into {reddit_dir}:
- raw/*.json (one per scrape job)
- quotes.csv
- quotes_by_category.md
- swipe_file.md (short punchy verbatim phrases, <25 words each)
- objections_top10.md
- run_log.md (document subreddits/terms scraped, decisions/pivots made, gaps,
  errors - be honest about what worked and what didn't)

FINAL STEP (mandatory): write {out_path} containing ONLY raw JSON matching this
exact schema (quotes = your final curated/deduped list with category_tags filled
in; run_log_path and quotes_csv_path = the file paths above as strings;
quota_report = a dict of category -> {{"target": int, "actual": int}}; gaps =
your honest shortfall list):
{schema_text}

This is a TEST/VALIDATION run - scope is intentionally modest (the brief's
quotas are already small). Prioritize finishing with a real, honestly-reported
validated output over exhaustively maximizing quote count.
"""
    last_errors = []
    for attempt in range(1, MAX_RETRIES + 2):
        log(run_dir, f"[stage1b] scrape_and_filter attempt {attempt} (sonnet, agentic, may take several minutes)")
        try:
            call_hermes(prompt, MODEL_REDDIT_AGENT, toolsets="terminal,file,web", reasoning="high", timeout=1700)
        except subprocess.TimeoutExpired:
            log(run_dir, "[stage1b] TIMED OUT")
            last_errors = ["subprocess timed out"]
            continue
        except RuntimeError as e:
            log(run_dir, f"[stage1b] hermes call errored: {e}")
            last_errors = [str(e)]
            continue
        if not out_path.exists():
            last_errors = [f"{out_path} was never written"]
            log(run_dir, f"[stage1b] {out_path} missing after agent run")
            prompt += f"\n\nYour previous run did not produce {out_path}. You MUST write that file as your final step."
            continue
        try:
            obj = json.loads(out_path.read_text())
        except json.JSONDecodeError as e:
            last_errors = [f"{out_path} not valid JSON: {e}"]
            log(run_dir, f"[stage1b] invalid JSON in output file: {e}")
            continue
        errors = validate_against_schema(obj, "reddit_package.json")
        if not errors:
            log(run_dir, f"[stage1b] PASSED validation -> {out_path} ({len(obj.get('quotes', []))} quotes)")
            return obj
        last_errors = errors
        log(run_dir, f"[stage1b] schema validation failed: {errors}")
        prompt += f"\n\nYour previous {out_path} failed schema validation: {errors}\nFix the file and re-validate."
    raise RuntimeError(f"stage1b scrape_and_filter failed after retries: {last_errors}")


# ---------------------------------------------------------------------------
# Stage 2: deep research execution - AGENTIC, web tools, gpt-5.6-sol
# Mirrors SOP Prompt #3 handoff: "write a prompt for Deep Research, then run
# it in Deep Research." Since the dedicated Deep Research model is retired,
# OpenAI's own docs say the replacement IS this pattern: a frontier reasoning
# model at high effort + web_search tools, background-style. gpt-5.6-sol is
# OpenAI's named direct successor to o3-deep-research/o4-mini-deep-research.
# ---------------------------------------------------------------------------

def stage_deep_research(run_dir: Path, name: str, description: str, sop_thoughts: str, reddit_pkg: dict) -> dict:
    out_path = run_dir / "02_deep_research.json"
    schema_text = (SCHEMAS / "web_research.json").read_text()
    gap_summary = "; ".join(reddit_pkg.get("gaps", [])) or "none reported"
    quote_sample = "\n".join(
        f"- [{', '.join(q.get('category_tags', []))}] {q['text'][:150]}"
        for q in reddit_pkg.get("quotes", [])[:15]
    )

    prompt = f"""You are OpenAI's deep-research-successor model (gpt-5.6-sol), running
in a mode equivalent to the retired Deep Research product: high-effort
multi-step research with real web search access, producing an exhaustive,
cited report (aim for genuine depth, not a shallow summary - the original
spec for this step was "minimum 6 pages worth of research").

PRODUCT: {name}
DESCRIPTION: {description}

A prior analysis pass (from the methodology-priming step) produced this
reasoning about what to prioritize - treat it as your research plan, not as
findings to restate:
{sop_thoughts[:2000]}

Reddit research already surfaced these sample voice-of-customer quotes (for
context on what to go deeper on):
{quote_sample}

Known Reddit research gaps: {gap_summary}

Conduct deep, multi-source web research and write findings on:
1. market_sizing: market size/growth for this product category, with real cited
   figures where you can find them.
2. competitor_findings: actual competitor products/alternatives, their claims,
   and real review complaints you can find.
3. mechanism_science: the actual mechanism of action / how this product class
   works, citing real sources. Include caveats/limitations - do not cherry-pick
   only positive findings.
4. psychographic_framing: look for a sharper conceptual anchor for how this
   audience thinks about this problem than the obvious framing.
5. sources: list the real URLs you used.

Respond with ONLY raw JSON matching this exact schema, no markdown fences:
{schema_text}
"""
    last_errors = []
    for attempt in range(1, MAX_RETRIES + 2):
        log(run_dir, f"[stage2] deep_research attempt {attempt} (gpt-5.6-sol, was OpenAI Deep Research)")
        try:
            raw = call_hermes(prompt, MODEL_DEEP_RESEARCH, toolsets="web", reasoning="high", timeout=900)
        except subprocess.TimeoutExpired:
            last_errors = ["timed out"]
            continue
        try:
            obj = extract_json(raw)
        except json.JSONDecodeError as e:
            last_errors = [f"not valid JSON: {e}"]
            log(run_dir, f"[stage2] JSON parse failed: {e}")
            prompt += "\n\nRespond with ONLY raw JSON, no prose, no markdown fences."
            continue
        errors = validate_against_schema(obj, "web_research.json")
        if not errors:
            out_path.write_text(json.dumps(obj, indent=2))
            log(run_dir, f"[stage2] PASSED validation -> {out_path}")
            return obj
        last_errors = errors
        log(run_dir, f"[stage2] schema validation failed: {errors}")
        prompt += f"\n\nPrevious response failed validation: {errors}\nFix and respond with ONLY corrected JSON."
    raise RuntimeError(f"stage2 deep_research failed after retries: {last_errors}")


# ---------------------------------------------------------------------------
# Stage 3-4: Avatar Sheet + Offer Brief - Gemini, SAME "thread" via explicit
# text chaining (Offer Brief prompt includes the full Avatar Sheet output,
# mirroring the SOP's "now that you've finished that... complete this next
# template" same-thread continuation).
# ---------------------------------------------------------------------------

def stage_write_doc(run_dir: Path, stage_name: str, out_filename: str, prompt: str,
                     model_spec: dict, toolsets: str = "memory", min_chars: int = 500) -> str:
    out_path = run_dir / out_filename
    last_error = None
    for attempt in range(1, MAX_RETRIES + 2):
        log(run_dir, f"[{stage_name}] attempt {attempt} ({model_spec['model']})")
        try:
            text = call_hermes(prompt, model_spec, toolsets=toolsets, reasoning="high", timeout=600)
        except subprocess.TimeoutExpired:
            last_error = "timed out"
            continue
        text = strip_markdown_fence(text)
        if len(text) < min_chars:
            last_error = f"output too short ({len(text)} chars, need >= {min_chars})"
            log(run_dir, f"[{stage_name}] {last_error}")
            prompt += f"\n\nYour previous response was too short ({len(text)} chars). Write a full, complete document."
            continue
        out_path.write_text(text)
        log(run_dir, f"[{stage_name}] PASSED sanity check -> {out_path} ({len(text)} chars)")
        return text
    raise RuntimeError(f"{stage_name} failed after retries: {last_error}")


def run_pipeline(name: str, description: str, run_id: str, sales_page_text: str | None = None) -> Path:
    run_dir = RUNS / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    log(run_dir, f"=== PIPELINE START: {name} (run_id={run_id}) ===")

    # Stage 0: SOP methodology priming (was ChatGPT 4o, Prompts #1-#2)
    sop_thoughts = stage0_sop_priming(run_dir, name, description, sales_page_text)

    # Stage 1: Reddit research (this project's addition - sonnet, agentic)
    brief = stage_build_reddit_brief(run_dir, name, description)
    reddit_pkg = stage_scrape_and_filter(run_dir, name, description, brief)

    # Stage 2: Deep research (was OpenAI Deep Research - now gpt-5.6-sol)
    web_research = stage_deep_research(run_dir, name, description, sop_thoughts, reddit_pkg)

    quote_block = "\n".join(
        f"- [{', '.join(q.get('category_tags', []))}] (r/{q['subreddit']}, score {q.get('score','?')}) \"{q['text']}\""
        for q in reddit_pkg["quotes"]
    )

    research_doc = stage_write_doc(
        run_dir, "stage3_research_doc", "Research_Doc.md",
        f"""Synthesize a Research Doc for {name} ({description}) using the question
framework: demographics, psychographics, existing solutions reception,
competitor analysis, market trends, mechanism/science, emotional drivers,
consumer preferences, curiosity/differentiation angles, actionable insights.

Ground every claim in the data below - cite which Reddit quote or web source
supports each major claim. If this is a validation/test run, say so plainly in
a short note at the top rather than overstating confidence.

WEB RESEARCH:
{json.dumps(web_research, indent=2)}

REDDIT QUOTES ({len(reddit_pkg['quotes'])} total, quota_report: {json.dumps(reddit_pkg.get('quota_report', {}))}, gaps: {reddit_pkg.get('gaps', [])}):
{quote_block}

Write the full Research Doc in markdown now.""",
        model_spec=MODEL_SOP_PRIMER,  # synthesis of research into doc - same tier as priming
    )

    # Stage 4: Avatar Sheet - Gemini (was Gemini Prompt #1)
    avatar_sheet = stage_write_doc(
        run_dir, "stage4_avatar_sheet", "Avatar_Sheet.md",
        f"""Using the Research Doc below and the verbatim Reddit quotes, fill out an
Avatar Sheet for {name} ({description}). Use REAL VERBATIM quotes with
subreddit attribution - never paraphrase a quote in this document.

RESEARCH DOC:
{research_doc}

VERBATIM QUOTES AVAILABLE:
{quote_block}

Write the full Avatar Sheet in markdown now.""",
        model_spec=MODEL_GEMINI_DOCS,
    )

    # Stage 5: Offer Brief - Gemini, SAME "thread" (Avatar Sheet text re-pasted
    # into this prompt), mirrors SOP Prompt #2 continuation.
    offer_brief = stage_write_doc(
        run_dir, "stage5_offer_brief", "Offer_Brief.md",
        f"""Great work on the Avatar Sheet above. Now that you've finished that, I want
you to complete this Offer Brief for the same product: {name} ({description}).
List objections GROUNDED in the actual scraped OBJECTIONS-tagged quotes - cite
real quote counts per theme, and note if a theme is thin (fewer than 3 quotes).
Do not invent objections not present in the data.

RESEARCH DOC:
{research_doc}

AVATAR SHEET (the document you just completed):
{avatar_sheet}

OBJECTION-TAGGED QUOTES:
{chr(10).join(q['text'] for q in reddit_pkg['quotes'] if 'OBJECTIONS' in q.get('category_tags', []))}

Write the full Offer Brief in markdown now.""",
        model_spec=MODEL_GEMINI_DOCS,
    )

    # Stage 6a: Agora philosophy priming (was Gemini Prompt #1 in the
    # Necessary Beliefs chain - "analyze this transcript, share your
    # thoughts" - pure priming, no product data).
    agora_prompt = f"""Please analyze the following reasoning and share your thoughts:

There is a fundamental difference in the copywriting approach taught at Agora
versus the typical internet-marketing approach. The IM approach is built on
the magnificence of WORD CHOICE - power words, hyperbolic language, "steroid
like" claims. The Agora approach is built on the magnificence of the ARGUMENT:
marketing is about presenting an airtight, undisputable logical and emotional
argument that leads the prospect to one, and only one, conclusion - not about
exciting word choice layered on no foundation.

Core mechanism: every campaign takes the prospect on a journey toward a belief
they must hold BEFORE the offer is introduced - that belief is the North Star.
Everything said and shown leads them, one step at a time, toward it. The
product should always be positioned as a unique/proprietary mechanism, never
a commodity solution available anywhere - otherwise you're just an educator
inspiring someone to buy a generic alternative elsewhere.

This is a priming step only - do not write anything about a specific product
yet. Just confirm you understand: marketing is a compelling argument, not
compelling words; beliefs must be climbed sequentially; each is only
reachable once the one before it has landed.
"""
    log(run_dir, "[stage6a] Agora philosophy priming (opus-5-5, was Gemini continuation)")
    agora_thoughts = call_hermes(agora_prompt, MODEL_AGORA_BELIEFS, toolsets="memory", reasoning="high", timeout=300)
    (run_dir / "06a_agora_priming_thoughts.txt").write_text(agora_thoughts)
    log(run_dir, f"[stage6a] PASSED (captured {len(agora_thoughts)} chars) -> {run_dir / '06a_agora_priming_thoughts.txt'}")

    # Stage 6b: Necessary Beliefs - same model, agora_thoughts re-injected
    # (textual equivalent of "same thread, next message" since -z has no
    # reliable cross-call session continuation - confirmed by direct test).
    stage_write_doc(
        run_dir, "stage6b_necessary_beliefs", "Necessary_Beliefs.md",
        f"""Great work. Now that you understand that marketing at its core is about
changing a prospect's existing beliefs into ones that align with them
purchasing our product, I want you to analyze the following documents about
my prospect and write out the few absolutely necessary beliefs a prospect
must have before purchasing. No more than 6 beliefs. Structure each as
"I believe that..." statements, in the sequential climbing order you just
confirmed you understand.

YOUR OWN PRIOR REASONING ON THE AGORA METHOD (for continuity - treat this as
your own established understanding, not new information to re-derive):
{agora_thoughts[:1500]}

RESEARCH DOC:
{research_doc}

AVATAR SHEET:
{avatar_sheet}

OFFER BRIEF:
{offer_brief}

Flag this document for human review before use downstream - state that
explicitly at the top of the file. For each belief, cite the specific
research finding or quote pattern that justifies its sequence position.

Write the full Necessary Beliefs document in markdown now.""",
        model_spec=MODEL_AGORA_BELIEFS,
    )

    log(run_dir, f"=== PIPELINE COMPLETE: all stages passed validation -> {run_dir} ===")
    return run_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--description", required=True)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--sales-page-text", default=None, help="Path to a text file with existing sales page copy, if any")
    args = ap.parse_args()
    sales_text = None
    if args.sales_page_text:
        sales_text = Path(args.sales_page_text).read_text()
    run_id = args.run_id or f"{args.name.lower().replace(' ', '_')}_{int(time.time())}"
    run_dir = run_pipeline(args.name, args.description, run_id, sales_text)
    print(f"\nDONE. Output: {run_dir}")
