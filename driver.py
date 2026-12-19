"""
Foundational Docs Engine - Hermes-native hybrid driver.

Deterministic exterior: fixed stage order below, every stage's output is written
to a file and schema/sanity-validated before the pipeline advances. No stage can
be silently skipped or reordered by an LLM deciding "it's unnecessary" - that
decision lives in this script, not in a model.

Agentic interior: stages that need live judgment (scrape_reddit+filter_and_tag,
web_research) spawn a FRESH `hermes -z` subprocess with real tool access
(terminal/file/web toolsets) and run as many internal turns as they need. They
are free to retry, pivot strategy, review candidates - the only contract is:
end state must be a file that validates against this stage's schema/sanity
check. Pure single-call stages (build_reddit_brief + the 4 doc-writing stages)
get one hermes -z call with no tools, text/JSON in, text/JSON out.

Each `hermes -z` subprocess call is a genuinely fresh, isolated Hermes agent
context - this is the native-Hermes answer to "step-by-step, fresh chat per
step" without needing a plugin that doesn't exist (advanced-delegation was
checked and does not exist in this install, see session note).

Usage:
    python3 driver.py --name "Ozempic" --description "..." [--run-id ID]
"""
from __future__ import annotations
import argparse
import json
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


def log(run_dir: Path, msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    with open(run_dir / "driver_log.txt", "a") as f:
        f.write(line + "\n")


def call_hermes(prompt: str, toolsets: str = "none", reasoning: str = "", timeout: int = 1500) -> str:
    """Spawn a fresh, isolated hermes -z subprocess. Returns stdout text.

    BUG FOUND DURING TESTING (2026-12-18, Ozempic run): passing `-t ""` (empty
    string) to `hermes -z` does NOT disable tools - it's silently ignored and
    the session gets its FULL DEFAULT toolset (file, terminal, web, etc). This
    caused stage7 (necessary_beliefs, supposedly text-only) to actually write
    files into ~/qualume/docs/ unprompted - a real isolation violation, since
    this pipeline must never write into another project's files/db.
    Confirmed fix: `-t memory` is the minimal real toolset that excludes
    file/terminal/web - verified via a direct probe (model explicitly reports
    it has no file-write tool when given `-t memory`). So the default here is
    "memory" (effectively no file/terminal/web access), NOT "" or omitted.
    """
    cmd = [HERMES_BIN, "-z", prompt]
    cmd += ["-t", toolsets if toolsets else "memory"]
    if reasoning:
        cmd += ["--reasoning", reasoning]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=str(ROOT))
    if result.returncode != 0:
        raise RuntimeError(f"hermes -z failed (rc={result.returncode}): {result.stderr[-2000:]}")
    return result.stdout.strip()


def extract_json(text: str) -> dict:
    """Models sometimes wrap JSON in markdown fences despite instructions. Strip them."""
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1]
        if t.endswith("```"):
            t = t.rsplit("```", 1)[0]
    t = t.strip()
    return json.loads(t)


def validate_against_schema(obj: dict, schema_name: str) -> list[str]:
    schema = json.loads((SCHEMAS / schema_name).read_text())
    validator = jsonschema.Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(obj), key=lambda e: e.path)
    return [f"{'.'.join(str(p) for p in e.path)}: {e.message}" for e in errors]


# ---------------------------------------------------------------------------
# Stage 1: build_reddit_brief - single structured call, no tools
# ---------------------------------------------------------------------------

def stage_build_reddit_brief(run_dir: Path, name: str, description: str) -> dict:
    out_path = run_dir / "00_reddit_brief.json"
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
        log(run_dir, f"[stage1] build_reddit_brief attempt {attempt}")
        raw = call_hermes(prompt, toolsets="", timeout=180)
        try:
            obj = extract_json(raw)
        except json.JSONDecodeError as e:
            last_errors = [f"not valid JSON: {e}"]
            log(run_dir, f"[stage1] JSON parse failed: {e}")
            continue
        errors = validate_against_schema(obj, "reddit_research_brief.json")
        if not errors:
            out_path.write_text(json.dumps(obj, indent=2))
            log(run_dir, f"[stage1] PASSED validation -> {out_path}")
            return obj
        last_errors = errors
        log(run_dir, f"[stage1] schema validation failed: {errors}")
        prompt += f"\n\nYour previous response failed schema validation with these errors:\n{errors}\nFix and respond with ONLY corrected raw JSON."
    raise RuntimeError(f"stage1 build_reddit_brief failed after retries: {last_errors}")


# ---------------------------------------------------------------------------
# Stage 2: scrape_reddit + filter_and_tag - AGENTIC, terminal+file tools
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
        log(run_dir, f"[stage2] scrape_and_filter attempt {attempt} (agentic, may take several minutes)")
        try:
            call_hermes(prompt, toolsets="terminal,file,web", reasoning="high", timeout=1700)
        except subprocess.TimeoutExpired:
            log(run_dir, "[stage2] TIMED OUT")
            last_errors = ["subprocess timed out"]
            continue
        except RuntimeError as e:
            log(run_dir, f"[stage2] hermes call errored: {e}")
            last_errors = [str(e)]
            continue
        if not out_path.exists():
            last_errors = [f"{out_path} was never written"]
            log(run_dir, f"[stage2] {out_path} missing after agent run")
            prompt += f"\n\nYour previous run did not produce {out_path}. You MUST write that file as your final step."
            continue
        try:
            obj = json.loads(out_path.read_text())
        except json.JSONDecodeError as e:
            last_errors = [f"{out_path} not valid JSON: {e}"]
            log(run_dir, f"[stage2] invalid JSON in output file: {e}")
            continue
        errors = validate_against_schema(obj, "reddit_package.json")
        if not errors:
            log(run_dir, f"[stage2] PASSED validation -> {out_path} ({len(obj.get('quotes', []))} quotes)")
            return obj
        last_errors = errors
        log(run_dir, f"[stage2] schema validation failed: {errors}")
        prompt += f"\n\nYour previous {out_path} failed schema validation: {errors}\nFix the file and re-validate."
    raise RuntimeError(f"stage2 scrape_and_filter failed after retries: {last_errors}")


# ---------------------------------------------------------------------------
# Stage 3: web_research - AGENTIC, web tools
# ---------------------------------------------------------------------------

def stage_web_research(run_dir: Path, name: str, description: str, reddit_pkg: dict) -> dict:
    out_path = run_dir / "web_research.json"
    schema_text = (SCHEMAS / "web_research.json").read_text()
    gap_summary = "; ".join(reddit_pkg.get("gaps", [])) or "none reported"
    quote_sample = "\n".join(
        f"- [{', '.join(q.get('category_tags', []))}] {q['text'][:150]}"
        for q in reddit_pkg.get("quotes", [])[:15]
    )

    prompt = f"""You are the web-research stage of a marketing research pipeline, with
real web search access. This is AGENTIC: search, read results, weigh source
credibility - don't just answer from memory.

PRODUCT: {name}
DESCRIPTION: {description}

Reddit research already surfaced these sample voice-of-customer quotes (for
context on what to go deeper on):
{quote_sample}

Known Reddit research gaps: {gap_summary}

Research and write findings on:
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
        log(run_dir, f"[stage3] web_research attempt {attempt}")
        try:
            raw = call_hermes(prompt, toolsets="web", reasoning="high", timeout=900)
        except subprocess.TimeoutExpired:
            last_errors = ["timed out"]
            continue
        try:
            obj = extract_json(raw)
        except json.JSONDecodeError as e:
            last_errors = [f"not valid JSON: {e}"]
            log(run_dir, f"[stage3] JSON parse failed: {e}")
            prompt += "\n\nRespond with ONLY raw JSON, no prose, no markdown fences."
            continue
        errors = validate_against_schema(obj, "web_research.json")
        if not errors:
            out_path.write_text(json.dumps(obj, indent=2))
            log(run_dir, f"[stage3] PASSED validation -> {out_path}")
            return obj
        last_errors = errors
        log(run_dir, f"[stage3] schema validation failed: {errors}")
        prompt += f"\n\nPrevious response failed validation: {errors}\nFix and respond with ONLY corrected JSON."
    raise RuntimeError(f"stage3 web_research failed after retries: {last_errors}")


# ---------------------------------------------------------------------------
# Stages 4-7: doc writing - single structured call each, text out, no tools
# ---------------------------------------------------------------------------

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


def stage_write_doc(run_dir: Path, stage_name: str, out_filename: str, prompt: str, min_chars: int = 500) -> str:
    out_path = run_dir / out_filename
    last_error = None
    for attempt in range(1, MAX_RETRIES + 2):
        log(run_dir, f"[{stage_name}] attempt {attempt}")
        try:
            text = call_hermes(prompt, toolsets="", reasoning="high", timeout=600)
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


def run_pipeline(name: str, description: str, run_id: str) -> Path:
    run_dir = RUNS / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    log(run_dir, f"=== PIPELINE START: {name} (run_id={run_id}) ===")

    brief = stage_build_reddit_brief(run_dir, name, description)
    reddit_pkg = stage_scrape_and_filter(run_dir, name, description, brief)
    web_research = stage_web_research(run_dir, name, description, reddit_pkg)

    quote_block = "\n".join(
        f"- [{', '.join(q.get('category_tags', []))}] (r/{q['subreddit']}, score {q.get('score','?')}) \"{q['text']}\""
        for q in reddit_pkg["quotes"]
    )

    research_doc = stage_write_doc(
        run_dir, "stage4_research_doc", "Research_Doc.md",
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
    )

    avatar_sheet = stage_write_doc(
        run_dir, "stage5_avatar_sheet", "Avatar_Sheet.md",
        f"""Using the Research Doc below and the verbatim Reddit quotes, fill out an
Avatar Sheet for {name} ({description}). Use REAL VERBATIM quotes with
subreddit attribution - never paraphrase a quote in this document.

RESEARCH DOC:
{research_doc}

VERBATIM QUOTES AVAILABLE:
{quote_block}

Write the full Avatar Sheet in markdown now.""",
    )

    offer_brief = stage_write_doc(
        run_dir, "stage6_offer_brief", "Offer_Brief.md",
        f"""Using the Research Doc and Avatar Sheet below, write an Offer Brief for
{name} ({description}). List objections GROUNDED in the actual scraped
OBJECTIONS-tagged quotes - cite real quote counts per theme, and note if a
theme is thin (fewer than 3 quotes). Do not invent objections not present in
the data.

RESEARCH DOC:
{research_doc}

AVATAR SHEET:
{avatar_sheet}

OBJECTION-TAGGED QUOTES:
{chr(10).join(q['text'] for q in reddit_pkg['quotes'] if 'OBJECTIONS' in q.get('category_tags', []))}

Write the full Offer Brief in markdown now.""",
    )

    stage_write_doc(
        run_dir, "stage7_necessary_beliefs", "Necessary_Beliefs.md",
        f"""Using everything below, write the Necessary Beliefs document for {name}
({description}) per the Agora method: marketing is a compelling ARGUMENT, not
compelling words. Each belief is a sequential step the prospect must climb,
reachable only after the prior belief has landed. Maximum 6 beliefs,
"I believe that..." format. For each belief, cite the specific research
finding or quote pattern that justifies its sequence position.

Flag this document for human review before use downstream - state that
explicitly at the top of the file.

RESEARCH DOC:
{research_doc}

AVATAR SHEET:
{avatar_sheet}

OFFER BRIEF:
{offer_brief}

Write the full Necessary Beliefs document in markdown now.""",
    )

    log(run_dir, f"=== PIPELINE COMPLETE: all 7 stages passed validation -> {run_dir} ===")
    return run_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--description", required=True)
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args()
    run_id = args.run_id or f"{args.name.lower().replace(' ', '_')}_{int(time.time())}"
    run_dir = run_pipeline(args.name, args.description, run_id)
    print(f"\nDONE. Output: {run_dir}")
