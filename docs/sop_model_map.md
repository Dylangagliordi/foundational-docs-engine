# SOP Model Map: original (2025-era) vs current (Dec 2026)

This pipeline mimics the original Foundational Docs SOP's actual model-switching
and same-thread-priming structure, not just its template content. This doc
records the research behind each model substitution so it can be re-verified
later as models change again.

## SOP structure, as literally written in the source docs

Source: `~/Downloads/Foundational Docs SOP.docx` + the 4 AI VSL Templates docx files.

**Research Doc chain (SOP says: use ChatGPT 4o):**
1. Prompt #1 (ChatGPT 4o): upload sales page PDF, "analyze it, give thoughts" -
   primes the model on existing positioning.
2. Prompt #2 (same thread): upload the "Research Part 1" and "Research Part 2"
   methodology transcripts, "analyze them, give thoughts" - primes the model on
   HOW to research (demographics/psychographics/hopes-dreams/existing-solutions/
   curiosity/corruption question framework).
3. Prompt #3 (same thread): "now write a full prompt for OpenAI's Deep Research
   tool to actually conduct this research... minimum 6 pages."
4. Handoff: paste that generated prompt into OpenAI's actual Deep Research
   product (a distinct backend from ChatGPT 4o) -> get a 6+ page research doc.

**Avatar/Offer chain (SOP says: switch to Gemini):**
5. Prompt #1 (fresh Gemini thread): paste Deep Research output + Avatar Sheet
   template -> fill it out.
6. Handoff: copy full output into a new doc.
7. Prompt #2 (SAME Gemini thread, now primed with Avatar context): paste Offer
   Brief template -> fill it out.
8. Handoff: copy into a new doc.

**Necessary Beliefs chain (SOP says: same Gemini thread continues):**
9. Prompt #1: paste the Agora philosophy transcript ("compelling argument, not
   compelling words"), "analyze it, give thoughts" - pure priming, no product
   data yet.
10. Prompt #2 (same thread, now primed on Agora method): paste Research Doc +
    Avatar Sheet + Offer Brief -> write the 6 beliefs, "I believe that..." format.

There's also a separate "Operator Research Prompt" variant: prime on the same
2 methodology docs, then write a prompt for OpenAI's Operator (a browser-driving
agent) instead of Deep Research - same priming pattern, different execution tool.

**Key structural insight:** two genuinely distinct "prime a model with reasoning
before the real task, in the same thread" moments exist (step 2 and step 9).
That's the mechanism this driver replicates via explicit text re-injection
across fresh `hermes -z` subprocess calls, since `-z --resume` does NOT
reliably restore prior-call context (confirmed via direct test, Dec 2026).

## Model substitutions and the research behind them

| SOP role | Original model | Why it can't be used as-is | Current substitute (verified working) |
|---|---|---|---|
| Sales-page analysis, methodology priming, research-brief writing | ChatGPT 4o | Retired from ChatGPT in Feb 2026 (OpenAI blog, "Retiring GPT-4o..."); API access deprecated | `claude-sonnet-5` via `anthropic` provider |
| Deep research execution | OpenAI Deep Research (`o3-deep-research` / `o4-mini-deep-research`) | Both models shut down **July 23, 2026** per OpenAI's own deprecations page. OpenAI's current guidance: there is no dedicated deep-research model anymore - it's "a pattern: a current reasoning model at high effort + web_search tools, background mode." OpenAI explicitly names `gpt-5.6-sol` as the listed substitute for both retired models. | `gpt-5.6-sol` via `openai-codex` provider (confirmed logged in and responding correctly to generalist, non-coding prompts) |
| Avatar Sheet + Offer Brief | Gemini (SOP doesn't name a specific version; written when Gemini 1.5/2.0-era was current) | Multiple generations superseded since | `gemini-3.1-pro-preview` via `google` provider. Benchmark rationale: leads Claude Opus 4.5 on long-context reasoning (AA-LCR 82.0% vs 77.3%, llmbenchmark.ai Dec 2026) and GPQA Diamond (95.5% vs 85.9%) - relevant since this stage synthesizes a long research doc into structured templates. |
| Agora priming + Necessary Beliefs | Same Gemini thread, continued | — | **Deliberately swapped to `claude-opus-5-5`** (anthropic), not kept on Gemini. This departs from strict SOP vendor-fidelity on purpose: it matches the project's own established "highest-stakes reasoning" tier convention (see `qualume/src/qualume/llm/pick_llm.py`'s low/medium/high routing, where "high" = Opus for structurally-critical generation), and Opus leads real agentic/instruction-following benchmarks. If strict SOP fidelity matters more than this project's own convention for a given run, swap `MODEL_AGORA_BELIEFS` back to `gemini-3.1-pro-preview` in `driver.py` - it's a one-line change. |
| Reddit voice-of-customer research | *(not an SOP model - new stage)* | The SOP's only Reddit mention is one bullet inside a generic "scan community discussions" instruction in the Deep Research/Operator templates - no quotas, no verbatim-quote requirement, no relevance gating. | `claude-sonnet-5` via `anthropic`, agentic (terminal+file+web tools), running the full reddrix scrape -> strict relevance gate -> quota-fill -> fidelity-spot-check pipeline documented in the `reddrix-scraping` and `foundational-docs-pipeline` skills. |

## Verification method (not assumed from memory)

All provider/model combinations above were tested live via direct `hermes -z`
calls before being wired into `driver.py`:
- `claude-sonnet-5` / `claude-opus-5-5` via `anthropic` - confirmed working
- `gpt-5.6-sol` / `gpt-5.6-terra` via `openai-codex` - confirmed working (this
  Hermes install has `openai-codex` logged in; `openai`/`google` providers were
  logged OUT by default - `GEMINI_API_KEY` is supplied via this project's own
  `.env`, not the Hermes-level provider login, which is why `google` worked
  once the key was loaded)
- `gemini-3.1-pro-preview` via `google` (with `GEMINI_API_KEY` env var set) -
  confirmed working, including Hermes's own `web` toolset working correctly
  through a non-Anthropic model
- Model deprecation facts (ChatGPT 4o retirement, Deep Research model
  shutdown + named successor) verified via live web search against OpenAI's
  own blog and deprecations documentation, not inferred from training data.

## Re-verification reminder

Model names and deprecation timelines move fast. Before trusting this map
again after a significant gap, re-run the live probes in this doc's
"Verification method" section rather than assuming the table is still
accurate - this project's own CLAUDE.md convention (see qualume) is "no
unverified model names or API assumptions."
