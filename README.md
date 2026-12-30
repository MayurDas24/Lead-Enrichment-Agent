# Lead Enrichment Agent

[![CI](https://github.com/MayurDas24/Lead-Enrichment-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/MayurDas24/Lead-Enrichment-Agent/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)

An autonomous agent that turns a company domain into structured lead intelligence: what the
company does, who it sells to, how to reach it and who runs it.

It browses with a real headless browser, decides which pages are worth reading, and keeps going
until the gaps are filled or its page budget runs out. Emails and names are checked against the
crawled pages, and LinkedIn URLs against the site or a matching search result.

```bash
lead-agent run postman.com supabase.com vapi.ai   # research
lead-agent eval                                    # score it, write an HTML evidence report
```

![QA report with precision, recall and a source link for every fact](docs/report.png)

**Contents:** [Results](#results) | [Quick start](#quick-start) | [How it works](#how-it-works) |
[Design decisions](#design-decisions) | [Resilience](#resilience) | [QA scorecard](#qa-scorecard) |
[Tests](#tests) | [Known limits](#known-limits)

## Results

One unedited run on the three test domains, using Groq's `openai/gpt-oss-120b` and Tavily search:

| Domain | People | Emails | Pages read | Context removed before the LLM | LLM cost | Time |
|---|---|---|---|---|---|---|
| postman.com | 3 | 3 | 5 | 99.4% | $0.0022 | 36s |
| supabase.com | 2 | 5 | 5 | 99.2% | $0.0023 | 10s |
| vapi.ai | 3 | 1 | 8 | 99.8% | $0.0033 | 91s |

Full output: [`output.json`](output/output.json) and [`output.csv`](output/output.csv). For the
HTML report, download [`report.html`](output/report.html) and open it in a browser. A shortened
record:

```json
{
  "domain": "vapi.ai",
  "status": "success",
  "company_name": "Vapi",
  "company_overview": "Vapi provides a platform for developers to build, deploy, and improve voice AI agents. The platform handles orchestration, real‑time monitoring, telephony, and integrations so developers can go from prompt to production quickly, while Vapi manages the underlying infrastructure and continuous improvement loops.",
  "target_audience": "Developers and enterprise teams building voice‑based customer‑service, lead‑qualification, appointment‑scheduling, and other contact‑center use cases who need a scalable, API‑native voice AI platform.",
  "contact_points": [
    {
      "email": "support@vapi.ai",
      "category": "support",
      "source_url": "https://vapi.ai/privacy"
    }
  ],
  "leadership": [
    {
      "name": "Jayson Noland",
      "title": "Chief Financial Officer",
      "linkedin_url": "https://www.linkedin.com/in/jayson-noland-783736",
      "linkedin_source": "search",
      "source_url": "https://vapi.ai/blog/jayson-noland-cfo"
    }
  ],
  "confidence_score": 0.9,
  "usage": {
    "llm_calls": 4,
    "input_tokens": 7937,
    "output_tokens": 962,
    "estimated_cost_usd": 0.003302,
    "context_reduction_pct": 99.76
  }
}
```

### How it covers the brief

| Requirement | Where |
|---|---|
| Browse, discover subpages, render JavaScript | `browser.py`, `urls.py` |
| No raw HTML sent to the LLM | `cleaner.py` |
| Strict structured output | `schemas.py`, `llm/` |
| 404s, bot walls, timeouts; one bad site never stops the batch | `browser.py`, `agent.py` |
| Bonus: search for LinkedIn URLs | `search.py` |
| Bonus: agentic navigation | `agent.py` (LangGraph) |
| Bonus: tokens and cost per domain | `llm/base.py` |

## Quick start

Requires Python 3.11+.

```bash
git clone https://github.com/MayurDas24/Lead-Enrichment-Agent.git
cd Lead-Enrichment-Agent

python -m venv .venv
.venv\Scripts\activate             # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
pip install -e . --no-deps
playwright install --only-shell chromium

copy .env.example .env             # macOS/Linux: cp .env.example .env
# edit .env: set LLM_PROVIDER and the matching API key

lead-agent run --file domains.txt -o output/output.json -o output/output.csv -v
lead-agent eval                    # then open output/report.html
```

No API key yet? `lead-agent run postman.com --no-llm` runs the crawl and the deterministic
extraction only.

### Environment variables

| Variable | Purpose |
|---|---|
| `LLM_PROVIDER` | `groq` (default), `openai`, `anthropic` or `ollama` |
| `LLM_MODEL` | Overrides the provider default; required for `openai` |
| `GROQ_API_KEY` / `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` | Key for the chosen provider |
| `TAVILY_API_KEY` or `SERPAPI_API_KEY` | Optional: look up LinkedIn profiles that are not on the site |
| `LLM_INPUT_PRICE`, `LLM_OUTPUT_PRICE` | Optional: USD per 1M tokens for unlisted models |

Crawl limits and timeouts are also configurable; see [.env.example](.env.example).

## How it works

```mermaid
flowchart LR
    A[Open homepage<br/>robots.txt + sitemap] -->|failed| Z[Record]
    A --> B[Plan<br/>LLM picks links by ID]
    B --> C[Crawl<br/>Playwright]
    C --> D[Clean + extract<br/>strict JSON Schema]
    D -->|still missing data| B
    D -->|complete or budget spent| E[Enrich<br/>LinkedIn search]
    E --> F[Ground + score] --> Z
```

The loop is a [LangGraph](https://github.com/langchain-ai/langgraph) state machine. After each
extraction the agent checks what is missing (overview, leadership, contacts). It navigates
again only if there is a gap and page budget left.

| Module | Responsibility |
|---|---|
| `agent.py` | Graph, routing, per-domain isolation |
| `browser.py` | Playwright fetching, retries, typed outcomes |
| `cleaner.py` | HTML to compact markdown, email/LinkedIn signals, token budgeting |
| `urls.py`, `robots.py` | Link ranking, same-site checks, robots.txt rules |
| `llm/` | Provider-neutral structured output and token/cost tracking |
| `grounding.py` | Verification of LLM claims, confidence score |
| `search.py` | Optional Tavily/SerpAPI LinkedIn lookup |
| `evaluation.py`, `report.py` | Accuracy scorecard and HTML evidence report |
| `schemas.py`, `prompts.py` | Data contracts and all prompt text |

## Design decisions

**Discover links, don't guess paths.** `vapi.ai` returns 404 for `/about`, `/team`, `/company`
and `/contact`. Links come from the rendered DOM and the sitemap, are ranked by rules, and the
LLM then picks from that shortlist. It returns link *IDs*, so it cannot invent a URL.

**Classify people before trusting titles.** Supabase's company page lists dozens of
"Founders", and nearly all are *investors* from other companies. The schema makes the model state each
person's relationship and printed employer, and code drops anyone who works elsewhere. This came
from a real error: an early run listed a customer quoted in a testimonial as Supabase leadership.

**Ground everything.** Emails are read from the DOM (including `mailto:` links and
Cloudflare-obfuscated addresses), never taken from the LLM. A person is dropped if their name is
not in the crawled text. A LinkedIn URL is kept only if it was on the site, or if a search
result names both the person and the company. Anything dropped is listed in `issues`.

**Spend few tokens.** Scripts, styles, SVGs, navigation, footers, cookie banners and repeated
lines are removed. Pages then share a fixed token budget that favours lines near leadership and
contact signals. Legal pages are scanned for emails but never sent to the LLM. Each record
reports the measured reduction.

**Don't take the model's confidence at face value.** `confidence_score` is 60% measured
completeness, 15% crawl health and 25% model self-assessment. The breakdown is in the output.

## Resilience

| Problem | Behaviour |
|---|---|
| Timeout, connection error, 5xx, 429 | Retry with backoff and `Retry-After`; then plain HTTP fallback for timeouts and connection errors |
| 404, including "soft" 404s served with status 200 | Recorded, not retried |
| Bot challenge or 401/403 | Recorded as `blocked`; the agent does not try to evade it |
| JavaScript rendering, lazy loading | Scrolls and waits until the text stops growing |
| Chromium crash | Relaunched on the next page |
| Invalid or truncated LLM output | Up to two retries with the problem fed back, then deterministic data only |
| LLM rate limits | Calls queue and honour `Retry-After` instead of competing for quota |
| LLM outage | `partial` record with emails and metadata |
| Slow site | Per-domain deadline; work done so far is kept |
| Anything unexpected | Contained to that domain; the batch continues |

Results are saved atomically after every domain.

## QA scorecard

`lead-agent eval` compares saved results with [`eval/golden.json`](eval/golden.json), a small
answer key in which every fact links to the page that supports it.

- **Precision:** of the emails, people, titles and LinkedIn URLs reported, how many are right?
- **Recall:** of the facts the key requires, how many were found?

It also writes `output/report.html`, where each fact has a verdict and a link to its source.

It found a problem straight away. The agent rated its Vapi result 0.85, but recall was 43%: it had
stopped at a blog byline and missed three executives announced in other posts. The agent now
ranks such posts higher and keeps looking until it finds someone with a title.

The committed sample scores **93% precision and 84% recall**. Its two errors are a person known
only from a 2022 headline, and a LinkedIn link to a second, nearly empty profile of the right
person. The five misses are on pages the agent did not open or names the model skipped.

The key was checked by hand on 2026-12-31. If `verified_by` is empty, the report marks its scores as
provisional.

The key covers only the three test companies and was used while improving the agent, so the score
is a regression check, not an estimate of accuracy on unseen sites. Facts that are true but
hard to reach are marked `"required": false`; they count if found and are not penalised if missed.

## Tests

```bash
pip install -e ".[dev]"
pytest
ruff check . && mypy
```

The suite runs real Chromium against a local server that hangs, returns 503s, shows a challenge
page and renders late. It also runs the real LLM SDKs against an HTTP stub.
Several tests are regressions for bugs found in live runs. No API key is needed.

## Known limits

- Many companies do not publish a team page. Missing people are left empty, not guessed.
- Grounding proves a name is on the page. Whether that person is staff or an investor is
  still the model's judgement.
- Names, emails and URLs are verified, but the overview and audience are model-written prose. A
  detail the pages do not state can slip in.
- Old press releases stay online, so a listed person may have since changed role. `source_url`
  shows where each name came from.
- LinkedIn matching needs the person and the company in the same search result. If someone has two
  profiles, it can pick the wrong one.
- A customer quoted in a testimonial can still be listed as staff when no employer is printed
  beside the name. The scorecard flagged this in one repeat run.
- LLM output varies between runs, so page choices and wording can differ slightly.
- Costs are estimates from public list prices recorded in `llm/base.py`.
- Raw HTML token counts are estimated at 4 characters per token; LLM usage comes from the API.
