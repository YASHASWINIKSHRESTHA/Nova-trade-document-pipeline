# Nova POC — Governed Multi-Agent Trade Document Validation Pipeline

> *"Nova doesn't get to be a confident liar. A wrongly auto-approved HS code = customs hold + contract penalty."*

**Author:** Yashaswini Kulshrestha  
**Assignment:** GoComet Full-Stack AI Engineer · DAW Part 1
**Youtube video:** [https://youtu.be/YlGu911arP8] Video link

---

## What This Is and Why It Exists

Global trade shipments generate documents (Bills of Lading, Commercial Invoices, Packing Lists) that must be validated field-by-field against customer-specific rules before a shipment can proceed. Today, a CG operator manually opens every attachment, reads every field, and types out amendment requests — two to four cycles per shipment is normal, each cycle adding 4–24 hours of delay.

This POC is a miniature of GoComet's Nova platform. It automates that loop: three agents handle extraction, validation, and routing decisions so the CG operator only touches exceptions, not routine checks.

---

## The Three-Agent Architecture and Why It's Three, Not One

The system has exactly three agents, each with a single responsibility and a typed data contract at its boundary:

**Extractor Agent** — GPT-4o vision reads the document (PDF or image) and produces `ExtractedDoc`: eight trade fields, each carrying `value + confidence + source_snippet + source_page`. It does not validate. It does not decide. It reads.

**Validator Agent** — Takes `ExtractedDoc` and `rules.yaml`, produces `ValidationResult`: a per-field verdict of `match / mismatch / uncertain`. It does not decide what to do next. It judges.

**Router Agent** — Takes `ValidationResult`, applies a deterministic trust gate, and produces `Decision`: `auto_approve`, `flag_for_review`, or `draft_amendment` with a drafted email. It does not extract or validate. It decides.

**Why not one prompt?** A single prompt combining extraction, validation, and routing mixes concerns that change independently (vision model quality vs. customer rule changes vs. trust gate logic), cannot be tested in isolation, and makes failure attribution impossible. When extraction confidence is 0.60 but the rule check passes, you need to know which layer is the problem.

**Why not five agents?** Five agents would introduce coordination overhead without meaningful separation of concerns. Scope detection, schema routing, and context loading (the three "warm-up" pipeline nodes) are lightweight deterministic steps, not LLM agents — they don't need their own agent boundaries.

---

## The Core Architectural Thesis (What Makes This Different)

Every design decision traces back to one principle: **the system cannot silently approve a wrong document**.

Three mechanisms enforce this structurally, not just through prompts:

**1. Evidence grounding is enforced at the data model level**

```python
@model_validator(mode="after")
def cap_confidence_without_snippet(self) -> "FieldValue":
    if self.source_snippet is None and self.confidence > 0.3:
        self.confidence = 0.3
    return self
```

If the LLM cannot point to verbatim text in the document for a field, `FieldValue` automatically caps confidence at 0.3. This is a Pydantic model validator — it fires on every `FieldValue` instantiation, regardless of what the LLM claims. Hallucination is structurally hard to sneak past, not just prompt-discouraged.

**2. The trust gate is fully deterministic**

```python
def _classify(verdicts: list[FieldVerdict]) -> str:
    if any(v.status == "mismatch" for v in verdicts): return "draft_amendment"
    if any(v.status == "uncertain" for v in verdicts): return "flag_for_review"
    return "auto_approve"
```

No LLM makes the approve/flag/amend decision. It is pure Python logic with zero randomness. `auto_approve` requires **all eight fields** to be `match` with `confidence >= 0.85`. One field at 0.84 forces a flag. One `uncertain` forces review. One `mismatch` forces an amendment. This is the only path to `auto_approve` and it has no exceptions.

**3. Rules live in config, not prompts**

`config/rules.yaml` holds all customer validation rules (expected consignee name, allowed HS code prefixes, port enums, weight tolerances, invoice regex patterns). They are loaded fresh at runtime — never embedded in prompts. This means rules are auditable, versioned, customer-configurable, and deterministically applied. The LLM is only invoked for the `semantic` match type on `description_of_goods` — the one field that genuinely requires language understanding.

---

## Technology Choices and Why

| Layer | Choice | Why This, Not Something Else |
|---|---|---|
| Orchestration | LangGraph `StateGraph` | Named nodes + explicit typed state = auditable pipeline. A for-loop doesn't enforce stage ordering, can't visualize, and LangSmith won't auto-trace it. Custom orchestration would reinvent what LangGraph already solves. |
| Extraction LLM | GPT-4o (vision) | Best-in-class OCR on dense, messy trade documents. GPT-4o-mini has measurably worse accuracy on small fonts, stamps overlapping text, and multi-language docs. Wrong extraction has real business consequences. |
| Validation/routing LLM | GPT-4o-mini (text) | Semantic description check and amendment email drafting are text-only tasks. $0.15/M input vs $5.00/M. Cost reduction ~10× for these calls with no accuracy loss. |
| Schema enforcement | Pydantic v2 `model_validator` | Invalid LLM output fails loud at the boundary. The confidence cap is a model validator — it cannot be bypassed by any code path. Typed handoffs mean each agent receives exactly what it expects. |
| Storage | SQLite | Zero infrastructure. ACID writes for crash-safe checkpointing. `ON CONFLICT ... DO UPDATE` makes checkpoint saves atomic. Production path: swap `database.py` for a PostgreSQL-backed module — nothing else changes. |
| UI | Streamlit | One Python file, real pipeline state, no frontend build step. Right trade-off for a POC demo. Not designed for concurrent users — Streamlit's session model is per-tab, which is fine. |
| PDF rendering | PyMuPDF (`fitz`) | Renders PDF pages to PNG in memory (no temp files). Fastest pure-Python renderer. DPI is configurable for the retry path. |
| Observability | LangSmith (free tier) | Because LangGraph is LangChain-ecosystem, every node and LLM call is auto-traced with zero instrumentation code. Just set three env vars. |

---

## Why This Folder Structure (SOLID Applied)

The project is organized by layer, not by feature:

```
nova-poc/
├── nova/
│   ├── domain/          # Pydantic models only — no external imports
│   ├── agents/          # Extractor, Validator, Router
│   ├── infrastructure/  # OpenAI client + SQLite — all external system calls
│   ├── pipeline/        # LangGraph DAG + checkpoint/resume
│   └── query/           # NL → SQL → NL answer
├── config/              # Customer rules (data, not code)
├── evals/               # Gold CSV + eval harness
├── scripts/             # One-off utilities
└── tests/               # Unit tests (no LLM calls)
```

Each sub-package has one reason to change:
- `domain/` changes only when the data model changes
- `agents/` changes only when AI logic changes
- `infrastructure/` changes only when external systems change (swap OpenAI → Anthropic, SQLite → Postgres)
- `config/` changes only when customer rules change

High-level modules (`pipeline`, `agents`) depend on `domain.models` — not on infrastructure. Agents have no knowledge of how data is persisted. This is the dependency inversion that makes the infrastructure swap (SQLite → Postgres in production) an `infrastructure/` change only.

---

## Setup

**Requirements:** Python 3.11+, OpenAI API key

```bash
cd nova-poc

# Create virtual environment
python -m venv .venv
source .venv/bin/activate          # Mac/Linux
# .venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt

# Configure API keys
cp .env.example .env
# Edit .env: set OPENAI_API_KEY=sk-...
# Optional: set LANGCHAIN_API_KEY for LangSmith tracing

# Generate synthetic sample documents (run once)
python scripts/generate_samples.py
python scripts/generate_extra_samples.py   # optional: more eval docs

# Launch UI
streamlit run app.py
```

Open http://localhost:8501

**Windows note:** If C: is low on space, create the venv on another drive:
```powershell
"C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python311\python.exe" -m venv D:\nova_venv
D:\nova_venv\Scripts\pip install --no-cache-dir -r requirements.txt
D:\nova_venv\Scripts\streamlit run app.py
```

---

## Running the Pipeline

**UI (recommended):**
```bash
streamlit run app.py
# Tab 1: upload a PDF or image → Run Pipeline
# Tab 2: NL query box for stored data
```

**CLI:**
```bash
# Mac/Linux
PYTHONPATH=. python nova/pipeline/pipeline.py samples/clean_bol.pdf

# Windows PowerShell
$env:PYTHONPATH="."; python nova\pipeline\pipeline.py samples\clean_bol.pdf
```

**Expected results on sample documents:**
- `clean_bol.pdf` → `auto_approve` (all 8 fields match Acme Logistics rules, confidence ≥ 0.85)
- `messy_invoice.jpg` → `draft_amendment` (HS code `9999.99` is not in allowed prefixes `8471/8473/8542`)
- `invoice_003.pdf` → `draft_amendment` (HS code `7326.90` mismatch)
- `packing_list_001.pdf` → behavior depends on Incoterm and weight extracted

---

## Crash Recovery Demo

The pipeline checkpoints `PipelineState` to SQLite after every node. If the process dies after the extractor (the expensive GPT-4o vision call), the next `resume(trace_id)` continues from the validator — no re-extraction, no re-cost.

```bash
# Phase 1: run through extraction, simulate crash
PYTHONPATH=. python nova/pipeline/pipeline.py samples/clean_bol.pdf --crash

# Output:
# === Nova Pipeline Demo ===
# trace_id: <uuid>
# --- Phase 1: Running pipeline through extraction, then simulating crash ---
# [pipeline] Partial run complete at step=validator, cost=$0.012345
# [CRASH] Pipeline crashed after extraction. Checkpoint saved at step=validator
# [pipeline] trace_id=<uuid> is checkpointed and recoverable.
# --- Phase 2: Resuming from checkpoint ---
# [pipeline] Resuming trace_id=<uuid> from step=validator
# === Resumed Pipeline Complete ===
# Action: auto_approve
```

To resume manually (e.g., from UI):
1. Copy the `trace_id` from the crash output
2. Open the UI → Pipeline Runner → paste into the Resume field

---

## NL Query Layer

```bash
# Mac/Linux
PYTHONPATH=. python nova/query/query.py "How many shipments were flagged this week?"
PYTHONPATH=. python nova/query/query.py "Which fields had the most mismatches?"
PYTHONPATH=. python nova/query/query.py "What was the last auto-approved shipment's HS code?"

# Windows
$env:PYTHONPATH="."; python nova\query\query.py "Show me all pending shipments"
```

The query layer uses GPT-4o-mini function-calling to generate SQL, a `SELECT`-only safety guard that blocks any write operations (`INSERT`, `UPDATE`, `DELETE`, `DROP`, etc.), and a second LLM call to translate raw rows into a grounded natural language answer.

See `queries.md` for four sample questions with the generated SQL and answers.

---

## Tests

```bash
pytest tests/unit/ -v
```

All tests are deterministic — no LLM calls, no network, instant. They cover:
- Trust gate logic (`_classify`): all-match → auto_approve, any-uncertain → flag, any-mismatch → amend, mismatch beats uncertain
- Confidence cap: no snippet → confidence ≤ 0.3, snippet present → confidence unchanged
- Router function: auto_approve never calls LLM, draft_amendment calls it exactly once, flag_for_review produces no email
- Reasoning text: failing fields are named in the reasoning string

---

## Eval Harness

```bash
# Generate gold-set documents first
python scripts/generate_gold_samples.py

# Run eval
PYTHONPATH=. python evals/run_eval.py
```

Prints per-field extraction accuracy across the 11-document gold set, and a calibration report: does the model's confidence bucket match actual accuracy? Calibration error > 0.10 signals the confidence cap threshold may need adjustment.

---

## Project Structure

```
nova-poc/
├── app.py                           # Streamlit UI (Pipeline Runner + NL Query tabs)
├── requirements.txt
├── nova/
│   ├── domain/
│   │   └── models.py                # FieldValue, ExtractedDoc, ValidationResult, Decision, PipelineState
│   ├── agents/
│   │   ├── extractor.py             # GPT-4o vision → ExtractedDoc + evidence
│   │   ├── validator.py             # Deterministic + semantic verdicts
│   │   └── router.py                # Trust gate → Decision + amendment email
│   ├── infrastructure/
│   │   ├── database.py              # SQLite: shipments, fields, decisions, audit_log, checkpoints
│   │   └── llm.py                   # All OpenAI calls (cost-tracked, centralized)
│   ├── pipeline/
│   │   └── pipeline.py              # LangGraph 7-node DAG + checkpoint + resume()
│   └── query/
│       └── query.py                 # NL → function-calling → SELECT-only SQL → NL answer
├── config/
│   └── rules.yaml                   # Customer rules (not in prompts; loaded fresh each run)
├── evals/
│   ├── gold.csv                     # 11-doc gold set (~88 field instances)
│   └── run_eval.py                  # Per-field accuracy + calibration report
├── samples/
│   ├── clean_bol.pdf                # Valid BOL — all 8 fields correct (auto-approves)
│   ├── messy_invoice.jpg            # Invoice with HS code 9999.99 mismatch (draft_amendment)
│   ├── packing_list_001.pdf
│   ├── commercial_invoice_002.pdf
│   ├── bol_002.pdf
│   ├── invoice_003.pdf              # HS code 7326.90 mismatch (draft_amendment)
│   └── packing_list_002.pdf
├── scripts/
│   ├── generate_samples.py          # Creates clean_bol.pdf + messy_invoice.jpg
│   ├── generate_extra_samples.py
│   └── generate_gold_samples.py
├── tests/
│   └── unit/
│       └── test_router_gate.py      # Deterministic router + confidence cap tests
└── queries.md                       # 4 sample NL queries with SQL + answers
```

---

## Cost Model

Approximate cost per document (single-page PDF, typical quality):

| Step | Model | Typical cost |
|---|---|---|
| Extraction | GPT-4o vision | $0.012–$0.025 |
| Validator semantic check | GPT-4o-mini | $0.0003 |
| Router amendment email | GPT-4o-mini | $0.001 |
| NL query (per question) | GPT-4o-mini | $0.0003 |
| **Total per document** | | **~$0.013–$0.026** |

Cost blows up on: multi-page PDFs with `detail: high` (each additional page adds ~$0.005–$0.010), retry paths triggered by low-quality scans (doubles extraction cost), and the amendment email on complex mismatches (longer drafts = more output tokens).

Cost is tracked per call in `llm.py`, accumulated in `PipelineState.cost_usd`, and displayed in the UI after every run.

---

## What's Intentionally Out of Scope

| Skipped | Production path |
|---|---|
| LiteLLM cost gateway | Per-customer budget caps, model routing, fallbacks |
| Langfuse tracing | Full trace-per-shipment dashboard at 50-customer scale |
| Multi-tenant rule isolation | OpenFGA + per-customer rule packs in DB |
| ClickHouse analytics | SQLite is laptop-runnable; ClickHouse is Nova's prod analytical store |
| Auth / SSO | None needed for a laptop demo |
| React + FastAPI | Streamlit is fast enough; a prod frontend would need proper state management |

---

## LangSmith Observability (Optional but Included)

If `LANGCHAIN_API_KEY` is set in `.env`, every pipeline run is automatically traced to LangSmith with zero instrumentation code — LangGraph auto-instruments because it's part of the LangChain ecosystem.

Each trace shows: 7 node spans with input/output, 2 LLM call spans (extractor GPT-4o + router GPT-4o-mini), full prompt and response for each call, token counts, per-call cost, and total latency.

Free tier: 5,000 traces/month, 14-day retention, 1 user — sufficient for any POC.
