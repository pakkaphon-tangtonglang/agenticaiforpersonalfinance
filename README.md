# Personal Finance AI

> A multi-agent AI system that helps Thai users manage their personal finances

English (this document) | [เวอร์ชันภาษาไทย](./README.th.md)

[![CI](https://github.com/pakkaphon-tangtonglang/agenticaiforpersonalfinance/actions/workflows/ci.yml/badge.svg?branch=main)](./.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
![Tests](https://img.shields.io/badge/tests-3%2C314%20passed-brightgreen)
![Coverage](https://img.shields.io/badge/coverage-96.6%25-brightgreen)
[![License](https://img.shields.io/badge/license-Educational%20Use%20Only-orange.svg)](./LICENSE)

## At a Glance

| | |
|---|---|
| **Architecture** | LangGraph hub-and-spoke: a router splits multi-topic messages across 6 specialist agents, plus a separate Guru Agent |
| **RAG** | ChromaDB, 2 collections: 24 Thai finance documents (Revenue Department, SEC, SET) and an investment-guru knowledge base |
| **Evaluation** | Router correct on 95.6% of calls (411/430) · tax correct in 26/26 cases under the 2026 (B.E. 2569) rules · 3.1× fewer tokens than a single agent |
| **Engineering** | 3,314 tests, 96.6% coverage, mypy strict, pylint, TDD throughout |
| **Deployment** | FastAPI on Render + Neon Postgres, Google Gemini 3.5 Flash, LINE chatbot, OCR for receipts and bank statements |

## Screenshots

![Tax chat](./docs/screenshots/chat-tax.jpg)
*Ask about tax in chat: the agent calls the tax calculator and answers with a breakdown table*

<table>
  <tr>
    <td width="50%"><img src="./docs/screenshots/dash-charts.jpg" alt="Dashboard"><br><sub>Dashboard: spending by category, portfolio and financial health score</sub></td>
    <td width="50%"><img src="./docs/screenshots/guru-panel-answer.jpg" alt="Ask the gurus"><br><sub>Ask several gurus at once; each answers from their own sources</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="./docs/screenshots/asset-search.jpg" alt="Asset search"><br><sub>Search assets, add them to the portfolio, or follow their news</sub></td>
    <td width="50%"><img src="./docs/screenshots/import-review.jpg" alt="Import from file"><br><sub>Upload a receipt or statement and review the drafts before saving</sub></td>
  </tr>
</table>

<p align="center">
  <img src="./docs/screenshots/line-answer.jpg" alt="LINE chatbot" width="300"><br>
  <sub>Chat through LINE: the bot acknowledges at once and sends the answer after</sub>
</p>

## What It Does

A finance assistant you can talk to in Thai, on the web or in LINE.

- Calculates Thai personal income tax under the 2026 rules with every deduction, and records deductions for you as you chat
- Records income and expenses, categorizes them, summarizes by month, and supports monthly recurring entries
- Tracks debts, financial goals and saving plans, editable from the dashboard
- Portfolio: Thai stocks, foreign stocks, mutual funds (including ThaiESG), Thai gold bars and crypto, with a live USD exchange rate
- Watchlist with daily news alerts on the web and in LINE
- Investment risk assessment, financial health score and proactive recommendations
- Ask investment gurus (Buffett, Dalio, Dr. Niwes, Coach Noom) one at a time or as a panel that compares answers
- Reads receipts and bank statements from photos or PDFs and drafts transactions for you to confirm
- Puts everything together in a report, exported as PDF/CSV

## Key Features

### Multi-agent system (LangGraph)

- **Router Agent** classifies the intent. A message that asks about several topics is split across several agents; when unsure, it asks back with options
- **Tax Agent** personal income tax, deductions, deduction planning
- **Expense Agent** income, expenses, debts, recurring entries
- **Asset Monitoring Agent** stock prices, news, portfolio, watchlist
- **Planning Agent** financial goals, saving plans, and detection of money-psychology cues
- **Recommendation Agent** proactive advice from 10 rules and a financial health score
- **Report Agent** combined report, PDF/CSV export
- **Guru Agent** answers from each guru's point of view using that guru's own knowledge base; tools that write data run only after the user types "ยืนยัน" (confirm)

Money tools are deterministic calculators that use `Decimal` throughout. The language model calls the tools; it does not compute the figures itself.

### Knowledge base (RAG)

ChromaDB has 2 collections:

- `finance_knowledge`: 24 Thai finance documents in [`docs/knowledge_base/`](./docs/knowledge_base/) covering tax, deductions, stocks, mutual funds, bonds, DCA, budgeting, emergency funds, debt, insurance, social security, retirement and digital assets
- `guru_knowledge`: each guru's knowledge (profiles in [`docs/gurus/`](./docs/gurus/))

Embeddings use `gemini-embedding-001` and are cached in the database.

### Receipt and statement OCR

Upload a receipt photo or a bank statement (image or PDF). The system extracts items, amounts and merchants and drafts transactions for confirmation
(`POST /upload/receipt`, `POST /upload/bank-statement` → `POST /transactions/confirm`).
The OCR model can be set separately from chat with `OCR_PROVIDER` and `OCR_MODEL`.

### LINE chatbot

The same system, through the LINE app:

- `POST /line/webhook` verifies `X-Line-Signature` (HMAC-SHA256) and acknowledges within LINE's time limit
- Agents run in the background and the answer is sent back through the Push Message API
- Each LINE account is mapped to a user and conversation automatically, so chat history persists
- Link to the web account: type `เชื่อมต่อ <userId>` in LINE (copy it from the card on the web); unlink with `ยกเลิกเชื่อมต่อ` or the button on the web
- Quick Reply menu (log expense / plan / stocks / tax)
- Watchlist news alerts are pushed to LINE too, if the account is linked

### API security

- Every endpoint needs `X-API-Key` except `/health` and `/line/webhook` (which checks LINE's signature)
- Per-IP sliding-window rate limit via `RATE_LIMIT_PER_MINUTE` (30 in `.env.example`; `0` turns it off, as on Render)
- Code: [`src/finance_ai/core/api_security.py`](./src/finance_ai/core/api_security.py)

## Example

> **User:** คำนวณภาษี เงินเดือน 50,000 บาทต่อเดือน ค่าลดหย่อนส่วนตัว 60,000
> ("Calculate my tax: salary 50,000 THB a month, personal allowance 60,000")
>
> **Finance AI:** Annual income 600,000 THB, less 50% expenses (max 100,000 THB)
> and the 60,000 THB personal allowance, gives net income of 440,000 THB and tax of 21,500 THB.
>
> | Item | Amount (THB) |
> |---|---:|
> | Annual income | 600,000 |
> | Expenses (50%, max 100,000) | 100,000 |
> | Personal allowance | 60,000 |
> | **Net income** | **440,000** |
> | **Tax due** | **21,500** |

Other things to try:

- "สรุปค่าใช้จ่ายเดือนนี้" (summarize this month's spending) → spending by category
- "ซื้อ RMF ปีละ 100,000 ได้ลดหย่อนเท่าไหร่" (how much can I deduct for 100,000 of RMF a year?) → answer grounded in the knowledge base
- "PTT ราคาเท่าไหร่ แล้วเดือนนี้ใช้เงินไปเท่าไหร่" (PTT's price, and how much I spent this month) → the router splits it into 2 topics for 2 agents
- "ช่วยวางแผนเก็บเงิน 100,000 ใน 1 ปี" (plan to save 100,000 in a year) → monthly saving plan
- Send a receipt photo → expense drafts to confirm

## Architecture

All diagrams come from chapter 3 of the thesis.

### System overview

![System overview of the multi-agent system](./docs/architecture/3.03-system-overview.png)

### Router Agent routing

The router makes 1 LLM call to classify intent. A multi-topic message becomes one sub-task per agent; below 0.7 confidence it asks back with option buttons.

![Router Agent routing](./docs/architecture/3.05-router-routing.png)

### Answering multi-topic messages

![Answering multi-topic messages](./docs/architecture/3.15-multi-topic.png)

### ReAct loop inside an agent (Tax Agent example)

![ReAct loop inside the Tax Agent](./docs/architecture/3.16-react-loop-tax-agent.png)

### RAG: indexing and retrieval

![RAG indexing and retrieval](./docs/architecture/3.18-rag-index-retrieval.png)

### Guru Agent

![How the Guru Agent works](./docs/architecture/3.08-guru-agent.png)

<details>
<summary><b>More diagrams (click to expand)</b></summary>

| Figure | Diagram |
|---|---|
| 3.1 | [Use case diagram](./docs/architecture/3.01-use-case.png) |
| 3.2 | [Cloud deployment](./docs/architecture/3.02-cloud-deployment.png) |
| 3.4 | [User input layer](./docs/architecture/3.04-input-layer.png) |
| 3.6 | [Agents, database and external APIs](./docs/architecture/3.06-agent-db-external-api.png) |
| 3.7 | [Agents, tools and database tables](./docs/architecture/3.07-agent-tool-table.png) |
| 3.9 | [Agent ReAct process](./docs/architecture/3.09-react-process.png) |
| 3.10 | [Receiving a question and classifying intent](./docs/architecture/3.10-intent-classification.png) |
| 3.11 | [LangGraph graph of each agent type](./docs/architecture/3.11-langgraph-graphs.png) |
| 3.12 | [Saving and using conversation history](./docs/architecture/3.12-conversation-history.png) |
| 3.13 | [Router prompt assembly and intent classification](./docs/architecture/3.13-router-prompt.png) |
| 3.14 | [Single-agent dispatch and cross-agent tools](./docs/architecture/3.14-single-agent-cross-tools.png) |
| 3.17 | [Presenting answers on the web and LINE](./docs/architecture/3.17-response-web-line.png) |
| 3.19 | [Hub-and-spoke architecture](./docs/architecture/3.19-hub-and-spoke.png) |

</details>

## Evaluation

Five evaluations. Full report: [docs/evaluation/report/evaluation-report.pdf](./docs/evaluation/report/evaluation-report.pdf) (Thai summary: [evaluation-report-th.pdf](./docs/evaluation/report/evaluation-report-th.pdf)).

| Study | Question | Result |
|---|---|---|
| Architecture | Which design completes the most tasks? | The production system (hub-and-spoke + multi-intent routing) completed 92.2% against 98.9% for a single agent, using 3.1× fewer input tokens |
| Multi-intent routing | Does it handle questions that need several agents? | Router correct on 411/430 calls (95.6%), split 44/44 multi-topic messages correctly; cross-topic tasks 80.6% vs 61.1% without splitting (p = 0.092, not significant with 12 tasks) |
| Router thinking level | Is the lowest thinking level still accurate? | Equally accurate (95.9% vs 96.2%) and almost twice as fast (1.36 vs 2.59 s) |
| Retrieval | Which embedding model is best? | Gemini had the highest nDCG@10 (0.805); final answers of the top 3 models were similarly correct (92.5–94.2%) |
| Tax calculation | Correct under the 2026 rules? | 26/26 cases; without the tool the model got 7/8 and still used the old social-security cap |

Run the evaluations yourself:

```bash
make evaluate           # all evaluations
make evaluate-routing   # router accuracy
make evaluate-rag       # retrieval quality
make evaluate-gurus     # Guru Agent
make evaluate-compare   # compare models
```

The studies in the evaluation report (every call logged to JSONL, resumable):

```bash
uv run python -m finance_ai.evaluation.architectures.study_cli --model ollama:deepseek-v4.1-flash  # architecture
uv run python -m finance_ai.evaluation.router_thinking.cli --rounds 2           # router thinking level
uv run python -m finance_ai.evaluation.router_thinking.multi_topic --rounds 2   # multi-topic routing
uv run python -m finance_ai.evaluation.embedding_study.study                    # retrieval
uv run python -m finance_ai.evaluation.embedding_study.end_to_end               # end-to-end answers per embedding model
```

Hand audits and notes for each study are in [`docs/evaluation/`](./docs/evaluation/).

## Getting Started

### Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) for dependencies
- A Google API key for Gemini (used for chat, OCR and embeddings),
  or Ollama / OpenRouter instead for chat

### Install

```bash
# get the code
git clone https://github.com/pakkaphon-tangtonglang/agenticaiforpersonalfinance.git
cd agenticaiforpersonalfinance

# install dependencies
make install

# create the config from the example, then add your API key
cp .env.example .env
#   set at least LLM_PROVIDER (google | ollama | openrouter) and that provider's key
#   Ollama needs no key when running locally at http://localhost:11434

# create the database tables (Alembic migrations)
make init-db

# (optional) seed demo data so the web pages have data on first open
uv run python scripts/seed_demo.py

# run the tests to check the install
make test
```

### Run

```bash
make dev    # development, auto-reload
make run    # production
```

- Web UI: `http://localhost:8080/`
- API docs: `http://localhost:8080/docs`

## Using It From Code

```python
from finance_ai.agents.llm_factory import create_chat_model
from finance_ai.agents.router_agent import orchestrate_query

result = orchestrate_query(
    "คำนวณภาษี เงินเดือน 1,200,000 บาท มีบุตร 2 คน ซื้อ RMF 100,000",
    chat_model=create_chat_model(),
    user_id="your-user-id",
)

print(result["intent"])    # "tax"
print(result["response"])  # Thai answer with the tax breakdown
```

Streaming:

```python
from finance_ai.agents.stream_utils import orchestrate_query_stream

for event in orchestrate_query_stream(
    "สรุปค่าใช้จ่ายเดือนนี้",
    chat_model=create_chat_model(),
    user_id="your-user-id",
):
    if event.event_type == "token":
        print(event.content, end="", flush=True)
```

## Project Structure

```
agenticaiforpersonalfinance/
├── src/finance_ai/
│   ├── agents/        # Router, specialist agents, Guru Agent and their tools
│   ├── tools/         # service layer: business logic, calculators, CRUD
│   ├── rag/           # ChromaDB, embeddings, retriever
│   ├── database/      # SQLAlchemy models and CRUD
│   ├── line/          # LINE chatbot (webhook, account linking, push)
│   ├── evaluation/    # evaluation suite
│   ├── core/          # config, logging, API security
│   ├── static/        # web UI (HTML/JS/CSS served by FastAPI)
│   └── main.py        # FastAPI entry point
├── tests/             # tests (mirror src/)
├── alembic/           # database migrations
├── docs/
│   ├── knowledge_base/  # RAG source documents
│   ├── gurus/           # guru profiles and sources
│   ├── evaluation/      # evaluation notes and reports
│   ├── architecture/    # architecture diagrams (chapter 3)
│   ├── screenshots/     # screenshots
│   └── deployment.md    # deployment guide
├── scripts/           # helper scripts (evaluation, demo data)
├── render.yaml        # Render deployment config
├── Makefile
└── pyproject.toml
```

## For Developers

### Make commands

```bash
make install       # install dependencies and the pre-commit hook
make init-db       # create the database tables
make migrate       # create a new migration
make dev           # development server (port 8080)
make run           # production server
make test          # tests with coverage
make coverage      # HTML coverage report
make format        # format with black
make lint          # lint with pylint
make typecheck     # type-check with mypy
make check         # all checks
make bootstrap     # run migrations and build the RAG index (used at server start)
make guru-index    # build the guru knowledge base
make clean         # remove generated files
```

### Code standards

- Every function has type hints and a docstring
- Functions are at most 20 lines
- `Decimal` for all money, never `float`
- Tests first (TDD), coverage above 90%
- pylint above 9.0, mypy with no errors

## Supported Language Models

Set in `.env`:

| Provider | Setting | Model |
|---|---|---|
| Google Gemini (production, chat and OCR) | `LLM_PROVIDER=google` | `gemini-3.5-flash` |
| Ollama | `LLM_PROVIDER=ollama` | `minimax-m3` |
| OpenRouter | `LLM_PROVIDER=openrouter` | set with `OPENROUTER_MODEL` |

## Deployment

Full guide (Render + Neon Postgres, environment variables, troubleshooting): [docs/deployment.md](./docs/deployment.md).
Render config: [`render.yaml`](./render.yaml).

## Contributing

1. Fork the repository
2. Create a branch (`git checkout -b feature/your-feature`)
3. Commit your changes
4. Push to your branch
5. Open a pull request

Every PR must pass `make check` (tests, coverage above 90%, lint, type check).

## License

For **personal and educational use only** (see [LICENSE](./LICENSE)).
Commercial use requires written permission from the copyright holder.

## Built With

- Agent orchestration: [LangGraph](https://github.com/langchain-ai/langgraph)
- Language models: [Google Gemini](https://ai.google.dev/) (or Ollama / OpenRouter)
- Vector database: [ChromaDB](https://www.trychroma.com/)
- Market data: [yfinance](https://github.com/ranaroussi/yfinance), [SET](https://www.set.or.th/), [AIMC](https://www.aimc.or.th/)
- Tax rules: [Thai Revenue Department](https://www.rd.go.th/)

---

**Disclaimer:** This system provides information for educational purposes only and is not financial advice.
Consult a professional before investing. Tax calculations follow the 2026 (B.E. 2569) Thai tax rules and may not include later changes.
