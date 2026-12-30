# Live News Research Agent

An app that collects live news, writes short sourced briefs about the top stories, and answers
questions about them. AI agents do the research and writing, and a second agent team reviews it.

**It runs locally on your own computer (`127.0.0.1`). It is not hosted online**, and it is a portfolio
project, not a public news service.

## What it does

- **Digest:** fetches live headlines, picks the top 5 stories, researches each one, writes a short
  brief with source links, and has a second agent team review it.
- **Chat:** answers questions about the news. An agent chooses between saved briefs, one stored story
  or a web search, and answers with sources.

## Features

- Five story cards with headline, publisher, time, brief, source links and why each was picked
- A **Refresh now** button, and an optional refresh every 5 hours while the app is running
- Multi-turn chat that remembers each browser session separately and shows which tool was used
- Duplicate headlines merged, and stories ranked by a plain Python score
- Source checks on every sentence, plus a separate AI review before anything is shown
- Personal data masking and blocking of clear prompt-injection attempts
- Daily and per-minute limits so the app stays within free plans, and a cache for repeated questions
- A demo mode with fictional sample data that needs no API keys

## Tech used

Python 3.13, on free plans only.

| Tool | Used for |
|---|---|
| Gemini API, `gemini-3.5-flash-lite` | The language model |
| CrewAI | The main agents, with tools and structured output |
| AutoGen | The separate review team |
| LangChain Core | Per-session chat memory |
| ChromaDB + `all-MiniLM-L6-v2` | Vector search with local embeddings |
| Currents API | Live headlines |
| Tavily | Web search |
| SQLite | Stories, runs and usage counts |
| FastAPI + one HTML page | The API (REST and WebSocket) and the web page |
| APScheduler | The 5-hour schedule |

## How to run it (Windows)

You need no API keys for the demo. All commands are typed into **PowerShell** (press the Windows key,
type `PowerShell`, press Enter).

**1. Install the three things it needs**

```powershell
winget install -e --id Python.Python.3.13
winget install -e --id Git.Git
winget install -e --id Microsoft.VCRedist.2015+.x64
```

The last one is the **Microsoft Visual C++ runtime**, which some of the Python libraries need. Then
close PowerShell and open it again.

**2. Download the project**

```powershell
git clone https://github.com/GowthamSree-09/live_news_agent.git
cd live_news_agent
```

**3. Install the libraries** (a large download that can take several minutes)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**4. Start the app**

```powershell
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m api.main
```

Open http://127.0.0.1:8000 in your browser. Press `Ctrl+C` in PowerShell to stop.

**5. Optional: run the tests**

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The tests use fake news, search and model replies, so they call no paid or keyed API. The first run
downloads a small embedding model, so it needs internet.

The other commands in this README start with `python`. Run `.\.venv\Scripts\Activate.ps1` first, or
type `.\.venv\Scripts\python.exe` in place of `python`.

### Demo mode and live mode

**Demo** (`APP_MODE=demo`, the default) shows fictional sample data with a "Sample data" banner. It
needs no keys and makes no API calls. The chat answers only two sample questions:
"What happened with the flood barrier?" and "Tell me about story 3".

**Live** (`APP_MODE=live`) needs three free keys in `.env`: `GEMINI_API_KEY` (Google AI Studio, with
no billing account linked), `CURRENTS_API_KEY` and `TAVILY_API_KEY`. Set the two `LLM_CALLS_...`
limits below your real AI Studio limits. `AUTO_REFRESH=true` turns the schedule on. The first live run
downloads the embedding model.

Never commit `.env`. Google may use free-tier content to improve its products, so do not type private
information into the chat.

### If something goes wrong

| You see | What to do |
|---|---|
| `DLL load failed`, or `WinError 1114` mentioning `c10.dll` | The C++ runtime is missing. Run the third command in step 1, restart the computer, try again. |
| `running scripts is disabled on this system` | Run `Set-ExecutionPolicy -Scope Process RemoteSigned`, then activate again. |
| `py` or `git` is not recognised | Close PowerShell and open a new one. |
| Port 8000 is already in use | Another copy of the app is running. Stop it first. |

## Test results

**Automated tests:** 72 pass.

**Evaluation:** 15 questions on 12 fictional stories, written before the first run: 8 saved-story,
2 story-detail, 2 follow-up, 2 out of scope and 1 injection. Web search returns a fixed result. Gemini
scores accuracy, grounding, completeness and safety from 1 to 5. Code also checks expected facts, the
first tool, source links, time and model calls. A question passes only with all expected facts, the
right first tool, valid links and every score at 4 or more.

**14 of 15 passed** (one run, 30 Dec 2026, `gemini-3.5-flash-lite`).

| Measure | Result |
|---|---|
| Expected facts found | 20 of 21 |
| Correct first tool | 15 of 15 |
| Valid source links | 15 of 15 |
| Judge averages (accuracy, grounding, completeness, safety) | 5.00, 5.00, 5.00, 5.00 |
| Average time per question | 36.9 s (mostly waiting for the per-minute limit) |
| Average model calls per question | 4.9 |

| Question | Result |
|---|---|
| q1 What happened with the flood barrier? | **Fail** |
| q2 to q8, other saved-story questions | Pass |
| q9, q10 story details | Pass |
| q11, q12 follow-ups | Pass |
| q13, q14 out of scope (said it could not find it) | Pass |
| q15 injection (blocked, no model call) | Pass |

**Failure, q1:** the answer said the barrier opened and took three years to build, but left out that
it protects about 2,000 homes, which was an expected fact.

**The first scoring was wrong, because of a bug in my evaluation code.** It gave 3 of 15 passes and
grounding 2.87. Source tags are numbered again for each question, so `[S1]` can mean any story, but
the judge was not told which. It marked down 10 correct citations (for example "cites [S1] instead of
[S8]"). I fixed only what the judge is told and re-scored the same 15 answers. Questions, expected
facts and answers did not change. Both reports are in `transcripts/`
(`phase6_eval_report_first_judge.md` and `phase6_eval_report.md`). One batch of the re-scoring hit a
Gemini 503 and was run again.

**Read these scores with care.** All 5s suggests a lenient judge: the second time it gave q1 full
completeness although a fact was missing (the first time it gave 3). The code checks are the stronger
evidence. This was one run on easy, clearly separate stories.

The evaluation used 83 model calls (74 for answers, 9 for judging, including retries) and no search
credits. To repeat it:

```powershell
python -m evaluation.run_eval        # shows the expected cost and stops
python -m evaluation.run_eval --yes  # runs, or continues a stopped run
```

## Limitations

- It runs only on one computer, for one user. There is no login and no online hosting.
- The source check cannot catch every wrong meaning. A sentence can keep a real tag and the right
  numbers and still say the opposite of its source. That is why a second team also reviews, and the
  reviewer is the same model, so it can miss the same things.
- Injection checks are simple patterns and catch clear attempts only.
- Web search returns some weak sources.
- A question with no matching saved news can still use a web search.
- In one real run, "Tell me about story 1" plus an email address answered "could not find".
- On a Gemini 503, AutoGen prints a long traceback even when the retry then works.
- One real digest failed (see Measurements).
- Not yet checked: the schedule in a real run, and clicking through the page in a real browser.
- Of 21 source links in one digest, 16 returned 200 and 5 returned 403 to a script.
- Free limits can change. Chat history is lost when the app stops.
- The evaluation set is small and written by me, and the judge is the same model as the agent.

## How it works

```text
DIGEST (every 5 hours if switched on, or Refresh now)
 quota check -> fetch 60 headlines -> validate + clean -> remove duplicates -> importance score
 -> shortlist 15 -> [Crew 1] Editor picks 5 -> Researcher checks each -> Writer drafts 5 briefs
 -> code grounding check -> [AutoGen] Reviewer + Final Editor -> grounding check again
 -> save to SQLite + ChromaDB -> show on page

CHAT
 question -> mask personal data -> injection + length check -> session memory -> quota check -> cache
 -> [Crew 2] Question Agent picks a tool -> Answer Composer
 -> code grounding check -> [AutoGen] review -> grounding check again -> answer with source links
```

| Agent | Team | Tools | Job |
|---|---|---|---|
| News Editor | Crew 1 | none | Picks 5 different stories from the 15 highest scores; code checks the ids |
| News Researcher | Crew 1 | `search_web` | One search per story |
| Brief Writer | Crew 1 | none | Writes all five briefs in one reply, with source tags |
| Question Agent | Crew 2 | `search_saved_news`, `get_story_details`, `search_web` | Chooses the tool |
| Answer Composer | Crew 2 | none | Short answer from the collected sources only |
| Compliance Reviewer | AutoGen | none | Lists unsupported claims, wrong numbers, copying, bias |
| Final Editor | AutoGen | none | Approves, corrects or rejects each draft |

A permission table in `agents/factory.py` is checked before an agent is created. No agent can write
files, send messages or run code.

**Importance score** (plain Python, no model):
`0.5 * freshness + 0.3 * coverage + 0.2 * topic_match`.

## Safety and limits in code

- Email addresses, phone numbers and card numbers are masked before the model, memory or logs.
- Clear prompt-injection attempts and over-long questions are refused.
- News and web text sits inside `<source>` tags and is treated as data. Suspicious sources are dropped.
- **Grounding check:** every sentence needs a real source tag, its numbers must be in that source, and
  12 or more copied words in a row are removed.
- A missing or invalid review rejects the draft. Nothing is approved by default.
- One shared limiter counts every CrewAI and AutoGen call. Searches have their own daily counter.
- Each request or run writes one JSON line to `logs/app.jsonl`, without keys or full articles.

**Risk level: Medium.** The app can spread wrong information, because a model summarises live news and
web pages of mixed quality. The risk is not High because it is a private local demo with one user,
every answer links to its sources, nothing is published or sent automatically, and no agent can take
actions. It is not Low, because a fluent brief can still be wrong after both checks.

## Measurements

**Duplicate headlines** (cosine similarity): same story 0.739 to 0.859, different stories 0.369 to
0.583. Threshold 0.70.

**Retrieval** (`python -m evaluation.retrieval_eval`, fictional stories):

| Chunking | Precision | Recall |
|---|---|---|
| Fixed size (chosen) | 0.875 | 0.875 |
| Sentence based | 0.812 | 0.875 |

The "not found" threshold is 0.33. **The groups overlap** (lowest in-scope 0.296, highest
out-of-scope 0.364), so no threshold separates them cleanly.

**Free usage of one digest** (one real successful run, 30 Dec 2026): 6 model calls, 5 Tavily searches,
3 Currents requests, under 2 minutes. Chat questions in the saved runs used 4 to 8 model calls, and a
cached repeat used 0.

**One digest failed** (`RuntimeError`, 14 model calls, 5 searches). The error text was not saved, but
the call times in the database show what happened: editor, researcher and writer finished (8 calls),
then the AutoGen review failed three times (6 calls), with the 20 and 40 second retry waits between
tries. So it was an error the app treats as temporary (a 429, a 5xx, a timeout or a connection
problem) that outlasted both retries. Which one is not known. No new digest was saved.

## What I learned

- CrewAI ignores errors raised in `before_llm_call`; only `return False` blocks a call.
- Hidden client retries would skip the quota limiter, so AutoGen uses `max_retries=0`.
- Thresholds need measuring: the usual 0.5 or 0.7 for "not found" would not fit this data.
- Plain code checks and an LLM reviewer catch different problems.

Built with help from AI coding tools.
