# PM Copilot

A retrieval-augmented (RAG) chatbot that answers product management questions using transcripts from Lenny's Podcast, and cites the guest and episode behind each point. It runs locally with Ollama.

![PM Copilot interface](reports/screenshot.png)

## How it works

1. **Load** the transcript files and their metadata (guest, title, date, YouTube link)
2. **Chunk** them into 1,000-character pieces with 200-character overlap
3. **Embed** each chunk with `nomic-embed-text` and store it in ChromaDB
4. **Retrieve** the 5 chunks closest to the question
5. **Generate** an answer with `llama3.2`, prompted to use only those excerpts, cite them, and say so when they don't cover the question
6. **Display** it in a Gradio web app

## Run it

You need Python 3 and [Ollama](https://ollama.com) running.

```bash
ollama pull nomic-embed-text
ollama pull llama3.2

pip install -r requirements.txt

# Transcripts are not included in this repo. Clone them into the project folder:
git clone https://github.com/ChatPRD/lennys-podcast-transcripts.git

python3 build_chromadb_quick.py   # 20 episodes, about 2-3 minutes
# or: python3 build_chromadb.py   # every episode, about 15 minutes

python3 chatbot.py
```

`build_chromadb_quick.py` deletes and rebuilds an existing `chroma_db` folder. `build_chromadb.py` leaves an existing one alone.

## Evaluation

These results use an index of **20 episodes (2,329 chunks)**, not the full archive.

**Local system, 10 questions**

| Metric | Result |
|---|---|
| Average response time | 11.7 s |
| Citations matching a retrieved source | 94.7% (18 of 19) |
| Inspect AI: citation quality | 0.40 |
| Inspect AI: answer completeness | 0.65 |
| Inspect AI: grounding | 0.60 |

**Model comparison, 5 questions, same retrieved context**

| Model | Quality (0-10) | Avg. response time | Total cost | Weighted score |
|---|---|---|---|---|
| Claude Haiku 4.5 | 8.3 | 3.48 s | $0.0129 | **0.896** |
| Llama 3.2 (local) | 8.8 | 11.45 s | $0 | 0.750 |
| Claude Sonnet 4.5 | 8.5 | 6.67 s | $0.0403 | 0.748 |
| Claude Opus 4.6 | 9.8 | 15.29 s | $0.1085 | 0.392 |

Weighted score = 40% quality + 30% speed + 30% cost, each normalized to 0-1.

**Limits of these results**

- The quality score is a simple heuristic (answer length, citations, PM keywords, action words), not a human or model judgment.
- The samples are small: 5 and 10 questions.
- Costs use Anthropic list prices per million tokens (input/output): Opus 4.6 $5/$25, Sonnet 4.5 $3/$15, Haiku 4.5 $1/$5. Llama counts only API cost, not hardware or electricity.

### Reproduce it

```bash
python3 collect_metrics.py                 # local latency and citations
inspect eval inspect_eval_local.py         # Inspect AI scores

export ANTHROPIC_API_KEY="your-key"        # the Claude scripts need a paid API key
python3 evaluate_claude_comparison.py
python3 add_local_to_comparison.py
python3 add_opus_to_comparison.py
python3 calculate_final_score.py
```

## What's here

| Path | Contents |
|---|---|
| `chatbot.py` | The app |
| `build_chromadb*.py` | Index builders |
| `collect_metrics.py`, `evaluate_*.py`, `inspect_eval_local.py`, `add_*.py`, `calculate_*.py` | Evaluation scripts |
| `*.json` | Saved evaluation results |
| `reports/` | Project milestone reports (Quarto) |

## Known limitations

- No conversation memory: each question stands alone
- It lists guests' views more often than it synthesizes them
- It only knows what the transcripts cover

## Team

Hitanshi Dhaktode and Shreya Mansingh Shinde. Built as a course project at UT Austin.

## Data credit

Transcripts belong to Lenny's Podcast and its guests, and are available for personal and educational use through the [community transcript archive](https://github.com/ChatPRD/lennys-podcast-transcripts). This project is not affiliated with Lenny's Podcast.
