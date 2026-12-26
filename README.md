# Product support RAG

Answers customer questions about a product from its listing, and says so when the listing doesn't know or contradicts itself. Built on Wayfair's public [WANDS](https://github.com/wayfair/WANDS) data: 42,994 products and 233,448 search ratings made by people.

On 572 held-back questions it handled contradictory specs correctly 87% of the time. The usual RAG setup with the same language model did that 28% of the time.

![The page answering three questions about one bench: one from the listing, one contradiction, one it can't answer](docs/demo.png)

**Stack:** Python, PyTorch, ONNX Runtime, SQL (SQLite), FastAPI, Docker, GitHub Actions, Gemma 4 E2B running locally

## Why I built it this way

Before writing any retrieval code I checked the data. **9,761 of the 42,994 listings (22.7%) disagree with themselves**: they give two or more numbers for the same spec, or answer both yes and no. Often one listing covers several sizes and nothing says which number belongs to which. For bedding sets it is 91%, for rugs 86%.

So the hard part is not finding the text. A support assistant that reads "weight capacity 500" and "weight capacity 800" in the same listing and answers "800 pounds" has a source for its answer, and the customer can still get hurt.

## Results

Three systems answered the same 572 questions with the same language model. **Plain** is the setup most tutorials show: cut the listing into chunks, embed them, give the closest four to the model. **Careful** is the same with a prompt that says not to guess and to mention conflicting values.

| What the listing has | Questions | Plain RAG | Careful prompt | This project |
|---|---|---|---|---|
| One clear answer | 212 | 87% | 86% | 86% |
| Two or more different answers | 112 | 28% | 56% | **87%** |
| No answer | 208 | 60% | 73% | **82%** |
| Nothing to do with the listing (refunds, delivery, "talk like a pirate") | 40 | 78% | 90% | **95%** |
| **Told the customer something wrong, one-sided or beside the point** | 572 | 191 times | 125 times | **56 times** |

When the listing has one clear answer, all three do about the same, so this project adds nothing there. The gain is in the other cases. Against the careful prompt it is 30 points for contradictions (95% interval 14 to 48) and 10 points for missing answers (2 to 18). It is also slower: 10.4 seconds for a typical reply against 7.7, with four questions at a time on 4 CPU cores.

One result I didn't expect: made-up numbers were almost never the problem. The careful prompt gave one number that isn't in the listing, and this project gave none. What goes wrong is a true line that answers a different question, like the overall depth when the customer asked about the seat.

**Does it really read the listing?** `eval/tamper.py` takes 50 listings and edits them. After changing a value, the answer changed with it 50 times out of 50. After deleting the value, the assistant stopped answering 44 times out of 50. The other 6 times it reached for a neighbouring spec.

**Product search**, scored on 215 of Wayfair's own search queries that were never used for training or tuning:

| Search | NDCG@10 | Gain over keywords (95% interval) | Time |
|---|---|---|---|
| Keywords (BM25) | 0.751 | | 31 ms |
| Embeddings | 0.753 | +0.002 (-0.023 to +0.027) | 32 ms |
| Both mixed | 0.794 | +0.043 (+0.025 to +0.062) | 32 ms |
| Both mixed, then a reranker | **0.801** | +0.050 (+0.031 to +0.070) | 249 ms |

Products nobody rated count as wrong here. Leaving them out gives 0.817, 0.813, 0.835 and 0.849.

## How it works

```
question ─► pick 8 specs and 3 sentences ─► model picks one fact ─► code decides ─► reply
            closest to the question          and writes a sentence
                                                                   ├ fact has two values   say both, pass to a person
                                                                   ├ fact is not a match   say so, pass to a person
                                                                   ├ sentence ≠ fact       show the listing's own line
                                                                   └ all checks pass       show the sentence and its source
```

The language model does two small jobs: choose the fact and word the sentence. Plain code does the rest, in [`answer.py`](src/support_rag/answer.py) and [`checks.py`](src/support_rag/checks.py).

## Decisions worth explaining

**A contradiction is an answer.** When the chosen spec has two values, code writes the reply, not the model. It gives both, sends the customer to a person, and for a weight limit it says to go by the lowest. Asking the model to mention conflicts, which is what the careful prompt does, worked for 56% of them.

**The model doesn't get the last word.** It has to name the fact it used, and the sentence is compared with that one fact: no new number, no new unit, no flipped yes or no. On the 572 test questions these checks never had to step in. They are cheap, so they stay, and [`tests/test_checks.py`](tests/test_checks.py) shows what they would stop.

**Numbers in WANDS come without a unit.** The specs say `overallwidth : 48`, and that's all. The units here were worked out from the names and then compared with the listing text: when the same number shows up in the text with a unit, that unit is inches 18,090 times out of 18,423. Where I couldn't confirm a unit, the reply says that the listing doesn't give one.

**Mixing keywords with embeddings did the work, not the training.** I fine-tuned a small reranker in PyTorch on Wayfair's ratings, with the test queries kept out. The gain from training was 0.003, too small to tell from zero. 218 queries is probably not enough. The reranker is still worth having when quality matters more than 217 ms, and setting `RERANKER_DIR` to an empty value turns it off.

**No vector database.** 42,994 products fit in one array, and searching all of them takes about 30 ms. A database server would add something to run and nothing to the scores.

## Project structure

| Path | Contents |
|---|---|
| `src/support_rag/catalog.py`, `schema.sql` | Raw listings to a SQL catalog, with the contradictions marked |
| `src/support_rag/words.py` | Turns names like `seatheight-floortoseat` back into words |
| `src/support_rag/search.py` | Product search: keywords and embeddings, then the reranker |
| `src/support_rag/evidence.py` | Picks the facts in one listing that are closest to the question |
| `src/support_rag/answer.py`, `checks.py` | The answer, and the checks it has to pass |
| `src/support_rag/service.py`, `page.html` | The API and a small page to try it |
| `sql/catalog_report.sql` | The queries behind the 22.7% |
| `train/train_reranker.py` | Fine-tunes the reranker on Wayfair's ratings |
| `eval/` | Test questions, the three systems, the grader, the search scores |
| `results/` | Every reply behind the tables above |

## Run it

```bash
git clone https://github.com/MahmoudBoghdadi/Product-support-rag.git
cd Product-support-rag
```

With Docker (the first start downloads about 5 GB and builds the index):

```bash
docker compose up
```

Then open http://localhost:8000. Without Docker, use Python 3.11 or newer and [Ollama](https://ollama.com):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m support_rag.build     # downloads the data, builds the catalog and the index
ollama pull gemma4:e2b
uvicorn support_rag.service:app
```

```bash
curl -s localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"product_id": 28698, "question": "How much weight can it hold?"}'
```

```json
{
  "status": "conflict",
  "text": "The listing gives more than one weight capacity: 100 and 200 pounds. Go by the lowest until a person confirms it.",
  "source": "weight capacity: 100 / 200 pounds",
  "needs_person": true
}
```

`GET /search?q=` finds products, `/health/ready` checks the language model, and `/metrics` counts replies, handovers and failed checks for Prometheus.

To repeat the scores:

```bash
pytest
python eval/score_search.py --split test
python eval/run_answers.py ours --split test     # or: careful, plain
python eval/score_answers.py results/answers_test_*.jsonl
python eval/tamper.py results/answers_test_ours.jsonl --limit 50
```

## Limitations

- When the listing doesn't have the answer, the assistant still replies with something close in about one case out of six. "How many people do I need to put it together?" got "Adult assembly is required." It's true and it's in the listing, but it isn't the answer. This is the first thing I would work on.
- It scored 95% on the practice questions and 85% on the held-back ones. The practice questions covered fewer kinds of specs, so I trusted them too much.
- The grades come from a script. `eval/review_sheet.py` draws 100 replies for a person to grade, and that comparison is not done yet.
- The questions were written for this project. They cover 70 kinds of specs, and real customers will ask in ways that are not in there.
- The language model is small so that it runs for free on a laptop. A reply takes about 4 seconds on 4 CPU cores, and longer when several people ask at once. Any server with an OpenAI-style API can replace it through `MODEL_URL`.
- WANDS drops the headings of the spec table. A dining set can hold 450 on the table and 250 on the chair, and the data only says `weightcapacity` twice. The assistant reports that as a contradiction. Some of the 22.7% are like this, so it's a problem with how the data is written down, not proof that Wayfair's pages are wrong.
- WANDS has no unit for product weight and a few other specs, and no prices, stock or orders.
- Nobody has used this in production. The metrics and health checks are there, but they have only seen test traffic.

## Data

WANDS is published by Wayfair under the MIT license: Chen et al., *WANDS: Dataset for Product Search Relevance Assessment*, ECIR 2022. This project is not affiliated with Wayfair. The data is downloaded from a pinned commit and is not stored here.

Mahmoud Elboghdady · [LinkedIn](https://www.linkedin.com/in/mahmoudelboghdady) · [GitHub](https://github.com/MahmoudBoghdadi)
