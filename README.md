# spanblame

I broke a small instrumented service 2,500 times and measured how often each way of reading the trace points at the span that actually caused the failure.

## Why I built this

Most of my research is about picking the signal out of noisy data: which mutational process explains a tumour's mutations, which feature explains an outcome. Distributed tracing looked like the same shape of problem with a nicer answer key. A failed request leaves a tree of spans, and somewhere in that tree is the call that caused the trouble. Everyone's first instinct is "look at the span with the red error marker on it". I wanted to know how often that instinct is right, and what it takes to do better, so I built a service where I know the answer for every single request.

## What it does

1. Runs a simulated retrieval-agent request: 13 spans across four services, with a plan step, a retrieval step, three tool calls and a generation step.
2. Emits every span through the real OpenTelemetry Python SDK, with log events and error statuses, and reads them back from the SDK's in-memory exporter. The output is ordinary span data, not a bespoke format.
3. Injects exactly one fault per failed request, in one of five flavours: a call raises; a flaky call is retried until the budget runs out; one call hangs; a call returns malformed data and the *next* call throws on it; a lookup returns nothing and no span errors at all.
4. Records which span was the real cause. That is the answer key.
5. Ranks the spans with eight rules of thumb (blame the span that threw, the deepest error span, the slowest span, and so on) and with a cross-validated logistic ranker over 15 span features.
6. Scores every method by top-1 accuracy, top-3 accuracy and mean reciprocal rank, overall and per fault type, with bootstrap intervals.
7. Writes a static report to `site/index.html`.

## Results

Every number comes from `results/results.json`, written by `scripts/run_all.py` (2,500 failed requests, 600 healthy ones, seed 7, 37,430 spans).

- **The span carrying the error is the span that caused the failure in only 40.0% of failed requests.** In the rest, the errors sit somewhere else in the tree or there is no error status at all.
- **"Blame the span that threw" gets 45.1% top-1 overall**, but that average hides everything: it is 100% right when a call genuinely raised, and **0% right** on the 500 requests where a call returned bad data and the *next* call threw on it. There it blames the victim, every time.
- **The best single rule is "blame the span that threw, otherwise the most unusually slow one": 59.8% top-1** (95% CI 57.9–61.8).
- **A 15-feature ranker gets 74.2% top-1** (95% CI 72.4–75.8) and **97.2% top-3**.
- **One structural feature does most of that work.** Marking the call that ran immediately before the span that threw lifts the ranker from 67.6% to 74.2% overall, and from 12.6% to 39.6% on bad-input failures. It costs one pass over the tree.
- **Timing alone gets surprisingly far.** A ranker that never looks at error status reaches 59.7%, about level with the best rule that does.
- **Nothing handles the quiet failure.** When a lookup returns nothing and no span errors, the best method still only reaches 41.2%.

The practical version: rank, do not pick. Handing three candidate spans to whatever reads the trace next is nearly free and far more likely to contain the right one.

## Limitations

- **The traces are generated, not captured from production.** One service, one fixed request shape, five hand-written fault types, exactly one cause per request. Real systems break in several places at once and have causes that never get a span. These numbers describe how the rules behave on this corpus, not in production.
- Because I wrote the faults, I also wrote the ceiling. A rule that happens to match my idea of "bad input" looks better here than it would in the wild.
- The log events are a severity and a short string. I do not read the message text at all, and a real root-cause tool would.
- The ranker is a logistic regression on 15 features. It is cross-validated by request, so no request is in both training and test, but it was never tested on a differently shaped service.
- Span names are deliberately excluded from the features, so the model cannot memorise "db_query is usually at fault". That makes the numbers lower and more honest.
- It all ran on my laptop. Generating and scoring the whole corpus takes under a minute.

## How to run it

```
pip install -r requirements.txt
python -m pytest tests -q          # 21 tests
python scripts/run_all.py          # writes results/results.json
python scripts/make_report.py      # writes site/index.html
```

Both scripts are deterministic: same seed, same numbers.

## Layout

```
spanblame/      the pipeline, fault injection, features, localizers, scoring
scripts/        run_all.py (analysis) and make_report.py (the static report)
tests/          pytest suite covering the trace shapes and the scoring
results/        results.json, the only source for every number quoted above
site/           the static report, generated from results.json
```

## Data and privacy

There is no real data here, and nothing to leak. Every trace is generated locally from a seeded random number generator. Nothing is uploaded, no API key is needed, and the report is a single static HTML file with no scripts and no network calls.
