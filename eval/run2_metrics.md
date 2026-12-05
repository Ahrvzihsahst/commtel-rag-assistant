## Retrieval (hit@6: at least one gold passage present)

| Category | n | hit in `retrieved` | hit in `retained` | all gold passages retrieved |
|---|---|---|---|---|
| single_passage | 9 | 9/9 (100%) | 9/9 (100%) | 9/9 (100%) |
| table_lookup | 4 | 4/4 (100%) | 4/4 (100%) | 4/4 (100%) |
| multi_document | 2 | 2/2 (100%) | 1/2 (50%) | 2/2 (100%) |
| version_dependent | 1 | 1/1 (100%) | 1/1 (100%) | 1/1 (100%) |

## Refusal behaviour

- Unanswerable questions refused: 4/4 (100%)
- Answerable questions wrongly refused: 5/16 (31%)
- Answers that passed verification: 11

## Latency

- Median: 20.2 s
- p95: 38.5 s

## Terminations

- answered: 11
- refused_no_context: 3
- refused_unverified: 6
