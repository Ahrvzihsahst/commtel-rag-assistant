## Retrieval (hit@6: at least one gold passage present)

| Category | n | hit in `retrieved` | hit in `retained` | all gold passages retrieved |
|---|---|---|---|---|
| single_passage | 9 | 9/9 (100%) | 9/9 (100%) | 9/9 (100%) |
| table_lookup | 4 | 4/4 (100%) | 4/4 (100%) | 4/4 (100%) |
| multi_document | 2 | 2/2 (100%) | 1/2 (50%) | 2/2 (100%) |
| version_dependent | 1 | 1/1 (100%) | 1/1 (100%) | 1/1 (100%) |

## Refusal behaviour

- Unanswerable questions refused: 4/4 (100%)
- Answerable questions wrongly refused: 11/16 (69%)
- Answers that passed verification: 5

## Latency

- Median: 12.2 s
- p95: 17.7 s

## Terminations

- answered: 5
- refused_no_context: 13
- refused_unverified: 2
