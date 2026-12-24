# Two-Tower Retrieval — session-based product recommendation

[![CI](https://github.com/paulhowever/two-tower-retailrocket/actions/workflows/ci.yml/badge.svg)](https://github.com/paulhowever/two-tower-retailrocket/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.12-blue)
![license](https://img.shields.io/badge/license-MIT-green)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen)](.pre-commit-config.yaml)

A personal project: does a learned **two-tower (bi-encoder)** retrieval model find the next item of a
shopping session better than simple baselines? Data:
[RetailRocket](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset).

## Result

None yet. The code was first written in July 2026 and has only been run on synthetic data so far.

Reproduce:

```bash
make setup && make data && make baselines && make train && make index && make eval
```

## Quickstart (no Kaggle account needed)

The whole pipeline runs end-to-end on a **synthetic** dataset — useful for a first look, CI, and
development:

```bash
make setup     # editable install + pre-commit hooks
make smoke     # prepare -> baselines -> train -> index -> evaluate on synthetic data
```

For the real dataset, place your Kaggle API token at `~/.kaggle/kaggle.json` and run `make data`
(defaults to RetailRocket), then `make train`, `make index`, `make eval`.

## Architecture

```
        session history + context                     candidate item
        (item ids, categories)                      (item id, category)
                 │                                         │
        ┌────────▼────────┐                       ┌────────▼────────┐
        │   Query tower   │   shared item         │   Item tower    │
        │ encoder(mean/gru│◄──embedding table────►│  (MLP head)     │
        │ /attn/sasrec)   │                       │                 │
        │   + MLP head    │                       │                 │
        └────────┬────────┘                       └────────┬────────┘
             L2-norm                                    L2-norm
                 │                                         │
                 └──────────  cosine / τ  ─────────────────┘
                             (sampled softmax + logQ + MNS)

Serving:  item tower → FAISS index (offline)   |   query tower → ANN search (online)
```

See [`docs/architecture.md`](docs/architecture.md) for details.

## What's in here

```
src/twotower/
├── data/        # download, sessionize, unified temporal splits, datasets, negatives
├── models/      # shared embeddings, session encoders, towers, two-tower model
├── training/    # sampled-softmax + logQ loss, MNS, train loop, seeding, MLflow
├── index/       # FAISS index (normalize + inner product), catalog build, retrieval
├── eval/        # the reusable evaluation protocol: metrics, catalog metrics, slicing
├── serving/     # FastAPI retrieval service + bundle export
├── baselines.py # popularity + co-visitation baselines
└── pipeline.py  # end-to-end orchestration used by scripts
configs/         # Hydra config groups (data / model / training / loss / index / eval)
scripts/         # thin Hydra entrypoints
notebooks/       # EDA, error analysis
docs/            # methodology, evaluation protocol, results
tests/           # unit + integration tests (metrics, logQ, masking, FAISS recall, API)
```

## The evaluation protocol (headline)

Every model — baselines and the two-tower alike — is scored through the same
[`EvaluationProtocol`](src/twotower/eval/protocol.py) over one frozen
[`UnifiedSplits`](src/twotower/data/splits.py) artifact. A model plugs in by producing a
`RetrievalOutput` (top-K item lists over the test sessions); the protocol owns metrics, slicing and
the comparison table. See [`docs/evaluation_protocol.md`](docs/evaluation_protocol.md).

## Reproducibility

- **Configuration:** Hydra config groups; override anything from the CLI or sweep with `-m`.
- **Tracking:** MLflow in a local SQLite file, no account required.
- **Seeding:** one `seed_everything` call.
- **Serving:** `make serve` exports a bundle and launches FastAPI; `docker compose up` runs the
  service + MLflow UI.

## License

MIT — see [LICENSE](LICENSE).
