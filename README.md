# fold-recall

What does a large language model add when it meets a protein question: does it recall proteins it has seen, or does it read the sequence in front of it?

## Result in four lines

| question | result |
|---|---|
| LMFold (frozen ESM-2 650M, OLMo-2 7B with LoRA, frame head), 339 test chains with no detectable training relative | TM-score 0.599 for the text-pretrained model, 0.558 for the same network from random weights (+0.040, 7% relative: consistent but modest, one seed per arm), 0.514 for a from-scratch trunk, 0.200 with shuffled residues. ESMFold on the same chains: 0.847. |
| Does the pretrained model's lead last? | It shrinks during training: 0.187 at epoch 1, 0.034 at epoch 6 (validation). |
| Stability, parts 1-2 | Claude models rank the tolerated variant first in 0.61-0.74 of matched pairs without the wild type (ESM-2 650M: 0.906), and 0.945-0.952 when told the wild type and the substitution. |
| Structure recall, part 3 | Copying the best training relative scores 0.928 where a relative at 90% identity or more exists, and 0.084 where none is detectable. |

## Links

- Report, 4 pages: [`paper/report/fold_recall_report.pdf`](paper/report/fold_recall_report.pdf)
- Project page: <https://luizpiochi.com/fold-recall/> (source in `site/`)
- Registered protocol: [`PROTOCOL.md`](PROTOCOL.md)
- Where every number comes from: [`site/NUMBERS.md`](site/NUMBERS.md)

## Try it

No API key, no GPU. The model replies in the demos are recordings of real runs; the agent, tools and service are the real code ([`demo/DEMO.md`](demo/DEMO.md) explains the split).

```bash
pip install -e ".[agent]"          # Python >= 3.11
python demo/run_demo.py            # the agent over a real MCP tool server, with a recorded model
python demo/service_demo.py        # the FastAPI service, /judge included, in one process
docker compose up --build demo     # or the same service in a container
```

Install and tests, as the CI workflow does it (the tests also need CPU `torch` and `transformers`; they build tiny models from a config and download nothing):

```bash
pip install -e ".[agent,dev]"
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "transformers>=4.48"
pytest -q
```

## Pipeline

Each stage is a numbered entry point in `scripts/`, run as `python scripts/NN_name.py <step> [args]`. With no argument it lists the steps. The as-run code of every step is in `steps/`; [`docs/SCRIPTS.md`](docs/SCRIPTS.md) maps the old script names to commands.

- `01_build_items.py`: stability items and pairs
- `02_run_models.py`: language-model arms
- `03_baselines.py`: ESM-2, rules and the trained part-2 model
- `04_analyze_stability.py`: registered and exploratory analyses of parts 1-2
- `05_retrieval_agent.py`: retrieval, tools and the agent
- `06_structure_recall.py`: part 3
- `07_build_lmfold_data.py`: part-4 data
- `08_train_lmfold.py`: LMFold training
- `09_predict_lmfold.py`: prediction and epoch selection
- `10_analyze_lmfold.py`: the registered tests
- `11_report.py`: figures, page and report

Layout: `src/foldrecall/` is the library (prompts, LLM client, statistics, LMFold, agent, MCP tools, service); `tests/` the unit tests; `results/` the tables behind every number; `paper/report/` the report; `site/` the project page; `demo/` the offline demos; `docs/` the reproduction notes.

## Engineering in the repo

- A LangGraph agent with tools served over MCP (protein-model likelihoods, ESMFold confidence) and Swiss-Prot retrieval. Limits on turns, tool calls, time and dollars are checked in code before each call.
- A small FastAPI service with a container image (`Dockerfile`, `compose.yaml`) and a replayed demo.
- CI on GitHub (`.github/workflows/ci.yml`): ruff lint, tests on Python 3.11, 3.12 and 3.14, and a container build.
- Not done: the OpenAI-compatible client has not been run against a live server, only against the documented wire format replayed in memory.

## Limits

- LMFold is far below ESMFold (0.599 against 0.847).
- One seed per arm. The intervals are over test units, not training runs, so the seed spread is unknown.
- The pretrained model's lead was still shrinking at epoch 6.
- Small data and compute budget: 39,763 training chains, 6 epochs, one recipe.
- The test split was scored once, as registered.

The report lists the rest.

## Cite and licence

Cite the report: Piochi, L. F., "What does the language model actually add? Controlled tests of recall versus reasoning when large language models meet protein questions", 2026, [doi:10.5281/zenodo.25055978](https://doi.org/10.5281/zenodo.25055978) (see `CITATION.cff`).

Code is under the MIT licence (`LICENSE`). The report and the project page are under CC BY 4.0 (`LICENSE-docs.md`). Third-party data and model weights keep their own licences: the tables here hold values derived from the mega-scale stability dataset of Tsuboyama et al. 2023, UniProtKB/Swiss-Prot and the AlphaFold Protein Structure Database, all three released under CC BY 4.0.
