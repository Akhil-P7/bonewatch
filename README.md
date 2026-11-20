# BoneWatch

Agentic multimodal pipeline for opportunistic bone-mineral-density (BMD) risk screening.
B.Tech major project MP2026CSE196, Graphic Era Deemed to be University. **Research prototype: no clinical
validity, no claim of diagnostic equivalence to DXA.**

The idea: an image model flags possible low bone density from a routine X-ray; a Reasoning Agent then checks the
patient's (synthetic) record against clinical guidelines for confounders (chemotherapy, steroids, bone drugs,
prior fragility fracture) and confirms or suppresses the alert; an Action Agent writes a tiered, explained alert.

## Where things are

| Path | What | Owner field |
|---|---|---|
| `src/bonewatch/data/` | Dataset audit, duplicate clustering, leakage-safe splits, download helpers | F3 Dataset |
| `src/bonewatch/vision/`, `ehr/`, `rag/`, `agents/`, `eval/` | Perception, synthetic EHR, retrieval, agents, metrics | F2 AI |
| `configs/` | Dataset registry mirror, later: experiment configs | F2 / F3 |
| `data/` | `raw/` `interim/` `processed/` are **git-ignored**; `splits/` and `cards/` are tracked | F3 |
| `docs/` | `DATA_ACCESS.md` (how to get each dataset), dataset card template, team setup | F3 / F4 |
| `notebooks/` | `01_dataset_audit.ipynb` (guided audit) | F3 |
| `tests/` | Split-leakage and duplicate tests (run in CI) | all |
| `experiments/` | One folder per experiment ID (config + notes; results go in the workbook) | F2 |

The coordination workbook (`BoneWatch_Coordination_Workbook.xlsx`) is the source of truth for datasets, experiments,
scores and claims. IDs used everywhere: `D-01` dataset, `E-001` experiment, `M-01` metric, `C-01` claim, `L-001` paper.

## First day

```bash
git clone <your repo url> && cd bonewatch
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
pre-commit install
pytest -q                                              # should print: 6 passed
```

## Dataset workflow (F3)

```bash
python -m bonewatch.data.download D-05           # OSSEUS CSV: automatic, md5-checked
python -m bonewatch.data.download D-01           # prints manual steps for the others (see docs/DATA_ACCESS.md)
python -m bonewatch.data.profile_table data/raw/D-05/osseus_dataset.csv     # audit check 8
make audit D=D-01                                # inventory + near-duplicate clustering
jupyter notebook notebooks/01_dataset_audit.ipynb   # guided, visual version of the same audit
python -m bonewatch.data.splits D-01 --tag v0    # leakage-safe splits, locked test set
```

Then record every result in the workbook (Dataset_Audit, Dataset_Registry) and commit the files in
`data/splits/` and a filled-in card in `data/cards/`.

## Ground rules

1. **Never commit data** (licences and size). The pre-commit hook blocks files over 500 KB.
2. **Split by cluster or patient, never by image.** The test set in `data/splits/*.json` is locked.
3. Changes to labels, splits, thresholds or metrics need a Decision_Log row first.
4. Every experiment: a config file, fixed seeds, an `E-` number, a workbook row.
5. See `CONTRIBUTING.md` for branches and pull requests.

## Status

- [x] Repo skeleton, tooling, tests, CI
- [ ] D-01, D-02, D-03, D-04, D-05 downloaded and audited (workbook: Dataset_Audit)
- [ ] Frozen splits v0 committed (target: 10 Jan 2027)
