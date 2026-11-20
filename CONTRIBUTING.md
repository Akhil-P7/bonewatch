# Contributing

## Branches and pull requests
- `main` is protected: nobody pushes directly. Work on branches named `<field>/<short-topic>`, e.g. `f3/audit-d01`, `f2/resnet-baseline`.
- Open a pull request for every change. **One reviewer from a neighbouring field** must approve (F1<->F4, F2<->F3).
- Keep pull requests small (under about 300 changed lines). Fill in the PR template checklist.

## Commits
- Imperative, short, with the ID when there is one: `Add near-duplicate clustering (D-02 audit)`, `Log E-004 ResNet-50 baseline`.

## Data
- Raw and interim data never enter git. Splits (`data/splits/*.csv|json`) and dataset cards (`data/cards/*.md`) do.
- Do not edit a committed split. Make a new tag (`v1`) and log why in Decision_Log.

## Experiments
- Config file in `experiments/E-xxx/`, seeds fixed and listed, result copied into the workbook Experiment_Log.
- Touch the locked test set only at milestones, and log it ("Locked test touched? = Yes").

## Code and notebooks
- `ruff check src tests` and `pytest` must pass (CI runs both).
- Notebooks are for exploration. Anything reused moves into `src/bonewatch/`. Clear notebook outputs before committing.

## Licence
Choose a code licence with your supervisor before making the repo public. The datasets keep their own licences
(see `configs/datasets.yaml`); attribute them in every paper.
