# One-time team setup (about 30 minutes)

1. **Create the repository** on GitHub (private for now). Push this folder as the first commit.
2. **Add collaborators:** the four of you, and Ms. Tyagi as a reviewer.
3. **Protect `main`:** Settings > Branches > add rule for `main`: require a pull request and one approval, require the CI check to pass.
4. **Labels:** create `F1-subject`, `F2-ai`, `F3-dataset`, `F4-paper`, `blocked`, `decision-needed`.
5. **Project board:** columns *Backlog / This week / In progress / In review / Done*. Add one card per row of the workbook's Weekly_Tracker for the current week.
6. **Every member:** clone, create the virtual environment, run `pytest -q`, install `pre-commit`.
7. **Shared storage for data:** a shared drive folder (not git) with the raw downloads, so nobody re-downloads; record each file's
   checksum in `data/interim/<ID>/inventory.csv` (the inventory script does this).
8. **Workbook:** upload `BoneWatch_Coordination_Workbook.xlsx` to the shared drive (Google Sheets or OneDrive) so all four can edit it.
