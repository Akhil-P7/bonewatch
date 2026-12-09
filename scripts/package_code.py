"""Export committed source and the aggregate evidence the knee pipeline reads."""

import argparse
import os
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def package(output):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)

    head = git("rev-parse", "HEAD").decode().strip()
    files = git("ls-tree", "-r", "--name-only", "-z", head).decode().strip("\0").split("\0")
    allowed = {
        "audit/D-01/manifest.csv",
        "reports/fold_manifest.json",
        "reports/feature_summary.json",
        "reports/sanity_v0.md",
        "reports/prereg_knee_v1.md",
        "reports/experiment_log_rows.csv",
    }
    if not allowed.issubset(files) or "scripts/knee_v1/run_all.py" not in files:
        raise RuntimeError("Commit the pipeline and local sanity evidence before packaging.")
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"bonewatch-{head}.zip"
    tmp = target.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in files:
            if (
                (
                    name.startswith(("src/", "scripts/", "configs/", "colab/", "tests/"))
                    and Path(name).suffix in {".py", ".yaml", ".json", ".ipynb"}
                )
                or name in allowed
                or name in ["README.md", "pyproject.toml", "requirements.txt"]
            ):
                archive.writestr(name, git("show", head + ":" + name))
        archive.writestr("CODE_COMMIT.txt", head + "\n")
    os.replace(tmp, target)
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dist")
    package(parser.parse_args().output_dir)
