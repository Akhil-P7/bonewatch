from common import OUT


def run():
    text = """# AU-37 · Source and access

The authors identify the dataset as LUMOS. Cite Keyue Shi, Qianqian Shen, Zhaoming Ye, Liangjun Jiang, Jiajun
Bu and Haishuai Wang, ACM Multimedia 2025, pp. 13250–13257, [paper
DOI](https://doi.org/10.1145/3746027.3758282). Cite the [dataset DOI](https://doi.org/10.5281/zenodo.18173664)
alongside the paper.

The [Zenodo record](https://zenodo.org/api/records/18173664) gives publication_date 2025-10-27, parent
18173663 and zero-based version relation index 0 (first release, v1). An explicit metadata.version string is
NOT FOUND. Exact local download date: NOT FOUND. File creation timestamps do not establish download history.
The ten original MD5 values are verified in md5_results.csv.

The local data/raw/LUMOS/README.md specifies CC BY-NC 4.0 and asks users to cite the paper. For noncommercial
academic work the licence permits sharing and adaptation with attribution, licence link and indication of
changes. The README requires prior written permission for commercial use. See the [licence
deed](https://creativecommons.org/licenses/by-nc/4.0/).

The filename correction in the README is verified by archive_counts.csv: the original 741_670 archive covers
folders 741–770. The authors' [project page](https://keyueshi.github.io/LUMOS/) reports six months maximum
between modalities, a quality score of at least eight and absence of motion artifacts as inclusion criteria.
These are author statements; a per-record quality score and imaging-to-DXA interval are NOT FOUND in the
clinical sheet.
"""
    (OUT / "source.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    run()
