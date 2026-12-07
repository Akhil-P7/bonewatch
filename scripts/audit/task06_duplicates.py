"""Screen every pair; preserve the distinction between similarity and confirmed duplicates."""

import csv
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import imagehash
from PIL import Image, ImageDraw, ImageOps
from task04_class_counts import OUT, arguments, write_csv

THRESHOLD = 8


def read_csv(name):
    with (OUT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def hashes(raw, images, manifest):
    for row in images:
        path = row["relative_path"]
        row["sha256"] = manifest[path]["sha256"]
        with Image.open(raw / path) as src:
            gray = src.convert("L")
            row.update(width=src.width, height=src.height, mode=src.mode, file_format=src.format)
            flipped = ImageOps.mirror(gray)
            for name, method in (("phash", imagehash.phash), ("dhash", imagehash.dhash)):
                row[name] = str(method(gray, hash_size=8))
                row[name + "_flip"] = str(method(flipped, hash_size=8))
    write_csv("inventory.csv", tuple(images[0]), images)


def nearest(a, b):
    return min((x ^ y).bit_count() for x in a for y in b)


def plot_distances(hist):
    os.environ["MPLCONFIGDIR"] = str(OUT / ".mplcache")
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    bins = list(range(65))
    for metric, counts in hist.items():
        ax.plot(bins, [counts[i] for i in bins], label=metric)
    ax.set(
        xlabel="Minimum Hamming distance across orientations (bits)",
        ylabel="Image pairs",
        title="D-01 · All unordered image pairs",
    )
    ax.axvline(THRESHOLD, linestyle="--", color="grey", label="Review threshold (8)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "hamming_distances.png", dpi=140)
    plt.close(fig)
    write_csv(
        "hamming_distances.csv",
        ("distance", "phash_pairs", "dhash_pairs"),
        [dict(distance=i, phash_pairs=hist["phash"][i], dhash_pairs=hist["dhash"][i]) for i in bins],
    )


def contact_sheets(raw, top, prefix="pairs", heading="closest pairs"):
    for start in range(0, len(top), 10):
        sheet = Image.new("RGB", (960, 1220), "white")
        pen = ImageDraw.Draw(sheet)
        pen.text(
            (12, 8),
            f"D-01 | {heading} {start + 1}-{min(start + 10, len(top))} | p, d: minimum hash distances in bits",
            fill="black",
        )
        for index, pair in enumerate(top[start : start + 10]):
            x = (index % 2) * 480 + 8
            y = 32 + (index // 2) * 236
            for side, col in enumerate(("path_a", "path_b")):
                with Image.open(raw / pair[col]) as src:
                    thumb = ImageOps.contain(src.convert("L"), (222, 181))
                left = x + side * 230
                sheet.paste(thumb, (left + (222 - thumb.width) // 2, y))
                pen.text((left + 2, y + 183), "/".join(pair[col].split("/")[-2:]), fill="black")
            status = "byte-identical" if pair["exact"] else "candidate" if pair["candidate"] else "comparison only"
            cosine = f"{pair['cosine']:.4f}" if pair["cosine"] is not None else "n/a"
            pen.text(
                (x, y + 202),
                f"#{start + index + 1}  {status}   p={pair['phash_distance']}  "
                f"d={pair['dhash_distance']}   cos={cosine}   cross-label={pair['different_labels']}",
                fill="black",
            )
        sheet.save(OUT / f"{prefix}_{start + 1:02d}_{min(start + 10, len(top)):02d}.png")


def run(raw):
    images = read_csv("participant_map.csv")
    manifest = {r["relative_path"]: r for r in read_csv("manifest.csv")}
    hashes(raw, images, manifest)
    fingerprints = [
        {name: (int(row[name], 16), int(row[name + "_flip"], 16)) for name in ("phash", "dhash")} for row in images
    ]
    # Use the repository's union-find implementation for the candidate graph.
    from bonewatch.data.duplicates import _UF

    groups = _UF(len(images))
    runtime = OUT / ".runtime"
    scores = None
    resnet_status = "Skipped: pretrained weights unavailable locally."
    cache = runtime / "resnet_cosine.npy"
    if cache.is_file() and (OUT / "embedding_environment.json").is_file():
        import numpy as np

        prior = json.loads((OUT / "embedding_environment.json").read_text(encoding="utf-8"))
        candidate = np.load(cache, allow_pickle=False)
        if (
            prior.get("images") == len(images)
            and prior.get("weights_sha256") == "11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca"
            and candidate.shape == (len(images), len(images))
            and np.isfinite(candidate).all()
            and np.allclose(candidate, candidate.T, atol=1e-5)
            and np.allclose(np.diag(candidate), 1, atol=1e-4)
        ):
            scores = candidate
            resnet_status = "Completed on CPU in prior run; reused validated local cosine cache."
    if scores is None and (runtime / "resnet50-11ad3fa6.pth").is_file():
        try:
            subprocess.run(
                [sys.executable, "-B", str(Path(__file__).with_name("resnet_features.py")), str(raw), str(OUT)],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            import numpy as np

            scores = np.load(cache, allow_pickle=False)
            resnet_status = "Completed on CPU; see embedding_environment.json."
        except (subprocess.CalledProcessError, OSError) as exc:
            resnet_status = f"Skipped: local ResNet worker failed ({type(exc).__name__})."
    hist = {"phash": Counter(), "dhash": Counter()}
    pairs = []
    for i, j in combinations(range(len(images)), 2):
        a, b = images[i], images[j]
        p, d = (nearest(fingerprints[i][k], fingerprints[j][k]) for k in hist)
        hist["phash"][p] += 1
        hist["dhash"][d] += 1
        exact = a["sha256"] == b["sha256"]
        similarity = float(scores[i, j]) if scores is not None else None
        embedding_match = similarity is not None and similarity >= 0.95
        candidate = exact or min(p, d) <= THRESHOLD or embedding_match
        if candidate:
            groups.union(i, j)
        pairs.append(
            dict(
                path_a=a["relative_path"],
                path_b=b["relative_path"],
                label_a=a["folder_label"],
                label_b=b["folder_label"],
                id_a=a["participant_id"],
                id_b=b["participant_id"],
                exact=exact,
                phash_distance=p,
                dhash_distance=d,
                cosine=similarity,
                embedding_match=embedding_match,
                candidate=candidate,
                different_labels=a["folder_label"] != b["folder_label"],
                different_recorded_ids=a["participant_id"] != b["participant_id"],
            )
        )
    pairs.sort(
        key=lambda r: (
            not r["exact"],
            not r["candidate"],
            -(r["cosine"] or 0),
            min(r["phash_distance"], r["dhash_distance"]),
            max(r["phash_distance"], r["dhash_distance"]),
            r["path_a"],
            r["path_b"],
        )
    )
    candidates = [r for r in pairs if r["candidate"]]
    columns = tuple(pairs[0])
    write_csv("near_dup_pairs.csv", columns, candidates)
    write_csv("review_top50.csv", columns, pairs[:50])
    cross = [r for r in candidates if r["different_labels"]]
    write_csv("cross_label_pairs.csv", columns, cross)
    exact_cross = [r for r in cross if r["exact"]]
    write_csv("exact_cross_label_pairs.csv", columns, exact_cross)
    members = defaultdict(list)
    for i, row in enumerate(images):
        members[groups.find(i)].append(row)
    cluster_rows = [
        dict(
            cluster_id=f"C{n:03}",
            cluster_size=len(rows),
            relative_path=r["relative_path"],
            folder_label=r["folder_label"],
            participant_id=r["participant_id"],
        )
        for n, rows in enumerate(members.values(), 1)
        for r in rows
    ]
    write_csv("near_dup_clusters.csv", tuple(cluster_rows[0]), cluster_rows)
    sha_counts = Counter(r["sha256"] for r in images)
    write_csv(
        "exact_duplicates.csv",
        ("sha256", "relative_path"),
        [{"sha256": r["sha256"], "relative_path": r["relative_path"]} for r in images if sha_counts[r["sha256"]] > 1],
    )
    plot_distances(hist)
    contact_sheets(raw, pairs[:50])
    contact_sheets(raw, exact_cross, "exact_conflicts", "byte-identical pairs with different labels")
    mixed_hashes = {manifest[r["path_a"]]["sha256"] for r in exact_cross}
    summary = dict(
        images=len(images),
        all_unordered_pairs=len(pairs),
        threshold_bits=THRESHOLD,
        exact_groups=sum(n > 1 for n in sha_counts.values()),
        exact_pairs=sum(r["exact"] for r in pairs),
        unique_image_digests=len(sha_counts),
        images_in_exact_groups=sum(n for n in sha_counts.values() if n > 1),
        exact_cross_label_pairs=len(exact_cross),
        exact_cross_label_groups=len(mixed_hashes),
        dhash_only=sum(r["dhash_distance"] <= 8 < r["phash_distance"] for r in candidates),
        phash_only=sum(r["phash_distance"] <= 8 < r["dhash_distance"] for r in candidates),
        both_hashes=sum(max(r["phash_distance"], r["dhash_distance"]) <= 8 for r in candidates),
        embedding_matches=sum(r["embedding_match"] for r in candidates),
        additional_from_embeddings=sum(
            min(r["phash_distance"], r["dhash_distance"]) > 8 and r["embedding_match"] and not r["exact"]
            for r in candidates
        ),
        candidate_pairs=len(candidates),
        cross_label_pairs=len(cross),
        different_recorded_id_pairs=sum(r["different_recorded_ids"] for r in candidates),
        components_including_singletons=len(members),
        components_with_multiple_images=sum(len(rows) > 1 for rows in members.values()),
        largest_component=max(map(len, members.values())),
        ranked_pairs_shown=min(50, len(pairs)),
        rule="Exact SHA-256 or either 64-bit hash has minimum Hamming distance <=8 over four "
        "original/mirror combinations or ResNet cosine >=0.95 when available. Ranking: exact, candidate, "
        "descending cosine, lower minimum then maximum Hamming distance, paths.",
        interpretation="Proposed screening threshold, unvalidated on D-01. Components are transitive "
        "candidate groups; similarities can reflect anatomy or framing.",
        resnet50=resnet_status,
    )
    (OUT / "duplicate_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run(arguments().raw_dir)
