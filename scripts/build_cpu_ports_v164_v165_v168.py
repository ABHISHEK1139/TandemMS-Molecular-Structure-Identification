"""Build CPU-bounded Kaggle ports of verified v164, v165, and v168_strict kernels.

Uses the verified CPU-bounded modifications from `artifacts/kaggle_v169_cpu_bounded_kernel`
(code cells 0, 5, 6, 8, 35) applied onto the 0.532-identical base cells of v164, v165, and
v168_strict, leaving cells 38, 39, and 40 untouched and setting enable_gpu=False.
"""
from __future__ import annotations

import ast
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_v165_kernel import compact_notebook  # noqa: E402

CPU_REF_DIR = ROOT / "artifacts/kaggle_v169_cpu_bounded_kernel"
REF_0532 = ROOT / "artifacts/ref_kernels/casmi_20261214/3/how-to-reach-silver-casmi26-0-532-reproduction.ipynb"
CPU_PATCH_CELLS = (0, 5, 6, 8, 35)

TARGETS = [
    {
        "name": "v168_strict_cpu",
        "src_dir": ROOT / "artifacts/kaggle_v168_strict_kernel",
        "out_dir": ROOT / "artifacts/kaggle_v168_strict_cpu_kernel",
        "id": "abhishek6545/casmi26-v168-sett79-strict-cpu",
        "title": "CASMI26 v168 SetT79 Strict CPU",
    },
    {
        "name": "v165_cpu",
        "src_dir": ROOT / "artifacts/kaggle_v165_kernel",
        "out_dir": ROOT / "artifacts/kaggle_v165_cpu_kernel",
        "id": "abhishek6545/casmi26-v165-sett79-d2e1-cpu",
        "title": "CASMI26 v165 SetT79 D2E1 CPU",
    },
    {
        "name": "v164_cpu",
        "src_dir": ROOT / "artifacts/kaggle_v164_kernel",
        "out_dir": ROOT / "artifacts/kaggle_v164_cpu_kernel",
        "id": "abhishek6545/casmi26-v164-iter17-swap-d2-ens52-cpu",
        "title": "CASMI26 v164 Iter17 Swap D2 Ens52 CPU",
    },
]


def load_code_cells(nb_path: Path) -> tuple[dict, list[dict]]:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    return nb, code_cells


def build_one(spec: dict, cpu_cells: list[dict], ref_cells: list[dict]) -> dict:
    src_dir: Path = spec["src_dir"]
    out_dir: Path = spec["out_dir"]
    meta = json.loads((src_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    nb, code_cells = load_code_cells(src_dir / meta["code_file"])
    assert len(code_cells) == 41, f"{spec['name']}: expected 41 code cells, got {len(code_cells)}"

    # Verify all non-(38, 39) cells match 0.532 upstream before patching
    for idx in range(41):
        if idx in (38, 39):
            continue
        cur = "".join(code_cells[idx]["source"]).strip()
        ref = "".join(ref_cells[idx]["source"]).strip()
        assert cur == ref, f"{spec['name']} cell {idx} diverges from 0.532 base"

    nb = copy.deepcopy(nb)
    nb_code_indices = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]
    for idx in CPU_PATCH_CELLS:
        cell_i = nb_code_indices[idx]
        nb["cells"][cell_i]["source"] = copy.deepcopy(cpu_cells[idx]["source"])

    # Update markdown header cleanly
    if nb["cells"] and nb["cells"][0]["cell_type"] == "markdown":
        hdr = "".join(nb["cells"][0]["source"]).strip()
        if "CPU bounded edition" not in hdr:
            hdr = f"# {spec['title']}\n\nCPU bounded port (identical Cells 38-40 & model assets).\n"
            nb["cells"][0]["source"] = [hdr]

    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            src_str = "".join(cell["source"])
            ast.parse(src_str)
            compile(src_str, f"{spec['name']}", "exec")
            cell["outputs"] = []
            cell["execution_count"] = None

    raw = compact_notebook(nb)
    assert len(raw) <= 1_048_576, f"{spec['name']} notebook {len(raw)} bytes exceeds 1 MiB limit"

    out_dir.mkdir(parents=True, exist_ok=True)
    code_file = f"{spec['id'].split('/')[1]}.ipynb"
    (out_dir / code_file).write_bytes(raw)

    out_meta = copy.deepcopy(meta)
    out_meta.update(
        id=spec["id"],
        title=spec["title"],
        code_file=code_file,
        enable_gpu=False,
        enable_tpu=False,
        enable_internet=False,
        is_private=True,
        keywords=[],
    )
    out_meta.pop("machine_shape", None)
    (out_dir / "kernel-metadata.json").write_text(json.dumps(out_meta, indent=2) + "\n", encoding="utf-8")

    return {
        "name": spec["name"],
        "id": spec["id"],
        "out_dir": str(out_dir),
        "bytes": len(raw),
        "datasets": len(out_meta["dataset_sources"]),
    }


def main() -> None:
    cpu_meta = json.loads((CPU_REF_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))
    _, cpu_cells = load_code_cells(CPU_REF_DIR / cpu_meta["code_file"])
    _, ref_cells = load_code_cells(REF_0532)
    results = [build_one(t, cpu_cells, ref_cells) for t in TARGETS]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
