"""Prepare local build inputs from Git, without network access or overwriting experiments."""
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import build_iter17_kernel as control
from scripts.verify_archive import checksum


def restore_source():
    source = control.DEFAULT_SOURCE
    if source.exists():
        with TemporaryDirectory() as tmp:
            control.build(source, tmp)
        return
    archive = next((ROOT / "kernels").glob("*/kaggle_v162_kernel"))
    meta = json.loads((archive / "kernel-metadata.json").read_bytes())
    nb = json.loads((archive / meta["code_file"]).read_bytes())
    # Recover the 41 original code cells, excluding v162's own receipt.
    nb["cells"] = [c for c in nb["cells"] if c["cell_type"] == "code"][:-1]
    name = control.SOURCE.split("/")[-1] + ".ipynb"
    inputs = {key: meta[key] for key in control.SOURCES}
    recovered = dict(inputs, id=control.SOURCE, code_file=name)
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / name).write_bytes(json.dumps(nb, ensure_ascii=False).encode())
        (work / "kernel-metadata.json").write_text(json.dumps(recovered), encoding="utf8")
        # Check pinned code hashes, embedded payloads and mount identifiers.
        control.build(work, work / "check")
        source.mkdir(parents=True)
        for file in (name, "kernel-metadata.json"):
            shutil.copyfile(work / file, source / file)


def restore_rankers(destination):
    """Stage the three rankers without overwriting existing experiments."""
    archive = ROOT / "bundles/v165_v167_infer"
    expected = json.loads((ROOT / "docs/archive_checksums.json").read_bytes())
    pending = []
    for version in (165, 166, 167):
        target = destination / f"swarm_v{version}_bundle"
        files = [archive / "meta_ranker_infer_v2.py"]
        if version != 165:
            files.extend([archive / "class3_dual_contrast_net.pt", archive / "fp_bits_6930.npy"])
        files.extend(archive / f"v{version}" / name for name in
                     ("meta_arrays.npz", "meta_models.json.zlib", "dataset-metadata.json"))
        for src in files:
            dst = target / src.name
            digest = expected[src.relative_to(ROOT).as_posix()]
            if checksum(src) != digest:
                raise ValueError(f"Archive checksum mismatch for {src}")
            if dst.exists():
                if checksum(dst) != digest:
                    raise FileExistsError(
                        f"Different file at {dst}. Back up {target} and move it aside before retrying."
                    )
            else:
                pending.append((src, dst))
    for src, dst in pending:
        dst.parent.mkdir(parents=True, exist_ok=True)
        with src.open("rb") as original, dst.open("xb") as restored:
            shutil.copyfileobj(original, restored)


def main():
    restore_rankers(ROOT / "artifacts")
    restore_source()
    receipts = ROOT / "artifacts/validation"
    receipts.mkdir(parents=True, exist_ok=True)
    for receipt in (ROOT / "docs/validation").glob("*.json"):
        if not (receipts / receipt.name).exists():
            (receipts / receipt.name).write_bytes(receipt.read_bytes().replace(b"\r\n", b"\n"))
    for src, dest in [
        (ROOT / "bundles/choice79_v169", "choice79_v169"),
        (ROOT / "bundles/v164_ens52", "swarm_v164_bundle"),
        (next((ROOT / "kernels").glob("*/kaggle_v169_cpu_bounded_kernel")), "kaggle_v169_cpu_bounded_kernel"),
    ]:
        target = ROOT / "artifacts" / dest
        if not target.exists():
            shutil.copytree(src, target, ignore=shutil.ignore_patterns("__pycache__"))
    from scripts import build_v163_kernel, build_v164_kernel, build_v165_kernel
    from scripts import build_v165_strict_rescue_kernel as strict
    from scripts import build_cpu_ports_v164_v165_v168 as cpu

    for builder in (control, build_v163_kernel, build_v164_kernel, build_v165_kernel, strict):
        out = strict.OUTPUT if builder is strict else builder.DEFAULT_OUTPUT
        if not out.exists():
            builder.build()
        else:
            print("Keeping existing directory", out)
    meta = json.loads((cpu.CPU_REF_DIR / "kernel-metadata.json").read_bytes())
    _, patches = cpu.load_code_cells(cpu.CPU_REF_DIR / meta["code_file"])
    _, original = cpu.load_code_cells(cpu.REF_0532)
    for target in cpu.TARGETS:
        if not target["out_dir"].exists():
            cpu.build_one(target, patches, original)
    print("Offline preparation complete. Existing outputs were preserved.")


if __name__ == "__main__":
    main()
