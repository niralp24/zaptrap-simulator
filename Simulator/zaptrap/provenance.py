"""Detect saved CSVs that no longer belong to the current model/configs."""

import hashlib
import json
from pathlib import Path


def source_digest(sim_dir: Path) -> str:
    # Presentation changes do not change the numerical CSV inputs.
    files = sorted(path for path in (sim_dir / "zaptrap").rglob("*.py")
                   if path.name != "plotting.py")
    files += sorted((sim_dir / "configs").glob("*.yaml"))
    files += [sim_dir / "examples" / "run_all_demos.py"]
    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path.relative_to(sim_dir)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def record_outputs(sim_dir: Path, out_dir: Path, files) -> None:
    path = out_dir / "provenance.json"
    records = json.loads(path.read_text()) if path.exists() else {}
    digest = source_digest(sim_dir)
    for file in files:
        file = Path(file)
        if file.suffix == ".csv":
            records[file.name] = {
                "source_sha256": digest,
                "csv_sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
            }
    path.write_text(json.dumps(records, indent=2) + "\n")


def verify_output(sim_dir: Path, csv_path: Path) -> None:
    manifest = csv_path.parent / "provenance.json"
    records = json.loads(manifest.read_text()) if manifest.exists() else {}
    record = records.get(csv_path.name, {})
    if (record.get("source_sha256") != source_digest(sim_dir)
            or record.get("csv_sha256") != hashlib.sha256(csv_path.read_bytes()).hexdigest()):
        raise ValueError(f"Stale or unverified data: {csv_path}. Regenerate with python -m examples.run_all_demos before plotting.")
