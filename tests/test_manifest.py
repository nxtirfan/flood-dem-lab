from pathlib import Path

from flood_dem_lab.manifest import sha256_file, verify_manifest

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "v29"
MANIFEST = DATA_DIR / "MANIFEST_SHA256.csv"


def test_v29_manifest_integrity():
    checked, issues = verify_manifest(
        MANIFEST,
        DATA_DIR,
        include_prefixes=("CANON_PARAMS.json", "results/"),
    )
    assert checked == 13
    assert issues == [], f"Manifest mismatch: {issues}"


def test_manifest_detects_tampering(tmp_path: Path):
    target = tmp_path / "sample.csv"
    target.write_text("a,b\n1,2\n", encoding="utf-8")
    digest = sha256_file(target)

    manifest = tmp_path / "MANIFEST.csv"
    manifest.write_text(
        f"file,bytes,sha256\nsample.csv,{target.stat().st_size},{digest}\n",
        encoding="utf-8",
    )
    checked, issues = verify_manifest(manifest, tmp_path)
    assert checked == 1 and issues == []

    # Mutate content -> same length, different hash
    target.write_text("a,b\n1,3\n", encoding="utf-8")
    _, issues = verify_manifest(manifest, tmp_path)
    assert len(issues) == 1 and issues[0].reason == "sha256_mismatch"

    # Remove file -> missing
    target.unlink()
    _, issues = verify_manifest(manifest, tmp_path)
    assert len(issues) == 1 and issues[0].reason == "missing"
