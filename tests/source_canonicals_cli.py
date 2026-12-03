"""Usage: python source_canonicals_cli.py GEODESIC GENOPACK"""
import csv
import hashlib
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

geodesic, genopack = map(lambda p: str(Path(p).resolve()), sys.argv[1:])
with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    packs = root / "packs"
    packs.mkdir()

    def run(*args, ok=True, env=None):
        p = subprocess.run(args, capture_output=True, text=True, timeout=120, env=env)
        assert (p.returncode == 0) == ok, (args, p.stdout[-1200:], p.stderr[-1200:])
        return p.stdout + p.stderr

    def build(part, records):
        manifest = root / f"input{part}.tsv"
        rows = ["accession\ttaxonomy\tfile_path"]
        for acc, sequence in records:
            fasta = root / f"{acc}.fa"
            fasta.write_text(f">{acc}\n{sequence}\n")
            rows.append(f"{acc}\td__Bacteria;p__P;c__C;o__O;f__F;g__G;s__species_{acc}\t{fasta}")
        manifest.write_text("\n".join(rows) + "\n")
        pack = packs / f"part_{part}.gpk"
        run(genopack, "build", "-i", manifest, "-o", pack, "-t", "2", "--no-pcore", "--no-gstx")
        return pack

    def attach(part, pack, targets):
        ids = root / f"sig{part}.tsv"
        run(genopack, "source-signatures", pack, "-o", ids)
        with ids.open() as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        mapping = root / f"map{part}.tsv"
        with mapping.open("w") as stream:
            stream.write("accession\tsource_part\tcanonical_accession\tcanonical_part\tsequence_sha256\n")
            for row in rows:
                a = row["accession"]
                target, dest = targets.get(a, (a, part))
                stream.write(f"{a}\t{part}\t{target}\t{dest}\t{row['contig_multiset_sha256']}\n")
        with pack.open("rb") as f:
            f.seek(-128, 2)
            locator = f.read()
            offset, size = struct.unpack_from("<QQ", locator, 8)
            f.seek(offset)
            digest = hashlib.sha256(f.read(size) + locator).hexdigest()
        run(genopack, "add-source-signatures", pack, "--input", ids, "--canonical-map", mapping,
            "--part", str(part), "--expect-directory-sha256", digest)

    def derep(pack, accessions, label, ok=True, env=None):
        ids = root / (label + ".acc")
        ids.write_text("\n".join(accessions) + "\n")
        out = root / label
        log = run(geodesic, "derep", "-g", ids, "--pack", pack, "--unnamed-species", "singleton",
                  "-o", out, "-p", "test", "--threads", "2", ok=ok, env=env)
        if not ok:
            return log
        results = out / "test"
        with (results / "test_derep_genomes.tsv").open() as f:
            selected = [r["accession"] for r in csv.DictReader(f, delimiter="\t")]
        aliasfile = results / "test_source_aliases.tsv"
        return sorted(selected), aliasfile.read_text().splitlines()[1:] if aliasfile.exists() else []

    seq = "GATCTGCA" * 3000
    left = build(0, [("Alias", seq), ("LocalAlias", seq), ("Ref", seq)])
    right = build(1, [("Foreign", seq)])
    legacy = root / "legacy.gpk"
    shutil.copyfile(left, legacy)
    assert derep(legacy, ["Alias", "Ref"], "legacy") == (["Alias", "Ref"], [])
    attach(0, left, {"Alias": ("Ref", 0), "LocalAlias": ("Ref", 0)})
    attach(1, right, {"Foreign": ("Ref", 0)})
    assert derep(left, ["Alias", "Ref", "LocalAlias"], "local") == (
        ["Ref"], ["Alias\tRef", "LocalAlias\tRef"])
    assert derep(packs, ["Foreign", "Alias"], "foreign") == (["Ref"], ["Alias\tRef", "Foreign\tRef"])
    assert derep(left, ["Ref"], "canonical") == (["Ref"], [])
    assert "Missing validated canonical Ref" in derep(right, ["Foreign"], "missing", ok=False)
    # Reusing an output prefix for a canonical-only run clears a previous alias file.
    assert derep(left, ["Ref"], "local") == (["Ref"], [])
    sources = root / "checked.tsv"
    source_env = dict(os.environ, GEODESIC_CHECKED_SINGLETON_SOURCES=str(sources))
    with (root / "canonical/test/test_derep_genomes.tsv").open() as stream:
        native = next(csv.DictReader(stream, delimiter="\t"))["taxonomy"]
    sources.write_text(f"Ref\t{native}\n")
    assert derep(left, ["Ref"], "checked", env=source_env) == (["Ref"], [])
    sources.write_text("Ref\td__wrong\n")
    assert "native taxonomy mismatch" in derep(left, ["Ref"], "wrong", ok=False, env=source_env)
    scatter_input = root / "scatter.acc"
    scatter_input.write_text("Alias\nForeign\nRef\n")
    scatter = root / "scatter"
    run(geodesic, "scatter", "-g", scatter_input, "--pack", packs, "-n", "2", "-o", scatter)
    assert [a for f in scatter.glob("part_*.txt") for a in f.read_text().splitlines()] == ["Ref"]
    assert (scatter / "source_aliases.tsv").read_text().splitlines()[1:] == ["Alias\tRef", "Foreign\tRef"]
print("Geodesic native source canonical CLI checks passed")
