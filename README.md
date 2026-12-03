# geodesic

Geodesic selects representative genomes from a Genopack archive by comparing sketches within taxonomic groups. It records each clustered genome and its representative.

[Algorithm](https://genomewalker.github.io/geodesic/) · [Wiki](https://github.com/genomewalker/geodesic/wiki)

## Build

Build with CMake 3.20+, a C++20 compiler and AVX2 support. Install the development headers and libraries for OpenSSL (libcrypto), zlib, zstd, libdeflate and xxHash. CMake fetches the remaining dependencies.

Build [Genopack](https://github.com/genomewalker/genopack) first. CI tests against commit `c960bd9182da327d117fe507ff04a65e318c6128`. Place its checkout beside Geodesic and build its CLI and static library in `../genopack/build`. For another layout, pass `-DGENOPACK_INCLUDE_DIR=/path/to/genopack/include` and `-DGENOPACK_LIBRARY=/path/to/libgenopack_lib.a` to CMake.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

## Usage

```bash
geodesic derep -g accessions.txt --pack mydb.gpk -p run1 --threads 16
geodesic ani   --ql queries.txt  --pack mydb.gpk -t 16 -o ani.tsv
geodesic update -g new.txt --lock run1.lock --pack mydb.gpk --threads 16
```

`--ani-threshold` (default 95.0), `--seed` (default 42), `--threads`, `--tmp-dir`, `--checkm2`, `--gunc-scores`.

`-g`: one accession per line, `#` comments ignored. `--pack`: `.gpk` file or directory of `part_*.gpk` parts.

### Exact source identities

With native canonical mappings (SCAL), `derep` and `scatter` resolve requested aliases before grouping genomes by taxonomy. Supply the complete pack directory when a canonical accession is stored in a different part. The target must point to itself and carry the same stored sequence digest. Packs without SCAL use accession-level grouping.

When an input contains aliases, `derep` writes `<prefix>_source_aliases.tsv` and `scatter` writes `source_aliases.tsv` in the scatter directory. Each row gives the source and canonical accessions. Join the canonical accession to the dereplication or exclusion output to recover the outcome for a source record. A canonical genome contributes once to counts and selection.

### Checked singleton cohorts

For a cohort explicitly designated for individual processing, use `--unnamed-species singleton` and set `GEODESIC_CHECKED_SINGLETON_SOURCES` to a headerless, tab-separated file containing each requested canonical accession and its exact native lineage. Geodesic checks complete coverage and rejects mismatched lineages. This mode emits accession-specific grouping keys in the output taxonomy column. Retain the input table for the source lineages.

### Output

| File | Contents |
|------|----------|
| `<prefix>_derep_genomes.tsv` | accession, taxonomy, representative, cluster_rep, nn_dist, sketch_fill; with `--pack`, also quality_tier, contam_D, is_singleton (self-describing output) |
| `<prefix>_results.tsv` | per-taxon: method, n_genomes, n_genomes_derep, communities, weight |
| `<prefix>_stats.tsv` | per-taxon: preflight/quality counts, θ used |
| `<prefix>_diversity_stats.tsv` | per-taxon: diversity ANI range, n_pairs, outliers excluded/retained |
| `<prefix>_outliers.tsv` | flagged candidates: category, nn_outlier, isolation_score, kmer_div_zscore, flag_reason, excluded |
| `<prefix>_failed.tsv` | accession, taxonomy, file, reason (resolve/embed failures; sketch-less-but-resolvable genomes are kept as self-reps) |

Genomes without a species name (bare `s__` or `s__<accession>`) are clustered into species by ANI with the GTDB rule (`--unnamed-species cluster`, default); see [docs/unnamed-species.md](docs/unnamed-species.md).

`--emit-gpd <path>` writes the derep archive (`.gpd`) with per-genome cluster and embedding data (see [Derep-Output](wiki/Derep-Output.md)). `--grd-output`, `--geodf-output`, `--lock-output` are needed for distributed/incremental runs.

## Distributed

```bash
geodesic scatter -g genomes.txt --pack mydb.gpk -n 4 -o dist/ --threads 16
parallel -j4 < dist/run.sh
geodesic gather -d dist/ -o dist/merged.grd -p merged
```

For taxa spanning multiple parts, set `GEODESIC_CROSS_PRELOAD=1` to preload their sketches in bounded waves. Individual taxa larger than the wave budget use the archive reader directly.

## Algorithm

1. Two OPH signatures per genome (k=21, m=10,000 by default).
2. Nyström extension onto the unit sphere; symmetric Laplacian + Tikhonov regularisation.
3. HNSW index on the sphere.
4. Isolation scores from k_iso = max(10, min(20, ⌊log₂n⌋)) neighbours; θ = min(θ_ANI, max(θ_MST, θ_ANI/4)), where θ_MST is the MST max edge with outlier bridges excluded and capped at the closest cross-cluster pair; outliers by MAD Z-score.
5. Greedy farthest-point selection using exact sketch Jaccard when sketches are available; fitness = d·√(L/L_m)·(0.5+0.5·q̂), q̂ = clamp(quality/100, 0, 1).
6. Union-Find coalescence within d_min; borderline non-reps rechecked by OPH Jaccard.
7. A final representative pass removes near-identical pairs using a sketch Jaccard cutoff derived from 99.9% identity and 95% shared sequence. Member edges are redirected to the retained representative.

ANI = (2J/(1+J))^(1/k) × 100.

## GTDB R232 release 1.1

The [database build notes](release-tools/r232-1.1/) identify the clustering source and the importer used to write the final GPD.

## License

MIT
