# ANI coverage check

Run the coverage check on a manifest with tab-separated columns `accession`, `taxonomy` and `file`. Paths in `file` are relative to the manifest directory unless absolute. The included Salmonella manifest lists assembly filenames. Set `GENOME_DIR` to the directory containing those FASTAs.

```bash
GENOME_DIR=/path/to/fastas ./test_coverage_gate.sh test_input.tsv 95.0 4
```

The check builds a sketched Genopack archive, runs Geodesic and verifies that the output contains every input accession exactly once. It then uses skani to measure whether each non-representative meets the ANI threshold against at least one retained genome. The second and third arguments set the threshold and thread count. It reports when all genomes are representatives.

`GEODESIC` defaults to the checkout’s `build/geodesic`. Set `GENOPACK` or `SKANI` to override the executables found on PATH.
