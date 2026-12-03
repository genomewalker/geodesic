# GTDB R232 release 1.1 dereplication

The archived combined Geodesic source tree matches commit 7f4ea5a, which includes the multi-k preload, singleton lineage
checks and automatic canonical lookup. The combined executable used by the
production cohorts has SHA-256
`2246f2fa6458eaecf0e725b6acef435f5fc938650f85e9430d231f5650bfe47e`.
The small part 11 pilot was validated separately.

The final GPD was written from the completed assignments with a separate
importer. From a disposable checkout, apply
`git apply release-tools/r232-1.1/writer.patch`. Compile `import.cpp` and
`src/derep/derep_archive.cpp` with C++20, the Geodesic derep and Genopack
include directories, and the Genopack static library and its dependencies.
Run the importer with the source pack directory, uncompressed assignment TSV
and output GPD path. It reads back the archive to verify membership and
representative counts.

The production archive covers 9,554,740 accessions and 1,278,669 representatives.
Its SHA-256 is `e8cf899f7558cbf20154b5fe4de0e55439ab19aa11ab5b12ca2575dfd424897f`.
