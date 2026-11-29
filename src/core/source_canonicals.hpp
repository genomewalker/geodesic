#pragma once
#include <filesystem>
#include <string>
#include <vector>

namespace derep {
class MultiPackReader;

// Cluster each canonical genome once. The sidecar joins original input IDs to all
// canonical outputs, including exclusions. Single-archive jobs may need the pack
// directory when a requested alias resolves across archives.
void resolve_source_canonicals(std::vector<std::string>& accessions,
                               const std::filesystem::path& pack,
                               const MultiPackReader* multiple,
                               const std::filesystem::path& sidecar);
}
