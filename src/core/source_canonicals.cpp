#include "source_canonicals.hpp"
#include "multi_pack_reader.hpp"
#include <genopack/source_signature.hpp>
#include <spdlog/spdlog.h>
#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <unistd.h>

namespace derep {
void resolve_source_canonicals(std::vector<std::string>& accessions,
                               const std::filesystem::path& pack,
                               const MultiPackReader* multiple,
                               const std::filesystem::path& sidecar) {
    std::unordered_set<std::string_view> requested(accessions.begin(), accessions.end());
    std::unordered_map<std::string_view, std::string> aliases;
    std::unordered_map<std::string, std::string> expected;
    const size_t count = multiple ? multiple->n_archives() : 1;

    auto visit = [&](size_t i, const auto& callback) {
        const auto& path = multiple ? multiple->archive_path(i) : pack;
        return genopack::visit_source_canonicals(path, [&](auto source, auto target, auto digest) {
            if (!multiple || multiple->archive_idx_for_accession(source) == i)
                callback(source, target, digest);
        });
    };

    for (size_t i = 0; i < count; ++i) {
        visit(i, [&](std::string_view source, std::string_view target, std::string_view digest) {
            if (source == target) return;
            auto input = requested.find(source);
            if (input == requested.end()) return;
            aliases.emplace(*input, target);
            auto [entry, added] = expected.try_emplace(std::string(target), digest);
            if (!added && entry->second != digest)
                throw std::runtime_error("Conflicting sequence hashes for canonical " + std::string(target));
        });
    }
    if (aliases.empty()) {
        // Reusing an output directory must not expose aliases from a previous run.
        std::filesystem::remove(sidecar);
        return;
    }
    // A foreign target must exist in the visible archive set, point to itself,
    // and have exactly the same native fingerprint as the requested alias.
    for (size_t i = 0; i < count && !expected.empty(); ++i) {
        visit(i, [&](std::string_view source, std::string_view target, std::string_view digest) {
            auto it = expected.find(std::string(source));
            if (it == expected.end()) return;
            if (source != target || digest != it->second)
                throw std::runtime_error("Invalid native canonical target: " + std::string(source));
            expected.erase(it);
        });
    }
    if (!expected.empty())
        throw std::runtime_error("Missing validated canonical " + expected.begin()->first +
                                 ". Supply the complete identity-bearing pack directory to --pack.");

    std::vector<std::string> selected;
    std::unordered_set<std::string_view> seen;
    for (const auto& source : accessions) {
        if (!aliases.count(source) && seen.insert(source).second) selected.push_back(source);
    }
    std::vector<std::pair<std::string_view, std::string_view>> rows(aliases.begin(), aliases.end());
    std::sort(rows.begin(), rows.end());
    auto temp = sidecar;
    temp += ".tmp." + std::to_string(getpid());
    try {
        std::ofstream out;
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.open(temp);
        out << "source_accession\tcanonical_accession\n";
        for (const auto& [source, target] : rows) {
            out << source << '\t' << target << '\n';
            if (seen.insert(target).second) selected.emplace_back(target);
        }
        out.close();
        std::filesystem::rename(temp, sidecar);
    } catch (...) {
        std::filesystem::remove(temp);
        throw;
    }
    spdlog::info("Resolved {} exact source aliases; clustering {} accessions", aliases.size(), selected.size());
    accessions.swap(selected);
}
}
