#include <array>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <cstring>

#ifdef _WIN32
#define MINERAL_EXPORT __declspec(dllexport)
#else
#define MINERAL_EXPORT
#endif

namespace {
constexpr int candidates = 4;

int suffix_distance(const uint8_t* a, const uint8_t* b, int n) {
    int distance = 0;
    while (n >= 8) {
        uint64_t left, right;
        std::memcpy(&left, a, 8);
        std::memcpy(&right, b, 8);
        distance += std::bitset<64>(left ^ right).count();
        a += 8;
        b += 8;
        n -= 8;
    }
    for (int j = 0; j < n; ++j) {
        distance += std::bitset<8>(a[j] ^ b[j]).count();
    }
    return distance;
}

unsigned coordinate(const uint8_t* row, int offset) {
    return row[offset] | (unsigned(row[offset + 1]) << 8);
}

uint16_t geographic_cell(const uint8_t* row) {
    unsigned panel = row[4];
    unsigned longitude = (panel % 20) * 18 + (coordinate(row, 0) * 18 >> 16);
    unsigned latitude = (panel / 20) * 10 + (coordinate(row, 2) * 10 >> 16);
    return latitude * 360 + longitude;
}

struct Match {
    int32_t row = -1;
    uint16_t distance = 65535;
    uint16_t cell = 65535;
};

void offer(std::array<Match, candidates>& best, Match candidate) {
    int slot = candidates - 1;
    for (int i = 0; i < candidates; ++i) {
        if (best[i].cell == candidate.cell) {
            if (best[i].distance <= candidate.distance) {
                return;
            }
            slot = i;
            break;
        }
    }
    while (slot > 0 && candidate.distance < best[slot - 1].distance) {
        best[slot] = best[slot - 1];
        --slot;
    }
    best[slot] = candidate;
}
}

static uint64_t match_cells(const uint8_t* queries, int query_count, int bytes,
                                     const uint8_t* rows, const uint32_t* offsets, uint64_t active,
                                     int cutoff, int32_t* best_rows, uint16_t* distances, uint16_t* cells) {
    const int stride = bytes + 3;
    uint64_t comparisons = 0;
    for (int q = 0; q < query_count; ++q) {
        const uint8_t* descriptor = queries + q * bytes;
        std::array<Match, candidates> best{};
        unsigned key = descriptor[0] | (unsigned(descriptor[1]) << 8);
        auto probe = [&](unsigned bucket, int prefix_distance) {
            for (uint32_t i = offsets[bucket]; i < offsets[bucket + 1]; ++i) {
                const uint8_t* row = rows + size_t(i) * stride;
                unsigned panel = row[4];
                if (panel >= 40 || !(active & (uint64_t(1) << panel))) {
                    continue;
                }
                ++comparisons;
                int distance = suffix_distance(descriptor + 2, row + 5, bytes - 2) + prefix_distance;
                if (distance <= cutoff && distance < best.back().distance) {
                    offer(best, {int32_t(i), uint16_t(distance), geographic_cell(row)});
                }
            }
        };
        probe(key, 0);
        for (int i = 0; i < 16; ++i) {
            probe(key ^ (1u << i), 1);
            for (int j = i + 1; j < 16; ++j) {
                probe(key ^ (1u << i) ^ (1u << j), 2);
            }
        }
        for (int i = 0; i < candidates; ++i) {
            size_t k = size_t(q) * candidates + i;
            best_rows[k] = best[i].row;
            distances[k] = best[i].distance;
            cells[k] = best[i].cell;
        }
    }
    return comparisons;
}

extern "C" MINERAL_EXPORT void mineral_match_cells(const uint8_t* queries, int query_count, int bytes,
                                     const uint8_t* rows, const uint32_t* offsets, uint64_t active,
                                     int cutoff, int32_t* best_rows, uint16_t* distances, uint16_t* cells) {
    match_cells(queries, query_count, bytes, rows, offsets, active, cutoff, best_rows, distances, cells);
}

extern "C" MINERAL_EXPORT uint64_t mineral_match_cells_counted(const uint8_t* queries, int query_count, int bytes,
                                                const uint8_t* rows, const uint32_t* offsets, uint64_t active,
                                                int cutoff, int32_t* best_rows, uint16_t* distances, uint16_t* cells) {
    return match_cells(queries, query_count, bytes, rows, offsets, active, cutoff, best_rows, distances, cells);
}
