// Unit tests for the C++ range coder: round trips over random frequency tables, rare
// symbols, invalid intervals, and garbage input that must decode without hanging.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "rangecoder.hpp"

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

std::vector<uint64_t> table(std::mt19937_64& rng, size_t v, int total_bits, double skew) {
    // Cumulative frequencies, every symbol >= 1, summing to 2^total_bits.
    const uint64_t total = uint64_t{1} << total_bits;
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::vector<double> w(v);
    double sum = 0;
    for (auto& x : w) sum += (x = std::pow(u(rng), skew));
    std::vector<uint64_t> f(v, 1);
    uint64_t used = v;
    for (size_t i = 0; i < v; ++i) {
        const uint64_t extra = static_cast<uint64_t>(w[i] / sum * static_cast<double>(total - v));
        f[i] += extra;
        used += extra;
    }
    f[0] += total - used;
    std::vector<uint64_t> cum(v + 1, 0);
    for (size_t i = 0; i < v; ++i) cum[i + 1] = cum[i] + f[i];
    return cum;
}

size_t find(const std::vector<uint64_t>& cum, uint64_t t) {
    size_t lo = 0, hi = cum.size() - 1;
    while (hi - lo > 1) {
        const size_t mid = (lo + hi) / 2;
        (cum[mid] <= t ? lo : hi) = mid;
    }
    return lo;
}

void roundtrip(int total_bits, size_t alphabet, double skew, uint64_t seed) {
    std::mt19937_64 rng(seed);
    const uint64_t total = uint64_t{1} << total_bits;
    if (alphabet >= total) alphabet = static_cast<size_t>(total - 1);   // every symbol needs freq >= 1
    const auto cum = table(rng, alphabet, total_bits, skew);
    std::vector<size_t> syms(2000);
    for (auto& s : syms) s = rng() % alphabet;
    lmc::RangeEncoder enc;
    for (size_t s : syms) check(enc.encode(cum[s], cum[s + 1] - cum[s], total), "encode valid");
    const auto out = enc.finish();
    lmc::RangeDecoder dec(out.data(), out.size());
    bool same = true;
    for (size_t s : syms) {
        uint64_t t = 0;
        check(dec.decode_target(total, &t), "decode_target valid");
        const size_t got = find(cum, t);
        same &= got == s;
        check(dec.decode_update(cum[got], cum[got + 1] - cum[got]), "decode_update valid");
    }
    check(same, "round trip");
}

}  // namespace

int main() {
    for (int bits : {9, 16, 24, 28, 32})
        for (size_t v : {size_t{2}, size_t{256}, size_t{1000}})
            for (double skew : {1.0, 8.0}) roundtrip(bits, v, skew, bits * 7919u + v + static_cast<uint64_t>(skew));

    // rare symbols: frequency 1 out of 2^28 next to a near-certain one
    {
        const uint64_t total = uint64_t{1} << 28;
        lmc::RangeEncoder enc;
        const uint64_t big = total - 3;
        const std::vector<std::pair<uint64_t, uint64_t>> iv = {{0, big}, {big, 1}, {big + 1, 1}, {big + 2, 1}};
        const std::vector<int> syms = {0, 0, 1, 3, 2, 0, 0, 3};
        for (int s : syms) enc.encode(iv[s].first, iv[s].second, total);
        const auto out = enc.finish();
        lmc::RangeDecoder dec(out.data(), out.size());
        bool same = true;
        for (int s : syms) {
            uint64_t t = 0;
            dec.decode_target(total, &t);
            int got = t < big ? 0 : static_cast<int>(t - big) + 1;
            same &= got == s;
            dec.decode_update(iv[got].first, iv[got].second);
        }
        check(same, "rare symbols");
    }

    // invalid intervals are rejected
    lmc::RangeEncoder e;
    check(!e.encode(0, 0, 16), "freq 0");
    check(!e.encode(10, 7, 16), "cum + freq > total");
    check(!e.encode(0, 1, 0), "total 0");
    check(!e.encode(0, 1, (uint64_t{1} << 33)), "total too large");
    uint64_t t = 0;
    std::vector<uint8_t> junk(50, 0xAB);
    lmc::RangeDecoder d(junk.data(), junk.size());
    check(!d.decode_target(0, &t), "decode total 0");
    check(!d.decode_update(0, 1), "update before target");
    check(d.decode_target(16, &t) && !d.decode_update(0, 0), "update freq 0");

    // garbage decodes to in-range targets, reading far past the end
    {
        std::mt19937_64 rng(5);
        std::vector<uint8_t> g(50);
        for (auto& b : g) b = static_cast<uint8_t>(rng());
        lmc::RangeDecoder dg(g.data(), g.size());
        bool in_range = true;
        for (int i = 0; i < 5000; ++i) {
            uint64_t x = 0;
            dg.decode_target(uint64_t{1} << 16, &x);
            in_range &= x < (uint64_t{1} << 16);
            dg.decode_update(x, 1);
        }
        check(in_range, "garbage stays in range");
    }

    if (failures) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("rangecoder tests passed\n");
    return 0;
}
