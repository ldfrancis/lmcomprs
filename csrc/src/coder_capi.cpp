// C API over K independent range coders (one per stream), for Python (ctypes) and the
// codec: each call codes one step for the first `n` streams, so a step costs one call
// instead of one per stream. Functions return 0 on success, or 1 + the index of the
// first stream with an invalid interval (nothing after it is coded).

#include <cstdint>
#include <cstring>
#include <new>
#include <vector>

#include "rangecoder.hpp"

#if defined(_WIN32)
#define LMC_API extern "C" __declspec(dllexport)
#else
#define LMC_API extern "C" __attribute__((visibility("default")))
#endif

namespace {

struct Encoders {
    std::vector<lmc::RangeEncoder> enc;
    std::vector<std::vector<uint8_t>> out;
};

struct Decoders {
    std::vector<std::vector<uint8_t>> data;   // owned copies of the streams
    std::vector<lmc::RangeDecoder> dec;
};

}  // namespace

LMC_API int lmc_coder_abi_version() { return 1; }

LMC_API void* lmc_enc_new(int64_t k) {
    if (k <= 0) return nullptr;
    auto* e = new (std::nothrow) Encoders();
    if (e) e->enc.resize(static_cast<size_t>(k));
    return e;
}

LMC_API int64_t lmc_enc_step(void* h, const int64_t* cum_lo, const int64_t* cum_hi, int64_t n, uint64_t total) {
    auto* e = static_cast<Encoders*>(h);
    if (n < 0 || static_cast<size_t>(n) > e->enc.size()) return 1;
    for (int64_t j = 0; j < n; ++j) {
        if (cum_lo[j] < 0 || cum_hi[j] < cum_lo[j]) return j + 1;
        if (!e->enc[j].encode(static_cast<uint64_t>(cum_lo[j]), static_cast<uint64_t>(cum_hi[j] - cum_lo[j]), total))
            return j + 1;
    }
    return 0;
}

// Flushes every stream; afterwards lmc_enc_size / lmc_enc_copy read the outputs.
LMC_API void lmc_enc_finish(void* h) {
    auto* e = static_cast<Encoders*>(h);
    e->out.clear();
    for (auto& enc : e->enc) e->out.push_back(enc.finish());
}

LMC_API int64_t lmc_enc_size(void* h, int64_t j) { return static_cast<int64_t>(static_cast<Encoders*>(h)->out[j].size()); }

LMC_API void lmc_enc_copy(void* h, int64_t j, uint8_t* dst) {
    const auto& v = static_cast<Encoders*>(h)->out[j];
    if (!v.empty()) std::memcpy(dst, v.data(), v.size());
}

LMC_API void lmc_enc_free(void* h) { delete static_cast<Encoders*>(h); }

LMC_API void* lmc_dec_new(int64_t k, const uint8_t* const* streams, const int64_t* sizes) {
    if (k <= 0) return nullptr;
    auto* d = new (std::nothrow) Decoders();
    if (!d) return nullptr;
    d->data.resize(static_cast<size_t>(k));
    d->dec.reserve(static_cast<size_t>(k));
    for (int64_t j = 0; j < k; ++j) {
        d->data[j].assign(streams[j], streams[j] + sizes[j]);
        d->dec.emplace_back(d->data[j].data(), d->data[j].size());
    }
    return d;
}

LMC_API int64_t lmc_dec_targets(void* h, int64_t n, uint64_t total, int64_t* targets) {
    auto* d = static_cast<Decoders*>(h);
    if (n < 0 || static_cast<size_t>(n) > d->dec.size()) return 1;
    for (int64_t j = 0; j < n; ++j) {
        uint64_t t;
        if (!d->dec[j].decode_target(total, &t)) return j + 1;
        targets[j] = static_cast<int64_t>(t);
    }
    return 0;
}

LMC_API int64_t lmc_dec_update(void* h, const int64_t* cum_lo, const int64_t* cum_hi, int64_t n) {
    auto* d = static_cast<Decoders*>(h);
    if (n < 0 || static_cast<size_t>(n) > d->dec.size()) return 1;
    for (int64_t j = 0; j < n; ++j) {
        if (cum_lo[j] < 0 || cum_hi[j] < cum_lo[j]) return j + 1;
        if (!d->dec[j].decode_update(static_cast<uint64_t>(cum_lo[j]), static_cast<uint64_t>(cum_hi[j] - cum_lo[j])))
            return j + 1;
    }
    return 0;
}

LMC_API void lmc_dec_free(void* h) { delete static_cast<Decoders*>(h); }
