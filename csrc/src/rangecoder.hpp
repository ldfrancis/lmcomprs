// Integer range coder: a bit-exact port of lmc/coder.py (LZMA-style carry propagation,
// 56-bit range). The same inputs give the same bytes as the Python coder, so files
// written by either one decode with the other.
//
// Invariants: total <= 2^MAX_TOTAL_BITS and, after normalisation, range >= 2^48, so
// r = range / total >= 2^(48 - MAX_TOTAL_BITS) >= 1. low < 2^57 (bit 56 is the carry).

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace lmc {

constexpr int RANGE_BITS = 56;
constexpr uint64_t TOP = uint64_t{1} << (RANGE_BITS - 8);
constexpr uint64_t MASK = (uint64_t{1} << RANGE_BITS) - 1;
constexpr int MAX_TOTAL_BITS = 32;
constexpr uint64_t MAX_TOTAL = uint64_t{1} << MAX_TOTAL_BITS;

// Returns false (and changes nothing) for an invalid interval.
inline bool valid_interval(uint64_t cum, uint64_t freq, uint64_t total) {
    return freq > 0 && total <= MAX_TOTAL && cum <= total && freq <= total - cum;
}

class RangeEncoder {
public:
    bool encode(uint64_t cum, uint64_t freq, uint64_t total) {
        if (!valid_interval(cum, freq, total)) return false;
        const uint64_t r = range_ / total;
        low_ += r * cum;
        range_ = r * freq;
        while (range_ < TOP) {
            range_ <<= 8;
            shift_low();
        }
        return true;
    }

    // Flushes the state; the encoder must not be used afterwards.
    const std::vector<uint8_t>& finish() {
        for (int i = 0; i < RANGE_BITS / 8 + 1; ++i) shift_low();
        return out_;
    }

private:
    void shift_low() {
        if (low_ < (uint64_t{0xFF} << (RANGE_BITS - 8)) || low_ > MASK) {
            const uint64_t carry = low_ >> RANGE_BITS;
            uint64_t temp = cache_;
            do {
                out_.push_back(static_cast<uint8_t>((temp + carry) & 0xFF));
                temp = 0xFF;
            } while (--cache_size_ != 0);
            cache_ = (low_ >> (RANGE_BITS - 8)) & 0xFF;
        }
        ++cache_size_;
        low_ = (low_ & (TOP - 1)) << 8;
    }

    uint64_t low_ = 0;
    uint64_t range_ = MASK;
    uint64_t cache_ = 0;
    uint64_t cache_size_ = 1;
    std::vector<uint8_t> out_;
};

class RangeDecoder {
public:
    RangeDecoder(const uint8_t* data, size_t size) : data_(data), size_(size) {
        for (int i = 0; i < RANGE_BITS / 8 + 1; ++i) code_ = ((code_ << 8) | next_byte()) & MASK;
    }

    // A value in [0, total); the symbol is the one whose [cum, cum + freq) contains it.
    // Returns false for an invalid total.
    bool decode_target(uint64_t total, uint64_t* target) {
        if (total == 0 || total > MAX_TOTAL) return false;
        r_ = range_ / total;
        total_ = total;
        const uint64_t t = code_ / r_;
        *target = t < total - 1 ? t : total - 1;
        return true;
    }

    // Consumes the symbol found via decode_target (same total). Returns false for an
    // invalid interval, which would otherwise leave range at 0 and loop forever.
    bool decode_update(uint64_t cum, uint64_t freq) {
        if (r_ == 0 || !valid_interval(cum, freq, total_)) return false;
        code_ = (code_ - r_ * cum) & MASK;
        range_ = r_ * freq;
        while (range_ < TOP) {
            code_ = ((code_ << 8) | next_byte()) & MASK;
            range_ <<= 8;
        }
        return true;
    }

private:
    // Reading past the end yields zeros: corrupt input decodes to garbage (caught by the
    // checksum) instead of failing or hanging.
    uint64_t next_byte() { return pos_ < size_ ? data_[pos_++] : (++pos_, 0); }

    const uint8_t* data_;
    size_t size_;
    size_t pos_ = 0;
    uint64_t range_ = MASK;
    uint64_t code_ = 0;
    uint64_t r_ = 0;
    uint64_t total_ = 0;
};

}  // namespace lmc
