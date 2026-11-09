"""Integer range coder (LZMA-style carry propagation, 56-bit range).

Alphabet-independent: callers pass (cum, freq, total) for each symbol, so the
same coder works for 256 bytes or ~152k LM tokens. All state is masked to fixed
widths so the C++ port (uint64_t) can be bit-exact.

Invariants: total <= 2^MAX_TOTAL_BITS and, after normalisation,
range >= 2^48, so r = range // total >= 2^(48 - MAX_TOTAL_BITS) >= 1.
"""

RANGE_BITS = 56
TOP = 1 << (RANGE_BITS - 8)          # renormalise when range drops below this
MASK = (1 << RANGE_BITS) - 1
MAX_TOTAL_BITS = 32


class RangeEncoder:
    def __init__(self) -> None:
        self.low = 0                 # < 2^(RANGE_BITS + 1); bit RANGE_BITS is the carry
        self.range = MASK
        self.cache = 0
        self.cache_size = 1
        self.out = bytearray()

    def encode(self, cum: int, freq: int, total: int) -> None:
        if not (0 < freq and cum + freq <= total <= 1 << MAX_TOTAL_BITS):
            raise ValueError(f"bad symbol interval cum={cum} freq={freq} total={total}")
        r = self.range // total
        self.low += r * cum
        self.range = r * freq
        while self.range < TOP:
            self.range <<= 8
            self._shift_low()

    def _shift_low(self) -> None:
        if self.low < (0xFF << (RANGE_BITS - 8)) or self.low > MASK:
            carry = self.low >> RANGE_BITS
            temp = self.cache
            while True:
                self.out.append((temp + carry) & 0xFF)
                temp = 0xFF
                self.cache_size -= 1
                if self.cache_size == 0:
                    break
            self.cache = (self.low >> (RANGE_BITS - 8)) & 0xFF
        self.cache_size += 1
        self.low = (self.low & (TOP - 1)) << 8

    def finish(self) -> bytes:
        for _ in range(RANGE_BITS // 8 + 1):
            self._shift_low()
        return bytes(self.out)


class RangeDecoder:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0
        self.range = MASK
        self.code = 0
        for _ in range(RANGE_BITS // 8 + 1):
            self.code = ((self.code << 8) | self._next_byte()) & MASK

    def _next_byte(self) -> int:
        # Reading past the end yields zeros: corrupt input decodes to garbage
        # (caught by the checksum) instead of raising or hanging.
        if self.pos < len(self.data):
            b = self.data[self.pos]
            self.pos += 1
            return b
        self.pos += 1
        return 0

    def decode_target(self, total: int) -> int:
        """Return a value in [0, total); the symbol is the one whose [cum, cum+freq) contains it."""
        if not (0 < total <= 1 << MAX_TOTAL_BITS):
            raise ValueError(f"bad total {total}")
        self._r = self.range // total
        return min(self.code // self._r, total - 1)

    def decode_update(self, cum: int, freq: int, total: int) -> None:
        """Consume the symbol found via decode_target (same total)."""
        r = self._r
        self.code = (self.code - r * cum) & MASK
        self.range = r * freq
        while self.range < TOP:
            self.code = ((self.code << 8) | self._next_byte()) & MASK
            self.range <<= 8
