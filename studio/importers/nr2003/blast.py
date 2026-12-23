"""PKWARE DCL "implode" decompressor (the format Papyrus .dat archives use for NR2003 tracks).

A straight port of Mark Adler's blast.c (zlib contrib, public domain style licence). Header: byte 0 = literal mode
(0 binary / 1 coded ASCII), byte 1 = dictionary bits (4..6 -> 1 / 2 / 4 KB).
"""

# Huffman code lengths, run-length encoded as in blast.c: each byte = (repeat - 1) << 4 | length
_LITLEN = bytes([
    11, 124, 8, 7, 28, 7, 188, 13, 76, 4, 10, 8, 12, 10, 12, 10, 8, 23, 8,
    9, 7, 6, 7, 8, 7, 6, 55, 8, 23, 24, 12, 11, 7, 9, 11, 12, 6, 7, 22, 5,
    7, 24, 6, 11, 9, 6, 7, 22, 7, 11, 38, 7, 9, 8, 25, 11, 8, 11, 9, 12,
    8, 12, 5, 38, 5, 38, 5, 11, 7, 5, 6, 21, 6, 10, 53, 8, 7, 24, 10, 27,
    44, 253, 253, 253, 252, 252, 252, 13, 12, 45, 12, 45, 12, 61, 12, 45,
    44, 173])
_LENLEN = bytes([2, 35, 36, 53, 38, 23])
_DISTLEN = bytes([2, 20, 53, 230, 247, 151, 248])
_BASE = [3, 2, 4, 5, 6, 7, 8, 9, 10, 12, 16, 24, 40, 72, 136, 264]
_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8]
MAXBITS = 13


def _construct(rep):
    length = []
    for b in rep:
        n = (b >> 4) + 1
        ln = b & 15
        length.extend([ln] * n)
    count = [0] * (MAXBITS + 1)
    for ln in length:
        count[ln] += 1
    offs = [0] * (MAXBITS + 1)
    for ln in range(1, MAXBITS):
        offs[ln + 1] = offs[ln] + count[ln]
    symbol = [0] * len(length)
    for sym, ln in enumerate(length):
        if ln:
            symbol[offs[ln]] = sym
            offs[ln] += 1
    return count, symbol


_LITCODE = _construct(_LITLEN)
_LENCODE = _construct(_LENLEN)
_DISTCODE = _construct(_DISTLEN)


class _State:
    __slots__ = ("src", "pos", "bitbuf", "bitcnt")

    def __init__(self, src):
        self.src = src
        self.pos = 0
        self.bitbuf = 0
        self.bitcnt = 0

    def bits(self, need):
        val = self.bitbuf
        while self.bitcnt < need:
            if self.pos >= len(self.src):
                raise EOFError("blast: out of input")
            val |= self.src[self.pos] << self.bitcnt
            self.pos += 1
            self.bitcnt += 8
        self.bitbuf = val >> need
        self.bitcnt -= need
        return val & ((1 << need) - 1)

    def decode(self, h):
        count, symbol = h
        code = first = index = 0
        bitbuf = self.bitbuf
        left = self.bitcnt
        ln = 1
        while True:
            while left:
                code |= (bitbuf & 1) ^ 1      # codes are stored bit-inverted
                bitbuf >>= 1
                cnt = count[ln]
                if code < first + cnt:
                    self.bitbuf = bitbuf
                    self.bitcnt = (self.bitcnt - ln) & 7
                    return symbol[index + (code - first)]
                index += cnt
                first += cnt
                first <<= 1
                code <<= 1
                ln += 1
                left -= 1
            left = (MAXBITS + 1) - ln
            if left == 0:
                raise ValueError("blast: bad code")
            if self.pos >= len(self.src):
                raise EOFError("blast: out of input")
            bitbuf = self.src[self.pos]
            self.pos += 1
            if left > 8:
                left = 8


def blast(src: bytes, expected: int | None = None) -> bytes:
    s = _State(src)
    lit = s.bits(8)
    if lit > 1:
        raise ValueError("blast: bad literal mode")
    dictbits = s.bits(8)
    if dictbits < 4 or dictbits > 6:
        raise ValueError("blast: bad dictionary size")
    out = bytearray()
    while True:
        if s.bits(1):
            symbol = s.decode(_LENCODE)
            ln = _BASE[symbol] + s.bits(_EXTRA[symbol])
            if ln == 519:
                break                       # end code
            symbol = 2 if ln == 2 else dictbits
            dist = (s.decode(_DISTCODE) << symbol) + s.bits(symbol) + 1
            if dist > len(out):
                raise ValueError("blast: distance too far back")
            start = len(out) - dist
            if dist >= ln:
                out += out[start:start + ln]
            else:
                for i in range(ln):
                    out.append(out[start + i])
        else:
            out.append(s.decode(_LITCODE) if lit else s.bits(8))
        if expected is not None and len(out) >= expected:
            break
    return bytes(out)
