// JBIG2Decode: ITU-T T.88 | ISO/IEC 14492 (the 2000 edition and its amendments), written from the standard.
// Clause numbers below refer to T.88. MMR coded bitmaps go through the CCITT G4 decoder (ccitt.cpp): T.6 coding.
#include "jbig2.hpp"

#include <map>
#include <memory>

#include "ccitt.hpp"

namespace parrocha {

namespace {

using i8 = int8_t;

// ------------------------------------------------------------------------------------------ budgets

// Every allocation and every row of pixels decoded or drawn is charged here: a hostile stream that asks for
// huge regions, millions of symbols or billions of symbol instances runs out of budget instead of memory or time.
struct Ctx {
    u64 mem_left = 0;   // bytes that may still be allocated (never refunded: a bound on the total)
    u64 work_left = 0;  // pixel operations (roughly one per pixel decoded or drawn)
    bool charge(u64 n) {
        if (n > mem_left) return false;
        mem_left -= n;
        return true;
    }
    bool work(u64 n) {
        if (n > work_left) {
            work_left = 0;
            return false;
        }
        work_left -= n;
        return true;
    }
};

std::unexpected<Error> no_mem() { return fail(Err::Budget, "JBIG2: memory budget exhausted"); }
std::unexpected<Error> no_work() { return fail(Err::Budget, "JBIG2: work budget exhausted"); }

constexpr i64 kMaxDim = i64(1) << 30;  // largest bitmap width or height accepted

// ------------------------------------------------------------------------------------------ bitmaps

// 1 bit per pixel, MSB first, 1 = black (the JBIG2 sense). Bits past w in the last byte of a row are not
// meaningful: every reader masks them.
struct Bitmap {
    i32 w = 0, h = 0;
    size_t stride = 0;
    std::vector<u8> d;

    int get(i64 x, i64 y) const {
        if (x < 0 || y < 0 || x >= w || y >= h) return 0;
        return (d[size_t(y) * stride + size_t(x >> 3)] >> (7 - (x & 7))) & 1;
    }
    u8 *row(i64 y) { return d.data() + size_t(y) * stride; }
    const u8 *row(i64 y) const { return d.data() + size_t(y) * stride; }
};

Result<Bitmap> make_bitmap(Ctx &c, i64 w, i64 h, int fill) {
    if (w < 0 || h < 0 || w > kMaxDim || h > kMaxDim) return fail(Err::Range, "JBIG2: bitmap size out of range");
    Bitmap b;
    b.w = i32(w);
    b.h = i32(h);
    b.stride = size_t((w + 7) / 8);
    u64 bytes;
    if (!mul_ok(u64(b.stride), u64(h), &bytes) || !c.charge(bytes + 64)) return no_mem();
    b.d.assign(size_t(bytes), fill ? 0xFF : 0x00);
    return b;
}

enum Op { OpOr = 0, OpAnd = 1, OpXor = 2, OpXnor = 3, OpReplace = 4 };

inline u8 combine(u8 d, u8 s, int op) {
    switch (op) {
    case OpOr: return u8(d | s);
    case OpAnd: return u8(d & s);
    case OpXor: return u8(d ^ s);
    case OpXnor: return u8(~(d ^ s));
    default: return s;
    }
}

// The 8 pixels of a row starting at bit position sp (may be negative or past the row: those read as 0).
inline u8 fetch8(const u8 *s, size_t stride, i64 sp) {
    const i64 b = sp >> 3;  // floor
    const int sh = int(sp & 7);
    const u32 hi = b >= 0 && b < i64(stride) ? s[b] : 0u;
    const u32 lo = b + 1 >= 0 && b + 1 < i64(stride) ? s[b + 1] : 0u;
    return u8(((hi << 8) | lo) >> (8 - sh));
}

// Draws src into dst with its top left pixel at (x, y), clipped to dst (6.4.5 3c ix, 6.6.5.2, 8.2).
void compose(Bitmap &dst, const Bitmap &src, i64 x, i64 y, int op) {
    const i64 sx0 = std::max<i64>(0, -x), sx1 = std::min<i64>(src.w, i64(dst.w) - x);
    const i64 sy0 = std::max<i64>(0, -y), sy1 = std::min<i64>(src.h, i64(dst.h) - y);
    if (sx0 >= sx1 || sy0 >= sy1) return;
    const i64 dx0 = sx0 + x, dx1 = sx1 + x;  // destination pixels [dx0, dx1)
    const i64 b0 = dx0 >> 3, b1 = (dx1 - 1) >> 3;
    for (i64 sy = sy0; sy < sy1; sy++) {
        const u8 *s = src.row(sy);
        u8 *d = dst.row(sy + y);
        for (i64 db = b0; db <= b1; db++) {
            const i64 p0 = db * 8;
            u8 m = 0xFF;
            if (p0 < dx0) m = u8(m & (0xFF >> (dx0 - p0)));
            if (p0 + 8 > dx1) m = u8(m & (0xFF << (p0 + 8 - dx1)));
            const u8 v = fetch8(s, src.stride, p0 - x);
            d[db] = u8((d[db] & ~m) | (combine(d[db], v, op) & m));
        }
    }
}

// A w x h piece of src whose top left pixel is (x, y) of src (outside src: 0).
Result<Bitmap> crop(Ctx &c, const Bitmap &src, i64 x, i64 y, i64 w, i64 h) {
    TRY(b, make_bitmap(c, w, h, 0));
    compose(b, src, -x, -y, OpReplace);
    return std::move(b);
}

// ------------------------------------------------------------------------------------------ arithmetic decoder

// The MQ decoder of Annex E (E.3). A context's state is one byte: Qe index << 1 | MPS.
struct Qe {
    u16 qe;
    u8 nmps, nlps, sw;
};
constexpr Qe kQe[47] = {
    {0x5601, 1, 1, 1},   {0x3401, 2, 6, 0},   {0x1801, 3, 9, 0},   {0x0AC1, 4, 12, 0},  {0x0521, 5, 29, 0},
    {0x0221, 38, 33, 0}, {0x5601, 7, 6, 1},   {0x5401, 8, 14, 0},  {0x4801, 9, 14, 0},  {0x3801, 10, 14, 0},
    {0x3001, 11, 17, 0}, {0x2401, 12, 18, 0}, {0x1C01, 13, 20, 0}, {0x1601, 29, 21, 0}, {0x5601, 15, 14, 1},
    {0x5401, 16, 14, 0}, {0x5101, 17, 15, 0}, {0x4801, 18, 16, 0}, {0x3801, 19, 17, 0}, {0x3401, 20, 18, 0},
    {0x3001, 21, 19, 0}, {0x2801, 22, 19, 0}, {0x2401, 23, 20, 0}, {0x2201, 24, 21, 0}, {0x1C01, 25, 22, 0},
    {0x1801, 26, 23, 0}, {0x1601, 27, 24, 0}, {0x1401, 28, 25, 0}, {0x1201, 29, 26, 0}, {0x1101, 30, 27, 0},
    {0x0AC1, 31, 28, 0}, {0x09C1, 32, 29, 0}, {0x08A1, 33, 30, 0}, {0x0521, 34, 31, 0}, {0x0441, 35, 32, 0},
    {0x02A1, 36, 33, 0}, {0x0221, 37, 34, 0}, {0x0141, 38, 35, 0}, {0x0111, 39, 36, 0}, {0x0085, 40, 37, 0},
    {0x0049, 41, 38, 0}, {0x0025, 42, 39, 0}, {0x0015, 43, 40, 0}, {0x0009, 44, 41, 0}, {0x0005, 45, 42, 0},
    {0x0001, 45, 43, 0}, {0x5601, 46, 46, 0},
};

struct Mq {
    const u8 *p = nullptr;
    size_t n = 0, bp = 0;
    u32 c = 0, a = 0;
    int ct = 0;

    // Past the end the data reads as 0xFF 0xFF..., which BYTEIN takes as a marker: 1 bits forever.
    u32 byte(size_t i) const { return i < n ? p[i] : 0xFFu; }
    void bytein() {
        if (byte(bp) == 0xFF) {
            if (byte(bp + 1) > 0x8F) {
                c += 0xFF00;
                ct = 8;
            } else {
                bp++;
                c += byte(bp) << 9;
                ct = 7;
            }
        } else {
            bp++;
            c += byte(bp) << 8;
            ct = 8;
        }
    }
    void init(Bytes in) {
        p = in.p;
        n = in.n;
        bp = 0;
        c = byte(0) << 16;
        bytein();
        c <<= 7;
        ct -= 7;
        a = 0x8000;
    }
    void renorm() {
        do {
            if (ct == 0) bytein();
            a <<= 1;
            c <<= 1;
            ct--;
        } while (!(a & 0x8000));
    }
    int decode(u8 &cx) {
        const Qe &q = kQe[cx >> 1];
        int mps = cx & 1, d;
        a -= q.qe;
        if ((c >> 16) < q.qe) {  // LPS_EXCHANGE
            if (a < q.qe) {
                d = mps;
                cx = u8(q.nmps << 1 | mps);
            } else {
                d = 1 - mps;
                cx = u8(q.nlps << 1 | (q.sw ? 1 - mps : mps));
            }
            a = q.qe;
            renorm();
        } else {
            c -= u32(q.qe) << 16;
            if (!(a & 0x8000)) {  // MPS_EXCHANGE
                if (a < q.qe) {
                    d = 1 - mps;
                    cx = u8(q.nlps << 1 | (q.sw ? 1 - mps : mps));
                } else {
                    d = mps;
                    cx = u8(q.nmps << 1 | mps);
                }
                renorm();
            } else {
                d = mps;
            }
        }
        return d;
    }
};

// Annex A.2: the integer decoders (IAx). Returns false for OOB.
struct Ia {
    u8 cx[512] = {};
};

bool ia_decode(Mq &mq, Ia &ia, i64 &v) {
    u32 prev = 1;
    auto bit = [&]() {
        int d = mq.decode(ia.cx[prev]);
        prev = prev < 256 ? (prev << 1 | u32(d)) : ((((prev << 1) | u32(d)) & 511) | 256);
        return d;
    };
    const int s = bit();
    int nb;
    i64 base;
    if (!bit()) nb = 2, base = 0;
    else if (!bit()) nb = 4, base = 4;
    else if (!bit()) nb = 6, base = 20;
    else if (!bit()) nb = 8, base = 84;
    else if (!bit()) nb = 12, base = 340;
    else nb = 32, base = 4436;
    u64 val = 0;
    for (int i = 0; i < nb; i++) val = val << 1 | u64(bit());
    const i64 V = base + i64(val);
    if (s) {
        if (V == 0) return false;
        v = -V;
    } else {
        v = V;
    }
    return true;
}

// A.3: IAID, SBSYMCODELEN bits with the whole prefix as context (cx holds 1 << len entries).
u32 iaid_decode(Mq &mq, u8 *cx, int len) {
    u32 prev = 1;
    for (int i = 0; i < len; i++) prev = prev << 1 | u32(mq.decode(cx[prev]));
    return prev - (u32(1) << len);
}

// ------------------------------------------------------------------------------------------ bit reader

// MSB first; reading past the end sets err (and reads 0).
struct BitIn {
    const u8 *p = nullptr;
    size_t n = 0;
    u64 pos = 0;  // in bits
    bool err = false;

    int bit() {
        if (pos >= u64(n) * 8) {
            err = true;
            return 0;
        }
        int b = (p[pos >> 3] >> (7 - (pos & 7))) & 1;
        pos++;
        return b;
    }
    u32 bits(int k) {  // k <= 32
        u64 v = 0;
        for (int i = 0; i < k; i++) v = v << 1 | u64(bit());
        return u32(v);
    }
    void align() { pos = (pos + 7) & ~u64(7); }
    size_t byte_pos() const { return size_t(std::min<u64>((pos + 7) >> 3, n)); }
};

// ------------------------------------------------------------------------------------------ Huffman tables

// Annex B. Lines in table order (B.2): normal lines (the upper range line among them), the lower range line,
// then OOB. Codes are assigned by B.3.
struct HLine {
    int preflen = 0, rangelen = 0;
    i64 low = 0;
    u8 kind = 0;  // 0 normal (value = low + offset), 1 lower range (low - offset), 2 OOB
};

struct Huff {
    std::vector<HLine> lines;
    // Decoding: for each code length L, the lines of that length in table order hold consecutive codes from
    // first[L] (B.3); order[start[L] + k] is the k-th of them.
    u64 first[33] = {};
    u32 count[33] = {}, start[34] = {};
    std::vector<u32> order;
    int maxlen = 0;
};

Result<bool> huff_build(Huff &t) {
    u32 lencount[33] = {};  // lencount[0] stays 0: unused lines get no code
    for (const HLine &l : t.lines) {
        if (l.preflen < 0 || l.preflen > 32) return fail(Err::Corrupt, "JBIG2: Huffman prefix longer than 32 bits");
        if (l.preflen) lencount[l.preflen]++;
        t.maxlen = std::max(t.maxlen, l.preflen);
    }
    // B.3 with LENCOUNT[0] = 0: FIRSTCODE[L] = (FIRSTCODE[L - 1] + LENCOUNT[L - 1]) * 2.
    u64 fc = 0;
    for (int L = 1; L <= 32; L++) {
        fc = (fc + lencount[L - 1]) << 1;
        t.first[L] = fc;
        t.count[L] = lencount[L];
        t.start[L] = t.start[L - 1] + lencount[L - 1];
    }
    t.start[33] = t.start[32] + lencount[32];
    t.order.assign(t.lines.size(), 0);
    u32 fill[33] = {};
    for (u32 i = 0; i < t.lines.size(); i++) {
        const int L = t.lines[i].preflen;
        if (L) t.order[t.start[L] + fill[L]++] = i;
    }
    return true;
}

enum HRes { HVal, HOob, HErr };

HRes huff_decode(BitIn &bi, const Huff &t, i64 &v) {
    u64 code = 0;
    for (int L = 1; L <= t.maxlen; L++) {
        code = code << 1 | u64(bi.bit());
        if (bi.err) return HErr;
        if (t.count[L] && code >= t.first[L] && code - t.first[L] < t.count[L]) {
            const HLine &l = t.lines[t.order[t.start[L] + u32(code - t.first[L])]];
            if (l.kind == 2) return HOob;
            const u64 off = bi.bits(l.rangelen);
            if (bi.err) return HErr;
            v = l.kind == 1 ? l.low - i64(off) : l.low + i64(off);
            return HVal;
        }
    }
    return HErr;
}

// The standard tables B.1 - B.15: {preflen, rangelen, low}; then lower range, upper range and OOB prefix lengths
// (0 = absent).
struct StdLine {
    int pl, rl;
    i32 low;
};
struct StdTable {
    const StdLine *lines;
    int n;
    int lower_pl;
    i32 lower_low;
    int upper_pl;
    i32 upper_low;
    int oob_pl;
};

constexpr StdLine kB1[] = {{1, 4, 0}, {2, 8, 16}, {3, 16, 272}};
constexpr StdLine kB2[] = {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 3, 3}, {5, 6, 11}};
constexpr StdLine kB3[] = {{8, 8, -256}, {1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 3, 3}, {5, 6, 11}};
constexpr StdLine kB4[] = {{1, 0, 1}, {2, 0, 2}, {3, 0, 3}, {4, 3, 4}, {5, 6, 12}};
constexpr StdLine kB5[] = {{7, 8, -255}, {1, 0, 1}, {2, 0, 2}, {3, 0, 3}, {4, 3, 4}, {5, 6, 12}};
constexpr StdLine kB6[] = {{5, 10, -2048}, {4, 9, -1024}, {4, 8, -512}, {4, 7, -256}, {5, 6, -128}, {5, 5, -64},
                           {4, 5, -32},    {2, 7, 0},     {3, 7, 128},  {3, 8, 256},  {4, 9, 512},  {4, 10, 1024}};
constexpr StdLine kB7[] = {{4, 9, -1024}, {3, 8, -512}, {4, 7, -256}, {5, 6, -128}, {5, 5, -64},
                           {4, 5, -32},   {4, 5, 0},    {5, 5, 32},   {5, 6, 64},   {4, 7, 128},
                           {3, 8, 256},   {3, 9, 512},  {3, 10, 1024}};
constexpr StdLine kB8[] = {{8, 3, -15}, {9, 1, -7}, {8, 1, -5}, {9, 0, -3}, {7, 0, -2}, {4, 0, -1},
                           {2, 1, 0},   {5, 0, 2},  {6, 0, 3},  {3, 4, 4},  {6, 1, 20}, {4, 4, 22},
                           {4, 5, 38},  {5, 6, 70}, {5, 7, 134}, {6, 7, 262}, {7, 8, 390}, {6, 10, 646}};
constexpr StdLine kB9[] = {{8, 4, -31}, {9, 2, -15}, {8, 2, -11}, {9, 1, -7},   {7, 1, -5},   {4, 1, -3}, {3, 1, -1},
                           {3, 1, 1},   {5, 1, 3},   {6, 1, 5},   {3, 5, 7},    {6, 2, 39},   {4, 5, 43}, {4, 6, 75},
                           {5, 7, 139}, {5, 8, 267}, {6, 8, 523}, {7, 9, 779},  {6, 11, 1291}};
constexpr StdLine kB10[] = {{7, 4, -21}, {8, 0, -5},  {7, 0, -4},   {5, 0, -3},   {2, 2, -2},   {5, 0, 2},
                            {6, 0, 3},   {7, 0, 4},   {8, 0, 5},    {2, 6, 6},    {5, 5, 70},   {6, 5, 102},
                            {6, 6, 134}, {6, 7, 198}, {6, 8, 326},  {6, 9, 582},  {6, 10, 1094}, {7, 11, 2118}};
constexpr StdLine kB11[] = {{1, 0, 1},  {2, 1, 2},  {4, 0, 4},  {4, 1, 5},  {5, 1, 7},  {5, 2, 9},
                            {6, 2, 13}, {7, 2, 17}, {7, 3, 21}, {7, 4, 29}, {7, 5, 45}, {7, 6, 77}};
constexpr StdLine kB12[] = {{1, 0, 1},  {2, 0, 2},  {3, 1, 3},  {5, 0, 5},  {5, 1, 6},  {6, 1, 8},
                            {7, 0, 10}, {7, 1, 11}, {7, 2, 13}, {7, 3, 17}, {7, 4, 25}, {8, 5, 41}};
constexpr StdLine kB13[] = {{1, 0, 1},  {3, 0, 2},  {4, 0, 3},  {5, 0, 4},  {4, 1, 5},  {3, 3, 7},
                            {6, 1, 15}, {6, 2, 17}, {6, 3, 21}, {6, 4, 29}, {6, 5, 45}, {7, 6, 77}};
constexpr StdLine kB14[] = {{3, 0, -2}, {3, 0, -1}, {1, 0, 0}, {3, 0, 1}, {3, 0, 2}};
constexpr StdLine kB15[] = {{7, 4, -24}, {6, 2, -8}, {5, 1, -4}, {4, 0, -2}, {3, 0, -1}, {1, 0, 0},
                            {3, 0, 1},   {4, 0, 2},  {5, 1, 3},  {6, 2, 5},  {7, 4, 9}};

#define PARROCHA_STD(t) t, int(sizeof(t) / sizeof(t[0]))
constexpr StdTable kStd[15] = {
    {PARROCHA_STD(kB1), 0, 0, 3, 65808, 0},       {PARROCHA_STD(kB2), 0, 0, 6, 75, 6},
    {PARROCHA_STD(kB3), 8, -257, 7, 75, 6},       {PARROCHA_STD(kB4), 0, 0, 5, 76, 0},
    {PARROCHA_STD(kB5), 7, -256, 6, 76, 0},       {PARROCHA_STD(kB6), 6, -2049, 6, 2048, 0},
    {PARROCHA_STD(kB7), 5, -1025, 5, 2048, 0},    {PARROCHA_STD(kB8), 9, -16, 9, 1670, 2},
    {PARROCHA_STD(kB9), 9, -32, 9, 3339, 2},      {PARROCHA_STD(kB10), 8, -22, 8, 4166, 2},
    {PARROCHA_STD(kB11), 0, 0, 7, 141, 0},        {PARROCHA_STD(kB12), 0, 0, 8, 73, 0},
    {PARROCHA_STD(kB13), 0, 0, 7, 141, 0},        {PARROCHA_STD(kB14), 0, 0, 0, 0, 0},
    {PARROCHA_STD(kB15), 7, -25, 7, 25, 0},
};
#undef PARROCHA_STD

struct StdTables {
    Huff t[15];
    bool ok = true;
};

const StdTables &std_tables() {
    static const StdTables st = [] {
        StdTables s;
        for (int i = 0; i < 15; i++) {
            const StdTable &d = kStd[i];
            Huff &h = s.t[i];
            for (int k = 0; k < d.n; k++) h.lines.push_back(HLine{d.lines[k].pl, d.lines[k].rl, d.lines[k].low, 0});
            if (d.lower_pl) h.lines.push_back(HLine{d.lower_pl, 32, d.lower_low, 1});
            if (d.upper_pl) h.lines.push_back(HLine{d.upper_pl, 32, d.upper_low, 0});
            if (d.oob_pl) h.lines.push_back(HLine{d.oob_pl, 0, 0, 2});
            if (!huff_build(h)) s.ok = false;
        }
        return s;
    }();
    return st;
}

const Huff *std_table(int n) { return &std_tables().t[n - 1]; }  // Table B.n

// B.2: a code table segment.
Result<std::shared_ptr<Huff>> parse_table(Ctx &c, Bytes data) {
    if (data.n < 9) return fail(Err::Corrupt, "JBIG2: code table too short");
    const u8 f = data[0];
    const bool htoob = f & 1;
    const int htps = ((f >> 1) & 7) + 1, htrs = ((f >> 4) & 7) + 1;
    auto rd32 = [&](size_t o) { return i32(u32(data[o]) << 24 | u32(data[o + 1]) << 16 | u32(data[o + 2]) << 8 | data[o + 3]); };
    const i64 low = rd32(1), high = rd32(5);
    if (high <= low) return fail(Err::Corrupt, "JBIG2: code table range is empty");
    auto t = std::make_shared<Huff>();
    BitIn bi{data.p + 9, data.n - 9};
    i64 cur = low;
    while (cur < high) {
        HLine l;
        l.preflen = int(bi.bits(htps));
        l.rangelen = int(bi.bits(htrs));
        if (bi.err) return fail(Err::Corrupt, "JBIG2: code table truncated");
        if (l.rangelen > 32) return fail(Err::Corrupt, "JBIG2: code table range too long");
        l.low = cur;
        cur += i64(1) << l.rangelen;
        if (t->lines.size() >= (size_t(1) << 20) || !c.charge(sizeof(HLine) + 4)) return no_mem();
        t->lines.push_back(l);
    }
    HLine lower{int(bi.bits(htps)), 32, low - 1, 1};
    HLine upper{int(bi.bits(htps)), 32, high, 0};
    t->lines.push_back(lower);
    t->lines.push_back(upper);
    if (htoob) t->lines.push_back(HLine{int(bi.bits(htps)), 0, 0, 2});
    if (bi.err) return fail(Err::Corrupt, "JBIG2: code table truncated");
    TRYV(huff_build(*t));
    return t;
}

// ------------------------------------------------------------------------------------------ generic region (6.2)

struct GenParams {
    int templ = 0;
    bool tpgdon = false;
    i8 at[8] = {3, -1, -3, -1, 2, -2, -2, -2};  // (x, y) of A1..A4
};

// A working copy of a region being decoded: rows of stride + 2 bytes (one zero byte on each side) and two zero
// rows above, so the fixed template pixels of 6.2.5.3 are read without bounds checks.
struct Padded {
    size_t ps = 0;
    i64 w = 0, h = 0;
    std::vector<u8> buf;
    u8 *row(i64 y) { return buf.data() + size_t(y + 2) * ps; }  // y >= -2
    static u32 px(const u8 *r, i64 x) { return (r[(x + 8) >> 3] >> (7 - ((x + 8) & 7))) & 1u; }  // -8 <= x < w + 8
    int get(i64 x, i64 y) {
        if (x < 0 || y < 0 || x >= w || y >= h) return 0;
        return int(px(row(y), x));
    }
    void set(u8 *r, i64 x) { r[(x + 8) >> 3] |= u8(0x80 >> ((x + 8) & 7)); }
};

Result<bool> make_padded(Ctx &c, Padded &p, i64 w, i64 h) {
    p.w = w;
    p.h = h;
    p.ps = size_t((w + 7) / 8) + 2;
    u64 bytes;
    if (!mul_ok(u64(h) + 2, p.ps, &bytes) || !c.charge(bytes)) return no_mem();
    p.buf.assign(size_t(bytes), 0);
    return true;
}

void unpad(Padded &p, Bitmap &out) {
    for (i64 y = 0; y < out.h; y++) std::memcpy(out.row(y), p.row(y) + 1, out.stride);
}

// Template layouts (reading order, AT pixels at their nominal places, most significant bit first): row y - 2 from
// x + a2 to x + b2, row y - 1 from x + a1 to x + b1, row y the n0 pixels left of x.
struct Layout {
    int a2, b2, a1, b1, n0;
    u32 sltp;  // TPGDON context (Figures 8-11)
};
constexpr Layout kLayout[4] = {
    {-2, 2, -3, 3, 4, 0x9B25},
    {-1, 2, -2, 3, 3, 0x0795},
    {-1, 1, -2, 2, 2, 0x00E5},
    {0, -1, -3, 2, 4, 0x0195},  // no row y - 2
};

template <int T>
Result<bool> generic_rows(Ctx &c, Mq &mq, u8 *cx, Padded &p, const GenParams &g, const Bitmap *skip) {
    constexpr Layout L = kLayout[T];
    constexpr int n2 = L.b2 - L.a2 + 1, n1 = L.b1 - L.a1 + 1;
    constexpr u32 m2 = (1u << (n2 > 0 ? n2 : 0)) - 1, m1 = (1u << n1) - 1, m0 = (1u << L.n0) - 1;
    const i64 w = p.w;
    // Nominal AT positions (Table 5): then the windows hold them already.
    bool nominal;
    if (T == 0)
        nominal = g.at[0] == 3 && g.at[1] == -1 && g.at[2] == -3 && g.at[3] == -1 && g.at[4] == 2 && g.at[5] == -2 &&
                  g.at[6] == -2 && g.at[7] == -2;
    else
        nominal = g.at[0] == L.b1 && g.at[1] == -1;
    int ltp = 0;
    for (i64 y = 0; y < p.h; y++) {
        if (!c.work(u64(w) + 1)) return no_work();
        u8 *r0 = p.row(y);
        if (g.tpgdon) {
            ltp ^= mq.decode(cx[L.sltp]);
            if (ltp) {
                std::memcpy(r0, p.row(y - 1), p.ps);
                continue;
            }
        }
        const u8 *r1 = p.row(y - 1), *r2 = p.row(y - 2);
        u32 w2 = 0, w1 = 0, w0 = 0;
        // Prime the windows so that shifting in x + b reaches x = 0.
        if (n2 > 0)
            for (int k = L.a2; k < L.b2; k++) w2 = w2 << 1 | Padded::px(r2, k);
        for (int k = L.a1; k < L.b1; k++) w1 = w1 << 1 | Padded::px(r1, k);
        const u8 *sk = skip ? skip->row(y) : nullptr;
        for (i64 x = 0; x < w; x++) {
            if (n2 > 0) w2 = ((w2 << 1) | Padded::px(r2, x + L.b2)) & m2;
            w1 = ((w1 << 1) | Padded::px(r1, x + L.b1)) & m1;
            int v = 0;
            if (sk && ((sk[x >> 3] >> (7 - (x & 7))) & 1)) {
                v = 0;
            } else {
                u32 ctx = (n2 > 0 ? (w2 << (n1 + L.n0)) : 0) | (w1 << L.n0) | w0;
                if (!nominal) {
                    if (T == 0) {
                        ctx &= ~((1u << 4) | (1u << 10) | (1u << 11) | (1u << 15));
                        ctx |= u32(p.get(x + g.at[0], y + g.at[1])) << 4;
                        ctx |= u32(p.get(x + g.at[2], y + g.at[3])) << 10;
                        ctx |= u32(p.get(x + g.at[4], y + g.at[5])) << 11;
                        ctx |= u32(p.get(x + g.at[6], y + g.at[7])) << 15;
                    } else {
                        ctx &= ~(1u << L.n0);
                        ctx |= u32(p.get(x + g.at[0], y + g.at[1])) << L.n0;
                    }
                }
                v = mq.decode(cx[ctx]);
                if (v) p.set(r0, x);
            }
            w0 = ((w0 << 1) | u32(v)) & m0;
        }
    }
    return true;
}

constexpr size_t kGbContexts = 1 << 16;
constexpr size_t kGrContexts = 1 << 13;

// 6.2.5: template-based arithmetic decoding of a w x h region.
Result<Bitmap> generic_arith(Ctx &c, Mq &mq, u8 *cx, i64 w, i64 h, const GenParams &g, const Bitmap *skip = nullptr) {
    TRY(out, make_bitmap(c, w, h, 0));
    if (w == 0 || h == 0) return std::move(out);
    Padded p;
    TRYV(make_padded(c, p, w, h));
    switch (g.templ & 3) {
    case 0: TRYV(generic_rows<0>(c, mq, cx, p, g, skip)); break;
    case 1: TRYV(generic_rows<1>(c, mq, cx, p, g, skip)); break;
    case 2: TRYV(generic_rows<2>(c, mq, cx, p, g, skip)); break;
    default: TRYV(generic_rows<3>(c, mq, cx, p, g, skip)); break;
    }
    unpad(p, out);
    return std::move(out);
}

// 6.2.6: MMR (T.6) decoding. *used: the bytes consumed, a trailing EOFB included.
Result<Bitmap> generic_mmr(Ctx &c, Bytes data, i64 w, i64 h, size_t *used = nullptr) {
    TRY(out, make_bitmap(c, w, h, 0));
    if (used) *used = 0;
    if (w == 0 || h == 0) return std::move(out);
    if (w > (i64(1) << 24)) return fail(Err::Range, "JBIG2: MMR region too wide");
    if (!c.work(u64(w) * u64(h) / 8 + u64(h))) return no_work();
    CcittParams cp;
    cp.k = -1;
    cp.columns = int(w);
    cp.rows = int(std::min<i64>(h, i64(1) << 30));
    cp.black_is_1 = true;  // black pixels are 1 (6.2.6)
    cp.end_of_block = true;
    size_t bits = 0;
    auto r = ccitt_decode(data, cp, u64(out.d.size()) + 16, &bits);
    if (r) {
        const size_t n = std::min(r->size(), out.d.size());
        std::memcpy(out.d.data(), r->data(), n);
        // An EOFB (000000000001 000000000001) may follow the last row.
        u64 total = u64(data.n) * 8;
        if (bits + 24 <= total) {
            u32 v = 0;
            for (int i = 0; i < 24; i++) {
                const u64 b = bits + u64(i);
                v = v << 1 | u32((data[size_t(b >> 3)] >> (7 - (b & 7))) & 1);
            }
            if (v == 0x001001) bits += 24;
        }
        if (used) *used = std::min<size_t>((bits + 7) / 8, data.n);
    } else if (r.error().kind == Err::Budget) {
        return std::unexpected(r.error());
    } else if (used) {
        *used = data.n;
    }
    return std::move(out);
}

// ------------------------------------------------------------------------------------------ refinement (6.3)

struct RefParams {
    int templ = 0;
    bool tpgron = false;
    i8 at[4] = {-1, -1, -1, -1};  // RA1 (in the bitmap being decoded), RA2 (in the reference)
};

Result<Bitmap> refine(Ctx &c, Mq &mq, u8 *cx, i64 w, i64 h, const RefParams &rp, const Bitmap &ref, i64 dx, i64 dy) {
    TRY(out, make_bitmap(c, w, h, 0));
    if (w == 0 || h == 0) return std::move(out);
    Padded p;
    TRYV(make_padded(c, p, w, h));
    const bool t0 = (rp.templ & 1) == 0;
    const bool nominal = !t0 || (rp.at[0] == -1 && rp.at[1] == -1 && rp.at[2] == -1 && rp.at[3] == -1);
    const u32 sltp = t0 ? 0x0010 : 0x0008;  // Figures 14 and 15: only the reference pixel under the current one
    auto rrow = [&](i64 y) -> const u8 * { return y >= 0 && y < ref.h ? ref.row(y) : nullptr; };
    auto rpx = [&](const u8 *r, i64 x) -> u32 {
        return r && x >= 0 && x < ref.w ? u32((r[x >> 3] >> (7 - (x & 7))) & 1) : 0u;
    };
    int ltp = 0;
    for (i64 y = 0; y < h; y++) {
        if (!c.work(u64(w) * 2 + 1)) return no_work();
        if (rp.tpgron) ltp ^= mq.decode(cx[sltp]);
        u8 *r0 = p.row(y);
        const u8 *r1 = p.row(y - 1);
        const i64 ry = y - dy;
        const u8 *qm = rrow(ry - 1), *q0 = rrow(ry), *qp = rrow(ry + 1);
        // Windows of three pixels (x' - 1, x', x' + 1) in the reference rows, x' = x - dx.
        u32 wm = rpx(qm, -dx - 1) << 1 | rpx(qm, -dx), w0r = rpx(q0, -dx - 1) << 1 | rpx(q0, -dx),
            wp = rpx(qp, -dx - 1) << 1 | rpx(qp, -dx);
        u32 c1 = Padded::px(r1, -1) << 1 | Padded::px(r1, 0);  // current row y - 1: x - 1, x (x + 1 shifted in)
        u32 c0 = 0;                                              // pixel x - 1 of row y
        for (i64 x = 0; x < w; x++) {
            const i64 xr = x - dx;
            wm = ((wm << 1) | rpx(qm, xr + 1)) & 7;
            w0r = ((w0r << 1) | rpx(q0, xr + 1)) & 7;
            wp = ((wp << 1) | rpx(qp, xr + 1)) & 7;
            c1 = ((c1 << 1) | Padded::px(r1, x + 1)) & 7;
            int v;
            if (ltp && ((wm == 7 && w0r == 7 && wp == 7) || (wm | w0r | wp) == 0)) {
                v = int(w0r & 1);  // TPGR: the 3 x 3 reference neighbourhood is uniform
            } else {
                u32 ctx;
                if (t0) {
                    ctx = c1 << 10 | c0 << 9 | wm << 6 | w0r << 3 | wp;
                    if (!nominal) {
                        ctx &= ~((1u << 12) | (1u << 8));
                        ctx |= u32(p.get(x + rp.at[0], y + rp.at[1])) << 12;
                        ctx |= rpx(rrow(ry + rp.at[3]), xr + rp.at[2]) << 8;
                    }
                } else {
                    ctx = c1 << 7 | c0 << 6 | ((wm >> 1) & 1) << 5 | w0r << 2 | (wp & 3);
                }
                v = mq.decode(cx[ctx]);
            }
            if (v) p.set(r0, x);
            c0 = u32(v);
        }
    }
    unpad(p, out);
    return std::move(out);
}

// ------------------------------------------------------------------------------------------ text region (6.4)

using Sym = std::shared_ptr<const Bitmap>;

// The symbols a region may use, without copying them: the exports of the referred-to dictionaries in order
// (parts), then the first nb of b (a symbol dictionary refers to its own new symbols while it decodes them).
struct SymList {
    std::vector<const std::vector<Sym> *> parts;
    size_t na = 0;  // total size of parts
    const std::vector<Sym> *b = nullptr;
    size_t nb = 0;
    void add(const std::vector<Sym> *v) {
        parts.push_back(v);
        na += v->size();
    }
    size_t size() const { return na + nb; }
    const Sym &sym(size_t i) const {
        for (const std::vector<Sym> *v : parts) {
            if (i < v->size()) return (*v)[i];
            i -= v->size();
        }
        return (*b)[i];
    }
    const Bitmap *get(size_t i) const { return sym(i).get(); }
};

enum Corner { BottomLeft = 0, TopLeft = 1, BottomRight = 2, TopRight = 3 };

struct TextParams {
    bool huff = false, refine = false;
    i64 w = 0, h = 0;
    u64 ninst = 0;
    int logstrips = 0;
    int defpixel = 0, combop = OpOr;
    bool transposed = false;
    int refcorner = TopLeft;
    int dsoffset = 0;
    const Huff *fs = nullptr, *ds = nullptr, *dt = nullptr, *rdw = nullptr, *rdh = nullptr, *rdx = nullptr,
               *rdy = nullptr, *rsize = nullptr;
    const Huff *symcodes = nullptr;  // Huffman symbol IDs; null with huff: fixed-length codes of codelen bits
    int codelen = 0;
    RefParams rp;
};

struct TextArith {
    Ia dt, fs, ds, it, ri, rdw, rdh, rdx, rdy;
    std::vector<u8> id;  // IAID contexts, 1 << codelen
};

constexpr i64 kMaxCoord = i64(1) << 40;  // bound on the running coordinates (they never overflow)

Result<Bitmap> decode_text(Ctx &c, const TextParams &tp, const SymList &syms, Mq *mq, TextArith *ta, BitIn *bi,
                           u8 *grcx) {
    TRY(reg, make_bitmap(c, tp.w, tp.h, tp.defpixel));
    const i64 strips = i64(1) << tp.logstrips;
    // Integer decoding, arithmetic or Huffman. ok = false: OOB.
    bool err = false;
    auto ival = [&](Ia &ia, const Huff *t, i64 &v) -> bool {
        if (!tp.huff) return ia_decode(*mq, ia, v);
        if (!t) {
            err = true;
            return true;
        }
        HRes r = huff_decode(*bi, *t, v);
        if (r == HErr) err = true;
        return r != HOob;
    };
    auto need = [&](Ia &ia, const Huff *t, i64 &v) -> bool {  // a value that may not be OOB
        if (!ival(ia, t, v)) err = true;
        return !err;
    };
    i64 v;
    if (!need(ta->dt, tp.dt, v)) return fail(Err::Corrupt, "JBIG2: text region: no STRIPT");
    i64 stript = -v * strips, firsts = 0;
    u64 ninst = 0;
    while (ninst < tp.ninst) {
        if (!need(ta->dt, tp.dt, v)) return fail(Err::Corrupt, "JBIG2: text region: bad strip delta T");
        stript += v * strips;
        if (stript > kMaxCoord || stript < -kMaxCoord) return fail(Err::Corrupt, "JBIG2: text region: T out of range");
        bool first = true;
        i64 curs = 0;
        for (;;) {
            if (first) {
                if (!need(ta->fs, tp.fs, v)) return fail(Err::Corrupt, "JBIG2: text region: bad first S");
                firsts += v;
                curs = firsts;
                first = false;
            } else {
                if (!ival(ta->ds, tp.ds, v)) break;  // OOB: end of strip
                if (err) return fail(Err::Corrupt, "JBIG2: text region: bad S delta");
                curs += v + tp.dsoffset;
            }
            if (curs > kMaxCoord || curs < -kMaxCoord || firsts > kMaxCoord || firsts < -kMaxCoord)
                return fail(Err::Corrupt, "JBIG2: text region: S out of range");
            i64 curt = 0;
            if (strips > 1) {
                if (tp.huff) {
                    curt = i64(bi->bits(tp.logstrips));
                    if (bi->err) return fail(Err::Corrupt, "JBIG2: text region truncated");
                } else if (!need(ta->it, nullptr, curt)) {
                    return fail(Err::Corrupt, "JBIG2: text region: bad T");
                }
            }
            const i64 ti = stript + curt;
            // Symbol ID (6.4.10).
            u64 id;
            if (tp.huff) {
                if (tp.symcodes) {
                    i64 sv;
                    if (huff_decode(*bi, *tp.symcodes, sv) != HVal) return fail(Err::Corrupt, "JBIG2: bad symbol ID");
                    id = u64(sv);
                } else {
                    id = bi->bits(tp.codelen);
                    if (bi->err) return fail(Err::Corrupt, "JBIG2: text region truncated");
                }
            } else {
                id = iaid_decode(*mq, ta->id.data(), tp.codelen);
            }
            if (id >= syms.size()) return fail(Err::Corrupt, "JBIG2: symbol ID out of range");
            if (!c.work(syms.parts.size() + 1)) return no_work();
            const Bitmap *ib = syms.get(size_t(id));
            if (!ib) return fail(Err::Corrupt, "JBIG2: missing symbol");
            // Refinement (6.4.11).
            int ri = 0;
            if (tp.refine) {
                if (tp.huff) {
                    ri = bi->bit();
                    if (bi->err) return fail(Err::Corrupt, "JBIG2: text region truncated");
                } else {
                    i64 r;
                    ri = ia_decode(*mq, ta->ri, r) && r != 0;
                }
            }
            Bitmap refined;
            if (ri) {
                i64 rdw, rdh, rdx, rdy;
                if (!need(ta->rdw, tp.rdw, rdw) || !need(ta->rdh, tp.rdh, rdh) || !need(ta->rdx, tp.rdx, rdx) ||
                    !need(ta->rdy, tp.rdy, rdy))
                    return fail(Err::Corrupt, "JBIG2: bad refinement deltas");
                const i64 gw = i64(ib->w) + rdw, gh = i64(ib->h) + rdh;
                if (gw < 0 || gh < 0 || gw > kMaxDim || gh > kMaxDim || rdx > kMaxCoord || rdx < -kMaxCoord ||
                    rdy > kMaxCoord || rdy < -kMaxCoord)
                    return fail(Err::Corrupt, "JBIG2: bad refinement size");
                const i64 rdx2 = (rdw >> 1) + rdx, rdy2 = (rdh >> 1) + rdy;
                if (tp.huff) {
                    i64 size;
                    if (!tp.rsize || huff_decode(*bi, *tp.rsize, size) != HVal || size < 0)
                        return fail(Err::Corrupt, "JBIG2: bad refinement size");
                    bi->align();
                    const size_t at = bi->byte_pos();
                    Mq rmq;
                    rmq.init(Bytes{bi->p + at, size_t(std::min<i64>(size, i64(bi->n - at)))});
                    TRY(rb, refine(c, rmq, grcx, gw, gh, tp.rp, *ib, rdx2, rdy2));
                    refined = std::move(rb);
                    bi->pos = (u64(at) + u64(std::min<i64>(size, i64(bi->n - at)))) * 8;
                } else {
                    TRY(rb, refine(c, *mq, grcx, gw, gh, tp.rp, *ib, rdx2, rdy2));
                    refined = std::move(rb);
                }
                ib = &refined;
            }
            const i64 wi = ib->w, hi = ib->h;
            if (!c.work(u64(wi) * u64(hi) / 8 + u64(hi) + 1)) return no_work();
            const bool right = tp.refcorner == TopRight || tp.refcorner == BottomRight;
            const bool bottom = tp.refcorner == BottomLeft || tp.refcorner == BottomRight;
            if (!tp.transposed && right) curs += wi - 1;
            else if (tp.transposed && bottom) curs += hi - 1;
            const i64 si = curs;
            i64 x = tp.transposed ? ti : si, y = tp.transposed ? si : ti;
            if (right) x -= wi - 1;
            if (bottom) y -= hi - 1;
            compose(reg, *ib, x, y, tp.combop);
            if (!tp.transposed && !right) curs += wi - 1;
            else if (tp.transposed && !bottom) curs += hi - 1;
            ninst++;
            if (ninst > tp.ninst + 1000000) return fail(Err::Corrupt, "JBIG2: text region: runaway strip");
        }
    }
    return std::move(reg);
}

// ------------------------------------------------------------------------------------------ symbol dictionary (6.5)

struct SymDictParams {
    bool huff = false, refagg = false;
    GenParams gp;
    RefParams rp;
    u32 numex = 0, numnew = 0;
    const Huff *dh = nullptr, *dw = nullptr, *bmsize = nullptr, *agginst = nullptr;
};

int ceil_log2(u64 n) {
    int k = 0;
    while (k < 63 && (u64(1) << k) < n) k++;
    return k;
}

Result<std::vector<Sym>> decode_symdict(Ctx &c, const SymDictParams &sp, const SymList &insyms, Bytes data,
                                        u8 *gbcx, u8 *grcx) {
    const u64 nin = insyms.size();
    const u64 total = nin + sp.numnew;
    // Each new symbol costs at least its bookkeeping: bounds SDNUMNEWSYMS against the budget up front.
    if (!c.charge(u64(sp.numnew) * (sizeof(Sym) + 16))) return no_mem();
    std::vector<Sym> news;
    news.reserve(std::min<u64>(sp.numnew, 1 << 16));
    Mq mq;
    BitIn bi{data.p, data.n};
    if (!sp.huff) mq.init(data);
    Ia iadh, iadw, iaex, iaai;
    TextArith ta;
    const int codelen = ceil_log2(total);
    if (sp.refagg && !sp.huff) {
        if (codelen > 28 || !c.charge(u64(1) << codelen)) return no_mem();
        ta.id.assign(size_t(1) << codelen, 0);
    }
    bool err = false;
    auto ival = [&](Ia &ia, const Huff *t, i64 &v) -> bool {
        if (!sp.huff) return ia_decode(mq, ia, v);
        if (!t) {
            err = true;
            return true;
        }
        HRes r = huff_decode(bi, *t, v);
        if (r == HErr) err = true;
        return r != HOob;
    };
    std::vector<u32> widths;
    i64 hcheight = 0;
    while (news.size() < sp.numnew) {
        i64 hcdh;
        if (!ival(iadh, sp.dh, hcdh) || err) return fail(Err::Corrupt, "JBIG2: symbol dictionary: bad height delta");
        hcheight += hcdh;
        if (hcheight < 0 || hcheight > kMaxDim) return fail(Err::Corrupt, "JBIG2: symbol height out of range");
        i64 symwidth = 0, totwidth = 0;
        const size_t hcfirst = news.size();
        for (;;) {
            i64 dw;
            if (!ival(iadw, sp.dw, dw)) break;  // OOB: end of height class
            if (err) return fail(Err::Corrupt, "JBIG2: symbol dictionary: bad width delta");
            if (news.size() >= sp.numnew) return fail(Err::Corrupt, "JBIG2: symbol dictionary: too many symbols");
            symwidth += dw;
            if (symwidth < 0 || symwidth > kMaxDim) return fail(Err::Corrupt, "JBIG2: symbol width out of range");
            totwidth += symwidth;
            if (totwidth > kMaxDim) return fail(Err::Corrupt, "JBIG2: height class too wide");
            if (!c.work(u64(symwidth) * u64(hcheight) + 16 + insyms.parts.size())) return no_work();
            if (sp.huff && !sp.refagg) {
                widths.push_back(u32(symwidth));
                news.push_back(nullptr);
                continue;
            }
            if (!sp.refagg) {  // 6.5.8.1
                TRY(b, generic_arith(c, mq, gbcx, symwidth, hcheight, sp.gp));
                news.push_back(std::make_shared<const Bitmap>(std::move(b)));
                continue;
            }
            // 6.5.8.2: refinement / aggregate coding.
            i64 ninst;
            if (!ival(iaai, sp.agginst, ninst) || err || ninst < 0)
                return fail(Err::Corrupt, "JBIG2: symbol dictionary: bad aggregate count");
            SymList sl = insyms;
            sl.b = &news;
            sl.nb = news.size();
            if (ninst == 1) {  // 6.5.8.2.2
                u64 id;
                i64 rdx, rdy;
                if (sp.huff) {
                    id = bi.bits(std::max(codelen, 1));
                    const Huff *b15 = std_table(15);
                    if (huff_decode(bi, *b15, rdx) != HVal || huff_decode(bi, *b15, rdy) != HVal)
                        return fail(Err::Corrupt, "JBIG2: symbol dictionary: bad refinement offsets");
                } else {
                    id = iaid_decode(mq, ta.id.data(), codelen);
                    if (!ia_decode(mq, ta.rdx, rdx) || !ia_decode(mq, ta.rdy, rdy))
                        return fail(Err::Corrupt, "JBIG2: symbol dictionary: bad refinement offsets");
                }
                if (id >= sl.size() || rdx > kMaxCoord || rdx < -kMaxCoord || rdy > kMaxCoord || rdy < -kMaxCoord)
                    return fail(Err::Corrupt, "JBIG2: symbol dictionary: bad refinement reference");
                const Bitmap *ref = sl.get(size_t(id));
                if (!ref) return fail(Err::Corrupt, "JBIG2: symbol dictionary: missing symbol");
                if (sp.huff) {
                    i64 size;
                    if (huff_decode(bi, *std_table(1), size) != HVal || size < 0)
                        return fail(Err::Corrupt, "JBIG2: symbol dictionary: bad refinement size");
                    bi.align();
                    const size_t at = bi.byte_pos();
                    const size_t len = size_t(std::min<i64>(size, i64(data.n - at)));
                    Mq rmq;
                    rmq.init(Bytes{data.p + at, len});
                    TRY(b, refine(c, rmq, grcx, symwidth, hcheight, sp.rp, *ref, rdx, rdy));
                    news.push_back(std::make_shared<const Bitmap>(std::move(b)));
                    bi.pos = u64(at + len) * 8;
                } else {
                    TRY(b, refine(c, mq, grcx, symwidth, hcheight, sp.rp, *ref, rdx, rdy));
                    news.push_back(std::make_shared<const Bitmap>(std::move(b)));
                }
            } else {  // a text region (Table 17)
                TextParams tp;
                tp.huff = sp.huff;
                tp.refine = true;
                tp.w = symwidth;
                tp.h = hcheight;
                tp.ninst = u64(ninst);
                tp.refcorner = TopLeft;
                tp.rp = sp.rp;
                tp.rp.tpgron = false;
                tp.codelen = sp.huff ? std::max(codelen, 1) : codelen;
                if (sp.huff) {
                    tp.fs = std_table(6);
                    tp.ds = std_table(8);
                    tp.dt = std_table(11);
                    tp.rdw = tp.rdh = tp.rdx = tp.rdy = std_table(15);
                    tp.rsize = std_table(1);
                }
                TRY(b, decode_text(c, tp, sl, &mq, &ta, &bi, grcx));
                news.push_back(std::make_shared<const Bitmap>(std::move(b)));
            }
            if (bi.err) return fail(Err::Corrupt, "JBIG2: symbol dictionary truncated");
        }
        if (err) return fail(Err::Corrupt, "JBIG2: symbol dictionary truncated");
        if (sp.huff && !sp.refagg && news.size() > hcfirst) {  // 6.5.9: the height class collective bitmap
            i64 bmsize;
            if (!sp.bmsize || huff_decode(bi, *sp.bmsize, bmsize) != HVal || bmsize < 0)
                return fail(Err::Corrupt, "JBIG2: symbol dictionary: bad collective bitmap size");
            bi.align();
            const size_t at = bi.byte_pos();
            Bitmap bhc;
            if (bmsize == 0) {  // uncompressed
                TRY(b, make_bitmap(c, totwidth, hcheight, 0));
                const u64 need_bytes = u64(b.stride) * u64(hcheight);
                if (need_bytes > data.n - at) return fail(Err::Corrupt, "JBIG2: collective bitmap truncated");
                if (need_bytes) std::memcpy(b.d.data(), data.p + at, size_t(need_bytes));
                bhc = std::move(b);
                bi.pos = (u64(at) + need_bytes) * 8;
            } else {
                const size_t len = size_t(std::min<i64>(bmsize, i64(data.n - at)));
                TRY(b, generic_mmr(c, Bytes{data.p + at, len}, totwidth, hcheight));
                bhc = std::move(b);
                bi.pos = u64(at + len) * 8;
            }
            i64 x = 0;
            for (size_t i = hcfirst; i < news.size(); i++) {
                const i64 wi = widths[i];
                TRY(s, crop(c, bhc, x, 0, wi, hcheight));
                news[i] = std::make_shared<const Bitmap>(std::move(s));
                x += wi;
            }
        }
    }
    // 6.5.10: export flags.
    std::vector<Sym> ex;
    u64 idx = 0;
    int cur = 0;
    u64 rounds = 0;
    while (idx < total) {
        i64 run;
        if (sp.huff) {
            if (huff_decode(bi, *std_table(1), run) != HVal) return fail(Err::Corrupt, "JBIG2: bad export flags");
        } else if (!ia_decode(mq, iaex, run)) {
            return fail(Err::Corrupt, "JBIG2: bad export flags");
        }
        if (run < 0 || u64(run) > total - idx) return fail(Err::Corrupt, "JBIG2: export run out of range");
        if (++rounds > 2 * total + 4) return fail(Err::Corrupt, "JBIG2: export flags do not end");
        if (cur) {
            if (!c.charge(u64(run) * sizeof(Sym))) return no_mem();
            for (u64 k = idx; k < idx + u64(run); k++) ex.push_back(k < nin ? insyms.sym(size_t(k)) : news[size_t(k - nin)]);
        }
        idx += u64(run);
        cur ^= 1;
    }
    return ex;
}

// ------------------------------------------------------------------------------------------ segments (7)

struct RegionInfo {
    i64 w = 0, h = 0, x = 0, y = 0;
    int op = OpOr;
};

u32 rd32(const u8 *p) { return u32(p[0]) << 24 | u32(p[1]) << 16 | u32(p[2]) << 8 | p[3]; }
u16 rd16(const u8 *p) { return u16(p[0] << 8 | p[1]); }

struct Segment {
    u32 num = 0;
    u8 type = 0;
    u32 page = 0;
    std::vector<u32> refs;
    Bytes data;
};

struct Stored {
    u8 type = 0;
    std::vector<Sym> syms;  // symbol dictionary exports, or pattern dictionary patterns
    std::shared_ptr<std::vector<u8>> gbcx, grcx;  // retained bitmap coding contexts (7.4.2.2 step 7)
    std::shared_ptr<Huff> table;
    std::shared_ptr<Bitmap> aux;  // an intermediate region's auxiliary buffer
    RegionInfo ri;
};

struct Decoder {
    Ctx c;
    u64 max_out = 0;
    u32 want_page = 0;
    std::map<u32, Stored> store;
    // The page (8.2).
    bool have_page = false, page_done = false, unknown_h = false;
    u32 page_num = 0;
    int defpix = 0;
    Bitmap page;
    i64 stripe_end = -1;

    Result<bool> grow_page(i64 h) {
        if (h <= page.h) return true;
        if (h > kMaxDim) return fail(Err::Range, "JBIG2: page too tall");
        u64 bytes;
        if (!mul_ok(page.stride, u64(h), &bytes) || bytes > max_out) return fail(Err::Budget, "JBIG2: page exceeds the budget");
        if (!c.charge(bytes - page.d.size())) return no_mem();
        page.d.resize(size_t(bytes), defpix ? 0xFF : 0x00);
        page.h = i32(h);
        return true;
    }

    Result<bool> draw(const Bitmap &b, const RegionInfo &ri, int op) {
        if (unknown_h) TRYV(grow_page(ri.y + b.h));
        if (!c.work(u64(b.stride) * u64(b.h) + 1)) return no_work();
        compose(page, b, ri.x, ri.y, op);
        return true;
    }

    Result<RegionInfo> region_info(Bytes d) {
        if (d.n < 17) return fail(Err::Corrupt, "JBIG2: region segment too short");
        RegionInfo ri;
        ri.w = rd32(d.p);
        ri.h = rd32(d.p + 4);
        ri.x = rd32(d.p + 8);
        ri.y = rd32(d.p + 12);
        ri.op = d[16] & 7;
        if (ri.op > OpReplace) ri.op = OpOr;
        return ri;
    }

    // The referred-to segments of a type, in reference order.
    std::vector<const Stored *> referred(const Segment &s, u8 type) {
        std::vector<const Stored *> v;
        for (u32 r : s.refs) {
            auto it = store.find(r);
            if (it != store.end() && it->second.type == type) v.push_back(&it->second);
        }
        return v;
    }

    Result<bool> page_info(const Segment &s) {
        if (s.data.n < 19) return fail(Err::Corrupt, "JBIG2: page information too short");
        const u32 w = rd32(s.data.p), h = rd32(s.data.p + 4);
        const u8 flags = s.data[16];
        defpix = (flags >> 2) & 1;
        unknown_h = h == 0xFFFFFFFFu;
        const i64 ph = unknown_h ? 0 : i64(h);
        if (i64(w) > kMaxDim || ph > kMaxDim) return fail(Err::Range, "JBIG2: page size out of range");
        u64 bytes;
        if (!mul_ok((u64(w) + 7) / 8, u64(ph), &bytes) || bytes > max_out) return fail(Err::Budget, "JBIG2: page exceeds the budget");
        TRY(b, make_bitmap(c, w, ph, defpix));
        page = std::move(b);
        have_page = true;
        page_num = s.page;
        return true;
    }

    Result<bool> symbol_dict(const Segment &s) {
        Bytes d = s.data;
        if (d.n < 2) return fail(Err::Corrupt, "JBIG2: symbol dictionary too short");
        const u16 f = rd16(d.p);
        size_t o = 2;
        SymDictParams sp;
        sp.huff = f & 1;
        sp.refagg = (f >> 1) & 1;
        const int dhsel = (f >> 2) & 3, dwsel = (f >> 4) & 3, bmsel = (f >> 6) & 1, aisel = (f >> 7) & 1;
        const bool ctx_used = (f >> 8) & 1, ctx_retained = (f >> 9) & 1;
        sp.gp.templ = (f >> 10) & 3;
        sp.rp.templ = (f >> 12) & 1;
        if (!sp.huff) {
            const size_t n = sp.gp.templ == 0 ? 8 : 2;
            if (d.n < o + n) return fail(Err::Corrupt, "JBIG2: symbol dictionary too short");
            for (size_t i = 0; i < n; i++) sp.gp.at[i] = i8(d[o + i]);
            o += n;
        }
        if (sp.refagg && sp.rp.templ == 0) {
            if (d.n < o + 4) return fail(Err::Corrupt, "JBIG2: symbol dictionary too short");
            for (size_t i = 0; i < 4; i++) sp.rp.at[i] = i8(d[o + i]);
            o += 4;
        }
        if (d.n < o + 8) return fail(Err::Corrupt, "JBIG2: symbol dictionary too short");
        sp.numex = rd32(d.p + o);
        sp.numnew = rd32(d.p + o + 4);
        o += 8;
        // Tables (7.4.2.1.6).
        auto tables = referred(s, 53);
        size_t ti = 0;
        auto custom = [&]() -> const Huff * { return ti < tables.size() ? tables[ti++]->table.get() : nullptr; };
        if (sp.huff) {
            sp.dh = dhsel == 0 ? std_table(4) : dhsel == 1 ? std_table(5) : dhsel == 3 ? custom() : nullptr;
            sp.dw = dwsel == 0 ? std_table(2) : dwsel == 1 ? std_table(3) : dwsel == 3 ? custom() : nullptr;
            sp.bmsize = bmsel ? custom() : std_table(1);
            sp.agginst = aisel ? custom() : std_table(1);
            if (!sp.dh || !sp.dw || !sp.bmsize || !sp.agginst) return fail(Err::Corrupt, "JBIG2: missing Huffman table");
        }
        // Input symbols: the exports of the referred-to dictionaries, in order.
        SymList insyms;
        auto dicts = referred(s, 0);
        for (const Stored *st : dicts) insyms.add(&st->syms);
        // Bitmap coding contexts: inherited from the last referred-to dictionary, or fresh.
        auto gb = std::make_shared<std::vector<u8>>();
        auto gr = std::make_shared<std::vector<u8>>();
        if (!c.charge(kGbContexts + kGrContexts)) return no_mem();
        if (ctx_used && !dicts.empty() && dicts.back()->gbcx && dicts.back()->grcx) {
            *gb = *dicts.back()->gbcx;
            *gr = *dicts.back()->grcx;
        }
        gb->resize(kGbContexts, 0);
        gr->resize(kGrContexts, 0);
        TRY(ex, decode_symdict(c, sp, insyms, d.sub(o, d.n - o), gb->data(), gr->data()));
        Stored st;
        st.type = 0;
        st.syms = std::move(ex);
        if (ctx_retained) {
            st.gbcx = gb;
            st.grcx = gr;
        }
        store[s.num] = std::move(st);
        return true;
    }

    // 7.4.3: a text region segment's bitmap.
    Result<Bitmap> text_region(const Segment &s, const RegionInfo &ri) {
        Bytes d = s.data;
        size_t o = 17;
        if (d.n < o + 2) return fail(Err::Corrupt, "JBIG2: text region too short");
        const u16 f = rd16(d.p + o);
        o += 2;
        TextParams tp;
        tp.huff = f & 1;
        tp.refine = (f >> 1) & 1;
        tp.logstrips = (f >> 2) & 3;
        tp.refcorner = (f >> 4) & 3;
        tp.transposed = (f >> 6) & 1;
        tp.combop = (f >> 7) & 3;
        tp.defpixel = (f >> 9) & 1;
        tp.dsoffset = (f >> 10) & 31;
        if (tp.dsoffset >= 16) tp.dsoffset -= 32;
        tp.rp.templ = (f >> 15) & 1;
        u16 hf = 0;
        if (tp.huff) {
            if (d.n < o + 2) return fail(Err::Corrupt, "JBIG2: text region too short");
            hf = rd16(d.p + o);
            o += 2;
        }
        if (tp.refine && tp.rp.templ == 0) {
            if (d.n < o + 4) return fail(Err::Corrupt, "JBIG2: text region too short");
            for (size_t i = 0; i < 4; i++) tp.rp.at[i] = i8(d[o + i]);
            o += 4;
        }
        if (d.n < o + 4) return fail(Err::Corrupt, "JBIG2: text region too short");
        tp.ninst = rd32(d.p + o);
        o += 4;
        tp.w = ri.w;
        tp.h = ri.h;
        // Symbols.
        SymList sl;
        for (const Stored *st : referred(s, 0)) sl.add(&st->syms);
        const u64 nsyms = sl.size();
        tp.codelen = ceil_log2(nsyms);
        // Huffman table selection (7.4.3.1.6).
        auto tables = referred(s, 53);
        size_t ti = 0;
        auto custom = [&]() -> const Huff * { return ti < tables.size() ? tables[ti++]->table.get() : nullptr; };
        Huff symcodes;
        BitIn bi{d.p + o, d.n - o};
        if (tp.huff) {
            const int fs = hf & 3, ds = (hf >> 2) & 3, dt = (hf >> 4) & 3, rdw = (hf >> 6) & 3, rdh = (hf >> 8) & 3,
                      rdx = (hf >> 10) & 3, rdy = (hf >> 12) & 3, rsz = (hf >> 14) & 1;
            tp.fs = fs == 0 ? std_table(6) : fs == 1 ? std_table(7) : fs == 3 ? custom() : nullptr;
            tp.ds = ds == 0 ? std_table(8) : ds == 1 ? std_table(9) : ds == 2 ? std_table(10) : custom();
            tp.dt = dt == 0 ? std_table(11) : dt == 1 ? std_table(12) : dt == 2 ? std_table(13) : custom();
            auto rsel = [&](int v) -> const Huff * {
                return v == 0 ? std_table(14) : v == 1 ? std_table(15) : v == 3 ? custom() : nullptr;
            };
            if (tp.refine) {
                tp.rdw = rsel(rdw);
                tp.rdh = rsel(rdh);
                tp.rdx = rsel(rdx);
                tp.rdy = rsel(rdy);
                tp.rsize = rsz ? custom() : std_table(1);
            }
            if (!tp.fs || !tp.ds || !tp.dt || (tp.refine && (!tp.rdw || !tp.rdh || !tp.rdx || !tp.rdy || !tp.rsize)))
                return fail(Err::Corrupt, "JBIG2: missing Huffman table");
            // 7.4.3.1.7: the symbol ID code lengths.
            Huff runs;
            for (int i = 0; i < 35; i++) runs.lines.push_back(HLine{int(bi.bits(4)), 0, i, 0});
            if (bi.err) return fail(Err::Corrupt, "JBIG2: text region truncated");
            TRYV(huff_build(runs));
            if (!c.charge(nsyms * (sizeof(HLine) + 4))) return no_mem();
            symcodes.lines.reserve(size_t(nsyms));
            int prev = -1;
            while (symcodes.lines.size() < nsyms) {
                i64 rc;
                if (huff_decode(bi, runs, rc) != HVal) return fail(Err::Corrupt, "JBIG2: bad symbol ID table");
                u64 reps = 1;
                int len = int(rc);
                if (rc == 32) {
                    if (prev < 0) return fail(Err::Corrupt, "JBIG2: bad symbol ID table");
                    reps = 3 + bi.bits(2);
                    len = prev;
                } else if (rc == 33) {
                    reps = 3 + bi.bits(3);
                    len = 0;
                } else if (rc == 34) {
                    reps = 11 + bi.bits(7);
                    len = 0;
                }
                if (bi.err) return fail(Err::Corrupt, "JBIG2: text region truncated");
                for (u64 k = 0; k < reps && symcodes.lines.size() < nsyms; k++)
                    symcodes.lines.push_back(HLine{len, 0, i64(symcodes.lines.size()), 0});
                prev = len;
            }
            bi.align();
            TRYV(huff_build(symcodes));
            tp.symcodes = &symcodes;
        }
        Mq mq;
        TextArith ta;
        if (!tp.huff) {
            mq.init(d.sub(o, d.n - o));
            if (tp.codelen > 28 || !c.charge(u64(1) << tp.codelen)) return no_mem();
            ta.id.assign(size_t(1) << tp.codelen, 0);
        }
        std::vector<u8> gr;
        if (tp.refine) {
            if (!c.charge(kGrContexts)) return no_mem();
            gr.assign(kGrContexts, 0);
        }
        return decode_text(c, tp, sl, &mq, &ta, &bi, gr.data());
    }

    Result<bool> pattern_dict(const Segment &s) {
        Bytes d = s.data;
        if (d.n < 7) return fail(Err::Corrupt, "JBIG2: pattern dictionary too short");
        const u8 f = d[0];
        const bool mmr = f & 1;
        GenParams gp;
        gp.templ = (f >> 1) & 3;
        const i64 pw = d[1], ph = d[2];
        const u64 graymax = rd32(d.p + 3);
        if (pw == 0 || ph == 0) return fail(Err::Corrupt, "JBIG2: empty patterns");
        const u64 n = graymax + 1;
        if (!c.charge(n * (sizeof(Sym) + 64))) return no_mem();
        const i64 cw = i64(n) * pw;
        if (cw > kMaxDim) return fail(Err::Range, "JBIG2: pattern dictionary too wide");
        Bytes body = d.sub(7, d.n - 7);
        Bitmap all;
        if (mmr) {
            TRY(b, generic_mmr(c, body, cw, ph));
            all = std::move(b);
        } else {
            gp.at[0] = i8(-pw);  // Table 27: A1 = (-HDPW, 0)
            gp.at[1] = 0;
            Mq mq;
            mq.init(body);
            std::vector<u8> cx(kGbContexts, 0);
            if (!c.charge(kGbContexts)) return no_mem();
            TRY(b, generic_arith(c, mq, cx.data(), cw, ph, gp));
            all = std::move(b);
        }
        Stored st;
        st.type = 16;
        st.syms.reserve(size_t(n));
        for (u64 g = 0; g < n; g++) {
            TRY(p, crop(c, all, i64(g) * pw, 0, pw, ph));
            st.syms.push_back(std::make_shared<const Bitmap>(std::move(p)));
        }
        store[s.num] = std::move(st);
        return true;
    }

    // 7.4.5 and 6.6: a halftone region segment's bitmap.
    Result<Bitmap> halftone_region(const Segment &s, const RegionInfo &ri) {
        Bytes d = s.data;
        if (d.n < 17 + 21) return fail(Err::Corrupt, "JBIG2: halftone region too short");
        const u8 f = d[17];
        const bool mmr = f & 1;
        const int templ = (f >> 1) & 3;
        const bool enskip = (f >> 3) & 1;
        const int op = std::min((f >> 4) & 7, int(OpReplace));
        const int def = (f >> 7) & 1;
        const u64 gw = rd32(d.p + 18), gh = rd32(d.p + 22);
        const i64 gx = i32(rd32(d.p + 26)), gy = i32(rd32(d.p + 30));
        const i64 rx = rd16(d.p + 34), ry = rd16(d.p + 36);
        auto pats = referred(s, 16);
        if (pats.empty() || pats[0]->syms.empty()) return fail(Err::Corrupt, "JBIG2: halftone without patterns");
        const std::vector<Sym> &hp = pats[0]->syms;
        const u64 npats = hp.size();
        const i64 pw = hp[0]->w, ph = hp[0]->h;
        TRY(reg, make_bitmap(c, ri.w, ri.h, def));
        const int bpp = ceil_log2(npats);
        u64 cells;
        if (!mul_ok(gw, gh, &cells) || gw > u64(kMaxDim) || gh > u64(kMaxDim)) return no_mem();
        if (!c.charge(cells * 4)) return no_mem();
        std::vector<u32> gi(size_t(cells), 0);
        // HSKIP (6.6.5.1).
        Bitmap skip;
        const bool useskip = enskip && !mmr;
        auto cell_xy = [&](i64 mg, i64 ng, i64 &x, i64 &y) {
            x = (gx + mg * ry + ng * rx) >> 8;
            y = (gy + mg * rx - ng * ry) >> 8;
        };
        if (useskip) {
            TRY(b, make_bitmap(c, i64(gw), i64(gh), 0));
            skip = std::move(b);
            for (i64 mg = 0; mg < i64(gh); mg++)
                for (i64 ng = 0; ng < i64(gw); ng++) {
                    i64 x, y;
                    cell_xy(mg, ng, x, y);
                    if (x + pw <= 0 || x >= ri.w || y + ph <= 0 || y >= ri.h)
                        skip.row(mg)[ng >> 3] |= u8(0x80 >> (ng & 7));
                }
        }
        // Annex C: Gray-coded bitplanes, most significant first.
        Bytes body = d.sub(38, d.n - 38);
        Mq mq;
        std::vector<u8> cx;
        GenParams gp;
        gp.templ = templ;
        gp.at[0] = templ <= 1 ? 3 : 2;
        if (!mmr) {
            mq.init(body);
            if (!c.charge(kGbContexts)) return no_mem();
            cx.assign(kGbContexts, 0);
        }
        size_t pos = 0;
        for (int j = bpp - 1; j >= 0; j--) {
            Bitmap plane;
            if (mmr) {
                size_t used = 0;
                TRY(b, generic_mmr(c, body.sub(pos, body.n - pos), i64(gw), i64(gh), &used));
                plane = std::move(b);
                pos += used;
            } else {
                TRY(b, generic_arith(c, mq, cx.data(), i64(gw), i64(gh), gp, useskip ? &skip : nullptr));
                plane = std::move(b);
            }
            for (i64 y = 0; y < i64(gh); y++) {
                const u8 *r = plane.row(y);
                u32 *g = gi.data() + size_t(y) * size_t(gw);
                for (i64 x = 0; x < i64(gw); x++) {
                    const u32 bit = (r[x >> 3] >> (7 - (x & 7))) & 1;
                    g[x] = g[x] << 1 | (bit ^ (g[x] & 1));
                }
            }
        }
        // 6.6.5.2: draw the patterns.
        if (!c.work(cells * (u64(ph) * u64((pw + 7) / 8 + 1) + 1))) return no_work();
        for (i64 mg = 0; mg < i64(gh); mg++)
            for (i64 ng = 0; ng < i64(gw); ng++) {
                i64 x, y;
                cell_xy(mg, ng, x, y);
                if (x + pw <= 0 || x >= ri.w || y + ph <= 0 || y >= ri.h) continue;
                const u64 v = std::min<u64>(gi[size_t(mg) * size_t(gw) + size_t(ng)], npats - 1);
                compose(reg, *hp[size_t(v)], x, y, op);
            }
        return std::move(reg);
    }

    Result<Bitmap> generic_region(const Segment &s, RegionInfo &ri, bool unknown_len) {
        Bytes d = s.data;
        if (d.n < 18) return fail(Err::Corrupt, "JBIG2: generic region too short");
        const u8 f = d[17];
        const bool mmr = f & 1;
        GenParams gp;
        gp.templ = (f >> 1) & 3;
        gp.tpgdon = (f >> 3) & 1;
        if (f & 0x10) return fail(Err::Unsupported, "JBIG2: extended generic region templates");
        size_t o = 18;
        if (!mmr) {
            const size_t n = gp.templ == 0 ? 8 : 2;
            if (d.n < o + n) return fail(Err::Corrupt, "JBIG2: generic region too short");
            for (size_t i = 0; i < n; i++) gp.at[i] = i8(d[o + i]);
            o += n;
        }
        Bytes body = d.sub(o, d.n - o);
        if (unknown_len && body.n >= 6) {  // 7.2.7: the data ends with a marker (2 bytes) and a row count (4)
            const u32 rows = rd32(body.p + body.n - 4);
            if (rows < ri.h) ri.h = rows;
            body.n -= 6;
        }
        if (mmr) return generic_mmr(c, body, ri.w, ri.h);
        Mq mq;
        mq.init(body);
        if (!c.charge(kGbContexts)) return no_mem();
        std::vector<u8> cx(kGbContexts, 0);
        return generic_arith(c, mq, cx.data(), ri.w, ri.h, gp);
    }

    Result<Bitmap> refinement_region(const Segment &s, const RegionInfo &ri, const Bitmap **ref_out) {
        (void)ref_out;
        Bytes d = s.data;
        if (d.n < 18) return fail(Err::Corrupt, "JBIG2: refinement region too short");
        const u8 f = d[17];
        RefParams rp;
        rp.templ = f & 1;
        rp.tpgron = (f >> 1) & 1;
        size_t o = 18;
        if (rp.templ == 0) {
            if (d.n < o + 4) return fail(Err::Corrupt, "JBIG2: refinement region too short");
            for (size_t i = 0; i < 4; i++) rp.at[i] = i8(d[o + i]);
            o += 4;
        }
        // 7.4.7.4: the reference is the referred-to intermediate region, or the page under this region.
        Bitmap own;
        const Bitmap *ref = nullptr;
        for (u32 r : s.refs) {
            auto it = store.find(r);
            if (it != store.end() && it->second.aux) {
                ref = it->second.aux.get();
                break;
            }
        }
        if (!ref) {
            TRY(b, crop(c, page, ri.x, ri.y, ri.w, ri.h));
            own = std::move(b);
            ref = &own;
        }
        Mq mq;
        mq.init(d.sub(o, d.n - o));
        if (!c.charge(kGrContexts)) return no_mem();
        std::vector<u8> cx(kGrContexts, 0);
        return refine(c, mq, cx.data(), ri.w, ri.h, rp, *ref, 0, 0);
    }

    Result<bool> segment(const Segment &s, bool unknown_len) {
        const bool ours = s.page == 0 || !have_page || s.page == page_num;
        if (!ours || page_done) return true;
        switch (s.type) {
        case 48:
            if (!have_page && (want_page == 0 || s.page == want_page)) TRYV(page_info(s));
            return true;
        case 49:
            if (have_page && s.page == page_num) page_done = true;
            return true;
        case 50:
            if (have_page && s.page == page_num && s.data.n >= 4) {
                const i64 end = rd32(s.data.p);
                stripe_end = std::max(stripe_end, end);
                if (unknown_h) TRYV(grow_page(end + 1));
            }
            return true;
        case 0: return symbol_dict(s);
        case 16: return pattern_dict(s);
        case 53: {
            TRY(t, parse_table(c, s.data));
            Stored st;
            st.type = 53;
            st.table = std::move(t);
            store[s.num] = std::move(st);
            return true;
        }
        default: break;
        }
        const bool text = s.type == 4 || s.type == 6 || s.type == 7;
        const bool half = s.type == 20 || s.type == 22 || s.type == 23;
        const bool gen = s.type == 36 || s.type == 38 || s.type == 39;
        const bool refn = s.type == 40 || s.type == 42 || s.type == 43;
        if (!(text || half || gen || refn)) return true;  // profiles, extensions, end of file, reserved
        if (!have_page) return true;
        TRY(ri, region_info(s.data));
        Result<Bitmap> r = text ? text_region(s, ri)
                         : half ? halftone_region(s, ri)
                         : gen  ? generic_region(s, ri, unknown_len)
                                : refinement_region(s, ri, nullptr);
        if (!r) return std::unexpected(r.error());
        const bool intermediate = (s.type & 3) == 0;  // types 4, 20, 36, 40
        if (refn) {
            // A refinement of an intermediate region replaces (40) or draws and discards (42, 43) its buffer.
            for (u32 ref : s.refs) {
                auto it = store.find(ref);
                if (it != store.end() && it->second.aux) {
                    if (!intermediate) store.erase(it);
                    break;
                }
            }
        }
        if (intermediate) {
            Stored st;
            st.type = s.type;
            st.aux = std::make_shared<Bitmap>(std::move(*r));
            st.ri = ri;
            store[s.num] = std::move(st);
            return true;
        }
        return draw(*r, ri, ri.op);
    }
};

// 7.2: one segment header at d[pos...]. Returns false at the end of the data.
Result<bool> parse_header(Bytes d, size_t &pos, Segment &s, u32 &len) {
    if (pos >= d.n) return false;
    auto need = [&](size_t k) { return d.n - pos >= k; };
    if (!need(6)) return fail(Err::Corrupt, "JBIG2: truncated segment header");
    s.num = rd32(d.p + pos);
    const u8 flags = d[pos + 4];
    s.type = flags & 63;
    const bool page4 = flags & 64;
    pos += 5;
    u64 count = d[pos] >> 5;
    if (count == 7) {
        if (!need(4)) return fail(Err::Corrupt, "JBIG2: truncated segment header");
        count = rd32(d.p + pos) & 0x1FFFFFFF;
        pos += 4 + size_t((count + 8) / 8);
    } else if (count > 4) {
        return fail(Err::Corrupt, "JBIG2: bad referred-to segment count");
    } else {
        pos += 1;
    }
    const size_t rsize = s.num <= 256 ? 1 : s.num <= 65536 ? 2 : 4;
    if (pos > d.n || count > (d.n - pos) / rsize) return fail(Err::Corrupt, "JBIG2: truncated segment header");
    s.refs.clear();
    s.refs.reserve(size_t(count));
    for (u64 i = 0; i < count; i++) {
        s.refs.push_back(rsize == 1 ? d[pos] : rsize == 2 ? rd16(d.p + pos) : rd32(d.p + pos));
        pos += rsize;
    }
    if (!need(page4 ? 8 : 5)) return fail(Err::Corrupt, "JBIG2: truncated segment header");
    s.page = page4 ? rd32(d.p + pos) : d[pos];
    pos += page4 ? 4 : 1;
    len = rd32(d.p + pos);
    pos += 4;
    return true;
}

// 7.2.7: the end of an immediate generic region of unknown length: after its row count field.
size_t unknown_length(Bytes d, size_t start) {
    if (d.n - start < 18) return d.n - start;
    const bool mmr = d[start + 17] & 1;
    const size_t from = start + 18 + (mmr ? 0 : (((d[start + 17] >> 1) & 3) == 0 ? 8 : 2));
    for (size_t i = from; i + 6 <= d.n; i++) {
        if (mmr ? (d[i] == 0 && d[i + 1] == 0) : (d[i] == 0xFF && d[i + 1] == 0xAC)) return i + 6 - start;
    }
    return d.n - start;
}

// Runs every segment of one stream through the decoder. Errors other than the budget stop this stream but keep
// what was drawn.
Result<bool> run_stream(Decoder &dec, Bytes d) {
    size_t pos = 0;
    bool random_access = false;
    static const u8 kId[8] = {0x97, 0x4A, 0x42, 0x32, 0x0D, 0x0A, 0x1A, 0x0A};
    if (d.n >= 9 && std::memcmp(d.p, kId, 8) == 0) {  // a JBIG2 file (D.4)
        const u8 f = d[8];
        random_access = !(f & 1);
        pos = 9 + ((f & 2) ? 0 : 4);
    }
    auto handle = [&](const Segment &s, Bytes data, bool unknown) -> Result<bool> {
        Segment t = s;
        t.data = data;
        auto r = dec.segment(t, unknown);
        if (!r && r.error().kind == Err::Budget) return std::unexpected(r.error());
        return bool(r);
    };
    if (!random_access) {
        while (pos < d.n && !dec.page_done) {
            Segment s;
            u32 len;
            auto h = parse_header(d, pos, s, len);
            if (!h || !*h) break;
            bool unknown = false;
            size_t n;
            if (len == 0xFFFFFFFFu) {
                unknown = true;
                n = unknown_length(d, pos);
            } else {
                n = std::min<size_t>(len, d.n - pos);
            }
            TRY(ok, handle(s, d.sub(pos, n), unknown));
            (void)ok;  // a broken segment is skipped: the next ones may still draw
            pos += n;
            if (s.type == 51) break;
        }
        return true;
    }
    // D.2: all the headers, then all the data.
    std::vector<std::pair<Segment, u32>> heads;
    while (pos < d.n) {
        Segment s;
        u32 len;
        auto h = parse_header(d, pos, s, len);
        if (!h || !*h) break;
        if (!dec.c.charge(sizeof(Segment) + 16)) return no_mem();
        heads.emplace_back(std::move(s), len);
        if (heads.back().first.type == 51) break;
    }
    for (auto &[s, len] : heads) {
        if (dec.page_done) break;
        const size_t n = len == 0xFFFFFFFFu ? unknown_length(d, pos) : std::min<size_t>(len, d.n - pos);
        TRY(ok, handle(s, d.sub(pos, n), len == 0xFFFFFFFFu));
        (void)ok;
        pos += n;
    }
    return true;
}

}  // namespace

Result<std::vector<u8>> jbig2_decode(Bytes in, Bytes globals, u64 max_out, int *width, int *height, u32 page,
                                     bool file_header) {
    if (!std_tables().ok) return fail(Err::Corrupt, "JBIG2: standard Huffman tables are inconsistent");
    Decoder dec;
    dec.max_out = max_out;
    dec.want_page = page;
    dec.c.mem_left = std::min<u64>(u64(1) << 30, std::min<u64>(max_out, u64(1) << 30) * 4 + (u64(64) << 20));
    dec.c.work_left = std::min<u64>(u64(1) << 32, std::min<u64>(max_out, u64(1) << 30) * 8 * 8 + (u64(1) << 25));
    // ISO 32000 §7.4.7: a PDF stream holds the embedded organisation, never a file header (MuPDF and PDFium
    // reject one, and so does a PDF here).
    static const u8 kId[8] = {0x97, 0x4A, 0x42, 0x32, 0x0D, 0x0A, 0x1A, 0x0A};
    if (!file_header && ((in.n >= 8 && std::memcmp(in.p, kId, 8) == 0) || (globals.n >= 8 && std::memcmp(globals.p, kId, 8) == 0)))
        return fail(Err::Corrupt, "JBIG2: a file header in a PDF stream");
    if (globals.n) TRYV(run_stream(dec, globals));
    TRYV(run_stream(dec, in));
    if (!dec.have_page) return fail(Err::Corrupt, "JBIG2: no page information segment");
    if (dec.unknown_h && dec.stripe_end >= 0) {
        auto g = dec.grow_page(dec.stripe_end + 1);
        if (!g) return std::unexpected(g.error());
    }
    Bitmap &pg = dec.page;
    if (pg.d.empty()) return fail(Err::Corrupt, "JBIG2: the page is empty");
    std::vector<u8> out(pg.d.size());
    for (size_t i = 0; i < out.size(); i++) out[i] = u8(~pg.d[i]);  // PDF samples: 0 = black
    if (width) *width = pg.w;
    if (height) *height = pg.h;
    return out;
}

}  // namespace parrocha
