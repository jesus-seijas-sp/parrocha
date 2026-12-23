// CCITTFaxDecode: ITU-T T.4 (MH, MR) and T.6 (MMR) decoding into packed 1-bit rows.
#include "ccitt.hpp"

namespace parrocha {

namespace {

// ------------------------------------------------------------------------------------------ code tables

struct Code {
    const char *bits;
    i32 run;
};

// T.4 Table 2 (terminating) and Table 3 (make-up), white.
const Code kWhite[] = {
    {"00110101", 0},    {"000111", 1},      {"0111", 2},        {"1000", 3},        {"1011", 4},
    {"1100", 5},        {"1110", 6},        {"1111", 7},        {"10011", 8},       {"10100", 9},
    {"00111", 10},      {"01000", 11},      {"001000", 12},     {"000011", 13},     {"110100", 14},
    {"110101", 15},     {"101010", 16},     {"101011", 17},     {"0100111", 18},    {"0001100", 19},
    {"0001000", 20},    {"0010111", 21},    {"0000011", 22},    {"0000100", 23},    {"0101000", 24},
    {"0101011", 25},    {"0010011", 26},    {"0100100", 27},    {"0011000", 28},    {"00000010", 29},
    {"00000011", 30},   {"00011010", 31},   {"00011011", 32},   {"00010010", 33},   {"00010011", 34},
    {"00010100", 35},   {"00010101", 36},   {"00010110", 37},   {"00010111", 38},   {"00101000", 39},
    {"00101001", 40},   {"00101010", 41},   {"00101011", 42},   {"00101100", 43},   {"00101101", 44},
    {"00000100", 45},   {"00000101", 46},   {"00001010", 47},   {"00001011", 48},   {"01010010", 49},
    {"01010011", 50},   {"01010100", 51},   {"01010101", 52},   {"00100100", 53},   {"00100101", 54},
    {"01011000", 55},   {"01011001", 56},   {"01011010", 57},   {"01011011", 58},   {"01001010", 59},
    {"01001011", 60},   {"00110010", 61},   {"00110011", 62},   {"00110100", 63},
    {"11011", 64},      {"10010", 128},     {"010111", 192},    {"0110111", 256},   {"00110110", 320},
    {"00110111", 384},  {"01100100", 448},  {"01100101", 512},  {"01101000", 576},  {"01100111", 640},
    {"011001100", 704}, {"011001101", 768}, {"011010010", 832}, {"011010011", 896}, {"011010100", 960},
    {"011010101", 1024}, {"011010110", 1088}, {"011010111", 1152}, {"011011000", 1216},
    {"011011001", 1280}, {"011011010", 1344}, {"011011011", 1408}, {"010011000", 1472},
    {"010011001", 1536}, {"010011010", 1600}, {"011000", 1664},   {"010011011", 1728},
};

// T.4 Table 2 and Table 3, black.
const Code kBlack[] = {
    {"0000110111", 0},     {"010", 1},            {"11", 2},             {"10", 3},
    {"011", 4},            {"0011", 5},           {"0010", 6},           {"00011", 7},
    {"000101", 8},         {"000100", 9},         {"0000100", 10},       {"0000101", 11},
    {"0000111", 12},       {"00000100", 13},      {"00000111", 14},      {"000011000", 15},
    {"0000010111", 16},    {"0000011000", 17},    {"0000001000", 18},    {"00001100111", 19},
    {"00001101000", 20},   {"00001101100", 21},   {"00000110111", 22},   {"00000101000", 23},
    {"00000010111", 24},   {"00000011000", 25},   {"000011001010", 26},  {"000011001011", 27},
    {"000011001100", 28},  {"000011001101", 29},  {"000001101000", 30},  {"000001101001", 31},
    {"000001101010", 32},  {"000001101011", 33},  {"000011010010", 34},  {"000011010011", 35},
    {"000011010100", 36},  {"000011010101", 37},  {"000011010110", 38},  {"000011010111", 39},
    {"000001101100", 40},  {"000001101101", 41},  {"000011011010", 42},  {"000011011011", 43},
    {"000001010100", 44},  {"000001010101", 45},  {"000001010110", 46},  {"000001010111", 47},
    {"000001100100", 48},  {"000001100101", 49},  {"000001010010", 50},  {"000001010011", 51},
    {"000000100100", 52},  {"000000110111", 53},  {"000000111000", 54},  {"000000100111", 55},
    {"000000101000", 56},  {"000001011000", 57},  {"000001011001", 58},  {"000000101011", 59},
    {"000000101100", 60},  {"000001011010", 61},  {"000001100110", 62},  {"000001100111", 63},
    {"0000001111", 64},    {"000011001000", 128}, {"000011001001", 192}, {"000001011011", 256},
    {"000000110011", 320}, {"000000110100", 384}, {"000000110101", 448}, {"0000001101100", 512},
    {"0000001101101", 576}, {"0000001001010", 640}, {"0000001001011", 704}, {"0000001001100", 768},
    {"0000001001101", 832}, {"0000001110010", 896}, {"0000001110011", 960}, {"0000001110100", 1024},
    {"0000001110101", 1088}, {"0000001110110", 1152}, {"0000001110111", 1216}, {"0000001010010", 1280},
    {"0000001010011", 1344}, {"0000001010100", 1408}, {"0000001010101", 1472}, {"0000001011010", 1536},
    {"0000001011011", 1600}, {"0000001100100", 1664}, {"0000001100101", 1728},
};

// T.4 Table 3a: extended make-up codes, shared by both colors.
const Code kExtended[] = {
    {"00000001000", 1792},  {"00000001100", 1856},  {"00000001101", 1920},  {"000000010010", 1984},
    {"000000010011", 2048}, {"000000010100", 2112}, {"000000010101", 2176}, {"000000010110", 2240},
    {"000000010111", 2304}, {"000000011100", 2368}, {"000000011101", 2432}, {"000000011110", 2496},
    {"000000011111", 2560},
};

constexpr int kLookBits = 13;   // longest run code
constexpr i32 kEolRun = -2;     // 000000000001
constexpr i32 kBadRun = -1;

// 2-D mode codes (T.4 Table 4).
enum Mode : i32 { M_P, M_H, M_V0, M_VR1, M_VR2, M_VR3, M_VL1, M_VL2, M_VL3, M_EXT, M_EOL, M_BAD };
const Code kModes[] = {
    {"0001", M_P},    {"001", M_H},      {"1", M_V0},       {"011", M_VR1},    {"000011", M_VR2},
    {"0000011", M_VR3}, {"010", M_VL1},  {"000010", M_VL2}, {"0000010", M_VL3}, {"0000001", M_EXT},
};
constexpr int kModeBits = 7;

struct Entry {
    int16_t run;  // run length, or kEolRun / kBadRun (mode tables: Mode)
    u8 len;   // code length in bits; 0 = no code
};

struct Tables {
    Entry white[1 << kLookBits];
    Entry black[1 << kLookBits];
    Entry mode[1 << kModeBits];
    bool ok = true;  // every code was placed without colliding with another (prefix-free)
};

void place(Entry *t, int bits, const char *code, i32 run, bool &ok) {
    int len = int(std::strlen(code));
    u32 v = 0;
    for (int i = 0; i < len; i++) v = v << 1 | u32(code[i] == '1');
    u32 lo = v << (bits - len), n = 1u << (bits - len);
    for (u32 i = 0; i < n; i++) {
        if (t[lo + i].len) ok = false;
        t[lo + i] = Entry{int16_t(run), u8(len)};
    }
}

Tables build_tables() {
    Tables t{};
    for (auto &e : t.white) e = Entry{int16_t(kBadRun), 0};
    for (auto &e : t.black) e = Entry{int16_t(kBadRun), 0};
    for (auto &e : t.mode) e = Entry{int16_t(M_BAD), 0};
    for (const Code &c : kWhite) place(t.white, kLookBits, c.bits, c.run, t.ok);
    for (const Code &c : kBlack) place(t.black, kLookBits, c.bits, c.run, t.ok);
    for (const Code &c : kExtended) {
        place(t.white, kLookBits, c.bits, c.run, t.ok);
        place(t.black, kLookBits, c.bits, c.run, t.ok);
    }
    place(t.white, kLookBits, "000000000001", kEolRun, t.ok);
    place(t.black, kLookBits, "000000000001", kEolRun, t.ok);
    for (const Code &c : kModes) place(t.mode, kModeBits, c.bits, c.run, t.ok);
    return t;
}

const Tables &tables() {
    static const Tables t = build_tables();
    return t;
}

// ------------------------------------------------------------------------------------------ bit reader

// MSB-first; bits past the end read as 0 (no T.4/T.6 code is all zeros, so that never decodes as data).
struct BitReader {
    const u8 *p;
    u64 nbits;
    u64 pos = 0;

    bool at_end() const { return pos >= nbits; }
    u32 peek(int n) const {  // n <= 24
        u64 byte = pos >> 3;
        u32 w = 0;
        for (int i = 0; i < 4; i++) {
            u64 b = byte + u64(i);
            w = w << 8 | (b < (nbits >> 3) ? p[b] : 0u);
        }
        return (w << (pos & 7)) >> (32 - n);
    }
    void skip(int n) { pos += u64(n); }
    void align() { pos = (pos + 7) & ~u64(7); }
};

// Reads one run (make-up codes + a terminating code). Returns kBadRun / kEolRun on failure.
i32 read_run(BitReader &br, const Entry *t) {
    i32 total = 0;
    for (int guard = 0; guard < 64; guard++) {  // a line is at most a few dozen make-up codes long
        if (br.at_end()) return kBadRun;
        const Entry &e = t[br.peek(kLookBits)];
        if (!e.len) return kBadRun;
        br.skip(e.len);
        if (e.run < 0) return e.run;
        total += e.run;
        if (e.run < 64) return total;
        if (total > (1 << 24)) return kBadRun;
    }
    return kBadRun;
}

// ------------------------------------------------------------------------------------------ decoder

struct Decoder {
    BitReader br;
    const CcittParams &prm;
    int cols;
    // Changing elements (T.4 §4.2.1.3.1): positions where the color flips, starting from white; only those
    // < cols are stored, followed by sentinels at cols.
    std::vector<int> ref, cur;

    enum Status { Ok, Eofb, Broken };

    void push_change(int a) {
        if (a < cols) cur.push_back(a);
    }
    void finish_ref() {
        ref.swap(cur);
        ref.push_back(cols);
        ref.push_back(cols);
        ref.push_back(cols);
    }

    // One 1-D (MH) coded row into cur.
    Status row_1d() {
        const Tables &T = tables();
        int a0 = 0;
        bool black = false;
        while (a0 < cols) {
            i32 run = read_run(br, black ? T.black : T.white);
            if (run < 0) return Broken;
            a0 = int(std::min<i64>(i64(a0) + run, cols));
            push_change(a0);
            black = !black;
        }
        return Ok;
    }

    // One 2-D (MR / MMR) coded row into cur, against ref.
    Status row_2d() {
        const Tables &T = tables();
        int a0 = -1;
        bool black = false;
        size_t ri = 0;  // first index with ref[ri] > a0
        size_t guard = 0;
        while (a0 < cols) {
            if (++guard > size_t(cols) * 2 + 64) return Broken;  // zero-length codes repeated forever
            while (ref[ri] <= a0 && ri + 3 < ref.size()) ri++;
            // b1: first change > a0 of the opposite color; even indexes are white->black changes.
            size_t i = ri;
            if ((i & 1) != size_t(black) && i + 2 < ref.size()) i++;
            int b1 = ref[i], b2 = ref[i + 1 < ref.size() ? i + 1 : i];
            if (br.at_end()) return Broken;
            u32 look = br.peek(kModeBits);
            Entry e = T.mode[look];
            if (!e.len) {
                // seven zero bits: EOL (000000000001) or garbage
                if (br.peek(12) == 1) {
                    br.skip(12);
                    return a0 < 0 && cur.empty() ? Eofb : Broken;
                }
                return Broken;
            }
            br.skip(e.len);
            int start = a0 < 0 ? 0 : a0;
            switch (e.run) {
            case M_P: a0 = b2; break;
            case M_H: {
                i32 r1 = read_run(br, black ? T.black : T.white);
                if (r1 < 0) return Broken;
                i32 r2 = read_run(br, black ? T.white : T.black);
                if (r2 < 0) return Broken;
                int a1 = int(std::min<i64>(i64(start) + r1, cols));
                int a2 = int(std::min<i64>(i64(a1) + r2, cols));
                push_change(a1);
                push_change(a2);
                a0 = a2;
                break;
            }
            case M_V0: case M_VR1: case M_VR2: case M_VR3: case M_VL1: case M_VL2: case M_VL3: {
                static const int delta[] = {0, 0, 0, 1, 2, 3, -1, -2, -3};
                int a1 = b1 + delta[e.run];
                if (a1 < start) a1 = start;  // broken data: keep changes monotone
                if (a1 > cols) a1 = cols;
                push_change(a1);
                a0 = a1;
                black = !black;
                break;
            }
            default: return Broken;  // uncompressed-mode extension: not supported
            }
            if (cur.size() > size_t(cols) + 4) return Broken;
        }
        return Ok;
    }

    // Writes cur as one packed row; white is bit 1 unless BlackIs1.
    void emit(std::vector<u8> &out, size_t stride) {
        size_t base = out.size();
        u8 white = prm.black_is_1 ? 0x00 : 0xFF, blk = u8(~white);
        out.resize(base + stride, white);
        u8 *row = out.data() + base;
        for (size_t j = 0; j < cur.size(); j += 2) {
            int x0 = cur[j], x1 = j + 1 < cur.size() ? cur[j + 1] : cols;
            if (x1 > cols) x1 = cols;
            if (x0 < 0) x0 = 0;
            if (x0 >= x1) continue;
            // fill [x0, x1) with black
            int b0 = x0 >> 3, b1 = (x1 - 1) >> 3;
            u8 m0 = u8(0xFF >> (x0 & 7)), m1 = u8(0xFF << (7 - ((x1 - 1) & 7)));
            if (b0 == b1) {
                u8 m = m0 & m1;
                row[b0] = u8((row[b0] & ~m) | (blk & m));
            } else {
                row[b0] = u8((row[b0] & ~m0) | (blk & m0));
                if (b1 > b0 + 1) std::memset(row + b0 + 1, blk, size_t(b1 - b0 - 1));
                row[b1] = u8((row[b1] & ~m1) | (blk & m1));
            }
        }
    }

    // Skips zero fill bits; true if an EOL follows them (the reader is left after it). Otherwise the reader
    // is left where it was.
    bool eol_after_fill() {
        u64 save = br.pos;
        while (!br.at_end() && br.peek(12) == 0) br.skip(1);
        if (!br.at_end() && br.peek(12) == 1) {
            br.skip(12);
            return true;
        }
        br.pos = save;
        return false;
    }
};

}  // namespace

Result<std::vector<u8>> ccitt_decode(Bytes in, const CcittParams &p, u64 max_out, size_t *bits_used) {
    if (!tables().ok) return fail(Err::Corrupt, "CCITT code tables are not prefix-free");
    if (p.columns < 1 || p.columns > (1 << 24)) return fail(Err::Range, "CCITT Columns out of range");
    if (p.rows < 0) return fail(Err::Range, "CCITT Rows out of range");
    size_t stride = (size_t(p.columns) + 7) / 8;
    if (stride > max_out) return fail(Err::Budget, "CCITT row exceeds the budget");
    u64 total;
    if (p.rows > 0 && (!mul_ok(u64(p.rows), stride, &total) || total > max_out))
        return fail(Err::Budget, "CCITT image exceeds the budget");

    Decoder d{BitReader{in.p, u64(in.n) * 8}, p, p.columns, {}, {}};
    d.finish_ref();  // imaginary all-white reference line above the first row
    std::vector<u8> out;
    if (p.rows > 0) out.reserve(size_t(p.rows) * stride);
    bool resync = false;  // the previous row broke: with EndOfLine, look for the next EOL
    for (u64 row = 0; p.rows == 0 || row < u64(p.rows); row++) {
        if (out.size() + stride > max_out) break;
        if (p.encoded_byte_align) d.br.align();
        bool got_eol = false;
        if (resync) {
            while (!d.br.at_end() && d.br.peek(12) != 1) d.br.skip(1);
        }
        while (!d.br.at_end() && d.br.peek(12) == 0) d.br.skip(1);  // fill bits
        if (!d.br.at_end() && d.br.peek(12) == 1) {
            d.br.skip(12);
            got_eol = true;
        }
        if (d.br.at_end()) break;
        bool two_d = p.k < 0;
        if (p.k > 0) {
            two_d = d.br.peek(1) == 0;  // tag bit: 1 = next row is 1-D
            d.br.skip(1);
        }
        // EOFB (EOL EOL) or RTC (6 x EOL[+1]): end of data
        if (got_eol && d.eol_after_fill()) break;
        d.cur.clear();
        Decoder::Status s = two_d ? d.row_2d() : d.row_1d();
        if (s == Decoder::Eofb) break;
        if (s == Decoder::Broken) {
            // Keep what this row decoded (its remaining pixels take the current color), then stop unless
            // rows are delimited by EOLs we can resynchronize on.
            bool can_resync = p.end_of_line && p.k >= 0 && !d.br.at_end();
            if (!d.cur.empty() || can_resync) {
                d.emit(out, stride);
                d.finish_ref();
            }
            if (!can_resync) break;
            resync = true;
            continue;
        }
        resync = false;
        d.emit(out, stride);
        d.finish_ref();
    }
    if (bits_used) *bits_used = size_t(std::min<u64>(d.br.pos, d.br.nbits));
    if (out.empty()) return fail(Err::Corrupt, "CCITT data decodes to no rows");
    return out;
}

}  // namespace parrocha
