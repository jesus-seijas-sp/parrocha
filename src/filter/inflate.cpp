// Inflate: 64-bit bit buffer, 10-bit primary lookup tables with a canonical slow path for longer codes.
// Sequential; the parallel speculative variant for huge streams is milestone M4.
#include "inflate.hpp"

#include <sys/mman.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <condition_variable>
#include <thread>
#include <mutex>
#include <atomic>
#include <map>
#include <memory>
#include <unordered_map>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace parrocha {
namespace {

constexpr int LUT = 12;

struct Huff {
    // Primary table: entry = (symbol << 4) | length, length 0 = not in table (longer code).
    u16 fast[1 << LUT];
    u16 count[16];
    u16 symbol[320];
    static_assert(LUT <= 12, "entry packs symbol << 4 | length");
    bool build(const u8 *lens, int n) {
        std::fill(std::begin(count), std::end(count), u16(0));
        for (int i = 0; i < n; i++) count[lens[i]]++;
        count[0] = 0;
        int left = 1;
        for (int len = 1; len < 16; len++) {
            left <<= 1;
            left -= count[len];
            if (left < 0) return false;  // over-subscribed
        }
        u16 offs[16];
        offs[1] = 0;
        for (int len = 1; len < 15; len++) offs[len + 1] = u16(offs[len] + count[len]);
        for (int i = 0; i < n; i++)
            if (lens[i]) symbol[offs[lens[i]]++] = u16(i);
        // Fill the fast table with bit-reversed codes. With every code at most m <= LUT bits long the table has
        // period 2^m: fill [0, 2^m), then copy it up (small tables, such as the code-length one, are the norm).
        int maxlen = 0;
        for (int len = 1; len < 16; len++)
            if (count[len]) maxlen = len;
        const int span = maxlen <= LUT ? 1 << std::max(maxlen, 1) : 1 << LUT;
        std::fill(fast, fast + span, u16(0));
        int code = 0, k = 0;
        for (int len = 1; len < 16; len++) {
            for (int c = 0; c < count[len]; c++, k++, code++) {
                if (len <= LUT) {
                    int rev = 0;
                    for (int b = 0; b < len; b++) rev |= ((code >> b) & 1) << (len - 1 - b);
                    for (int f = rev; f < span; f += 1 << len) fast[f] = u16((symbol[k] << 4) | len);
                }
            }
            code <<= 1;
        }
        for (int have = span; have < (1 << LUT); have *= 2) std::memcpy(fast + have, fast, size_t(have) * sizeof(u16));
        return true;
    }
};

struct Bits {
    const u8 *p, *end;
    u64 buf = 0;
    int cnt = 0;
    u64 overrun = 0;  // zero bytes fed past the end
    void refill() {
        if (end - p >= 8) {  // branch-light refill: OR in 8 bytes, keep the whole ones (bits above cnt repeat)
            u64 v;
            std::memcpy(&v, p, 8);
            buf |= v << cnt;
            p += (63 - cnt) >> 3;
            cnt |= 56;
            return;
        }
        while (cnt <= 56) {
            u64 b;
            if (p < end) b = *p++;
            else { b = 0; overrun++; }
            buf |= b << cnt;
            cnt += 8;
        }
    }
    u32 peek(int n) { return u32(buf & ((u64(1) << n) - 1)); }
    void drop(int n) { buf >>= n; cnt -= n; }
    u32 get(int n) {
        if (n == 0) return 0;
        if (cnt < n) refill();
        u32 v = peek(n);
        drop(n);
        return v;
    }
    bool over() const { return overrun > 8; }
};

thread_local u64 g_slow_codes = 0;
constexpr bool kSymStats = false;
thread_local u64 g_blocks = 0;
std::atomic<u64> a_blocks{0};
thread_local u64 g_lits = 0, g_matches = 0, g_mlen = 0, g_short = 0;
std::atomic<u64> a_lits{0}, a_matches{0}, a_mlen{0}, a_short{0};
std::atomic<u64> g_slow_total{0};
[[gnu::noinline]] int decode_slow(Bits &br, const Huff &h);
// Table lookup inlined at every call site; codes longer than the table go to decode_slow.
[[gnu::always_inline]] inline int decode(Bits &br, const Huff &h) {
    if (br.cnt < 16) br.refill();
    u16 e = h.fast[br.peek(LUT)];
    if (e & 15) [[likely]] {
        br.drop(e & 15);
        return e >> 4;
    }
    return decode_slow(br, h);
}
int decode_slow(Bits &br, const Huff &h) {
    g_slow_codes++;
    // Slow canonical decode (codes longer than LUT bits).
    int code = 0, first = 0, index = 0;
    for (int len = 1; len < 16; len++) {
        code |= int(br.get(1));
        int count = h.count[len];
        if (code - count < first) return h.symbol[index + (code - first)];
        index += count;
        first += count;
        first <<= 1;
        code <<= 1;
    }
    return -1;
}

const u16 LBASE[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
                       35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
const u8 LEXT[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
const u16 DBASE[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
                       257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
const u8 DEXT[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};

// Packed tables for inflate's fast loop, built from a Huff's primary table (one per block). An entry gives
// everything a symbol needs with no second lookup: bits 0-7 the bits to consume (code + extra), 8-11 the code
// length (where the extra bits start), 16-31 the value (literal byte, or length / distance base). Bit 15 marks a
// literal; 0 marks a code longer than the table, the end of the block or an invalid symbol (the slow path).
struct PackedTables {
    u32 lit[1 << LUT], dist[1 << LUT];
    void build(const Huff &L, const Huff &D) {
        for (u32 i = 0; i < (1u << LUT); i++) {
            const u16 e = L.fast[i];
            const u32 l = e & 15, sym = e >> 4;
            u32 v = 0;
            if (l) {
                if (sym < 256) v = sym << 16 | 1u << 15 | l;
                else if (sym >= 257 && sym < 286) v = u32(LBASE[sym - 257]) << 16 | l << 8 | (l + LEXT[sym - 257]);
            }
            lit[i] = v;
            const u16 f = D.fast[i];
            const u32 dl = f & 15, ds = f >> 4;
            dist[i] = dl && ds < 30 ? u32(DBASE[ds]) << 16 | dl << 8 | (dl + DEXT[ds]) : 0;
        }
    }
};

}  // namespace

InflateResult inflate(Bytes in, u64 max_out, u64 size_hint, const std::function<void(const u8 *, size_t)> *sink,
                      std::vector<u8> *reuse) {
    InflateResult res;
    auto &out = res.out;
    if (reuse && !sink) {
        out = std::move(*reuse);
        reuse->clear();
        out.resize(out.capacity());  // already-resident memory: only the part never used before is zeroed
    }
    constexpr size_t WIN = 32768, CHUNK = size_t(8) << 20;
    // out is the physical buffer (never shrunk while decoding); op is the logical length.
    size_t op = 0;
    struct Fin {  // on exit: deliver the rest (streaming) or trim to the logical length
        std::vector<u8> &out;
        size_t &op;
        const std::function<void(const u8 *, size_t)> *sink;
        ~Fin() {
            if (sink) {
                if (op) (*sink)(out.data(), op);
                out.clear();
                out.shrink_to_fit();
            } else {
                out.resize(op);
            }
        }
    } fin{out, op, sink};
    if (sink) max_out = ~u64(0);
    {
        size_t init = sink ? CHUNK + WIN + 65536 : size_t(std::min<u64>(size_hint ? size_hint : in.n * 4, max_out)) + 65536;
        if (out.size() < init) out.resize(init);
    }
    // room(): guarantees out.size() >= op + 300, delivering to the sink or growing.
    auto room = [&] {
        if (op + 300 <= out.size()) return;
        if (sink && op >= CHUNK + WIN) {
            size_t n = op - WIN;
            (*sink)(out.data(), n);
            std::memmove(out.data(), out.data() + n, WIN);
            op = WIN;
        } else {
            out.resize(std::max(out.size() * 2, op + 65536));
        }
    };
    size_t start = 0;
    if (in.n >= 2) {
        u8 cmf = in.p[0], flg = in.p[1];
        if ((cmf & 15) == 8 && (cmf >> 4) <= 7 && ((cmf << 8) | flg) % 31 == 0) start = (flg & 0x20) ? 6 : 2;
    }
    Bits br{in.p + std::min(start, in.n), in.p + in.n};
    Huff lit, dist;
    static Huff fixed_lit, fixed_dist;
    static bool fixed_ready = [] {
        u8 l[288];
        for (int i = 0; i < 144; i++) l[i] = 8;
        for (int i = 144; i < 256; i++) l[i] = 9;
        for (int i = 256; i < 280; i++) l[i] = 7;
        for (int i = 280; i < 288; i++) l[i] = 8;
        fixed_lit.build(l, 288);
        u8 d[30];
        std::fill(d, d + 30, u8(5));
        fixed_dist.build(d, 30);
        return true;
    }();
    (void)fixed_ready;
    static const PackedTables fixed_packed = [] { PackedTables t; t.build(fixed_lit, fixed_dist); return t; }();

    for (;;) {
        if (br.over()) return res;
        u32 final = br.get(1);
        u32 type = br.get(2);
        if (type == 0) {
            // Stored: align to byte, LEN, NLEN.
            br.drop(br.cnt & 7);
            u32 len = br.get(16), nlen = br.get(16);
            if ((len ^ 0xffff) != nlen) return res;
            for (u32 i = 0; i < len; i++) {
                if (br.over()) return res;
                if (op >= max_out) { res.capped = true; return res; }
                room();
                out[op++] = u8(br.get(8));
            }
        } else if (type == 1 || type == 2) {
            const Huff *L = &fixed_lit, *D = &fixed_dist;
            if (type == 2) {
                int hlit = int(br.get(5)) + 257, hdist = int(br.get(5)) + 1, hclen = int(br.get(4)) + 4;
                static const u8 ord[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
                u8 cl[19] = {};
                for (int i = 0; i < hclen; i++) cl[ord[i]] = u8(br.get(3));
                Huff clh;
                if (!clh.build(cl, 19)) return res;
                u8 lens[320] = {};
                int n = 0;
                while (n < hlit + hdist) {
                    int sym = decode(br, clh);
                    if (sym < 0 || br.over()) return res;
                    if (sym < 16) lens[n++] = u8(sym);
                    else {
                        int rep, val = 0;
                        if (sym == 16) {
                            if (n == 0) return res;
                            val = lens[n - 1];
                            rep = 3 + int(br.get(2));
                        } else if (sym == 17) rep = 3 + int(br.get(3));
                        else rep = 11 + int(br.get(7));
                        if (n + rep > hlit + hdist) return res;
                        while (rep--) lens[n++] = u8(val);
                    }
                }
                if (!lit.build(lens, hlit) || !dist.build(lens + hlit, hdist)) return res;
                L = &lit;
                D = &dist;
            }
            static const bool no_fast = getenv("PARROCHA_NOFASTINFLATE") != nullptr;
            PackedTables dynp;
            const PackedTables *P = &fixed_packed;
            if (!no_fast && type == 2) {
                dynp.build(lit, dist);
                P = &dynp;
            }
            for (;;) {
                room();
                // Fast loop: the decoder state in locals. Bytes are stored through a u8 pointer, which may alias
                // anything, so state kept in memory (op, the buffer, the bit reader) would be reloaded after every
                // store. Runs while 16 input bytes and 300 output bytes remain, and hands codes longer than the
                // table and the end of the block to the symbol-by-symbol code below.
                if (!no_fast) {
                    u8 *const ob = out.data();
                    const size_t olim = std::min<size_t>(out.size(), size_t(std::min<u64>(max_out, ~size_t(0))));
                    size_t o = op;
                    u64 buf = br.buf;
                    int cnt = br.cnt;
                    const u8 *ip = br.p;
                    const u8 *const iend = br.end;
                    const u32 *const lt = P->lit, *const dt = P->dist;
                    constexpr u64 MASK = (u64(1) << LUT) - 1;
                    bool bad = false;
                    while (iend - ip >= 16 && o + 300 <= olim) {
                        if (cnt < 48) {  // branch-light refill (Bits::refill)
                            u64 v;
                            std::memcpy(&v, ip, 8);
                            buf |= v << cnt;
                            ip += (63 - cnt) >> 3;
                            cnt |= 56;
                        }
                        u32 e = lt[buf & MASK];
                        if (e & (1u << 15)) {  // literal; up to three more: 4 x LUT bits fit in the 48
                            buf >>= (e & 0xff);
                            cnt -= int(e & 0xff);
                            ob[o++] = u8(e >> 16);
                            e = lt[buf & MASK];
                            if (e & (1u << 15)) {
                                buf >>= (e & 0xff);
                                cnt -= int(e & 0xff);
                                ob[o++] = u8(e >> 16);
                                e = lt[buf & MASK];
                                if (e & (1u << 15)) {
                                    buf >>= (e & 0xff);
                                    cnt -= int(e & 0xff);
                                    ob[o++] = u8(e >> 16);
                                    e = lt[buf & MASK];
                                    if (e & (1u << 15)) {
                                        buf >>= (e & 0xff);
                                        cnt -= int(e & 0xff);
                                        ob[o++] = u8(e >> 16);
                                    }
                                }
                            }
                            continue;
                        }
                        if (!e) break;  // longer code, end of block or invalid: below
                        // Length (<= 20 bits with its extra) then distance (<= 25 bits): 45 of the >= 48 loaded.
                        // A distance code longer than the table goes below, before anything is consumed.
                        const u32 lt_bits = e & 0xff;
                        const u64 rest = buf >> lt_bits;
                        const u32 de = dt[rest & MASK];
                        if (!de) break;
                        const u32 len = (e >> 16) + u32((buf & ((u64(1) << lt_bits) - 1)) >> ((e >> 8) & 15));
                        const u32 dbits = de & 0xff;
                        const u32 d = (de >> 16) + u32((rest & ((u64(1) << dbits) - 1)) >> ((de >> 8) & 15));
                        buf = rest >> dbits;
                        cnt -= int(lt_bits + dbits);
                        if (d > o) { bad = true; break; }
                        // Refill before the copy (its loads do not depend on the copy, so they overlap it).
                        if (cnt < 48) {
                            u64 v;
                            std::memcpy(&v, ip, 8);
                            buf |= v << cnt;
                            ip += (63 - cnt) >> 3;
                            cnt |= 56;
                        }
                        u8 *dst = ob + o;
                        const u8 *src = dst - d;
                        if (d >= 16) for (u32 i = 0; i < len; i += 16) std::memcpy(dst + i, src + i, 16);
                        else if (d == 1) std::memset(dst, src[0], len);
                        else if (d >= 8) for (u32 i = 0; i < len; i += 8) std::memcpy(dst + i, src + i, 8);
                        else for (u32 i = 0; i < len; i++) dst[i] = src[i];
                        o += len;
                    }
                    op = o;
                    br.buf = buf;
                    br.cnt = cnt;
                    br.p = ip;
                    if (bad) return res;
                    room();
                }
                int sym = decode(br, *L);
                if (sym < 0 || br.over()) return res;
                if (sym < 256) {
                    if (op >= max_out) { res.capped = true; return res; }
                    out[op++] = u8(sym);
                } else if (sym == 256) {
                    break;
                } else {
                    sym -= 257;
                    if (sym >= 29) return res;
                    u32 len = LBASE[sym] + br.get(LEXT[sym]);
                    int ds = decode(br, *D);
                    if (ds < 0 || ds >= 30) return res;
                    u32 d = DBASE[ds] + br.get(DEXT[ds]);
                    if (d > op) return res;
                    if (op + len > max_out) { res.capped = true; return res; }
                    u8 *o = out.data() + op;
                    const u8 *src = o - d;
                    // Fixed-size chunks (inlined loads and stores; a variable-length memcpy is a library call per
                    // match). They may write up to 15 bytes past op + len: room() keeps 300 bytes free.
                    if (d >= 16) for (u32 i = 0; i < len; i += 16) std::memcpy(o + i, src + i, 16);
                    else if (d == 1) std::memset(o, src[0], len);
                    else if (d >= 8) for (u32 i = 0; i < len; i += 8) std::memcpy(o + i, src + i, 8);
                    else for (u32 i = 0; i < len; i++) o[i] = src[i];  // overlapping copy
                    op += len;
                }
            }
        } else {
            return res;  // reserved block type
        }
        if (final) {
            res.complete = true;
            return res;
        }
    }
}

// ------------------------------------------------------------------------------------ parallel inflate

namespace {

struct FixedTables {
    Huff lit, dist;
    FixedTables() {
        u8 l[288];
        for (int i = 0; i < 144; i++) l[i] = 8;
        for (int i = 144; i < 256; i++) l[i] = 9;
        for (int i = 256; i < 280; i++) l[i] = 7;
        for (int i = 280; i < 288; i++) l[i] = 8;
        lit.build(l, 288);
        u8 d[30];
        std::fill(d, d + 30, u8(5));
        dist.build(d, 30);
    }
};
const FixedTables &fixed_tables() {
    static FixedTables f;
    return f;
}

bool complete_code(const u8 *lens, int n, bool allow_single) {
    int count[16] = {};
    for (int i = 0; i < n; i++) count[lens[i]]++;
    count[0] = 0;
    int left = 1, used = 0;
    for (int len = 1; len < 16; len++) {
        left <<= 1;
        left -= count[len];
        if (left < 0) return false;
        used += count[len];
    }
    return left == 0 || (allow_single && used == 1 && count[1] == 1);
}

// Dynamic block header after BFINAL/BTYPE. strict (boundary probing): ranges and complete codes required.
bool read_dynamic(Bits &br, Huff &lit, Huff &dist, bool strict) {
    int hlit = int(br.get(5)) + 257, hdist = int(br.get(5)) + 1, hclen = int(br.get(4)) + 4;
    if (strict && (hlit > 286 || hdist > 30)) return false;
    static const u8 ord[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
    u8 cl[19] = {};
    for (int i = 0; i < hclen; i++) cl[ord[i]] = u8(br.get(3));
    if (strict && !complete_code(cl, 19, false)) return false;
    // Strict (boundary probing, at every candidate bit): the code-length code is complete and at most 7 bits
    // long, so a 128-entry table gives what decode() would, without building the full table each time.
    u16 cl7[128];
    if (strict) {
        u16 cnt[8] = {}, offs[8] = {};
        for (int i = 0; i < 19; i++) cnt[cl[i]]++;
        cnt[0] = 0;
        for (int len = 1; len < 7; len++) offs[len + 1] = u16(offs[len] + cnt[len]);
        u16 sym[19];
        for (int i = 0; i < 19; i++)
            if (cl[i]) sym[offs[cl[i]]++] = u16(i);
        int code = 0, k = 0;
        for (int len = 1; len < 8; len++) {
            for (int c = 0; c < cnt[len]; c++, k++, code++) {
                int rev = 0;
                for (int b = 0; b < len; b++) rev |= ((code >> b) & 1) << (len - 1 - b);
                for (int f = rev; f < 128; f += 1 << len) cl7[f] = u16((sym[k] << 4) | len);
            }
            code <<= 1;
        }
    }
    Huff clh;
    if (!strict && !clh.build(cl, 19)) return false;
    u8 lens[320] = {};
    int n = 0;
    while (n < hlit + hdist) {
        int sym;
        if (strict) {
            if (br.cnt < 16) br.refill();
            const u16 e = cl7[br.peek(7)];
            br.drop(e & 15);
            sym = e >> 4;
        } else {
            sym = decode(br, clh);
        }
        if (sym < 0 || br.over()) return false;
        if (sym < 16) lens[n++] = u8(sym);
        else {
            int rep, val = 0;
            if (sym == 16) {
                if (n == 0) return false;
                val = lens[n - 1];
                rep = 3 + int(br.get(2));
            } else if (sym == 17) rep = 3 + int(br.get(3));
            else rep = 11 + int(br.get(7));
            if (n + rep > hlit + hdist) return false;
            while (rep--) lens[n++] = u8(val);
        }
    }
    if (strict && (lens[256] == 0 || !complete_code(lens, hlit, false) || !complete_code(lens + hlit, hdist, true)))
        return false;
    return lit.build(lens, hlit) && dist.build(lens + hlit, hdist);
}

Bits bits_at(Bytes in, u64 bit) {
    Bits br{in.p + bit / 8, in.p + in.n};
    br.refill();
    br.drop(int(bit & 7));
    return br;
}
u64 bitpos(const Bits &br, const u8 *base) { return u64(br.p - base) * 8 - u64(br.cnt); }

// Decodes blocks into out[op...] (T = u8 bytes, or u16 where 256+k marks window entry k). room() keeps
// op + 300 entries available and returns the (possibly moved) buffer. Returns 1: final block done; 2: at a block boundary == stop; 3: boundary past
// stop; 0: corrupt.
// clean_check (u16 only): at block boundaries, at most once per 512 KiB of output, return 4 when the last
// 32 KiB hold no markers: from there on the output no longer depends on the unknown window.
template <class T, class R>
int run_blocks(Bits &br, const u8 *base, u64 stop, T *out, size_t &op, R &&room, bool clean_check = false) {
    Huff lit, dist;
    const FixedTables &ft = fixed_tables();
    size_t next_check = op + (size_t(512) << 10);
    for (;;) {
        u64 bp = bitpos(br, base);
        if (bp >= stop) return bp == stop ? 2 : 3;
        if constexpr (sizeof(T) == 2) {
            if (clean_check && op >= next_check) {
                next_check = op + (size_t(512) << 10);
                u16 m = 0;
                for (size_t k = op - 32768; k < op; k++) m |= out[k];
                if (m < 256) return 4;
            }
        }
        if (br.over()) return 0;
        u32 final = br.get(1), type = br.get(2);
        if (type == 0) {
            br.drop(br.cnt & 7);
            u32 len = br.get(16), nlen = br.get(16);
            if ((len ^ 0xffff) != nlen) return 0;
            for (u32 i = 0; i < len; i++) {
                if (br.over()) return 0;
                out = room();
                out[op++] = T(br.get(8));
            }
        } else if (type == 1 || type == 2) {
            const Huff *L = &ft.lit, *D = &ft.dist;
            if (type == 2) {
                if (!read_dynamic(br, lit, dist, false)) return 0;
                L = &lit;
                D = &dist;
            }
            constexpr u64 MASK = (u64(1) << LUT) - 1;
            for (;;) {
                out = room();
                if (br.cnt < 48) br.refill();  // >= 48 bits: a whole length/distance pair, no checks inside
                if (br.over()) return 0;
                u16 e = L->fast[br.buf & MASK];
                int sym;
                if (e & 15) {
                    br.drop(e & 15);
                    sym = e >> 4;
                    if (sym < 256) {
                        out[op++] = T(sym);
                        // Up to three more literals from the bits already loaded: table codes are at most LUT
                        // (12) bits and the loop starts with >= 48, so four always fit.
                        static_assert(LUT * 4 <= 48);
                        for (int k = 0; k < 3; k++) {
                            u16 e2 = L->fast[br.buf & MASK];
                            if (!(e2 & 15) || (e2 >> 4) >= 256) break;
                            br.drop(e2 & 15);
                            out[op++] = T(e2 >> 4);
                        }
                        continue;
                    }
                } else {
                    sym = decode(br, *L);
                    if (sym < 0) return 0;
                    if (sym < 256) {
                        out[op++] = T(sym);
                        continue;
                    }
                    if (br.cnt < 40) br.refill();
                }
                if (sym == 256) break;
                sym -= 257;
                if (sym >= 29) return 0;
                u32 len = LBASE[sym];
                if (int le = LEXT[sym]) { len += br.peek(le); br.drop(le); }
                u16 de = D->fast[br.buf & MASK];
                int ds;
                if (de & 15) {
                    br.drop(de & 15);
                    ds = de >> 4;
                } else {
                    ds = decode(br, *D);
                }
                if (ds < 0 || ds >= 30) return 0;
                if (br.cnt < 13) br.refill();
                u32 d = DBASE[ds];
                if (int dx = DEXT[ds]) { d += br.peek(dx); br.drop(dx); }
                if (d > op) return 0;
                T *o = out + op;
                const T *src = o - d;
                constexpr u32 CH = 16 / sizeof(T);  // elements per 16-byte chunk; overshoot lands in the margin
                if (d >= CH) {
                    for (u32 i = 0; i < len; i += CH) std::memcpy(o + i, src + i, 16);
                } else if (d == 1) {
                    T v = src[0];
                    for (u32 i = 0; i < len; i++) o[i] = v;
                } else {
                    for (u32 i = 0; i < len; i++) o[i] = src[i];
                }
                op += len;
            }
        } else {
            return 0;
        }
        if (final) return 1;
    }
}

// The first checks of probe_block (block type, HLIT/HDIST ranges, a complete code-length code), without its
// tables: false only where probe_block is false. Boundary probing tries every bit, and almost all fail here.
[[gnu::always_inline]] inline bool probe_quick(Bytes in, u64 bit) {
    if (bit + 3 > in.n * 8) return false;
    auto bitv = [&](u64 b) { return (in.p[b >> 3] >> (b & 7)) & 1; };
    if (bitv(bit) != 0 || bitv(bit + 1) != 0 || bitv(bit + 2) != 1) return false;
    Bits br = bits_at(in, bit + 3);
    const int hlit = int(br.get(5)) + 257, hdist = int(br.get(5)) + 1, hclen = int(br.get(4)) + 4;
    if (hlit > 286 || hdist > 30) return false;
    static const u8 ord[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
    u8 cl[19] = {};
    for (int i = 0; i < hclen; i++) cl[ord[i]] = u8(br.get(3));
    return complete_code(cl, 19, false);
}

// Is there a (non-final) dynamic block starting exactly at `bit`? Parses its header strictly, decodes the
// whole block for validity, and checks the next block type.
bool probe_block(Bytes in, u64 bit) {
    if (bit + 3 > in.n * 8) return false;
    // BFINAL = 0, BTYPE = 2 (bits 0,0,1 LSB first)
    auto bitv = [&](u64 b) { return (in.p[b >> 3] >> (b & 7)) & 1; };
    if (bitv(bit) != 0 || bitv(bit + 1) != 0 || bitv(bit + 2) != 1) return false;
    Bits br = bits_at(in, bit + 3);
    Huff lit, dist;
    if (!read_dynamic(br, lit, dist, true)) return false;
    for (;;) {
        int sym = decode(br, lit);
        if (sym < 0 || br.over()) return false;
        if (sym < 256) continue;
        if (sym == 256) break;
        sym -= 257;
        if (sym >= 29) return false;
        br.get(LEXT[sym]);
        int ds = decode(br, dist);
        if (ds < 0 || ds >= 30) return false;
        br.get(DEXT[ds]);
    }
    br.get(1);
    return br.get(2) != 3;
}

// Kraft sum, in 128ths, of four 3-bit code lengths (galgo's table): a code-length code is complete exactly when
// its lengths sum to 128, which is what complete_code(cl, 19, false) tests.
const std::array<u16, 4096> &kraft4() {
    static const std::array<u16, 4096> t = [] {
        std::array<u16, 4096> k{};
        static const u8 wt[8] = {0, 64, 32, 16, 8, 4, 2, 1};
        for (u32 i = 0; i < 4096; i++) k[i] = u16(wt[i & 7] + wt[(i >> 3) & 7] + wt[(i >> 6) & 7] + wt[i >> 9]);
        return k;
    }();
    return t;
}

// First bit in [b, lim) where probe_block holds, or ~0. Same answer as testing probe_quick && probe_block at
// every bit, cheaper: the block type and HLIT/HDIST range tests run on 64 positions at once (one 128-bit
// load), and the code-length code's completeness is a sum of five table lookups instead of probe_quick's
// bit reader and complete_code (the scan visits ~15k candidates per zone; this cut the gigapixel probe ~4x).
u64 find_block(Bytes in, u64 b, u64 lim) {
    static const bool slow = getenv("PARROCHA_NOFASTPROBE") != nullptr;  // every bit through probe_quick
    if (slow) {
        for (; b < lim; b++)
            if (probe_quick(in, b) && probe_block(in, b)) return b;
        return ~u64(0);
    }
    const auto &kt = kraft4();
    // Whole bytes with 16 readable bytes from the last candidate's byte (every load below stays inside `in`).
    while (b < lim && (b & 7)) {
        if (probe_quick(in, b) && probe_block(in, b)) return b;
        b++;
    }
    for (; b < lim && b / 8 + 8 + 16 <= in.n; b += 64) {
        const u8 *p = in.p + b / 8;
        unsigned __int128 x;
        std::memcpy(&x, p, 16);
        auto at = [&](int k) { return u64(x >> k); };
        // BFINAL = 0, BTYPE = 2 (bits 0, 0, 1); HLIT <= 29 (bits 4-7 not all set); HDIST <= 29 (bits 9-12).
        u64 m = ~at(0) & ~at(1) & at(2) & ~(at(4) & at(5) & at(6) & at(7)) & ~(at(9) & at(10) & at(11) & at(12));
        if (lim - b < 64) m &= (u64(1) << (lim - b)) - 1;
        for (; m; m &= m - 1) {
            const u64 c = b + u64(std::countr_zero(m));
            unsigned __int128 y;
            std::memcpy(&y, in.p + c / 8, 16);
            y >>= (c & 7);
            const u32 hclen = u32(y >> 13) & 15;
            const u64 v = u64(y >> 17) & ((u64(1) << (3 * (hclen + 4))) - 1);
            const u32 sum = u32(kt[v & 4095]) + kt[(v >> 12) & 4095] + kt[(v >> 24) & 4095] + kt[(v >> 36) & 4095] + kt[(v >> 48) & 4095];
            if (sum == 128 && probe_block(in, c)) return c;
        }
    }
    for (; b < lim; b++)  // near the end of the input: one bit at a time
        if (probe_quick(in, b) && probe_block(in, b)) return b;
    return ~u64(0);
}

// One zone's marker-form decoder as an explicit state machine, so a thread can advance two zones alternately
// (galgo's interleave: the two dependency chains fill each other's pipeline bubbles).
// Literal/length and distance tables with extra bits folded in (libdeflate's idea): one lookup yields a
// complete length or distance when code + extra bits fit in LUT bits.
//   kind 1 literal: bits 0-3 code length, value = symbol
//   kind 2 length complete / 4 length partial (value = base, ext = extra bits still to read)
//   kind 3 end of block
//   distance: kind 5 complete / 6 partial
// entry = bits(4) | kind << 4 | ext << 8 | value << 16; 0 = slow path.
struct FullTables {
    u32 lt[1 << LUT], dt[1 << LUT];
    void build(const Huff &L, const Huff &D) {
        for (u32 i = 0; i < (1u << LUT); i++) {
            u16 e = L.fast[i];
            u32 l = e & 15, sym = e >> 4;
            u32 v = 0;
            if (l) {
                if (sym < 256) v = l | 1u << 4 | sym << 16;
                else if (sym == 256) v = l | 3u << 4;
                else if (sym - 257 < 29) {
                    u32 k = sym - 257, ext = LEXT[k];
                    if (l + ext <= LUT) v = (l + ext) | 2u << 4 | (LBASE[k] + ((i >> l) & ((1u << ext) - 1))) << 16;
                    else v = l | 4u << 4 | ext << 8 | u32(LBASE[k]) << 16;
                }
            }
            lt[i] = v;
            u16 f = D.fast[i];
            u32 dl = f & 15, ds = f >> 4, w = 0;
            if (dl && ds < 30) {
                u32 ext = DEXT[ds];
                if (dl + ext <= LUT) w = (dl + ext) | 5u << 4 | (DBASE[ds] + ((i >> dl) & ((1u << ext) - 1))) << 16;
                else w = dl | 6u << 4 | ext << 8 | u32(DBASE[ds]) << 16;
            }
            dt[i] = w;
        }
    }
};
const FullTables &fixed_full() {
    static FullTables t = [] { FullTables f; f.build(fixed_tables().lit, fixed_tables().dist); return f; }();
    return t;
}

// Folded length/distance tables measured slower on gigapixel (82k small dynamic blocks): opt-in only.
// Zone buffers are sized for the worst case but only the written part is ever touched: no zero fill (with 20
// threads, value-initialising 64 MB per fresh zone buffer cost more than decoding).
template <class T>
struct NoInit : std::allocator<T> {
    template <class U> struct rebind { using other = NoInit<U>; };
    NoInit() = default;
    template <class U> NoInit(const NoInit<U> &) {}
    template <class U> void construct(U *p) { ::new (static_cast<void *>(p)) U; }
    template <class U, class... A> void construct(U *p, A &&...a) { ::new (static_cast<void *>(p)) U(std::forward<A>(a)...); }
};
using V16 = std::vector<u16, NoInit<u16>>;
using V8 = std::vector<u8, NoInit<u8>>;
static const bool g_full_tables = getenv("PARROCHA_FULL_INFLATE") != nullptr;
struct Dec16 {
    Bits br{};
    const u8 *base = nullptr;
    u64 stop = 0;
    V16 *v = nullptr;
    u16 *out = nullptr;
    size_t op = 0;
    Huff lit, dist;
    const Huff *L = nullptr, *D = nullptr;
    FullTables own;
    const FullTables *F = nullptr;
    u32 stored = 0;
    bool in_block = false, stored_mode = false, last = false;
    int res = -1;
    size_t next_check = 0;  // clean check (res 4): no markers in the last 32 KiB at a block boundary
    void init(Bytes in, u64 start, u64 stop_, V16 *buf, size_t win) {
        br = bits_at(in, start);
        base = in.p;
        stop = stop_;
        v = buf;
        if (v->size() < win + (size_t(16) << 20)) v->resize(win + (size_t(16) << 20));
        out = v->data();
        for (size_t k = 0; k < win; k++) out[k] = u16(256 + k);
        op = win;
        next_check = op + 32768;
    }
    bool next_block() {
        if (last) { res = 1; return false; }
        u64 bp = bitpos(br, base);
        if (bp >= stop) { res = bp == stop ? 2 : 3; return false; }
        if (op >= next_check) {
            u16 m = 0;
            for (size_t k = op - 32768; k < op; k++) m |= out[k];
            if (m < 256) { res = 4; return false; }
            next_check = op + (size_t(256) << 10);
        }
        if (br.over()) { res = 0; return false; }
        last = br.get(1) != 0;
        u32 type = br.get(2);
        if (type == 0) {
            br.drop(br.cnt & 7);
            u32 len = br.get(16), nlen = br.get(16);
            if ((len ^ 0xffff) != nlen) { res = 0; return false; }
            stored = len;
            stored_mode = true;
        } else if (type == 1) {
            L = &fixed_tables().lit;
            D = &fixed_tables().dist;
            F = &fixed_full();
            stored_mode = false;
        } else if (type == 2) {
            if (!read_dynamic(br, lit, dist, false)) { res = 0; return false; }
            L = &lit;
            D = &dist;
            g_blocks++;
            if (g_full_tables) own.build(lit, dist);
            F = &own;
            stored_mode = false;
        } else {
            res = 0;
            return false;
        }
        in_block = true;
        return true;
    }
    [[gnu::always_inline]] inline bool step() {
        if (!in_block) return next_block();
        if (op + 300 > v->size()) {
            v->resize(v->size() * 2);
            out = v->data();
        }
        if (stored_mode) {
            if (stored == 0) { in_block = false; return true; }
            if (br.over()) { res = 0; return false; }
            out[op++] = u16(br.get(8));
            stored--;
            return true;
        }
        constexpr u64 MASK = (u64(1) << LUT) - 1;
        if (br.cnt < 48) {
            br.refill();
            if (br.over()) { res = 0; return false; }
        }
        if (!g_full_tables) return step_plain();
        u32 e = F->lt[br.buf & MASK];
        u32 len;
        switch ((e >> 4) & 15) {
        case 1: {  // literal, maybe a second one
            br.drop(int(e & 15));
            out[op++] = u16(e >> 16);
            if constexpr (kSymStats) g_lits++;
            u32 e2 = F->lt[br.buf & MASK];
            if (((e2 >> 4) & 15) == 1) {
                br.drop(int(e2 & 15));
                out[op++] = u16(e2 >> 16);
                if constexpr (kSymStats) g_lits++;
            }
            return true;
        }
        case 2:
            br.drop(int(e & 15));
            len = e >> 16;
            break;
        case 4: {
            br.drop(int(e & 15));
            int ext = int((e >> 8) & 15);
            len = (e >> 16) + br.peek(ext);
            br.drop(ext);
            break;
        }
        case 3:
            br.drop(int(e & 15));
            in_block = false;
            return true;
        default: {  // long code: canonical slow path
            int sym = decode(br, *L);
            if (sym < 0) { res = 0; return false; }
            if (sym < 256) { out[op++] = u16(sym); return true; }
            if (sym == 256) { in_block = false; return true; }
            sym -= 257;
            if (sym >= 29) { res = 0; return false; }
            if (br.cnt < 40) br.refill();
            len = LBASE[sym];
            if (int le = LEXT[sym]) { len += br.peek(le); br.drop(le); }
            break;
        }
        }
        u32 de = F->dt[br.buf & MASK];
        u32 d;
        if (((de >> 4) & 15) == 5) {
            br.drop(int(de & 15));
            d = de >> 16;
        } else {
            int ds;
            if (((de >> 4) & 15) == 6) {
                br.drop(int(de & 15));
                if (br.cnt < 13) br.refill();
                int ext = int((de >> 8) & 15);
                d = (de >> 16) + br.peek(ext);
                br.drop(ext);
            } else {
                ds = decode(br, *D);
                if (ds < 0 || ds >= 30) { res = 0; return false; }
                if (br.cnt < 13) br.refill();
                d = DBASE[ds];
                if (int dx = DEXT[ds]) { d += br.peek(dx); br.drop(dx); }
            }
        }
        if (d > op) { res = 0; return false; }
        if constexpr (kSymStats) { g_matches++; g_mlen += len; if (d < 8) g_short++; }
        u16 *o = out + op;
        const u16 *src = o - d;
        if (d >= 8) {
            for (u32 i = 0; i < len; i += 8) std::memcpy(o + i, src + i, 16);
        } else {
            u32 i = 0;
            for (; i < 8 && i < len; i++) o[i] = src[i];
            if (i < len) {
                const u32 p = d * ((8 + d - 1) / d);
                for (; i < len; i += 8) std::memcpy(o + i, o + i - p, 16);
            }
        }
        op += len;
        return true;
    }

    // Default decoder: separate base/extra lookups (PARROCHA_FULL_INFLATE selects the folded tables).
    [[gnu::always_inline]] inline bool step_plain() {
        constexpr u64 MASK = (u64(1) << LUT) - 1;
        u16 e = L->fast[br.buf & MASK];
        int sym;
        if (e & 15) {
            br.drop(e & 15);
            sym = e >> 4;
            if (sym < 256) {
                out[op++] = u16(sym);
                // Up to 3 more literals from the same refill (step() refilled to >= 48 bits; fast-table codes
                // are at most LUT bits; op + 300 <= size leaves room).
                static_assert(LUT * 4 <= 48);
                for (int k = 0; k < 3; k++) {
                    u16 e2 = L->fast[br.buf & MASK];
                    if (!((e2 & 15) && (e2 >> 4) < 256)) break;
                    br.drop(e2 & 15);
                    out[op++] = u16(e2 >> 4);
                }
                return true;
            }
        } else {
            sym = decode(br, *L);
            if (sym < 0) { res = 0; return false; }
            if (sym < 256) { out[op++] = u16(sym); return true; }
            if (br.cnt < 40) br.refill();
        }
        if (sym == 256) { in_block = false; return true; }
        sym -= 257;
        if (sym >= 29) { res = 0; return false; }
        u32 len = LBASE[sym];
        if (int le = LEXT[sym]) { len += br.peek(le); br.drop(le); }
        u16 de = D->fast[br.buf & MASK];
        int ds;
        if (de & 15) { br.drop(de & 15); ds = de >> 4; }
        else ds = decode(br, *D);
        if (ds < 0 || ds >= 30) { res = 0; return false; }
        if (br.cnt < 13) br.refill();
        u32 d = DBASE[ds];
        if (int dx = DEXT[ds]) { d += br.peek(dx); br.drop(dx); }
        if (d > op) { res = 0; return false; }
        u16 *o = out + op;
        const u16 *src = o - d;
        if (d >= 8) {
            for (u32 i = 0; i < len; i += 8) std::memcpy(o + i, src + i, 16);
        } else {
            for (u32 i = 0; i < len; i++) o[i] = src[i];
        }
        op += len;
        return true;
    }

    // The hot state of run_pair, kept in locals: as members, the bit buffer, count, input pointer and output
    // position were loaded and stored back at every symbol, a store-to-load round trip on the critical chain.
    struct Hot {
        Bits br;
        size_t op;
        u16 *out;
        size_t cap;
    };
    [[gnu::always_inline]] inline void load(Hot &h) const { h.br = br; h.op = op; h.out = out; h.cap = v->size(); }
    [[gnu::always_inline]] inline void save(const Hot &h) { br = h.br; op = h.op; out = h.out; }
    // The rare paths run on the members, out of line: the locals are copied there and back, never addressed
    // (a reference, or a struct passed by value, would pin them in memory).
    [[gnu::noinline]] bool cold_step() { return step(); }
    [[gnu::noinline]] void cold_refill() { br.refill(); }
    [[gnu::noinline]] int cold_code(bool litlen) { return decode_slow(br, litlen ? *L : *D); }
    // step_plain on the locals; block boundaries, stored blocks, the folded tables and growth go through step().
    [[gnu::always_inline]] inline bool hot_step(Hot &h) {
        if (!in_block || stored_mode || g_full_tables || h.op + 300 > h.cap) [[unlikely]] {
            save(h);
            const bool r = cold_step();
            load(h);
            return r;
        }
        constexpr u64 MASK = (u64(1) << LUT) - 1;
        Bits &b = h.br;
        // Bits::refill is not inlined, and calling it on the locals would pin them in memory: the 8-byte refill
        // here, the byte-wise tail on the members.
        auto refill = [&]() __attribute__((always_inline)) {
            if (b.end - b.p >= 8) [[likely]] {
                u64 w;
                std::memcpy(&w, b.p, 8);
                b.buf |= w << b.cnt;
                b.p += (63 - b.cnt) >> 3;
                b.cnt |= 56;
            } else {
                br = b;
                cold_refill();
                b = br;
            }
        };
        if (b.cnt < 48) {
            refill();
            if (b.over()) [[unlikely]] { save(h); res = 0; return false; }
        }
        u16 e = L->fast[b.buf & MASK];
        int sym;
        if (e & 15) [[likely]] {
            b.drop(e & 15);
            sym = e >> 4;
            if (sym < 256) {
                h.out[h.op++] = u16(sym);
                static_assert(LUT * 4 <= 48);
                for (int k = 0; k < 3; k++) {
                    u16 e2 = L->fast[b.buf & MASK];
                    if (!((e2 & 15) && (e2 >> 4) < 256)) break;
                    b.drop(e2 & 15);
                    h.out[h.op++] = u16(e2 >> 4);
                }
                return true;
            }
        } else {
            br = b;
            sym = cold_code(true);
            b = br;
            if (sym < 0) [[unlikely]] { save(h); res = 0; return false; }
            if (sym < 256) { h.out[h.op++] = u16(sym); return true; }
            if (b.cnt < 40) refill();
        }
        if (sym == 256) { in_block = false; return true; }
        sym -= 257;
        if (sym >= 29) [[unlikely]] { save(h); res = 0; return false; }
        u32 len = LBASE[sym];
        if (int le = LEXT[sym]) { len += b.peek(le); b.drop(le); }
        u16 de = D->fast[b.buf & MASK];
        int ds;
        if (de & 15) [[likely]] { b.drop(de & 15); ds = de >> 4; }
        else {
            if (b.cnt < 16) refill();
            br = b;
            ds = cold_code(false);
            b = br;
        }
        if (ds < 0 || ds >= 30) [[unlikely]] { save(h); res = 0; return false; }
        if (b.cnt < 13) refill();
        u32 d = DBASE[ds];
        if (int dx = DEXT[ds]) { d += b.peek(dx); b.drop(dx); }
        if (d > h.op) [[unlikely]] { save(h); res = 0; return false; }
        u16 *o = h.out + h.op;
        const u16 *src = o - d;
        if (d >= 8) {
            for (u32 i = 0; i < len; i += 8) std::memcpy(o + i, src + i, 16);
        } else {
            // Overlapping: 8 elements one by one, unrolled (writing past len is allowed, op + 300 <= cap), then
            // 16-byte copies from a whole number of periods back (at least 8 elements).
            for (int i = 0; i < 8; i++) o[i] = src[i];
            if (len > 8) {
                const u32 p = d * ((8 + d - 1) / d);
                for (u32 i = 8; i < len; i += 8) std::memcpy(o + i, o + i - p, 16);
            }
        }
        h.op += len;
        return true;
    }
};

[[gnu::noinline]] void run_pair(Dec16 &a, Dec16 *b) {
    Dec16::Hot ha, hb{};
    a.load(ha);
    if (b) b->load(hb);
    bool on_a = true, on_b = b != nullptr;
    while (on_a && on_b) {
        on_a = a.hot_step(ha);
        on_b = b->hot_step(hb);
    }
    while (on_a) on_a = a.hot_step(ha);
    while (on_b) on_b = b->hot_step(hb);
    a.save(ha);
    if (b) b->save(hb);
}

}  // namespace

bool inflate_parallel(Bytes in, unsigned nthreads, const std::function<void(u64, const u8 *, size_t)> &deliver,
                      const std::function<bool(u64, u64)> &want, bool release_input,
                      const std::function<void()> *pace, size_t zone_max,
                      const std::function<void(u64, const u16 *, size_t, const u8 *)> *deliver16) {
    static const bool no_raw = getenv("PARROCHA_NORAWDELIVER") != nullptr;
    if (no_raw) deliver16 = nullptr;
    size_t start = 0;
    if (in.n >= 2) {
        u8 cmf = in.p[0], flg = in.p[1];
        if ((cmf & 15) == 8 && (cmf >> 4) <= 7 && ((cmf << 8) | flg) % 31 == 0) start = (flg & 0x20) ? 6 : 2;
    }
    constexpr size_t WIN = 32768;
    // Compressed bytes per zone: about 4 zones per thread, between 1 and 2 MiB. A parked zone holds its output as
    // u16 (~5x its input on images), and up to 2 x threads zones are live: 2 MiB keeps that near 400 MB on 20
    // threads (4 MiB: ~750 MB) at the same speed. With fewer threads the same live memory allows bigger zones,
    // and they are faster there (fewer zone starts to probe and resolve; 4 threads of an Apple M4: 2 MiB zones
    // 3.51 s on a 2.6 GB stream, 8 MiB 3.11 s): the cap is 40 MiB split across the threads, at least 2 MiB.
    const size_t zdef = std::max(size_t(2) << 20, (size_t(40) << 20) / std::max(1u, nthreads)) & ~((size_t(64) << 10) - 1);
    const size_t zmax = getenv("PARROCHA_ZONE_KB") ? size_t(std::max(256, atoi(getenv("PARROCHA_ZONE_KB")))) << 10 : zone_max ? std::max(zone_max, size_t(256) << 10) : zdef;
    const size_t ZONE = std::clamp(in.n / (size_t(std::max(1u, nthreads)) * 4), std::min(size_t(1) << 20, zmax), zmax);
    if (in.n / ZONE < 2 || nthreads < 2) return false;
    // Nominal zone starts: every ZONE bytes, but the last nthreads zones' worth in quarter zones. Zones are
    // taken in order, so the last ones finish while other threads have nothing left to do: on gigapixel the last
    // zone was taken ~40 ms before the end. (The old split also left the remainder to the last zone, up to 2x.)
    std::vector<u64> zp;
    {
        static const bool no_tail = getenv("PARROCHA_NOTAILZONES") != nullptr;
        const u64 tail = no_tail ? 0 : std::min<u64>(in.n / 2, u64(ZONE) * nthreads);
        if (no_tail)
            for (u64 z = 0; z < in.n / ZONE; z++) zp.push_back(z * ZONE);
        else
            for (u64 p = 0; p < in.n; p += p + tail < in.n ? ZONE : ZONE / 4) zp.push_back(p);
        zp.push_back(in.n);
    }
    const size_t NZ = zp.size() - 1;
    auto clk = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    const bool tr = getenv("PARROCHA_TRAZA") != nullptr;
    double t0 = clk();
    // Zone z covers [sb[z], sb[z+1]): sb[z] = first provable dynamic block at or after zp[z].
    std::vector<u64> sb(NZ + 1, 0);
    std::vector<char> found(NZ + 1, 1);
    sb[0] = u64(start) * 8;
    sb[NZ] = ~u64(0);
    {
        std::atomic<size_t> nx{1};
        std::vector<std::thread> ts;
        // Nothing downstream has data yet while the zones are probed, so the probe may use every core, not just
        // the decode threads (a streamed content stream decodes on a few threads to leave room for its lexers).
        static const unsigned probe_env = getenv("PARROCHA_PROBE_THREADS") ? unsigned(std::max(1, atoi(getenv("PARROCHA_PROBE_THREADS")))) : 0;
        const unsigned nprobe = probe_env ? probe_env : std::max(nthreads, cpu_count());
        for (unsigned t = 0; t < std::min<size_t>(nprobe, NZ); t++)
            ts.emplace_back([&] {
                for (size_t z; (z = nx.fetch_add(1)) < NZ;) {
                    u64 b = zp[z] * 8, lim = zp[z + 1] * 8;
                    const u64 c = find_block(in, b, lim);
                    found[z] = c != ~u64(0);
                    if (found[z]) sb[z] = c;
                    if (release_input) {  // the probe decoded ahead to verify: give those pages back now
                        u64 lo = zp[z], hi = std::min<u64>(in.n, zp[z + 1] + u64(ZONE));
                        const uintptr_t pg = page_size();
                        uintptr_t q0 = (reinterpret_cast<uintptr_t>(in.p + lo) + pg - 1) & ~(pg - 1);
                        uintptr_t q1 = reinterpret_cast<uintptr_t>(in.p + hi) & ~(pg - 1);
                        if (q1 > q0) discard(reinterpret_cast<void *>(q0), q1 - q0);
                    }
                }
            });
        for (auto &t : ts) t.join();
    }
    if (release_input) {
        // The probes touched the start of every zone: drop those pages now (decode refaults what it reads).
        const size_t pg = page_size();
        uintptr_t p0 = (reinterpret_cast<uintptr_t>(in.p) + pg - 1) & ~uintptr_t(pg - 1);
        uintptr_t p1 = reinterpret_cast<uintptr_t>(in.p + in.n) & ~uintptr_t(pg - 1);
        if (p1 > p0) discard(reinterpret_cast<void *>(p0), p1 - p0);
    }
    // Zones whose probe failed merge into the previous one.
    std::vector<u64> starts;
    for (size_t z = 0; z < NZ; z++)
        if (found[z] && (starts.empty() || sb[z] > starts.back())) starts.push_back(sb[z]);
    const size_t N = starts.size();
    if (N < 2) return false;
    starts.push_back(~u64(0));
    double t1 = clk();
    // One pass. Workers take zones in order and decode them in marker form; a finished zone is parked. Whoever
    // parks zone `ready` publishes windows for every consecutive parked zone (cheap, under a lock) and queues
    // them for delivery; workers prefer delivery work, else decode the next zone. Nobody waits on a slow zone.
    struct Slot {
        V16 buf;  // [WIN, WIN + len16): marker output
        V8 b8;    // [WIN, WIN + len8): byte output after the zone became clean
        size_t len16 = 0, len8 = 0;
        bool done = false;
    };
    std::vector<Slot> slots(N);
    std::vector<std::vector<u8>> win(N + 1);
    std::vector<u64> off(N + 1, 0);
    win[0].assign(WIN, 0);
    std::mutex mu;
    size_t ready = 0, delivered = 0;
    std::vector<size_t> dq;  // zones ready for delivery
    std::vector<V16> free16;
    std::vector<V8> free8;
    std::atomic<bool> fail{false};
    size_t nz = 0;  // next zone to decode (under mu)
    double t_last = 0;  // trace: when the last zone was taken
    std::condition_variable cv;  // dq, ready, delivered or fail changed
    std::atomic<u64> n8{0};
    std::atomic<u64> us_dec{0}, us_wait{0}, us_del{0}, a_mark{0}, a_tot{0};
    if (const char *e = getenv("PARROCHA_PTHREADS")) nthreads = unsigned(std::max(1, atoi(e)));
    const bool interleave = getenv("PARROCHA_INTERLEAVE") != nullptr;  // no gain on x86 (measured)
    const size_t PIECE = size_t(64) << 10;
    // Zones (of ZONE compressed bytes) decoded ahead of the published frontier, in-flight ones included. With
    // nthreads, a zone on a slow thread (E-core, or sharing a core) stalled the others once the deliveries no
    // longer kept them busy: 1.5x nthreads, gigapixel -3% for +65 MB peak.
    const size_t LOOKAHEAD = size_t(std::max(4, atoi(getenv("PARROCHA_LOOKAHEAD") ? getenv("PARROCHA_LOOKAHEAD") : "0") > 0 ? atoi(getenv("PARROCHA_LOOKAHEAD")) : int(nthreads + nthreads / 2)));
    auto deliver_zone = [&](size_t z, std::vector<u8> &tmp) {
        Slot &sl = slots[z];
        const std::vector<u8> &w = win[z];
        tmp.resize(PIECE);
        if (deliver16 && sl.len16) (*deliver16)(off[z], sl.buf.data() + WIN, sl.len16, w.data());
        for (size_t q = 0; !deliver16 && q < sl.len16; q += PIECE) {
            size_t n = std::min(PIECE, sl.len16 - q);
            u64 pos = off[z] + q;
            if (want && !want(pos, n)) continue;
            const u16 *src = sl.buf.data() + WIN + q;
            for (size_t k = 0; k < n; k++) tmp[k] = src[k] < 256 ? u8(src[k]) : w[src[k] - 256];
            deliver(pos, tmp.data(), n);
        }
        for (size_t q = 0; q < sl.len8; q += PIECE) {
            size_t n = std::min(PIECE, sl.len8 - q);
            u64 pos = off[z] + sl.len16 + q;
            if (want && !want(pos, n)) continue;
            deliver(pos, sl.b8.data() + WIN + q, n);
        }
        std::lock_guard<std::mutex> lk(mu);
        free16.push_back(std::move(sl.buf));
        if (!sl.b8.empty()) free8.push_back(std::move(sl.b8));
        if (++delivered == N) cv.notify_all();
    };
    // Under the lock, so a worker between its check and cv.wait() cannot miss it.
    auto set_fail = [&] {
        std::lock_guard<std::mutex> lk(mu);
        fail = true;
        cv.notify_all();
    };
    auto worker = [&] {
        struct SlowAdd { ~SlowAdd() { g_slow_total += g_slow_codes; g_slow_codes = 0; a_lits += g_lits; a_matches += g_matches; a_mlen += g_mlen; a_short += g_short; a_blocks += g_blocks; g_blocks = 0; g_lits = g_matches = g_mlen = g_short = 0; } } slow_add;
        std::vector<u8> tmp;
        for (;;) {
            size_t dz = SIZE_MAX, z = SIZE_MAX, z2 = SIZE_MAX;
            V16 buf;
            V8 b8;
            {
                // Idle workers sleep on `cv` until there is something to do: spinning on yield() (2M yields on
                // gigapixel) took cycles from the hyperthread siblings that were decoding.
                std::unique_lock<std::mutex> lk(mu);
                double tw = 0;
                for (;;) {
                    if (fail) return;
                    // 1. Delivery work first (it frees buffers).
                    if (!dq.empty()) { dz = dq.back(); dq.pop_back(); break; }
                    if (delivered == N) return;
                    // 2. Decode the next one or two zones (interleaved), if any are left. Bounded lookahead: zones
                    // far past the published frontier (waiting on a slow predecessor) would each park ~2.4x their
                    // input as u16. Counted in compressed bytes, as the tail zones are smaller.
                    if (nz < N && (starts[nz] - starts[ready]) / 8 < LOOKAHEAD * ZONE) {
                        if (!pace) {
                            z = nz++;
                            if (interleave && nz < N) z2 = nz++;
                            if (tr && nz == N) t_last = clk();
                        }
                        break;
                    }
                    if (tr && !tw) tw = clk();
                    cv.wait(lk);
                }
                if (tw) us_wait += u64((clk() - tw) * 1e6);
                if (dz == SIZE_MAX && z != SIZE_MAX) {
                    if (!free16.empty()) { buf = std::move(free16.back()); free16.pop_back(); }
                    if (!free8.empty()) { b8 = std::move(free8.back()); free8.pop_back(); }
                }
            }
            if (dz != SIZE_MAX) {
                double tc = clk();
                deliver_zone(dz, tmp);
                us_del += u64((clk() - tc) * 1e6);
                continue;
            }
            if (z == SIZE_MAX) {  // pace: may block (backpressure), then claim a zone if one is still free
                (*pace)();
                std::lock_guard<std::mutex> lk(mu);
                if (fail || nz >= N) continue;
                z = nz++;
                if (!free16.empty()) { buf = std::move(free16.back()); free16.pop_back(); }
                if (!free8.empty()) { b8 = std::move(free8.back()); free8.pop_back(); }
            }
            V16 buf2;
            if (z2 != SIZE_MAX) {
                std::lock_guard<std::mutex> lk(mu);
                if (!free16.empty()) { buf2 = std::move(free16.back()); free16.pop_back(); }
            }
            double ta = clk();
            Dec16 da, db;
            da.init(in, starts[z], starts[z + 1], &buf, WIN);
            if (z2 != SIZE_MAX) db.init(in, starts[z2], starts[z2 + 1], &buf2, WIN);
            run_pair(da, z2 != SIZE_MAX ? &db : nullptr);
            // A zone that became clean continues as bytes (only zone z; z2 is never interleaved with clean
            // switching, since interleave is off by default).
            size_t op8 = 0;
            if (da.res == 4) {
                if (b8.size() < WIN + (size_t(32) << 20)) b8.resize(WIN + (size_t(32) << 20));
                for (size_t k = 0; k < WIN; k++) b8[k] = u8(da.out[da.op - WIN + k]);
                op8 = WIN;
                auto room8 = [&]() -> u8 * {
                    if (op8 + 300 > b8.size()) b8.resize(b8.size() * 2);
                    return b8.data();
                };
                da.res = run_blocks(da.br, in.p, starts[z + 1], b8.data(), op8, room8);
                n8 += op8 - WIN;
            }
            if (z2 != SIZE_MAX && db.res == 4) { set_fail(); return; }  // not supported with interleave
            if (release_input) {
                // Drop this zone's compressed pages (whole pages strictly inside it: neighbours may share edges).
                const size_t pg = page_size();
                size_t a0 = size_t(starts[z] / 8), a1 = std::min<u64>(in.n, starts[z + 1] == ~u64(0) ? u64(in.n) : starts[z + 1] / 8);
                uintptr_t p0 = (reinterpret_cast<uintptr_t>(in.p + a0) + pg - 1) & ~uintptr_t(pg - 1);
                uintptr_t p1 = reinterpret_cast<uintptr_t>(in.p + a1) & ~uintptr_t(pg - 1);
                if (p1 > p0) discard(reinterpret_cast<void *>(p0), p1 - p0);
            }
            us_dec += u64((clk() - ta) * 1e6);
            if (!op8 && !b8.empty()) { std::lock_guard<std::mutex> lk(mu); free8.push_back(std::move(b8)); }
            auto park = [&](size_t zz, Dec16 &d, V16 &bb, size_t o8) {
                if ((zz + 1 == N) ? d.res != 1 : d.res != 2) { set_fail(); return false; }
                Slot &sl = slots[zz];
                sl.len16 = d.op - WIN;
                sl.len8 = o8 ? o8 - WIN : 0;
                if (tr) {
                    u64 m = 0;
                    for (size_t k = WIN; k < d.op; k++) m += bb[k] >= 256;
                    a_mark += m;
                    a_tot += d.op - WIN;
                }
                sl.buf = std::move(bb);
                if (o8) sl.b8 = std::move(b8);
                return true;
            };
            if (!park(z, da, buf, op8)) return;
            if (z2 != SIZE_MAX && !park(z2, db, buf2, 0)) return;
            std::lock_guard<std::mutex> lk(mu);
            slots[z].done = true;
            if (z2 != SIZE_MAX) slots[z2].done = true;
            Slot &sl = slots[z];
            (void)sl;

            // Publish windows for every consecutive finished zone.
            if (ready < N && slots[ready].done) cv.notify_all();  // deliveries queued, lookahead room
            while (ready < N && slots[ready].done) {
                Slot &s2 = slots[ready];
                const std::vector<u8> &w = win[ready];
                std::vector<u8> nw(WIN);
                if (s2.len8) std::memcpy(nw.data(), s2.b8.data() + WIN + s2.len8 - WIN, WIN);
                else
                    for (size_t k = 0; k < WIN; k++) {
                        u16 v = s2.buf[WIN + s2.len16 - WIN + k];
                        nw[k] = v < 256 ? u8(v) : w[v - 256];
                    }
                win[ready + 1] = std::move(nw);
                off[ready + 1] = off[ready] + s2.len16 + s2.len8;
                dq.push_back(ready);
                ready++;
            }
        }
    };
    std::vector<std::thread> ts;
    for (unsigned t = 0; t < nthreads; t++) ts.emplace_back(worker);
    for (auto &t : ts) t.join();
    if (tr) fprintf(stderr, "pinflate: %llu dynamic blocks\n", (unsigned long long)a_blocks.load());
    if (tr) fprintf(stderr, "pinflate: slow-path codes %llu; literals %llu, matches %llu (mean len %.1f, %llu with distance < 8)\n", (unsigned long long)g_slow_total.load(),
                    (unsigned long long)a_lits.load(), (unsigned long long)a_matches.load(), double(a_mlen.load()) / double(std::max<u64>(1, a_matches.load())), (unsigned long long)a_short.load());
    if (tr) fprintf(stderr, "pinflate: %.2f%% of parked outputs are window markers\n", 100.0 * double(a_mark.load()) / double(std::max<u64>(1, a_tot.load())));
    if (tr) fprintf(stderr, "pinflate threads %u: thread-seconds decode %.2f wait %.2f deliver %.2f\n", nthreads, us_dec / 1e6, us_wait / 1e6, us_del / 1e6);
    if (tr) fprintf(stderr, "pinflate: last zone taken %.3fs before the end\n", clk() - t_last);
    if (tr) fprintf(stderr, "pinflate: %zu zones, probe %.3fs, decode+deliver %.3fs, %.0f%% decoded as bytes%s\n", N, t1 - t0, clk() - t1, 100.0 * double(n8.load()) / double(std::max<u64>(1, off[N])), fail ? " FAILED" : "");
    // Freeing the zone buffers (tens of MB of pages, from every worker's heap) took ~2 ms on this thread at every
    // return (malla: twice per page): a detached thread frees them (PARROCHA_NOASYNCFREE=1: here, as before).
    static const bool no_async_free = getenv("PARROCHA_NOASYNCFREE") != nullptr;
    if (!no_async_free) {
        struct Trash {
            std::vector<Slot> slots;
            std::vector<std::vector<u8>> win;
            std::vector<V16> f16;
            std::vector<V8> f8;
        };
        auto *t = new Trash{std::move(slots), std::move(win), std::move(free16), std::move(free8)};
        std::thread([t] { delete t; }).detach();
    }
    return !fail;
}

namespace {

// One PNG row in place: cur is the row after its tag, prev the row above undone (zeros above the first row).
// The arithmetic of unpredict().
void png_row(u8 ft, u8 *cur, const u8 *prev, size_t row, size_t bpp) {
    const size_t h = std::min(bpp, row);
    switch (ft) {
    case 1:
        for (size_t i = bpp; i < row; i++) cur[i] = u8(cur[i] + cur[i - bpp]);
        break;
    case 2:
        for (size_t i = 0; i < row; i++) cur[i] = u8(cur[i] + prev[i]);
        break;
    case 3:
        for (size_t i = 0; i < h; i++) cur[i] = u8(cur[i] + (prev[i] >> 1));
        for (size_t i = bpp; i < row; i++) cur[i] = u8(cur[i] + ((cur[i - bpp] + prev[i]) >> 1));
        break;
    case 4:
        // Left and upper-left are 0 in the first pixel: Paeth picks the one above.
        for (size_t i = 0; i < h; i++) cur[i] = u8(cur[i] + prev[i]);
        for (size_t i = bpp; i < row; i++) {
            const int a = cur[i - bpp], b = prev[i], c = prev[i - bpp];
            const int pa = std::abs(b - c), pb = std::abs(a - c), pc = std::abs(a + b - 2 * c);
            cur[i] = u8(cur[i] + ((pa <= pb && pa <= pc) ? a : pb <= pc ? b : c));
        }
        break;
    default: break;
    }
}

bool png_needs_above(u8 ft) { return ft == 2 || ft == 3 || ft == 4; }

// Rows of a PNG-predicted stream fed in order: each complete row is undone and emitted.
struct PngSeq {
    size_t row, bpp;
    std::vector<u8> cur, prev;  // tag + row; prev starts as zeros (the row above the first)
    size_t fill = 0;
    u64 r = 0;  // index of the row being filled
    const std::function<void(u64, const u8 *, size_t)> &emit;
    PngSeq(size_t row_, size_t bpp_, const std::function<void(u64, const u8 *, size_t)> &e)
        : row(row_), bpp(bpp_), cur(row_ + 1), prev(row_ + 1, 0), emit(e) {}
    void feed(const u8 *p, size_t n) {
        while (n) {
            const size_t k = std::min(n, row + 1 - fill);
            std::memcpy(cur.data() + fill, p, k);
            fill += k;
            p += k;
            n -= k;
            if (fill < row + 1) break;
            png_row(cur[0], cur.data() + 1, prev.data() + 1, row, bpp);
            emit(r * row, cur.data() + 1, row);
            std::swap(cur, prev);
            r++;
            fill = 0;
        }
    }
};

}  // namespace

void inflate_png_seq(Bytes in, size_t row, size_t bpp, const std::function<void(u64, const u8 *, size_t)> &emit) {
    if (row == 0 || bpp == 0) return;
    PngSeq R(row, bpp, emit);
    std::function<void(const u8 *, size_t)> sink = [&](const u8 *p, size_t n) { R.feed(p, n); };
    inflate(in, 0, 0, &sink);
}

bool inflate_parallel_png(Bytes in, unsigned nthreads, size_t row, size_t bpp,
                          const std::function<void(u64, const u8 *, size_t)> &emit, bool release_input, u64 defer_cap,
                          const std::function<bool(u64, u64)> *need) {
    if (row == 0 || bpp == 0) return false;
    const u64 S = u64(row) + 1;
    // A run of the stream delivered in order by one thread (a zone, or consecutive zones).
    struct Seg {
        u64 s0 = 0, next = 0;
        bool head = true;       // still in the row that began before s0
        bool live = false;      // a row not using the one above was met: rows from there on are undone here
        std::vector<u8> pend;   // raw bytes from s0 to the first live row (all of them if never live)
        std::vector<u8> cur, prev;  // tag + row: the row being filled, the last one undone
        size_t fill = 0;
        // Live rows not undone yet (tag + row each), consecutive up to the last complete one, none wanted: run[0]
        // uses no row above or uses prev; each later one uses the one before it. A wanted row undoes the run; a
        // row using no row above drops it.
        std::vector<std::vector<u8>> run, pool;
        u64 r0 = 0;  // row index of run[0]
    };
    // Rows a run may hold before its first one is undone anyway (memory bound when nothing is wanted for long).
    const size_t RUN_MAX = 16;
    auto undo_run = [&](Seg &g, size_t k) {
        for (size_t i = 0; i < k; i++) {
            std::vector<u8> &b = g.run[i];
            png_row(b[0], b.data() + 1, g.prev.data() + 1, row, bpp);
            emit((g.r0 + i) * row, b.data() + 1, row);
            std::swap(g.prev, b);
            g.pool.push_back(std::move(b));
        }
        g.run.erase(g.run.begin(), g.run.begin() + ptrdiff_t(k));
        g.r0 += k;
    };
    std::mutex mu;
    std::unordered_map<std::thread::id, std::unique_ptr<Seg>> open;
    std::map<u64, std::unique_ptr<Seg>> closed;  // by s0, waiting for the ones ahead
    std::atomic<bool> bad{false};
    std::atomic<u64> waiting{0};
    PngSeq R(row, bpp, emit);  // the frontier, in order: rows waiting in segments are undone here
    u64 F = 0;                 // stream position the frontier has reached
    size_t peak_closed = 0;
    u64 peak_wait = 0;
    // Under mu.
    auto resolve = [&] {
        for (auto it = closed.find(F); it != closed.end(); it = closed.find(F)) {
            Seg &g = *it->second;
            R.feed(g.pend.data(), g.pend.size());
            if (g.live) {
                if (R.fill != 0) {  // pend ends at a row start
                    bad = true;
                    return;
                }
                R.r = (g.next - g.fill) / S;
                std::swap(R.prev, g.prev);
                std::memcpy(R.cur.data(), g.cur.data(), g.fill);
                R.fill = g.fill;
            } else {
                R.feed(g.cur.data(), g.fill);
            }
            waiting -= g.pend.size();
            F = g.next;
            closed.erase(it);
        }
    };
    auto close = [&](std::unique_ptr<Seg> g) {
        if (g->live) undo_run(*g, g->run.size());  // the frontier goes on from the last row, undone
        g->run = {};
        g->pool = {};
        if (!g->live) g->prev = {};
        const u64 s0 = g->s0;
        closed[s0] = std::move(g);
        peak_closed = std::max(peak_closed, closed.size());
        resolve();
    };
    auto feed = [&](Seg &g, const u8 *p, size_t n) {
        u64 pos = g.next;
        g.next += n;
        while (n) {
            if (g.head) {
                const u64 o = pos % S;
                if (o == 0) {
                    g.head = false;
                    continue;
                }
                const size_t k = size_t(std::min<u64>(n, S - o));
                g.pend.insert(g.pend.end(), p, p + k);
                waiting += k;
                p += k;
                n -= k;
                pos += k;
                continue;
            }
            const size_t k = std::min(n, size_t(S) - g.fill);
            std::memcpy(g.cur.data() + g.fill, p, k);
            g.fill += k;
            p += k;
            n -= k;
            pos += k;
            if (g.fill < S) break;
            const bool above = png_needs_above(g.cur[0]);
            if (!g.live && above) {
                g.pend.insert(g.pend.end(), g.cur.begin(), g.cur.end());
                waiting += S;
            } else {
                g.live = true;
                const u64 r = (pos - S) / S;
                if (!above)
                    while (!g.run.empty()) {
                        g.pool.push_back(std::move(g.run.back()));
                        g.run.pop_back();
                    }
                if (g.run.empty()) g.r0 = r;
                std::vector<u8> nb;
                if (!g.pool.empty()) {
                    nb = std::move(g.pool.back());
                    g.pool.pop_back();
                } else {
                    nb.resize(S);
                }
                std::swap(g.cur, nb);
                g.run.push_back(std::move(nb));
                if (!need || (*need)(r * row, row))
                    undo_run(g, g.run.size());
                else if (g.run.size() > RUN_MAX)
                    undo_run(g, 1);
            }
            g.fill = 0;
        }
        const u64 w = waiting.load();
        if (w > peak_wait) peak_wait = w;
        if (w > defer_cap) bad = true;
    };
    std::function<void(u64, const u8 *, size_t)> deliver = [&](u64 pos, const u8 *p, size_t n) {
        if (bad) return;
        Seg *g;
        {
            std::lock_guard<std::mutex> lk(mu);
            std::unique_ptr<Seg> &slot = open[std::this_thread::get_id()];
            if (slot && slot->next != pos) close(std::move(slot));
            if (!slot) {
                slot = std::make_unique<Seg>();
                slot->s0 = slot->next = pos;
                slot->cur.resize(S);
                slot->prev.resize(S);
            }
            g = slot.get();
        }
        feed(*g, p, n);
    };
    const bool ok = inflate_parallel(in, nthreads, deliver, nullptr, release_input);
    if (getenv("PARROCHA_TRAZA")) fprintf(stderr, "png: peak waiting %.1f MB in %zu segments\n", double(peak_wait) / 1e6, peak_closed);
    if (!ok) return false;
    std::lock_guard<std::mutex> lk(mu);
    for (auto &[id, g] : open)
        if (g) close(std::move(g));
    return !bad && closed.empty();
}

Result<bool> unpredict(std::vector<u8> &data, int predictor, int colors, int bpc, int columns) {
    if (predictor <= 1) return true;
    if (colors < 1 || colors > 32 || columns < 1 || columns > (1 << 24) ||
        (bpc != 1 && bpc != 2 && bpc != 4 && bpc != 8 && bpc != 16))
        return fail(Err::Range, "bad predictor parameters");
    size_t bpp = std::max<size_t>(1, size_t(colors) * size_t(bpc) / 8);
    size_t row = (size_t(colors) * size_t(bpc) * size_t(columns) + 7) / 8;
    if (predictor == 2) {
        if (bpc != 8) return fail(Err::Unsupported, "TIFF predictor with bpc != 8");
        for (size_t r = 0; r + row <= data.size(); r += row)
            for (size_t i = bpp; i < row; i++) data[r + i] = u8(data[r + i] + data[r + i - bpp]);
        return true;
    }
    // PNG: each row has a leading filter-type byte; output is compacted in place.
    std::vector<u8> prev(row, 0);
    size_t in = 0, outp = 0;
    while (in + 1 + row <= data.size()) {
        u8 ft = data[in];
        u8 *cur = data.data() + in + 1;
        for (size_t i = 0; i < row; i++) {
            u8 a = i >= bpp ? cur[i - bpp] : 0, b = prev[i], c = i >= bpp ? prev[i - bpp] : 0;
            u8 x = cur[i];
            switch (ft) {
            case 0: break;
            case 1: x = u8(x + a); break;
            case 2: x = u8(x + b); break;
            case 3: x = u8(x + ((a + b) >> 1)); break;
            case 4: {
                int p = a + b - c, pa = std::abs(p - a), pb = std::abs(p - b), pc = std::abs(p - c);
                x = u8(x + ((pa <= pb && pa <= pc) ? a : pb <= pc ? b : c));
                break;
            }
            default: break;
            }
            cur[i] = x;
        }
        std::memcpy(prev.data(), cur, row);
        std::memmove(data.data() + outp, cur, row);
        outp += row;
        in += 1 + row;
    }
    data.resize(outp);
    return true;
}

}  // namespace parrocha
