// DCTDecode: sequential Huffman JPEG (T.81 baseline and extended 8-bit), libjpeg-compatible arithmetic
// (islow IDCT, fancy 2x upsampling, fixed-point YCbCr), so the output matches libjpeg to within ±1.
#include "dct.hpp"

#include <climits>

namespace parrocha {

namespace {

const u8 kZigzag[64] = {
    0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,  12, 19, 26, 33, 40, 48,
    41, 34, 27, 20, 13, 6,  7,  14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23,
    30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
};

inline u8 clamp8(i64 v) { return v < 0 ? 0 : v > 255 ? 255 : u8(v); }
inline u32 be16(const u8 *p) { return u32(p[0]) << 8 | p[1]; }

// ------------------------------------------------------------------------------------------ Huffman

constexpr int kFastBits = 9;

struct Huff {
    bool present = false;
    u8 fast_len[1 << kFastBits];  // 0: code longer than kFastBits
    u8 fast_sym[1 << kFastBits];
    i32 mincode[17], maxcode[17], valptr[17];
    u8 vals[256];
    int nvals = 0;
};

bool build_huff(Huff &h, const u8 *counts, const u8 *vals, int nvals) {
    std::memset(h.fast_len, 0, sizeof h.fast_len);
    std::memcpy(h.vals, vals, size_t(nvals));
    h.nvals = nvals;
    i32 code = 0, k = 0;
    for (int l = 1; l <= 16; l++) {
        h.mincode[l] = code;
        h.valptr[l] = k;
        for (int i = 0; i < counts[l - 1]; i++) {
            if (code >= (i32(1) << l)) return false;  // over-subscribed
            if (l <= kFastBits) {
                u32 lo = u32(code) << (kFastBits - l), n = 1u << (kFastBits - l);
                for (u32 j = 0; j < n; j++) {
                    h.fast_len[lo + j] = u8(l);
                    h.fast_sym[lo + j] = vals[k];
                }
            }
            code++;
            k++;
        }
        h.maxcode[l] = counts[l - 1] ? code - 1 : -1;
        code <<= 1;
    }
    h.present = true;
    return true;
}

// ------------------------------------------------------------------------------------------ entropy bits

// Left-aligned bit buffer over entropy-coded data: undoes FF00 stuffing, stops at a marker and then feeds
// zero bits (as libjpeg does), never reads past the end.
struct BitIn {
    const u8 *p;
    size_t n;
    size_t pos;
    u64 acc = 0;
    int cnt = 0;
    bool marker = false;  // pos is at a marker (or the end): no more data bytes

    void fill() {
        while (cnt <= 56) {
            u32 b = 0;
            if (!marker) {
                if (pos >= n) marker = true;
                else if (p[pos] != 0xFF) b = p[pos++];
                else if (pos + 1 < n && p[pos + 1] == 0x00) { b = 0xFF; pos += 2; }
                else marker = true;
            }
            acc |= u64(b) << (56 - cnt);
            cnt += 8;
        }
    }
    u32 peek(int k) { if (cnt < k) fill(); return u32(acc >> (64 - k)); }
    void skip(int k) { acc <<= k; cnt -= k; }
    u32 bits(int k) { u32 v = peek(k); skip(k); return v; }
    void reset() { acc = 0; cnt = 0; marker = false; }
};

int decode_sym(BitIn &b, const Huff &h) {
    if (b.cnt < 16) b.fill();
    u32 look = u32(b.acc >> (64 - kFastBits));
    if (int len = h.fast_len[look]) {
        b.skip(len);
        return h.fast_sym[look];
    }
    for (int l = kFastBits + 1; l <= 16; l++) {
        i32 c = i32(b.acc >> (64 - l));
        if (h.maxcode[l] >= 0 && c <= h.maxcode[l] && c >= h.mincode[l]) {
            i32 idx = h.valptr[l] + c - h.mincode[l];
            if (idx < 0 || idx >= h.nvals) return -1;
            b.skip(l);
            return h.vals[idx];
        }
    }
    return -1;
}

inline i32 extend(u32 v, int s) { return v < (1u << (s - 1)) ? i32(v) - (i32(1) << s) + 1 : i32(v); }

// ------------------------------------------------------------------------------------------ IDCT

// libjpeg's jidctint ("islow"): Loeffler-Ligtenberg-Moschytz with 13-bit constants, 2 extra bits in pass 1.
constexpr int kConstBits = 13, kPass1Bits = 2;
constexpr i64 F0_298631336 = 2446, F0_390180644 = 3196, F0_541196100 = 4433, F0_765366865 = 6270,
              F0_899976223 = 7373, F1_175875602 = 9633, F1_501321110 = 12299, F1_847759065 = 15137,
              F1_961570560 = 16069, F2_053119869 = 16819, F2_562915447 = 20995, F3_072711026 = 25172;

// 1-D IDCT of s[0], s[st], ..., s[7*st] into o[0..7] (before the final descale).
inline void idct_1d(const i64 *s, int st, i64 o[8]) {
    i64 z2 = s[2 * st], z3 = s[6 * st];
    i64 z1 = (z2 + z3) * F0_541196100;
    i64 tmp2 = z1 - z3 * F1_847759065;
    i64 tmp3 = z1 + z2 * F0_765366865;
    z2 = s[0];
    z3 = s[4 * st];
    i64 tmp0 = (z2 + z3) * (i64(1) << kConstBits);
    i64 tmp1 = (z2 - z3) * (i64(1) << kConstBits);
    i64 tmp10 = tmp0 + tmp3, tmp13 = tmp0 - tmp3, tmp11 = tmp1 + tmp2, tmp12 = tmp1 - tmp2;
    tmp0 = s[7 * st];
    tmp1 = s[5 * st];
    tmp2 = s[3 * st];
    tmp3 = s[1 * st];
    z1 = tmp0 + tmp3;
    z2 = tmp1 + tmp2;
    z3 = tmp0 + tmp2;
    i64 z4 = tmp1 + tmp3;
    i64 z5 = (z3 + z4) * F1_175875602;
    tmp0 *= F0_298631336;
    tmp1 *= F2_053119869;
    tmp2 *= F3_072711026;
    tmp3 *= F1_501321110;
    z1 *= -F0_899976223;
    z2 *= -F2_562915447;
    z3 *= -F1_961570560;
    z4 *= -F0_390180644;
    z3 += z5;
    z4 += z5;
    tmp0 += z1 + z3;
    tmp1 += z2 + z4;
    tmp2 += z2 + z3;
    tmp3 += z1 + z4;
    o[0] = tmp10 + tmp3;
    o[7] = tmp10 - tmp3;
    o[1] = tmp11 + tmp2;
    o[6] = tmp11 - tmp2;
    o[2] = tmp12 + tmp1;
    o[5] = tmp12 - tmp1;
    o[3] = tmp13 + tmp0;
    o[4] = tmp13 - tmp0;
}

inline i64 descale(i64 x, int n) { return (x + (i64(1) << (n - 1))) >> n; }

// in: dequantized coefficients in natural order. out: 8x8 samples at `out` with `stride`.
void idct_block(const i32 in[64], u8 *out, size_t stride) {
    i64 ws[64], col[8], o[8];
    for (int c = 0; c < 8; c++) {
        bool ac0 = !in[8 + c] && !in[16 + c] && !in[24 + c] && !in[32 + c] && !in[40 + c] && !in[48 + c] &&
                   !in[56 + c];
        if (ac0) {
            i64 dc = i64(in[c]) * (1 << kPass1Bits);
            for (int r = 0; r < 8; r++) ws[r * 8 + c] = dc;
            continue;
        }
        for (int r = 0; r < 8; r++) col[r] = in[r * 8 + c];
        idct_1d(col, 1, o);
        for (int r = 0; r < 8; r++) ws[r * 8 + c] = descale(o[r], kConstBits - kPass1Bits);
    }
    constexpr int sh = kConstBits + kPass1Bits + 3;
    for (int r = 0; r < 8; r++) {
        idct_1d(ws + r * 8, 1, o);
        u8 *d = out + size_t(r) * stride;
        for (int c = 0; c < 8; c++) d[c] = clamp8(descale(o[c], sh) + 128);
    }
}

// ------------------------------------------------------------------------------------------ decoder

struct Comp {
    int id = 0, h = 1, v = 1, tq = 0;
    int td = 0, ta = 0;  // Huffman tables of the current scan
    int cw = 0, ch = 0;  // downsampled size in samples
    size_t stride = 0;   // plane row length (whole MCUs)
    size_t prows = 0;
    std::vector<u8> plane;
    i32 pred = 0;
    std::vector<int16_t> coef;  // progressive: quantized coefficients per block (natural order), 64 per block
    size_t bw = 0;          // progressive: blocks per row of `coef`
};

struct Jpeg {
    Bytes in;
    u16 q[4][64] = {};  // natural order
    bool qset[4] = {};
    Huff dc[4], ac[4];
    Comp comp[4];
    int nc = 0, W = 0, H = 0, hmax = 1, vmax = 1;
    int mcux = 0, mcuy = 0;
    bool frame = false, any_scan = false;
    u32 restart = 0;
    int adobe = -1;  // APP14 transform flag, -1 if absent
    bool progressive = false;
    int ss = 0, se = 63, ah = 0, al = 0;  // the current progressive scan
    u32 eobrun = 0;

    Result<bool> sof(const u8 *s, size_t len, u64 max_out) {
        if (frame) return fail(Err::Corrupt, "JPEG has two frames");
        if (len < 6) return fail(Err::Corrupt, "short JPEG SOF");
        if (s[0] != 8) return fail(Err::Unsupported, "JPEG sample precision other than 8 bits");
        H = int(be16(s + 1));
        W = int(be16(s + 3));
        nc = s[5];
        if (H == 0) return fail(Err::Unsupported, "JPEG height defined by DNL");
        if (W == 0) return fail(Err::Corrupt, "JPEG width 0");
        if (nc != 1 && nc != 3 && nc != 4) return fail(Err::Unsupported, "JPEG component count");
        if (len < 6 + size_t(nc) * 3) return fail(Err::Corrupt, "short JPEG SOF");
        u64 total = u64(W) * u64(H) * u64(nc);
        if (total > max_out) return fail(Err::Budget, "JPEG image exceeds the budget");
        for (int i = 0; i < nc; i++) {
            Comp &c = comp[i];
            c.id = s[6 + i * 3];
            c.h = s[7 + i * 3] >> 4;
            c.v = s[7 + i * 3] & 15;
            c.tq = s[8 + i * 3];
            if (c.h < 1 || c.h > 4 || c.v < 1 || c.v > 4 || c.tq > 3) return fail(Err::Corrupt, "bad JPEG component");
            hmax = std::max(hmax, c.h);
            vmax = std::max(vmax, c.v);
        }
        mcux = (W + 8 * hmax - 1) / (8 * hmax);
        mcuy = (H + 8 * vmax - 1) / (8 * vmax);
        for (int i = 0; i < nc; i++) {
            Comp &c = comp[i];
            c.cw = int((i64(W) * c.h + hmax - 1) / hmax);
            c.ch = int((i64(H) * c.v + vmax - 1) / vmax);
            c.stride = size_t(mcux) * size_t(c.h) * 8;
            c.prows = size_t(mcuy) * size_t(c.v) * 8;
            c.plane.assign(c.stride * c.prows, 128);
            if (progressive) {
                c.bw = c.stride / 8;
                c.coef.assign(c.bw * (c.prows / 8) * 64, 0);
            }
        }
        frame = true;
        return true;
    }

    Result<bool> dqt(const u8 *s, size_t len) {
        size_t i = 0;
        while (i < len) {
            int pq = s[i] >> 4, tq = s[i] & 15;
            if (tq > 3 || pq > 1) return fail(Err::Corrupt, "bad JPEG DQT");
            size_t need = 1 + 64 * size_t(pq + 1);
            if (len - i < need) return fail(Err::Corrupt, "short JPEG DQT");
            for (int k = 0; k < 64; k++)
                q[tq][kZigzag[k]] = pq ? u16(be16(s + i + 1 + 2 * k)) : s[i + 1 + k];
            qset[tq] = true;
            i += need;
        }
        return true;
    }

    Result<bool> dht(const u8 *s, size_t len) {
        size_t i = 0;
        while (i < len) {
            if (len - i < 17) return fail(Err::Corrupt, "short JPEG DHT");
            int tc = s[i] >> 4, th = s[i] & 15;
            if (tc > 1 || th > 3) return fail(Err::Corrupt, "bad JPEG DHT");
            int total = 0;
            for (int k = 0; k < 16; k++) total += s[i + 1 + k];
            if (total > 256 || len - i - 17 < size_t(total)) return fail(Err::Corrupt, "bad JPEG DHT counts");
            Huff &h = tc ? ac[th] : dc[th];
            if (!build_huff(h, s + i + 1, s + i + 17, total)) return fail(Err::Corrupt, "bad JPEG Huffman table");
            i += 17 + size_t(total);
        }
        return true;
    }

    // Decodes one block into comp c at block coordinates (bx, by). false: entropy data is broken.
    bool block(BitIn &b, Comp &c, size_t bx, size_t by) {
        i32 coef[64] = {};
        const u16 *qt = q[c.tq];
        int t = decode_sym(b, dc[c.td]);
        if (t < 0 || t > 15) return false;
        i32 diff = t ? extend(b.bits(t), t) : 0;
        c.pred += diff;
        if (c.pred > 65535 || c.pred < -65535) return false;
        auto deq = [](i64 v, u16 qv) { i64 r = v * qv; return i32(r < -32767 ? -32767 : r > 32767 ? 32767 : r); };
        coef[0] = deq(c.pred, qt[0]);
        const Huff &ha = ac[c.ta];
        for (int k = 1; k < 64;) {
            int rs = decode_sym(b, ha);
            if (rs < 0) return false;
            int r = rs >> 4, s = rs & 15;
            if (s == 0) {
                if (r != 15) break;  // EOB
                k += 16;
                continue;
            }
            k += r;
            if (k > 63) return false;
            int z = kZigzag[k];
            coef[z] = deq(extend(b.bits(s), s), qt[z]);
            k++;
        }
        if (by * 8 + 8 > c.prows || bx * 8 + 8 > c.stride) return true;  // cannot happen; be safe
        idct_block(coef, c.plane.data() + by * 8 * c.stride + bx * 8, c.stride);
        return true;
    }

    // Progressive: one block's part of the current scan (T.81 G.1.2), into its coefficients.
    bool block_prog(BitIn &b, Comp &c, size_t bx, size_t by) {
        if (by * 8 >= c.prows || bx * 8 >= c.stride) return true;
        int16_t *co = c.coef.data() + (by * c.bw + bx) * 64;
        if (ss == 0) {  // DC
            if (ah == 0) {
                int t = decode_sym(b, dc[c.td]);
                if (t < 0 || t > 15) return false;
                c.pred += t ? extend(b.bits(t), t) : 0;
                if (c.pred > 65535 || c.pred < -65535) return false;
                co[0] = int16_t(c.pred * (1 << al));
            } else if (b.bits(1)) {
                co[0] = int16_t(co[0] | (1 << al));
            }
            return true;
        }
        const Huff &ha = ac[c.ta];
        if (ah == 0) {  // AC first
            if (eobrun) { eobrun--; return true; }
            for (int k = ss; k <= se;) {
                int rs = decode_sym(b, ha);
                if (rs < 0) return false;
                int r = rs >> 4, sz = rs & 15;
                if (sz == 0) {
                    if (r < 15) {
                        eobrun = (1u << r) - 1;
                        if (r) eobrun += b.bits(r);
                        break;
                    }
                    k += 16;
                    continue;
                }
                k += r;
                if (k > 63) return false;
                co[kZigzag[k]] = int16_t(extend(b.bits(sz), sz) * (1 << al));
                k++;
            }
            return true;
        }
        // AC refinement
        const int bit = 1 << al;
        auto refine = [&](int16_t *p) {
            if (*p != 0 && b.bits(1) && (*p & bit) == 0) *p = int16_t(*p >= 0 ? *p + bit : *p - bit);
        };
        int k = ss;
        if (eobrun) {
            eobrun--;
            for (; k <= se; k++) refine(&co[kZigzag[k]]);
            return true;
        }
        while (k <= se) {
            int rs = decode_sym(b, ha);
            if (rs < 0) return false;
            int r = rs >> 4, sz = rs & 15, val = 0;
            if (sz == 0) {
                if (r < 15) {
                    eobrun = (1u << r) - 1;
                    if (r) eobrun += b.bits(r);
                    r = 64;  // refine the rest of this block
                }
            } else {
                if (sz != 1) return false;
                val = b.bits(1) ? bit : -bit;
            }
            while (k <= se) {
                int16_t *p = &co[kZigzag[k++]];
                if (*p != 0) refine(p);
                else {
                    if (r == 0) {
                        if (val) *p = int16_t(val);
                        break;
                    }
                    r--;
                }
            }
        }
        return true;
    }

    // Progressive: dequantize and transform every block once all scans are in.
    void finish_progressive() {
        for (int i = 0; i < nc; i++) {
            Comp &c = comp[i];
            const u16 *qt = q[c.tq];
            const size_t bh = c.prows / 8;
            for (size_t by = 0; by < bh; by++)
                for (size_t bx = 0; bx < c.bw; bx++) {
                    const int16_t *co = c.coef.data() + (by * c.bw + bx) * 64;
                    i32 v[64];
                    for (int k = 0; k < 64; k++) {
                        i64 r = i64(co[k]) * qt[k];
                        v[k] = i32(r < -32767 ? -32767 : r > 32767 ? 32767 : r);
                    }
                    idct_block(v, c.plane.data() + by * 8 * c.stride + bx * 8, c.stride);
                }
        }
    }

    // At a restart boundary: realign to the RSTn marker that should follow. false: none found.
    bool restart_sync(BitIn &b) {
        size_t p = b.pos;
        b.reset();
        // with a marker hit, p is at the FF; otherwise look ahead a little for the RST (lenient)
        for (size_t lim = std::min(in.n, p + 4096); p + 1 < lim; p++) {
            if (in.p[p] == 0xFF && in.p[p + 1] >= 0xD0 && in.p[p + 1] <= 0xD7) {
                b.pos = p + 2;
                return true;
            }
            if (in.p[p] == 0xFF && in.p[p + 1] != 0x00 && in.p[p + 1] != 0xFF) break;  // another marker
        }
        b.pos = p;
        return false;
    }

    // SOS header in s[0..len), entropy data at in[pos...]. Returns the position after the scan.
    Result<size_t> sos(const u8 *s, size_t len, size_t pos) {
        if (!frame) return fail(Err::Corrupt, "JPEG scan before frame");
        if (len < 1) return fail(Err::Corrupt, "short JPEG SOS");
        int ns = s[0];
        if (ns < 1 || ns > 4 || len < 1 + size_t(ns) * 2 + 3) return fail(Err::Corrupt, "bad JPEG SOS");
        int idx[4];
        for (int i = 0; i < ns; i++) {
            int id = s[1 + i * 2], tables = s[2 + i * 2];
            idx[i] = -1;
            for (int j = 0; j < nc; j++)
                if (comp[j].id == id) idx[i] = j;
            if (idx[i] < 0) return fail(Err::Corrupt, "JPEG scan names an unknown component");
            for (int j = 0; j < i; j++)
                if (idx[j] == idx[i]) return fail(Err::Corrupt, "JPEG scan repeats a component");
            Comp &c = comp[idx[i]];
            c.td = tables >> 4;
            c.ta = tables & 15;
            if (progressive) {
                ss = s[1 + 2 * ns];
                se = s[2 + 2 * ns];
                ah = s[3 + 2 * ns] >> 4;
                al = s[3 + 2 * ns] & 15;
                if (ss > 63 || se > 63 || ss > se || al > 13 || (ss > 0 && ns != 1) || (ss == 0 && se != 0))
                    return fail(Err::Corrupt, "bad progressive JPEG scan");
                const bool need_dc = ss == 0 && ah == 0, need_ac = ss > 0;
                if (c.td > 3 || c.ta > 3 || (need_dc && !dc[c.td].present) || (need_ac && !ac[c.ta].present))
                    return fail(Err::Corrupt, "JPEG scan uses a missing Huffman table");
            } else if (c.td > 3 || c.ta > 3 || !dc[c.td].present || !ac[c.ta].present)
                return fail(Err::Corrupt, "JPEG scan uses a missing Huffman table");
            if (!qset[c.tq]) return fail(Err::Corrupt, "JPEG scan uses a missing quantization table");
            c.pred = 0;
        }
        int blocks_in_mcu = 0;
        for (int i = 0; i < ns; i++) blocks_in_mcu += comp[idx[i]].h * comp[idx[i]].v;
        if (ns > 1 && blocks_in_mcu > 10) return fail(Err::Corrupt, "JPEG MCU too large");

        BitIn b{in.p, in.n, pos};
        eobrun = 0;
        size_t nx, ny;
        if (ns == 1) {
            const Comp &c = comp[idx[0]];
            nx = size_t((c.cw + 7) / 8);
            ny = size_t((c.ch + 7) / 8);
        } else {
            nx = size_t(mcux);
            ny = size_t(mcuy);
        }
        u64 total = u64(nx) * ny, done = 0;
        any_scan = true;
        bool ok = true;
        for (size_t my = 0; my < ny && ok; my++) {
            for (size_t mx = 0; mx < nx && ok; mx++, done++) {
                if (restart && done && done % restart == 0) {
                    if (!restart_sync(b)) { ok = false; break; }
                    for (int i = 0; i < ns; i++) comp[idx[i]].pred = 0;
                    eobrun = 0;
                }
                auto one = [&](Comp &c, size_t bx, size_t by) { return progressive ? block_prog(b, c, bx, by) : block(b, c, bx, by); };
                if (ns == 1) {
                    ok = one(comp[idx[0]], mx, my);
                } else {
                    for (int i = 0; i < ns && ok; i++) {
                        Comp &c = comp[idx[i]];
                        for (int v = 0; v < c.v && ok; v++)
                            for (int h = 0; h < c.h && ok; h++)
                                ok = one(c, mx * size_t(c.h) + size_t(h), my * size_t(c.v) + size_t(v));
                    }
                }
            }
        }
        (void)total;
        return b.pos;
    }

    // Full-resolution samples of component i (W x H), upsampled as libjpeg does.
    std::vector<u8> upsample(int i) const {
        const Comp &c = comp[i];
        std::vector<u8> o(size_t(W) * size_t(H));
        int fx = hmax / c.h, fy = vmax / c.v;
        bool exact = hmax % c.h == 0 && vmax % c.v == 0;
        const u8 *pl = c.plane.data();
        auto at = [&](int x, int y) -> int {
            x = std::clamp(x, 0, c.cw - 1);
            y = std::clamp(y, 0, c.ch - 1);
            return pl[size_t(y) * c.stride + size_t(x)];
        };
        if (exact && fx == 2 && fy == 1 && c.cw > 2) {  // h2v1 fancy
            for (int y = 0; y < H; y++) {
                u8 *d = o.data() + size_t(y) * size_t(W);
                for (int x = 0; x < W; x++) {
                    int sx = x >> 1, n = at(sx, y) * 3;
                    d[x] = u8((x & 1) ? (n + at(sx + 1, y) + 2) >> 2 : (n + at(sx - 1, y) + 1) >> 2);
                }
            }
        } else if (exact && fx == 2 && fy == 2 && c.cw > 2) {  // h2v2 fancy (triangle)
            for (int y = 0; y < H; y++) {
                u8 *d = o.data() + size_t(y) * size_t(W);
                int sy = y >> 1, ny = (y & 1) ? sy + 1 : sy - 1;
                auto colsum = [&](int sx) { return at(sx, sy) * 3 + at(sx, ny); };
                for (int x = 0; x < W; x++) {
                    int sx = x >> 1, t = colsum(sx) * 3;
                    d[x] = u8((x & 1) ? (t + colsum(sx + 1) + 7) >> 4 : (t + colsum(sx - 1) + 8) >> 4);
                }
            }
        } else {  // replicate
            for (int y = 0; y < H; y++) {
                u8 *d = o.data() + size_t(y) * size_t(W);
                int sy = int(i64(y) * c.v / vmax);
                const u8 *srow = pl + size_t(std::min(sy, int(c.prows) - 1)) * c.stride;
                for (int x = 0; x < W; x++) d[x] = srow[std::min(size_t(i64(x) * c.h / hmax), c.stride - 1)];
            }
        }
        return o;
    }
};

struct YccTables {
    i32 cr_r[256], cb_b[256], cr_g[256], cb_g[256];
};

const YccTables &ycc() {
    static const YccTables t = [] {
        YccTables y{};
        constexpr i64 half = i64(1) << 15;
        auto fix = [](double v) { return i64(v * 65536.0 + 0.5); };
        for (int i = 0; i < 256; i++) {
            i64 x = i - 128;
            y.cr_r[i] = i32((fix(1.40200) * x + half) >> 16);
            y.cb_b[i] = i32((fix(1.77200) * x + half) >> 16);
            y.cr_g[i] = i32(-fix(0.71414) * x);
            y.cb_g[i] = i32(-fix(0.34414) * x + half);
        }
        return y;
    }();
    return t;
}

}  // namespace

Result<std::vector<u8>> dct_decode(Bytes in, u64 max_out, int *width, int *height, int *ncomp, int color_transform) {
    Jpeg j;
    j.in = in;
    size_t pos = 0;
    // SOI (tolerate leading junk)
    while (pos + 1 < in.n && !(in.p[pos] == 0xFF && in.p[pos + 1] == 0xD8)) pos++;
    if (pos + 1 >= in.n) return fail(Err::Corrupt, "no JPEG SOI marker");
    pos += 2;
    bool done = false;
    while (!done && pos + 1 < in.n) {
        if (in.p[pos] != 0xFF) { pos++; continue; }
        u8 m = in.p[pos + 1];
        if (m == 0xFF) { pos++; continue; }
        pos += 2;
        if (m == 0x00 || m == 0x01 || (m >= 0xD0 && m <= 0xD8)) continue;  // stuffing, TEM, RSTn, SOI
        if (m == 0xD9) break;                                              // EOI
        if (pos + 2 > in.n) break;
        size_t len = be16(in.p + pos);
        if (len < 2 || pos + len > in.n) {
            if (j.any_scan) break;
            return fail(Err::Corrupt, "JPEG segment overruns the data");
        }
        const u8 *s = in.p + pos + 2;
        size_t sl = len - 2;
        pos += len;
        switch (m) {
        case 0xC0: case 0xC1: TRYV(j.sof(s, sl, max_out)); break;
        case 0xC2:
            if (sl >= 6 && u64(s[1] << 8 | s[2]) * u64(s[3] << 8 | s[4]) * 2 * s[5] > 2 * max_out)  // coefficients
                return fail(Err::Budget, "progressive JPEG exceeds the budget");
            j.progressive = true;
            TRYV(j.sof(s, sl, max_out));
            break;
        case 0xC6: case 0xCA: case 0xCE: return fail(Err::Unsupported, "hierarchical or arithmetic-coded progressive JPEG");
        case 0xC3: case 0xC5: case 0xC7: case 0xC9: case 0xCB: case 0xCD: case 0xCF:
            return fail(Err::Unsupported, "lossless, hierarchical or arithmetic-coded JPEG");
        case 0xC4: TRYV(j.dht(s, sl)); break;
        case 0xDB: TRYV(j.dqt(s, sl)); break;
        case 0xDD:
            if (sl < 2) return fail(Err::Corrupt, "short JPEG DRI");
            j.restart = be16(s);
            break;
        case 0xEE:
            if (sl >= 12 && std::memcmp(s, "Adobe", 5) == 0) j.adobe = s[11];
            break;
        case 0xDA: {
            TRY(np, j.sos(s, sl, pos));
            pos = np;
            break;
        }
        case 0xDC: break;  // DNL after the first scan: height already known
        default: break;    // APPn, COM, ...
        }
    }
    if (!j.frame) return fail(Err::Corrupt, "JPEG without a frame");
    if (!j.any_scan) return fail(Err::Corrupt, "JPEG without a scan");
    if (j.progressive) j.finish_progressive();

    int nc = j.nc, W = j.W, H = j.H;
    bool transform;
    if (j.adobe >= 0) transform = j.adobe != 0;
    else if (color_transform >= 0) transform = color_transform != 0;
    else transform = nc == 3 && !(j.comp[0].id == 'R' && j.comp[1].id == 'G' && j.comp[2].id == 'B');
    if (nc == 1) transform = false;

    std::vector<u8> out(size_t(W) * size_t(H) * size_t(nc));
    std::vector<u8> full[4];
    for (int i = 0; i < nc; i++) full[i] = j.upsample(i);
    size_t npix = size_t(W) * size_t(H);
    if (nc == 1) {
        out = std::move(full[0]);
    } else if (!transform) {
        for (size_t k = 0; k < npix; k++)
            for (int i = 0; i < nc; i++) out[k * size_t(nc) + size_t(i)] = full[i][k];
    } else {
        const YccTables &t = ycc();
        for (size_t k = 0; k < npix; k++) {
            int y = full[0][k], cb = full[1][k], cr = full[2][k];
            u8 r = clamp8(y + t.cr_r[cr]);
            u8 g = clamp8(y + ((t.cb_g[cb] + t.cr_g[cr]) >> 16));
            u8 b = clamp8(y + t.cb_b[cb]);
            u8 *d = out.data() + k * size_t(nc);
            if (nc == 3) {
                d[0] = r; d[1] = g; d[2] = b;
            } else {  // YCCK -> CMYK
                d[0] = u8(255 - r); d[1] = u8(255 - g); d[2] = u8(255 - b); d[3] = full[3][k];
            }
        }
    }
    if (width) *width = W;
    if (height) *height = H;
    if (ncomp) *ncomp = nc;
    return out;
}

}  // namespace parrocha
