// JPXDecode: a JPEG 2000 Part 1 decoder written from ITU-T T.800 (Annexes A-G and I).
//   Annex A  codestream syntax (main / tile-part headers, markers)
//   Annex B  image, tile, sub-band, precinct and code-block geometry; tag trees; packet headers; progressions
//   Annex C  MQ arithmetic decoder
//   Annex D  coefficient bit modelling (EBCOT tier 1)
//   Annex E  quantization
//   Annex F  inverse discrete wavelet transform (5/3 integer lifting, 9/7 float lifting)
//   Annex G  DC level shift and multiple-component transforms
//   Annex H  region of interest (max-shift)
//   Annex I  JP2 file format boxes
// Deterministic: integer arithmetic except the 9/7 wavelet and ICT (float, no contraction).
#include "jpx.hpp"

#include <climits>
#include <cmath>
#include <memory>
#include <tuple>
#include <type_traits>

#include "../base/pool.hpp"

namespace parrocha {

namespace {

inline u32 be16(const u8 *p) { return u32(p[0]) << 8 | p[1]; }
inline u32 be32(const u8 *p) { return u32(p[0]) << 24 | u32(p[1]) << 16 | u32(p[2]) << 8 | p[3]; }
inline u64 ceil_div(u64 a, u64 b) { return a / b + (a % b != 0); }
inline u64 ceil_shr(u64 a, u32 s) { return s >= 64 ? u64(a != 0) : (a >> s) + ((a & ((u64(1) << s) - 1)) != 0); }
inline u64 shl_sat(u64 a, u32 s) {  // a << s, saturated (geometry beyond 2^62 is never reached by a valid image)
    if (a == 0) return 0;
    if (s >= 62 || a > (u64(1) << (62 - s))) return u64(1) << 62;
    return a << s;
}
inline u64 mul_sat(u64 a, u64 b) {
    u64 r;
    return mul_ok(a, b, &r) && r < (u64(1) << 62) ? r : u64(1) << 62;
}
inline int floor_log2(u32 v) { return v ? 31 - __builtin_clz(v) : 0; }

constexpr i32 kMaxCoef = 1 << 28;  // coefficient / sample magnitude bound: keeps the integer lifting overflow-free
inline i32 clampc(i64 v) { return v < -kMaxCoef ? -kMaxCoef : v > kMaxCoef ? kMaxCoef : i32(v); }

// ------------------------------------------------------------------------------------------ parameters

struct CompCod {
    u8 nl = 0, xcb = 6, ycb = 6, style = 0, rev = 0;
    u8 pp[33];  // per resolution: low nibble PPx, high nibble PPy (15 / 15 without user precincts)
    CompCod() { std::memset(pp, 0xFF, sizeof pp); }
};
struct CompQcd {
    u8 style = 0, guard = 2;
    u16 n = 0;
    u16 v[97] = {};  // style 0: exponent << 3; 1 / 2: exponent << 11 | mantissa
};
struct Poc {
    u32 rs = 0, re = 0, cs = 0, ce = 0, lye = 0;
    u8 prog = 0;
};
struct CompSiz {
    u8 prec = 8;
    bool sgn = false;
    u8 dx = 1, dy = 1;
};

// Markers of one header (main or tile), resolved by precedence afterwards (Annex A.6: tile COC > tile COD >
// main COC > main COD; likewise for QCC / QCD).
struct Header {
    bool cod = false, qcd = false;
    u8 scod = 0, prog = 0, mct = 0;
    u32 layers = 1;
    CompCod cod_c;
    CompQcd qcd_q;
    std::vector<u8> coc_set, qcc_set, rgn_set;
    std::vector<CompCod> coc;
    std::vector<CompQcd> qcc;
    std::vector<u8> rgn;
    std::vector<Poc> poc;
    explicit Header(size_t nc) : coc_set(nc, 0), qcc_set(nc, 0), rgn_set(nc, 0), coc(nc), qcc(nc), rgn(nc, 0) {}
};

struct Params {
    u8 scod = 0, prog = 0, mct = 0;
    u32 layers = 1;
    std::vector<CompCod> cc;
    std::vector<CompQcd> qc;
    std::vector<u8> roi;
    std::vector<Poc> poc;
};

void apply_header(Params &p, const Header &h) {
    if (h.cod) {
        p.scod = h.scod;
        p.prog = h.prog;
        p.mct = h.mct;
        p.layers = h.layers;
    }
    for (size_t c = 0; c < p.cc.size(); c++) {
        if (h.coc_set[c]) p.cc[c] = h.coc[c];
        else if (h.cod) p.cc[c] = h.cod_c;
        if (h.qcc_set[c]) p.qc[c] = h.qcc[c];
        else if (h.qcd) p.qc[c] = h.qcd_q;
        if (h.rgn_set[c]) p.roi[c] = h.rgn[c];
    }
    if (!h.poc.empty()) p.poc = h.poc;
}

bool parse_spcod(const u8 *p, size_t n, bool user_prec, CompCod &c) {
    if (n < 5) return false;
    c.nl = p[0];
    c.xcb = u8(p[1] + 2);
    c.ycb = u8(p[2] + 2);
    c.style = p[3];
    c.rev = p[4];
    if (c.nl > 32 || p[1] > 8 || p[2] > 8 || c.xcb + c.ycb > 12 || c.rev > 1) return false;
    std::memset(c.pp, 0xFF, sizeof c.pp);
    if (user_prec) {
        if (n < size_t(5) + c.nl + 1) return false;
        for (int r = 0; r <= c.nl; r++) c.pp[r] = p[5 + r];
    }
    return true;
}

bool parse_q(const u8 *p, size_t n, CompQcd &q) {
    if (n < 1) return false;
    q.style = p[0] & 0x1F;
    q.guard = p[0] >> 5;
    if (q.style == 0) {
        q.n = u16(std::min<size_t>(n - 1, 97));
        for (int i = 0; i < q.n; i++) q.v[i] = p[1 + i];
    } else if (q.style == 1 || q.style == 2) {
        q.n = u16(std::min<size_t>((n - 1) / 2, q.style == 1 ? 1 : 97));
        for (int i = 0; i < q.n; i++) q.v[i] = u16(be16(p + 1 + 2 * i));
    } else {
        return false;
    }
    return q.n > 0;
}

// One marker segment of a main or tile-part header.
Result<bool> parse_marker(u32 m, const u8 *p, size_t n, Header &h, u32 nc) {
    const size_t ci = nc < 257 ? 1 : 2;
    auto comp = [&](const u8 *q) -> u32 { return ci == 1 ? q[0] : be16(q); };
    switch (m) {
    case 0xFF52:  // COD
        if (n < 5 || !parse_spcod(p + 5, n - 5, p[0] & 1, h.cod_c)) return fail(Err::Corrupt, "JPX: bad COD");
        h.cod = true;
        h.scod = p[0];
        h.prog = p[1];
        h.layers = be16(p + 2);
        h.mct = p[4];
        if (h.layers == 0 || h.prog > 4) return fail(Err::Corrupt, "JPX: bad COD");
        return true;
    case 0xFF53: {  // COC
        if (n < ci + 1) return fail(Err::Corrupt, "JPX: bad COC");
        u32 c = comp(p);
        if (c >= nc) return fail(Err::Corrupt, "JPX: COC component");
        if (!parse_spcod(p + ci + 1, n - ci - 1, p[ci] & 1, h.coc[c])) return fail(Err::Corrupt, "JPX: bad COC");
        h.coc_set[c] = 1;
        return true;
    }
    case 0xFF5C:  // QCD
        if (!parse_q(p, n, h.qcd_q)) return fail(Err::Corrupt, "JPX: bad QCD");
        h.qcd = true;
        return true;
    case 0xFF5D: {  // QCC
        if (n < ci + 1) return fail(Err::Corrupt, "JPX: bad QCC");
        u32 c = comp(p);
        if (c >= nc || !parse_q(p + ci, n - ci, h.qcc[c])) return fail(Err::Corrupt, "JPX: bad QCC");
        h.qcc_set[c] = 1;
        return true;
    }
    case 0xFF5E: {  // RGN (max-shift only: Srgn = 0)
        if (n < ci + 2) return fail(Err::Corrupt, "JPX: bad RGN");
        u32 c = comp(p);
        if (c >= nc) return fail(Err::Corrupt, "JPX: RGN component");
        if (p[ci] == 0) {
            h.rgn[c] = p[ci + 1];
            h.rgn_set[c] = 1;
        }
        return true;
    }
    case 0xFF5F: {  // POC
        const size_t es = 5 + 2 * ci;
        for (size_t o = 0; o + es <= n; o += es) {
            const u8 *q = p + o;
            Poc v;
            v.rs = q[0];
            v.cs = comp(q + 1);
            v.lye = be16(q + 1 + ci);
            v.re = q[3 + ci];
            v.ce = comp(q + 4 + ci);
            if (v.ce == 0) v.ce = ci == 1 ? 256 : 16384;
            v.prog = q[4 + 2 * ci];
            if (v.prog > 4) return fail(Err::Corrupt, "JPX: bad POC");
            h.poc.push_back(v);
        }
        return true;
    }
    default:
        return true;  // COM, TLM, PLM, PLT, CRG...: not needed
    }
}

// ------------------------------------------------------------------------------------------ geometry

struct TagTree {
    std::vector<i32> val, low;
    std::vector<u32> par;
    void init(u32 w, u32 h) {
        size_t tot = 0;
        u32 lw[40], lh[40];
        int nlv = 0;
        for (u32 a = w, b = h;; a = (a + 1) / 2, b = (b + 1) / 2) {
            lw[nlv] = a;
            lh[nlv] = b;
            nlv++;
            tot += size_t(a) * b;
            if ((a <= 1 && b <= 1) || nlv == 40) break;
        }
        val.assign(tot, INT32_MAX);
        low.assign(tot, 0);
        par.assign(tot, UINT32_MAX);
        size_t off = 0;
        for (int l = 0; l + 1 < nlv; l++) {
            const size_t noff = off + size_t(lw[l]) * lh[l];
            for (u32 y = 0; y < lh[l]; y++)
                for (u32 x = 0; x < lw[l]; x++) par[off + size_t(y) * lw[l] + x] = u32(noff + size_t(y / 2) * lw[l + 1] + x / 2);
            off = noff;
        }
    }
};

struct BitIn {  // packet header bits (B.10.1): after a 0xFF byte the next byte carries 7 bits
    const u8 *p = nullptr;
    size_t n = 0, pos = 0;
    u32 cur = 0;
    int left = 0;
    bool ff = false, over = false;
    int bit() {
        if (left == 0) {
            if (pos >= n) {
                over = true;
                return 0;
            }
            const u8 b = p[pos++];
            cur = b;
            left = ff ? 7 : 8;
            ff = b == 0xFF;
        }
        left--;
        return int(cur >> left) & 1;
    }
    u32 bits(int k) {
        u32 v = 0;
        while (k-- > 0) v = v << 1 | u32(bit());
        return v;
    }
    void align() {
        left = 0;
        if (ff) {
            if (pos < n) pos++;
            ff = false;
        }
    }
};

// Returns 1 when the leaf's value is below thr, 0 when not, -1 when the header ran out (B.10.2).
int tt_decode(TagTree &t, BitIn &b, u32 leaf, i32 thr) {
    u32 stk[40];
    int n = 0;
    for (u32 i = leaf; i != UINT32_MAX && n < 40; i = t.par[i]) stk[n++] = i;
    i32 low = 0;
    for (int k = n - 1; k >= 0; k--) {
        const u32 i = stk[k];
        if (low > t.low[i]) t.low[i] = low;
        else low = t.low[i];
        while (low < thr && low < t.val[i]) {
            if (b.bit()) t.val[i] = low;
            else low++;
            if (b.over) return -1;
        }
        t.low[i] = low;
    }
    return t.val[leaf] < thr ? 1 : 0;
}

struct Seg {
    u32 len, passes;
};

struct CodeBlock {
    std::vector<u8> data;
    std::vector<Seg> segs;
    u32 x0 = 0, y0 = 0, x1 = 0, y1 = 0;  // band coordinates
    u32 npasses = 0;
    i32 zbp = 0;
    u8 lblock = 3;
    bool incl = false;
};

struct Band {
    u8 orient = 0;  // 0 LL, 1 HL, 2 LH, 3 HH
    u64 x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    u32 offx = 0, offy = 0;  // position in the tile-component plane (Mallat layout)
    u64 gx0 = 0, gy0 = 0;    // first code-block index
    u32 gw = 0, gh = 0;      // code-blocks across / down
    u8 cbw = 6, cbh = 6;     // code-block size exponents
    int mb = 0;              // magnitude bit-planes (with the ROI shift)
    float delta = 1;
    std::vector<CodeBlock> cbs;
};

struct Precinct {
    u32 next_layer = 0;
    i32 trees = -1;  // index into Tile::trees, made on first use
};

struct Res {
    u64 x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    u8 ppx = 15, ppy = 15;
    u64 pcx0 = 0, pcy0 = 0;  // first precinct index
    u32 npw = 0, nph = 0;
    int nbands = 0;
    Band bands[3];
    std::vector<Precinct> prec;
};

struct TComp {
    u64 x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    CompCod cod;
    int nl = 0;      // levels coded
    int dec_nl = 0;  // levels to undo (nl - reduce)
    u8 roi = 0;
    std::vector<Res> res;
    u32 w = 0, h = 0;  // plane size: resolution dec_nl, the finest one decoded
    std::vector<i32> pi;
    std::vector<float> pf;
};

struct PTrees {
    TagTree incl[3], zbp[3];
    u32 cx0[3], cy0[3], cw[3], ch[3];
};

// Code-block rectangle (in the band's code-block grid) of precinct pidx for band b of resolution rs.
void prec_band(const Res &rs, const Band &b, int r, u32 pidx, u32 *cx0, u32 *cy0, u32 *cw, u32 *ch) {
    *cw = *ch = *cx0 = *cy0 = 0;
    if (!b.gw || !b.gh) return;
    const u64 kx = rs.pcx0 + pidx % rs.npw, ky = rs.pcy0 + pidx / rs.npw;
    const u32 sx = r ? rs.ppx - 1u : rs.ppx, sy = r ? rs.ppy - 1u : rs.ppy;
    const u64 px0 = shl_sat(kx, sx), px1 = shl_sat(kx + 1, sx), py0 = shl_sat(ky, sy), py1 = shl_sat(ky + 1, sy);
    const u64 ax0 = std::max(px0, b.x0), ax1 = std::min(px1, b.x1), ay0 = std::max(py0, b.y0), ay1 = std::min(py1, b.y1);
    if (ax0 >= ax1 || ay0 >= ay1) return;
    const u64 c0 = (ax0 >> b.cbw), c1 = ceil_shr(ax1, b.cbw), r0 = (ay0 >> b.cbh), r1 = ceil_shr(ay1, b.cbh);
    *cx0 = u32(c0 - b.gx0);
    *cy0 = u32(r0 - b.gy0);
    *cw = u32(c1 - c0);
    *ch = u32(r1 - r0);
}

// ------------------------------------------------------------------------------------------ MQ decoder (Annex C)

struct QeRow {
    u16 qe;
    u8 nmps, nlps, sw;
};
constexpr QeRow kQe[47] = {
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

struct Cx {
    u8 i, mps;
};

struct MQ {
    const u8 *p = nullptr;
    size_t n = 0, pos = 0;  // p[pos] is the byte B last brought into C
    u32 c = 0, a = 0;
    int ct = 0;
    void bytein() {
        const u8 b = pos < n ? p[pos] : 0xFF;
        if (b == 0xFF) {
            const u8 b1 = pos + 1 < n ? p[pos + 1] : 0xFF;
            if (b1 > 0x8F) {  // a marker (or the end of the segment): ones from here on
                c += 0xFF00;
                ct = 8;
            } else {
                pos++;
                c += u32(b1) << 9;
                ct = 7;
            }
        } else {
            pos++;
            c += u32(pos < n ? p[pos] : 0xFF) << 8;
            ct = 8;
        }
    }
    void init(const u8 *d, size_t len) {
        p = d;
        n = len;
        pos = 0;
        c = u32(n ? p[0] : 0xFF) << 16;
        bytein();
        c <<= 7;
        ct -= 7;
        a = 0x8000;
    }
    inline int decode(Cx &cx) {
        const QeRow &q = kQe[cx.i];
        const u32 qe = q.qe;
        int d;
        a -= qe;
        if ((c >> 16) >= qe) {  // the upper sub-interval: MPS unless the exchange applies
            c -= qe << 16;
            if (a & 0x8000) return cx.mps;
            if (a < qe) {
                d = 1 - cx.mps;
                if (q.sw) cx.mps = u8(1 - cx.mps);
                cx.i = q.nlps;
            } else {
                d = cx.mps;
                cx.i = q.nmps;
            }
        } else {
            if (a < qe) {
                a = qe;
                d = cx.mps;
                cx.i = q.nmps;
            } else {
                a = qe;
                d = 1 - cx.mps;
                if (q.sw) cx.mps = u8(1 - cx.mps);
                cx.i = q.nlps;
            }
        }
        do {
            if (ct == 0) bytein();
            a <<= 1;
            c <<= 1;
            ct--;
        } while (!(a & 0x8000));
        return d;
    }
};

struct RawIn {  // bypass ("lazy") passes: raw bits, a 0 bit stuffed after each 0xFF (D.6)
    const u8 *p = nullptr;
    size_t n = 0, pos = 0;
    u32 c = 0;
    int ct = 0;
    void init(const u8 *d, size_t len) {
        p = d;
        n = len;
        pos = 0;
        c = 0;
        ct = 0;
    }
    inline int bit() {
        if (ct == 0) {
            const u8 b = pos < n ? p[pos++] : 0xFF;
            ct = c == 0xFF ? 7 : 8;
            c = b;
        }
        ct--;
        return int(c >> ct) & 1;
    }
};

// ------------------------------------------------------------------------------------------ tier 1 (Annex D)

// Per-coefficient state: significance of the 8 neighbours, sign of the 4 direct ones, own flags.
enum : u16 {
    F_N = 1, F_S = 2, F_W = 4, F_E = 8, F_NW = 16, F_NE = 32, F_SW = 64, F_SE = 128,
    F_NNEG = 256, F_SNEG = 512, F_WNEG = 1024, F_ENEG = 2048,
    F_SIG = 4096, F_VIS = 8192, F_REF = 16384, F_NEG = 32768,
};
constexpr u16 kCausalMask = u16(~(F_S | F_SW | F_SE | F_SNEG));

struct Luts {
    u8 zc[4][256];
    u8 sc[256];  // context (9..13) << 1 | xor bit
};

Luts make_luts() {
    Luts L{};
    for (int o = 0; o < 4; o++)
        for (int f = 0; f < 256; f++) {
            int h = ((f >> 2) & 1) + ((f >> 3) & 1), v = (f & 1) + ((f >> 1) & 1), d = __builtin_popcount(unsigned(f >> 4) & 15u);
            int ctx;
            if (o == 3) {
                const int hv = h + v;
                ctx = d >= 3 ? 8 : d == 2 ? (hv >= 1 ? 7 : 6) : d == 1 ? (hv >= 2 ? 5 : hv == 1 ? 4 : 3) : (hv >= 2 ? 2 : hv == 1 ? 1 : 0);
            } else {
                if (o == 1) std::swap(h, v);
                ctx = h == 2 ? 8 : h == 1 ? (v >= 1 ? 7 : d >= 1 ? 6 : 5) : v == 2 ? 4 : v == 1 ? 3 : d >= 2 ? 2 : d == 1 ? 1 : 0;
            }
            L.zc[o][f] = u8(ctx);
        }
    for (int f = 0; f < 256; f++) {
        auto contrib = [&](int sig, int neg) { return (f >> sig & 1) ? ((f >> neg & 1) ? -1 : 1) : 0; };
        int V = std::clamp(contrib(0, 4) + contrib(1, 5), -1, 1), H = std::clamp(contrib(2, 6) + contrib(3, 7), -1, 1);
        int ctx, x = 0;
        if (H == 0 && V == 0) ctx = 9;
        else if (H == 0) { ctx = 10; x = V < 0; }
        else { ctx = H > 0 ? (V > 0 ? 13 : V == 0 ? 12 : 11) : (V < 0 ? 13 : V == 0 ? 12 : 11); x = H < 0; }
        L.sc[f] = u8(ctx << 1 | x);
    }
    return L;
}

const Luts &luts() {
    static const Luts L = make_luts();
    return L;
}

enum : u8 { CB_BYPASS = 1, CB_RESET = 2, CB_TERMALL = 4, CB_CAUSAL = 8, CB_PTERM = 16, CB_SEGSYM = 32 };

u32 seg_end(u8 style, u32 k) {
    if (style & CB_TERMALL) return k + 1;
    if (style & CB_BYPASS) {
        if (k < 10) return 10;
        return (k - 10) % 3 == 0 ? k + 2 : k + 1;
    }
    return UINT32_MAX;
}
bool seg_start(u8 style, u32 k) {
    return k == 0 || (style & CB_TERMALL) || ((style & CB_BYPASS) && k >= 10 && (k - 10) % 3 != 1);
}

struct T1 {
    std::vector<u16> f;
    std::vector<u32> m;
    Cx cx[19];
    MQ mq;
    RawIn raw;
    bool is_raw = false;
    void reset_cx() {
        for (auto &c : cx) c = {0, 0};
        cx[0] = {4, 0};
        cx[17] = {3, 0};
        cx[18] = {46, 0};
    }
};

// Decodes one code-block into the tile-component plane (pi: reversible integers, pf: irreversible floats).
void t1_decode(T1 &t, const CodeBlock &cb, const Band &b, u8 style, int roi, bool rev, i32 *pi, float *pf, size_t stride) {
    const int w = int(cb.x1 - cb.x0), h = int(cb.y1 - cb.y0);
    if (w <= 0 || h <= 0 || cb.segs.empty()) return;
    const int top = b.mb - 1 - cb.zbp;
    if (top < 0 || top > 30) return;
    const size_t fs = size_t(w) + 2;
    t.f.assign(fs * size_t(h + 2), 0);
    t.m.assign(size_t(w) * size_t(h), 0);
    t.reset_cx();
    const Luts &L = luts();
    const u8 *zc = L.zc[b.orient];
    u16 *F = t.f.data();
    u32 *M = t.m.data();
    const bool causal = style & CB_CAUSAL;
    auto setsig = [&](size_t i, int neg) {
        F[i] |= u16(F_SIG | (neg ? F_NEG : 0));
        F[i - fs] |= u16(F_S | (neg ? F_SNEG : 0));
        F[i + fs] |= u16(F_N | (neg ? F_NNEG : 0));
        F[i - 1] |= u16(F_E | (neg ? F_ENEG : 0));
        F[i + 1] |= u16(F_W | (neg ? F_WNEG : 0));
        F[i - fs - 1] |= F_SE;
        F[i - fs + 1] |= F_SW;
        F[i + fs - 1] |= F_NE;
        F[i + fs + 1] |= F_NW;
    };
    auto fmask = [&](u16 f, int y) -> u16 { return causal && (y & 3) == 3 ? u16(f & kCausalMask) : f; };
    auto sign = [&](u16 fm) -> int {
        if (t.is_raw) return t.raw.bit();
        const u8 s = L.sc[(fm & 0xF) | ((fm >> 4) & 0xF0)];
        return t.mq.decode(t.cx[s >> 1]) ^ (s & 1);
    };
    auto pass_sp = [&](int p) {
        for (int y0 = 0; y0 < h; y0 += 4) {
            const int y1 = std::min(h, y0 + 4);
            for (int x = 0; x < w; x++)
                for (int y = y0; y < y1; y++) {
                    const size_t i = size_t(y + 1) * fs + size_t(x + 1);
                    const u16 fm = fmask(F[i], y);
                    if ((fm & F_SIG) || !(fm & 0xFF)) continue;
                    const int bit = t.is_raw ? t.raw.bit() : t.mq.decode(t.cx[zc[fm & 0xFF]]);
                    if (bit) {
                        setsig(i, sign(fm));
                        M[size_t(y) * size_t(w) + size_t(x)] = 3u << p;
                    }
                    F[i] |= F_VIS;
                }
        }
    };
    auto pass_mr = [&](int p) {
        for (int y0 = 0; y0 < h; y0 += 4) {
            const int y1 = std::min(h, y0 + 4);
            for (int x = 0; x < w; x++)
                for (int y = y0; y < y1; y++) {
                    const size_t i = size_t(y + 1) * fs + size_t(x + 1);
                    const u16 f = F[i];
                    if ((f & (F_SIG | F_VIS)) != F_SIG) continue;
                    int bit;
                    if (t.is_raw) bit = t.raw.bit();
                    else bit = t.mq.decode(t.cx[(f & F_REF) ? 16 : (fmask(f, y) & 0xFF) ? 15 : 14]);
                    u32 &m = M[size_t(y) * size_t(w) + size_t(x)];
                    m = (m & ~(3u << p)) | (u32(bit) << (p + 1)) | (1u << p);
                    F[i] |= F_REF;
                }
        }
    };
    auto pass_cu = [&](int p) {
        for (int y0 = 0; y0 < h; y0 += 4) {
            const int y1 = std::min(h, y0 + 4);
            for (int x = 0; x < w; x++) {
                int y = y0;
                const size_t i0 = size_t(y0 + 1) * fs + size_t(x + 1);
                if (y1 - y0 == 4 && !(F[i0] & (F_SIG | F_VIS | 0xFF)) && !(F[i0 + fs] & (F_SIG | F_VIS | 0xFF)) &&
                    !(F[i0 + 2 * fs] & (F_SIG | F_VIS | 0xFF)) && !(fmask(F[i0 + 3 * fs], 3) & (F_SIG | F_VIS | 0xFF))) {
                    if (!t.mq.decode(t.cx[17])) continue;
                    int r = t.mq.decode(t.cx[18]) << 1;
                    r |= t.mq.decode(t.cx[18]);
                    y = y0 + r;
                    const size_t i = size_t(y + 1) * fs + size_t(x + 1);
                    setsig(i, sign(fmask(F[i], y)));
                    M[size_t(y) * size_t(w) + size_t(x)] = 3u << p;
                    y++;
                }
                for (; y < y1; y++) {
                    const size_t i = size_t(y + 1) * fs + size_t(x + 1);
                    const u16 f = F[i];
                    if (!(f & (F_SIG | F_VIS))) {
                        const u16 fm = fmask(f, y);
                        if (t.mq.decode(t.cx[zc[fm & 0xFF]])) {
                            setsig(i, sign(fm));
                            M[size_t(y) * size_t(w) + size_t(x)] = 3u << p;
                        }
                    }
                    F[i] &= u16(~F_VIS);
                }
            }
        }
    };
    const u32 maxp = 3u * u32(top) + 1;
    u32 k = 0;
    size_t off = 0;
    for (const Seg &s : cb.segs) {
        if (k >= maxp) break;
        if (off + s.len > cb.data.size()) break;
        const u8 *d = cb.data.data() + off;
        off += s.len;
        const int ty = k == 0 ? 2 : int((k - 1) % 3);  // 0 SP, 1 MR, 2 CU
        t.is_raw = (style & CB_BYPASS) && k >= 10 && ty != 2;
        if (t.is_raw) t.raw.init(d, s.len);
        else t.mq.init(d, s.len);
        for (u32 j = 0; j < s.passes && k < maxp; j++, k++) {
            const int tk = k == 0 ? 2 : int((k - 1) % 3);
            const int p = top - int((k + 2) / 3);
            if (tk == 0) pass_sp(p);
            else if (tk == 1) pass_mr(p);
            else {
                pass_cu(p);
                if (style & CB_SEGSYM)
                    for (int q = 0; q < 4; q++) t.mq.decode(t.cx[18]);
            }
            if (style & CB_RESET) t.reset_cx();
        }
    }
    // Coefficients: M holds twice the magnitude (one fraction bit: the midpoint of the undecoded interval).
    const u32 roi_lim = roi > 0 && roi < 31 ? (1u << (roi + 1)) : 0;
    for (int y = 0; y < h; y++) {
        const size_t o = (size_t(b.offy) + (cb.y0 - b.y0) + size_t(y)) * stride + b.offx + (cb.x0 - b.x0);
        for (int x = 0; x < w; x++) {
            u32 m = M[size_t(y) * size_t(w) + size_t(x)];
            const bool neg = F[size_t(y + 1) * fs + size_t(x + 1)] & F_NEG;
            if (roi_lim && m >= roi_lim) m >>= roi;
            if (rev) {
                const i32 v = clampc(i64(m >> 1));
                pi[o + size_t(x)] = neg ? -v : v;
            } else {
                const float v = float(m) * 0.5f * b.delta;
                pf[o + size_t(x)] = neg ? -v : v;
            }
        }
    }
}

// ------------------------------------------------------------------------------------------ inverse DWT (Annex F)

// 1D synthesis on x[0..n), where x[0] sits at an odd coordinate when par = 1 (even coordinates are low-pass).
void idwt53(i32 *x, size_t n, int par) {
    if (n == 1) {
        if (par) x[0] /= 2;
        return;
    }
    auto at = [&](i64 k) -> i64 { return x[k < 0 ? -k : k >= i64(n) ? 2 * (i64(n) - 1) - k : k]; };
    for (i64 k = par; k < i64(n); k += 2) x[k] = clampc(i64(x[k]) - ((at(k - 1) + at(k + 1) + 2) >> 2));
    for (i64 k = 1 - par; k < i64(n); k += 2) x[k] = clampc(i64(x[k]) + ((at(k - 1) + at(k + 1)) >> 1));
}

constexpr float kAlpha = -1.586134342059924f, kBeta = -0.052980118572961f, kGamma = 0.882911075530934f,
                kDelta = 0.443506852043971f, kK = 1.230174104914001f, kInvK = float(1.0 / 1.230174104914001);

void idwt97(float *x, size_t n, int par) {
    if (n == 1) {
        if (par) x[0] *= 0.5f;
        return;
    }
    auto at = [&](i64 k) -> float { return x[k < 0 ? -k : k >= i64(n) ? 2 * (i64(n) - 1) - k : k]; };
    for (i64 k = par; k < i64(n); k += 2) x[k] *= kK;
    for (i64 k = 1 - par; k < i64(n); k += 2) x[k] *= kInvK;
    for (i64 k = par; k < i64(n); k += 2) x[k] -= kDelta * (at(k - 1) + at(k + 1));
    for (i64 k = 1 - par; k < i64(n); k += 2) x[k] -= kGamma * (at(k - 1) + at(k + 1));
    for (i64 k = par; k < i64(n); k += 2) x[k] -= kBeta * (at(k - 1) + at(k + 1));
    for (i64 k = 1 - par; k < i64(n); k += 2) x[k] -= kAlpha * (at(k - 1) + at(k + 1));
}

// Vertical synthesis on rows: rows[k] is a row of `w` values, k = 0..n-1 (same parity rule).
void idwt53_rows(i32 *const *rows, size_t n, size_t w, int par) {
    if (n == 1) {
        if (par)
            for (size_t c = 0; c < w; c++) rows[0][c] /= 2;
        return;
    }
    auto R = [&](i64 k) -> const i32 * { return rows[k < 0 ? -k : k >= i64(n) ? 2 * (i64(n) - 1) - k : k]; };
    for (i64 k = par; k < i64(n); k += 2) {
        i32 *o = rows[k];
        const i32 *a = R(k - 1), *b = R(k + 1);
        for (size_t c = 0; c < w; c++) o[c] = clampc(i64(o[c]) - ((i64(a[c]) + b[c] + 2) >> 2));
    }
    for (i64 k = 1 - par; k < i64(n); k += 2) {
        i32 *o = rows[k];
        const i32 *a = R(k - 1), *b = R(k + 1);
        for (size_t c = 0; c < w; c++) o[c] = clampc(i64(o[c]) + ((i64(a[c]) + b[c]) >> 1));
    }
}

void idwt97_rows(float *const *rows, size_t n, size_t w, int par) {
    if (n == 1) {
        if (par)
            for (size_t c = 0; c < w; c++) rows[0][c] *= 0.5f;
        return;
    }
    auto R = [&](i64 k) -> const float * { return rows[k < 0 ? -k : k >= i64(n) ? 2 * (i64(n) - 1) - k : k]; };
    auto scale = [&](i64 k0, float s) {
        for (i64 k = k0; k < i64(n); k += 2)
            for (size_t c = 0; c < w; c++) rows[k][c] *= s;
    };
    auto lift = [&](i64 k0, float co) {
        for (i64 k = k0; k < i64(n); k += 2) {
            float *o = rows[k];
            const float *a = R(k - 1), *b = R(k + 1);
            for (size_t c = 0; c < w; c++) o[c] -= co * (a[c] + b[c]);
        }
    };
    scale(par, kK);
    scale(1 - par, kInvK);
    lift(par, kDelta);
    lift(1 - par, kGamma);
    lift(par, kBeta);
    lift(1 - par, kAlpha);
}

// One level: the rw x rh region at the plane's top-left holds LL | HL over LH | HH (low parts lw x lh).
template <class T>
void idwt_level(T *plane, size_t stride, size_t rw, size_t rh, size_t lw, size_t lh, int px, int py, std::vector<T> &tmp) {
    if (!rw || !rh) return;
    tmp.resize(rw * rh);
    // Horizontal: each row, interleaved and lifted, lands at its interleaved vertical position in tmp.
    const int NT = int(std::min<size_t>(16, std::max<size_t>(1, rw * rh / 65536)));
    auto hpass = [&](size_t y0, size_t y1) {
        std::vector<T> line(rw);
        for (size_t y = y0; y < y1; y++) {
            const T *src = plane + y * stride;
            for (size_t j = 0; j < lw; j++) line[size_t(px) + 2 * j] = src[j];
            for (size_t j = 0; j + lw < rw; j++) line[size_t(1 - px) + 2 * j] = src[lw + j];
            if constexpr (std::is_same_v<T, i32>) idwt53(line.data(), rw, px);
            else idwt97(line.data(), rw, px);
            const size_t k = y < lh ? size_t(py) + 2 * y : size_t(1 - py) + 2 * (y - lh);
            std::memcpy(tmp.data() + k * rw, line.data(), rw * sizeof(T));
        }
    };
    auto vpass = [&](size_t c0, size_t c1) {
        std::vector<T *> rp(rh);
        for (size_t k = 0; k < rh; k++) rp[k] = tmp.data() + k * rw + c0;
        if constexpr (std::is_same_v<T, i32>) idwt53_rows(rp.data(), rh, c1 - c0, py);
        else idwt97_rows(rp.data(), rh, c1 - c0, py);
        for (size_t k = 0; k < rh; k++) std::memcpy(plane + k * stride + c0, tmp.data() + k * rw + c0, (c1 - c0) * sizeof(T));
    };
    if (NT <= 1) {
        hpass(0, rh);
        vpass(0, rw);
        return;
    }
    Pool::get().parallel_for(NT, [&](int t) { hpass(rh * size_t(t) / size_t(NT), rh * size_t(t + 1) / size_t(NT)); });
    Pool::get().parallel_for(NT, [&](int t) { vpass(rw * size_t(t) / size_t(NT), rw * size_t(t + 1) / size_t(NT)); });
}

// ------------------------------------------------------------------------------------------ codestream

struct TilePart {
    Bytes hdr;   // marker segments between SOT and SOD
    Bytes data;  // packet data
    i64 ppm = -1;  // index of its PPM chunk
};

struct Codestream {
    u64 X = 0, Y = 0, X0 = 0, Y0 = 0, TW = 0, TH = 0, TX0 = 0, TY0 = 0;
    u32 nc = 0, ntx = 0, nty = 0;
    std::vector<CompSiz> cs;
    Params main;
    std::vector<u8> ppm_buf;                      // the PPM marker data, concatenated
    std::vector<std::pair<size_t, size_t>> ppm;   // per tile-part, in codestream order: offset and length in ppm_buf
    u64 max_out = 0;
    std::vector<std::vector<TilePart>> tiles;
    // Output: one plane per component at its own (reduced) resolution, values 0..2^min(prec,16)-1.
    std::vector<std::vector<u16>> planes;
    std::vector<u64> pw, ph, px0, py0;  // plane size and origin (component coordinates at the reduced level)
    int reduce = 0;
};

struct Stream {
    const u8 *p = nullptr;
    size_t n = 0, pos = 0;
};

struct TileCtx {
    Codestream &C;
    Params P;
    u64 tx0 = 0, ty0 = 0, tx1 = 0, ty1 = 0;
    std::vector<TComp> tc;
    std::vector<u8> data, hdrbuf;
    Stream D, H;
    bool use_hdr = false;
    std::vector<PTrees> trees;
    explicit TileCtx(Codestream &c) : C(c) {}
};

struct Contrib {
    CodeBlock *cb;
    u32 len, passes;
    bool start;
};

// Reads one packet (B.9, B.10). False when the data ran out: the tile stops there.
bool read_packet(TileCtx &T, TComp &tc, int r, u32 pidx, u32 layer) {
    Res &rs = tc.res[size_t(r)];
    Precinct &pr = rs.prec[pidx];
    if (pr.next_layer != layer) return true;
    pr.next_layer++;
    Stream &D = T.D;
    if (D.pos + 6 <= D.n && D.p[D.pos] == 0xFF && D.p[D.pos + 1] == 0x91) D.pos += 6;  // SOP
    Stream &HS = T.use_hdr ? T.H : D;
    BitIn hb;
    hb.p = HS.p;
    hb.n = HS.n;
    hb.pos = HS.pos;
    static thread_local std::vector<Contrib> con;
    con.clear();
    if (hb.bit()) {
        if (pr.trees < 0) {
            PTrees pt;
            for (int b = 0; b < rs.nbands; b++) {
                prec_band(rs, rs.bands[b], r, pidx, &pt.cx0[b], &pt.cy0[b], &pt.cw[b], &pt.ch[b]);
                if (pt.cw[b] && pt.ch[b]) {
                    pt.incl[b].init(pt.cw[b], pt.ch[b]);
                    pt.zbp[b].init(pt.cw[b], pt.ch[b]);
                }
            }
            pr.trees = i32(T.trees.size());
            T.trees.push_back(std::move(pt));
        }
        PTrees &pt = T.trees[size_t(pr.trees)];
        const u8 style = tc.cod.style;
        for (int b = 0; b < rs.nbands; b++) {
            Band &bd = rs.bands[b];
            for (u32 cy = 0; cy < pt.ch[b]; cy++)
                for (u32 cx = 0; cx < pt.cw[b]; cx++) {
                    CodeBlock &cb = bd.cbs[size_t(pt.cy0[b] + cy) * bd.gw + pt.cx0[b] + cx];
                    const u32 leaf = cy * pt.cw[b] + cx;
                    int inc;
                    if (!cb.incl) inc = tt_decode(pt.incl[b], hb, leaf, i32(layer) + 1);
                    else inc = hb.bit();
                    if (inc < 0 || hb.over) return false;
                    if (!inc) continue;
                    if (!cb.incl) {
                        int k = 1;
                        for (;; k++) {
                            const int rz = tt_decode(pt.zbp[b], hb, leaf, k);
                            if (rz < 0) return false;
                            if (rz) break;
                            if (k > 80) return false;
                        }
                        cb.zbp = pt.zbp[b].val[leaf];
                        cb.incl = true;
                    }
                    u32 np;
                    if (!hb.bit()) np = 1;
                    else if (!hb.bit()) np = 2;
                    else {
                        u32 v = hb.bits(2);
                        if (v < 3) np = 3 + v;
                        else {
                            v = hb.bits(5);
                            np = v < 31 ? 6 + v : 37 + hb.bits(7);
                        }
                    }
                    while (hb.bit()) {
                        if (hb.over || ++cb.lblock > 32) return false;
                    }
                    if (hb.over) return false;
                    u32 P = cb.npasses, left = np;
                    while (left) {
                        const u32 e = seg_end(style, P);
                        const u32 take = std::min<u32>(left, e - P);
                        const int nb = cb.lblock + floor_log2(take);
                        if (nb > 32) return false;
                        const u64 len = nb == 32 ? (u64(hb.bits(16)) << 16 | hb.bits(16)) : hb.bits(nb);
                        if (hb.over) return false;
                        con.push_back({&cb, u32(std::min<u64>(len, UINT32_MAX)), take, seg_start(style, P)});
                        P += take;
                        left -= take;
                        if (P > (1u << 20)) return false;
                    }
                    cb.npasses = P;
                }
        }
    }
    hb.align();
    if (hb.over) return false;
    if (hb.pos + 2 <= hb.n && hb.p[hb.pos] == 0xFF && hb.p[hb.pos + 1] == 0x92) hb.pos += 2;  // EPH
    HS.pos = hb.pos;
    for (const Contrib &c : con) {
        const size_t avail = D.n - D.pos, take = std::min<size_t>(c.len, avail);
        CodeBlock &cb = *c.cb;
        if (r <= tc.dec_nl) {  // resolutions beyond the reduced size: skipped
            cb.data.insert(cb.data.end(), D.p + D.pos, D.p + D.pos + take);
            if (c.start || cb.segs.empty()) cb.segs.push_back({u32(take), c.passes});
            else {
                cb.segs.back().len += u32(take);
                cb.segs.back().passes += c.passes;
            }
        }
        D.pos += take;
        if (take < c.len) return false;
    }
    return true;
}

Result<bool> build_tile(TileCtx &T, u32 tidx) {
    Codestream &C = T.C;
    const u32 p = tidx % C.ntx, q = tidx / C.ntx;
    T.tx0 = std::max(C.TX0 + u64(p) * C.TW, C.X0);
    T.tx1 = std::min(C.TX0 + u64(p + 1) * C.TW, C.X);
    T.ty0 = std::max(C.TY0 + u64(q) * C.TH, C.Y0);
    T.ty1 = std::min(C.TY0 + u64(q + 1) * C.TH, C.Y);
    T.tc.resize(C.nc);
    u64 ncb = 0, nprec = 0;
    for (u32 c = 0; c < C.nc; c++) {
        TComp &tc = T.tc[c];
        tc.cod = T.P.cc[c];
        tc.roi = T.P.roi[c];
        tc.nl = tc.cod.nl;
        const CompSiz &cs = C.cs[c];
        tc.x0 = ceil_div(T.tx0, cs.dx);
        tc.x1 = ceil_div(T.tx1, cs.dx);
        tc.y0 = ceil_div(T.ty0, cs.dy);
        tc.y1 = ceil_div(T.ty1, cs.dy);
        tc.dec_nl = std::max(0, tc.nl - C.reduce);
        const CompQcd &qd = T.P.qc[c];
        tc.res.resize(size_t(tc.nl) + 1);
        for (int r = 0; r <= tc.nl; r++) {
            Res &rs = tc.res[size_t(r)];
            const u32 nb = u32(tc.nl - r);
            rs.x0 = ceil_shr(tc.x0, nb);
            rs.x1 = ceil_shr(tc.x1, nb);
            rs.y0 = ceil_shr(tc.y0, nb);
            rs.y1 = ceil_shr(tc.y1, nb);
            rs.ppx = tc.cod.pp[r] & 15;
            rs.ppy = tc.cod.pp[r] >> 4;
            if (r > 0 && (rs.ppx == 0 || rs.ppy == 0)) return fail(Err::Corrupt, "JPX: precinct size");
            if (rs.x1 > rs.x0 && rs.y1 > rs.y0) {
                rs.pcx0 = rs.x0 >> rs.ppx;
                rs.pcy0 = rs.y0 >> rs.ppy;
                const u64 npw = ceil_shr(rs.x1, rs.ppx) - rs.pcx0, nph = ceil_shr(rs.y1, rs.ppy) - rs.pcy0;
                nprec += npw * nph;
                if (nprec > std::min<u64>(u64(1) << 22, C.max_out + 4096)) return fail(Err::Budget, "JPX: too many precincts");
                rs.npw = u32(npw);
                rs.nph = u32(nph);
            }
            const u8 cbw = u8(std::min<int>(tc.cod.xcb, r ? rs.ppx - 1 : rs.ppx));
            const u8 cbh = u8(std::min<int>(tc.cod.ycb, r ? rs.ppy - 1 : rs.ppy));
            rs.nbands = r ? 3 : 1;
            for (int bi = 0; bi < rs.nbands; bi++) {
                Band &b = rs.bands[bi];
                b.orient = u8(r ? bi + 1 : 0);
                if (r == 0) {
                    b.x0 = rs.x0; b.x1 = rs.x1; b.y0 = rs.y0; b.y1 = rs.y1;
                } else {
                    const u32 n = nb + 1;  // decomposition level of the band
                    const i64 xo = b.orient & 1, yo = b.orient >> 1;
                    auto band_c = [&](u64 v, i64 o) -> u64 {
                        const i64 num = i64(v) - (o << (n - 1));
                        const i64 d = i64(1) << n;
                        return u64(num >= 0 ? (num + d - 1) / d : -((-num) / d));
                    };
                    b.x0 = band_c(tc.x0, xo); b.x1 = band_c(tc.x1, xo);
                    b.y0 = band_c(tc.y0, yo); b.y1 = band_c(tc.y1, yo);
                    const Res &lo = tc.res[size_t(r - 1)];
                    b.offx = xo ? u32(lo.x1 - lo.x0) : 0;
                    b.offy = yo ? u32(lo.y1 - lo.y0) : 0;
                }
                b.cbw = cbw;
                b.cbh = cbh;
                // Quantization (E.1): exponent / mantissa for this sub-band, nominal dynamic range Rb.
                const int idx = r == 0 ? 0 : 1 + 3 * (r - 1) + bi;
                int eps, mu;
                const int qi = qd.n ? std::min<int>(idx, qd.n - 1) : 0;
                if (qd.style == 0) {
                    eps = qd.v[qi] >> 3;
                    mu = 0;
                } else if (qd.style == 1) {
                    eps = (qd.v[0] >> 11) - (r == 0 ? 0 : r - 1);
                    mu = qd.v[0] & 0x7FF;
                } else {
                    const u16 v = qd.v[qi];
                    eps = v >> 11;
                    mu = v & 0x7FF;
                }
                const int gain = b.orient == 0 ? 0 : b.orient == 3 ? 2 : 1;
                b.mb = qd.guard + eps - 1 + tc.roi;
                b.delta = tc.cod.rev ? 1.f : float(std::ldexp(1.0 + mu / 2048.0, std::clamp(int(cs.prec) + gain - eps, -200, 200)));
                if (b.x1 > b.x0 && b.y1 > b.y0) {
                    b.gx0 = b.x0 >> cbw;
                    b.gy0 = b.y0 >> cbh;
                    const u64 gw = ceil_shr(b.x1, cbw) - b.gx0, gh = ceil_shr(b.y1, cbh) - b.gy0;
                    ncb += gw * gh;
                    if (ncb > std::min<u64>(u64(1) << 22, C.max_out / 4 + 4096)) return fail(Err::Budget, "JPX: too many code-blocks");
                    b.gw = u32(gw);
                    b.gh = u32(gh);
                    b.cbs.resize(size_t(gw * gh));
                    for (u32 j = 0; j < b.gh; j++)
                        for (u32 i = 0; i < b.gw; i++) {
                            CodeBlock &cb = b.cbs[size_t(j) * b.gw + i];
                            cb.x0 = u32(std::max(b.x0, (b.gx0 + i) << cbw));
                            cb.x1 = u32(std::min(b.x1, (b.gx0 + i + 1) << cbw));
                            cb.y0 = u32(std::max(b.y0, (b.gy0 + j) << cbh));
                            cb.y1 = u32(std::min(b.y1, (b.gy0 + j + 1) << cbh));
                        }
                }
            }
            rs.prec.resize(size_t(rs.npw) * rs.nph);
        }
        const Res &top = tc.res[size_t(tc.dec_nl)];  // the plane holds the resolutions decoded
        const u64 w = top.x1 - top.x0, h = top.y1 - top.y0;
        tc.w = u32(w);
        tc.h = u32(h);
    }
    return true;
}

// Iterates the packets of one progression volume; false when the data ran out.
bool run_progression(TileCtx &T, const Poc &v) {
    const u32 nc = u32(T.tc.size());
    const u32 ce = std::min(v.ce, nc), lye = std::min(v.lye, T.P.layers);
    u32 maxr = 0;
    for (u32 c = v.cs; c < ce; c++) maxr = std::max(maxr, u32(T.tc[c].nl) + 1);
    const u32 re = std::min(v.re, maxr);
    if (v.cs >= ce || v.rs >= re || lye == 0) return true;
    auto nprec = [&](u32 c, u32 r) -> u32 {
        const TComp &tc = T.tc[c];
        if (r > u32(tc.nl)) return 0;
        return u32(tc.res[r].prec.size());
    };
    switch (v.prog) {
    case 0:  // LRCP
        for (u32 l = 0; l < lye; l++)
            for (u32 r = v.rs; r < re; r++)
                for (u32 c = v.cs; c < ce; c++)
                    for (u32 k = 0, n = nprec(c, r); k < n; k++)
                        if (!read_packet(T, T.tc[c], int(r), k, l)) return false;
        return true;
    case 1:  // RLCP
        for (u32 r = v.rs; r < re; r++)
            for (u32 l = 0; l < lye; l++)
                for (u32 c = v.cs; c < ce; c++)
                    for (u32 k = 0, n = nprec(c, r); k < n; k++)
                        if (!read_packet(T, T.tc[c], int(r), k, l)) return false;
        return true;
    default: {
        // Position-driven orders (B.12.1.3-5): every precinct at the reference-grid point where its packets
        // start (the tile origin for a precinct cut by the tile's top or left edge), sorted by the order's keys.
        struct Ent {
            u64 y, x;
            u32 c, r, k;
        };
        std::vector<Ent> es;
        for (u32 c = v.cs; c < ce; c++) {
            const TComp &tc = T.tc[c];
            const CompSiz &cs = T.C.cs[c];
            for (u32 r = v.rs; r < re && r <= u32(tc.nl); r++) {
                const Res &rs = tc.res[r];
                const u32 nb = u32(tc.nl) - r;
                for (u32 k = 0; k < rs.prec.size(); k++) {
                    const u32 i = k % rs.npw, j = k / rs.npw;
                    u64 x, y;
                    if (i == 0 && (rs.x0 & ((u64(1) << rs.ppx) - 1))) x = T.tx0;
                    else x = mul_sat(shl_sat(rs.pcx0 + i, rs.ppx + nb), cs.dx);
                    if (j == 0 && (rs.y0 & ((u64(1) << rs.ppy) - 1))) y = T.ty0;
                    else y = mul_sat(shl_sat(rs.pcy0 + j, rs.ppy + nb), cs.dy);
                    es.push_back({y, x, c, r, k});
                }
            }
        }
        auto key = [&](const Ent &e) {
            switch (v.prog) {
            case 2: return std::tuple<u64, u64, u64, u64, u64>(e.r, e.y, e.x, e.c, e.k);  // RPCL
            case 3: return std::tuple<u64, u64, u64, u64, u64>(e.y, e.x, e.c, e.r, e.k);  // PCRL
            default: return std::tuple<u64, u64, u64, u64, u64>(e.c, e.y, e.x, e.r, e.k);  // CPRL
            }
        };
        std::sort(es.begin(), es.end(), [&](const Ent &a, const Ent &b) { return key(a) < key(b); });
        for (const Ent &e : es)
            for (u32 l = 0; l < lye; l++)
                if (!read_packet(T, T.tc[e.c], int(e.r), e.k, l)) return false;
        return true;
    }
    }
}

Result<bool> decode_tile(Codestream &C, u32 tidx) {
    const std::vector<TilePart> &parts = C.tiles[tidx];
    if (parts.empty()) return true;
    TileCtx T(C);
    T.P = C.main;
    {
        Header h(C.nc);
        std::vector<Poc> pocs;
        for (size_t pi = 0; pi < parts.size(); pi++) {
            Bytes hd = parts[pi].hdr;
            size_t o = 0;
            while (o + 4 <= hd.n) {
                const u32 m = be16(hd.p + o), L = be16(hd.p + o + 2);
                if (L < 2 || o + 2 + L > hd.n) break;
                const u8 *sp = hd.p + o + 4;
                const size_t sn = L - 2;
                if (m == 0xFF61) {  // PPT
                    if (sn >= 1) T.hdrbuf.insert(T.hdrbuf.end(), sp + 1, sp + sn);
                } else if (pi == 0 || m == 0xFF5F) {
                    TRYV(parse_marker(m, sp, sn, h, C.nc));
                    if (m == 0xFF5F) {
                        pocs.insert(pocs.end(), h.poc.begin(), h.poc.end());
                        h.poc.clear();
                    }
                }
                o += 2 + L;
            }
        }
        h.poc = pocs;
        apply_header(T.P, h);
        if (!T.hdrbuf.empty()) T.use_hdr = true;
    }
    if (!C.ppm.empty()) {
        T.hdrbuf.clear();
        for (const TilePart &tp : parts)
            if (tp.ppm >= 0 && size_t(tp.ppm) < C.ppm.size()) {
                const auto [o, n] = C.ppm[size_t(tp.ppm)];
                T.hdrbuf.insert(T.hdrbuf.end(), C.ppm_buf.data() + o, C.ppm_buf.data() + o + n);
            }
        T.use_hdr = true;
    }
    for (const TilePart &tp : parts) T.data.insert(T.data.end(), tp.data.p, tp.data.p + tp.data.n);
    T.D = {T.data.data(), T.data.size(), 0};
    T.H = {T.hdrbuf.data(), T.hdrbuf.size(), 0};
    TRYV(build_tile(T, tidx));
    // Tier 2.
    {
        std::vector<Poc> vols = T.P.poc;
        if (vols.empty()) {
            Poc v;
            v.rs = 0;
            v.re = 33;
            v.cs = 0;
            v.ce = C.nc;
            v.lye = T.P.layers;
            v.prog = T.P.prog;
            vols.push_back(v);
        }
        for (const Poc &v : vols)
            if (!run_progression(T, v)) break;
    }
    T.data.clear();
    T.data.shrink_to_fit();
    // Tier 1: every code-block of the resolutions kept, in parallel (each writes its own rectangle).
    struct Job {
        u32 c, r, b, k;
    };
    std::vector<Job> jobs;
    for (u32 c = 0; c < C.nc; c++) {
        TComp &tc = T.tc[c];
        u64 area = u64(tc.w) * tc.h;
        if (tc.cod.rev) tc.pi.assign(size_t(area), 0);
        else tc.pf.assign(size_t(area), 0.f);
        for (int r = 0; r <= tc.dec_nl; r++) {
            Res &rs = tc.res[size_t(r)];
            for (int b = 0; b < rs.nbands; b++)
                for (u32 k = 0; k < rs.bands[b].cbs.size(); k++)
                    if (!rs.bands[b].cbs[k].segs.empty()) jobs.push_back({c, u32(r), u32(b), k});
        }
    }
    const int NJ = int(std::min<size_t>(jobs.size(), 64));
    Pool::get().parallel_for(NJ, [&](int t) {
        static thread_local T1 t1;
        const size_t a = jobs.size() * size_t(t) / size_t(NJ), e = jobs.size() * size_t(t + 1) / size_t(NJ);
        for (size_t i = a; i < e; i++) {
            const Job &j = jobs[i];
            TComp &tc = T.tc[j.c];
            const Band &bd = tc.res[j.r].bands[j.b];
            t1_decode(t1, bd.cbs[j.k], bd, tc.cod.style, tc.roi, tc.cod.rev, tc.pi.data(), tc.pf.data(), tc.w);
        }
    });
    // Inverse wavelet transform per component, up to the decoded resolution.
    for (u32 c = 0; c < C.nc; c++) {
        TComp &tc = T.tc[c];
        std::vector<i32> ti;
        std::vector<float> tf;
        for (int r = 1; r <= tc.dec_nl; r++) {
            const Res &rs = tc.res[size_t(r)], &lo = tc.res[size_t(r - 1)];
            const size_t rw = size_t(rs.x1 - rs.x0), rh = size_t(rs.y1 - rs.y0), lw = size_t(lo.x1 - lo.x0), lh = size_t(lo.y1 - lo.y0);
            if (tc.cod.rev) idwt_level<i32>(tc.pi.data(), tc.w, rw, rh, lw, lh, int(rs.x0 & 1), int(rs.y0 & 1), ti);
            else idwt_level<float>(tc.pf.data(), tc.w, rw, rh, lw, lh, int(rs.x0 & 1), int(rs.y0 & 1), tf);
        }
        for (auto &rs : tc.res)
            for (auto &b : rs.bands) { b.cbs.clear(); b.cbs.shrink_to_fit(); }
    }
    // Multiple component transform (G.2, G.3) on the first three components when their sizes agree.
    auto dims = [&](u32 c) {
        const Res &rs = T.tc[c].res[size_t(T.tc[c].dec_nl)];
        return std::pair<u64, u64>(rs.x1 - rs.x0, rs.y1 - rs.y0);
    };
    if (T.P.mct && C.nc >= 3 && dims(0) == dims(1) && dims(0) == dims(2) && T.tc[0].cod.rev == T.tc[1].cod.rev &&
        T.tc[0].cod.rev == T.tc[2].cod.rev) {
        const size_t W = size_t(dims(0).first), Hh = size_t(dims(0).second);
        if (T.tc[0].cod.rev) {
            for (size_t y = 0; y < Hh; y++) {
                i32 *a = T.tc[0].pi.data() + y * T.tc[0].w, *b = T.tc[1].pi.data() + y * T.tc[1].w, *d = T.tc[2].pi.data() + y * T.tc[2].w;
                for (size_t x = 0; x < W; x++) {
                    const i64 g = i64(a[x]) - ((i64(b[x]) + d[x]) >> 2);
                    const i64 rr = d[x] + g, bb = b[x] + g;
                    a[x] = clampc(rr);
                    b[x] = clampc(g);
                    d[x] = clampc(bb);
                }
            }
        } else {
            for (size_t y = 0; y < Hh; y++) {
                float *a = T.tc[0].pf.data() + y * T.tc[0].w, *b = T.tc[1].pf.data() + y * T.tc[1].w, *d = T.tc[2].pf.data() + y * T.tc[2].w;
                for (size_t x = 0; x < W; x++) {
                    const float Yv = a[x], Cb = b[x], Cr = d[x];
                    a[x] = Yv + 1.402f * Cr;
                    b[x] = Yv - 0.34413f * Cb - 0.71414f * Cr;
                    d[x] = Yv + 1.772f * Cb;
                }
            }
        }
    }
    // DC level shift, clamp, store at up to 16 bits in the component planes.
    for (u32 c = 0; c < C.nc; c++) {
        TComp &tc = T.tc[c];
        const CompSiz &cs = C.cs[c];
        const Res &rs = tc.res[size_t(tc.dec_nl)];
        const int prec = cs.prec;
        const i64 lo = cs.sgn ? -(i64(1) << (prec - 1)) : 0, hi = cs.sgn ? (i64(1) << (prec - 1)) - 1 : (i64(1) << prec) - 1;
        const i64 shift = cs.sgn ? (i64(1) << (prec - 1)) : 0, add = cs.sgn ? 0 : (i64(1) << (prec - 1));
        const int down = prec > 16 ? prec - 16 : 0;
        // Placement in the plane: component coordinates at this tile-component's decoded level, brought to the
        // common reduced level (a component with fewer levels than the reduction is subsampled).
        const int extra = C.reduce - (tc.nl - tc.dec_nl);  // > 0 when this component could not be reduced enough
        const u32 step = extra > 0 ? (1u << std::min(extra, 31)) : 1u;
        const u64 ox = ceil_shr(rs.x0, u32(std::max(extra, 0))), oy = ceil_shr(rs.y0, u32(std::max(extra, 0)));
        std::vector<u16> &pl = C.planes[c];
        const u64 PW = C.pw[c], PH = C.ph[c];
        for (u64 y = 0; y * step < rs.y1 - rs.y0; y++) {
            const u64 gy = oy + y;
            if (gy < C.py0[c] || gy - C.py0[c] >= PH) continue;
            u16 *dst = pl.data() + size_t(gy - C.py0[c]) * PW;
            for (u64 x = 0; x * step < rs.x1 - rs.x0; x++) {
                const u64 gx = ox + x;
                if (gx < C.px0[c] || gx - C.px0[c] >= PW) continue;
                const size_t si = size_t(y * step) * tc.w + size_t(x * step);
                i64 v;
                if (tc.cod.rev) v = i64(tc.pi[si]) + add;
                else {
                    float f = tc.pf[si] + float(add);
                    if (!(f >= float(lo))) f = float(lo);
                    else if (f > float(hi)) f = float(hi);
                    v = i64(std::floor(f + 0.5f));
                }
                v = std::clamp(v, lo, hi) + shift;
                dst[gx - C.px0[c]] = u16(v >> down);
            }
        }
    }
    return true;
}

Result<bool> decode_codestream(Bytes in, Codestream &C, u64 max_out, const JpxOptions &opt) {
    C.max_out = max_out;
    if (in.n < 4 || be16(in.p) != 0xFF4F) return fail(Err::Corrupt, "JPX: no SOC marker");
    size_t pos = 2;
    std::unique_ptr<Header> mh;
    std::vector<u8> ppm_all;
    bool siz = false;
    while (true) {
        if (pos + 4 > in.n) return fail(Err::Corrupt, "JPX: truncated main header");
        const u32 m = be16(in.p + pos);
        if (m == 0xFF90) break;  // first SOT
        if ((m >> 8) != 0xFF) return fail(Err::Corrupt, "JPX: bad marker in main header");
        const u32 L = be16(in.p + pos + 2);
        if (L < 2 || pos + 2 + L > in.n) return fail(Err::Corrupt, "JPX: bad marker length");
        const u8 *p = in.p + pos + 4;
        const size_t n = L - 2;
        if (m == 0xFF51) {  // SIZ
            if (n < 36) return fail(Err::Corrupt, "JPX: bad SIZ");
            C.X = be32(p + 2); C.Y = be32(p + 6); C.X0 = be32(p + 10); C.Y0 = be32(p + 14);
            C.TW = be32(p + 18); C.TH = be32(p + 22); C.TX0 = be32(p + 26); C.TY0 = be32(p + 30);
            C.nc = be16(p + 34);
            if (C.nc == 0 || C.nc > 16384 || n < 36 + 3 * size_t(C.nc)) return fail(Err::Corrupt, "JPX: bad SIZ");
            if (C.X <= C.X0 || C.Y <= C.Y0 || C.TW == 0 || C.TH == 0 || C.TX0 > C.X0 || C.TY0 > C.Y0 ||
                C.TX0 + C.TW <= C.X0 || C.TY0 + C.TH <= C.Y0)
                return fail(Err::Corrupt, "JPX: bad image geometry");
            C.cs.resize(C.nc);
            for (u32 c = 0; c < C.nc; c++) {
                const u8 *q = p + 36 + 3 * c;
                C.cs[c].prec = u8((q[0] & 0x7F) + 1);
                C.cs[c].sgn = q[0] & 0x80;
                C.cs[c].dx = q[1];
                C.cs[c].dy = q[2];
                if (C.cs[c].prec > 38 || !C.cs[c].dx || !C.cs[c].dy) return fail(Err::Corrupt, "JPX: bad component");
            }
            C.ntx = u32(ceil_div(C.X - C.TX0, C.TW));
            C.nty = u32(ceil_div(C.Y - C.TY0, C.TH));
            if (u64(C.ntx) * C.nty > 65535) return fail(Err::Corrupt, "JPX: too many tiles");
            mh = std::make_unique<Header>(C.nc);
            siz = true;
        } else if (!siz) {
            return fail(Err::Corrupt, "JPX: SIZ is not first");
        } else if (m == 0xFF60) {  // PPM
            if (n >= 1) ppm_all.insert(ppm_all.end(), p + 1, p + n);
        } else {
            TRYV(parse_marker(m, p, n, *mh, C.nc));
        }
        pos += 2 + L;
    }
    if (!siz || !mh->cod || !mh->qcd) {
        // QCC for every component without a QCD would do as well; COD is required.
        bool allq = siz && mh->cod;
        for (u32 c = 0; allq && c < C.nc; c++) allq = mh->qcc_set[c];
        if (!allq) return fail(Err::Corrupt, "JPX: main header lacks COD or QCD");
    }
    C.main.cc.assign(C.nc, mh->cod_c);
    C.main.qc.assign(C.nc, mh->qcd_q);
    C.main.roi.assign(C.nc, 0);
    apply_header(C.main, *mh);
    // Output budget: the caller's channels at full size.
    const u64 W = C.X - C.X0, H = C.Y - C.Y0;
    // Reduced resolution: halve while the result stays at least twice the size the caller draws.
    int reduce = 0;
    if (opt.max_w > 0 && opt.max_h > 0) {
        int minnl = 32;
        for (u32 c = 0; c < C.nc; c++) minnl = std::min<int>(minnl, C.main.cc[c].nl);
        while (reduce < minnl && (W >> (reduce + 1)) >= u64(opt.max_w) * 2 && (H >> (reduce + 1)) >= u64(opt.max_h) * 2) reduce++;
    }
    C.reduce = reduce;
    {
        u64 tot = 0;
        C.planes.resize(C.nc);
        C.pw.resize(C.nc); C.ph.resize(C.nc); C.px0.resize(C.nc); C.py0.resize(C.nc);
        for (u32 c = 0; c < C.nc; c++) {
            const u64 cx0 = ceil_div(C.X0, C.cs[c].dx), cx1 = ceil_div(C.X, C.cs[c].dx);
            const u64 cy0 = ceil_div(C.Y0, C.cs[c].dy), cy1 = ceil_div(C.Y, C.cs[c].dy);
            C.px0[c] = ceil_shr(cx0, u32(reduce));
            C.py0[c] = ceil_shr(cy0, u32(reduce));
            C.pw[c] = ceil_shr(cx1, u32(reduce)) - C.px0[c];
            C.ph[c] = ceil_shr(cy1, u32(reduce)) - C.py0[c];
            tot += C.pw[c] * C.ph[c];
            if (tot > max_out + (u64(1) << 20)) return fail(Err::Budget, "JPX: image exceeds the budget");
        }
        for (u32 c = 0; c < C.nc; c++) C.planes[c].assign(size_t(C.pw[c] * C.ph[c]), 0);
        // Undecoded areas: mid-grey for unsigned components would be the DC level; zero (black) matches what
        // other readers show for missing tiles.
    }
    // PPM chunks: Nppm (4 bytes) then that many bytes, one chunk per tile-part.
    C.ppm_buf.swap(ppm_all);
    for (size_t o = 0; o + 4 <= C.ppm_buf.size();) {
        const u32 len = be32(C.ppm_buf.data() + o);
        o += 4;
        const size_t take = std::min<size_t>(len, C.ppm_buf.size() - o);
        C.ppm.push_back({o, take});
        o += take;
    }
    // Tile-parts.
    C.tiles.assign(size_t(C.ntx) * C.nty, {});
    i64 tpi = 0;
    while (pos + 12 <= in.n && be16(in.p + pos) == 0xFF90) {
        const size_t sot = pos;
        const u32 Lsot = be16(in.p + pos + 2);
        if (Lsot != 10) break;
        const u32 isot = be16(in.p + pos + 4);
        const u64 psot = be32(in.p + pos + 6);
        size_t end = psot ? size_t(std::min<u64>(sot + psot, in.n)) : in.n;
        if (!psot && in.n >= 2 && be16(in.p + in.n - 2) == 0xFFD9) end = in.n - 2;
        pos += 12;
        size_t hs = pos;
        // Header markers up to SOD.
        while (pos + 2 <= end && be16(in.p + pos) != 0xFF93) {
            if (pos + 4 > end) { pos = end; break; }
            const u32 L = be16(in.p + pos + 2);
            if (L < 2) { pos = end; break; }
            pos += 2 + L;
        }
        if (pos + 2 > end || be16(in.p + pos) != 0xFF93) {
            if (psot == 0 || end <= sot) break;
            pos = end;
            tpi++;
            continue;
        }
        TilePart tp;
        tp.hdr = Bytes{in.p + hs, pos - hs};
        tp.data = Bytes{in.p + pos + 2, end - (pos + 2)};
        tp.ppm = tpi++;
        if (isot < C.tiles.size()) C.tiles[isot].push_back(tp);
        if (end <= sot) break;
        pos = end;
    }
    for (u32 t = 0; t < C.tiles.size(); t++) {
        auto r = decode_tile(C, t);
        if (!r && r.error().kind == Err::Budget) return std::unexpected(r.error());
        // Other errors in one tile leave it blank; the rest of the image still decodes.
    }
    return true;
}

// ------------------------------------------------------------------------------------------ JP2 (Annex I)

struct Jp2 {
    Bytes cs;
    int enumcs = -1;  // colr method 1
    int icc_n = 0;    // colr method 2 / 3: channels of the ICC profile's colour space
    bool colr = false;
    u32 pal_ne = 0, pal_nc = 0;
    std::vector<u8> pal_b;   // bit depth (and sign bit) per palette column
    std::vector<u32> pal;    // pal_ne * pal_nc
    struct Cmap { u16 cmp; u8 mtyp, pcol; };
    std::vector<Cmap> cmap;
    struct Cdef { u16 cn, typ, asoc; };
    std::vector<Cdef> cdef;
};

template <class F>
void boxes(Bytes b, F &&f) {
    size_t o = 0;
    while (o + 8 <= b.n) {
        u64 len = be32(b.p + o);
        const u32 type = be32(b.p + o + 4);
        size_t hl = 8;
        if (len == 1) {
            if (o + 16 > b.n) return;
            len = u64(be32(b.p + o + 8)) << 32 | be32(b.p + o + 12);
            hl = 16;
        } else if (len == 0) {
            len = b.n - o;
        }
        if (len < hl || len > b.n - o) len = b.n - o;  // a box running past the end: what is there
        if (len < hl) return;
        if (!f(type, Bytes{b.p + o + hl, size_t(len - hl)})) return;
        o += size_t(len);
    }
}

constexpr u32 fourcc(const char *s) { return u32(u8(s[0])) << 24 | u32(u8(s[1])) << 16 | u32(u8(s[2])) << 8 | u8(s[3]); }

void parse_jp2h(Bytes b, Jp2 &j) {
    boxes(b, [&](u32 t, Bytes c) {
        if (t == fourcc("colr") && !j.colr && c.n >= 3) {
            j.colr = true;
            const u8 meth = c[0];
            if (meth == 1 && c.n >= 7) j.enumcs = int(be32(c.p + 3));
            else if ((meth == 2 || meth == 3) && c.n >= 3 + 20) {
                const u32 sig = be32(c.p + 3 + 16);
                j.icc_n = sig == fourcc("GRAY") ? 1 : sig == fourcc("RGB ") ? 3 : sig == fourcc("CMYK") ? 4 : sig == fourcc("Lab ") ? 3 : 0;
            }
        } else if (t == fourcc("pclr") && c.n >= 3) {
            const u32 ne = be16(c.p), npc = c[2];
            if (ne == 0 || ne > 1024 || npc == 0 || c.n < 3 + npc) return true;
            std::vector<u8> bits(c.p + 3, c.p + 3 + npc);
            size_t esz = 0;
            for (u8 bb : bits) esz += size_t(((bb & 0x7F) + 1 + 7) / 8);
            if (c.n < 3 + npc + esz * ne) return true;
            j.pal_ne = ne;
            j.pal_nc = npc;
            j.pal_b = bits;
            j.pal.assign(size_t(ne) * npc, 0);
            const u8 *q = c.p + 3 + npc;
            for (u32 e = 0; e < ne; e++)
                for (u32 k = 0; k < npc; k++) {
                    const int nb = ((bits[k] & 0x7F) + 1 + 7) / 8;
                    u32 v = 0;
                    for (int i = 0; i < nb; i++) v = v << 8 | *q++;
                    j.pal[size_t(e) * npc + k] = v;
                }
        } else if (t == fourcc("cmap")) {
            for (size_t o = 0; o + 4 <= c.n; o += 4) j.cmap.push_back({u16(be16(c.p + o)), c[o + 2], c[o + 3]});
        } else if (t == fourcc("cdef") && c.n >= 2) {
            const u32 n = be16(c.p);
            for (u32 i = 0; i < n && 2 + 6 * size_t(i) + 6 <= c.n; i++) {
                const u8 *q = c.p + 2 + 6 * i;
                j.cdef.push_back({u16(be16(q)), u16(be16(q + 2)), u16(be16(q + 4))});
            }
        }
        return true;
    });
}

}  // namespace

Result<std::vector<u8>> jpx_decode(Bytes in, u64 max_out, JpxInfo *info, const JpxOptions &opt) {
    Jp2 j;
    if (in.n >= 4 && be16(in.p) == 0xFF4F && be16(in.p + 2) == 0xFF51) {
        j.cs = in;
    } else if (in.n >= 12 && be32(in.p) == 12 && be32(in.p + 4) == fourcc("jP  ")) {
        boxes(in, [&](u32 t, Bytes c) {
            if (t == fourcc("jp2h")) parse_jp2h(c, j);
            else if (t == fourcc("jp2c") && !j.cs.n) j.cs = c;
            return true;
        });
    } else {
        // Junk before the codestream: look for SOC SIZ.
        for (size_t i = 0; i + 4 <= in.n && i < 4096; i++)
            if (be32(in.p + i) == 0xFF4FFF51) {
                j.cs = in.sub(i, in.n - i);
                break;
            }
    }
    if (!j.cs.n) return fail(Err::Corrupt, "JPX: no codestream");
    Codestream C;
    TRYV(decode_codestream(j.cs, C, max_out, opt));
    const u32 nc = C.nc;
    // Output grid: the finest component's.
    u32 ref = 0;
    for (u32 c = 1; c < nc; c++)
        if (u64(C.cs[c].dx) * C.cs[c].dy < u64(C.cs[ref].dx) * C.cs[ref].dy) ref = c;
    const u64 OW = C.pw[ref], OH = C.ph[ref];
    // Channels: through the palette (cmap) or the components themselves.
    struct Chan {
        u32 comp;
        int pcol;  // palette column, -1 direct
    };
    std::vector<Chan> chans;
    const bool use_pal = j.pal_ne && !j.cmap.empty() && !opt.indexed;
    if (use_pal) {
        for (const auto &m : j.cmap) {
            if (m.cmp >= nc) return fail(Err::Corrupt, "JPX: cmap component");
            chans.push_back({m.cmp, m.mtyp == 1 && m.pcol < j.pal_nc ? int(m.pcol) : -1});
        }
    } else {
        for (u32 c = 0; c < nc; c++) chans.push_back({c, -1});
    }
    // Colour space and channel count.
    int ncolor = 0;
    JpxColor color = JpxColor::Other;
    bool sycc = false;
    if (j.enumcs >= 0) {
        switch (j.enumcs) {
        case 16: ncolor = 3; color = JpxColor::RGB; break;  // sRGB
        case 17: ncolor = 1; color = JpxColor::Gray; break;  // greyscale
        case 18: ncolor = 3; color = JpxColor::RGB; sycc = true; break;  // sYCC
        case 12: ncolor = 4; color = JpxColor::CMYK; break;
        default: break;
        }
    } else if (j.icc_n) {
        ncolor = j.icc_n;
        color = ncolor == 1 ? JpxColor::Gray : ncolor == 3 ? JpxColor::RGB : JpxColor::CMYK;
    }
    if (opt.indexed) {
        ncolor = 1;
        color = JpxColor::Other;
        sycc = false;
    }
    // Order: colour channels by their cdef association, then one opacity channel.
    std::vector<int> order;
    int alpha_ch = -1;
    const int nch = int(chans.size());
    if (!j.cdef.empty()) {
        std::vector<int> col(size_t(std::max(nch, 1)), -1);
        std::vector<int> rest;
        for (const auto &d : j.cdef) {
            if (d.cn >= nch) continue;
            if ((d.typ == 1 || d.typ == 2) && alpha_ch < 0) alpha_ch = d.cn;
            else if (d.typ == 0 && d.asoc >= 1 && d.asoc <= nch && col[d.asoc - 1u] < 0) col[d.asoc - 1u] = d.cn;
        }
        for (int c : col)
            if (c >= 0) order.push_back(c);
        for (int c = 0; c < nch; c++)
            if (c != alpha_ch && std::find(order.begin(), order.end(), c) == order.end()) rest.push_back(c);
        order.insert(order.end(), rest.begin(), rest.end());
    } else {
        for (int c = 0; c < nch; c++) order.push_back(c);
        // No channel definitions: one channel beyond the colour space's is opacity.
        const int want = ncolor ? ncolor : nch == 2 ? 1 : 0;
        if (want && nch == want + 1) {
            alpha_ch = nch - 1;
            order.pop_back();
        }
    }
    if (!ncolor) ncolor = int(order.size()) == 2 ? 1 : int(order.size()) >= 4 ? 4 : int(order.size()) >= 3 ? 3 : 1;
    if (int(order.size()) < ncolor) {
        // Fewer channels than the colour space has: gray for one, else what there is.
        ncolor = int(order.size()) >= 3 ? 3 : 1;
        color = ncolor == 1 ? JpxColor::Gray : JpxColor::RGB;
    }
    if (color == JpxColor::Other && !opt.indexed) color = ncolor == 1 ? JpxColor::Gray : ncolor == 3 ? JpxColor::RGB : ncolor == 4 ? JpxColor::CMYK : JpxColor::Other;
    order.resize(size_t(ncolor));
    const bool alpha = alpha_ch >= 0;
    if (alpha) order.push_back(alpha_ch);
    const size_t no = order.size();
    u64 total;
    if (!mul_ok(OW * OH, no, &total) || total > max_out) return fail(Err::Budget, "JPX: image exceeds the budget");
    std::vector<u8> out(static_cast<size_t>(total));
    // 8-bit conversion per output channel: source plane, palette column, scale.
    for (size_t k = 0; k < no; k++) {
        const Chan ch = chans[size_t(order[k])];
        const u32 c = ch.comp;
        const int prec = std::min<int>(C.cs[c].prec, 16);
        std::vector<u8> lut;
        if (ch.pcol >= 0) {
            const int pb = (j.pal_b[size_t(ch.pcol)] & 0x7F) + 1;
            const u64 pmax = (u64(1) << pb) - 1;
            lut.resize(size_t(1) << prec);
            for (size_t v = 0; v < lut.size(); v++) {
                const u64 e = std::min<u64>(v, j.pal_ne - 1);
                const u64 pv = std::min<u64>(j.pal[size_t(e) * j.pal_nc + size_t(ch.pcol)], pmax);
                lut[v] = u8((pv * 255 + pmax / 2) / pmax);
            }
        } else {
            const u64 mx = (u64(1) << prec) - 1;
            lut.resize(size_t(1) << prec);
            for (size_t v = 0; v < lut.size(); v++)
                lut[v] = opt.indexed && prec <= 8 ? u8(v) : u8((u64(v) * 255 + mx / 2) / mx);
        }
        const std::vector<u16> &pl = C.planes[c];
        const u64 PW = C.pw[c], PH = C.ph[c];
        const bool same = PW == OW && PH == OH && C.cs[c].dx == C.cs[ref].dx && C.cs[c].dy == C.cs[ref].dy;
        // Column map for subsampled components: output (reference) coordinate -> this plane's.
        std::vector<u32> xm(static_cast<size_t>(OW));
        for (u64 x = 0; x < OW; x++) {
            const u64 g = (C.px0[ref] + x) * C.cs[ref].dx / C.cs[c].dx;
            xm[size_t(x)] = u32(std::min<u64>(PW ? PW - 1 : 0, g > C.px0[c] ? g - C.px0[c] : 0));
        }
        const size_t lm = lut.size() - 1;
        for (u64 y = 0; y < OH; y++) {
            u64 sy = y;
            if (!same) {
                const u64 g = (C.py0[ref] + y) * C.cs[ref].dy / C.cs[c].dy;
                sy = std::min<u64>(PH ? PH - 1 : 0, g > C.py0[c] ? g - C.py0[c] : 0);
            }
            if (sy >= PH || PW == 0) continue;  // an empty plane (0 samples wide or high) leaves its channel at 0
            const u16 *src = pl.data() + size_t(sy * PW);
            u8 *o = out.data() + size_t(y * OW) * no + k;
            if (same)
                for (u64 x = 0; x < OW; x++) o[size_t(x) * no] = lut[std::min<size_t>(src[x], lm)];
            else
                for (u64 x = 0; x < OW; x++) o[size_t(x) * no] = lut[std::min<size_t>(src[xm[size_t(x)]], lm)];
        }
    }
    if (sycc && ncolor == 3) {
        for (size_t i = 0; i < size_t(OW * OH); i++) {
            u8 *p = out.data() + i * no;
            const float Y = p[0], Cb = float(p[1]) - 128.f, Cr = float(p[2]) - 128.f;
            const float rgb[3] = {Y + 1.402f * Cr, Y - 0.344136f * Cb - 0.714136f * Cr, Y + 1.772f * Cb};
            for (int k = 0; k < 3; k++) {
                const float v = std::clamp(rgb[k], 0.f, 255.f);
                p[k] = u8(v + 0.5f);
            }
        }
    }
    if (info) {
        info->width = int(OW);
        info->height = int(OH);
        info->ncolor = ncolor;
        info->alpha = alpha;
        info->color = color;
        info->bpc = C.cs[0].prec;
        info->palette = j.pal_ne > 0;
    }
    return out;
}

}  // namespace parrocha
