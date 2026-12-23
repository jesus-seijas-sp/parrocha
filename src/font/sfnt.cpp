#include "sfnt.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace parrocha {

namespace {

const char *const kCffStd[] = {
#include "cff_strings.inc"
};
constexpr u32 kCffStdN = sizeof(kCffStd) / sizeof(kCffStd[0]);

struct Rd {
    const u8 *p;
    size_t n;
    bool ok = true;
    u32 u8at(size_t o) { if (o + 1 > n) { ok = false; return 0; } return p[o]; }
    u32 u16at(size_t o) { if (o + 2 > n) { ok = false; return 0; } return u32(p[o]) << 8 | p[o + 1]; }
    i32 i16at(size_t o) { return i32(int16_t(u16(u16at(o)))); }
    u32 u32at(size_t o) { if (o + 4 > n) { ok = false; return 0; } return u32(p[o]) << 24 | u32(p[o + 1]) << 16 | u32(p[o + 2]) << 8 | p[o + 3]; }
    u32 uNat(size_t o, int sz) {
        u32 v = 0;
        for (int i = 0; i < sz; i++) v = v << 8 | u8at(o + size_t(i));
        return v;
    }
};

// Path builder in glyph space with an optional affine transform (composite glyphs).
struct PB {
    GlyphPath &g;
    double m[6];
    bool open = false;
    void pt(double x, double y) {
        g.pts.push_back(float(m[0] * x + m[2] * y + m[4]));
        g.pts.push_back(float(m[1] * x + m[3] * y + m[5]));
    }
    void close() { if (open) { g.verbs.push_back(3); open = false; } }
    void move(double x, double y) { close(); g.verbs.push_back(0); pt(x, y); open = true; }
    void line(double x, double y) { g.verbs.push_back(1); pt(x, y); }
    void cubic(double x1, double y1, double x2, double y2, double x3, double y3) {
        g.verbs.push_back(2);
        pt(x1, y1);
        pt(x2, y2);
        pt(x3, y3);
    }
};

}  // namespace

// ---------------------------------------------------------------- TrueType

Result<std::unique_ptr<TrueTypeFont>> TrueTypeFont::load(Bytes file, bool cmap_only) {
    auto f = std::make_unique<TrueTypeFont>();
    f->data_.assign(file.p, file.p + file.n);
    Rd r{f->data_.data(), f->data_.size()};
    size_t base = 0;
    if (r.u32at(0) == 0x74746366) base = r.u32at(12);  // 'ttcf': first font of the collection
    u32 ntab = r.u16at(base + 4);
    u32 head = 0, maxp = 0, hhea = 0, cmap = 0, cmap_n = 0;
    for (u32 i = 0; i < ntab && r.ok; i++) {
        size_t rec = base + 12 + size_t(i) * 16;
        u32 tag = r.u32at(rec), off = r.u32at(rec + 8), len = r.u32at(rec + 12);
        if (off > r.n || len > r.n - off) continue;
        switch (tag) {
        case 0x68656164: head = off; break;                       // head
        case 0x6D617870: maxp = off; break;                       // maxp
        case 0x68686561: hhea = off; break;                       // hhea
        case 0x636D6170: cmap = off; cmap_n = len; break;         // cmap
        case 0x676C7966: f->glyf_ = off; f->glyf_n_ = len; break; // glyf
        case 0x6C6F6361: f->loca_ = off; f->loca_n_ = len; break; // loca
        case 0x686D7478: f->hmtx_ = off; f->hmtx_n_ = len; break; // hmtx
        case 0x706F7374: f->post_ = off; f->post_n_ = len; break; // post
        }
    }
    if (!r.ok || !head || ((!f->loca_ || !f->glyf_) && !cmap_only)) return fail(Err::Syntax, "truetype: missing tables");
    u32 upem = r.u16at(head + 18);
    if (upem < 16 || upem > 16384) upem = 1000;
    f->matrix[0] = f->matrix[3] = 1.0 / upem;
    f->loca_long_ = r.i16at(head + 50) != 0;
    f->num_glyphs_ = maxp ? r.u16at(maxp + 4) : 0;
    u32 by_loca = f->loca_n_ / (f->loca_long_ ? 4 : 2);
    if (by_loca) by_loca--;
    if (!f->num_glyphs_ || f->num_glyphs_ > by_loca) f->num_glyphs_ = by_loca;
    f->num_hmetrics_ = hhea ? r.u16at(hhea + 34) : 0;
    if (size_t(f->num_hmetrics_) * 4 > f->hmtx_n_) f->num_hmetrics_ = f->hmtx_n_ / 4;
    if (cmap && cmap_n >= 4) {
        u32 nsub = r.u16at(cmap + 2);
        f->cmap_broken_ = 4 + u64(nsub) * 8 > cmap_n;
        for (u32 i = 0; i < nsub && r.ok && 4 + u64(i + 1) * 8 <= cmap_n; i++) {
            size_t rec = cmap + 4 + size_t(i) * 8;
            u32 off = r.u32at(rec + 4);
            if (off < cmap_n) f->subs_.push_back({u16(r.u16at(rec)), u16(r.u16at(rec + 2)), cmap + off});
        }
    }
    return f;
}

bool TrueTypeFont::has_cmap(u16 platform, u16 encoding) const {
    for (const Sub &s : subs_)
        if (s.platform == platform && s.encoding == encoding) return true;
    return false;
}

bool TrueTypeFont::cmap_maps_to_zero(u16 platform, u16 encoding, u32 code) const {
    Rd r{data_.data(), data_.size()};
    for (const Sub &s : subs_) {
        if (s.platform != platform || s.encoding != encoding) continue;
        const size_t o = s.off;
        const u32 fmt = r.u16at(o);
        if (fmt == 4) {
            const u32 segx2 = r.u16at(o + 6), nseg = segx2 / 2;
            const size_t ends = o + 14, starts = ends + segx2 + 2, deltas = starts + segx2, ranges = deltas + segx2;
            for (u32 i = 0; i < nseg && r.ok; i++) {
                if (code > r.u16at(ends + size_t(i) * 2)) continue;
                if (code < r.u16at(starts + size_t(i) * 2) || r.u16at(ranges + size_t(i) * 2)) return false;
                return r.ok && ((code + r.u16at(deltas + size_t(i) * 2)) & 0xFFFF) == 0;
            }
        } else if (fmt == 12) {
            const u32 ng = r.u32at(o + 12);
            for (u32 i = 0; i < ng && r.ok; i++) {
                const size_t g = o + 16 + size_t(i) * 12;
                const u32 a = r.u32at(g), b = r.u32at(g + 4);
                if (code >= a && code <= b) return r.ok && r.u32at(g + 8) + (code - a) == 0;
            }
        }
        return false;
    }
    return false;
}

// The 258 standard Macintosh glyph names, in order ('post' formats 1 and 2, TrueType reference manual).
static const char *const kMacGlyphNames[258] = {
    ".notdef", ".null", "nonmarkingreturn", "space", "exclam", "quotedbl", "numbersign", "dollar", "percent",
    "ampersand", "quotesingle", "parenleft", "parenright", "asterisk", "plus", "comma", "hyphen", "period", "slash",
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "colon", "semicolon", "less",
    "equal", "greater", "question", "at", "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O",
    "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "bracketleft", "backslash", "bracketright",
    "asciicircum", "underscore", "grave", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o",
    "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z", "braceleft", "bar", "braceright", "asciitilde",
    "Adieresis", "Aring", "Ccedilla", "Eacute", "Ntilde", "Odieresis", "Udieresis", "aacute", "agrave",
    "acircumflex", "adieresis", "atilde", "aring", "ccedilla", "eacute", "egrave", "ecircumflex", "edieresis",
    "iacute", "igrave", "icircumflex", "idieresis", "ntilde", "oacute", "ograve", "ocircumflex", "odieresis",
    "otilde", "uacute", "ugrave", "ucircumflex", "udieresis", "dagger", "degree", "cent", "sterling", "section",
    "bullet", "paragraph", "germandbls", "registered", "copyright", "trademark", "acute", "dieresis", "notequal",
    "AE", "Oslash", "infinity", "plusminus", "lessequal", "greaterequal", "yen", "mu", "partialdiff", "summation",
    "product", "pi", "integral", "ordfeminine", "ordmasculine", "Omega", "ae", "oslash", "questiondown",
    "exclamdown", "logicalnot", "radical", "florin", "approxequal", "Delta", "guillemotleft", "guillemotright",
    "ellipsis", "nonbreakingspace", "Agrave", "Atilde", "Otilde", "OE", "oe", "endash", "emdash", "quotedblleft",
    "quotedblright", "quoteleft", "quoteright", "divide", "lozenge", "ydieresis", "Ydieresis", "fraction",
    "currency", "guilsinglleft", "guilsinglright", "fi", "fl", "daggerdbl", "periodcentered", "quotesinglbase",
    "quotedblbase", "perthousand", "Acircumflex", "Ecircumflex", "Aacute", "Edieresis", "Egrave", "Iacute",
    "Icircumflex", "Idieresis", "Igrave", "Oacute", "Ocircumflex", "apple", "Ograve", "Uacute", "Ucircumflex",
    "Ugrave", "dotlessi", "circumflex", "tilde", "macron", "breve", "dotaccent", "ring", "cedilla", "hungarumlaut",
    "ogonek", "caron", "Lslash", "lslash", "Scaron", "scaron", "Zcaron", "zcaron", "brokenbar", "Eth", "eth",
    "Yacute", "yacute", "Thorn", "thorn", "minus", "multiply", "onesuperior", "twosuperior", "threesuperior",
    "onehalf", "onequarter", "threequarters", "franc", "Gbreve", "gbreve", "Idotaccent", "Scedilla", "scedilla",
    "Cacute", "cacute", "Ccaron", "ccaron", "dcroat",
};

u32 TrueTypeFont::gid_by_name(const std::string &name) {
    if (!post_read_) {
        post_read_ = true;
        Rd r{data_.data(), data_.size()};
        const u32 ver = post_n_ >= 32 ? r.u32at(post_) : 0;
        if (ver == 0x10000) {
            for (u32 g = 0; g < 258 && g < num_glyphs_; g++) post_names_.emplace(kMacGlyphNames[g], g);
        } else if (ver == 0x20000 && post_n_ >= 34) {
            const u32 ng = r.u16at(post_ + 32);
            const size_t idx = post_ + 34, end = size_t(post_) + post_n_;
            if (idx + size_t(ng) * 2 <= end) {
                std::vector<std::string> extra;  // the names past the standard 258, Pascal strings in order
                for (size_t p = idx + size_t(ng) * 2; p < end;) {
                    const size_t k = r.u8at(p);
                    if (p + 1 + k > end) break;
                    extra.emplace_back(reinterpret_cast<const char *>(data_.data() + p + 1), k);
                    p += 1 + k;
                }
                for (u32 g = 0; g < ng; g++) {
                    const u32 i = r.u16at(idx + size_t(g) * 2);
                    const char *n = i < 258 ? kMacGlyphNames[i] : i - 258 < extra.size() ? extra[i - 258].c_str() : nullptr;
                    if (n && *n) post_names_.emplace(n, g);  // the first glyph of a name wins
                }
            }
        }
    }
    auto it = post_names_.find(name);
    return it == post_names_.end() ? 0 : it->second;
}

bool TrueTypeFont::has_unicode_cmap() const {
    for (const Sub &s : subs_)
        if ((s.platform == 3 && (s.encoding == 1 || s.encoding == 10)) || s.platform == 0) return true;
    return false;
}

u32 TrueTypeFont::unicode_cmap(u32 code) const {
    if (has_cmap(3, 1)) return cmap(3, 1, code);
    if (has_cmap(3, 10)) return cmap(3, 10, code);
    for (const Sub &s : subs_)
        if (s.platform == 0) return cmap(0, s.encoding, code);
    return 0;
}

u32 TrueTypeFont::cmap(u16 platform, u16 encoding, u32 code) const {
    Rd r{data_.data(), data_.size()};
    for (const Sub &s : subs_) {
        if (s.platform != platform || s.encoding != encoding) continue;
        size_t o = s.off;
        u32 fmt = r.u16at(o);
        if (fmt == 0) {
            if (code < 256) return r.u8at(o + 6 + code);
        } else if (fmt == 4) {
            u32 segx2 = r.u16at(o + 6), nseg = segx2 / 2;
            size_t ends = o + 14, starts = ends + segx2 + 2, deltas = starts + segx2, ranges = deltas + segx2;
            for (u32 i = 0; i < nseg && r.ok; i++) {
                u32 end = r.u16at(ends + size_t(i) * 2);
                if (code > end) continue;
                u32 start = r.u16at(starts + size_t(i) * 2);
                if (code < start) return 0;
                u32 delta = r.u16at(deltas + size_t(i) * 2), ro = r.u16at(ranges + size_t(i) * 2);
                if (!ro) return (code + delta) & 0xFFFF;
                size_t at = ranges + size_t(i) * 2 + ro + size_t(code - start) * 2;
                u32 gid = r.u16at(at);
                return r.ok && gid ? (gid + delta) & 0xFFFF : 0;
            }
        } else if (fmt == 6) {
            u32 first = r.u16at(o + 6), cnt = r.u16at(o + 8);
            if (code >= first && code - first < cnt) return r.u16at(o + 10 + size_t(code - first) * 2);
        } else if (fmt == 12) {
            u32 ng = r.u32at(o + 12);
            for (u32 i = 0; i < ng && r.ok; i++) {
                size_t g = o + 16 + size_t(i) * 12;
                u32 a = r.u32at(g), b = r.u32at(g + 4);
                if (code >= a && code <= b) return r.u32at(g + 8) + (code - a);
            }
        }
        return 0;
    }
    return 0;
}

double TrueTypeFont::advance(u32 gid) const {
    Rd r{data_.data(), data_.size()};
    if (!num_hmetrics_) return 0;
    u32 i = std::min(gid, num_hmetrics_ - 1);
    return r.u16at(hmtx_ + size_t(i) * 4);
}

bool TrueTypeFont::glyph_range(u32 gid, u32 *off, u32 *len) const {
    if (gid >= num_glyphs_) return false;
    Rd r{data_.data(), data_.size()};
    u32 a, b;
    if (loca_long_) { a = r.u32at(loca_ + size_t(gid) * 4); b = r.u32at(loca_ + size_t(gid) * 4 + 4); }
    else { a = r.u16at(loca_ + size_t(gid) * 2) * 2; b = r.u16at(loca_ + size_t(gid) * 2 + 2) * 2; }
    // Glyphs stored out of order: a lower next offset (or one past the table) ends the glyph at the end of
    // 'glyf', as FreeType reads it (PARROCHA_NOLOCAORDER=1: such a glyph is empty).
    static const bool no_order = getenv("PARROCHA_NOLOCAORDER") != nullptr;
    if (!no_order && r.ok && a < glyf_n_ && (b < a || b > glyf_n_)) b = glyf_n_;
    if (!r.ok || b <= a || b > glyf_n_) return false;
    *off = glyf_ + a;
    *len = b - a;
    return true;
}

bool TrueTypeFont::outline(u32 gid, GlyphPath &out, int depth, const double m[6]) {
    u32 go, gl;
    if (depth > 8 || !glyph_range(gid, &go, &gl)) return true;
    Rd r{data_.data(), size_t(go) + gl};
    int nc = r.i16at(go);
    if (nc >= 0) {
        size_t o = go + 10;
        std::vector<u32> ends(static_cast<size_t>(nc));
        for (int i = 0; i < nc; i++) ends[size_t(i)] = r.u16at(o + size_t(i) * 2);
        o += size_t(nc) * 2;
        u32 npts = nc ? ends.back() + 1 : 0;
        if (!r.ok || npts > 65536) return false;
        o += 2 + r.u16at(o);  // instructions
        std::vector<u8> fl(npts);
        for (u32 i = 0; i < npts && r.ok;) {
            u8 f = u8(r.u8at(o++));
            fl[i++] = f;
            if (f & 8) {
                u32 rep = r.u8at(o++);
                while (rep-- && i < npts) fl[i++] = f;
            }
        }
        std::vector<double> xs(npts), ys(npts);
        i32 v = 0;
        for (u32 i = 0; i < npts && r.ok; i++) {
            u8 f = fl[i];
            if (f & 2) { i32 d = i32(r.u8at(o++)); v += (f & 16) ? d : -d; }
            else if (!(f & 16)) { v += r.i16at(o); o += 2; }
            xs[i] = v;
        }
        v = 0;
        for (u32 i = 0; i < npts && r.ok; i++) {
            u8 f = fl[i];
            if (f & 4) { i32 d = i32(r.u8at(o++)); v += (f & 32) ? d : -d; }
            else if (!(f & 32)) { v += r.i16at(o); o += 2; }
            ys[i] = v;
        }
        if (!r.ok) return false;
        PB pb{out, {m[0], m[1], m[2], m[3], m[4], m[5]}};
        u32 s = 0;
        for (int c = 0; c < nc; c++) {
            u32 e = ends[size_t(c)];
            if (e < s || e >= npts) return false;
            u32 n = e - s + 1;
            auto on = [&](u32 k) { return (fl[s + k % n] & 1) != 0; };
            auto X = [&](u32 k) { return xs[s + k % n]; };
            auto Y = [&](u32 k) { return ys[s + k % n]; };
            // Start at an on-curve point, or the midpoint of the first two off-curve points.
            u32 k0 = 0;
            while (k0 < n && !on(k0)) k0++;
            double sx, sy;
            if (k0 == n) { sx = (X(0) + X(1)) / 2; sy = (Y(0) + Y(1)) / 2; k0 = 0; }
            else { sx = X(k0); sy = Y(k0); }
            bool start_on = k0 < n && on(k0);
            pb.move(sx, sy);
            double cx = sx, cy = sy;
            auto quad = [&](double qx, double qy, double x, double y) {
                pb.cubic(cx + 2.0 / 3 * (qx - cx), cy + 2.0 / 3 * (qy - cy), x + 2.0 / 3 * (qx - x), y + 2.0 / 3 * (qy - y), x, y);
                cx = x;
                cy = y;
            };
            bool have_q = false;
            double qx = 0, qy = 0;
            for (u32 j = 1; j <= n; j++) {
                u32 k = k0 + j;
                if (j == n && !start_on) {  // closing back to a synthetic start
                    if (have_q) quad(qx, qy, sx, sy);
                    else if (on(k)) { /* nothing */ }
                    break;
                }
                double x = X(k), y = Y(k);
                if (on(k)) {
                    if (have_q) quad(qx, qy, x, y);
                    else { pb.line(x, y); cx = x; cy = y; }
                    have_q = false;
                } else {
                    if (have_q) quad(qx, qy, (qx + x) / 2, (qy + y) / 2);
                    qx = x;
                    qy = y;
                    have_q = true;
                }
            }
            if (have_q && start_on) quad(qx, qy, sx, sy);
            pb.close();
            s = e + 1;
        }
        return true;
    }
    // Composite.
    size_t o = go + 10;
    for (int guard = 0; guard < 64; guard++) {
        u32 flags = r.u16at(o), sub = r.u16at(o + 2);
        o += 4;
        double dx = 0, dy = 0;
        if (flags & 1) { dx = r.i16at(o); dy = r.i16at(o + 2); o += 4; }
        else { dx = int8_t(u8(r.u8at(o))); dy = int8_t(u8(r.u8at(o + 1))); o += 2; }
        if (!(flags & 2)) dx = dy = 0;  // point matching: not supported, keep in place
        double a = 1, b = 0, c = 0, d = 1;
        auto f2 = [&](size_t at) { return double(r.i16at(at)) / 16384.0; };
        if (flags & 8) { a = d = f2(o); o += 2; }
        else if (flags & 0x40) { a = f2(o); d = f2(o + 2); o += 4; }
        else if (flags & 0x80) { a = f2(o); b = f2(o + 2); c = f2(o + 4); d = f2(o + 6); o += 8; }
        if (!r.ok) return false;
        // Component matrix then the parent's.
        double cm[6] = {a * m[0] + b * m[2], a * m[1] + b * m[3], c * m[0] + d * m[2], c * m[1] + d * m[3],
                        dx * m[0] + dy * m[2] + m[4], dx * m[1] + dy * m[3] + m[5]};
        if (!outline(sub, out, depth + 1, cm)) return false;
        if (!(flags & 0x20)) break;
    }
    return true;
}

const GlyphPath *TrueTypeFont::glyph(u32 gid) {
    if (auto it = cache_.find(gid); it != cache_.end()) return it->second.get();
    auto g = std::make_unique<GlyphPath>();
    const double id[6] = {1, 0, 0, 1, 0, 0};
    bool ok = outline(gid, *g, 0, id);
    g->width = advance(gid);
    if (!ok) { g->verbs.clear(); g->pts.clear(); }
    GlyphPath *p = g.get();
    cache_[gid] = std::move(g);
    return p;
}

// ---------------------------------------------------------------- CFF

namespace {

bool read_index(Rd &r, size_t &pos, std::vector<u32> &off, u32 &base) {
    off.clear();
    u32 count = r.u16at(pos);
    if (!r.ok) return false;
    if (count == 0) { pos += 2; base = u32(pos); return true; }
    int osz = int(r.u8at(pos + 2));
    if (osz < 1 || osz > 4) return false;
    off.resize(size_t(count) + 1);
    for (u32 i = 0; i <= count; i++) off[i] = r.uNat(pos + 3 + size_t(i) * size_t(osz), osz);
    if (!r.ok) return false;
    base = u32(pos + 3 + size_t(count + 1) * size_t(osz) - 1);
    for (u32 i = 0; i <= count; i++)
        if (off[i] < 1 || (i && off[i] < off[i - 1]) || size_t(base) + off[i] > r.n) return false;
    pos = size_t(base) + off[count];
    return true;
}

// DICT: operator → operands (escape ops as 1200 + b).
using Dict = std::unordered_map<int, std::vector<double>>;
Dict read_dict(Rd &r, size_t a, size_t b) {
    Dict d;
    std::vector<double> st;
    size_t i = a;
    while (i < b && i < r.n) {
        u32 v = r.p[i];
        if (v <= 21) {
            int op = int(v);
            i++;
            if (v == 12) { op = 1200 + int(r.u8at(i)); i++; }
            d[op] = st;
            st.clear();
        } else if (v == 28) { st.push_back(r.i16at(i + 1)); i += 3; }
        else if (v == 29) { st.push_back(double(i32(r.u32at(i + 1)))); i += 5; }
        else if (v == 30) {
            std::string s;
            i++;
            bool end = false;
            while (i < b && !end) {
                u32 by = r.p[i++];
                for (int k = 0; k < 2 && !end; k++) {
                    u32 nib = k ? by & 15 : by >> 4;
                    if (nib <= 9) s += char('0' + nib);
                    else if (nib == 10) s += '.';
                    else if (nib == 11) s += 'E';
                    else if (nib == 12) s += "E-";
                    else if (nib == 14) s += '-';
                    else if (nib == 15) end = true;
                }
            }
            st.push_back(std::strtod(s.c_str(), nullptr));
        } else if (v >= 32 && v <= 246) { st.push_back(double(i32(v) - 139)); i++; }
        else if (v >= 247 && v <= 250) { st.push_back(double((i32(v) - 247) * 256 + i32(r.u8at(i + 1)) + 108)); i += 2; }
        else if (v >= 251 && v <= 254) { st.push_back(double(-(i32(v) - 251) * 256 - i32(r.u8at(i + 1)) - 108)); i += 2; }
        else i++;
        if (st.size() > 64) st.clear();
    }
    return d;
}

double dget(const Dict &d, int op, size_t k, double def) {
    auto it = d.find(op);
    return it != d.end() && it->second.size() > k ? it->second[k] : def;
}

}  // namespace

Result<std::unique_ptr<CffFont>> CffFont::load(Bytes file) {
    auto f = std::make_unique<CffFont>();
    // OpenType wrapper: take the 'CFF ' table.
    if (file.n > 12 && std::memcmp(file.p, "OTTO", 4) == 0) {
        Rd r{file.p, file.n};
        u32 ntab = r.u16at(4);
        for (u32 i = 0; i < ntab; i++) {
            size_t rec = 12 + size_t(i) * 16;
            if (r.u32at(rec) == 0x43464620) {
                u32 off = r.u32at(rec + 8), len = r.u32at(rec + 12);
                if (r.ok && off <= file.n && len <= file.n - off) file = Bytes{file.p + off, len};
                break;
            }
        }
    }
    f->data_.assign(file.p, file.p + file.n);
    Rd r{f->data_.data(), f->data_.size()};
    size_t pos = r.u8at(2);
    std::vector<u32> name_off, top_off, str_off;
    u32 name_b, top_b, str_b;
    if (!read_index(r, pos, name_off, name_b) || !read_index(r, pos, top_off, top_b) || top_off.size() < 2 ||
        !read_index(r, pos, str_off, str_b) || !read_index(r, pos, f->gsubrs_.off, f->gsubrs_.base))
        return fail(Err::Syntax, "cff: bad header indexes");
    for (size_t i = 0; i + 1 < str_off.size(); i++)
        f->custom_.emplace_back(reinterpret_cast<const char *>(r.p + str_b + str_off[i]), str_off[i + 1] - str_off[i]);
    Dict top = read_dict(r, top_b + top_off[0], top_b + top_off[1]);
    const bool top_fm = top.count(1207) && top.find(1207)->second.size() == 6;
    if (top_fm)
        for (int i = 0; i < 6; i++) f->matrix[i] = top.find(1207)->second[size_t(i)];
    f->cid_ = top.count(1230) != 0;
    size_t cs = size_t(dget(top, 17, 0, 0));
    if (!cs || cs >= r.n) return fail(Err::Syntax, "cff: no CharStrings");
    size_t p2 = cs;
    if (!read_index(r, p2, f->charstrings_.off, f->charstrings_.base)) return fail(Err::Syntax, "cff: bad CharStrings");
    u32 ng = u32(f->charstrings_.count());
    auto read_priv = [&](const Dict &d) {
        Priv pv;
        size_t psz = size_t(dget(d, 18, 0, 0)), poff = size_t(dget(d, 18, 1, 0));
        if (poff && poff < r.n && psz <= r.n - poff) {
            Dict pd = read_dict(r, poff, poff + psz);
            pv.default_w = dget(pd, 20, 0, 0);
            pv.nominal_w = dget(pd, 21, 0, 0);
            if (double so = dget(pd, 19, 0, 0); so > 0 && poff + size_t(so) < r.n) {
                size_t sp = poff + size_t(so);
                if (!read_index(r, sp, pv.subrs.off, pv.subrs.base)) pv.subrs.off.clear();
            }
        }
        return pv;
    };
    if (f->cid_) {
        size_t fda = size_t(dget(top, 1236, 0, 0));
        std::vector<u32> fd_off;
        u32 fd_b;
        if (fda && fda < r.n && read_index(r, fda, fd_off, fd_b))
            for (size_t i = 0; i + 1 < fd_off.size() && i < 256; i++) {
                Dict fdd = read_dict(r, fd_b + fd_off[i], fd_b + fd_off[i + 1]);
                Priv pv = read_priv(fdd);
                if (auto it = fdd.find(1207); it != fdd.end() && it->second.size() == 6) {
                    pv.has_fm = true;
                    for (int k = 0; k < 6; k++) pv.fm[k] = it->second[size_t(k)];
                }
                f->privs_.push_back(std::move(pv));
            }
        // A Font DICT's FontMatrix applies before the top one (CFF spec, 5176 §19), which then defaults to the
        // identity: the first FD's product becomes the font's matrix, and a glyph of an FD with another one is
        // drawn in that space (PARROCHA_NOFDMATRIX=1: every FD in the top matrix, as before).
        static const bool no_fdm = getenv("PARROCHA_NOFDMATRIX") != nullptr;
        if (!no_fdm && !f->privs_.empty() && f->privs_[0].has_fm) {
            const double I[6] = {1, 0, 0, 1, 0, 0};
            const double *T = top_fm ? f->matrix : I;
            auto mul = [](const double *a, const double *b, double *o) {  // row vectors: p·a·b
                double t[6] = {a[0] * b[0] + a[1] * b[2], a[0] * b[1] + a[1] * b[3], a[2] * b[0] + a[3] * b[2],
                               a[2] * b[1] + a[3] * b[3], a[4] * b[0] + a[5] * b[2] + b[4], a[4] * b[1] + a[5] * b[3] + b[5]};
                for (int k = 0; k < 6; k++) o[k] = t[k];
            };
            double base[6];
            mul(f->privs_[0].fm, T, base);
            const double det = base[0] * base[3] - base[1] * base[2];
            if (std::isfinite(det) && std::fabs(det) > 1e-30) {
                const double inv[6] = {base[3] / det, -base[1] / det, -base[2] / det, base[0] / det,
                                       (base[2] * base[5] - base[3] * base[4]) / det, (base[1] * base[4] - base[0] * base[5]) / det};
                for (Priv &pv : f->privs_) {
                    if (!pv.has_fm) continue;
                    double c[6];
                    mul(pv.fm, T, c);
                    mul(c, inv, pv.rel);
                }
                for (int k = 0; k < 6; k++) f->matrix[k] = base[k];
            }
        }
        size_t fs = size_t(dget(top, 1237, 0, 0));
        if (fs && fs < r.n) {
            f->fd_select_.assign(ng, 0);
            u32 fmt = r.u8at(fs);
            if (fmt == 0) {
                for (u32 g = 0; g < ng; g++) f->fd_select_[g] = u8(r.u8at(fs + 1 + g));
            } else if (fmt == 3) {
                u32 nr = r.u16at(fs + 1);
                for (u32 i = 0; i < nr && r.ok; i++) {
                    size_t at = fs + 3 + size_t(i) * 3;
                    u32 first = r.u16at(at), fd = r.u8at(at + 2), next = r.u16at(at + 3);
                    for (u32 g = first; g < next && g < ng; g++) f->fd_select_[g] = u8(fd);
                }
            }
        }
    }
    if (f->privs_.empty()) f->privs_.push_back(read_priv(top));
    // Charset: GID → SID (or CID).
    f->charset_.assign(ng, 0);
    size_t chs = size_t(dget(top, 15, 0, 0));
    if (chs > 2 && chs < r.n) {
        u32 fmt = r.u8at(chs);
        size_t o = chs + 1;
        u32 g = 1;
        if (fmt == 0) {
            for (; g < ng && r.ok; g++, o += 2) f->charset_[g] = u16(r.u16at(o));
        } else if (fmt == 1 || fmt == 2) {
            while (g < ng && r.ok) {
                u32 first = r.u16at(o), left = fmt == 1 ? r.u8at(o + 2) : r.u16at(o + 2);
                o += fmt == 1 ? 3 : 4;
                for (u32 k = 0; k <= left && g < ng; k++) f->charset_[g++] = u16(first + k);
            }
        }
    } else {
        for (u32 g = 0; g < ng; g++) f->charset_[g] = u16(g);  // ISOAdobe (and the expert sets, approximately)
    }
    if (!f->cid_)
        for (u32 g = 0; g < ng; g++) f->by_name_.emplace(f->sid_name(f->charset_[g]), g);
    // Encoding (simple fonts): code → glyph name.
    size_t enc = size_t(dget(top, 16, 0, 0));
    if (!f->cid_ && enc > 1 && enc < r.n) {
        u32 fmt = r.u8at(enc);
        size_t o = enc + 1;
        if ((fmt & 0x7F) == 0) {
            u32 nc = r.u8at(o++);
            for (u32 i = 0; i < nc && i + 1 < ng; i++) f->enc_[r.u8at(o + i) & 255] = f->sid_name(f->charset_[i + 1]);
            o += nc;
        } else if ((fmt & 0x7F) == 1) {
            u32 nr = r.u8at(o++);
            u32 g = 1;
            for (u32 i = 0; i < nr && r.ok; i++, o += 2) {
                u32 first = r.u8at(o), left = r.u8at(o + 1);
                for (u32 k = 0; k <= left && g < ng; k++, g++)
                    if (first + k < 256) f->enc_[first + k] = f->sid_name(f->charset_[g]);
            }
        }
        if (fmt & 0x80) {
            u32 ns = r.u8at(o++);
            for (u32 i = 0; i < ns && r.ok; i++, o += 3) f->enc_[r.u8at(o) & 255] = f->sid_name(r.u16at(o + 1));
        }
    } else if (!f->cid_) {
        for (int c = 0; c < 256; c++)
            if (const char *n = standard_name(c)) f->enc_[c] = n;
    }
    return f;
}

std::string CffFont::sid_name(u32 sid) const {
    if (sid < kCffStdN) return kCffStd[sid];
    if (sid - kCffStdN < custom_.size()) return custom_[sid - kCffStdN];
    return {};
}

std::string CffFont::builtin_name(int code) const { return code >= 0 && code < 256 ? enc_[code] : std::string(); }

u32 CffFont::gid_of_cid(u32 cid) const {
    if (!cid_) return cid;
    for (u32 g = 0; g < charset_.size(); g++)
        if (charset_[g] == cid) return g;
    return 0;
}

const GlyphPath *CffFont::glyph_named(const std::string &name) {
    auto it = by_name_.find(name);
    return it == by_name_.end() ? nullptr : glyph(it->second);
}

const GlyphPath *CffFont::glyph(u32 gid) {
    if (auto it = cache_.find(gid); it != cache_.end()) return it->second.get();
    auto g = std::make_unique<GlyphPath>();
    if (gid >= charstrings_.count() || !run(gid, *g)) { g->verbs.clear(); g->pts.clear(); }
    const Priv &pv = privs_[fd_select_.empty() || gid >= fd_select_.size() || fd_select_[gid] >= privs_.size() ? 0 : fd_select_[gid]];
    g->width *= pv.rel[0];  // the advance in the font matrix's space, like the outline
    GlyphPath *p = g.get();
    cache_[gid] = std::move(g);
    return p;
}

// Type 2 charstring interpreter (outline and width only; hints are skipped).
bool CffFont::run(u32 gid, GlyphPath &out, int seac_depth) {
    const Priv &pv = privs_[fd_select_.empty() || gid >= fd_select_.size() || fd_select_[gid] >= privs_.size() ? 0 : fd_select_[gid]];
    PB pb{out, {pv.rel[0], pv.rel[1], pv.rel[2], pv.rel[3], pv.rel[4], pv.rel[5]}};
    double st[48];
    int sp = 0;
    double x = 0, y = 0;
    int nstems = 0;
    bool width_done = false;
    out.width = pv.default_w;
    auto bias = [](size_t n) { return n < 1240 ? 107 : n < 33900 ? 1131 : 32768; };
    auto take_width = [&](int expected_even) {
        // Stack-clearing operators: an extra leading operand is the width.
        if (!width_done) {
            if (expected_even ? (sp % 2 == 1) : (sp > 0)) out.width = pv.nominal_w + st[0];
            width_done = true;
            return (expected_even ? (sp % 2 == 1) : (sp > 0)) ? 1 : 0;
        }
        return 0;
    };
    struct Frame { u32 a, b; };
    Frame stack[12];
    int depth = 0;
    u32 a = charstrings_.base + charstrings_.off[gid], b = charstrings_.base + charstrings_.off[gid + 1];
    const u8 *d = data_.data();
    size_t steps = 0;
    while (true) {
        if (a >= b) {
            if (depth == 0) break;
            Frame fr = stack[--depth];
            a = fr.a;
            b = fr.b;
            continue;
        }
        if (++steps > 200000) return false;
        u32 v = d[a++];
        if (v >= 32 || v == 28) {
            double num;
            if (v == 28) { if (a + 2 > b) return false; num = double(int16_t(u16(d[a] << 8 | d[a + 1]))); a += 2; }
            else if (v <= 246) num = double(i32(v) - 139);
            else if (v <= 250) { if (a >= b) return false; num = double((i32(v) - 247) * 256 + d[a++] + 108); }
            else if (v <= 254) { if (a >= b) return false; num = double(-(i32(v) - 251) * 256 - d[a++] - 108); }
            else { if (a + 4 > b) return false; num = double(i32(u32(d[a]) << 24 | u32(d[a + 1]) << 16 | u32(d[a + 2]) << 8 | d[a + 3])) / 65536.0; a += 4; }
            if (sp < 48) st[sp++] = num;
            continue;
        }
        switch (v) {
        case 1: case 3: case 18: case 23: {  // stems
            int k = take_width(1);
            nstems += (sp - k) / 2;
            sp = 0;
            break;
        }
        case 19: case 20: {  // hintmask / cntrmask (implicit vstem operands first)
            int k = take_width(1);
            nstems += (sp - k) / 2;
            sp = 0;
            a += u32((nstems + 7) / 8);
            break;
        }
        case 21: {  // rmoveto
            int k = 0;
            if (!width_done) { width_done = true; if (sp > 2) { out.width = pv.nominal_w + st[0]; k = 1; } }
            // Extra operands below the two (a second "width" past the first moveto, in broken fonts): the top two
            // are the move, as FreeType pops them (PARROCHA_NOMOVETOP=1: the bottom ones).
            static const bool no_top = getenv("PARROCHA_NOMOVETOP") != nullptr;
            if (!no_top && sp - k > 2) k = sp - 2;
            if (sp - k >= 2) { x += st[k]; y += st[k + 1]; }
            pb.move(x, y);
            sp = 0;
            break;
        }
        case 22: case 4: {  // hmoveto / vmoveto
            int k = 0;
            if (!width_done) { width_done = true; if (sp > 1) { out.width = pv.nominal_w + st[0]; k = 1; } }
            static const bool no_top1 = getenv("PARROCHA_NOMOVETOP") != nullptr;
            if (!no_top1 && sp - k > 1) k = sp - 1;
            if (sp - k >= 1) (v == 22 ? x : y) += st[k];
            pb.move(x, y);
            sp = 0;
            break;
        }
        case 5:  // rlineto
            for (int i = 0; i + 1 < sp; i += 2) { x += st[i]; y += st[i + 1]; pb.line(x, y); }
            sp = 0;
            break;
        case 6: case 7: {  // hlineto / vlineto (alternating)
            bool h = v == 6;
            for (int i = 0; i < sp; i++, h = !h) {
                if (h) x += st[i]; else y += st[i];
                pb.line(x, y);
            }
            sp = 0;
            break;
        }
        case 8: case 24: {  // rrcurveto / rcurveline
            int i = 0;
            int ncurve = v == 24 ? (sp - 2) / 6 : sp / 6;
            for (int c = 0; c < ncurve; c++, i += 6) {
                double x1 = x + st[i], y1 = y + st[i + 1], x2 = x1 + st[i + 2], y2 = y1 + st[i + 3];
                x = x2 + st[i + 4];
                y = y2 + st[i + 5];
                pb.cubic(x1, y1, x2, y2, x, y);
            }
            if (v == 24 && i + 1 < sp) { x += st[i]; y += st[i + 1]; pb.line(x, y); }
            sp = 0;
            break;
        }
        case 25: {  // rlinecurve
            int i = 0;
            for (; i + 6 < sp; i += 2) { x += st[i]; y += st[i + 1]; pb.line(x, y); }
            if (i + 5 < sp) {
                double x1 = x + st[i], y1 = y + st[i + 1], x2 = x1 + st[i + 2], y2 = y1 + st[i + 3];
                x = x2 + st[i + 4];
                y = y2 + st[i + 5];
                pb.cubic(x1, y1, x2, y2, x, y);
            }
            sp = 0;
            break;
        }
        case 26: case 27: {  // vvcurveto / hhcurveto
            int i = 0;
            double d1 = 0;
            if (sp % 4 == 1) d1 = st[i++];
            for (; i + 3 < sp; i += 4) {
                double x1, y1;
                if (v == 26) { x1 = x + d1; y1 = y + st[i]; }
                else { x1 = x + st[i]; y1 = y + d1; }
                double x2 = x1 + st[i + 1], y2 = y1 + st[i + 2];
                if (v == 26) { x = x2; y = y2 + st[i + 3]; }
                else { x = x2 + st[i + 3]; y = y2; }
                pb.cubic(x1, y1, x2, y2, x, y);
                d1 = 0;
            }
            sp = 0;
            break;
        }
        case 30: case 31: {  // vhcurveto / hvcurveto
            bool h = v == 31;
            int i = 0;
            while (i + 3 < sp) {
                bool last = i + 4 >= sp - 1;
                double extra = (last && sp - i == 5) ? st[i + 4] : 0;
                double x1, y1, x2, y2;
                if (h) {
                    x1 = x + st[i]; y1 = y;
                    x2 = x1 + st[i + 1]; y2 = y1 + st[i + 2];
                    y = y2 + st[i + 3]; x = x2 + extra;
                } else {
                    x1 = x; y1 = y + st[i];
                    x2 = x1 + st[i + 1]; y2 = y1 + st[i + 2];
                    x = x2 + st[i + 3]; y = y2 + extra;
                }
                pb.cubic(x1, y1, x2, y2, x, y);
                i += 4;
                h = !h;
            }
            sp = 0;
            break;
        }
        case 10: case 29: {  // callsubr / callgsubr
            if (!sp || depth >= 10) return false;
            const Index &ix = v == 10 ? pv.subrs : gsubrs_;
            i64 n = i64(st[--sp]) + bias(ix.count());
            if (n < 0 || size_t(n) >= ix.count()) return false;
            stack[depth++] = Frame{a, b};
            a = ix.base + ix.off[size_t(n)];
            b = ix.base + ix.off[size_t(n) + 1];
            break;
        }
        case 11:  // return
            if (depth == 0) return false;
            { Frame fr = stack[--depth]; a = fr.a; b = fr.b; }
            break;
        case 14: {  // endchar; with four more operands, seac: a base glyph and an accent (StandardEncoding codes)
            if (!width_done && (sp == 1 || sp == 5)) out.width = pv.nominal_w + st[0];
            pb.close();
            if ((sp == 4 || sp == 5) && seac_depth == 0 && !cid_) {
                const int k = sp - 4;
                const double adx = st[k], ady = st[k + 1];
                const int bc = int(st[k + 2]), ac = int(st[k + 3]);
                const char *bn = standard_name(bc), *an = standard_name(ac);
                auto bi = bn ? by_name_.find(bn) : by_name_.end(), ai = an ? by_name_.find(an) : by_name_.end();
                if (bi != by_name_.end() && ai != by_name_.end()) {
                    GlyphPath base, acc;
                    if (run(bi->second, base, 1)) out.append(base, 0, 0);
                    if (run(ai->second, acc, 1)) out.append(acc, adx, ady);
                }
            }
            return true;
        }
        case 12: {
            if (a >= b) return false;
            u32 e = d[a++];
            auto flexout = [&](double (&p)[12]) {
                double x1 = x + p[0], y1 = y + p[1], x2 = x1 + p[2], y2 = y1 + p[3], x3 = x2 + p[4], y3 = y2 + p[5];
                pb.cubic(x1, y1, x2, y2, x3, y3);
                double x4 = x3 + p[6], y4 = y3 + p[7], x5 = x4 + p[8], y5 = y4 + p[9];
                x = x5 + p[10];
                y = y5 + p[11];
                pb.cubic(x4, y4, x5, y5, x, y);
            };
            if (e == 35 && sp >= 12) {  // flex
                double p[12];
                for (int i = 0; i < 12; i++) p[i] = st[i];
                flexout(p);
            } else if (e == 34 && sp >= 7) {  // hflex
                double p[12] = {st[0], 0, st[1], st[2], st[3], 0, st[4], 0, st[5], -st[2], st[6], 0};
                flexout(p);
            } else if (e == 36 && sp >= 9) {  // hflex1
                double p[12] = {st[0], st[1], st[2], st[3], st[4], 0, st[5], 0, st[6], st[7], st[8], 0};
                p[11] = -(st[1] + st[3] + st[7]);
                flexout(p);
            } else if (e == 37 && sp >= 11) {  // flex1
                double dx = st[0] + st[2] + st[4] + st[6] + st[8], dy = st[1] + st[3] + st[5] + st[7] + st[9];
                double p[12] = {st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7], st[8], st[9], 0, 0};
                if (std::fabs(dx) > std::fabs(dy)) { p[10] = st[10]; p[11] = -dy; }
                else { p[10] = -dx; p[11] = st[10]; }
                flexout(p);
            } else if (e == 18 && sp >= 1) { sp--; }                                         // drop
            else if (e == 28 && sp >= 2) { std::swap(st[sp - 1], st[sp - 2]); continue; }  // exch
            else if (e == 27 && sp >= 1 && sp < 48) { st[sp] = st[sp - 1]; sp++; continue; } // dup
            else if (e == 10 && sp >= 2) { st[sp - 2] += st[sp - 1]; sp--; continue; }     // add
            else if (e == 11 && sp >= 2) { st[sp - 2] -= st[sp - 1]; sp--; continue; }     // sub
            else if (e == 24 && sp >= 2) { st[sp - 2] *= st[sp - 1]; sp--; continue; }     // mul
            else if (e == 12 && sp >= 2) { st[sp - 2] = st[sp - 1] ? st[sp - 2] / st[sp - 1] : 0; sp--; continue; }  // div
            else if (e == 14 && sp >= 1) { st[sp - 1] = -st[sp - 1]; continue; }           // neg
            else if (e == 9 && sp >= 1) { st[sp - 1] = std::fabs(st[sp - 1]); continue; }  // abs
            sp = 0;
            break;
        }
        default:
            sp = 0;  // reserved / unsupported
            break;
        }
    }
    pb.close();
    return true;
}

}  // namespace parrocha
