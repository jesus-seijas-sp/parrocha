#ifdef __AVX2__
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif
#include "interp.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <array>
#include <bit>
#include <atomic>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#include "../func/type4.hpp"
#include "../base/pool.hpp"
#include "../filter/jpx.hpp"
#include "../font/sfnt.hpp"
#include "../font/type1.hpp"
#include <span>
#include <optional>
#include "../filter/inflate.hpp"
#include "cmyk_grid.hpp"
#include "../func/pscalc.hpp"
#include "tokpipe.hpp"
#include "dotpipe.hpp"
#include <functional>
#include <sys/mman.h>
#include <mutex>
#include <condition_variable>
#include <filesystem>
#include <deque>
#include <future>
#include <map>
#include <chrono>
#include <memory>
#include <string>

namespace parrocha {
namespace {

// std::lround for x >= 0 (same result, half away from zero) without the libm call: the fractional part x − trunc(x)
// is exact, so the comparison with 0.5 is too.
inline int round_nonneg(double x) {
    int r = int(x);
    return x - double(r) >= 0.5 ? r + 1 : r;
}


constexpr double PI = 3.14159265358979323846;

// ------------------------------------------------------------------------------------------ paths

enum class Verb : u8 { Move, Line, Cubic, Close };

struct Path {
    std::vector<Verb> verbs;
    std::vector<Pt> pts;  // user space
    Pt cur{}, start{};
    bool has_cur = false;
    void clear() {
        verbs.clear();
        pts.clear();
        has_cur = false;
    }
    void move(Pt p) {
        verbs.push_back(Verb::Move);
        pts.push_back(p);
        cur = start = p;
        has_cur = true;
    }
    void line(Pt p) {
        if (!has_cur) return move(p);
        verbs.push_back(Verb::Line);
        pts.push_back(p);
        cur = p;
    }
    void cubic(Pt a, Pt b, Pt c) {
        if (!has_cur) move(a);
        verbs.push_back(Verb::Cubic);
        pts.push_back(a);
        pts.push_back(b);
        pts.push_back(c);
        cur = c;
    }
    void close() {
        if (!has_cur) return;
        verbs.push_back(Verb::Close);
        cur = start;
    }
};

// Flattens a path through matrix `m` into polylines; `tol` is the flattening tolerance in output units.
// `closed` (optional) receives, per subpath, whether it was explicitly closed.
// The points flatten() emits, as calls: move(Pt), line(Pt), close() (after a close the current point is the
// subpath's first point, as in Polys: a line before any move starts the first subpath).
// flatten_visit_range walks verbs [v0, v1) from point k0; started at a Move (or at 0) it emits what the whole walk
// emits there, since a Move resets the walk's state.
template <class Move, class Line, class Close>
void flatten_visit_range(const Path &p, const Mat &m, double tol, size_t v0, size_t v1, size_t k0, Move &&move, Line &&line,
                         Close &&close) {
    size_t k = k0;
    Pt last{}, sub0{};
    bool any = false;
    for (size_t vi = v0; vi < v1; vi++) {
        switch (p.verbs[vi]) {
        case Verb::Move:
            last = m.apply(p.pts[k++]);
            sub0 = last;
            any = true;
            move(last);
            break;
        case Verb::Line:
            last = m.apply(p.pts[k++]);
            if (!any) { sub0 = last; any = true; }
            line(last);
            break;
        case Verb::Cubic: {
            Pt a = last, b = m.apply(p.pts[k]), c = m.apply(p.pts[k + 1]), d = m.apply(p.pts[k + 2]);
            k += 3;
            double ddx = fmax_i(std::fabs(a.x - 2 * b.x + c.x), std::fabs(b.x - 2 * c.x + d.x));
            double ddy = fmax_i(std::fabs(a.y - 2 * b.y + c.y), std::fabs(b.y - 2 * c.y + d.y));
            double dd = std::hypot(ddx, ddy);
            // Clamped as a double: a huge curve would overflow the conversion.
            const double nd = std::ceil(std::sqrt(0.75 * dd / tol));
            const int n = std::isfinite(dd) && std::isfinite(nd) ? int(std::clamp(nd, 1.0, 512.0)) : 1;
            for (int i = 1; i <= n; i++) {
                double t = double(i) / n, u = 1 - t;
                double w0 = u * u * u, w1 = 3 * u * u * t, w2 = 3 * u * t * t, w3 = t * t * t;
                Pt q{w0 * a.x + w1 * b.x + w2 * c.x + w3 * d.x, w0 * a.y + w1 * b.y + w2 * c.y + w3 * d.y};
                if (!any) { sub0 = q; any = true; }
                line(q);
            }
            last = d;
            break;
        }
        case Verb::Close:
            close();
            if (any) last = sub0;
            break;
        }
    }
}
template <class Move, class Line, class Close>
void flatten_visit(const Path &p, const Mat &m, double tol, Move &&move, Line &&line, Close &&close) {
    flatten_visit_range(p, m, tol, 0, p.verbs.size(), 0, move, line, close);
}

// A big path flattens in pieces on the pool: it is cut only at a Move (which resets the walk), each piece
// flattens on its own and the pieces are joined in order, so the points, subpaths, closed flags and bounds are
// those of one walk. PARROCHA_NOPARFLATTEN=1 flattens in one walk.
static bool flatten_parallel(const Path &p, const Mat &m, double tol, Polys &out, std::vector<bool> *closed) {
    static const bool off = getenv("PARROCHA_NOPARFLATTEN") != nullptr;
    const size_t nv = p.verbs.size();
    const unsigned hw = cpu_count();
    if (off || nv < (size_t(1) << 18) || hw < 2 || p.verbs[0] != Verb::Move) return false;
    const unsigned np = std::min(hw, 16u);
    // Cut points: the first Move at or after each i·nv/np, with the point index there.
    std::vector<size_t> cv{0}, ck{0};
    {
        size_t k = 0, want = 1;
        for (size_t v = 0; v < nv && want < np; v++) {
            if (v >= want * nv / np && p.verbs[v] == Verb::Move && v > cv.back()) {
                cv.push_back(v);
                ck.push_back(k);
                want++;
                while (want < np && want * nv / np <= v) want++;
            }
            k += p.verbs[v] == Verb::Cubic ? 3 : p.verbs[v] == Verb::Close ? 0 : 1;
        }
    }
    const size_t nc = cv.size();
    if (nc < 2) return false;
    cv.push_back(nv);
    struct Piece { Polys q; std::vector<bool> cl; };
    std::vector<Piece> pc(nc);
    Pool::get().parallel_for(int(nc), [&](int i) {
        Piece &P = pc[size_t(i)];
        flatten_visit_range(
            p, m, tol, cv[size_t(i)], cv[size_t(i) + 1], ck[size_t(i)],
            [&](Pt q) { P.q.move(q); P.cl.push_back(false); },
            [&](Pt q) { P.q.line(q); },
            [&] { if (!P.cl.empty()) P.cl.back() = true; });
    });
    size_t npts = 0, nst = 0;
    for (const Piece &P : pc) npts += P.q.pts.size(), nst += P.q.starts.size();
    out.pts.reserve(npts);
    out.starts.reserve(nst);
    if (closed) closed->reserve(nst);
    for (const Piece &P : pc) {
        const u32 base = u32(out.pts.size());
        for (u32 st : P.q.starts) out.starts.push_back(base + st);
        out.pts.insert(out.pts.end(), P.q.pts.begin(), P.q.pts.end());
        if (closed) closed->insert(closed->end(), P.cl.begin(), P.cl.end());
        const Rect &b = P.q.bbox;  // per coordinate, as add() over the piece's points would have gone on
        Rect &o = out.bbox;
        o.x0 = b.x0 < o.x0 ? b.x0 : o.x0;
        o.y0 = b.y0 < o.y0 ? b.y0 : o.y0;
        o.x1 = b.x1 > o.x1 ? b.x1 : o.x1;
        o.y1 = b.y1 > o.y1 ? b.y1 : o.y1;
    }
    return true;
}

void flatten(const Path &p, const Mat &m, double tol, Polys &out, std::vector<bool> *closed = nullptr) {
    out.clear();
    if (closed) closed->clear();
    if (p.pts.size() < (size_t(1) << 32) && flatten_parallel(p, m, tol, out, closed)) return;
    flatten_visit(
        p, m, tol,
        [&](Pt q) {
            out.move(q);
            if (closed) closed->push_back(false);
        },
        [&](Pt q) { out.line(q); },
        [&] {
            if (closed && !closed->empty()) closed->back() = true;
        });
}

// Points flatten(p, m, tol) emits, for reserving (same segment counts).
size_t flatten_count(const Path &p, const Mat &m, double tol) {
    size_t k = 0, n_out = 0;
    Pt last{};
    for (Verb v : p.verbs) {
        switch (v) {
        case Verb::Move: last = m.apply(p.pts[k++]); n_out++; break;
        case Verb::Line: last = m.apply(p.pts[k++]); n_out++; break;
        case Verb::Cubic: {
            Pt a = last, b = m.apply(p.pts[k]), c = m.apply(p.pts[k + 1]), d = m.apply(p.pts[k + 2]);
            k += 3;
            double ddx = fmax_i(std::fabs(a.x - 2 * b.x + c.x), std::fabs(b.x - 2 * c.x + d.x));
            double ddy = fmax_i(std::fabs(a.y - 2 * b.y + c.y), std::fabs(b.y - 2 * c.y + d.y));
            double dd = std::hypot(ddx, ddy);
            int n = std::clamp(int(std::ceil(std::sqrt(0.75 * dd / tol))), 1, 512);
            if (!std::isfinite(dd)) n = 1;
            n_out += size_t(n);
            last = d;
            break;
        }
        case Verb::Close: break;  // (flatten moves `last` to the subpath start; a reserve estimate is enough here)
        }
    }
    return n_out;
}

// ------------------------------------------------------------------------------------------ stroker

struct StrokeStyle {
    double width = 1;  // user space
    int cap = 0, join = 0;
    double miter = 10;
    std::vector<double> dash;
    double phase = 0;
};

// Each piece is added as its own positively oriented polygon; nonzero fill gives their union.
struct Stroker {
    Polys &out;
    const Mat &m;    // user -> device
    double hw;       // half width, user space
    int round_n;     // segments for round joins/caps
    // Hairline LOD (device width < 0.5 px): joins are dropped and caps become a square extension. Under the
    // non-zero union a join only adds its outer wedge, at most ~w²/2 px² per vertex; galgo does the same.
    bool thin = false;

    void poly(std::initializer_list<Pt> user) {
        double area = 0;
        Pt prev = *(user.end() - 1);
        for (const Pt &p : user) {
            area += prev.x * p.y - p.x * prev.y;
            prev = p;
        }
        bool first = true;
        auto put = [&](const Pt &p) {
            Pt d = m.apply(p);
            if (first) { out.move(d); first = false; }
            else out.line(d);
        };
        if (area >= 0) for (const Pt &p : user) put(p);
        else for (auto it = user.end(); it != user.begin();) put(*--it);
    }
    void circle(Pt c) {
        bool first = true;
        // Counter-clockwise in user space, like every poly() piece: the same winding sign in device space
        // whatever the matrix, so the union fills. (PARROCHA_OLDCIRCLE=1: against device space, as before,
        // which cancels the stroke under it wherever the matrix flips y.)
        static const bool old = getenv("PARROCHA_OLDCIRCLE") != nullptr;
        const double sign = old && m.det() < 0 ? -1 : 1;
        for (int i = 0; i < round_n; i++) {
            double a = sign * 2 * PI * i / round_n;
            Pt d = m.apply({c.x + hw * std::cos(a), c.y + hw * std::sin(a)});
            if (first) { out.move(d); first = false; }
            else out.line(d);
        }
    }
    static Pt norm(Pt a, Pt b, double hw) {
        double dx = b.x - a.x, dy = b.y - a.y, l = std::hypot(dx, dy);
        return {-dy / l * hw, dx / l * hw};
    }
    void segment(Pt a, Pt b) {
        Pt n = norm(a, b, hw);
        poly({{a.x + n.x, a.y + n.y}, {b.x + n.x, b.y + n.y}, {b.x - n.x, b.y - n.y}, {a.x - n.x, a.y - n.y}});
    }
    void join(Pt a, Pt v, Pt b, int style, double miter) {
        Pt n1 = norm(a, v, hw), n2 = norm(v, b, hw);
        double cross = (v.x - a.x) * (b.y - v.y) - (v.y - a.y) * (b.x - v.x);
        if (std::fabs(cross) < 1e-18 && (v.x - a.x) * (b.x - v.x) + (v.y - a.y) * (b.y - v.y) > 0) return;  // straight
        if (style == 1) {
            circle(v);
            return;
        }
        // Outer side: opposite to the turn direction.
        double s = cross > 0 ? -1 : 1;
        Pt p1{v.x + s * n1.x, v.y + s * n1.y}, p2{v.x + s * n2.x, v.y + s * n2.y};
        poly({v, p1, p2});
        if (style == 0) {
            // Miter: tip where the offset lines meet; limit is 1/sin(θ/2).
            double cosang = (n1.x * n2.x + n1.y * n2.y) / (hw * hw);
            double ratio = std::sqrt(2.0 / std::fmax(1e-12, 1 + cosang));
            if (ratio <= miter) {
                Pt mid{(n1.x + n2.x) / 2, (n1.y + n2.y) / 2};
                double ml = std::hypot(mid.x, mid.y);
                if (ml > 1e-300) {
                    double tl = hw * ratio;
                    Pt tip{v.x + s * mid.x / ml * tl, v.y + s * mid.y / ml * tl};
                    poly({p1, tip, p2});
                }
            }
        }
    }
    void cap(Pt end, Pt from, int style) {
        if (style == 1) circle(end);
        else if (style == 2) {
            double dx = end.x - from.x, dy = end.y - from.y, l = std::hypot(dx, dy);
            Pt t{dx / l * hw, dy / l * hw}, n{-t.y, t.x};
            poly({{end.x + n.x, end.y + n.y}, {end.x + n.x + t.x, end.y + n.y + t.y},
                  {end.x - n.x + t.x, end.y - n.y + t.y}, {end.x - n.x, end.y - n.y}});
        }
    }
    // One polyline (user space).
    void polyline(std::span<const Pt> p, bool closed, const StrokeStyle &st) {
        // Drop zero-length steps.
        std::vector<Pt> q;
        q.reserve(p.size());
        for (const Pt &x : p)
            if (q.empty() || x.x != q.back().x || x.y != q.back().y) q.push_back(x);
        if (closed && q.size() > 2 && q.front().x == q.back().x && q.front().y == q.back().y) q.pop_back();
        if (q.size() == 1) {
            // Degenerate (two or more points at one place, or a closed single point): only a round cap paints it,
            // as a dot (ISO 32000 8.5.3.2: square and butt caps paint nothing; a lone moveto never paints).
            if (st.cap == 1 && (p.size() >= 2 || closed)) circle(q[0]);
            return;
        }
        size_t n = q.size();
        size_t segs = closed ? n : n - 1;
        for (size_t i = 0; i < segs; i++) segment(q[i], q[(i + 1) % n]);
        if (thin) {
            if (!closed && st.cap != 0) {
                cap(q[0], q[1], 2);
                cap(q[n - 1], q[n - 2], 2);
            }
            return;
        }
        for (size_t i = closed ? 0 : 1; i < (closed ? n : n - 1); i++)
            join(q[(i + n - 1) % n], q[i], q[(i + 1) % n], st.join, st.miter);
        if (!closed) {
            cap(q[0], q[1], st.cap);
            cap(q[n - 1], q[n - 2], st.cap);
        }
    }
};

// ------------------------------------------------------------------------------------------ state

struct PendingSMask { Obj sm, res; Mat ctm; };  // an ExtGState /SMask dictionary, its resources, the CTM at gs

struct GState {
    Mat ctm;
    float fill[3] = {0, 0, 0}, stroke[3] = {0, 0, 0};
    int fill_n = 1, stroke_n = 1;          // components of the current colour spaces
    bool fill_pattern = false, stroke_pattern = false;
    std::shared_ptr<const struct ColorConv> fill_conv, stroke_conv;  // special colour spaces, else null
    Obj fill_pat, stroke_pat;  // pattern objects when the colour space is /Pattern
    // Uncoloured tiling patterns (PaintType 2): the underlying space of [/Pattern base] and the colour given with
    // the pattern name; inside such a cell the colour is fixed (col_locked: colour operators are ignored).
    int fill_un = 0, stroke_un = 0;
    std::shared_ptr<const struct ColorConv> fill_uconv, stroke_uconv;
    float fill_pcol[3] = {0, 0, 0}, stroke_pcol[3] = {0, 0, 0};
    bool col_locked = false;
    float fa = 1, sa = 1;
    int bm = 0;  // blend mode (Canvas::blend numbering)
    StrokeStyle ss;
    std::shared_ptr<SpanMask> clip;
    std::shared_ptr<const struct PendingSMask> psm;  // a soft mask set by gs and not built yet (part of the clip)
    // The soft mask set by gs is part of the clip: the clip before it, and the clip right after it was built,
    // so that /SMask /None (or another /SMask) can take it out again while no other clip came after it.
    bool smask_on = false;
    std::shared_ptr<SpanMask> clip_unmasked, clip_masked;
    // Nested-clip run: clips applied in this state and its ancestors (q copies it). A Q that would restore a
    // state with fewer clips widens the clip, which the run cannot model; an equal count restores the same clip.
    u32 nested_clips = 0;
    // Text state (Tm/Tlm live in the interpreter: they are not part of the graphics state).
    double tc = 0, tw = 0, th = 1, tl = 0, tfs = 0, rise = 0;
    int tr = 0;
    struct FontEntry *font = nullptr;
};

struct FontEntry {
    std::shared_ptr<Type1Font> t1;  // null: font kind not drawn yet (TrueType, CFF, Type 3)
    std::shared_ptr<TrueTypeFont> tt;  // embedded TrueType (simple or CIDFontType2)
    std::shared_ptr<CffFont> cff;      // embedded CFF (Type1C, CIDFontType0C, OpenType)
    u32 gid[256] = {};                 // simple TrueType: code → glyph id (0 none)
    bool gid0[256] = {};               // ... unless the cmap maps the code to glyph 0 on purpose
    bool cid = false;                  // Type0: 2-byte codes (Identity CMaps), CID → GID
    std::vector<u16> cid2gid;          // empty: identity
    std::unordered_map<u32, double> cidw;  // CID → width / 1000
    double dw = 1.0;
    // Type0 encoding: an embedded CMap's codespace and CID mappings; empty `codespace`: 2-byte identity.
    struct CodeSpace { int n; u8 lo[4], hi[4]; };
    struct CidRange { int n; u32 lo, hi, cid; };
    std::vector<CodeSpace> codespace;
    std::vector<CidRange> cidmap;
    bool cmap_identity = true;  // codes not in `cidmap` are their CID (Identity base)
    // Vertical writing (WMode 1): DW2 and W2 (position vector vx, vy and advance w1, / 1000).
    bool vertical = false;
    double dw2[2] = {0.88, -1.0};
    std::unordered_map<u32, std::array<double, 3>> w2;  // CID → {w1, vx, vy}
    // Next code of `s` at `i`: its CID, and how many bytes it took.
    u32 next_cid(const std::string &s, size_t i, size_t *len) const {
        if (codespace.empty()) {
            *len = i + 1 < s.size() ? 2 : 1;
            return *len == 2 ? (u32(u8(s[i])) << 8 | u8(s[i + 1])) : u8(s[i]);
        }
        for (int n = 1; n <= 4; n++) {
            if (i + size_t(n) > s.size()) break;
            for (const CodeSpace &c : codespace) {
                if (c.n != n) continue;
                bool in = true;
                for (int k = 0; k < n && in; k++) in = u8(s[i + size_t(k)]) >= c.lo[k] && u8(s[i + size_t(k)]) <= c.hi[k];
                if (!in) continue;
                u32 code = 0;
                for (int k = 0; k < n; k++) code = code << 8 | u8(s[i + size_t(k)]);
                *len = size_t(n);
                for (const CidRange &r : cidmap)
                    if (r.n == n && code >= r.lo && code <= r.hi) return r.cid + (code - r.lo);
                return cmap_identity ? code : 0;
            }
        }
        *len = 1;  // no codespace matches: one byte, the .notdef CID
        return 0;
    }
    bool outline() const { return t1 || tt || cff; }
    const double *fm() const { return t1 ? t1->matrix : tt ? tt->matrix : cff ? cff->matrix : nullptr; }
    std::unordered_map<u32, std::string> cid_names;  // a substituted Type0 font: CID → glyph of `t1`
    bool t1_by_index = false;  // CIDFontType0 with a Type 1 program (/FontFile)
    bool stretch = false;  // a substitute: each glyph scaled horizontally to the width the PDF gives it
    const GlyphPath *glyph_cid(u32 c) {
        if (t1 && !tt && !cff) {
            if (t1_by_index) {  // an embedded Type 1 program: the CID (through CIDToGIDMap) is the glyph index
                const u32 gi = cid2gid.empty() ? c : c < cid2gid.size() ? cid2gid[c] : 0;
                const std::string n = gi ? t1->name_at(gi) : std::string();
                return n.empty() ? nullptr : t1->glyph(n);
            }
            auto it = cid_names.find(c);
            return it != cid_names.end() ? t1->glyph(it->second) : nullptr;
        }
        u32 g = cid2gid.empty() ? c : c < cid2gid.size() ? cid2gid[c] : 0;
        if (tt) {
            // A CIDToGIDMap that sends the CID to glyph 0 means glyph 0, which the readers draw
            // (PARROCHA_NOGIDMAP0=1: nothing).
            static const bool no_map0 = getenv("PARROCHA_NOGIDMAP0") != nullptr;
            return g || (c < cid2gid.size() && !no_map0) ? tt->glyph(g) : nullptr;
        }
        if (cff) {
            g = cff->cid_keyed() ? cff->gid_of_cid(c) : g;
            // CID 0 shown on purpose is the .notdef glyph, which the readers draw (PARROCHA_NOCID0=1: nothing).
            static const bool no_cid0 = getenv("PARROCHA_NOCID0") != nullptr;
            return g || (c == 0 && cff->cid_keyed() && !no_cid0) ? cff->glyph(g) : nullptr;
        }
        return nullptr;
    }
    double cid_width(u32 c) const { auto it = cidw.find(c); return it != cidw.end() ? it->second : dw; }
    bool t3 = false;                // Type 3: glyphs are content streams (CharProcs)
    double t3m[6] = {0.001, 0, 0, 0.001, 0, 0};
    Obj t3procs, t3res;
    double widths[256];             // glyph space / 1000
    std::string names[256];
    // Glyph per code, looked up once: 0 unknown yet, 1 none, else the GlyphPath.
    uintptr_t glyph_cache[256] = {};
    // Glyph dust (ink area and centroid) per code, filled on first use.
    double dust_area[256], dust_cx[256], dust_cy[256];
    bool dust_have[256] = {};
    const GlyphPath *glyph_for(unsigned char ch) {
        uintptr_t v = glyph_cache[ch];
        if (v == 0) {
            const GlyphPath *gp = (t1 && !names[ch].empty()) ? t1->glyph(names[ch])
                                  : tt                            ? (gid[ch] || gid0[ch] ? tt->glyph(gid[ch]) : nullptr)
                                  : (cff && !names[ch].empty())   ? cff->glyph_named(names[ch])
                                                                  : nullptr;
            v = gp ? uintptr_t(gp) : 1;
            glyph_cache[ch] = v;
        }
        return v == 1 ? nullptr : reinterpret_cast<const GlyphPath *>(v);
    }
};


// Operators as packed integers (≤ 3 bytes plus length), so dispatch compares integers, not strings.
template <size_t N>
constexpr u32 opcode(const char (&s)[N]) {
    u32 v = u32(N - 1) << 24;
    for (size_t i = 0; i + 1 < N && i < 3; i++) v |= u32(u8(s[i])) << (8 * i);
    return v;
}
inline u32 opcode_rt(std::string_view s) {
    u32 v = u32(s.size()) << 24;
    for (size_t i = 0; i < s.size() && i < 3; i++) v |= u32(u8(s[i])) << (8 * i);
    return v;
}

// Parallel inflate's marker form to bytes: dst[k] = src[k] if below 256, else win[src[k] - 256] (win: 32 KiB).
// 32 at a time: packed when none is a marker, else the markers gathered from a padded copy of the window.
static void resolve_markers(u8 *dst, const u16 *src, size_t n, const u8 *win) {
    size_t k = 0;
#ifdef __AVX2__
    const __m256i hi = _mm256_set1_epi16(short(0xFF00));
    std::unique_ptr<u8[]> pad;  // the window and 4 bytes more: a gather reads 4 bytes at each index
    auto res16 = [&](__m256i a) {  // 16 markers or bytes to 16 bytes (as u16)
        const __m256i lim = _mm256_set1_epi32(255), off = _mm256_set1_epi32(256), lo8 = _mm256_set1_epi32(0xFF);
        __m256i v0 = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(a));
        __m256i v1 = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(a, 1));
        const int *base = reinterpret_cast<const int *>(pad.get());
        v0 = _mm256_and_si256(_mm256_mask_i32gather_epi32(v0, base, _mm256_sub_epi32(v0, off), _mm256_cmpgt_epi32(v0, lim), 1), lo8);
        v1 = _mm256_and_si256(_mm256_mask_i32gather_epi32(v1, base, _mm256_sub_epi32(v1, off), _mm256_cmpgt_epi32(v1, lim), 1), lo8);
        return _mm256_permute4x64_epi64(_mm256_packus_epi32(v0, v1), 0xD8);
    };
    for (; k + 32 <= n; k += 32) {
        __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + k));
        __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + k + 16));
        if (!_mm256_testz_si256(_mm256_or_si256(a, b), hi)) {
            if (!pad) {
                pad.reset(new u8[32768 + 4]());
                std::memcpy(pad.get(), win, 32768);
            }
            a = res16(a);
            b = res16(b);
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + k), _mm256_permute4x64_epi64(_mm256_packus_epi16(a, b), 0xD8));
    }
#elif defined(__aarch64__)
    // 32 at a time: narrowed when none is a marker (NEON has no gather: a group with markers goes one by one).
    static const bool no_neon = getenv("PARROCHA_NONEONMARKERS") != nullptr;
    if (!no_neon)
        for (; k + 32 <= n; k += 32) {
            const uint16x8_t a0 = vld1q_u16(src + k), a1 = vld1q_u16(src + k + 8), a2 = vld1q_u16(src + k + 16),
                             a3 = vld1q_u16(src + k + 24);
            if (vmaxvq_u16(vmaxq_u16(vmaxq_u16(a0, a1), vmaxq_u16(a2, a3))) < 256) {
                vst1q_u8(dst + k, vcombine_u8(vmovn_u16(a0), vmovn_u16(a1)));
                vst1q_u8(dst + k + 16, vcombine_u8(vmovn_u16(a2), vmovn_u16(a3)));
            } else {
                // Without a branch: the window byte is always read (index wrapped into it) and then chosen or not.
                for (size_t j = k; j < k + 32; j++) {
                    const u16 v = src[j];
                    const u8 w = win[size_t(v - 256) & 32767];
                    dst[j] = v < 256 ? u8(v) : w;
                }
            }
        }
#endif
    for (; k < n; k++) dst[k] = src[k] < 256 ? u8(src[k]) : win[src[k] - 256];
}

// Quadrilinear interpolation in the CMYK grid of cmyk_grid.hpp (PARROCHA_NAIVECMYK=1: 1 - min(1, c + k)).
void cmyk_rgb(const double *c, float out[3]) {
    static const bool naive = getenv("PARROCHA_NAIVECMYK") != nullptr;
    if (naive) {
        double k = c[3];
        out[0] = float((1 - fmin_i(1.0, c[0] + k)));
        out[1] = float((1 - fmin_i(1.0, c[1] + k)));
        out[2] = float((1 - fmin_i(1.0, c[2] + k)));
        return;
    }
    int p[4];
    double f[4];
    for (int d = 0; d < 4; d++) {
        const double v = std::clamp(std::isfinite(c[d]) ? c[d] : 0.0, 0.0, 1.0) * 8;
        p[d] = std::min(7, int(v));
        f[d] = v - p[d];
    }
    double acc[3] = {0, 0, 0};
    for (int corner = 0; corner < 16; corner++) {
        double w = 1;
        int idx = 0;
        for (int d = 0; d < 4; d++) {
            const int b = (corner >> d) & 1;
            w *= b ? f[d] : 1 - f[d];
            idx = idx * 9 + p[d] + b;
        }
        if (w == 0) continue;
        const u8 *e = kCmykGrid + size_t(idx) * 3;
        acc[0] += w * e[0];
        acc[1] += w * e[1];
        acc[2] += w * e[2];
    }
    for (int k = 0; k < 3; k++) out[k] = float(std::clamp(acc[k] / 255, 0.0, 1.0));
}

void to_rgb(const double *v, int n, float out[3]) {
    auto cl = [](double x) { return float(std::clamp(std::isfinite(x) ? x : 0.0, 0.0, 1.0)); };
    if (n == 1) out[0] = out[1] = out[2] = cl(v[0]);
    else if (n == 3) { out[0] = cl(v[0]); out[1] = cl(v[1]); out[2] = cl(v[2]); }
    else if (n == 4) {
        double c[4] = {cl(v[0]), cl(v[1]), cl(v[2]), cl(v[3])};
        cmyk_rgb(c, out);
    }
}

// A PDF function (ISO 32000 §7.10) evaluated one point at a time: types 0 (sampled, multilinear), 2
// (exponential), 3 (stitching), 4 (PostScript, via the Type4 compiler) and arrays of 1-output functions.
// Used for colour conversion and shading lookup tables, built on the interpreter thread (type 4 owns scratch).
struct PdfFn {
    // Most outputs a function may give: every caller's buffer holds at least this many; a function with more is
    // refused when it is loaded.
    static constexpr int kMaxOut = 16;
    int type = 2, nin = 1, nout = 1;
    double dom[64] = {0, 1}, rng[32] = {};
    bool has_rng = false;
    std::vector<double> c0, c1;  // type 2
    double N = 1;
    std::vector<std::unique_ptr<PdfFn>> subs;  // type 3 (stitched) / -1 (array of 1-output functions)
    std::vector<double> bounds, enc;            // type 3
    std::shared_ptr<Type4> t4;                  // type 4
    std::shared_ptr<PsCalc> ps;                 // type 4 the compiler rejects: interpreted
    std::unique_ptr<Type4::Scratch> t4s;
    std::vector<double> t4in, t4out;
    std::vector<int> size;                      // type 0
    std::vector<double> samples, encode, decode;

    void eval(const double *in, double *out) {
        double x[32];
        for (int i = 0; i < nin && i < 32; i++) {
            double v = std::isfinite(in[i]) ? in[i] : dom[2 * i];
            x[i] = std::clamp(v, std::fmin(dom[2 * i], dom[2 * i + 1]), std::fmax(dom[2 * i], dom[2 * i + 1]));
        }
        switch (type) {
        case 2: {
            double p = (x[0] == 0 && N < 0) ? 0 : std::pow(x[0], N);
            for (int k = 0; k < nout; k++) {
                double a = k < int(c0.size()) ? c0[size_t(k)] : 0, b = k < int(c1.size()) ? c1[size_t(k)] : 1;
                out[k] = a + p * (b - a);
            }
            break;
        }
        case 3: {
            size_t k = 0;
            while (k < bounds.size() && x[0] >= bounds[k]) k++;
            double lo = k == 0 ? dom[0] : bounds[k - 1], hi = k == bounds.size() ? dom[1] : bounds[k];
            double e0 = enc[2 * k], e1 = enc[2 * k + 1];
            double t = hi > lo ? e0 + (x[0] - lo) * (e1 - e0) / (hi - lo) : e0;
            // Each part writes its own outputs: into a local buffer, then this function's count (a part with
            // more outputs than its parent would write past the caller's buffer).
            double sub_out[kMaxOut] = {};
            if (k < subs.size()) subs[k]->eval(&t, sub_out);
            for (int j = 0; j < nout; j++) out[j] = sub_out[j];
            break;
        }
        case 4: {
            if (ps) {
                if (!ps->eval(x, nin, out, nout))
                    for (int k = 0; k < nout; k++) out[k] = 0;
                break;
            }
            constexpr size_t L = Type4::LANES;
            for (int i = 0; i < nin; i++) t4in[size_t(i) * L] = x[i];
            t4->eval(t4in.data(), t4out.data(), 1, *t4s);
            for (int k = 0; k < nout; k++) out[k] = t4out[size_t(k) * L];
            break;
        }
        case 0: {
            // Multilinear interpolation over the sample grid.
            double e[8];
            int i0[8];
            double f[8];
            for (int i = 0; i < nin; i++) {
                double lo = dom[2 * i], hi = dom[2 * i + 1];
                double v = hi != lo ? encode[size_t(2 * i)] + (x[i] - lo) * (encode[size_t(2 * i + 1)] - encode[size_t(2 * i)]) / (hi - lo)
                                    : encode[size_t(2 * i)];
                e[i] = std::clamp(v, 0.0, double(size[size_t(i)] - 1));
                i0[i] = std::min(int(e[i]), size[size_t(i)] - 1);
                f[i] = e[i] - i0[i];
            }
            for (int k = 0; k < nout; k++) out[k] = 0;
            for (int corner = 0; corner < (1 << nin); corner++) {
                double w = 1;
                size_t idx = 0, stride = 1;
                for (int i = 0; i < nin; i++) {
                    int bit = (corner >> i) & 1;
                    int c = std::min(i0[i] + bit, size[size_t(i)] - 1);
                    w *= bit ? f[i] : 1 - f[i];
                    idx += size_t(c) * stride;
                    stride *= size_t(size[size_t(i)]);
                }
                if (w == 0) continue;
                for (int k = 0; k < nout; k++) out[k] += w * samples[idx * size_t(nout) + size_t(k)];
            }
            for (int k = 0; k < nout; k++) out[k] = decode[size_t(2 * k)] + out[k] * (decode[size_t(2 * k + 1)] - decode[size_t(2 * k)]);
            break;
        }
        case -1:
            for (size_t k = 0; k < subs.size() && int(k) < nout; k++) {
                double sub_out[kMaxOut] = {};
                subs[k]->eval(x, sub_out);
                out[k] = sub_out[0];
            }
            return;
        }
        if (has_rng)
            for (int k = 0; k < nout; k++)
                out[k] = std::clamp(std::isfinite(out[k]) ? out[k] : rng[2 * k], rng[2 * k], rng[2 * k + 1]);
    }
};

// A colour space beyond the device families: converts its components to RGB.
struct ColorConv {
    enum K { Device, Tint, Indexed, Lab, Cal } k = Device;
    int nin = 1;
    int dev_n = 3;                    // Device: 1, 3 or 4 components
    std::unique_ptr<PdfFn> fn;        // Tint: tint transform
    std::shared_ptr<ColorConv> base;  // Tint: alternate space; Indexed: base space
    std::vector<u8> lut;              // Indexed palette
    int hival = 0;
    double wp[3] = {0.9505, 1, 1.089}, range[4] = {-100, 100, -100, 100};
    double init[32] = {};  // initial colour components
    double gamma[3] = {1, 1, 1}, mtx[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};  // CalRGB / CalGray (nin 1: gamma[0] only)

    void rgb(const double *v, float out[3]) const {
        switch (k) {
        case Device: to_rgb(v, dev_n, out); return;
        case Tint: {
            double t[16] = {};
            fn->eval(v, t);
            if (base) base->rgb(t, out);
            else to_rgb(t, std::clamp(fn->nout, 1, 4), out);
            return;
        }
        case Indexed: {
            int bn = base ? base->nin : 3;
            int i = std::clamp(int(std::lround(std::isfinite(v[0]) ? v[0] : 0)), 0, hival);
            double c[8] = {};
            for (int j = 0; j < bn && j < 8; j++) {
                size_t o = size_t(i) * size_t(bn) + size_t(j);
                double b = o < lut.size() ? lut[o] / 255.0 : 0;
                // Palette bytes map onto the base space's natural range (Lab: L 0..100, a/b over its Range).
                if (base && base->k == Lab) b = j == 0 ? b * 100 : base->range[2 * (j - 1)] + b * (base->range[2 * (j - 1) + 1] - base->range[2 * (j - 1)]);
                c[j] = b;
            }
            if (base) base->rgb(c, out);
            else to_rgb(c, 3, out);
            return;
        }
        case Lab: {
            double L = std::clamp(v[0], 0.0, 100.0);
            double a = std::clamp(v[1], range[0], range[1]), b = std::clamp(v[2], range[2], range[3]);
            auto g = [](double x) { return x > 6.0 / 29 ? x * x * x : 108.0 / 841 * (x - 4.0 / 29); };
            double M = (L + 16) / 116;
            // XYZ relative to the white point, mapped onto D65 by scaling (von Kries on XYZ).
            double X = 0.9505 * g(M + a / 500), Y = g(M), Z = 1.089 * g(M - b / 200);
            double r = 3.2406 * X - 1.5372 * Y - 0.4986 * Z;
            double gg = -0.9689 * X + 1.8758 * Y + 0.0415 * Z;
            double bb = 0.0557 * X - 0.2040 * Y + 1.0570 * Z;
            auto enc = [](double c) {
                c = std::clamp(c, 0.0, 1.0);
                return float(c <= 0.0031308 ? 12.92 * c : 1.055 * std::pow(c, 1 / 2.4) - 0.055);
            };
            out[0] = enc(r); out[1] = enc(gg); out[2] = enc(bb);
            return;
        }
        case Cal: {
            // ISO 32000-1 §8.6.5.2-3: components to the power Gamma, through Matrix to XYZ relative to the white
            // point, scaled onto D65 (as Lab above), then sRGB.
            auto enc = [](double c) {
                c = std::clamp(std::isfinite(c) ? c : 0.0, 0.0, 1.0);
                return float(c <= 0.0031308 ? 12.92 * c : 1.055 * std::pow(c, 1 / 2.4) - 0.055);
            };
            if (nin == 1) {
                const double Y = std::pow(std::clamp(std::isfinite(v[0]) ? v[0] : 0.0, 0.0, 1.0), gamma[0]);
                out[0] = out[1] = out[2] = enc(Y);
                return;
            }
            double c[3];
            for (int i = 0; i < 3; i++) c[i] = std::pow(std::clamp(std::isfinite(v[i]) ? v[i] : 0.0, 0.0, 1.0), gamma[i]);
            double X = mtx[0] * c[0] + mtx[3] * c[1] + mtx[6] * c[2];
            double Y = mtx[1] * c[0] + mtx[4] * c[1] + mtx[7] * c[2];
            double Z = mtx[2] * c[0] + mtx[5] * c[1] + mtx[8] * c[2];
            if (wp[0] > 0 && wp[1] > 0 && wp[2] > 0) { X *= 0.9505 / wp[0]; Y *= 1 / wp[1]; Z *= 1.089 / wp[2]; }
            out[0] = enc(3.2406 * X - 1.5372 * Y - 0.4986 * Z);
            out[1] = enc(-0.9689 * X + 1.8758 * Y + 0.0415 * Z);
            out[2] = enc(0.0557 * X - 0.2040 * Y + 1.0570 * Z);
            return;
        }
        }
    }
};

// Result of resolving a colour space: component count, pattern flag and, for special spaces, a converter.
struct CSInfo {
    int n = 1;
    bool pattern = false;
    std::shared_ptr<ColorConv> conv;
    int under_n = 0;                        // [/Pattern base]: the base space's components
    std::shared_ptr<ColorConv> under_conv;  // and converter
};


// ------------------------------------------------------------------------------------------ nested clips
// "Commit what leaves" (after centollo's nested.rs, with anacleto's shrinking live range): pages made of many
// nested clips, each followed by an opaque fill covering the live region. Each of the 4×4 point samples of a
// pixel keeps one live interval per sample row; a sample takes the colour of the last fill before the clip
// that removes it. Exact for point sampling and linear in the clip rows. The page runs speculatively: any
// operation outside the model aborts and the page is drawn normally.
struct NestedClips {
    static constexpr int S = 4;  // samples per pixel per axis
    int W, H, R;                 // canvas, sample rows
    std::vector<i32> a, b;       // live sample interval per sample row: [a, b)
    // Dead samples inside [a, b) of a row, as sorted disjoint ranges: rows a clip has cut into several intervals
    // (a star's notches). [a, b) stays their hull, so every test that keeps or settles the hull still holds;
    // only what is painted skips the holes (commit_live).
    std::vector<std::vector<std::pair<i32, i32>>> holes;
    float col[3] = {1, 1, 1};    // colour of the last fill
    std::vector<float> sum;      // per pixel colour sum of committed samples
    bool any_clip = false;
    // Sample rows are independent through the whole clip/fill sequence: clips and colours are logged and
    // replayed in bands of whole pixel rows, in parallel. Each band runs the same per-row steps in the same
    // order as one serial pass (bit-identical). Model violations are found at replay; the run then aborts.
    struct Edge { Pt A, B; i32 dir = 1; };  // A.y < B.y; dir: +1 if the path goes from A to B, -1 if B to A
    // The set bits of a 4-bit mask, in order (padded with 0): compresses a group of four rows into a list.
    alignas(16) static constexpr i32 kLanes[16][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {1, 0, 0, 0}, {0, 1, 0, 0}, {2, 0, 0, 0}, {0, 2, 0, 0}, {1, 2, 0, 0}, {0, 1, 2, 0}, {3, 0, 0, 0}, {0, 3, 0, 0}, {1, 3, 0, 0}, {0, 1, 3, 0}, {2, 3, 0, 0}, {0, 2, 3, 0}, {1, 2, 3, 0}, {0, 1, 2, 3}};
    // Centre; inner radius ri (r2 = ri²) and outer radius ro: the polygon's boundary lies strictly between them.
    // right0: chain 0 (forwards from the lowest vertex) is the right one (c left of every edge: counterclockwise
    // with y up).
    struct Disk { double cx = 0, cy = 0, r2 = 0, ri = 0, ro = 0; bool right0 = false; };
    struct Ev {
        bool is_col;
        float c[3];
        Polys p;
        std::vector<u32> off;     // NB + 1: edge count prefix per band, filled at replay
        // A clip is logged as its path and matrix and flattened at replay, on the replay's threads (the same
        // flatten call, so the same polygon).
        Path path;
        Mat m;
        bool lazy = false;
        bool eo = false;      // W* (even-odd); W: non-zero
        bool convex = false;  // one convex subpath (see convex_poly): lets a band skip a clip it provably keeps whole
        // Convex clips are not binned: each band finds its crossings on the polygon's two y-monotone chains
        // (see Chain), from its lowest vertex cmin to its highest cmax.
        bool chain = false;
        u32 cmin = 0, cmax = 0;
        // A chained clip close to a circle: a disk inside it (see disk) decides most rows without the polygon.
        bool round = false;
        Disk dk{};
    };
    std::vector<Ev> log;
    size_t log_pts = 0;
    float col_replay[3] = {1, 1, 1};  // colour when the log starts
    int NB;
    std::vector<int> bnd;       // band k covers sample rows [bnd[k], bnd[k+1]) (whole pixel rows)
    std::vector<int> blo, bhi;  // per band: live sample rows [lo, hi)
    // Its own cache line: bands read it on every event while the interpreter keeps writing the fields around it.
    alignas(64) std::atomic<bool> bad{false};
    char bad_pad_[63] = {};
    std::vector<u16> row_band;  // band of each pixel row
    Rect bound;  // superset of the live samples (device pixels): canvas ∩ clip boxes grown by half a sample

    NestedClips(int w, int h) : W(w), H(h), R(h * S), a(size_t(R), 0), b(size_t(R), w * S), holes(size_t(R)),
                                 sum(size_t(w) * size_t(h) * 3, 0.f), bound{0, 0, double(w), double(h)} {
        static const int nb_max = getenv("PARROCHA_NC_BANDS") ? std::max(1, atoi(getenv("PARROCHA_NC_BANDS"))) : 64;
        NB = std::max(1, std::min(h, nb_max));
        bnd.resize(size_t(NB) + 1);
        for (int k = 0; k <= NB; k++) bnd[size_t(k)] = int(i64(H) * k / NB) * S;
        blo.resize(size_t(NB));
        bhi.resize(size_t(NB));
        for (int k = 0; k < NB; k++) { blo[size_t(k)] = band_r0(k); bhi[size_t(k)] = band_r0(k + 1); }
        row_band.resize(size_t(h));  // built here: bin() runs on several threads
        map_rows();
    }
    int band_r0(int k) const { return bnd[size_t(k)]; }
    void map_rows() {
        for (int y = 0; y < H; y++) row_band[size_t(y)] = 0;
        for (int k = 0; k < NB; k++)
            for (int y = band_r0(k) / S; y < band_r0(k + 1) / S; y++) row_band[size_t(y)] = u16(k);
        for (int y = band_r0(NB) / S; y < H; y++) row_band[size_t(y)] = u16(NB - 1);
    }
    // Re-split the bands over the rows still live: as the clips shrink, fixed bands would leave most threads
    // without work. Rows outside every band's [lo, hi) are dead (b <= a) and stay so; boundaries stay on whole
    // pixel rows, so bands never share a row of `sum`.
    void rebalance() {
        static const bool off = getenv("PARROCHA_NC_FIXED") != nullptr;
        if (off) return;
        int glo = R, ghi = 0;
        for (int k = 0; k < NB; k++)
            if (bhi[size_t(k)] > blo[size_t(k)]) { glo = std::min(glo, blo[size_t(k)]); ghi = std::max(ghi, bhi[size_t(k)]); }
        if (ghi <= glo) return;
        const int p0 = glo / S, p1 = (ghi + S - 1) / S, n = p1 - p0;
        const int nb = std::min(NB, n);
        for (int k = 0; k <= NB; k++) bnd[size_t(k)] = (k <= nb ? p0 + int(i64(n) * k / nb) : p1) * S;
        for (int k = 0; k < NB; k++) {
            int lo = std::max(bnd[size_t(k)], glo), hi = std::min(bnd[size_t(k) + 1], ghi);
            blo[size_t(k)] = lo < hi ? lo : 0;
            bhi[size_t(k)] = lo < hi ? hi : 0;
        }
        for (int y = 0; y < p0; y++) row_band[size_t(y)] = 0;
        for (int k = 0; k < NB; k++)
            for (int y = band_r0(k) / S; y < band_r0(k + 1) / S; y++) row_band[size_t(y)] = u16(k);
        for (int y = p1; y < H; y++) row_band[size_t(y)] = u16(std::max(0, nb - 1));
    }

    // Adds c once per sample of [x0, x1) to its pixel (x0 >= 0). Per pixel the sums stay in registers: the same
    // float additions in the same order as one memory update per sample, without the store-to-load chain.
    void commit(int r, i32 x0, i32 x1, const float c[3]) {
        if (x1 <= x0) return;
        float *row = sum.data() + size_t(r / S) * size_t(W) * 3;
        const float c0 = c[0], c1 = c[1], c2 = c[2];
        for (i32 x = x0; x < x1;) {
            const i32 px = x / S, e = std::min(x1, (px + 1) * S);
            float *p = row + size_t(px) * 3;
            float s0 = p[0], s1 = p[1], s2 = p[2];
            for (; x < e; x++) { s0 += c0; s1 += c1; s2 += c2; }
            p[0] = s0; p[1] = s1; p[2] = s2;
        }
    }
    void set_col(const float c[3]) {
        std::copy(c, c + 3, col);
        log.push_back(Ev{true, {c[0], c[1], c[2]}, {}, {}, {}, {}, false});
    }
    static constexpr double TOL = 0.01;  // flatten tolerance of nested clips
    // Logs a clip path (user space, device matrix m). The bound grows from the device control points, which
    // contain the flattened polygon.
    bool clip_path(const Path &path, const Mat &m, bool eo = false) {
        Rect bb = Rect::none();
        bool fin = true;
        for (const Pt &q : path.pts) {
            Pt d = m.apply(q);
            if (!(std::isfinite(d.x) && std::isfinite(d.y))) { fin = false; continue; }
            bb.add(d);
        }
        any_clip = true;
        n_clips++;
        const double mg = 0.5 / S;
        // Non-finite points: the bound stays (clips only remove samples; it is still a superset).
        if (fin && !path.pts.empty()) bound = bound.intersect(Rect{bb.x0 - mg, bb.y0 - mg, bb.x1 + mg, bb.y1 + mg});
        log.push_back(Ev{false, {}, {}, {}, path, m, true, eo});
        log_pts += path.pts.size() * 16;  // batch size estimate (a curve flattens to many points)
        if (log_pts > (size_t(1) << 20)) replay_async();
        return !bad;
    }
    // Returns false once the clip sequence is known to be outside the model.
    bool clip(const Polys &poly, bool eo = false) {
        any_clip = true;
        n_clips++;
        const double m = 0.5 / S;
        bound = bound.intersect(Rect{poly.bbox.x0 - m, poly.bbox.y0 - m, poly.bbox.x1 + m, poly.bbox.y1 + m});
        if (!(std::isfinite(poly.bbox.y0) && std::isfinite(poly.bbox.y1))) bound = Rect::none();
        log.push_back(Ev{false, {}, poly, {}, {}, {}, false, eo});
        log_pts += poly.pts.size();
        if (log_pts > (size_t(1) << 20)) replay_async();
        return !bad;
    }
    // One band's sample rows through one clip (the serial algorithm restricted to [lo, hi) of the band).
    // la/lb: the band's own copy of a/b (index r - base), so bands on different threads share no cache lines.
    // A simple convex polygon: one subpath, every turn the same way (or straight on), and y going up and down
    // exactly once around it. Then every sample row in its y range crosses exactly two edges, and its left
    // and right boundaries are convex and concave functions of y.
    // One pass over the points, without storing the edge vectors: the same checks on the same consecutive
    // pairs of non-zero edges (the last with the first), so the same answer. imin/imax: the lowest and highest
    // vertex (the first of each, in point order).
    static bool convex_poly(const Polys &p, u32 &imin, u32 &imax) {
        if (p.subpaths() != 1) return false;
        auto pts = p.sub(0);
        const size_t n = pts.size();
        if (n < 3) return false;
        size_t m = 0;
        Pt d0{}, dp{};
        int sg = 0, first = 0, last = 0, changes = 0;
        bool ok = true;
        auto pair = [&](const Pt &u, const Pt &v) {
            const double cr = u.x * v.y - u.y * v.x;
            if (cr == 0 && u.x * v.x + u.y * v.y < 0) ok = false;  // a reversal
            const int cs = (cr > 0) - (cr < 0);
            if (cs) {
                if (sg && cs != sg) ok = false;
                sg = cs;
            }
        };
        u32 lo = 0, hi = 0;
        for (size_t i = 0; i < n; i++) {
            const Pt a = pts[i], b = pts[i + 1 < n ? i + 1 : 0];
            if (a.y < pts[lo].y) lo = u32(i);
            if (a.y > pts[hi].y) hi = u32(i);
            const double dx = b.x - a.x, dy = b.y - a.y;
            if (!(std::isfinite(dx) && std::isfinite(dy))) return false;
            if (dx == 0 && dy == 0) continue;
            const Pt dc{dx, dy};
            if (m == 0) d0 = dc;
            else pair(dp, dc);
            const int ds = (dy > 0) - (dy < 0);
            if (ds) {
                if (!first) first = ds;
                else if (ds != last) changes++;
                last = ds;
            }
            dp = dc;
            m++;
            if (!ok) return false;
        }
        if (m < 3) return false;
        pair(dp, d0);
        if (first && last != first) changes++;
        imin = lo;
        imax = hi;
        return ok && sg != 0 && changes == 2;
    }
    // A disk strictly inside a convex_poly polygon that is close to a circle (flattened round clips): a sample
    // inside the disk is inside the polygon by far more than the rounding of the crossings, so its row keeps it
    // whatever crossing the row loop would compute. Centre c: any point (see centre). With every vertex at least rho
    // from c and every edge at most L long, every edge stays at least sqrt(rho² - L²/4) from c (the closest
    // point of a chord to c is no nearer), and c is inside when it is on the inner side of every edge (a cross
    // product far above its rounding). The boundary is also no farther from c than the farthest vertex, so the
    // annulus between the two radii holds every crossing of a row with |y - cy| below the inner one. False when
    // the disk is much smaller than the polygon (not round): the exact tests then decide alone.
    static bool disk(const Polys &p, Pt c, Disk &dk) {
        auto pts = p.sub(0);
        const size_t n = pts.size();
        const double cx = c.x, cy = c.y;
        double rho2 = HUGE_VAL, rmax2 = 0, l2 = 0;
        int sg = 0;
        for (size_t i = 0; i < n; i++) {
            const Pt a = pts[i], b = pts[i + 1 < n ? i + 1 : 0];
            const double ax = a.x - cx, ay = a.y - cy, ex = b.x - a.x, ey = b.y - a.y;
            const double d2 = ax * ax + ay * ay;
            rho2 = std::min(rho2, d2);
            rmax2 = std::max(rmax2, d2);
            if (ex == 0 && ey == 0) continue;
            l2 = std::max(l2, ex * ex + ey * ey);
            // c - a against the edge: positive on its left.
            const double cr = ey * ax - ex * ay;
            const double err = 1e-12 * (std::fabs(ey * ax) + std::fabs(ex * ay));  // far above cr's rounding
            const int s = cr > err ? 1 : cr < -err ? -1 : 0;
            if (!s || (sg && s != sg)) return false;
            sg = s;
        }
        if (!sg || !disk_of(cx, cy, rho2, rmax2, l2, dk)) return false;
        dk.right0 = sg > 0;
        return true;
    }
    // The disk from the centre, the nearest and farthest vertex (squared distances) and the longest edge.
    static bool disk_of(double cx, double cy, double rho2, double rmax2, double l2, Disk &dk) {
        const double h2 = rho2 - l2 * 0.25;
        if (!(h2 > 0)) return false;
        const double h = std::sqrt(h2);
        if (std::sqrt(rmax2) - h > 0.25) return false;  // not round
        const double rmax = std::sqrt(rmax2), mg = 1e-6 + 1e-9 * (std::fabs(cx) + std::fabs(cy) + rmax);
        const double m = h - mg;
        if (!(m > 0)) return false;
        dk = Disk{cx, cy, m * m, m, rmax + mg};
        return true;
    }
    // convex_poly and disk in one pass, four points at a time: the same answers (counts, extremes and first
    // indices do not depend on the order they are taken in). Takes polygons whose edges all have dy != 0 and
    // are finite, the last one also when it is a repeated first point (a closed path: convex_poly and disk skip
    // that zero edge); false (not done) otherwise, and the two functions decide. dk_ok: disk's result.
    static bool shape_fast(const Polys &p, Pt c, bool &convex, u32 &imin, u32 &imax, bool &dk_ok, Disk &dk) {
#ifdef __AVX2__
        if (p.subpaths() != 1) return false;
        auto ps = p.sub(0);
        const Pt *P = ps.data();
        size_t n = ps.size();
        if (n >= 4 && P[n - 1].x == P[0].x && P[n - 1].y == P[0].y) n--;
        if (n < 8 || n > (size_t(1) << 30)) return false;
        const double cx = c.x, cy = c.y;
        // Scalar state, for the first and last points.
        bool bad = false, rev = false;
        int npos = 0, nneg = 0, trans = 0, cpos = 0, cneg = 0;
        double ymin = HUGE_VAL, ymax = -HUGE_VAL, rho2 = HUGE_VAL, rmax2 = 0, l2 = 0;
        u32 lo = 0, hi = 0;
        // Point i, its edge e_i = P[i + 1] - P[i] (cyclic) and, for i > 0, the pair (e_{i-1}, e_i).
        auto one = [&](size_t i) {
            const Pt a = P[i], b = P[i + 1 < n ? i + 1 : 0];
            if (a.y < ymin) ymin = a.y, lo = u32(i);
            if (a.y > ymax) ymax = a.y, hi = u32(i);
            const double ex = b.x - a.x, ey = b.y - a.y;
            if (!(std::isfinite(ex) && std::isfinite(ey)) || ey == 0) bad = true;
            const double ax = a.x - cx, ay = a.y - cy, d2 = ax * ax + ay * ay;
            rho2 = std::min(rho2, d2);
            rmax2 = std::max(rmax2, d2);
            l2 = std::max(l2, ex * ex + ey * ey);
            const double cr = ey * ax - ex * ay, err = 1e-12 * (std::fabs(ey * ax) + std::fabs(ex * ay));
            cpos += cr > err;
            cneg += cr < -err;
            if (i > 0) {
                const Pt z = P[i - 1];
                const double ux = a.x - z.x, uy = a.y - z.y;
                const double pc = ux * ey - uy * ex;
                if (pc == 0 && ux * ex + uy * ey < 0) rev = true;
                npos += pc > 0;
                nneg += pc < 0;
                trans += (uy < 0) != (ey < 0);
            }
        };
        one(0);
        size_t i = 1;
        {
            const __m256d vcx = _mm256_set1_pd(cx), vcy = _mm256_set1_pd(cy), zero = _mm256_setzero_pd();
            const __m256d em = _mm256_set1_pd(1e-12), sgn = _mm256_set1_pd(-0.0);
            __m256d vymin = _mm256_set1_pd(HUGE_VAL), vymax = _mm256_set1_pd(-HUGE_VAL);
            __m256d vilo = zero, vihi = zero;
            __m256d vrho = _mm256_set1_pd(HUGE_VAL), vrmax = zero, vl2 = zero;
            // Per lane counts (a true comparison is -1).
            __m256i c_np = _mm256_setzero_si256(), c_nn = c_np, c_tr = c_np, c_cp = c_np, c_cn = c_np;
            __m256d vbad = zero, vrev = zero;
            // Lanes hold points [i, i + 2, i + 1, i + 3] (two unpacks of two loads, not re-ordered).
            auto ld = [](const Pt *q, __m256d &X, __m256d &Y) {
                const __m256d a = _mm256_loadu_pd(&q[0].x), b = _mm256_loadu_pd(&q[2].x);
                X = _mm256_unpacklo_pd(a, b);
                Y = _mm256_unpackhi_pd(a, b);
            };
            const __m256d lane = _mm256_setr_pd(0, 2, 1, 3);
            for (; i + 4 < n; i += 4) {
                __m256d Xm, Ym, X0, Y0, X1, Y1;
                ld(P + i - 1, Xm, Ym);
                ld(P + i, X0, Y0);
                ld(P + i + 1, X1, Y1);
                const __m256d idx = _mm256_add_pd(_mm256_set1_pd(double(i)), lane);
                const __m256d mlo = _mm256_cmp_pd(Y0, vymin, _CMP_LT_OQ), mhi = _mm256_cmp_pd(Y0, vymax, _CMP_GT_OQ);
                vymin = _mm256_blendv_pd(vymin, Y0, mlo);
                vilo = _mm256_blendv_pd(vilo, idx, mlo);
                vymax = _mm256_blendv_pd(vymax, Y0, mhi);
                vihi = _mm256_blendv_pd(vihi, idx, mhi);
                const __m256d ex = _mm256_sub_pd(X1, X0), ey = _mm256_sub_pd(Y1, Y0);
                const __m256d ux = _mm256_sub_pd(X0, Xm), uy = _mm256_sub_pd(Y0, Ym);
                // Not finite: x - x is NaN; dy == 0. Either sends the polygon to the scalar functions.
                const __m256d fin = _mm256_add_pd(_mm256_sub_pd(ex, ex), _mm256_sub_pd(ey, ey));
                vbad = _mm256_or_pd(vbad, _mm256_or_pd(_mm256_cmp_pd(fin, zero, _CMP_NEQ_UQ), _mm256_cmp_pd(ey, zero, _CMP_EQ_OQ)));
                const __m256d ax = _mm256_sub_pd(X0, vcx), ay = _mm256_sub_pd(Y0, vcy);
                const __m256d d2 = _mm256_add_pd(_mm256_mul_pd(ax, ax), _mm256_mul_pd(ay, ay));
                vrho = _mm256_min_pd(vrho, d2);
                vrmax = _mm256_max_pd(vrmax, d2);
                vl2 = _mm256_max_pd(vl2, _mm256_add_pd(_mm256_mul_pd(ex, ex), _mm256_mul_pd(ey, ey)));
                const __m256d t1 = _mm256_mul_pd(ey, ax), t2 = _mm256_mul_pd(ex, ay);
                const __m256d cr = _mm256_sub_pd(t1, t2);
                const __m256d err = _mm256_mul_pd(em, _mm256_add_pd(_mm256_andnot_pd(sgn, t1), _mm256_andnot_pd(sgn, t2)));
                const __m256d nerr = _mm256_xor_pd(err, sgn);
                c_cp = _mm256_sub_epi64(c_cp, _mm256_castpd_si256(_mm256_cmp_pd(cr, err, _CMP_GT_OQ)));
                c_cn = _mm256_sub_epi64(c_cn, _mm256_castpd_si256(_mm256_cmp_pd(cr, nerr, _CMP_LT_OQ)));
                const __m256d pc = _mm256_sub_pd(_mm256_mul_pd(ux, ey), _mm256_mul_pd(uy, ex));
                const __m256d dot = _mm256_add_pd(_mm256_mul_pd(ux, ex), _mm256_mul_pd(uy, ey));
                vrev = _mm256_or_pd(vrev, _mm256_and_pd(_mm256_cmp_pd(pc, zero, _CMP_EQ_OQ), _mm256_cmp_pd(dot, zero, _CMP_LT_OQ)));
                c_np = _mm256_sub_epi64(c_np, _mm256_castpd_si256(_mm256_cmp_pd(pc, zero, _CMP_GT_OQ)));
                c_nn = _mm256_sub_epi64(c_nn, _mm256_castpd_si256(_mm256_cmp_pd(pc, zero, _CMP_LT_OQ)));
                const __m256d tr = _mm256_xor_pd(_mm256_cmp_pd(uy, zero, _CMP_LT_OQ), _mm256_cmp_pd(ey, zero, _CMP_LT_OQ));
                c_tr = _mm256_sub_epi64(c_tr, _mm256_castpd_si256(tr));
            }
            if (_mm256_movemask_pd(vbad)) return false;
            rev = rev || _mm256_movemask_pd(vrev);
            alignas(32) double a[4], b[4];
            alignas(32) long long q[4];
            auto hsum = [&](__m256i v) {
                _mm256_store_si256(reinterpret_cast<__m256i *>(q), v);
                return int(q[0] + q[1] + q[2] + q[3]);
            };
            npos += hsum(c_np);
            nneg += hsum(c_nn);
            trans += hsum(c_tr);
            cpos += hsum(c_cp);
            cneg += hsum(c_cn);
            // First index of the extremes: the smaller value, the smaller index on ties.
            _mm256_store_pd(a, vymin);
            _mm256_store_pd(b, vilo);
            for (int l = 0; l < 4; l++)
                if (a[l] < ymin || (a[l] == ymin && u32(b[l]) < lo)) ymin = a[l], lo = u32(b[l]);
            _mm256_store_pd(a, vymax);
            _mm256_store_pd(b, vihi);
            for (int l = 0; l < 4; l++)
                if (a[l] > ymax || (a[l] == ymax && u32(b[l]) < hi)) ymax = a[l], hi = u32(b[l]);
            _mm256_store_pd(a, vrho);
            for (double v : a) rho2 = std::min(rho2, v);
            _mm256_store_pd(a, vrmax);
            for (double v : a) rmax2 = std::max(rmax2, v);
            _mm256_store_pd(a, vl2);
            for (double v : a) l2 = std::max(l2, v);
        }
        // The tail, after the vector part: one() takes strict extremes, so ties keep the earlier point.
        for (; i < n; i++) one(i);
        if (bad) return false;
        // The pair of the last edge with the first.
        {
            const Pt a = P[0], z = P[n - 1], b = P[1];
            const double ux = a.x - z.x, uy = a.y - z.y, ex = b.x - a.x, ey = b.y - a.y;
            const double pc = ux * ey - uy * ex;
            if (pc == 0 && ux * ex + uy * ey < 0) rev = true;
            npos += pc > 0;
            nneg += pc < 0;
            trans += (uy < 0) != (ey < 0);
        }
        convex = !rev && !(npos && nneg) && (npos || nneg) && trans == 2;
        imin = lo;
        imax = hi;
        dk_ok = false;
        if (cpos == int(n) || cneg == int(n)) {
            dk_ok = disk_of(cx, cy, rho2, rmax2, l2, dk);
            dk.right0 = cpos == int(n);
        }
        return true;
#else
        (void)p; (void)c; (void)convex; (void)imin; (void)imax; (void)dk_ok; (void)dk;
        return false;
#endif
    }
    // One of the two chains of a convex_poly polygon between its lowest and highest vertex: forwards or
    // backwards around it, y never falls along it (its sign changes exactly twice around the polygon, at those
    // vertices). Edge t joins at(t) and at(t + 1), the lower end first, so it is the Edge {A, B} bin() makes of
    // that segment. Its sample rows [key(A.y), key(B.y)) tile the chain's rows in order, so a row's crossing on
    // the chain comes from the single edge whose rows contain it: the crossings of the binned edge loop, found
    // by a search instead of binning every edge into every band it touches. Band k searches edges t0 .. t1:
    // the last edges starting at or below its first row and the next band's (0 if none).
    struct Chain {
        const Pt *p;
        u32 n, i0, len;
        bool fwd;
        u32 t0, t1;  // edge range of the band using it
        const Pt *ptr(u32 t) const {
            u32 i = fwd ? i0 + t : i0 + n - t;
            return p + (i >= n ? i - n : i);
        }
        Pt at(u32 t) const { return *ptr(t); }
        static int key(double y) { return int(std::ceil(y * S - 0.5)); }
        // The last edge start at or below row r (0 if none), for r in the band: edge t covers r iff
        // key(at(t)) <= r < key(at(t + 1)).
        u32 find(int r) const {
            u32 a = t0, b = t1;  // key(at(a)) <= r (or a == 0, the answer then); the answer is at most t1
            while (a < b) {
                const u32 m = a + (b - a + 1) / 2;
                if (at(m).y * S - 0.5 <= r) a = m;  // key(y) <= r: ceil(v) <= r iff v <= r
                else b = m - 1;
            }
            return a;
        }
        // find() over the whole chain (t0 = 0, t1 = len), searched from edge g outwards: doubling steps to
        // bracket the answer, then the same bisection. A good guess makes it a few neighbouring reads.
        u32 find_near(int r, u32 g) const {
            auto le = [&](u32 t) { return at(t).y * S - 0.5 <= r; };
            u32 a = 0, b = len;
            g = std::min(g, len);
            if (le(g)) {
                a = g;
                for (u32 st = 1;; st *= 2) {
                    if (st > len - a) { b = len; break; }
                    if (le(a + st)) a += st;
                    else { b = a + st - 1; break; }
                }
            } else {
                if (g == 0) return 0;
                b = g - 1;
                for (u32 st = 1;; st *= 2) {
                    if (st >= b + 1) { a = 0; break; }
                    const u32 t = b + 1 - st;
                    if (le(t)) { a = t; break; }
                    b = t - 1;
                }
            }
            while (a < b) {
                const u32 m = a + (b - a + 1) / 2;
                if (le(m)) a = m;
                else b = m - 1;
            }
            return a;
        }
        // In one walk up the chain, for bands k < nb with rows [b[k], b[k + 1]) (b non-decreasing): st[k] (and
        // st[nb]), the edge range starts find() takes, and the crossings at_row gives on each band's first and
        // last rows (x[2k], x[2k + 1]; NaN where it gives none).
        void sweep(const int *b, int nb, u32 *st, double *x) const {
            // key(y) <= r iff y S - 0.5 <= r (r an integer): the walk compares without rounding, stepping a
            // pointer to at(t + 1) around the polygon.
            u32 t = 0;
            const Pt *q = len ? ptr(1) : p, *const end = p + n;
            auto go = [&](int r) {
                const double rd = r;
                while (t < len && q->y * S - 0.5 <= rd) {
                    t++;
                    if (fwd) { if (++q == end) q = p; }
                    else q = q == p ? end - 1 : q - 1;
                }
            };
            auto cross_at = [&](int r) {
                if (t >= len) return std::numeric_limits<double>::quiet_NaN();
                const Pt A = at(t), B = at(t + 1);
                if (key(A.y) > r) return std::numeric_limits<double>::quiet_NaN();
                double yc = (r + 0.5) / S;
                double inv = (B.x - A.x) / (B.y - A.y);
                return A.x + (yc - A.y) * inv;
            };
            for (int k = 0; k <= nb; k++) {
                go(b[k]);
                st[k] = t;
                if (k == nb) break;
                x[2 * k] = x[2 * k + 1] = std::numeric_limits<double>::quiet_NaN();
                if (b[k + 1] <= b[k]) continue;
                x[2 * k] = cross_at(b[k]);
                go(b[k + 1] - 1);
                x[2 * k + 1] = cross_at(b[k + 1] - 1);
            }
        }
        // The crossing with sample row r, if the chain has one.
        bool at_row(int r, double &x) const {
            if (len == 0) return false;
            u32 t = find(r);
            const Pt A = at(t);
            if (t >= len || key(A.y) > r) return false;
            const Pt B = at(t + 1);
            if (key(B.y) <= r) return false;
            double yc = (r + 0.5) / S;
            double inv = (B.x - A.x) / (B.y - A.y);
            x = A.x + (yc - A.y) * inv;
            return true;
        }
    };
    void clip_band(double ymin, double ymax, const Edge *e0, const Edge *e1, int &lo, int &hi, const float c[3],
                   std::vector<double> &xs, std::vector<u8> &nx, std::vector<i32> &er, i32 *la, i32 *lb, int base, bool convex, i32 &amin, i32 &bmax,
                   const Chain *ch = nullptr, const double *pre = nullptr, bool whole = false, const Disk *dk = nullptr,
                   bool eo = false, std::vector<i32> *xd = nullptr) {
        auto Aof = [&](int r) -> i32 & { return la[r - base]; };
        auto Bof = [&](int r) -> i32 & { return lb[r - base]; };
        int r0 = std::max(lo, int(std::ceil(ymin * S - 0.5))), r1 = std::min(hi, int(std::floor(ymax * S - 0.5)) + 1);
        if (!(std::isfinite(ymin) && std::isfinite(ymax)) || r1 <= r0) { r0 = r1 = lo; }
        // A convex clip that keeps every live sample of the band changes nothing here. Its crossings on the
        // band's first and last live rows are computed exactly as below; on the rows between, the left boundary
        // of a convex polygon lies left of the larger of its two end values and the right one right of the
        // smaller (EPS covers the rounding of crossings on those rows). The live samples of every row lie in
        // [amin, bmax), so if both ends clear that box no row loses a sample, no row is dead or killed, and lo/hi
        // stay: the result the row loop would give.
        static const bool noskip = getenv("PARROCHA_NC_NOSKIP") != nullptr;
        static const bool xstats = getenv("PARROCHA_XSTATS") != nullptr;
        // pre: the same test's xl and xr on the band's first and last rows, computed when the clip was binned
        // (rows that contain the live ones, so a pass is as sound; it fails when the chains miss either row).
        // whole: the live rows are the band's, so the test below would compute the same values.
        if (pre && convex && !noskip && lo < hi && amin < bmax) {
            constexpr double EPS = 1e-6;
            if (pre[0] <= (amin + 0.5) / S - EPS && pre[1] >= (bmax - 0.5) / S + EPS) return;
        }
        // dk: a round chained clip's disk (see disk). The box of the live samples inside it: no row changes.
        if (dk && !noskip && lo < hi && amin < bmax) {
            const double xa = (amin + 0.5) / S - dk->cx, xb = (bmax - 0.5) / S - dk->cx;
            const double ya = (lo + 0.5) / S - dk->cy, yb = (hi - 0.5) / S - dk->cy;
            if (std::max(xa * xa, xb * xb) + std::max(ya * ya, yb * yb) < dk->r2) return;
        }
        if (convex && !noskip && !dk && !(pre && whole) && lo < hi && r0 <= lo && r1 >= hi && amin < bmax) {
            double xl = -HUGE_VAL, xr = HUGE_VAL;
            bool ok = true;
            for (int q = 0; q < 2 && ok; q++) {
                const int r = q ? hi - 1 : lo;
                const double yc = (r + 0.5) / S;
                int k = 0;
                double v[2] = {0, 0};
                if (ch) {
                    for (int s = 0; s < 2; s++)
                        if (r >= r0 && r < r1 && ch[s].at_row(r, v[k])) k++;
                }
                for (const Edge *ep = e0; ep != e1 && k <= 2; ep++) {
                    const Pt A = ep->A, B = ep->B;
                    int ra = std::max(r0, int(std::ceil(A.y * S - 0.5))), rb = std::min(r1, int(std::ceil(B.y * S - 0.5)));
                    if (r < ra || r >= rb) continue;
                    double inv = (B.x - A.x) / (B.y - A.y);
                    if (k < 2) v[k] = A.x + (yc - A.y) * inv;
                    k++;
                }
                if (k != 2) ok = false;
                else xl = std::max(xl, std::min(v[0], v[1])), xr = std::min(xr, std::max(v[0], v[1]));
            }
            constexpr double EPS = 1e-6;
            if (ok && xl <= (amin + 0.5) / S - EPS && xr >= (bmax - 0.5) / S + EPS) return;
        }
        for (int r = lo; r < r0; r++) commit_live(r, Aof(r), Bof(r), c), Bof(r) = Aof(r), holes[size_t(r)].clear();
        for (int r = std::max(r1, lo); r < hi; r++) commit_live(r, Aof(r), Bof(r), c), Bof(r) = Aof(r), holes[size_t(r)].clear();
        if (r1 <= r0) { lo = hi = 0; return; }
        int n = r1 - r0;
        // Up to KX crossings a row (more than 2 only for a clip whose rows cross it more than twice, see row_multi).
        static const bool multi_on = getenv("PARROCHA_NC_NOMULTI") == nullptr;
        constexpr int KX = 32;
        const int kx = multi_on && xd ? KX : 2;
        if (nx.size() < size_t(n)) nx.resize(size_t(n));
        if (xs.size() < size_t(n) * size_t(kx)) xs.resize(size_t(n) * size_t(kx));
        if (xd && kx > 2 && xd->size() < size_t(n) * size_t(kx)) xd->resize(size_t(n) * size_t(kx));
        if (xstats) {
            row_steps.fetch_add(u64(n), std::memory_order_relaxed);
            edge_steps.fetch_add(u64(e1 - e0), std::memory_order_relaxed);
        }
        int nlo = r1, nhi = r0;
        i32 mn = INT32_MAX, mx = INT32_MIN;
        // A row with known c0, c1 (ceil(x S - 0.5) of its crossings, clamped as in row()): commits what leaves.
        auto settle = [&](int r, i32 c0, i32 c1) {
            i32 &A = Aof(r), &B = Bof(r);
            i32 na = std::max(A, c0), nb = std::min(B, c1);
            if (nb <= na) { commit_live(r, A, B, c); A = B = 0; holes[size_t(r)].clear(); return true; }
            commit_live(r, A, na, c);
            commit_live(r, nb, B, c);
            if (!holes[size_t(r)].empty()) trim_holes(r, na, nb);
            A = na; B = nb;
            mn = std::min(mn, na);
            mx = std::max(mx, nb);
            nlo = std::min(nlo, r);
            nhi = std::max(nhi, r + 1);
            return true;
        };
        // One row: k crossings v0, v1 (k == 2, or 0: the row is outside the clip).
        auto row = [&](int r, int k, double v0, double v1) {
            i32 c0 = 0, c1 = 0;
            i32 &A = Aof(r), &B = Bof(r);
            if (k == 2) {
                double x0 = std::min(v0, v1), x1 = std::max(v0, v1);  // finite crossings: as fmin/fmax, inlined
                const double y0 = x0 * S - 0.5, y1 = x1 * S - 0.5;
                // Most rows keep their samples: ceil(y0) <= A iff y0 <= A, and ceil(y1) >= B iff y1 > B - 1
                // (A, B are integers in [0, W·S], inside the clamp), so na = A and nb = B below: nothing to
                // commit, and a live row stays live.
                if (B > A && y0 <= A && y1 > B - 1.0) {
                    mn = std::min(mn, A);
                    mx = std::max(mx, B);
                    nlo = std::min(nlo, r);
                    nhi = std::max(nhi, r + 1);
                    return true;
                }
                c0 = i32(std::clamp(std::ceil(y0), -1.0, double(W * S)));
                c1 = i32(std::clamp(std::ceil(y1), -1.0, double(W * S)));
            } else if (k) { if (getenv("PARROCHA_TRAZA")) fprintf(stderr, "nested clips: bad: row k=%d\n", k); bad = true; return false; }
            return settle(r, c0, c1);
        };
        // Both chains walked up the rows together: each row's crossings as the edge loop below finds them,
        // used at once.
        struct Walk {
            const Chain *c = nullptr;
            u32 t = 0;
            Pt A{}, B{};
            int ka = 0, kb = 0;
            double inv = 0;
            void edge() {
                A = c->at(t);
                ka = Chain::key(A.y);
                if (t < c->len) {
                    B = c->at(t + 1);
                    kb = Chain::key(B.y);
                    if (kb > ka) inv = (B.x - A.x) / (B.y - A.y);
                }
            }
            // Moves to the edge with row r (rows rising); false if the chain has none there. Then the
            // chain's crossings on rows r .. kb - 1 come from edge A B.
            bool cover(int r) {
                if (t >= c->len) return false;
                if (kb <= r) {
                    do t++;
                    while (t < c->len && Chain::key(c->at(t + 1).y) <= r);
                    edge();
                    if (t >= c->len) return false;
                }
                return ka <= r;
            }
            double x(int r) const {
                double yc = (r + 0.5) / S;
                return A.x + (yc - A.y) * inv;
            }
        };
        if (ch && dk) {
            // A round clip (see Disk), in three steps. A row whose first and last live samples are inside the
            // disk keeps them all (convex): its state stays, as row() would leave it; this test runs on every row
            // without branches (min and max commute, so the kept rows' bounds are taken here) and lists the
            // other rows. The annulus then gives their crossings' sample columns, most of them exactly; the
            // rest read the polygon. The listed rows go in order, with the commits row() would make.
            const double cx = dk->cx, cy = dk->cy, r2 = dk->r2;
            const i32 *pa = la + (r0 - base), *pb = lb + (r0 - base);
            // er: the listed rows (n + 4: whole groups of four are stored), then their annulus bounds (4 n).
            if (er.size() < size_t(5 * n + 4)) er.resize(size_t(5 * n + 4));
            i32 *el = er.data();
            int ne = 0;
            i32 kmn = INT32_MAX, kmx = INT32_MIN, klo = INT32_MAX, khi = INT32_MIN;
            int i = 0;
#ifdef __AVX2__
            {
                const __m256d vcx = _mm256_set1_pd(cx), vcy = _mm256_set1_pd(cy), vr2 = _mm256_set1_pd(r2);
                const __m256d q = _mm256_set1_pd(1.0 / S), hf = _mm256_set1_pd(0.5), four = _mm256_set1_pd(4.0);
                const __m256d inf = _mm256_set1_pd(HUGE_VAL), ninf = _mm256_set1_pd(-HUGE_VAL);
                __m256d vmn = inf, vmx = ninf;
                __m256d rr = _mm256_setr_pd(r0 + 0.5, r0 + 1.5, r0 + 2.5, r0 + 3.5);
                for (; i + 4 <= n; i += 4) {
                    const __m256d A = _mm256_cvtepi32_pd(_mm_loadu_si128(reinterpret_cast<const __m128i *>(pa + i)));
                    const __m256d B = _mm256_cvtepi32_pd(_mm_loadu_si128(reinterpret_cast<const __m128i *>(pb + i)));
                    const __m256d xa = _mm256_sub_pd(_mm256_mul_pd(_mm256_add_pd(A, hf), q), vcx);
                    const __m256d xb = _mm256_sub_pd(_mm256_mul_pd(_mm256_sub_pd(B, hf), q), vcx);
                    const __m256d dy = _mm256_sub_pd(_mm256_mul_pd(rr, q), vcy);
                    rr = _mm256_add_pd(rr, four);
                    const __m256d d = _mm256_add_pd(_mm256_max_pd(_mm256_mul_pd(xa, xa), _mm256_mul_pd(xb, xb)), _mm256_mul_pd(dy, dy));
                    const __m256d keep = _mm256_and_pd(_mm256_cmp_pd(B, A, _CMP_GT_OQ), _mm256_cmp_pd(d, vr2, _CMP_LT_OQ));
                    vmn = _mm256_min_pd(vmn, _mm256_blendv_pd(inf, A, keep));
                    vmx = _mm256_max_pd(vmx, _mm256_blendv_pd(ninf, B, keep));
                    const unsigned m = unsigned(_mm256_movemask_pd(keep));
                    if (m) {
                        klo = std::min(klo, i + __builtin_ctz(m));
                        khi = i + 31 - __builtin_clz(m);
                    }
                    // The rows not kept, in order: their offsets in the group (a table by mask), then the count.
                    const unsigned x = ~m & 15u;
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(el + ne), _mm_add_epi32(_mm_set1_epi32(i), _mm_load_si128(reinterpret_cast<const __m128i *>(kLanes[x]))));
                    ne += __builtin_popcount(x);
                }
                alignas(32) double t[4];
                _mm256_store_pd(t, vmn);
                for (double v : t) if (v < HUGE_VAL) kmn = std::min(kmn, i32(v));
                _mm256_store_pd(t, vmx);
                for (double v : t) if (v > -HUGE_VAL) kmx = std::max(kmx, i32(v));
            }
#endif
            for (; i < n; i++) {
                const i32 A = pa[i], B = pb[i];
                const double dy = (r0 + i + 0.5) / S - cy;
                const double xa = (A + 0.5) / S - cx, xb = (B - 0.5) / S - cx;
                const bool keep = (B > A) & (std::max(xa * xa, xb * xb) + dy * dy < r2);
                el[ne] = i;
                ne += !keep;
                kmn = keep ? std::min(kmn, A) : kmn;
                kmx = keep ? std::max(kmx, B) : kmx;
                klo = keep ? std::min(klo, i) : klo;
                khi = keep ? std::max(khi, i) : khi;
            }
            if (khi >= klo) {
                mn = std::min(mn, kmn);
                mx = std::max(mx, kmx);
                nlo = std::min(nlo, r0 + klo);
                nhi = std::max(nhi, r0 + khi + 1);
            }
            // The annulus (see Disk): a live row strictly between the disk's top and bottom has x0 in
            // [cx - so, cx - si] and x1 in [cx + si, cx + so]. ceil(x S - 0.5) and the clamp are monotone in x, so
            // the row's c0 lies in [l0, l1] and c1 in [q0, q1], computed here for every listed row (l0 = INT32_MIN:
            // no bounds, the row is outside the disk's rows).
            i32 *L0 = el + n + 4, *L1 = L0 + n, *Q0 = L1 + n, *Q1 = Q0 + n;
            {
                const double ri = dk->ri, ro2 = dk->ro * dk->ro, ws = double(W * S);
                auto cl = [&](double x) { return i32(std::clamp(std::ceil(x * S - 0.5), -1.0, ws)); };
                int e = 0;
#ifdef __AVX2__
                const __m256d vcx = _mm256_set1_pd(cx), vcy = _mm256_set1_pd(cy), vr2 = _mm256_set1_pd(r2), vro2 = _mm256_set1_pd(ro2);
                const __m256d vri = _mm256_set1_pd(ri), vS = _mm256_set1_pd(S), hf = _mm256_set1_pd(0.5), q = _mm256_set1_pd(1.0 / S);
                const __m256d lo = _mm256_set1_pd(-1.0), hi = _mm256_set1_pd(ws), zero = _mm256_setzero_pd(), sgn = _mm256_set1_pd(-0.0);
                auto vcd = [&](__m256d x) {  // cl() before the conversion
                    const __m256d c = _mm256_round_pd(_mm256_sub_pd(_mm256_mul_pd(x, vS), hf), _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC);
                    return _mm256_max_pd(_mm256_min_pd(c, hi), lo);
                };
                auto vcl = [&](__m256d x) { return _mm256_cvttpd_epi32(vcd(x)); };
                const __m256d none = _mm256_set1_pd(double(INT32_MIN));
                for (; e + 4 <= ne; e += 4) {
                    const __m256d rd = _mm256_cvtepi32_pd(_mm_add_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(el + e)), _mm_set1_epi32(r0)));
                    const __m256d dy = _mm256_sub_pd(_mm256_mul_pd(_mm256_add_pd(rd, hf), q), vcy);
                    const __m256d dy2 = _mm256_mul_pd(dy, dy);
                    const __m256d in = _mm256_cmp_pd(_mm256_andnot_pd(sgn, dy), vri, _CMP_LT_OQ);
                    const __m256d si = _mm256_sqrt_pd(_mm256_max_pd(_mm256_sub_pd(vr2, dy2), zero));
                    const __m256d so = _mm256_sqrt_pd(_mm256_max_pd(_mm256_sub_pd(vro2, dy2), zero));
                    const __m128i l0 = _mm256_cvttpd_epi32(_mm256_blendv_pd(none, vcd(_mm256_sub_pd(vcx, so)), in));
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(L0 + e), l0);
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(L1 + e), vcl(_mm256_sub_pd(vcx, si)));
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(Q0 + e), vcl(_mm256_add_pd(vcx, si)));
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(Q1 + e), vcl(_mm256_add_pd(vcx, so)));
                }
#endif
                for (; e < ne; e++) {
                    const double dy = (r0 + el[e] + 0.5) / S - cy;
                    if (!(std::fabs(dy) < ri)) { L0[e] = INT32_MIN; continue; }
                    const double si = std::sqrt(r2 - dy * dy), so = std::sqrt(ro2 - dy * dy);
                    L0[e] = cl(cx - so), L1[e] = cl(cx - si), Q0[e] = cl(cx + si), Q1[e] = cl(cx + so);
                }
            }
            Walk w[2];
            bool placed[2] = {false, false};
            // Puts walker s on row r's edge: a search from a guess the first time and across long gaps, else
            // cover() steps up.
            auto place = [&](int s, int r) {
                if (!placed[s] || (w[s].kb <= r && w[s].t < ch[s].len && r - w[s].kb > 32)) {
                    // Guess: a round clip's vertices go about evenly around it, from its lowest to its highest
                    // point, so the fraction of the chain below row r is its angle there over pi.
                    const double qy = std::clamp((cy - (r + 0.5) / S) / dk->ro, -1.0, 1.0);
                    const double g = std::acos(qy) * (1 / M_PI) * ch[s].len;
                    w[s].c = &ch[s];
                    w[s].t = ch[s].find_near(r, g > 0 ? u32(g) : 0);
                    w[s].edge();
                    placed[s] = true;
                }
            };
            for (int e = 0; e < ne; e++) {
                const int r = r0 + el[e];
                // Bounds that settle both crossings (equal ends, or none that can pass the live samples) settle
                // the row without the polygon. With one side settled, only the other side's chain is read: its
                // crossing, on its side of cx (which checks the pairing of chains and sides), is x0 or x1 of
                // row(). Dead rows take the exact path, as before.
                const i32 A = Aof(r), B = Bof(r);
                if (B > A && L0[e] != INT32_MIN) {
                    const i32 l0 = L0[e], l1 = L1[e], q0 = Q0[e], q1 = Q1[e];
                    const bool lk = l0 == l1 || l1 <= A, rk = q0 == q1 || q0 >= B;
                    const i32 ca = l1 <= A ? A : l0, cb = q0 >= B ? B : q0;
                    if (lk && rk) {
                        settle(r, ca, cb);
                        continue;
                    }
                    if (lk || rk) {
                        const bool right = lk;
                        const int s = right == dk->right0 ? 0 : 1;
                        place(s, r);
                        if (w[s].cover(r)) {
                            const double x = w[s].x(r);
                            if (right ? x > cx : x < cx) {
                                const i32 cc = i32(std::clamp(std::ceil(x * S - 0.5), -1.0, double(W * S)));
                                settle(r, right ? ca : cc, right ? cc : cb);
                                continue;
                            }
                        }
                    }
                }
                place(0, r);
                place(1, r);
                const bool c0 = w[0].cover(r), c1 = w[1].cover(r);
                if (!row(r, int(c0) + int(c1), c0 ? w[0].x(r) : c1 ? w[1].x(r) : 0, c0 && c1 ? w[1].x(r) : 0)) return;
            }
        } else if (ch) {
            Walk w[2];
            for (int s = 0; s < 2; s++) {
                w[s].c = &ch[s];
                w[s].t = ch[s].find(r0);
                w[s].edge();
            }
            for (int r = r0; r < r1;) {
                const bool c0 = w[0].cover(r), c1 = w[1].cover(r);
                if (!(c0 && c1)) {
                    if (!row(r, int(c0) + int(c1), c0 ? w[0].x(r) : c1 ? w[1].x(r) : 0, 0)) return;
                    r++;
                    continue;
                }
                // A run of rows on the same two edges.
                for (const int re = std::min({r1, w[0].kb, w[1].kb}); r < re; r++)
                    if (!row(r, 2, w[0].x(r), w[1].x(r))) return;
            }
        } else {
            std::fill_n(nx.begin(), n, u8(0));
            for (const Edge *ep = e0; ep != e1; ep++) {
                const Pt A = ep->A, B = ep->B;
                int ra = std::max(r0, int(std::ceil(A.y * S - 0.5))), rb = std::min(r1, int(std::ceil(B.y * S - 0.5)));
                if (ra >= rb) continue;
                double inv = (B.x - A.x) / (B.y - A.y);
                for (int r = ra; r < rb; r++) {
                    double yc = (r + 0.5) / S;
                    u8 &kk = nx[size_t(r - r0)];
                    if (kk >= kx) { if (getenv("PARROCHA_TRAZA")) fprintf(stderr, "nested clips: bad: too many crossings %d\n", int(kk)); bad = true; return; }
                    if (kx > 2) (*xd)[size_t(r - r0) * size_t(kx) + kk] = ep->dir;
                    xs[size_t(r - r0) * size_t(kx) + kk++] = A.x + (yc - A.y) * inv;
                }
            }
            for (int r = r0; r < r1; r++) {
                const u8 k = nx[size_t(r - r0)];
                double *x = &xs[size_t(r - r0) * size_t(kx)];
                if (k <= 2) {
                    if (!row(r, k, x[0], x[1])) return;
                    continue;
                }
                // More than two crossings (a star, a ring with a hole...): the clip's inside on this row, by its
                // rule, is a set of intervals; with the live interval it must leave at most one (a row keeps one
                // interval of samples), else the sequence is outside the model. With two crossings, row() as
                // before. PARROCHA_NC_NOMULTI=1: any row with more than two crossings is outside the model.
                i32 *dv = &(*xd)[size_t(r - r0) * size_t(kx)];
                for (int i = 1; i < k; i++) {
                    const double xv = x[i];
                    const i32 dvv = dv[i];
                    int j = i;
                    for (; j > 0 && xv < x[j - 1]; j--) x[j] = x[j - 1], dv[j] = dv[j - 1];
                    x[j] = xv;
                    dv[j] = dvv;
                }
                const i32 A = Aof(r), B = Bof(r);
                int wind = 0, nres = 0;
                std::pair<i32, i32> res[KX / 2 + 1];
                double xa = 0;
                for (int i = 0; i < k; i++) {
                    const bool was = eo ? (wind & 1) != 0 : wind != 0;
                    wind += eo ? 1 : dv[i];
                    const bool now = eo ? (wind & 1) != 0 : wind != 0;
                    if (!was && now) xa = x[i];
                    if (was && !now) {
                        const i32 c0 = i32(std::clamp(std::ceil(xa * S - 0.5), -1.0, double(W * S)));
                        const i32 c1 = i32(std::clamp(std::ceil(x[i] * S - 0.5), -1.0, double(W * S)));
                        const i32 ia = std::max(A, c0), ib = std::min(B, c1);
                        if (ib > ia) res[nres++] = {ia, ib};
                    }
                }
                if (nres == 0) { settle(r, A, A); continue; }
                // The hull of what is left, then the gaps between its pieces painted and kept as holes.
                settle(r, res[0].first, res[nres - 1].second);
                if (nres > 1) {
                    auto &h = holes[size_t(r)];
                    for (int i = 0; i + 1 < nres; i++) {
                        const i32 g0 = res[i].second, g1 = res[i + 1].first;
                        if (g1 <= g0) continue;
                        commit_live(r, g0, g1, c);
                        h.push_back({g0, g1});
                    }
                    std::sort(h.begin(), h.end());
                    size_t o = 0;
                    for (size_t q = 0; q < h.size(); q++) {
                        if (o && h[q].first <= h[o - 1].second) h[o - 1].second = std::max(h[o - 1].second, h[q].second);
                        else h[o++] = h[q];
                    }
                    h.resize(o);
                    if (h.size() > 64) { bad = true; return; }
                }
            }
        }
        for (int r = r0; r < std::min(nlo, r1); r++) Aof(r) = Bof(r) = 0, holes[size_t(r)].clear();
        for (int r = std::max(nhi, r0); r < r1; r++) Aof(r) = Bof(r) = 0, holes[size_t(r)].clear();
        lo = nlo; hi = std::max(nlo, nhi);
        amin = mn;
        bmax = mx;
    }
    // Bins a clip's edges by the bands their sample rows touch (edge order kept within a band).
    // Band-major replay data: each band reads its own edges and offsets sequentially, plus a small array of
    // per-event bounds and colours, instead of touching every logged event's scattered allocations.
    struct EvC { double y0, y1; float c[3]; bool is_col, convex, round, eo = false; Chain ch[2]; Disk dk; };
    static void chains_of(const Ev &ev, Chain ch[2]) {
        auto pts = ev.p.sub(0);
        const u32 n = u32(pts.size()), fl = (ev.cmax + n - ev.cmin) % n;
        ch[0] = Chain{pts.data(), n, ev.cmin, fl, true, 0, 0};
        ch[1] = Chain{pts.data(), n, ev.cmin, n - fl, false, 0, 0};
    }
    // Per band, per event (band-major, so a band reads its records in order; filled for chained clips): the
    // skip test's bounds on the band's first and last rows (clip_band's pre) and each chain's edge range in the
    // band. Computed in one walk up each chain per clip, where the points are read in order.
    struct BandEv { double xl, xr; u32 t0[2], t1[2]; };
    std::vector<BandEv> bev;
    bool has_bins_ = false;  // the replayed log has binned clips (bed, boff filled)
    std::vector<EvC> evc;
    std::vector<std::vector<Edge>> bed;   // per band: edges of every event, in log order
    std::vector<std::vector<u32>> boff;   // per band: event e's edges are bed[k][boff[k][e] .. boff[k][e+1])
    // Counts a clip's edges per band (ev.off[k + 1] - ev.off[k]); with fill, writes them into bed at cur[k].
    void bin(Ev &ev, u32 *cur = nullptr) {
        std::vector<u32> cnt(size_t(NB) + 1, 0);
        auto range = [&](const Pt &A, const Pt &B, int *ka, int *kb) {
            int ra = std::max(0, int(std::ceil(A.y * S - 0.5))), rb = std::min(R, int(std::ceil(B.y * S - 0.5)));
            if (!(std::isfinite(A.y) && std::isfinite(B.y)) || ra >= rb) return false;
            *ka = row_band[size_t(ra / S)];
            *kb = row_band[size_t((rb - 1) / S)];
            return true;
        };
        auto each = [&](auto &&f) {
            for (size_t sp = 0; sp < ev.p.subpaths(); sp++) {
                auto pts = ev.p.sub(sp);
                const size_t np = pts.size();
                for (size_t i = 0; i < np; i++) {
                    Pt A = pts[i], B = pts[i + 1 < np ? i + 1 : 0];
                    if (A.y == B.y) continue;
                    i32 dir = 1;
                    if (A.y > B.y) { std::swap(A, B); dir = -1; }
                    int ka, kb;
                    if (range(A, B, &ka, &kb)) f(A, B, ka, kb, dir);
                }
            }
        };
        if (cur) {
            each([&](const Pt &A, const Pt &B, int ka, int kb, i32 dir) { for (int k = ka; k <= kb; k++) bed[size_t(k)][cur[k]++] = Edge{A, B, dir}; });
            return;
        }
        each([&](const Pt &, const Pt &, int ka, int kb, i32) { for (int k = ka; k <= kb; k++) cnt[size_t(k) + 1]++; });
        for (int k = 0; k < NB; k++) cnt[size_t(k) + 1] += cnt[size_t(k)];
        ev.off = cnt;
    }
    u64 cyc_bin = 0, cyc_bands = 0, n_replay = 0, n_clips = 0;
    std::atomic<u64> row_steps{0}, edge_steps{0}, cpu_ns{0};
    ~NestedClips() {
        wait_async();
        if (getenv("PARROCHA_TRAZA"))
            fprintf(stderr, "nested clips: %llu clips, %llu replays, bin %.0fM cyc, bands %.0fM cyc (wall, main thread); %.1fM row steps, %.1fM band edges, bands CPU %.3fs\n",
                    (unsigned long long)n_clips, (unsigned long long)n_replay, cyc_bin / 1e6, cyc_bands / 1e6, row_steps.load() / 1e6, edge_steps.load() / 1e6, cpu_ns.load() / 1e9);
    }
    // Replays: a full log is handed to a background thread (one at a time, in order) while the interpreter keeps
    // logging; replay() waits for it and then replays the rest here. Results do not depend on the timing.
    std::thread rp_;
    std::atomic<bool> rp_done_{true};
    std::vector<Ev> pend_;
    size_t pend_prepped_ = 0;
    float col_pend_[3] = {1, 1, 1};
    void wait_async() { if (rp_.joinable()) rp_.join(); }
    // flatten(path, m, TOL, out) for a clip: the same points and bounds, with the bounds kept in registers
    // rather than updated in `out` after every point, and a cubic's points computed four at a time (paths big
    // enough for the parallel flatten take flatten itself).
    static void flatten_clip(const Path &path, const Mat &m, Polys &out) {
        out.clear();
        if (path.verbs.size() >= (size_t(1) << 18)) { flatten(path, m, TOL, out); return; }
        out.pts.reserve(flatten_count(path, m, TOL));
        static const bool nosimd = getenv("PARROCHA_NC_NOSIMD") != nullptr;
        Rect bb = Rect::none();
        std::vector<Pt> &pts = out.pts;
        std::vector<u32> &st = out.starts;
        if (nosimd) {
            flatten_visit(
                path, m, TOL,
                [&](Pt q) { st.push_back(u32(pts.size())); pts.push_back(q); bb.add(q); },
                [&](Pt q) { if (st.empty()) st.push_back(0); pts.push_back(q); bb.add(q); },
                [] {});
            out.bbox = bb;
            return;
        }
        // flatten_visit_range's walk, with a cubic's points four at a time: the same operations in the same
        // order on each lane (no contraction), so the same points; the bounds as Rect::add takes them (a
        // comparison picks the new value, so a NaN is ignored), which does not depend on their order.
        size_t k = 0;
        Pt last{}, sub0{};
        bool any = false;
        for (Verb v : path.verbs) {
            switch (v) {
            case Verb::Move:
                last = m.apply(path.pts[k++]);
                sub0 = last;
                any = true;
                st.push_back(u32(pts.size()));
                pts.push_back(last);
                bb.add(last);
                break;
            case Verb::Line:
                last = m.apply(path.pts[k++]);
                if (!any) { sub0 = last; any = true; }
                if (st.empty()) st.push_back(0);
                pts.push_back(last);
                bb.add(last);
                break;
            case Verb::Cubic: {
                Pt a = last, b = m.apply(path.pts[k]), c = m.apply(path.pts[k + 1]), d = m.apply(path.pts[k + 2]);
                k += 3;
                double ddx = fmax_i(std::fabs(a.x - 2 * b.x + c.x), std::fabs(b.x - 2 * c.x + d.x));
                double ddy = fmax_i(std::fabs(a.y - 2 * b.y + c.y), std::fabs(b.y - 2 * c.y + d.y));
                double dd = std::hypot(ddx, ddy);
                // Clamped as a double: a huge curve would overflow the conversion.
                const double nd = std::ceil(std::sqrt(0.75 * dd / TOL));
                const int n = std::isfinite(dd) && std::isfinite(nd) ? int(std::clamp(nd, 1.0, 512.0)) : 1;
                if (st.empty()) st.push_back(0);
                const size_t o = pts.size();
                pts.resize(o + size_t(n));
                Pt *w = pts.data() + o;
                auto one = [&](int i) {
                    double t = double(i) / n, u = 1 - t;
                    double w0 = u * u * u, w1 = 3 * u * u * t, w2 = 3 * u * t * t, w3 = t * t * t;
                    Pt q{w0 * a.x + w1 * b.x + w2 * c.x + w3 * d.x, w0 * a.y + w1 * b.y + w2 * c.y + w3 * d.y};
                    w[i - 1] = q;
                    bb.add(q);
                };
                int i = 1;
#ifdef __AVX2__
                if (n >= 4) {
                    const __m256d vn = _mm256_set1_pd(double(n)), one1 = _mm256_set1_pd(1.0), three = _mm256_set1_pd(3.0), four = _mm256_set1_pd(4.0);
                    const __m256d ax = _mm256_set1_pd(a.x), ay = _mm256_set1_pd(a.y), bx = _mm256_set1_pd(b.x), by = _mm256_set1_pd(b.y);
                    const __m256d cx = _mm256_set1_pd(c.x), cy = _mm256_set1_pd(c.y), dx = _mm256_set1_pd(d.x), dy = _mm256_set1_pd(d.y);
                    __m256d x0 = _mm256_set1_pd(bb.x0), y0 = _mm256_set1_pd(bb.y0), x1 = _mm256_set1_pd(bb.x1), y1 = _mm256_set1_pd(bb.y1);
                    __m256d I = _mm256_setr_pd(1, 2, 3, 4);
                    for (; i + 3 <= n; i += 4) {
                        const __m256d t = _mm256_div_pd(I, vn), u = _mm256_sub_pd(one1, t);
                        I = _mm256_add_pd(I, four);
                        const __m256d u3 = _mm256_mul_pd(three, u);
                        const __m256d w0 = _mm256_mul_pd(_mm256_mul_pd(u, u), u), w1 = _mm256_mul_pd(_mm256_mul_pd(u3, u), t);
                        const __m256d w2 = _mm256_mul_pd(_mm256_mul_pd(u3, t), t), w3 = _mm256_mul_pd(_mm256_mul_pd(t, t), t);
                        const __m256d X = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(w0, ax), _mm256_mul_pd(w1, bx)), _mm256_mul_pd(w2, cx)), _mm256_mul_pd(w3, dx));
                        const __m256d Y = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(w0, ay), _mm256_mul_pd(w1, by)), _mm256_mul_pd(w2, cy)), _mm256_mul_pd(w3, dy));
                        x0 = _mm256_min_pd(X, x0);  // X < x0 ? X : x0, as Rect::add
                        y0 = _mm256_min_pd(Y, y0);
                        x1 = _mm256_max_pd(X, x1);
                        y1 = _mm256_max_pd(Y, y1);
                        const __m256d lo = _mm256_unpacklo_pd(X, Y), hi = _mm256_unpackhi_pd(X, Y);
                        _mm256_storeu_pd(&w[i - 1].x, _mm256_permute2f128_pd(lo, hi, 0x20));
                        _mm256_storeu_pd(&w[i + 1].x, _mm256_permute2f128_pd(lo, hi, 0x31));
                    }
                    alignas(32) double v[4];
                    _mm256_store_pd(v, x0);
                    for (double e : v) bb.x0 = e < bb.x0 ? e : bb.x0;
                    _mm256_store_pd(v, y0);
                    for (double e : v) bb.y0 = e < bb.y0 ? e : bb.y0;
                    _mm256_store_pd(v, x1);
                    for (double e : v) bb.x1 = e > bb.x1 ? e : bb.x1;
                    _mm256_store_pd(v, y1);
                    for (double e : v) bb.y1 = e > bb.y1 ? e : bb.y1;
                }
#endif
                for (; i <= n; i++) one(i);
                if (!any) { sub0 = w[0]; any = true; }
                last = d;
                break;
            }
            case Verb::Close:
                if (any) last = sub0;
                break;
            }
        }
        out.bbox = bb;
    }
    // The disk's centre: the mean of the path's on-curve points (a repeated first point at the end left out),
    // which for a circle drawn as even arcs is its centre (the flattened polygon's box is off by up to its
    // flattening, which widens the annulus). The box's centre without a path.
    static Pt centre(const Ev &ev) {
        const Rect &b = ev.p.bbox;
        const Pt bc{(b.x0 + b.x1) * 0.5, (b.y0 + b.y1) * 0.5};
        const Path &pa = ev.path;
        if (pa.verbs.empty() || pa.verbs.size() > 64) return bc;
        double sx = 0, sy = 0;
        int cnt = 0;
        size_t k = 0;
        Pt first{}, last{};
        for (Verb v : pa.verbs) {
            if (v == Verb::Close) continue;
            if (v == Verb::Move && cnt) return bc;  // one subpath only
            k += v == Verb::Cubic ? 3 : 1;
            last = pa.pts[k - 1];
            if (!cnt) first = last;
            sx += last.x, sy += last.y, cnt++;
        }
        if (cnt > 1 && last.x == first.x && last.y == first.y) sx -= last.x, sy -= last.y, cnt--;
        if (cnt < 3) return bc;
        const Pt c = ev.m.apply(Pt{sx / cnt, sy / cnt});
        return std::isfinite(c.x) && std::isfinite(c.y) ? c : bc;
    }
    // A clip's own preparation (flattened, its shape classified), which needs no band state.
    static void prep(Ev &ev) {
        static const bool chains = getenv("PARROCHA_NOCHAINS") == nullptr;
        if (ev.lazy) {
            flatten_clip(ev.path, ev.m, ev.p);
            ev.lazy = false;
        }
        static const bool nodisk = getenv("PARROCHA_NC_NODISK") != nullptr;
        static const bool nosimd = getenv("PARROCHA_NC_NOSIMD") != nullptr;
        bool dk_ok = false;
        const Pt c = centre(ev);
        if (nosimd || !shape_fast(ev.p, c, ev.convex, ev.cmin, ev.cmax, dk_ok, ev.dk)) {
            ev.convex = convex_poly(ev.p, ev.cmin, ev.cmax);
            dk_ok = ev.convex && chains && !nodisk && disk(ev.p, c, ev.dk);
        }
        ev.chain = ev.convex && chains;
        ev.round = ev.chain && !nodisk && dk_ok;
    }
    // While the previous replay runs, the interpreter (otherwise waiting for it) prepares clips of the log from
    // the front; the replay prepares the rest. Returns how many events are done.
    size_t prep_while_busy(std::vector<Ev> &lg) {
        static const bool off = getenv("PARROCHA_NC_NOHELP") != nullptr;
        size_t n = 0;
        if (off) return 0;
        for (; n < lg.size() && rp_.joinable() && !rp_done_.load(std::memory_order_acquire); n++)
            if (!lg[n].is_col) prep(lg[n]);
        return n;
    }
    void replay_async() {
        static const bool sync = getenv("PARROCHA_NC_SYNC") != nullptr;
        if (sync) { replay(); return; }
        const size_t np = prep_while_busy(log);
        wait_async();
        pend_.swap(log);
        pend_prepped_ = np;
        log.clear();
        log_pts = 0;
        std::copy(col_replay, col_replay + 3, col_pend_);
        std::copy(col, col + 3, col_replay);
        rp_done_.store(false, std::memory_order_relaxed);
        rp_ = std::thread([this] {
            tune_thread();
            replay_log(pend_, col_pend_, pend_prepped_);
            rp_done_.store(true, std::memory_order_release);
        });
    }
    void replay() {
        const size_t np = prep_while_busy(log);
        wait_async();
        replay_log(log, col_replay, np);
        log.clear();
        log_pts = 0;
        std::copy(col, col + 3, col_replay);
    }
    // Events before `prepped` have had prep().
    void replay_log(std::vector<Ev> &log, const float col_start[3], size_t prepped = 0) {
        if (log.empty()) return;
        n_replay++;
        u64 t0 = cycles();
        rebalance();
        const size_t L = log.size();
        {
            const int nt = std::max(1, int(cpu_count()));
            std::atomic<size_t> ne{0};
            // Clips prepared, their compact records filled and binned clips' edges counted per band, in one
            // pass. Only pages with binned clips (not convex) or chained ones that are not round need the passes
            // after it.
            std::atomic<bool> bin_any{false}, sweep_any{false};
            evc.resize(L);
            Pool::get().parallel_for(nt, [&](int) {
                bool nb = false, ns = false;
                for (size_t e; (e = ne.fetch_add(64)) < L;)
                    for (size_t j = e; j < std::min(L, e + 64); j++) {
                        Ev &ev = log[j];
                        if (!ev.is_col && j >= prepped) prep(ev);
                        EvC &E = evc[j];
                        E.is_col = ev.is_col;
                        E.convex = ev.convex;
                        E.eo = ev.eo;
                        std::copy(ev.c, ev.c + 3, E.c);
                        E.y0 = ev.p.bbox.y0;
                        E.y1 = ev.p.bbox.y1;
                        E.ch[0].p = E.ch[1].p = nullptr;
                        E.round = ev.round;
                        E.dk = ev.dk;
                        if (ev.is_col) continue;
                        if (ev.chain) {
                            chains_of(ev, E.ch);
                            // Round clips need no sweep: the disk does the skip test, and the rows it cannot
                            // decide search the chains themselves.
                            ns |= !ev.round;
                        } else {
                            bin(ev);
                            nb = true;
                        }
                    }
                if (nb) bin_any.store(true, std::memory_order_relaxed);
                if (ns) sweep_any.store(true, std::memory_order_relaxed);
            });
            has_bins_ = bin_any.load();
            const bool sweeps = sweep_any.load();
            bed.resize(size_t(NB));
            boff.resize(size_t(NB));
            std::atomic<int> nk{0};
            if (has_bins_)
                Pool::get().parallel_for(nt, [&](int) {  // per band offsets
                    for (int k; (k = nk.fetch_add(1)) < NB;) {
                        std::vector<u32> &o = boff[size_t(k)];
                        o.resize(L + 1);
                        u32 run = 0;
                        for (size_t j = 0; j < L; j++) {
                            o[j] = run;
                            if (!log[j].is_col && !log[j].chain) run += log[j].off[size_t(k) + 1] - log[j].off[size_t(k)];
                        }
                        o[L] = run;
                        bed[size_t(k)].resize(run);
                    }
                });
            if (sweeps) bev.resize(size_t(NB) * L);
            ne = 0;
            if (has_bins_ || sweeps)
                Pool::get().parallel_for(nt, [&](int) {  // edges into the band arrays; sweeps
                    std::vector<u32> cur(static_cast<size_t>(NB), 0u);
                    std::vector<u32> st(2 * (size_t(NB) + 1));
                    std::vector<double> sx(4 * (size_t(NB) + 1));
                    for (size_t e; (e = ne.fetch_add(64)) < L;)
                        for (size_t j = e; j < std::min(L, e + 64); j++) {
                            Ev &ev = log[j];
                            EvC &E = evc[j];
                            if (ev.is_col || ev.round) continue;
                            if (ev.chain) {
                                const size_t N1 = size_t(NB) + 1;
                                for (int s = 0; s < 2; s++) E.ch[s].sweep(bnd.data(), NB, st.data() + size_t(s) * N1, sx.data() + size_t(s) * 2 * N1);
                                for (int k = 0; k < NB; k++) {
                                    BandEv &q = bev[size_t(k) * L + j];
                                    for (int s = 0; s < 2; s++) {
                                        q.t0[s] = st[size_t(s) * N1 + size_t(k)];
                                        q.t1[s] = st[size_t(s) * N1 + size_t(k) + 1];
                                    }
                                    // The skip test's bounds on the band's first and last rows (see clip_band).
                                    const double *v0 = sx.data() + 2 * size_t(k), *v1 = sx.data() + 2 * N1 + 2 * size_t(k);
                                    if (std::isnan(v0[0]) || std::isnan(v0[1]) || std::isnan(v1[0]) || std::isnan(v1[1])) {
                                        q.xl = HUGE_VAL;
                                        q.xr = -HUGE_VAL;
                                        continue;
                                    }
                                    q.xl = std::max(std::min(v0[0], v1[0]), std::min(v0[1], v1[1]));
                                    q.xr = std::min(std::max(v0[0], v1[0]), std::max(v0[1], v1[1]));
                                }
                                continue;
                            }
                            for (int k = 0; k < NB; k++) cur[size_t(k)] = boff[size_t(k)][j];
                            bin(ev, cur.data());
                        }
                });
        }
        u64 t1 = cycles();
        cyc_bin += t1 - t0;
        auto band = [&](int k) {
            float c[3] = {col_start[0], col_start[1], col_start[2]};
            std::vector<double> xs;
            std::vector<i32> er, xd;
            std::vector<u8> nx;
            // Band-local bounds (written back at the end): blo/bhi of neighbouring bands share cache lines, and
            // every event updates them.
            int lo = blo[size_t(k)], hi = bhi[size_t(k)];
            const int base = band_r0(k), cnt = band_r0(k + 1) - base;
            std::vector<i32> la(a.begin() + base, a.begin() + base + cnt), lb(b.begin() + base, b.begin() + base + cnt);
            const Edge *ed = has_bins_ ? bed[size_t(k)].data() : nullptr;
            i32 amin = INT32_MAX, bmax = INT32_MIN;  // box of the band's live samples (see clip_band)
            for (int r = lo; r < hi; r++)
                if (lb[size_t(r - base)] > la[size_t(r - base)]) amin = std::min(amin, la[size_t(r - base)]), bmax = std::max(bmax, lb[size_t(r - base)]);
            const u32 *of = has_bins_ ? boff[size_t(k)].data() : nullptr;
            for (size_t j = 0; j < L; j++) {
                if (lo >= hi || bad.load(std::memory_order_relaxed)) break;  // a dead band stays dead (clips only remove samples)
                const EvC &e = evc[j];
                if (e.is_col) { std::copy(e.c, e.c + 3, c); continue; }
                const Chain *ch = nullptr;
                Chain lc[2];
                const BandEv *q = nullptr;
                if (e.ch[0].p && e.round) {
                    for (int s = 0; s < 2; s++) lc[s] = e.ch[s], lc[s].t0 = 0, lc[s].t1 = lc[s].len;
                    ch = lc;
                } else if (e.ch[0].p) {
                    q = &bev[size_t(k) * L + j];
                    for (int s = 0; s < 2; s++) lc[s] = e.ch[s], lc[s].t0 = q->t0[s], lc[s].t1 = q->t1[s];
                    ch = lc;
                }
                // The clip a few events on: its points where this band's searches start are far apart in memory
                // from one clip to the next.
                if (j + 8 < L && evc[j + 8].ch[0].p && !evc[j + 8].round) {
                    const BandEv &qn = bev[size_t(k) * L + j + 8];
                    for (int s = 0; s < 2; s++) __builtin_prefetch(evc[j + 8].ch[s].ptr(qn.t0[s]));
                }
                clip_band(e.y0, e.y1, of ? ed + of[j] : nullptr, of ? ed + of[j + 1] : nullptr, lo, hi, c, xs, nx, er, la.data(), lb.data(), base, e.convex, amin, bmax, ch,
                          q ? &q->xl : nullptr, lo == base && hi == base + cnt, e.round ? &e.dk : nullptr, e.eo, &xd);
            }
            blo[size_t(k)] = lo;
            bhi[size_t(k)] = hi;
            std::copy(la.begin(), la.end(), a.begin() + base);
            std::copy(lb.begin(), lb.end(), b.begin() + base);
        };
        std::atomic<int> next{0};
        int nt = std::max(1, std::min(NB, int(cpu_count())));
        Pool::get().parallel_for(nt, [&](int) {
            timespec t0;
            clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t0);
            for (int k; (k = next.fetch_add(1)) < NB;) band(k);
            timespec t1;
            clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t1);
            cpu_ns.fetch_add(u64((t1.tv_sec - t0.tv_sec) * 1000000000ll + (t1.tv_nsec - t0.tv_nsec)), std::memory_order_relaxed);
        });
        cyc_bands += cycles() - t1;
    }
    // Superset of the live samples' bounds, without replaying (for the cover test of fills).
    Rect live_bound() const { return bound; }
    // Exact live sample bounds in device pixels.
    Rect live() {
        replay();
        Rect r = Rect::none();
        for (int k = 0; k < NB; k++)
            for (int y = blo[size_t(k)]; y < bhi[size_t(k)]; y++)
                if (b[size_t(y)] > a[size_t(y)]) {
                    r.add({double(a[size_t(y)]) / S, double(y) / S});
                    r.add({double(b[size_t(y)]) / S, double(y + 1) / S});
                }
        bound = r.empty() ? Rect::none() : r;  // live samples only shrink
        return r;
    }
    // commit() of the live samples of [x0, x1) of row r: the holes are skipped.
    void commit_live(int r, i32 x0, i32 x1, const float c[3]) {
        const auto &h = holes[size_t(r)];
        if (h.empty()) { commit(r, x0, x1, c); return; }
        i32 x = x0;
        for (const auto &[h0, h1] : h) {
            if (h1 <= x) continue;
            if (h0 >= x1) break;
            commit(r, x, std::min(h0, x1), c);
            x = std::max(x, h1);
            if (x >= x1) return;
        }
        commit(r, x, x1, c);
    }
    // Keeps the holes of row r inside [na, nb), clipped.
    void trim_holes(int r, i32 na, i32 nb) {
        auto &h = holes[size_t(r)];
        size_t o = 0;
        for (const auto &[h0, h1] : h) {
            const i32 c0 = std::max(h0, na), c1 = std::min(h1, nb);
            if (c1 > c0) h[o++] = {c0, c1};
        }
        h.resize(o);
    }
    bool finish(Canvas &cv) {
        replay();
        if (bad) return false;
        for (int k = 0; k < NB; k++)
            for (int r = blo[size_t(k)]; r < bhi[size_t(k)]; r++) commit_live(r, a[size_t(r)], b[size_t(r)], col);
        std::vector<u8> valid(size_t(W) * size_t(H), 1);
        for (float &v : sum) v /= float(S * S);
        cv.paint_image(0, 0, W, H, sum.data(), valid.data(), nullptr);
        return true;
    }
};

struct Tile {
    Mat to_tile;     // pattern space → tile raster pixels
    Mat dev_to_pat;  // device → pattern space
    double xstep = 0, ystep = 0, bx0 = 0, by0 = 0, res = 0;
    int w = 0, h = 0;
    std::vector<float> rgba;  // premultiplied
};

struct PatternCtx {
    std::unordered_map<u64, std::array<float, 4>> avg;  // pattern stream → average premultiplied colour
    std::unordered_map<u64, std::shared_ptr<Tile>> tiles;
    std::unordered_map<u64, std::array<float, 4>> form_avg;  // form stream → average premultiplied colour
    struct FormTex { int S; std::vector<float, Canvas::NoInit<float>> rgba; };       // premultiplied, S×S, row 0 at the BBox top
    std::unordered_map<u64, std::shared_ptr<FormTex>> form_tex;
    std::unordered_set<u64> active;  // patterns being rendered (cycle guard)
    double tex_scale = 1;            // texels per device pixel of the group texture being built (1 on the page)
    int dev_tex = 0;                 // page-level groups textured in the device frame (at most 8 a page)
    int group_tex = 0;               // transparency group textures being built (nesting)
    // Rectangle-set conversions (samp_compile) by the exact bytes of the path (points, subpath starts, rule):
    // the same stroked shape recurs across pattern cells. Empty optional: not a rectangle set.
    std::unordered_map<std::string, std::optional<std::vector<Rect>>> rectsets;
    // Rasterised mesh shadings (colour per pixel and which pixels it sets), keyed by the stream's bytes in the
    // file, the device matrix and the raster size: a mesh drawn again (say, as its own soft mask) is not decoded
    // twice. At most two kept.
    struct MeshImg {
        u64 off, len;
        int type, W, H;
        double m[6];
        std::shared_ptr<std::vector<float, Canvas::NoInit<float>>> img;
        std::shared_ptr<std::vector<u8>> valid;
    };
    std::vector<MeshImg> meshes;
    u64 pixels = 0;                  // tile pixels rendered (budget)
    int depth = 0;
    // Point-sampled coloured tiling patterns (see Interp::samp_compile): a cell recorded as opaque fills in
    // pattern space, each a solid colour or another such pattern.
    struct SampOp {
        Polys p;
        bool eo = false, rect = false;
        float col[3] = {0, 0, 0};
        int child = -1;
        std::vector<Rect> sub_bb;  // per subpath: a point outside one gets no winding from it
        bool rectset = false;      // the op's area is exactly the union of `rects` (half-open)
        std::vector<Rect> rects;
        Rect hole{0, 0, 0, 0};     // rectset: a box (half-open) that meets none of `rects`; empty if none
        // Convex subpaths whose boxes do not overlap (so the op is their disjoint union, either rule): each one's
        // inside as half-planes a x + b y >= c, hp[hp_off[k] .. hp_off[k + 1]), and its box (the box filter cuts
        // pixels by them).
        std::vector<std::array<double, 3>> hp;
        std::vector<u32> hp_off;
        std::vector<Rect> hp_box;
    };
    // What the sampler reads of a SampOp, packed (the ops of a node are contiguous, in the same order).
    struct SampHot {
        Rect b;                // o.p.bbox
        Rect hole;             // rectset: its hole
        const Rect *rects;     // rectset: its rectangles
        const SampOp *op;      // the rest, for the polygons
        float col[4];          // the constant colour, alpha 1
        int child;
        u32 nrects;
        enum : u32 { RectOp, RectSet, Poly } kind;
        Rect ub{0, 0, 0, 0};   // the union box of its rectangles (RectOp: b)
        u32 nhp = 0;  // Poly: its convex subpaths (SampOp::hp), 0 when it is not made of them
    };
    // A cell's exact integrals on an R×R grid, as prefix sums phi[(j·(R+1) + i)·4 + c] over [0, i) × [0, j) grid
    // cells (premultiplied RGBA × area in the node's units); `ok` false when the cell has ops the box filter
    // leaves to the samples.
    struct SampSat {
        static constexpr int R = 32;
        bool ok = false;
        std::vector<double> phi;
    };
    // A finer table (Interp::fine_prepare) for cells a few pixels across: the cell cut into r×r grid cells, each
    // the exact mean of the content over it, as prefix sums along each row: fx[(j·(r+1) + i)·4 + c] is the
    // integral over [0, i) grid cells of row j, per unit of height (premultiplied RGBA, in the node's units).
    struct SampFine {
        int r = 0;
        double pix = 0;     // the device pixel (node units) it was built for
        bool ok = false;
        std::vector<float> fx;
        // The table convolved with one pixel footprint (the device pixel's image in the node's space, sides e1
        // and e2), on its own r×r grid: g[(j·r + i)·4 + c] is the mean over the footprint centred on grid point
        // (i, j).
        struct Conv {
            double e1x, e1y, e2x, e2y, area;
            int r;
            std::vector<float> g;
        };
        std::vector<Conv> convs;
    };
    struct SampNode {
        double bx0 = 0, by0 = 0, xs = 1, ys = 1;
        double ixs = 1, iys = 1;  // 1/xs, 1/ys (see cell_floor)
        Mat inv;              // parent pattern space → this pattern's space (inverse of its /Matrix)
        double inv_ex = 1;    // a length in the parent's units, in this pattern's units
        std::vector<SampOp> ops;
        std::vector<SampHot> hot;  // points into `ops`, which does not change once the node is compiled
        std::array<float, 4> avg{0, 0, 0, 0};  // premultiplied mean of one cell
        int state = 0;        // 0 mean not computed, 1 computing, 2 done
        // Summed-area table of one cell for the box filter (Interp::samp_sat), built on first use.
        template <class T> struct Slot {
            std::atomic<const T *> p{nullptr};
            Slot() = default;
            Slot(Slot &&o) noexcept : p(o.p.load()) {}
            Slot &operator=(Slot &&o) noexcept { p = o.p.load(); return *this; }
        };
        Slot<SampSat> sat;
        Slot<SampFine> fine;  // and its fine table (Interp::fine_prepare), if any
    };
    std::unordered_map<u64, int> samp_idx;  // pattern stream → node (-1: outside the model)
    std::unordered_map<u64, std::vector<u8>> samp_data;  // pattern stream → its data, decoded ahead (samp_prefetch)
    std::vector<SampNode> samp;
    std::mutex sat_mu;
    std::mutex fine_mu;
    std::vector<std::unique_ptr<SampFine>> fines;
    std::vector<std::unique_ptr<SampSat>> sats;
};

// Winding test of one point against flattened subpaths (each implicitly closed). `sub_bb`, when given, holds
// each subpath's bounding box: subpaths whose box misses the point are skipped (they add no winding).
// Level of detail of the pattern sampler (see Interp::samp_lod), read once at start-up.
static const double g_samp_lod = getenv("PARROCHA_SAMPLOD") ? atof(getenv("PARROCHA_SAMPLOD")) : 1.0 / 0.6;

static bool poly_inside(const Polys &p, double x, double y, bool eo, const std::vector<Rect> *sub_bb = nullptr) {
    int wn = 0;
    for (size_t s = 0; s < p.starts.size(); s++) {
        if (sub_bb) {
            const Rect &r = (*sub_bb)[s];
            if (x < r.x0 || x > r.x1 || y < r.y0 || y > r.y1) continue;
        }
        size_t a = p.starts[s], b = s + 1 < p.starts.size() ? p.starts[s + 1] : p.pts.size();
        for (size_t i = a; i < b; i++) {
            const Pt p0 = p.pts[i], p1 = p.pts[i + 1 < b ? i + 1 : a];
            double cr = (p1.x - p0.x) * (y - p0.y) - (x - p0.x) * (p1.y - p0.y);
            if (p0.y <= y) {
                if (p1.y > y && cr > 0) wn++;
            } else if (p1.y <= y && cr < 0) wn--;
        }
    }
    return eo ? (wn & 1) != 0 : wn != 0;
}

class Interp {
public:
    ~Interp() {
        dump_prof();
        if (trace_glyphs_ && ft_n_) fprintf(stderr, "flush_text: %llu rasterisations, %llu points, %.0fM cycles\n", (unsigned long long)ft_n_, (unsigned long long)ft_pts_, double(ft_cyc_) / 1e6);
    }
    Interp(Document &d, Canvas &cv, PatternCtx *pc = nullptr, Mat pat_base = {})
        : doc_(d), st_(d.store()), cv_(cv), pc_(pc ? pc : &own_pc_), pat_base_(pat_base) {}

    // Runs a pattern cell's content (`ctm` maps pattern space to this canvas).
    Result<bool> run_tile(Bytes content, const Obj &res, const Mat &ctm, double bbox[4],
                          std::shared_ptr<SpanMask> clip0 = nullptr, const GState *base = nullptr) {
        GState g = base ? *base : GState{};
        g.ctm = ctm;
        g.clip = std::move(clip0);
        g.psm.reset();
        g.smask_on = false;
        g.clip_unmasked.reset();
        g.clip_masked.reset();
        gs_.push_back(g);
        path_.clear();
        path_.move({bbox[0], bbox[1]});
        path_.line({bbox[2], bbox[1]});
        path_.line({bbox[2], bbox[3]});
        path_.line({bbox[0], bbox[3]});
        path_.close();
        pending_clip_ = 0;
        end_path();
        auto r = run(content, res, 1);
        flush_text();
        return r;
    }


    // Pages with a large plain-Flate content stream: all parts are laid out in one anonymous mapping (huge
    // pages, untouched pages cost nothing), big parts inflated in parallel straight to their place.
    struct MapFree {
        size_t n = 0;
        void operator()(u8 *p) const { if (p) munmap(p, n); }
    };
    std::unique_ptr<u8, MapFree> big_{nullptr, MapFree{}};
    bool big_raw(const Obj &s, Bytes *raw, u64 min_len = u64(16) << 20) {
        if (doc_.encrypted()) return false;
        auto sp = doc_.filter_specs(s);
        if (!sp || sp->size() != 1 || (*sp)[0].name != st_.intern("FlateDecode") || (*sp)[0].predictor > 1) return false;
        const StreamInfo &si = st_.stream(s);
        Bytes f = doc_.file();
        if (si.offset >= f.n || si.length < min_len) return false;
        *raw = f.sub(size_t(si.offset), size_t(std::min<u64>(si.length, f.n - si.offset)));
        return true;
    }
    // A large plain-Flate stream decoded by the parallel inflater into its own mapping (no zero fill, no copy).
    struct BigBuf {
        std::unique_ptr<u8, MapFree> mem{nullptr, MapFree{}};
        Bytes b;
    };
    // after(B, pos, n): optional, called on the delivering thread once bytes [pos, pos + n) are in place in B.
    std::optional<BigBuf> big_stream(const Obj &so, u64 min_len,
                                     const std::function<void(const u8 *, u64, size_t)> *after = nullptr) {
        Bytes raw;
        if (getenv("PARROCHA_NOPINFLATE") || !big_raw(so, &raw, min_len)) return std::nullopt;
        size_t cap = std::min(raw.n * 64 + 1, size_t(48) << 30);
        void *mp = mmap(nullptr, cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | PARROCHA_MAP_NORESERVE, -1, 0);
        if (mp == MAP_FAILED) return std::nullopt;
        #ifdef MADV_HUGEPAGE
        madvise(mp, cap, MADV_HUGEPAGE);
        #endif
        BigBuf bb;
        bb.mem = std::unique_ptr<u8, MapFree>(static_cast<u8 *>(mp), MapFree{cap});
        u8 *B = bb.mem.get();
        std::atomic<u64> hi{0};
        std::atomic<bool> over{false};
        auto deliver = [&](u64 pos, const u8 *p, size_t n) {
            if (pos + n > cap) { over = true; return; }
            std::memcpy(B + pos, p, n);
            u64 e = pos + n, h = hi.load();
            while (e > h && !hi.compare_exchange_weak(h, e)) {}
            if (after) (*after)(B, pos, n);
        };
        // Ranges still in marker form are resolved straight into place, a piece at a time (vectorised, instead of
        // a scalar pass into a scratch piece and a copy). PARROCHA_NOBIGSTREAM16=1: off.
        std::function<void(u64, const u16 *, size_t, const u8 *)> deliver16 = [&](u64 pos, const u16 *src, size_t n, const u8 *win) {
            if (pos + n > cap) { over = true; return; }
            constexpr size_t PIECE = size_t(256) << 10;
            for (size_t q = 0; q < n; q += PIECE) {
                const size_t m = std::min(PIECE, n - q);
                resolve_markers(B + pos + q, src + q, m, win);
                u64 e = pos + q + m, h = hi.load();
                while (e > h && !hi.compare_exchange_weak(h, e)) {}
                if (after) (*after)(B, pos + q, m);
            }
        };
        static const bool no16 = getenv("PARROCHA_NOBIGSTREAM16") != nullptr;
        unsigned nt = std::max(1u, std::min(64u, cpu_count()));
        if (!inflate_parallel(raw, nt, deliver, nullptr, true, nullptr, 0, no16 ? nullptr : &deliver16) || over) return std::nullopt;
        bb.b = Bytes{B, size_t(hi.load())};
        return bb;
    }
    // Deferred painting. For big page content the interpreter hands plain paints (normal-blend fills, strokes,
    // text batches, dust glyphs, hairlines) to one painter thread, which runs them in order; anything else that
    // touches the canvas first waits for the painter to drain (sync_canvas). Paint jobs read no graphics state.
    // Display-list batches: flat arrays, recycled, so a fill costs a few appends (no allocation).
    struct DustRow { int y; u8 ns; Span sp[2]; float col[3]; float a; };
    struct GDustRec { double x0, y0, b, inv; };
    // A string of dust glyphs (show_text's fast path), expanded into GDustRecs by prepare(): everything the
    // per-glyph loop reads, captured when the string is shown.
    struct GStrRec { Mat D0; double m0a, m0b, ox, oy, em, r, tfs, tc, tw, th; const FontEntry *fe; u32 s, n; };
    struct PCmd {
        enum Kind : u8 { Fill, PathFill, Dust, GDust, Fn, GStr } kind;
        Mat m;  // PathFill: user space to device
        u8 rule = 0;
        float col[3] = {0, 0, 0};
        float alpha = 1;
        u32 clip = 0, a = 0, n = 0, s0 = 0, ns = 0;
        Rect bbox;
    };
    struct PBatch {
        std::vector<PCmd> cmds;
        std::vector<Pt> pts;
        std::vector<u32> starts;
        std::vector<std::shared_ptr<SpanMask>> clips;
        std::vector<DustRow> dust;
        std::vector<std::function<void()>> fns;
        std::vector<Verb> verbs;
        std::vector<GDustRec> gdust;
        std::vector<GStrRec> gstr;
        std::string chars;
        std::vector<GDustRec> gd2;  // expanded GStr commands
        // Filled in by prepare() on a job thread, before the painter replays the batch: per command, its
        // sub-pixel coverage (kind 1), its flattened outline (2: PathFill; 5: a big one, in fpolys), or "not
        // sub-pixel" (3: Fill).
        struct Prep {
            u8 kind = 0, h = 0, row1 = 0, n = 0;
            i32 y0 = 0;
            Span sp[4];
            u32 a = 0, np = 0, s0 = 0, ns = 0;
            Rect bbox;
        };
        std::vector<Prep> prep;
        std::vector<Pt> fpts;
        std::vector<u32> fstarts;
        std::vector<Polys> fpolys;  // big outlines, moved here whole (kind 5)
        std::shared_future<void> ready;
        void clear() {
            cmds.clear(); pts.clear(); starts.clear(); clips.clear(); dust.clear(); fns.clear(); verbs.clear(); gdust.clear();
            prep.clear(); fpts.clear(); fstarts.clear(); fpolys.clear(); ready = {}; gstr.clear(); chars.clear(); gd2.clear();
        }
        bool full() const { return cmds.size() >= 4096 || pts.size() >= (size_t(1) << 18) || dust.size() >= 16384 || gdust.size() >= 32768 || chars.size() >= 32768; }
    };
    struct Painter {
        std::thread th;
        std::mutex mu;
        std::condition_variable cv;
        std::vector<std::unique_ptr<PBatch>> q;  // FIFO (front = oldest)
        size_t head = 0;
        std::vector<std::unique_ptr<PBatch>> spare;
        bool busy = false, stop = false;
    };
    std::unique_ptr<Painter> painter_;
    std::unique_ptr<PBatch> pb_;
    u32 clip_index(const std::shared_ptr<SpanMask> &c) {
        if (pb_->clips.empty() || pb_->clips.back() != c) pb_->clips.push_back(c);
        return u32(pb_->clips.size() - 1);
    }
    void defer_fill(const Polys &p, Rule rule, const float col[3], float alpha, const std::shared_ptr<SpanMask> &clip) {
        PCmd c;
        c.kind = PCmd::Fill;
        c.rule = u8(rule);
        std::copy(col, col + 3, c.col);
        c.alpha = alpha;
        c.clip = clip_index(clip);
        c.a = u32(pb_->pts.size());
        c.n = u32(p.pts.size());
        c.s0 = u32(pb_->starts.size());
        c.ns = u32(p.starts.size());
        c.bbox = p.bbox;
        pb_->pts.insert(pb_->pts.end(), p.pts.begin(), p.pts.end());
        pb_->starts.insert(pb_->starts.end(), p.starts.begin(), p.starts.end());
        pb_->cmds.push_back(c);
        if (pb_->full()) push_batch();
    }
    // A fill whose flattening also runs on the painter.
    void defer_path_fill(const Path &p, const Mat &m, Rule rule, const float col[3], float alpha, const std::shared_ptr<SpanMask> &clip) {
        PCmd c;
        c.kind = PCmd::PathFill;
        c.m = m;
        c.rule = u8(rule);
        std::copy(col, col + 3, c.col);
        c.alpha = alpha;
        c.clip = clip_index(clip);
        c.a = u32(pb_->pts.size());
        c.n = u32(p.pts.size());
        c.s0 = u32(pb_->verbs.size());
        c.ns = u32(p.verbs.size());
        pb_->pts.insert(pb_->pts.end(), p.pts.begin(), p.pts.end());
        pb_->verbs.insert(pb_->verbs.end(), p.verbs.begin(), p.verbs.end());
        pb_->cmds.push_back(c);
        if (pb_->full()) push_batch();
    }
    void defer_gdust(const GDustRec &r, const float col[3], float alpha, const std::shared_ptr<SpanMask> &clip) {
        PCmd *c = pb_->cmds.empty() ? nullptr : &pb_->cmds.back();
        if (!c || c->kind != PCmd::GDust || c->alpha != alpha || c->col[0] != col[0] || c->col[1] != col[1] || c->col[2] != col[2] ||
            pb_->clips[c->clip] != clip) {
            PCmd n;
            n.kind = PCmd::GDust;
            std::copy(col, col + 3, n.col);
            n.alpha = alpha;
            n.clip = clip_index(clip);
            n.a = u32(pb_->gdust.size());
            pb_->cmds.push_back(n);
            c = &pb_->cmds.back();
        }
        pb_->gdust.push_back(r);
        c->n++;
        if (pb_->full()) push_batch();
    }
    void defer_gstr(const GStrRec &r, const std::string &str, const float col[3], float alpha, const std::shared_ptr<SpanMask> &clip) {
        PCmd *c = pb_->cmds.empty() ? nullptr : &pb_->cmds.back();
        if (!c || c->kind != PCmd::GStr || c->alpha != alpha || c->col[0] != col[0] || c->col[1] != col[1] || c->col[2] != col[2] ||
            pb_->clips[c->clip] != clip) {
            PCmd n;
            n.kind = PCmd::GStr;
            std::copy(col, col + 3, n.col);
            n.alpha = alpha;
            n.clip = clip_index(clip);
            n.a = u32(pb_->gstr.size());
            pb_->cmds.push_back(n);
            c = &pb_->cmds.back();
        }
        GStrRec g = r;
        g.s = u32(pb_->chars.size());
        g.n = u32(str.size());
        pb_->chars += str;
        pb_->gstr.push_back(g);
        c->n++;
        if (pb_->full()) push_batch();
    }
    // The dust boxes of a deferred string: show_text's fast loop and paint_glyph_dust, same arithmetic.
    static void expand_gstr(const GStrRec &g, const char *str, double W, double H, std::vector<GDustRec> &out) {
        const FontEntry *fe = g.fe;
        double X = 0;
        for (u32 i = 0; i < g.n; i++) {
            const unsigned char ch = static_cast<unsigned char>(str[i]);
            const double ox = g.ox + X * g.m0a, oy = g.oy + X * g.m0b;
            if (ox > -g.r && oy > -g.r && ox < W + g.r && oy < H + g.r && !fe->names[ch].empty() && fe->dust_have[ch]) {
                Mat Dk = g.D0;
                Dk.e += X * g.m0a;
                Dk.f += X * g.m0b;
                const double a = fe->dust_area[ch] * std::fabs(Dk.det());
                if (a >= 0 && std::isfinite(a) && a > 0) {
                    const Pt c = Dk.apply({fe->dust_cx[ch], fe->dust_cy[ch]});
                    const double b = std::max(0.05, g.em * 0.5);
                    out.push_back(GDustRec{c.x - b / 2, c.y - b / 2, b, std::min(1.0, a) / (b * b)});
                }
            }
            X += (fe->widths[ch] * g.tfs + g.tc + (ch == 32 ? g.tw : 0)) * g.th;
        }
    }
    void defer_dust_row(const DustRow &r) {
        if (pb_->cmds.empty() || pb_->cmds.back().kind != PCmd::Dust) {
            PCmd c;
            c.kind = PCmd::Dust;
            c.a = u32(pb_->dust.size());
            pb_->cmds.push_back(c);
        }
        pb_->dust.push_back(r);
        pb_->cmds.back().n++;
        if (pb_->full()) push_batch();
    }
    void defer(std::function<void()> fn) {
        PCmd c;
        c.kind = PCmd::Fn;
        c.a = u32(pb_->fns.size());
        pb_->fns.push_back(std::move(fn));
        pb_->cmds.push_back(c);
        if (pb_->full()) push_batch();
    }
    void push_batch() {
        if (pb_->cmds.empty()) return;
        if (!no_prep_) {
            auto pr = std::make_shared<std::promise<void>>();
            pb_->ready = pr->get_future().share();
            PBatch *bp = pb_.get();
            jobs().submit([this, bp, pr] { prepare(*bp); pr->set_value(); });
        }
        Painter &P = *painter_;
        std::unique_ptr<PBatch> next;
        {
            std::unique_lock<std::mutex> lk(P.mu);
            // Bounded queue: a slow painter holds the interpreter back rather than piling up batches.
            P.cv.wait(lk, [&] { return P.q.size() - P.head < 8; });
            P.q.push_back(std::move(pb_));
            if (!P.spare.empty()) { next = std::move(P.spare.back()); P.spare.pop_back(); }
        }
        P.cv.notify_all();
        pb_ = next ? std::move(next) : std::make_unique<PBatch>();
    }
    void sync_canvas() {
        if (!painter_) return;
        push_batch();
        Painter &P = *painter_;
        std::unique_lock<std::mutex> lk(P.mu);
        P.cv.wait(lk, [&] { return P.head == P.q.size() && !P.busy; });
    }
    // The painter's part of a prepared fill (see prepare): the same paint as paint_polys_at.
    void paint_prepared(PBatch &b, const PCmd &c, const PBatch::Prep &r, Polys &tmp, SpanMask &sm) {
        if (r.kind == 1) {
            if (!r.n) return;
            sm.y0 = r.y0;
            sm.h = r.h;
            sm.row.clear();
            sm.row.push_back(0);
            if (r.h == 2) sm.row.push_back(r.row1);
            sm.row.push_back(r.n);
            sm.spans.assign(r.sp, r.sp + r.n);
            cv_.paint(sm, c.col, c.alpha, b.clips[c.clip].get());
            return;
        }
        if (r.kind == 5) {
            paint_polys_rest(b.fpolys[r.a], Rule(c.rule), c.col, c.alpha, b.clips[c.clip], &b.fpolys[r.a]);  // used once
            return;
        }
        if (r.kind == 2) {
            tmp.pts.assign(b.fpts.begin() + r.a, b.fpts.begin() + r.a + r.np);
            tmp.starts.assign(b.fstarts.begin() + r.s0, b.fstarts.begin() + r.s0 + r.ns);
            tmp.bbox = r.bbox;
        } else {
            tmp.pts.assign(b.pts.begin() + c.a, b.pts.begin() + c.a + c.n);
            tmp.starts.assign(b.starts.begin() + c.s0, b.starts.begin() + c.s0 + c.ns);
            tmp.bbox = c.bbox;
        }
        paint_polys_rest(tmp, Rule(c.rule), c.col, c.alpha, b.clips[c.clip]);
    }
    // Runs on a job thread, for a whole batch, while the painter composites earlier ones: flattening and sub-pixel
    // coverage read only the batch (and the canvas size), so batches prepare in parallel.
    void prepare(PBatch &b) const {
        b.prep.assign(b.cmds.size(), PBatch::Prep{});
        b.fpts.clear();
        b.fstarts.clear();
        Polys tmp;
        Path tpath;
        SpanMask m;
        for (size_t i = 0; i < b.cmds.size(); i++) {
            const PCmd &c = b.cmds[i];
            PBatch::Prep &r = b.prep[i];
            if (c.kind == PCmd::PathFill) {
                // A path that is the whole batch is flattened in place (borrowed, then given back): no copy.
                const bool whole = c.a == 0 && c.n == b.pts.size() && c.s0 == 0 && c.ns == b.verbs.size();
                if (whole) {
                    tpath.verbs.swap(b.verbs);
                    tpath.pts.swap(b.pts);
                } else {
                    tpath.verbs.assign(b.verbs.begin() + c.s0, b.verbs.begin() + c.s0 + c.ns);
                    tpath.pts.assign(b.pts.begin() + c.a, b.pts.begin() + c.a + c.n);
                }
                flatten(tpath, c.m, tol(), tmp);
                if (whole) {
                    tpath.verbs.swap(b.verbs);
                    tpath.pts.swap(b.pts);
                }
            } else if (c.kind == PCmd::Fill) {
                tmp.pts.assign(b.pts.begin() + c.a, b.pts.begin() + c.a + c.n);
                tmp.starts.assign(b.starts.begin() + c.s0, b.starts.begin() + c.s0 + c.ns);
                tmp.bbox = c.bbox;
            } else if (c.kind == PCmd::GStr) {
                r.a = u32(b.gd2.size());
                for (u32 k = 0; k < c.n; k++) {
                    const GStrRec &g = b.gstr[c.a + k];
                    expand_gstr(g, b.chars.data() + g.s, cv_.w, cv_.h, b.gd2);
                }
                r.np = u32(b.gd2.size() - r.a);
                r.kind = 4;
                continue;
            } else {
                continue;
            }
            if (small_cover(tmp, m)) {
                r.kind = 1;
                r.y0 = m.y0;
                r.h = u8(m.h);
                r.n = u8(m.spans.size());
                r.row1 = u8(m.h == 2 ? m.row[1] : m.spans.size());
                std::copy(m.spans.begin(), m.spans.end(), r.sp);
            } else if (c.kind == PCmd::PathFill && tmp.pts.size() >= 4096) {
                r.kind = 5;
                r.a = u32(b.fpolys.size());
                b.fpolys.push_back(std::move(tmp));
                tmp = Polys{};
            } else if (c.kind == PCmd::PathFill) {
                r.kind = 2;
                r.a = u32(b.fpts.size());
                r.np = u32(tmp.pts.size());
                r.s0 = u32(b.fstarts.size());
                r.ns = u32(tmp.starts.size());
                r.bbox = tmp.bbox;
                b.fpts.insert(b.fpts.end(), tmp.pts.begin(), tmp.pts.end());
                b.fstarts.insert(b.fstarts.end(), tmp.starts.begin(), tmp.starts.end());
            } else {
                r.kind = 3;
            }
        }
    }
    const bool no_prep_ = getenv("PARROCHA_NOPREP") != nullptr;
    const bool no_text_defer_ = getenv("PARROCHA_NOTEXTDEFER") != nullptr;
    void replay(PBatch &b, Polys &tmp, Path &tpath, SpanMask &sm) {
        if (b.ready.valid()) b.ready.wait();
        const bool prepared = b.prep.size() == b.cmds.size();
        for (size_t ci = 0; ci < b.cmds.size(); ci++) {
            const PCmd &c = b.cmds[ci];
            if (prepared && (c.kind == PCmd::Fill || c.kind == PCmd::PathFill)) {
                paint_prepared(b, c, b.prep[ci], tmp, sm);
                continue;
            }
            switch (c.kind) {
            case PCmd::Fill:
                tmp.pts.assign(b.pts.begin() + c.a, b.pts.begin() + c.a + c.n);
                tmp.starts.assign(b.starts.begin() + c.s0, b.starts.begin() + c.s0 + c.ns);
                tmp.bbox = c.bbox;
                paint_polys_at(tmp, Rule(c.rule), c.col, c.alpha, b.clips[c.clip]);
                break;
            case PCmd::PathFill:
                tpath.verbs.assign(b.verbs.begin() + c.s0, b.verbs.begin() + c.s0 + c.ns);
                tpath.pts.assign(b.pts.begin() + c.a, b.pts.begin() + c.a + c.n);
                flatten(tpath, c.m, tol(), tmp);
                paint_polys_at(tmp, Rule(c.rule), c.col, c.alpha, b.clips[c.clip]);
                break;
            case PCmd::GDust: {
                const SpanMask *clip = b.clips[c.clip].get();
                for (u32 k = 0; k < c.n; k++) {
                    const GDustRec &r = b.gdust[c.a + k];
                    dust_cover(cv_, clip, r.x0, r.y0, r.b, r.inv, c.col, c.alpha);
                }
                break;
            }
            case PCmd::Dust:
                for (u32 k = 0; k < c.n; k++) {
                    const DustRow &r = b.dust[c.a + k];
                    cv_.paint_spans(r.y, std::span<const Span>(r.sp, r.ns), r.col, r.a);
                }
                break;
            case PCmd::Fn: b.fns[c.a](); break;
            case PCmd::GStr: {
                u32 a = 0, n = 0;
                if (prepared) a = b.prep[ci].a, n = b.prep[ci].np;
                else {
                    a = u32(b.gd2.size());
                    for (u32 k = 0; k < c.n; k++) {
                        const GStrRec &g = b.gstr[c.a + k];
                        expand_gstr(g, b.chars.data() + g.s, cv_.w, cv_.h, b.gd2);
                    }
                    n = u32(b.gd2.size()) - a;
                }
                const SpanMask *clip = b.clips[c.clip].get();
                for (u32 k = 0; k < n; k++) {
                    const GDustRec &r = b.gd2[a + k];
                    dust_cover(cv_, clip, r.x0, r.y0, r.b, r.inv, c.col, c.alpha);
                }
                break;
            }
            }
        }
    }
    void start_painter() {
        painter_ = std::make_unique<Painter>();
        pb_ = std::make_unique<PBatch>();
        Painter *P = painter_.get();
        P->th = std::thread([this, P] {
            Polys tmp;
            Path tpath;
            SpanMask sm;
            for (;;) {
                std::unique_ptr<PBatch> b;
                {
                    std::unique_lock<std::mutex> lk(P->mu);
                    P->cv.wait(lk, [&] { return P->stop || P->head < P->q.size(); });
                    if (P->head == P->q.size()) return;  // stop and drained
                    b = std::move(P->q[P->head++]);
                    if (P->head == P->q.size()) { P->q.clear(); P->head = 0; }
                    P->busy = true;
                }
                P->cv.notify_all();
                replay(*b, tmp, tpath, sm);
                b->clear();
                {
                    std::lock_guard<std::mutex> lk(P->mu);
                    P->spare.push_back(std::move(b));
                    P->busy = false;
                }
                P->cv.notify_all();
            }
        });
    }
    void stop_painter() {
        if (!painter_) return;
        sync_canvas();
        {
            std::lock_guard<std::mutex> lk(painter_->mu);
            painter_->stop = true;
        }
        painter_->cv.notify_all();
        painter_->th.join();
        painter_.reset();
        pb_.reset();
    }

    // Content that is still being inflated while it is interpreted. The inflater (a background thread) publishes
    // the contiguous prefix it has written; run() waits when it gets within MARGIN of it and returns the pages it
    // has consumed. Interpreting a 550 MB page no longer waits for the whole inflate, nor holds all of it.
    struct Feed {
        std::mutex mu;
        std::condition_variable cv;
        u64 avail = 0;      // bytes [0, avail) are final
        bool done = false;
        u64 final_n = 0;
        std::map<u64, u64> pend;  // delivered ranges past `avail`
        std::thread th;
        const u8 *buf = nullptr;
        u64 released = 0;   // pages below this were given back
        u64 consumed = 0;   // run()'s position, refreshed every few MB (for the inflater's backpressure)
        bool cancel = false;
        u64 seen = 0;       // run()'s cached copy of avail (UINT64_MAX once done)
        // Set by the dot scan (dots_stream), whose many readers keep up with more inflate threads and a longer
        // lead: the threads for parts not started yet (0: the default) and the lead over run()'s position.
        std::atomic<unsigned> threads_hint{0};
        std::atomic<u64> window{u64(64) << 20};
        void publish(u64 lo, u64 hi) {  // caller holds mu
            if (lo > avail) { pend[lo] = std::max(pend[lo], hi); return; }
            avail = std::max(avail, hi);
            for (auto it = pend.begin(); it != pend.end() && it->first <= avail; it = pend.erase(it)) avail = std::max(avail, it->second);
            cv.notify_all();
        }
        void finish(u64 n) {
            std::lock_guard<std::mutex> lk(mu);
            done = true;
            final_n = n;
            avail = n;
            cv.notify_all();
        }
    };
    std::unique_ptr<Feed> feed_;
    static constexpr u64 FEED_MARGIN = u64(4) << 20;  // longest token assumed to arrive whole (BI waits for all)
    // Called by run() before each token of the fed content; cheap unless near the frontier.
    void feed_wait(Lexer &lx, bool all) {
        Feed &f = *feed_;
        const u64 p = lx.pos();
        if (!all && p + FEED_MARGIN <= f.seen && p < f.released + (u64(16) << 20)) return;
        if (all || p + FEED_MARGIN > f.seen) {
            std::unique_lock<std::mutex> lk(f.mu);
            f.cv.wait(lk, [&] { return f.done || (!all && p + FEED_MARGIN <= f.avail); });
            if (f.done) { f.seen = UINT64_MAX; lx.set_end(size_t(f.final_n)); }
            else f.seen = f.avail;
        }
        feed_release(p);
    }
    // Gives back what is behind position p (keeps 1 MB: operand tokens point a little way back) and tells the
    // inflater how far run() has got.
    void feed_release(u64 p) {
        Feed &f = *feed_;
        if (p > f.released + (u64(16) << 20)) {
            {
                std::lock_guard<std::mutex> lk(f.mu);
                f.consumed = p;
            }
            f.cv.notify_all();
            const u64 pg = page_size(), upto = (p - (u64(1) << 20)) & ~(pg - 1), from = (f.released + pg - 1) & ~(pg - 1);
            if (upto > from) discard(const_cast<u8 *>(f.buf) + from, size_t(upto - from));
            f.released = upto;
        }
    }
    void feed_join() {
        if (!feed_ || !feed_->th.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(feed_->mu);
            feed_->cancel = true;  // run() is over: let the inflater finish without waiting for it
        }
        feed_->cv.notify_all();
        feed_->th.join();
    }
    // Streaming variant of big_content: returns at once with *out spanning the whole reservation; run() must be
    // given exactly that Bytes. False (nothing started) when no part is big.
    bool big_content_stream(const std::vector<Obj> &parts, Bytes *out) {
        if (getenv("PARROCHA_NOPINFLATE") || getenv("PARROCHA_NOSTREAM")) return false;
        size_t cap = 0;
        bool any = false;
        std::vector<Bytes> raws(parts.size());
        std::vector<std::vector<u8>> small(parts.size());
        std::vector<char> is_stream(parts.size(), 0);
        for (size_t i = 0; i < parts.size(); i++) {
            if (!parts[i].is(Kind::Stream)) continue;
            is_stream[i] = 1;
            // Streamed from 4 MiB compressed: the decode overlaps interpretation and splits over a few threads.
            static const u64 min_stream = getenv("PARROCHA_STREAM_MIN_MB") ? u64(atoi(getenv("PARROCHA_STREAM_MIN_MB"))) << 20 : u64(4) << 20;
            if (big_raw(parts[i], &raws[i], min_stream)) { any = true; cap += raws[i].n * 64 + 1; }
        }
        if (!any) return false;
        // The other plain-Flate parts are streamed too: decoded here they would hold up the start (abismo: 46 MB
        // decoded before the first operator). PARROCHA_NOSTREAMSMALL=1: decoded here.
        static const bool no_small = getenv("PARROCHA_NOSTREAMSMALL") != nullptr;
        if (!no_small)
            for (size_t i = 0; i < parts.size(); i++)
                if (is_stream[i] && !raws[i].n && big_raw(parts[i], &raws[i], 0)) cap += raws[i].n * 64 + 1;
        // Small parts are decoded here, on this thread (the document is not thread-safe).
        for (size_t i = 0; i < parts.size(); i++)
            if (is_stream[i] && !raws[i].n) {
                auto bytes = doc_.stream_data(parts[i]);
                if (bytes) small[i] = std::move(*bytes);
                cap += small[i].size() + 1;
            }
        cap = std::min(cap, size_t(48) << 30);
        void *mp = mmap(nullptr, cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | PARROCHA_MAP_NORESERVE, -1, 0);
        if (mp == MAP_FAILED) return false;
        #ifdef MADV_HUGEPAGE
        madvise(mp, cap, MADV_HUGEPAGE);
        #endif
        big_ = std::unique_ptr<u8, MapFree>(static_cast<u8 *>(mp), MapFree{cap});
        feed_ = std::make_unique<Feed>();
        Feed *fd = feed_.get();
        fd->buf = big_.get();
        const bool tr = getenv("PARROCHA_TRAZA") != nullptr;
        fd->th = std::thread([fd, cap, tr, raws = std::move(raws), small = std::move(small), is_stream] {
            u8 *B = const_cast<u8 *>(fd->buf);
            size_t base = 0;
            // A few threads outrun the interpreter; more would only park decoded zones in memory.
            unsigned nt = std::max(2u, std::min<unsigned>(getenv("PARROCHA_STREAM_THREADS") ? unsigned(atoi(getenv("PARROCHA_STREAM_THREADS"))) : 6u, cpu_count()));
            std::function<void()> pace = [fd] {
                std::unique_lock<std::mutex> lk(fd->mu);
                fd->cv.wait(lk, [&] { return fd->cancel || fd->avail < fd->consumed + fd->window.load(); });
            };
            for (size_t i = 0; i < raws.size(); i++) {
                if (!is_stream[i]) continue;
                if (raws[i].n) {
                    std::atomic<u64> hi{0};
                    std::atomic<bool> over{false};
                    const size_t room = cap - base - 1;
                    auto deliver = [&](u64 pos, const u8 *p, size_t n) {
                        if (pos + n > room) { over = true; return; }
                        std::memcpy(B + base + pos, p, n);
                        u64 e = pos + n, h = hi.load();
                        while (e > h && !hi.compare_exchange_weak(h, e)) {}
                        std::lock_guard<std::mutex> lk(fd->mu);
                        fd->publish(base + pos, base + e);
                    };
                    // Ranges still in marker form are resolved straight into place, a piece at a time (one pass,
                    // vectorised, instead of a scalar pass into a scratch piece and a copy). PARROCHA_NOFEED16=1: off.
                    std::function<void(u64, const u16 *, size_t, const u8 *)> deliver16 = [&](u64 pos, const u16 *src, size_t n, const u8 *win) {
                        if (pos + n > room) { over = true; return; }
                        constexpr size_t PIECE = size_t(256) << 10;
                        for (size_t q = 0; q < n; q += PIECE) {
                            const size_t m = std::min(PIECE, n - q);
                            resolve_markers(B + base + pos + q, src + q, m, win);
                            u64 e = pos + q + m, h = hi.load();
                            while (e > h && !hi.compare_exchange_weak(h, e)) {}
                            std::lock_guard<std::mutex> lk(fd->mu);
                            fd->publish(base + pos + q, base + e);
                        }
                    };
                    static const bool no16 = getenv("PARROCHA_NOFEED16") != nullptr;
                    const unsigned hint = fd->threads_hint.load();
                    bool okp = inflate_parallel(raws[i], hint ? hint : nt, deliver, nullptr, true, &pace, size_t(512) << 10,
                                                no16 ? nullptr : &deliver16);
                    if (tr) fprintf(stderr, "streamed content part %zu: raw %zu, parallel %d, over %d, out %llu\n", i, raws[i].n, int(okp), int(over.load()), (unsigned long long)hi.load());
                    if (!okp || over) {
                        // Ranges already published are correct; the rest is not. Re-inflate sequentially over
                        // the same place (identical bytes where it overlaps what run() may have read).
                        u64 w = 0;
                        const u64 room2 = cap - base - 1;
                        std::function<void(const u8 *, size_t)> sink = [&](const u8 *p, size_t n) {
                            n = size_t(std::min<u64>(n, room2 - w));
                            std::memcpy(B + base + w, p, n);
                            w += n;
                        };
                        (void)inflate(raws[i], room2, 0, &sink);
                        hi = w;
                    }
                    base += size_t(hi.load());
                } else {
                    std::memcpy(B + base, small[i].data(), small[i].size());
                    base += small[i].size();
                }
                B[base++] = '\n';
                std::lock_guard<std::mutex> lk(fd->mu);
                fd->publish(0, base);
            }
            fd->finish(base);
        });
        *out = Bytes{big_.get(), cap};
        return true;
    }
    // Returns false (nothing changed) when no part is big or the layout did not fit.
    bool big_content(const std::vector<Obj> &parts, Bytes *out) {
        if (getenv("PARROCHA_NOPINFLATE")) return false;
        const bool tr = getenv("PARROCHA_TRAZA") != nullptr;
        size_t cap = 0;
        bool any = false;
        std::vector<Bytes> raws(parts.size());
        for (size_t i = 0; i < parts.size(); i++) {
            if (big_raw(parts[i], &raws[i])) { any = true; cap += raws[i].n * 64 + 1; }
            else if (parts[i].is(Kind::Stream)) cap += size_t(st_.stream(parts[i]).length) * 64 + (size_t(1) << 20);
        }
        if (!any) return false;
        cap = std::min(cap, size_t(48) << 30);
        void *mp = mmap(nullptr, cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | PARROCHA_MAP_NORESERVE, -1, 0);
        if (mp == MAP_FAILED) return false;
        #ifdef MADV_HUGEPAGE
        madvise(mp, cap, MADV_HUGEPAGE);
        #endif
        big_ = std::unique_ptr<u8, MapFree>(static_cast<u8 *>(mp), MapFree{cap});
        u8 *B = big_.get();
        size_t base = 0;
        unsigned nt = std::max(1u, std::min(64u, cpu_count()));
        for (size_t i = 0; i < parts.size(); i++) {
            if (!parts[i].is(Kind::Stream)) continue;
            if (raws[i].n) {
                std::atomic<u64> hi{0};
                std::atomic<bool> over{false};
                const size_t room = cap - base - 1;
                auto deliver = [&](u64 pos, const u8 *p, size_t n) {
                    if (pos + n > room) { over = true; return; }
                    std::memcpy(B + base + pos, p, n);
                    u64 e = pos + n, h = hi.load();
                    while (e > h && !hi.compare_exchange_weak(h, e)) {}
                };
                bool okp = inflate_parallel(raws[i], nt, deliver, nullptr, true);
                if (tr) fprintf(stderr, "big content part %zu: raw %zu, parallel %d, over %d, out %llu\n", i, raws[i].n, int(okp), int(over.load()), (unsigned long long)hi.load());
                if (!okp || over) { big_.reset(); return false; }
                base += size_t(hi.load());
            } else {
                auto bytes = doc_.stream_data(parts[i]);
                if (!bytes) continue;
                if (base + bytes->size() + 1 > cap) { big_.reset(); return false; }
                std::memcpy(B + base, bytes->data(), bytes->size());
                base += bytes->size();
            }
            B[base++] = '\n';
        }
        *out = Bytes{B, base};
        return true;
    }

    Result<bool> run_page(const PageInfo &pg, const Mat &base) {
        pat_base_ = base;
        GState g;
        g.ctm = base;
        gs_.push_back(g);
        TRY(contents, doc_.get(pg.page, st_.intern("Contents")));
        u64 cd0 = cycles();
        std::vector<u8> data;
        auto append = [&](const Obj &so) -> Result<bool> {
            TRY(s, doc_.resolve(so));
            if (!s.is(Kind::Stream)) return true;
            auto bytes = doc_.stream_data(s);
            if (!bytes) return true;  // a broken stream draws nothing; keep going
            data.insert(data.end(), bytes->begin(), bytes->end());
            data.push_back('\n');  // streams split at token boundaries (ISO 32000 7.8.2)
            return true;
        };
        Bytes content{};
        bool single_big = false;
        {
            std::vector<Obj> parts;
            if (contents.is(Kind::Array)) {
                for (const Obj &o : arr(contents)) {
                    TRY(r, doc_.resolve(o));
                    parts.push_back(r);
                }
            } else {
                TRY(r, doc_.resolve(contents));
                parts.push_back(r);
            }
            single_big = big_content_stream(parts, &content) || big_content(parts, &content);
        }
        if (!single_big) {
            if (contents.is(Kind::Array)) {
                std::vector<Obj> parts(st_.array(contents).begin(), st_.array(contents).end());
                for (const Obj &o : parts) TRYV(append(o));
            } else {
                TRYV(append(contents));
            }
            content = Bytes{data.data(), data.size()};
        }
        TRY(res, doc_.resolve(pg.resources));
        if (const char *dp = getenv("PARROCHA_DUMPCONTENT")) {
            if (FILE *fo = fopen(dp, "wb")) {
                size_t n = std::min<size_t>(content.n, 4000), mid = content.n / 2;
                fwrite(content.p, 1, n, fo);
                fputs("\n=====MIDDLE=====\n", fo);
                fwrite(content.p + mid, 1, std::min<size_t>(content.n - mid, 3000), fo);
                fclose(fo);
            }
        }
        if (getenv("PARROCHA_LEXONLY")) {
            u64 l0 = cycles(), n = 0;
            Lexer lx(content);
            for (Token t; (t = lx.next()).t != Tok::End;) n++;
            fprintf(stderr, "lex only: %llu tokens, %.0fM cycles\n", (unsigned long long)n, double(cycles() - l0) / 1e6);
            return true;
        }
        if (op_prof_) fprintf(stderr, "content: %zu bytes decoded in %.0fM cycles\n", content.n, double(cycles() - cd0) / 1e6);
        auto r = run(content, res, 0);
        feed_join();
        flush_text();
        if (r && !nested_) {
            while (gs_.size() > 1) gs_.pop_back();
            (void)draw_annotations(pg, base, res);
        }
        return r;
    }

    // Only the annotations (after a page drawn by the nested-clip run).
    Result<bool> run_annotations(const PageInfo &pg, const Mat &base) {
        pat_base_ = base;
        GState g0;
        g0.ctm = base;
        gs_.push_back(g0);
        TRY(res, doc_.resolve(pg.resources));
        TRYV(draw_annotations(pg, base, res));
        feed_join();
        flush_text();
        return true;
    }

    // Speculative nested-clip run; true when it drew the page.
    Result<bool> try_nested(const PageInfo &pg, const Mat &base) {
        nested_ = std::make_unique<NestedClips>(cv_.w, cv_.h);
        auto r = run_page(pg, base);
        bool ok = r && !nested_abort_ && nested_->any_clip;
        if (!r && getenv("PARROCHA_TRAZA")) fprintf(stderr, "nested clips: run failed: %s\n", r.error().what);
        if (ok) {
            ok = nested_->finish(cv_);
            if (!ok && getenv("PARROCHA_TRAZA")) fprintf(stderr, "nested clips: the replay left the model\n");
        }
        nested_.reset();
        if (getenv("PARROCHA_TRAZA")) fprintf(stderr, "nested clips: %s\n", ok ? "used" : "aborted");
        return ok;
    }

    RenderStats stats;

private:
    Document &doc_;
    Store &st_;
    Canvas &cv_;
    std::vector<GState> gs_;
    Path path_;
    Mat tm_, tlm_;
    // A deferred string's advance of tm_, not yet applied (tm_settle): the same per-glyph steps, later or never.
    bool tm_pend_ = false;
    struct { const FontEntry *fe = nullptr; double tfs = 0, tc = 0, tw = 0, th = 0; std::string str; } tmp_;
    void tm_settle() {
        if (!tm_pend_) return;
        tm_pend_ = false;
        for (unsigned char ch : tmp_.str) {
            double tx = (tmp_.fe->widths[ch] * tmp_.tfs + tmp_.tc + (ch == 32 ? tmp_.tw : 0)) * tmp_.th;
            tm_ = Mat{1, 0, 0, 1, tx, 0}.then(tm_);
        }
    }
    std::unique_ptr<NestedClips> nested_;
    bool nested_abort_ = false;
    // Recording mode (pattern sampler): fills and strokes are stored in pattern space instead of painted.
    struct RecOp { Polys p; bool eo = false; float col[3] = {0, 0, 0}; bool is_pat = false; Obj pat; };
    std::vector<RecOp> *rec_ = nullptr;
    bool rec_bad_ = false;
    void rec_fill(bool eo) {
        if (g().fa < 1.f || g().bm || (g().fill_pattern && g().fill_pat.is(Kind::Null))) { rec_bad_ = true; return; }
        RecOp o;
        flatten(path_, g().ctm, 0.01, o.p);
        if (o.p.pts.empty()) return;
        o.eo = eo;
        std::copy(g().fill, g().fill + 3, o.col);
        o.is_pat = g().fill_pattern;
        o.pat = g().fill_pat;
        rec_->push_back(std::move(o));
    }
    void rec_stroke() {
        const StrokeStyle &ss = g().ss;
        double ex = g().ctm.expansion();
        if (g().sa < 1.f || g().bm || !ss.dash.empty() || !(ss.width > 0) || !(ex > 0) ||
            (g().stroke_pattern && g().stroke_pat.is(Kind::Null))) { rec_bad_ = true; return; }
        Polys user;
        std::vector<bool> closed;
        flatten(path_, Mat{}, 0.01 / ex, user, &closed);
        RecOp o;
        Stroker sk{o.p, g().ctm, ss.width / 2, 32, false};
        for (size_t i = 0; i < user.subpaths(); i++) sk.polyline(user.sub(i), closed[i], ss);
        if (o.p.pts.empty()) return;
        std::copy(g().stroke, g().stroke + 3, o.col);
        o.is_pat = g().stroke_pattern;
        o.pat = g().stroke_pat;
        rec_->push_back(std::move(o));
    }

    // A coloured tiling pattern whose cell is only opaque fills and strokes (solid colours or other such
    // patterns), with /BBox equal to its step, compiled for point sampling: each sample descends through the
    // nested patterns down to cells of about a pixel, below which a cell is its exact mean colour. Resampling
    // tiles of tiles instead blurs a little at every level. Returns -1 when the pattern is outside the model.
    // The work a compile leaves for its end (samp_finish): the rectangle-set conversions of the paths it met,
    // each distinct path once, and the nodes it made.
    struct RsWork {
        size_t first = 0;                                     // the first node made
        std::vector<const std::string *> keys;                // the paths to convert (keys of pc_->rectsets)
        std::unordered_map<std::string, int> key_idx;
        struct Op { int node; u32 op; int key; };
        std::vector<Op> ops;                                  // every op waiting for a conversion
    };
    RsWork *rs_work_ = nullptr;
    int samp_compile(const Obj &pat, int depth = 0) {
        if (depth > 0 || rs_work_) return samp_compile_node(pat, depth);
        if (!pat.is(Kind::Stream)) return -1;
        if (auto it = pc_->samp_idx.find(pat.u); it != pc_->samp_idx.end()) return it->second;
        samp_prefetch(pat);
        RsWork w;
        w.first = pc_->samp.size();
        rs_work_ = &w;
        const int r = samp_compile_node(pat, 0);
        rs_work_ = nullptr;
        samp_finish(w);
        return r;
    }
    // The rectangles of a union whose boundary runs along its vertex coordinates (see samp_compile_node), or
    // none.
    static std::optional<std::vector<Rect>> rectset_of(const Polys &p, bool eo) {
        std::vector<double> gx, gy;
        for (const Pt &q : p.pts) { gx.push_back(q.x); gy.push_back(q.y); }
        std::sort(gx.begin(), gx.end()); gx.erase(std::unique(gx.begin(), gx.end()), gx.end());
        std::sort(gy.begin(), gy.end()); gy.erase(std::unique(gy.begin(), gy.end()), gy.end());
        if (!(gx.size() <= 64 && gy.size() <= 64)) return std::nullopt;
        std::vector<Rect> rs;
        for (size_t j = 0; j + 1 < gy.size(); j++) {
            int run = -1;  // start column of the current run of covered cells
            for (size_t i = 0; i + 1 <= gx.size(); i++) {
                bool in = false;
                if (i + 1 < gx.size()) {
                    double x0 = gx[i], x1 = gx[i + 1], y0 = gy[j], y1 = gy[j + 1];
                    double ex = (x1 - x0) * 1e-3, ey = (y1 - y0) * 1e-3;
                    const Pt t[5] = {{(x0 + x1) / 2, (y0 + y1) / 2}, {x0 + ex, y0 + ey}, {x1 - ex, y0 + ey},
                                     {x0 + ex, y1 - ey}, {x1 - ex, y1 - ey}};
                    int c = 0;
                    for (const Pt &q : t) c += poly_inside(p, q.x, q.y, eo) ? 1 : 0;
                    if (c != 0 && c != 5) return std::nullopt;
                    in = c == 5;
                }
                if (in && run < 0) run = int(i);
                if (!in && run >= 0) {
                    rs.push_back(Rect{gx[size_t(run)], gy[j], gx[i], gy[j + 1]});
                    run = -1;
                }
            }
        }
        if (!(rs.size() <= 64)) return std::nullopt;
        return rs;
    }
    // The end of a compile: the pending conversions, on the workers (pure functions of each path), then the
    // nodes' packed op lists.
    void samp_finish(RsWork &w) {
        struct Res { std::optional<std::vector<Rect>> rects; Rect hole{0, 0, 0, 0}; };
        std::vector<Res> res(w.keys.size());
        // Per key, its first op in a node that was made (a node that failed is not in the list).
        std::vector<int> first(w.keys.size(), -1);
        for (size_t i = 0; i < w.ops.size(); i++)
            if (first[size_t(w.ops[i].key)] < 0) first[size_t(w.ops[i].key)] = int(i);
        auto conv = [&](int k) {
            if (first[size_t(k)] < 0) return;
            const auto &fo = w.ops[size_t(first[size_t(k)])];
            const auto &so = pc_->samp[size_t(fo.node)].ops[fo.op];
            res[size_t(k)].rects = rectset_of(so.p, so.eo);
            if (res[size_t(k)].rects) res[size_t(k)].hole = rectset_hole(*res[size_t(k)].rects, so.p.bbox);
        };
        if (res.size() >= 4 && Pool::get().idle()) Pool::get().parallel_for(int(res.size()), conv);
        else for (int k = 0; k < int(res.size()); k++) conv(k);
        for (size_t k = 0; k < res.size(); k++)
            if (first[k] >= 0) pc_->rectsets[*w.keys[k]] = res[k].rects;
        for (const auto &o : w.ops) {
            const Res &r = res[size_t(o.key)];
            if (!r.rects) continue;
            auto &so = pc_->samp[size_t(o.node)].ops[o.op];
            so.rectset = true;
            so.rects = *r.rects;
            const auto &fo = w.ops[size_t(first[size_t(o.key)])];
            const auto &f = pc_->samp[size_t(fo.node)].ops[fo.op];
            const bool same = f.p.bbox.x0 == so.p.bbox.x0 && f.p.bbox.y0 == so.p.bbox.y0 && f.p.bbox.x1 == so.p.bbox.x1 && f.p.bbox.y1 == so.p.bbox.y1;
            so.hole = same ? r.hole : rectset_hole(so.rects, so.p.bbox);
        }
        for (size_t i = w.first; i < pc_->samp.size(); i++) {
            auto &n = pc_->samp[i];
            for (auto &so : n.ops)
                if (!so.rect && !so.rectset) convex_halfplanes(so);
            n.hot.reserve(n.ops.size());
            for (const auto &so : n.ops)
                n.hot.push_back({so.p.bbox, so.hole, so.rects.data(), &so, {so.col[0], so.col[1], so.col[2], 1.f}, so.child, u32(so.rects.size()),
                                 so.rect ? PatternCtx::SampHot::RectOp : so.rectset ? PatternCtx::SampHot::RectSet : PatternCtx::SampHot::Poly});
            for (auto &h : n.hot) {
                if (h.kind == PatternCtx::SampHot::Poly && !h.op->hp.empty()) h.nhp = u32(h.op->hp_box.size());
                h.ub = h.kind == PatternCtx::SampHot::RectSet ? Rect::none() : h.b;
                if (h.kind == PatternCtx::SampHot::RectSet)
                    for (u32 r = 0; r < h.nrects; r++) {
                        h.ub.x0 = std::min(h.ub.x0, h.rects[r].x0); h.ub.y0 = std::min(h.ub.y0, h.rects[r].y0);
                        h.ub.x1 = std::max(h.ub.x1, h.rects[r].x1); h.ub.y1 = std::max(h.ub.y1, h.rects[r].y1);
                    }
            }
        }
    }
    int samp_compile_node(const Obj &pat, int depth) {
        if (!pat.is(Kind::Stream) || depth > 128) return -1;
        u64 key = pat.u;
        if (auto it = pc_->samp_idx.find(key); it != pc_->samp_idx.end()) return it->second;
        pc_->samp_idx[key] = -1;  // provisional: a cycle stays outside the model
        PatInfo pi;
        auto okr = pattern_info(pat, pi);
        if (!okr || !*okr || pi.uncol) return -1;
        const double eps = 1e-9 * std::max(pi.xstep, pi.ystep);
        if (std::fabs(pi.bbox[2] - pi.bbox[0] - pi.xstep) > eps || std::fabs(pi.bbox[3] - pi.bbox[1] - pi.ystep) > eps) return -1;
        Mat pm;
        auto mo = doc_.get(pat, st_.intern("Matrix"));
        if (mo && mo->is(Kind::Array) && mo->a == 6) {
            auto a = st_.array(*mo);
            for (int i = 0; i < 6; i++) if (!a[size_t(i)].is_num()) return -1;
            pm = {a[0].num(), a[1].num(), a[2].num(), a[3].num(), a[4].num(), a[5].num()};
        }
        Mat inv;
        if (!pm.invert(&inv) || !(pm.expansion() > 0)) return -1;
        std::vector<u8> bytes;
        if (auto it = pc_->samp_data.find(pi.obj.u); it != pc_->samp_data.end()) {
            bytes = std::move(it->second);
            pc_->samp_data.erase(it);
        } else {
            auto data = doc_.stream_data(pi.obj);
            if (!data) return -1;
            bytes = std::move(*data);
        }
        auto rr = doc_.resolve(pi.res);
        if (!rr) return -1;
        std::vector<RecOp> ops;
        {
            Interp sub(doc_, cv_, pc_, Mat{});
            sub.rec_ = &ops;
            sub.gs_.push_back(GState{});
            auto r = sub.run(Bytes{bytes.data(), bytes.size()}, *rr, 1);
            if (!r || sub.rec_bad_) return -1;
        }
        PatternCtx::SampNode n;
        n.bx0 = pi.bbox[0];
        n.by0 = pi.bbox[1];
        n.xs = pi.xstep;
        n.ys = pi.ystep;
        n.inv = inv;
        n.inv_ex = 1.0 / pm.expansion();
        n.ixs = 1.0 / n.xs;
        n.iys = 1.0 / n.ys;
        std::vector<std::pair<u32, int>> pend;  // (op, key) left to samp_finish
        for (RecOp &o : ops) {
            PatternCtx::SampOp so;
            so.p = std::move(o.p);
            so.eo = o.eo;
            for (size_t sp = 0; sp < so.p.starts.size(); sp++) {
                size_t a0 = so.p.starts[sp], b0 = sp + 1 < so.p.starts.size() ? so.p.starts[sp + 1] : so.p.pts.size();
                Rect r = Rect::none();
                for (size_t i = a0; i < b0; i++) r.add(so.p.pts[i]);
                so.sub_bb.push_back(r);
            }
            // A union whose boundary runs along its vertex coordinates (a stroked rectangle: segment quads plus
            // join triangles filling the square corners) is turned into rectangles: every cell of the grid of
            // those coordinates must be wholly in or out (centre and four inset corners agree), else keep it.
            std::string rs_key;
            if (so.p.subpaths() > 1 && so.p.pts.size() <= 256) {
                rs_key.assign(reinterpret_cast<const char *>(so.p.pts.data()), so.p.pts.size() * sizeof(Pt));
                rs_key.append(reinterpret_cast<const char *>(so.p.starts.data()), so.p.starts.size() * sizeof(so.p.starts[0]));
                rs_key.push_back(char(so.eo));
                if (auto it = pc_->rectsets.find(rs_key); it != pc_->rectsets.end()) {
                    if (it->second) {
                        so.rectset = true;
                        so.rects = *it->second;
                    }
                    rs_key.clear();  // done
                }
            }
            if (!rs_key.empty()) {  // converted at the end of the compile (samp_finish)
                auto [it, fresh] = rs_work_->key_idx.try_emplace(rs_key, int(rs_work_->keys.size()));
                if (fresh) rs_work_->keys.push_back(&it->first);
                pend.push_back({u32(n.ops.size()), it->second});
            }
            if (so.rectset) so.hole = rectset_hole(so.rects, so.p.bbox);
            // One axis-aligned rectangle: the bbox test alone is exact (half-open edges as poly_inside).
            if (so.p.subpaths() == 1 && (so.p.pts.size() == 4 || (so.p.pts.size() == 5 && so.p.pts[4].x == so.p.pts[0].x && so.p.pts[4].y == so.p.pts[0].y))) {
                bool r = true;
                for (size_t i = 0; i < 4; i++) {
                    const Pt a0 = so.p.pts[i], a1 = so.p.pts[(i + 1) % 4];
                    if (a0.x != a1.x && a0.y != a1.y) r = false;
                }
                so.rect = r;
            }
            std::copy(o.col, o.col + 3, so.col);
            if (o.is_pat) {
                so.child = samp_compile(o.pat, depth + 1);
                if (so.child < 0) return -1;
            }
            n.ops.push_back(std::move(so));
        }
        int idx = int(pc_->samp.size());
        pc_->samp.push_back(std::move(n));
        pc_->samp_idx[key] = idx;
        for (const auto &[oi, k] : pend) rs_work_->ops.push_back({idx, oi, k});
        return idx;
    }
    // Before compiling a pattern tree: the tiling patterns its cells name (Resources → Pattern, transitively) are
    // decoded together on the workers instead of one after another as the compile reaches them (babel's zoom:
    // 83 small streams, a few hundred µs). The same bytes stream_data gives (same filters and cap); not for
    // encrypted files. Anything not found here is decoded by samp_compile as before. PARROCHA_NOPATPREFETCH=1: off.
    void samp_prefetch(const Obj &root) {
        static const bool off = getenv("PARROCHA_NOPATPREFETCH") != nullptr;
        if (off || doc_.encrypted() || !Pool::get().idle()) return;
        const u32 k_res = st_.intern("Resources"), k_pat = st_.intern("Pattern"), k_pt = st_.intern("PatternType");
        std::vector<Obj> todo{root}, found;
        std::unordered_set<u64> seen{root.u};
        u64 raw_total = 0;
        while (!todo.empty() && found.size() < 4096) {
            const Obj p = todo.back();
            todo.pop_back();
            if (!pc_->samp_idx.count(p.u) && !pc_->samp_data.count(p.u)) {
                raw_total += st_.stream(p).length;
                found.push_back(p);
            }
            auto res = doc_.get(p, k_res);
            if (!res || !res->is(Kind::Dict)) continue;
            auto pd = doc_.get(*res, k_pat);
            if (!pd || !pd->is(Kind::Dict)) continue;
            for (const DictEntry &e : dict_copy(*pd)) {
                auto v = doc_.resolve(e.val);
                if (!v || !v->is(Kind::Stream) || seen.count(v->u)) continue;
                auto pt = doc_.get(*v, k_pt);
                if (!pt || !pt->is(Kind::Int) || pt->i != 1) continue;
                seen.insert(v->u);
                todo.push_back(*v);
            }
        }
        if (found.size() < 4 || raw_total > (u64(16) << 20)) return;
        struct Item { Bytes raw; std::vector<FilterSpec> specs; std::optional<std::vector<u8>> out; };
        std::vector<Item> items(found.size());
        for (size_t i = 0; i < found.size(); i++) {
            auto sp = doc_.filter_specs(found[i]);
            if (!sp) { items[i].raw = Bytes{nullptr, 0}; continue; }
            const StreamInfo &si = st_.stream(found[i]);
            items[i].raw = doc_.file().sub(size_t(si.offset), size_t(si.length));
            items[i].specs = std::move(*sp);
        }
        const u64 cap = doc_.max_stream_bytes();
        Pool::get().parallel_for(int(items.size()), [&](int i) {
            Item &it = items[size_t(i)];
            if (!it.raw.p) return;
            // Inflated into this worker's buffer (its pages stay mapped from one stream to the next), then copied.
            thread_local std::vector<u8> buf;
            auto r = decode_filters(it.raw, it.specs, cap, false, &buf);
            if (!r) return;
            it.out.emplace(r->begin(), r->end());
            if (r->capacity() <= (size_t(1) << 22)) buf = std::move(*r);
        });
        for (size_t i = 0; i < found.size(); i++)
            if (items[i].out) pc_->samp_data.emplace(found[i].u, std::move(*items[i].out));
    }
    // The largest cell of the grid of the rectangles' edges (within `bb`) that no rectangle covers: every rectangle
    // edge is a grid line, so each cell is wholly in one rectangle or in none, and a point or box inside the hole
    // (half-open) is in none and touches none. A stroked frame's hole is its whole inside, where most samples
    // land: one test instead of one per rectangle.
    static Rect rectset_hole(const std::vector<Rect> &rs, const Rect &bb) {
        std::vector<double> gx{bb.x0, bb.x1}, gy{bb.y0, bb.y1};
        for (const Rect &r : rs) { gx.push_back(r.x0); gx.push_back(r.x1); gy.push_back(r.y0); gy.push_back(r.y1); }
        std::sort(gx.begin(), gx.end()); gx.erase(std::unique(gx.begin(), gx.end()), gx.end());
        std::sort(gy.begin(), gy.end()); gy.erase(std::unique(gy.begin(), gy.end()), gy.end());
        Rect best{0, 0, 0, 0};
        if (gx.size() * gy.size() * rs.size() > 20000) return best;  // a hint only: not worth a long search
        double best_a = 0;
        for (size_t j = 0; j + 1 < gy.size(); j++)
            for (size_t i = 0; i + 1 < gx.size(); i++) {
                const Rect c{gx[i], gy[j], gx[i + 1], gy[j + 1]};
                const double a = (c.x1 - c.x0) * (c.y1 - c.y0);
                if (!(a > best_a)) continue;
                bool hit = false;
                for (const Rect &r : rs)
                    if (c.x0 < r.x1 && r.x0 < c.x1 && c.y0 < r.y1 && r.y0 < c.y1) { hit = true; break; }
                if (!hit) { best = c; best_a = a; }
            }
        return best;
    }
    // Below this many device pixels a nested cell is its mean colour (the threshold of referencia.py's babel,
    // 0.6 cells per pixel, as kret, BoquitaPDF, Quijote and PDFinitivo also use).
    static double samp_lod() { return g_samp_lod; }
    // floor(a / s), bit for bit, through a multiply by is = 1/s: the two can only disagree when the quotient is
    // within rounding of an integer, and there the division is done.
    static double cell_floor(double a, double s, double is) {
        const double q = a * is, f = std::floor(q);
        if (q - f > 1e-9 && f + 1 - q > 1e-9) return f;
        return std::floor(a / s);
    }
    // Premultiplied colour at (x, y) in node n's pattern space; `pix` is a device pixel in those units.
    void samp_at(int n, double x, double y, double pix, int depth, float out[4]) const {
        const auto &N = pc_->samp[size_t(n)];
        double u = x - N.bx0, v = y - N.by0;
        u = u - cell_floor(u, N.xs, N.ixs) * N.xs + N.bx0;
        v = v - cell_floor(v, N.ys, N.iys) * N.ys + N.by0;
        float acc[4] = {0, 0, 0, 0};
        for (size_t k = N.ops.size(); k-- > 0;) {
            const auto &o = N.ops[k];
            const Rect &b = o.p.bbox;
            if (o.rect) {
                if (u < b.x0 || u >= b.x1 || v < b.y0 || v >= b.y1) continue;
            } else if (o.rectset) {
                if (u < b.x0 || u > b.x1 || v < b.y0 || v > b.y1) continue;
                bool in = false;
                for (const Rect &r : o.rects)
                    if (u >= r.x0 && u < r.x1 && v >= r.y0 && v < r.y1) { in = true; break; }
                if (!in) continue;
            } else if (u < b.x0 || u > b.x1 || v < b.y0 || v > b.y1 || !poly_inside(o.p, u, v, o.eo, &o.sub_bb)) continue;
            float l[4];
            if (o.child < 0) {
                l[0] = o.col[0]; l[1] = o.col[1]; l[2] = o.col[2]; l[3] = 1;
            } else {
                const auto &C = pc_->samp[size_t(o.child)];
                double cpix = pix * C.inv_ex;
                if (depth > 96 || !(std::max(C.xs, C.ys) >= samp_lod() * cpix)) {
                    for (int i = 0; i < 4; i++) l[i] = C.avg[size_t(i)];
                } else {
                    Pt q = C.inv.apply({u, v});
                    samp_at(o.child, q.x, q.y, cpix, depth + 1, l);
                }
            }
            float r = 1.f - acc[3];
            for (int i = 0; i < 4; i++) acc[i] += r * l[i];
            if (acc[3] >= 0.99999f) break;
        }
        for (int i = 0; i < 4; i++) out[i] = acc[i];
    }
    // Whether the quad q (a pixel footprint in node n's space) lies in a single cell, inside one rectangle op
    // with no op above it touching the quad: then every sample in it has the same colour, returned in `out`
    // (the same value the 16 samples would average to). False when that cannot be shown cheaply.
    struct SampStart { int node; Mat m; double pix; };  // where samples of a footprint can start
    // The descents samp_uniform made (cell offset and child per level): the start of the samples is composed
    // from them only when the footprint turns out not uniform.
    struct SampPath {
        int n = 0;
        struct Level { double sx, sy; int child; double cpix; } lv[100];
        SampStart start(int node, Mat m, double pix, const PatternCtx &pc) const {
            for (int i = 0; i < n; i++) {
                m = m.then(Mat{1, 0, 0, 1, -lv[i].sx, -lv[i].sy}).then(pc.samp[size_t(lv[i].child)].inv);
                node = lv[i].child;
                pix = lv[i].cpix;
            }
            return SampStart{node, m, pix};
        }
    };
    bool samp_uniform(int n, const Pt q0[4], double pix, int depth, float out[4], SampPath *st, double lod) const {
        const auto &N = pc_->samp[size_t(n)];
        double sx = cell_floor(q0[0].x - N.bx0, N.xs, N.ixs) * N.xs, sy = cell_floor(q0[0].y - N.by0, N.ys, N.iys) * N.ys;
        Pt q[4];
        double x0 = 1e300, y0 = 1e300, x1 = -1e300, y1 = -1e300;
        for (int i = 0; i < 4; i++) {
            q[i] = {q0[i].x - sx, q0[i].y - sy};
            x0 = std::min(x0, q[i].x); x1 = std::max(x1, q[i].x);
            y0 = std::min(y0, q[i].y); y1 = std::max(y1, q[i].y);
        }
        if (!(x0 >= N.bx0 && x1 < N.bx0 + N.xs && y0 >= N.by0 && y1 < N.by0 + N.ys)) return false;
        for (size_t k = N.ops.size(); k-- > 0;) {
            const auto &o = N.ops[k];
            const Rect &b = o.p.bbox;
            if (x1 < b.x0 || x0 >= b.x1 || y1 < b.y0 || y0 >= b.y1) continue;  // misses this op entirely
            if (o.rectset) {
                bool inside = false, touch = false;
                for (const Rect &r : o.rects) {
                    if (x0 >= r.x0 && x1 < r.x1 && y0 >= r.y0 && y1 < r.y1) { inside = true; break; }
                    if (!(x1 < r.x0 || x0 >= r.x1 || y1 < r.y0 || y0 >= r.y1)) touch = true;
                }
                if (!inside) {
                    if (touch) return false;
                    continue;
                }
                if (o.child < 0) {
                    out[0] = o.col[0]; out[1] = o.col[1]; out[2] = o.col[2]; out[3] = 1;
                    return true;
                }
                return false;  // a pattern-filled rectangle set: leave it to the samples
            }
            if (!o.rect) {
                bool touch = false;  // does any subpath's box touch the quad's box?
                for (const Rect &r : o.sub_bb)
                    if (!(x1 < r.x0 || x0 > r.x1 || y1 < r.y0 || y0 > r.y1)) { touch = true; break; }
                if (!touch) continue;
                return false;
            }
            if (!(x0 >= b.x0 && x1 < b.x1 && y0 >= b.y0 && y1 < b.y1)) return false;  // partly covered
            if (o.child < 0) {
                out[0] = o.col[0]; out[1] = o.col[1]; out[2] = o.col[2]; out[3] = 1;
                return true;
            }
            const auto &C = pc_->samp[size_t(o.child)];
            double cpix = pix * C.inv_ex;
            if (depth > 96 || !(std::max(C.xs, C.ys) >= lod * cpix)) {
                for (int i = 0; i < 4; i++) out[i] = C.avg[size_t(i)];
                if (out[3] < 0.99999f) return false;  // a see-through child: the ops below show
                return true;
            }
            Pt cq[4];
            for (int i = 0; i < 4; i++) cq[i] = C.inv.apply(q[i]);
            // Every sample of the footprint lands in this child, inside this cell: they can start from there.
            if (st && st->n < 100) st->lv[st->n++] = {sx, sy, o.child, cpix};
            if (!samp_uniform(o.child, cq, cpix, depth + 1, out, st, lod) || out[3] < 0.99999f) return false;
            return true;
        }
        out[0] = out[1] = out[2] = out[3] = 0;  // no op here: transparent
        return true;
    }

#ifdef __AVX2__
    // samp_at and samp_uniform over four points at once: the same operations in the same order on every lane (the
    // build has no FMA contraction), so the same bits. The scalar versions above are the reference.
    static __m256d affine4(double a, double c, double e, __m256d x, __m256d y) {
        return _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(_mm256_set1_pd(a), x), _mm256_mul_pd(_mm256_set1_pd(c), y)), _mm256_set1_pd(e));
    }
    static __m256d cell_floor4(__m256d a, double s, double is) {
        const __m256d q = _mm256_mul_pd(a, _mm256_set1_pd(is)), f = _mm256_floor_pd(q), eps = _mm256_set1_pd(1e-9);
        const __m256d sure = _mm256_and_pd(_mm256_cmp_pd(_mm256_sub_pd(q, f), eps, _CMP_GT_OQ),
                                           _mm256_cmp_pd(_mm256_sub_pd(_mm256_add_pd(f, _mm256_set1_pd(1)), q), eps, _CMP_GT_OQ));
        if (_mm256_movemask_pd(sure) == 15) return f;
        return _mm256_blendv_pd(_mm256_floor_pd(_mm256_div_pd(a, _mm256_set1_pd(s))), f, sure);
    }
    // Lanes with (u, v) in r, half-open.
    static int in_rect4(const Rect &r, __m256d u, __m256d v) {
        const __m256d x = _mm256_and_pd(_mm256_cmp_pd(u, _mm256_set1_pd(r.x0), _CMP_GE_OQ), _mm256_cmp_pd(u, _mm256_set1_pd(r.x1), _CMP_LT_OQ));
        const __m256d y = _mm256_and_pd(_mm256_cmp_pd(v, _mm256_set1_pd(r.y0), _CMP_GE_OQ), _mm256_cmp_pd(v, _mm256_set1_pd(r.y1), _CMP_LT_OQ));
        return _mm256_movemask_pd(_mm256_and_pd(x, y));
    }
    // samp_at for the lanes of `live`; the other lanes of `out` are not written.
    void samp_at4(int n, __m256d x, __m256d y, double pix, int depth, int live, __m128 out[4]) const {
        const auto &N = pc_->samp[size_t(n)];
        const __m256d bx = _mm256_set1_pd(N.bx0), by = _mm256_set1_pd(N.by0);
        __m256d u = _mm256_sub_pd(x, bx), v = _mm256_sub_pd(y, by);
        u = _mm256_add_pd(_mm256_sub_pd(u, _mm256_mul_pd(cell_floor4(u, N.xs, N.ixs), _mm256_set1_pd(N.xs))), bx);
        v = _mm256_add_pd(_mm256_sub_pd(v, _mm256_mul_pd(cell_floor4(v, N.ys, N.iys), _mm256_set1_pd(N.ys))), by);
        __m128 acc[4] = {_mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps()};
        const int all = live;
        alignas(32) double us[4], vs[4];
        bool stored = false;
        for (size_t k = N.hot.size(); k-- > 0 && live;) {
            const auto &o = N.hot[k];
            int in = 0;
            if (o.kind == PatternCtx::SampHot::RectOp) {
                in = in_rect4(o.b, u, v) & live;
            } else if (o.kind == PatternCtx::SampHot::RectSet) {
                // The rectangles lie in the bbox and miss the hole: only lanes in the one and out of the other can
                // be in a rectangle.
                const int cand = in_rect4(o.b, u, v) & ~in_rect4(o.hole, u, v) & live;
                for (u32 r = 0; r < o.nrects && (in & cand) != cand; r++) in |= in_rect4(o.rects[r], u, v);
                in &= cand;
            } else {
                if (!stored) { _mm256_store_pd(us, u); _mm256_store_pd(vs, v); stored = true; }
                for (int i = 0; i < 4; i++)
                    if ((live >> i & 1) && !(us[i] < o.b.x0 || us[i] > o.b.x1 || vs[i] < o.b.y0 || vs[i] > o.b.y1) &&
                        poly_inside(o.op->p, us[i], vs[i], o.op->eo, &o.op->sub_bb)) in |= 1 << i;
            }
            if (!in) continue;
            __m128 l[4];
            if (o.child < 0) {
                l[0] = l[1] = l[2] = l[3] = _mm_loadu_ps(o.col);
            } else {
                const auto &C = pc_->samp[size_t(o.child)];
                const double cpix = pix * C.inv_ex;
                if (depth > 96 || !(std::max(C.xs, C.ys) >= samp_lod() * cpix)) l[0] = l[1] = l[2] = l[3] = _mm_loadu_ps(C.avg.data());
                else samp_at4(o.child, affine4(C.inv.a, C.inv.c, C.inv.e, u, v), affine4(C.inv.b, C.inv.d, C.inv.f, u, v), cpix, depth + 1, in, l);
            }
            for (; in; in &= in - 1) {
                const int i = std::countr_zero(unsigned(in));
                const __m128 r = _mm_sub_ps(_mm_set1_ps(1.f), _mm_shuffle_ps(acc[i], acc[i], 0xFF));
                acc[i] = _mm_add_ps(acc[i], _mm_mul_ps(r, l[i]));
                if (_mm_cvtss_f32(_mm_shuffle_ps(acc[i], acc[i], 0xFF)) >= 0.99999f) live &= ~(1 << i);
            }
        }
        for (int i = 0; i < 4; i++)
            if (all >> i & 1) out[i] = acc[i];
    }
    // samp_uniform with the quad's corners in the lanes of qx, qy: the same steps, the descent as a loop.
    // `lod`: the cell size in pixels below which a child is its mean (samp_lod, or samp_cut for the box filter).
    bool samp_uniform4(int n, __m256d qx, __m256d qy, double pix, int depth, float out[4], SampPath *st, double lod) const {
        auto lt = [](__m256d p, const double *r) { return _mm256_movemask_pd(_mm256_cmp_pd(p, _mm256_loadu_pd(r), _CMP_LT_OQ)); };
        // A result inside a child counts only if opaque (else the ops below it show); at the first level it stands.
        bool nested = false;
        for (;;) {
            const auto &N = pc_->samp[size_t(n)];
            const double sx = cell_floor(_mm256_cvtsd_f64(qx) - N.bx0, N.xs, N.ixs) * N.xs, sy = cell_floor(_mm256_cvtsd_f64(qy) - N.by0, N.ys, N.iys) * N.ys;
            qx = _mm256_sub_pd(qx, _mm256_set1_pd(sx));
            qy = _mm256_sub_pd(qy, _mm256_set1_pd(sy));
            // {x0, y0}, {x1, y1}: the quad's box.
            const __m256d a = _mm256_unpacklo_pd(qx, qy), b = _mm256_unpackhi_pd(qx, qy);
            const __m256d mn = _mm256_min_pd(a, b), mx = _mm256_max_pd(a, b);
            const __m128d lo = _mm_min_pd(_mm256_castpd256_pd128(mn), _mm256_extractf128_pd(mn, 1));
            const __m128d hi = _mm_max_pd(_mm256_castpd256_pd128(mx), _mm256_extractf128_pd(mx, 1));
            const __m256d lohi = _mm256_set_m128d(hi, lo), hilo = _mm256_set_m128d(lo, hi);
            // Against a box {x0, y0, x1, y1}: low corner >= its low and high corner < its high: inside; the high
            // corner >= its low and the low corner < its high: they touch.
            const Rect cell{N.bx0, N.by0, N.bx0 + N.xs, N.by0 + N.ys};
            if (lt(lohi, &cell.x0) != 0xC) return false;
            const PatternCtx::SampHot *o = nullptr;
            for (size_t k = N.hot.size(); k-- > 0;) {
                const auto &h = N.hot[k];
                if (lt(hilo, &h.b.x0) != 0xC) continue;  // misses this op entirely
                if (h.kind == PatternCtx::SampHot::RectSet) {
                    if (lt(lohi, &h.hole.x0) == 0xC) continue;  // inside the hole: touches no rectangle
                    // The rectangles are disjoint (runs of a grid): a quad touching one it is not inside is inside none.
                    u32 r = 0;
                    while (r < h.nrects && lt(hilo, &h.rects[r].x0) != 0xC) r++;
                    if (r == h.nrects) continue;
                    if (lt(lohi, &h.rects[r].x0) != 0xC) return false;
                    if (h.child >= 0) return false;  // a pattern-filled rectangle set: leave it to the samples
                    _mm_storeu_ps(out, _mm_loadu_ps(h.col));
                    return true;
                }
                if (h.kind == PatternCtx::SampHot::Poly) {
                    const double x0 = _mm_cvtsd_f64(lo), y0 = _mm_cvtsd_f64(_mm_unpackhi_pd(lo, lo)), x1 = _mm_cvtsd_f64(hi), y1 = _mm_cvtsd_f64(_mm_unpackhi_pd(hi, hi));
                    for (const Rect &r : h.op->sub_bb)
                        if (!(x1 < r.x0 || x0 > r.x1 || y1 < r.y0 || y0 > r.y1)) return false;
                    continue;
                }
                if (lt(lohi, &h.b.x0) != 0xC) return false;  // partly covered
                o = &h;
                break;
            }
            if (!o) {
                _mm_storeu_ps(out, _mm_setzero_ps());  // no op here: transparent
                return !nested;
            }
            if (o->child < 0) {
                _mm_storeu_ps(out, _mm_loadu_ps(o->col));
                return true;
            }
            const auto &C = pc_->samp[size_t(o->child)];
            const double cpix = pix * C.inv_ex;
            if (depth > 96 || !(std::max(C.xs, C.ys) >= lod * cpix)) {
                _mm_storeu_ps(out, _mm_loadu_ps(C.avg.data()));
                return !(out[3] < 0.99999f);  // else a see-through child: the ops below show
            }
            if (st && st->n < 100) st->lv[st->n++] = {sx, sy, o->child, cpix};
            const __m256d cx = affine4(C.inv.a, C.inv.c, C.inv.e, qx, qy), cy = affine4(C.inv.b, C.inv.d, C.inv.f, qx, qy);
            qx = cx;
            qy = cy;
            n = o->child;
            pix = cpix;
            depth++;
            nested = true;
        }
    }
#endif

    // Mean colour of every node reachable from n, children first (a 128×128 grid over the cell, with the
    // children as their means: exact up to the grid's edge quantisation).
    void samp_means(int n) {
        auto &N = pc_->samp[size_t(n)];
        if (N.state) return;
        N.state = 1;
        for (size_t k = 0; k < pc_->samp[size_t(n)].ops.size(); k++) {
            int c = pc_->samp[size_t(n)].ops[k].child;
            if (c >= 0) samp_means(c);
        }
        const auto &M = pc_->samp[size_t(n)];
        // All rectangles: exact mean on the grid of their edges (each grid cell takes the topmost op).
        {
            // Few vertices: sample the centre of each cell of the grid of their coordinates, weighted by its area.
            // Exact for rectilinear shapes (coverage is constant in each grid cell), including stroked
            // rectangles, whose miter joins are triangles that fill the square corner; close for the rest.
            bool all_rect = true;
            std::vector<double> xs{M.bx0, M.bx0 + M.xs}, ys{M.by0, M.by0 + M.ys};
            size_t npts = 0;
            for (const auto &o : M.ops) {
                for (size_t sp = 0; sp < o.p.starts.size() && all_rect; sp++) {
                    size_t a0 = o.p.starts[sp], b0 = sp + 1 < o.p.starts.size() ? o.p.starts[sp + 1] : o.p.pts.size();
                    for (size_t i = a0; i < b0; i++) {
                        const Pt p0 = o.p.pts[i], p1 = o.p.pts[i + 1 < b0 ? i + 1 : a0];
                        (void)p0; (void)p1;  // stroker joins are triangles whose union is the square corner: keep
                    }
                }
                if (!all_rect) break;
                for (const Pt &q : o.p.pts) {
                    xs.push_back(std::clamp(q.x, M.bx0, M.bx0 + M.xs));
                    ys.push_back(std::clamp(q.y, M.by0, M.by0 + M.ys));
                }
                npts += o.p.pts.size();
            }
            if (all_rect && npts <= 512) {
                std::sort(xs.begin(), xs.end()); xs.erase(std::unique(xs.begin(), xs.end()), xs.end());
                std::sort(ys.begin(), ys.end()); ys.erase(std::unique(ys.begin(), ys.end()), ys.end());
                double acc[4] = {0, 0, 0, 0};
                for (size_t j = 0; j + 1 < ys.size(); j++)
                    for (size_t i = 0; i + 1 < xs.size(); i++) {
                        double cx = (xs[i] + xs[i + 1]) / 2, cy = (ys[j] + ys[j + 1]) / 2;
                        double ar = (xs[i + 1] - xs[i]) * (ys[j + 1] - ys[j]);
                        float l[4];
                        samp_at(n, cx, cy, 1e300, 0, l);  // children as their means
                        for (int k = 0; k < 4; k++) acc[k] += ar * l[k];
                    }
                auto &W = pc_->samp[size_t(n)];
                const double area = M.xs * M.ys;
                for (int k = 0; k < 4; k++) W.avg[size_t(k)] = float(acc[k] / area);
                W.state = 2;
                return;
            }
        }
        const int G = 128;
        double acc[4] = {0, 0, 0, 0};
        for (int j = 0; j < G; j++)
            for (int i = 0; i < G; i++) {
                float l[4];
                samp_at(n, M.bx0 + (i + 0.5) * M.xs / G, M.by0 + (j + 0.5) * M.ys / G, 1e300, 0, l);
                for (int k = 0; k < 4; k++) acc[k] += l[k];
            }
        auto &W = pc_->samp[size_t(n)];
        for (int k = 0; k < 4; k++) W.avg[size_t(k)] = float(acc[k] / (double(G) * G));
        W.state = 2;
    }
    // Box filter of a pixel: the exact area-weighted colour of the pattern over the pixel's footprint, instead of
    // 16 point samples (whose noise is most of the error on fine nested patterns). The footprint, a convex
    // polygon, is cut by the cells it spans and, op by op from the top, into the part inside each rectangle and
    // the convex pieces left outside; a solid op adds colour × area, a child pattern its mean × area when the
    // piece covers whole child cells or the child's cells are below `samp_cut` px, else the child is integrated
    // the same way over the piece; cells below the sampler's level of detail (samp_lod) are integrated from their
    // summed-area table (samp_sat) over horizontal strips of the piece (samp_sat_poly). A polygon op made of
    // convex subpaths whose boxes do not overlap cuts the pieces along its sides (convex_halfplanes); other
    // polygon ops and see-through children are left to the samples (false). PARROCHA_NOSAMPAREA turns the
    // filter off.
    struct APoly {
        static constexpr int CAP = 24;  // each cut by an axis line adds at most one corner
        int n = 0;
        double x[CAP], y[CAP];
        APoly() = default;
        APoly(const APoly &o) : n(o.n) { std::copy(o.x, o.x + n, x); std::copy(o.y, o.y + n, y); }
        APoly &operator=(const APoly &o) {
            n = o.n;
            std::copy(o.x, o.x + n, x);
            std::copy(o.y, o.y + n, y);
            return *this;
        }
        double area() const {
            double s = 0;
            for (int i = 0, j = n - 1; i < n; j = i++) s += (x[j] + x[i]) * (y[j] - y[i]);
            return std::fabs(s) / 2;
        }
        Rect box() const {
            Rect r = Rect::none();
            for (int i = 0; i < n; i++) r.add({x[i], y[i]});
            return r;
        }
    };
    // Set when a polygon outgrew APoly::CAP (the pixel then falls back to the samples).
    static bool &apoly_over() {
        thread_local bool f = false;
        return f;
    }
    // The part of `a` with coordinate `axis` (0 x, 1 y) >= v (keep_ge) or <= v.
    static void aclip(const APoly &a, int axis, double v, bool keep_ge, APoly *out) {
        out->n = 0;
        const double *c = axis ? a.y : a.x;
        for (int i = 0, j = a.n - 1; i < a.n; j = i++) {
            const bool in_i = keep_ge ? c[i] >= v : c[i] <= v, in_j = keep_ge ? c[j] >= v : c[j] <= v;
            if (in_i != in_j && out->n == APoly::CAP) apoly_over() = true;
            if (in_i != in_j && out->n < APoly::CAP) {
                const double t = (v - c[j]) / (c[i] - c[j]);
                const double px = a.x[j] + t * (a.x[i] - a.x[j]), py = a.y[j] + t * (a.y[i] - a.y[j]);
                out->x[out->n] = axis ? px : v;  // on the line exactly
                out->y[out->n] = axis ? v : py;
                out->n++;
            }
            if (in_i && out->n == APoly::CAP) apoly_over() = true;
            if (in_i && out->n < APoly::CAP) { out->x[out->n] = a.x[i]; out->y[out->n] = a.y[i]; out->n++; }
        }
        if (out->n < 3) out->n = 0;
    }
    // The part of `a` where h[0] x + h[1] y >= h[2] (keep_in) or <= h[2].
    static void hclip(const APoly &a, const std::array<double, 3> &h, bool keep_in, APoly *out) {
        out->n = 0;
        double f[APoly::CAP];
        for (int i = 0; i < a.n; i++) f[i] = h[0] * a.x[i] + h[1] * a.y[i] - h[2];
        for (int i = 0, j = a.n - 1; i < a.n; j = i++) {
            const bool in_i = keep_in ? f[i] >= 0 : f[i] <= 0, in_j = keep_in ? f[j] >= 0 : f[j] <= 0;
            if (in_i != in_j) {
                if (out->n == APoly::CAP) { apoly_over() = true; break; }
                const double t = f[j] / (f[j] - f[i]);
                out->x[out->n] = a.x[j] + t * (a.x[i] - a.x[j]);
                out->y[out->n] = a.y[j] + t * (a.y[i] - a.y[j]);
                out->n++;
            }
            if (in_i) {
                if (out->n == APoly::CAP) { apoly_over() = true; break; }
                out->x[out->n] = a.x[i];
                out->y[out->n] = a.y[i];
                out->n++;
            }
        }
        if (out->n < 3) out->n = 0;
    }
    // A polygon op made of convex subpaths whose boxes do not overlap (their insides then do not either, and
    // either rule gives their union): the half-planes of each, for the box filter. PARROCHA_NOAREAPOLY=1: none
    // (pixels meeting a polygon op fall back to the samples).
    static void convex_halfplanes(PatternCtx::SampOp &so) {
        static const bool off = getenv("PARROCHA_NOAREAPOLY") != nullptr;
        so.hp.clear();
        so.hp_off.clear();
        so.hp_box.clear();
        const size_t ns = so.p.subpaths();
        if (off || ns == 0 || ns > 64) return;
        auto fail = [&] { so.hp.clear(); so.hp_off.clear(); so.hp_box.clear(); };
        std::vector<Pt> v;
        so.hp_off.push_back(0);
        for (size_t k = 0; k < ns; k++) {
            auto pts = so.p.sub(k);
            v.clear();
            for (const Pt &q : pts)
                if (v.empty() || q.x != v.back().x || q.y != v.back().y) v.push_back(q);
            while (v.size() > 1 && v.back().x == v.front().x && v.back().y == v.front().y) v.pop_back();
            const size_t n = v.size();
            if (n > 4096) return fail();
            double area2 = 0;
            for (size_t i = 0; i < n; i++) area2 += v[i].x * v[(i + 1) % n].y - v[(i + 1) % n].x * v[i].y;
            if (!std::isfinite(area2)) return fail();
            if (n < 3 || area2 == 0) {  // no area: paints nothing with either rule (if it is straight)
                bool straight = true;
                for (size_t i = 2; i < n && straight; i++)
                    straight = (v[1].x - v[0].x) * (v[i].y - v[0].y) - (v[1].y - v[0].y) * (v[i].x - v[0].x) == 0;
                if (!straight) return fail();
                continue;
            }
            const double sg = area2 > 0 ? 1 : -1;
            // Convex: every turn the same way (or straight), and the edges go round once.
            double turn = 0;
            for (size_t i = 0; i < n; i++) {
                const Pt a = v[i], b = v[(i + 1) % n], c = v[(i + 2) % n];
                const double cr = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
                if (cr * sg < 0) return fail();
                turn += std::atan2(std::fabs(cr), (b.x - a.x) * (c.x - b.x) + (b.y - a.y) * (c.y - b.y));
            }
            if (!(std::fabs(turn - 2 * M_PI) < 1e-6)) return fail();
            Rect bb = Rect::none();
            for (const Pt &q : v) bb.add(q);
            for (const Rect &o : so.hp_box)
                if (bb.x0 < o.x1 && o.x0 < bb.x1 && bb.y0 < o.y1 && o.y0 < bb.y1) return fail();
            so.hp_box.push_back(bb);
            for (size_t i = 0; i < n; i++) {
                const Pt a = v[i], b = v[(i + 1) % n];
                const double A = -(b.y - a.y) * sg, B = (b.x - a.x) * sg;
                so.hp.push_back({A, B, A * a.x + B * a.y});
            }
            so.hp_off.push_back(u32(so.hp.size()));
        }
        if (so.hp_box.empty()) fail();
    }
    // A dictionary's entries, copied: resolving its values loads objects into the store, whose entry vector can
    // then move under a view of it.
    std::vector<DictEntry> dict_copy(const Obj &d) const {
        auto v = st_.dict(d);
        return {v.begin(), v.end()};
    }
    // A polygon's few vertex heights in order (insertion sort: a call to std::sort costs more at these sizes).
    static void sort_few(double *v, int n) {
        for (int i = 1; i < n; i++) {
            const double x = v[i];
            int j = i;
            for (; j > 0 && x < v[j - 1]; j--) v[j] = v[j - 1];
            v[j] = x;
        }
    }
    static double samp_cut() {
        static const double c = getenv("PARROCHA_SAMPCUT") ? atof(getenv("PARROCHA_SAMPCUT")) : 0.25;
        return c;
    }
    // Strips per polygon in samp_sat_poly. Each strip is the box of its width at mid-height: its slanted sides
    // are steps, most of what is left of the error on babel (p1 at 1008 px: 4 strips 0.41, 8 strips 0.28, 16
    // strips 0.24 from the reference, at +9 % of the page's CPU time). 8 (PARROCHA_SAMPSTRIPS) in the fills whose
    // filter cost is bounded (periodic or small, see box_filter); 4 (PARROCHA_SAMPFINESTRIPS) in the fills that
    // read fine tables and for the tables' cells, where 16 would cost a third more time (babel p2: 0.35 → 0.31).
    int samp_strips() const {
        static const int k = getenv("PARROCHA_SAMPSTRIPS") ? std::max(1, atoi(getenv("PARROCHA_SAMPSTRIPS"))) : 8;
        static const int kf = getenv("PARROCHA_SAMPFINESTRIPS") ? std::max(1, atoi(getenv("PARROCHA_SAMPFINESTRIPS"))) : 4;
        return fine_on_ || fine_building() ? kf : k;
    }
    // Set while this thread builds a fine table's cells (fine_prepare).
    static bool &fine_building() {
        thread_local bool b = false;
        return b;
    }
    // The table of node n, built on first use: the cell is cut along every rectangle edge into pieces of one
    // colour each (the topmost op at the piece's centre; children as their means), whose areas are spread over
    // the R×R grid. With polygon ops made of convex subpaths, each grid cell is the exact integral instead
    // (samp_area_cells, children as their means). Not for cells with other polygon ops or see-through children
    // (ok = false).
    const PatternCtx::SampSat *samp_sat(int n) const {
        auto &N = pc_->samp[size_t(n)];
        if (const auto *p = N.sat.p.load(std::memory_order_acquire)) return p;
        std::lock_guard<std::mutex> lk(pc_->sat_mu);
        if (const auto *p = N.sat.p.load(std::memory_order_acquire)) return p;
        constexpr int R = PatternCtx::SampSat::R;
        auto t = std::make_unique<PatternCtx::SampSat>();
        t->ok = true;
        const double X0 = N.bx0, Y0 = N.by0, X1 = N.bx0 + N.xs, Y1 = N.by0 + N.ys;
        std::vector<double> gx{X0, X1}, gy{Y0, Y1};
        bool by_cut = false;  // polygon ops made of convex subpaths: each grid cell from samp_area_cells
        for (const auto &o : N.hot) {
            if (o.kind == PatternCtx::SampHot::Poly) {
                if (o.nhp) by_cut = true;
                else t->ok = false;
            }
            if (o.child >= 0 && pc_->samp[size_t(o.child)].avg[3] < 0.99999f) t->ok = false;
            const Rect *rs = o.kind == PatternCtx::SampHot::RectSet ? o.rects : &o.b;
            const u32 nrs = o.kind == PatternCtx::SampHot::RectSet ? o.nrects : 1;
            for (u32 r = 0; r < nrs; r++) {
                gx.push_back(std::clamp(rs[r].x0, X0, X1)); gx.push_back(std::clamp(rs[r].x1, X0, X1));
                gy.push_back(std::clamp(rs[r].y0, Y0, Y1)); gy.push_back(std::clamp(rs[r].y1, Y0, Y1));
            }
        }
        std::sort(gx.begin(), gx.end()); gx.erase(std::unique(gx.begin(), gx.end()), gx.end());
        std::sort(gy.begin(), gy.end()); gy.erase(std::unique(gy.begin(), gy.end()), gy.end());
        if (!by_cut && gx.size() * gy.size() * N.hot.size() > 400000) t->ok = false;
        if (t->ok && by_cut) {
            // Each grid cell's exact integral, children as their means (depth past samp_area's limit), as the
            // pieces below take them.
            std::vector<double> cellv(size_t(R) * R * 4, 0.0);
            const double gw = N.xs / R, gh = N.ys / R;
            const bool over0 = apoly_over();
            apoly_over() = false;
            for (int q = 0; q < R && t->ok; q++)
                for (int p = 0; p < R && t->ok; p++) {
                    APoly P;
                    P.n = 4;
                    const double x0 = X0 + p * gw, x1 = p + 1 == R ? X1 : X0 + (p + 1) * gw;
                    const double y0 = Y0 + q * gh, y1 = q + 1 == R ? Y1 : Y0 + (q + 1) * gh;
                    P.x[0] = x0; P.y[0] = y0; P.x[1] = x1; P.y[1] = y0; P.x[2] = x1; P.y[2] = y1; P.x[3] = x0; P.y[3] = y1;
                    int budget = 1 << 16;
                    if (!samp_area_cells(n, P, 1.0, 97, &cellv[(size_t(q) * R + size_t(p)) * 4], budget) || apoly_over()) t->ok = false;
                }
            apoly_over() = over0;
            if (t->ok) {
                t->phi.assign(size_t(R + 1) * (R + 1) * 4, 0.0);
                for (int j = 0; j < R; j++)
                    for (int i = 0; i < R; i++)
                        for (int c = 0; c < 4; c++) {
                            const size_t o = (size_t(j + 1) * (R + 1) + size_t(i + 1)) * 4 + size_t(c);
                            t->phi[o] = cellv[(size_t(j) * R + size_t(i)) * 4 + size_t(c)] + t->phi[o - 4] + t->phi[o - size_t(R + 1) * 4] - t->phi[o - size_t(R + 1) * 4 - 4];
                        }
            }
        } else if (t->ok) {
            std::vector<double> cellv(size_t(R) * R * 4, 0.0);
            const double sx = R / N.xs, sy = R / N.ys;
            for (size_t j = 0; j + 1 < gy.size(); j++)
                for (size_t i = 0; i + 1 < gx.size(); i++) {
                    const double cx = (gx[i] + gx[i + 1]) / 2, cy = (gy[j] + gy[j + 1]) / 2;
                    const float *val = nullptr;
                    for (size_t k = N.hot.size(); k-- > 0 && !val;) {
                        const auto &o = N.hot[k];
                        const Rect *rs = o.kind == PatternCtx::SampHot::RectSet ? o.rects : &o.b;
                        const u32 nrs = o.kind == PatternCtx::SampHot::RectSet ? o.nrects : 1;
                        for (u32 r = 0; r < nrs; r++)
                            if (cx >= rs[r].x0 && cx < rs[r].x1 && cy >= rs[r].y0 && cy < rs[r].y1) {
                                val = o.child >= 0 ? pc_->samp[size_t(o.child)].avg.data() : o.col;
                                break;
                            }
                    }
                    if (!val) continue;  // transparent
                    // Spread this piece over the grid cells it overlaps.
                    const double ax = (gx[i] - X0) * sx, bx = (gx[i + 1] - X0) * sx, ay = (gy[j] - Y0) * sy, by = (gy[j + 1] - Y0) * sy;
                    const int i0 = std::clamp(int(ax), 0, R - 1), i1 = std::clamp(int(std::ceil(bx)) - 1, 0, R - 1);
                    const int j0 = std::clamp(int(ay), 0, R - 1), j1 = std::clamp(int(std::ceil(by)) - 1, 0, R - 1);
                    for (int q = j0; q <= j1; q++) {
                        const double h = std::min(by, double(q + 1)) - std::max(ay, double(q));
                        if (!(h > 0)) continue;
                        for (int p = i0; p <= i1; p++) {
                            const double w = std::min(bx, double(p + 1)) - std::max(ax, double(p));
                            if (!(w > 0)) continue;
                            const double a = w * h / (sx * sy);  // in the node's units
                            double *c = &cellv[(size_t(q) * R + size_t(p)) * 4];
                            for (int k = 0; k < 4; k++) c[k] += double(val[k]) * a;
                        }
                    }
                }
            t->phi.assign(size_t(R + 1) * (R + 1) * 4, 0.0);
            for (int j = 0; j < R; j++)
                for (int i = 0; i < R; i++)
                    for (int c = 0; c < 4; c++) {
                        const size_t o = (size_t(j + 1) * (R + 1) + size_t(i + 1)) * 4 + size_t(c);
                        t->phi[o] = cellv[(size_t(j) * R + size_t(i)) * 4 + size_t(c)] + t->phi[o - 4] + t->phi[o - size_t(R + 1) * 4] - t->phi[o - size_t(R + 1) * 4 - 4];
                    }
        }
        const PatternCtx::SampSat *p = t.get();
        pc_->sats.push_back(std::move(t));
        N.sat.p.store(p, std::memory_order_release);
        return p;
    }
    // A box side in a summed-area table (f in cells of the node): whole cells k, grid cell i and the fraction t
    // across it.
    struct SatAx { double k, t; int i; };
    static SatAx sat_axis(double f) {
        constexpr int R = PatternCtx::SampSat::R;
        const double k = std::floor(f), u = (f - k) * R;
        const int i = std::min(int(u), R - 1);
        return SatAx{k, u - i, i};
    }
    // Adds the integral of n's (periodic) content over the box [x0, x1) × [y0, y1) to acc, from its table: with
    // Φ(X, Y) the integral over [bx0, X) × [by0, Y), Φ = φ(u, v) + kx·φ(R, v) + ky·φ(u, R) + kx·ky·φ(R, R) for X, Y in
    // cell (kx, ky) at grid position (u, v), φ bilinear inside a grid cell (as if each were uniform). The sides
    // come as their sat_axis.
    static void sat_box(const PatternCtx::SampNode &N, const PatternCtx::SampSat &T, const SatAx &X0, const SatAx &Y0, const SatAx &X1,
                        const SatAx &Y1, double acc[4]) {
        constexpr int R = PatternCtx::SampSat::R;
        constexpr size_t RS = (R + 1) * 4;  // a row of the table
        using Ax = SatAx;
        const double *phi = T.phi.data();
        double o[4] = {0, 0, 0, 0};
        auto corner = [&](const Ax &a, const Ax &b, double sg) {
            const double w00 = (1 - a.t) * (1 - b.t) * sg, w10 = a.t * (1 - b.t) * sg, w01 = (1 - a.t) * b.t * sg, w11 = a.t * b.t * sg;
            const double *p = phi + size_t(b.i) * RS + size_t(a.i) * 4;
            for (int c = 0; c < 4; c++) o[c] += w00 * p[c] + w10 * p[4 + c] + w01 * p[RS + c] + w11 * p[RS + 4 + c];
        };
        corner(X1, Y1, 1);
        corner(X0, Y1, -1);
        corner(X1, Y0, -1);
        corner(X0, Y0, 1);
        const double dkx = X1.k - X0.k, dky = Y1.k - Y0.k;
        if (dkx != 0) {  // whole cells across: the table's last column, φ(R, v1) − φ(R, v0)
            const double *a = phi + size_t(Y1.i) * RS + R * 4, *b = phi + size_t(Y0.i) * RS + R * 4;
            for (int c = 0; c < 4; c++)
                o[c] += dkx * ((a[c] * (1 - Y1.t) + a[RS + c] * Y1.t) - (b[c] * (1 - Y0.t) + b[RS + c] * Y0.t));
        }
        if (dky != 0) {  // whole cells up: its last row, φ(u1, R) − φ(u0, R)
            const double *a = phi + R * RS + size_t(X1.i) * 4, *b = phi + R * RS + size_t(X0.i) * 4;
            for (int c = 0; c < 4; c++)
                o[c] += dky * ((a[c] * (1 - X1.t) + a[4 + c] * X1.t) - (b[c] * (1 - X0.t) + b[4 + c] * X0.t));
            if (dkx != 0)
                for (int c = 0; c < 4; c++) o[c] += dkx * dky * phi[R * RS + R * 4 + c];
        }
        for (int c = 0; c < 4; c++) acc[c] += o[c];
    }
    // Colour × area of n's content over the convex polygon P (n's units) from its table: horizontal strips between
    // the vertices' heights (trapezoids), each cut into a few, every one taken as the box of its width at
    // mid-height (the same area).
    static void samp_sat_poly(const PatternCtx::SampNode &N, const PatternCtx::SampSat &T, const APoly &P, double acc[4], int K) {
        // A strip's lower side is mostly the upper side of the strip before (the same bits): its axis is kept.
        u64 last_bits = ~u64(0);
        SatAx last{0, 0, 0};
        sat_strips(N, P, K, [&](double x0, double y0, double x1, double y1) {
            const SatAx Y0 = std::bit_cast<u64>(y0) == last_bits ? last : sat_axis((y0 - N.by0) * N.iys);
            last = sat_axis((y1 - N.by0) * N.iys);
            last_bits = std::bit_cast<u64>(y1);
            sat_box(N, T, sat_axis((x0 - N.bx0) * N.ixs), Y0, sat_axis((x1 - N.bx0) * N.ixs), last, acc);
        });
    }
    template <class Box>
    static void sat_strips(const PatternCtx::SampNode &N, const APoly &P, int K, const Box &box) {
        const Rect b = P.box();
        if (!(b.y1 > b.y0)) return;
        // Keep the coordinates near the cell (whole periods do not change the content).
        const double ox = std::floor((b.x0 - N.bx0) * N.ixs) * N.xs, oy = std::floor((b.y0 - N.by0) * N.iys) * N.ys;
        double ys[APoly::CAP];
        int ny = 0;
        for (int i = 0; i < P.n; i++) ys[ny++] = P.y[i];
        sort_few(ys, ny);
        for (int e = 0; e + 1 < ny; e++) {
          const double ea = ys[e], eb = ys[e + 1];
          if (!(eb > ea)) continue;
          const int m = std::max(1, int(std::ceil(K * (eb - ea) / (b.y1 - b.y0))));
          // Between two vertex heights the sides are two straight lines: found once, at mid-height.
          const double yc = (ea + eb) / 2;
          double xl = 1e300, xr = -1e300, sl = 0, sr = 0;
          for (int i = 0, j = P.n - 1; i < P.n; j = i++) {
              const double y0 = P.y[j], y1 = P.y[i];
              if ((y0 <= yc) == (y1 <= yc)) continue;
              const double sg = (P.x[i] - P.x[j]) / (y1 - y0), x = P.x[j] + (yc - y0) * sg;
              if (x < xl) { xl = x; sl = sg; }
              if (x > xr) { xr = x; sr = sg; }
          }
          if (!(xr > xl)) continue;
          for (int s = 0; s < m; s++) {
            const double ya = ea + (eb - ea) * s / m, yb = ea + (eb - ea) * (s + 1) / m, d = (ya + yb) / 2 - yc;
            box(xl + d * sl - ox, ya - oy, xr + d * sr - ox, yb - oy);
          }
        }
    }
    // Adds colour × area (premultiplied, in n's units) over polygon P (in n's pattern space) to acc.
    // `pix`: a device pixel in n's units. `budget` bounds the pieces; false: give up (the caller samples).
    bool samp_area(int n, const APoly &P, double pix, int depth, double acc[4], int &budget) const {
        const auto &N = pc_->samp[size_t(n)];
        // Cells below the sampler's level of detail: from the cell's table (their detail is finer than the pixel).
        if (!(std::max(N.xs, N.ys) >= samp_lod() * pix)) {
            if (const auto *F = fine_on_ && std::max(N.xs, N.ys) >= fine_low() * pix ? N.fine.p.load(std::memory_order_acquire) : nullptr; F && F->ok && F->pix < 2 * pix && pix < 2 * F->pix) {
                if (!fine_conv(N, *F, P, acc)) fine_poly(N, *F, P, acc);
                return true;
            }
            const auto *T = samp_sat(n);
            if (!T || !T->ok) return false;
            samp_sat_poly(N, *T, P, acc, samp_strips());
            return true;
        }
        // Cells a few pixels across: from their fine table (samp_fine), when it was built at this scale.
        if (const auto *F = fine_on_ ? N.fine.p.load(std::memory_order_acquire) : nullptr; F && F->ok && F->pix < 2 * pix && pix < 2 * F->pix) {
            if (!fine_conv(N, *F, P, acc)) fine_poly(N, *F, P, acc);
            return true;
        }
        return samp_area_cells(n, P, pix, depth, acc, budget);
    }
    // Fine tables: a cell between the sampler's level of detail and PARROCHA_SAMPFINE pixels across (default
    // 20; 0: none) is integrated through an r×r table, r about PARROCHA_SAMPFINET (default 8) cells per pixel,
    // each cell of it the exact box integral of the content (samp_area_cells, once per table cell) instead of
    // cutting each pixel's footprint by the cell's ops and children. Built before a fill is shaded for the
    // nodes that fill reaches at those sizes (fine_prepare), in parallel over the table's rows.
    static double fine_low() {
        static const double f = getenv("PARROCHA_SAMPFINELOW") ? atof(getenv("PARROCHA_SAMPFINELOW")) : 1e300;
        return f;
    }
    static double fine_px() {
        static const double f = getenv("PARROCHA_SAMPFINE") ? atof(getenv("PARROCHA_SAMPFINE")) : 20;
        return f;
    }
    // A node a fill reaches, at pixel `pix` (its units), a device pixel's sides being e1 and e2 in its space.
    struct FineReq {
        int n, depth;
        double pix, e[4];
        bool same(int k, const double f[4]) const {
            const double tol = 1e-7 * (std::fabs(e[0]) + std::fabs(e[1]) + std::fabs(e[2]) + std::fabs(e[3]));
            return k == n && std::fabs(f[0] - e[0]) <= tol && std::fabs(f[1] - e[1]) <= tol && std::fabs(f[2] - e[2]) <= tol &&
                   std::fabs(f[3] - e[3]) <= tol;
        }
    };
    // The nodes below n (n included) reached at sizes for a fine table, children first; J: device → n's space
    // (linear part). Each (node, footprint) is visited once; at most 1024 visits.
    void fine_nodes(int n, double pix, const Mat &J, int depth, std::vector<FineReq> &out, std::vector<FineReq> &seen) const {
        const auto &N = pc_->samp[size_t(n)];
        const double sz = std::max(N.xs, N.ys);
        if (depth > 96 || !(sz >= std::min(fine_low(), samp_lod()) * pix) || seen.size() >= 1024) return;
        const Pt e1 = J.apply_vec({1, 0}), e2 = J.apply_vec({0, 1});
        const FineReq q{n, depth, pix, {e1.x, e1.y, e2.x, e2.y}};
        for (const auto &v : seen)
            if (v.same(n, q.e)) return;
        seen.push_back(q);
        for (const auto &o : N.hot)
            if (o.child >= 0) {
                const auto &C = pc_->samp[size_t(o.child)];
                Mat cj = J.then(C.inv);
                cj.e = cj.f = 0;
                fine_nodes(o.child, pix * C.inv_ex, cj, depth + 1, out, seen);
            }
        if (sz < fine_px() * pix) out.push_back(q);
    }
    // Builds the fine tables, and their convolutions with the fill's pixel footprints (up to 8 per table; other
    // footprints go through fine_poly), that a fill from node n at pixel `pix` (n's units; inv: device → n's
    // space) will read, before its shading. The tables of one depth are built together, deepest first (a table's
    // cells read the finer tables below it), with the rows of all of them spread over the workers. A table built
    // at another scale (beyond 2×) is rebuilt. True when the fill reaches some fine-table sized node and every
    // such node has a usable table.
    bool fine_prepare(int n, double pix, const Mat &inv) const {
        if (!(fine_px() > samp_lod())) return false;
        std::vector<FineReq> reqs, seen;
        Mat J = inv;
        J.e = J.f = 0;
        fine_nodes(n, pix, J, 0, reqs, seen);
        if (reqs.empty()) return false;
        static const bool tr = getenv("PARROCHA_TRAZA") != nullptr;
        static const double per_px = getenv("PARROCHA_SAMPFINET") ? std::max(1.0, atof(getenv("PARROCHA_SAMPFINET"))) : 8;
        static const bool no_conv = getenv("PARROCHA_NOSAMPCONV") != nullptr;
        // Grid points per pixel of the convolved tables (bilinear between them: at 4 the interpolation doubles the
        // error on babel's zoom).
        static const double conv_px = getenv("PARROCHA_SAMPCONVT") ? std::max(1.0, atof(getenv("PARROCHA_SAMPCONVT"))) : 8;
        struct Job {
            int k, depth;
            double pix;
            bool fresh;  // a new table (else the old one, with more footprints)
            std::unique_ptr<PatternCtx::SampFine> t;
            std::vector<const FineReq *> need;
            std::vector<double> cellv;
            // The cell cut along every rectangle edge into pieces of one op each (the topmost at the piece's
            // centre; -1: none), when there are not too many: gx, gy the cuts, op[j·(gx.size() − 1) + i].
            std::vector<double> gx, gy;
            std::vector<int> op;
        };
        std::vector<Job> jobs;
        for (const auto &rq : reqs) {
            const int k = rq.n;
            bool dup = false;
            for (const auto &jb : jobs) dup |= jb.k == k;
            if (dup) continue;
            const auto &N = pc_->samp[size_t(k)];
            const auto *old = N.fine.p.load(std::memory_order_acquire);
            const bool reuse = old && old->pix < 2 * rq.pix && rq.pix < 2 * old->pix;
            Job jb{k, rq.depth, rq.pix, !reuse, std::make_unique<PatternCtx::SampFine>(), {}, {}};
            if (!no_conv)
                for (const auto &q : reqs) {
                    if (q.n != k) continue;
                    bool have = false;
                    if (reuse)
                        for (const auto &c : old->convs) {
                            const double ce[4] = {c.e1x, c.e1y, c.e2x, c.e2y};
                            if (q.same(k, ce)) { have = true; break; }
                        }
                    if (!have) jb.need.push_back(&q);
                }
            if (reuse && (!old->ok || jb.need.empty())) continue;
            if (reuse) {
                *jb.t = *old;
            } else {
                jb.t->r = std::clamp(int(std::ceil(std::max(N.xs, N.ys) / rq.pix * per_px)), 8, 512);
                jb.t->pix = rq.pix;
                // Polygon ops not made of convex subpaths and see-through children are left to the samples (as
                // samp_area does).
                jb.t->ok = true;
                for (const auto &o : N.hot)
                    if ((o.kind == PatternCtx::SampHot::Poly && !o.nhp) || (o.child >= 0 && pc_->samp[size_t(o.child)].avg[3] < 0.99999f))
                        jb.t->ok = false;
            }
            jobs.push_back(std::move(jb));
        }
        std::stable_sort(jobs.begin(), jobs.end(), [](const Job &a, const Job &b) { return a.depth > b.depth; });
        for (size_t g0 = 0; g0 < jobs.size();) {
            size_t g1 = g0;
            while (g1 < jobs.size() && jobs[g1].depth == jobs[g0].depth) g1++;
            const double t0 = now();
            // The cells of the new tables: each the exact integral over it (samp_area_cells), a row per item.
            std::vector<std::pair<size_t, int>> rows;
            for (size_t q = g0; q < g1; q++)
                if (jobs[q].fresh && jobs[q].t->ok) {
                    const int R = jobs[q].t->r;
                    jobs[q].cellv.assign(size_t(R) * R * 4, 0.0);
                    for (int j = 0; j < R; j++) rows.push_back({q, j});
                    fine_pieces(jobs[q].k, jobs[q].gx, jobs[q].gy, jobs[q].op);
                    // The children's own tables first: built on first use under a lock, they would hold up the rows.
                    for (const auto &o : pc_->samp[size_t(jobs[q].k)].hot)
                        if (o.child >= 0) {
                            const auto &C = pc_->samp[size_t(o.child)];
                            if (!(std::max(C.xs, C.ys) >= samp_lod() * jobs[q].pix * C.inv_ex)) (void)samp_sat(o.child);
                        }
                }
            std::vector<std::atomic<bool>> fail(jobs.size());
            Pool::get().parallel_for(int(rows.size()), [&](int it) {
                const auto [q, j] = rows[size_t(it)];
                Job &jb = jobs[q];
                const auto &N = pc_->samp[size_t(jb.k)];
                const int R = jb.t->r;
                const double gx = N.xs / R, gy = N.ys / R;
                fine_building() = true;
                if (!jb.op.empty()) {
                    if (!fine_row(jb.k, jb.pix, R, j, jb.gx, jb.gy, jb.op, &jb.cellv[size_t(j) * R * 4])) fail[q] = true;
                    fine_building() = false;
                    return;
                }
                for (int i = 0; i < R && !fail[q].load(std::memory_order_relaxed); i++) {
                    APoly P;
                    P.n = 4;
                    const double x0 = N.bx0 + i * gx, x1 = N.bx0 + (i + 1) * gx, y0 = N.by0 + j * gy, y1 = N.by0 + (j + 1) * gy;
                    P.x[0] = x0; P.y[0] = y0; P.x[1] = x1; P.y[1] = y0; P.x[2] = x1; P.y[2] = y1; P.x[3] = x0; P.y[3] = y1;
                    int budget = 4096;
                    apoly_over() = false;
                    if (!samp_area_cells(jb.k, P, jb.pix, 0, &jb.cellv[(size_t(j) * R + size_t(i)) * 4], budget) || apoly_over())
                        fail[q] = true;
                }
                fine_building() = false;
            });
            for (size_t q = g0; q < g1; q++) {
                Job &jb = jobs[q];
                if (!jb.fresh || !jb.t->ok) continue;
                if (fail[q].load()) { jb.t->ok = false; continue; }
                // Prefix sums along each row in double, stored as float (a pixel's integral is a difference of
                // nearby values).
                const auto &N = pc_->samp[size_t(jb.k)];
                const int R = jb.t->r;
                const double igy = R / N.ys;
                jb.t->fx.assign(size_t(R) * (R + 1) * 4, 0.f);
                for (int jj = 0; jj < R; jj++) {
                    double run[4] = {0, 0, 0, 0};
                    float *f = &jb.t->fx[size_t(jj) * (R + 1) * 4];
                    for (int ii = 0; ii < R; ii++)
                        for (int c = 0; c < 4; c++) {
                            run[c] += jb.cellv[(size_t(jj) * R + size_t(ii)) * 4 + size_t(c)] * igy;
                            f[size_t(ii + 1) * 4 + size_t(c)] = float(run[c]);
                        }
                }
                jb.cellv = {};
            }
            const double t1 = now();
            // The convolutions: the footprint centred on each grid point, through the table (fine_poly).
            std::vector<std::pair<size_t, int>> crows;  // (job, row), conv = the job's next ones in order
            std::vector<std::pair<size_t, size_t>> cref;  // per item: job, conv index
            for (size_t q = g0; q < g1; q++) {
                Job &jb = jobs[q];
                if (!jb.t->ok) continue;
                for (const FineReq *rq : jb.need) {
                    if (jb.t->convs.size() >= 8) break;
                    PatternCtx::SampFine::Conv cv;
                    cv.e1x = rq->e[0]; cv.e1y = rq->e[1]; cv.e2x = rq->e[2]; cv.e2y = rq->e[3];
                    cv.area = std::fabs(cv.e1x * cv.e2y - cv.e1y * cv.e2x);
                    if (!(cv.area > 0)) continue;
                    const auto &N = pc_->samp[size_t(jb.k)];
                    const int R = cv.r = std::clamp(int(std::ceil(std::max(N.xs, N.ys) / jb.pix * conv_px)), 4, 512);
                    cv.g.assign(size_t(R) * R * 4, 0.f);
                    jb.t->convs.push_back(std::move(cv));
                    for (int j = 0; j < R; j++) { crows.push_back({q, j}); cref.push_back({q, jb.t->convs.size() - 1}); }
                }
            }
            Pool::get().parallel_for(int(crows.size()), [&](int it) {
                const auto [q, j] = crows[size_t(it)];
                const Job &jb = jobs[q];
                const PatternCtx::SampFine &T = *jb.t;
                auto &cv = jb.t->convs[cref[size_t(it)].second];
                const auto &N = pc_->samp[size_t(jb.k)];
                const int R = cv.r;
                const double gx = N.xs / R, gy = N.ys / R, hx = (cv.e1x + cv.e2x) / 2, hy = (cv.e1y + cv.e2y) / 2;
                if (R == T.r) {  // on the table's own grid: the whole row at once
                    APoly P;
                    P.n = 4;
                    P.x[0] = N.bx0 - hx; P.y[0] = N.by0 + j * gy - hy;
                    P.x[1] = P.x[0] + cv.e1x; P.y[1] = P.y[0] + cv.e1y;
                    P.x[2] = P.x[1] + cv.e2x; P.y[2] = P.y[1] + cv.e2y;
                    P.x[3] = P.x[0] + cv.e2x; P.y[3] = P.y[0] + cv.e2y;
                    fine_conv_row(N, T, P, cv.area, &cv.g[size_t(j) * R * 4]);
                    return;
                }
                for (int i = 0; i < R; i++) {
                    APoly P;
                    P.n = 4;
                    P.x[0] = N.bx0 + i * gx - hx; P.y[0] = N.by0 + j * gy - hy;
                    P.x[1] = P.x[0] + cv.e1x; P.y[1] = P.y[0] + cv.e1y;
                    P.x[2] = P.x[1] + cv.e2x; P.y[2] = P.y[1] + cv.e2y;
                    P.x[3] = P.x[0] + cv.e2x; P.y[3] = P.y[0] + cv.e2y;
                    double a[4] = {0, 0, 0, 0};
                    fine_poly(N, T, P, a);
                    for (int c = 0; c < 4; c++) cv.g[(size_t(j) * R + size_t(i)) * 4 + size_t(c)] = float(a[c] / cv.area);
                }
            });
            if (tr)
                fprintf(stderr, "pattern sampler: %zu fine tables at depth %d (%zu rows, %zu footprint rows), %.4fs + %.4fs\n", g1 - g0,
                        jobs[g0].depth, rows.size(), crows.size(), t1 - t0, now() - t1);
            std::lock_guard<std::mutex> lk(pc_->fine_mu);
            for (size_t q = g0; q < g1; q++) {
                pc_->samp[size_t(jobs[q].k)].fine.p.store(jobs[q].t.get(), std::memory_order_release);
                pc_->fines.push_back(std::move(jobs[q].t));
            }
            g0 = g1;
        }
        for (const auto &rq : reqs) {
            const auto *F = pc_->samp[size_t(rq.n)].fine.p.load(std::memory_order_acquire);
            if (!(F && F->ok && F->pix < 2 * rq.pix && rq.pix < 2 * F->pix)) return false;
        }
        return true;
    }
    // The pieces of node n's cell for fine_row (see Job::op); op left empty when there would be over 65536 or
    // the cell has polygon ops.
    void fine_pieces(int n, std::vector<double> &gx, std::vector<double> &gy, std::vector<int> &op) const {
        const auto &N = pc_->samp[size_t(n)];
        const double X0 = N.bx0, Y0 = N.by0, X1 = N.bx0 + N.xs, Y1 = N.by0 + N.ys;
        gx = {X0, X1};
        gy = {Y0, Y1};
        op.clear();
        for (const auto &o : N.hot) {
            if (o.kind == PatternCtx::SampHot::Poly) return;
            const Rect *rs = o.kind == PatternCtx::SampHot::RectSet ? o.rects : &o.b;
            const u32 nrs = o.kind == PatternCtx::SampHot::RectSet ? o.nrects : 1;
            for (u32 r = 0; r < nrs; r++) {
                gx.push_back(std::clamp(rs[r].x0, X0, X1)); gx.push_back(std::clamp(rs[r].x1, X0, X1));
                gy.push_back(std::clamp(rs[r].y0, Y0, Y1)); gy.push_back(std::clamp(rs[r].y1, Y0, Y1));
            }
        }
        std::sort(gx.begin(), gx.end()); gx.erase(std::unique(gx.begin(), gx.end()), gx.end());
        std::sort(gy.begin(), gy.end()); gy.erase(std::unique(gy.begin(), gy.end()), gy.end());
        if ((gx.size() - 1) * (gy.size() - 1) > 65536) return;
        op.assign((gx.size() - 1) * (gy.size() - 1), -1);
        for (size_t j = 0; j + 1 < gy.size(); j++)
            for (size_t i = 0; i + 1 < gx.size(); i++) {
                const double cx = (gx[i] + gx[i + 1]) / 2, cy = (gy[j] + gy[j + 1]) / 2;
                int top = -1;
                for (size_t k = N.hot.size(); k-- > 0 && top < 0;) {
                    const auto &o = N.hot[k];
                    const Rect *rs = o.kind == PatternCtx::SampHot::RectSet ? o.rects : &o.b;
                    const u32 nrs = o.kind == PatternCtx::SampHot::RectSet ? o.nrects : 1;
                    for (u32 r = 0; r < nrs; r++)
                        if (cx >= rs[r].x0 && cx < rs[r].x1 && cy >= rs[r].y0 && cy < rs[r].y1) { top = int(k); break; }
                }
                op[j * (gx.size() - 1) + i] = top;
            }
    }
    // Row j of node n's fine table (R×R grid cells, `out` its R cells): each grid cell's integral, piece by piece
    // (the same integral samp_area_cells takes, without cutting polygons: a grid cell and a piece are boxes).
    bool fine_row(int n, double pix, int R, int j, const std::vector<double> &gx, const std::vector<double> &gy,
                  const std::vector<int> &op, double *out) const {
        const auto &N = pc_->samp[size_t(n)];
        const double cw = N.xs / R, ch = N.ys / R;
        const double ty0 = N.by0 + j * ch, ty1 = N.by0 + (j + 1) * ch;
        const size_t nx = gx.size() - 1;
        size_t jj = size_t(std::upper_bound(gy.begin(), gy.end(), ty0) - gy.begin());
        jj = jj > 0 ? jj - 1 : 0;
        int budget = 1 << 20;
        for (; jj + 1 < gy.size() && gy[jj] < ty1; jj++) {
            const double y0 = std::max(ty0, gy[jj]), y1 = std::min(ty1, gy[jj + 1]);
            if (!(y1 > y0)) continue;
            for (size_t ii = 0; ii < nx; ii++) {
                const int k = op[jj * nx + ii];
                if (k < 0) continue;  // transparent
                const auto &o = N.hot[size_t(k)];
                const PatternCtx::SampNode *C = o.child >= 0 ? &pc_->samp[size_t(o.child)] : nullptr;
                const double cpix = C ? pix * C->inv_ex : 0;
                const bool mean = C && !(std::max(C->xs, C->ys) >= samp_cut() * cpix);
                const int i0 = std::max(0, int(std::floor((gx[ii] - N.bx0) / cw))), i1 = std::min(R - 1, int(std::ceil((gx[ii + 1] - N.bx0) / cw)) - 1);
                for (int i = i0; i <= i1; i++) {
                    const double x0 = std::max(N.bx0 + i * cw, gx[ii]), x1 = std::min(N.bx0 + (i + 1) * cw, gx[ii + 1]);
                    if (!(x1 > x0)) continue;
                    const double a = (x1 - x0) * (y1 - y0);
                    double *acc = out + size_t(i) * 4;
                    if (!C) {
                        for (int c = 0; c < 3; c++) acc[c] += double(o.col[c]) * a;
                        acc[3] += a;
                    } else if (mean) {
                        for (int c = 0; c < 4; c++) acc[c] += double(C->avg[size_t(c)]) * a;
                    } else {
                        APoly cp;
                        cp.n = 4;
                        const Pt q[4] = {C->inv.apply({x0, y0}), C->inv.apply({x1, y0}), C->inv.apply({x1, y1}), C->inv.apply({x0, y1})};
                        for (int v = 0; v < 4; v++) { cp.x[v] = q[v].x; cp.y[v] = q[v].y; }
                        double ca[4] = {0, 0, 0, 0};
                        apoly_over() = false;
                        if (!samp_area(o.child, cp, cpix, 1, ca, budget) || apoly_over()) return false;
                        const double dj = std::fabs(C->inv.det());
                        for (int c = 0; c < 4; c++) acc[c] += ca[c] / dj;
                    }
                }
            }
        }
        return true;
    }
    // A row of a convolved table on the table's own grid: out[i·4 + c] is the mean of the content over P moved i
    // grid cells to the right (fine_poly's bands: moving P a whole grid cell along moves every band's ends by
    // one entry of its row's prefix sums, so the row is a few running sums over the table's rows).
    static void fine_conv_row(const PatternCtx::SampNode &N, const PatternCtx::SampFine &T, const APoly &P, double area, float *out) {
        const int R = T.r;
        const size_t RS = size_t(R + 1) * 4;
        std::vector<double> acc(size_t(R) * 4, 0.0);
        const Rect b = P.box();
        if (!(b.y1 > b.y0)) return;
        const double iR = 1.0 / R;
        const double ox = std::floor((b.x0 - N.bx0) * N.ixs) * N.xs + N.bx0, oy = std::floor((b.y0 - N.by0) * N.iys) * N.ys + N.by0;
        const double sx = N.ixs * R, sy = N.iys * R;
        double px[APoly::CAP], py[APoly::CAP], ys[APoly::CAP];
        for (int i = 0; i < P.n; i++) { px[i] = (P.x[i] - ox) * sx; ys[i] = py[i] = (P.y[i] - oy) * sy; }
        sort_few(ys, P.n);
        const double hy = N.ys * iR;
        // Adds w × F(row, u + i) to acc[i] for every i (F: the row's integral up to u grid cells, see fine_poly).
        auto run = [&](const float *row, double u, double w) {
            const double fu = std::floor(u);
            const double t = u - fu;
            const double kf = std::floor(fu * iR);
            int k = int(kf), r = int(fu - kf * R);
            const float *E = row + size_t(R) * 4;
            for (int i = 0; i < R; i++) {
                const float *a = row + size_t(r) * 4;
                double *o = &acc[size_t(i) * 4];
                for (int c = 0; c < 4; c++) o[c] += w * (k * double(E[c]) + (1 - t) * a[c] + t * a[4 + c]);
                if (++r == R) { r = 0; k++; }
            }
        };
        for (int e = 0; e + 1 < P.n; e++) {
            const double ea = ys[e], eb = ys[e + 1];
            if (!(eb > ea)) continue;
            const double ym = (ea + eb) / 2;
            double xl = 1e300, xr = -1e300, sl = 0, sr = 0;
            for (int i = 0, j = P.n - 1; i < P.n; j = i++) {
                const double y0 = py[j], y1 = py[i];
                if ((y0 <= ym) == (y1 <= ym)) continue;
                const double s = (px[i] - px[j]) / (y1 - y0), x = px[j] + (ym - y0) * s;
                if (x < xl) { xl = x; sl = s; }
                if (x > xr) { xr = x; sr = s; }
            }
            if (!(xr > xl)) continue;
            for (double jj = std::floor(ea); jj < eb; jj++) {
                const double ya = std::max(ea, jj), yb = std::min(eb, jj + 1), yc = (ya + yb) / 2 - ym;
                const int row = jj >= 0 && jj < R ? int(jj) : int(jj - std::floor(jj * iR) * R);
                const float *rp = T.fx.data() + size_t(row) * RS;
                const double h = (yb - ya) * hy;
                run(rp, xr + yc * sr, h);
                run(rp, xl + yc * sl, -h);
            }
        }
        for (size_t i = 0; i < size_t(R) * 4; i++) out[i] = float(acc[i] / area);
    }
    // A whole pixel footprint P (as pixel_area makes it, carried unclipped) whose shape has a convolved table:
    // its mean, interpolated between the 4 nearest grid points, times its area. False otherwise.
    static bool fine_conv(const PatternCtx::SampNode &N, const PatternCtx::SampFine &T, const APoly &P, double acc[4]) {
        if (P.n != 4) return false;
        const double d1x = P.x[1] - P.x[0], d1y = P.y[1] - P.y[0], d2x = P.x[3] - P.x[0], d2y = P.y[3] - P.y[0];
        for (const auto &cv : T.convs) {
            const double tol = 1e-6 * (std::fabs(cv.e1x) + std::fabs(cv.e1y) + std::fabs(cv.e2x) + std::fabs(cv.e2y));
            if (!(std::fabs(d1x - cv.e1x) <= tol && std::fabs(d1y - cv.e1y) <= tol && std::fabs(d2x - cv.e2x) <= tol &&
                  std::fabs(d2y - cv.e2y) <= tol && std::fabs(P.x[2] - P.x[0] - d1x - d2x) <= tol &&
                  std::fabs(P.y[2] - P.y[0] - d1y - d2y) <= tol))
                continue;
            const int R = cv.r;
            double u = ((P.x[0] + P.x[2]) / 2 - N.bx0) * N.ixs, v = ((P.y[0] + P.y[2]) / 2 - N.by0) * N.iys;
            u = (u - std::floor(u)) * R;
            v = (v - std::floor(v)) * R;
            const int i0 = std::min(int(u), R - 1), j0 = std::min(int(v), R - 1);
            const int i1 = i0 + 1 < R ? i0 + 1 : 0, j1 = j0 + 1 < R ? j0 + 1 : 0;
            const float tu = float(u - i0), tv = float(v - j0);
            const float *g = cv.g.data();
            const float *a = g + (size_t(j0) * R + size_t(i0)) * 4, *b = g + (size_t(j0) * R + size_t(i1)) * 4;
            const float *c = g + (size_t(j1) * R + size_t(i0)) * 4, *d = g + (size_t(j1) * R + size_t(i1)) * 4;
            for (int k = 0; k < 4; k++) {
                const float top = a[k] + tu * (b[k] - a[k]), bot = c[k] + tu * (d[k] - c[k]);
                acc[k] += double(top + tv * (bot - top)) * cv.area;
            }
            return true;
        }
        return false;
    }
    // Colour × area of n's content over the convex polygon P (n's units) from its fine table: one band per row
    // of the table that P crosses, each taken at its mid-height (its sides are straight, so its area is exact),
    // integrated along the row from the row's prefix sums (linear inside a grid cell).
    static void fine_poly(const PatternCtx::SampNode &N, const PatternCtx::SampFine &T, const APoly &P, double acc[4]) {
        const Rect b = P.box();
        if (!(b.y1 > b.y0)) return;
        const int R = T.r;
        const size_t RS = size_t(R + 1) * 4;
        const double iR = 1.0 / R;
        // In grid cells, from the corner of the cell nearest the polygon's (whole periods do not change the content).
        const double ox = std::floor((b.x0 - N.bx0) * N.ixs) * N.xs + N.bx0, oy = std::floor((b.y0 - N.by0) * N.iys) * N.ys + N.by0;
        const double sx = N.ixs * R, sy = N.iys * R;
        double px[APoly::CAP], py[APoly::CAP], ys[APoly::CAP];
        for (int i = 0; i < P.n; i++) { px[i] = (P.x[i] - ox) * sx; ys[i] = py[i] = (P.y[i] - oy) * sy; }
        sort_few(ys, P.n);
        const float *fx = T.fx.data();
        float o[4] = {0, 0, 0, 0};
        // Adds w × the row's integral from the cell's left edge to u (grid cells, any number of periods along).
        auto F = [&](const float *row, double u, float w) {
            int i;
            float t, kk = 0;
            if (u >= 0 && u < R) {
                i = int(u);
                t = float(u - i);
            } else {
                const double k = std::floor(u * iR), r = u - k * R;
                i = std::min(int(r), R - 1);
                t = float(r - i);
                kk = float(k) * w;
            }
            const float *a = row + size_t(i) * 4, *e = row + size_t(R) * 4;
            for (int c = 0; c < 4; c++) o[c] += kk * e[c] + w * (a[c] + t * (a[4 + c] - a[c]));
        };
        const float hy = float(N.ys * iR);  // a grid row's height
        // Between consecutive vertex heights the sides are two straight lines: each grid row there is one band,
        // whose area is its width at mid-height times its height.
        for (int e = 0; e + 1 < P.n; e++) {
            const double ea = ys[e], eb = ys[e + 1];
            if (!(eb > ea)) continue;
            const double ym = (ea + eb) / 2;
            double xl = 1e300, xr = -1e300, sl = 0, sr = 0;
            for (int i = 0, j = P.n - 1; i < P.n; j = i++) {
                const double y0 = py[j], y1 = py[i];
                if ((y0 <= ym) == (y1 <= ym)) continue;
                const double s = (px[i] - px[j]) / (y1 - y0), x = px[j] + (ym - y0) * s;
                if (x < xl) { xl = x; sl = s; }
                if (x > xr) { xr = x; sr = s; }
            }
            if (!(xr > xl)) continue;
            for (double jj = std::floor(ea); jj < eb; jj++) {
                const double ya = std::max(ea, jj), yb = std::min(eb, jj + 1), yc = (ya + yb) / 2 - ym;
                const int row = jj >= 0 && jj < R ? int(jj) : int(jj - std::floor(jj * iR) * R);
                const float *rp = fx + size_t(row) * RS;
                const float h = float(yb - ya) * hy;
                F(rp, xr + yc * sr, h);
                F(rp, xl + yc * sl, -h);
            }
        }
        for (int c = 0; c < 4; c++) acc[c] += o[c];
    }
    // samp_area by the cells P spans, cut by the ops of each.
    bool samp_area_cells(int n, const APoly &P, double pix, int depth, double acc[4], int &budget) const {
        const auto &N = pc_->samp[size_t(n)];
        const Rect pb = P.box();
        const double kx0 = std::floor((pb.x0 - N.bx0) / N.xs), kx1 = std::floor((pb.x1 - N.bx0) / N.xs);
        const double ky0 = std::floor((pb.y0 - N.by0) / N.ys), ky1 = std::floor((pb.y1 - N.by0) / N.ys);
        if (!((kx1 - kx0 + 1) * (ky1 - ky0 + 1) <= 64)) return false;
        const double cell_area = N.xs * N.ys;
        // Pieces live in a pool of slots and move between the lists by index, each with its box (found once).
        // The same pieces, cuts and order as cutting copies of them: the same sums.
        constexpr int NL = 32;  // pieces a list holds
        constexpr int NS = 2 * NL + 8;  // the two lists, plus the pieces being cut
        struct Box { double x0, y0, x1, y1; };  // (left uninitialised, unlike Rect)
        APoly pool[NS];
        Box pbx[NS];
        int fl[NS], nfl;
        int lista[NL], listb[NL];
        APoly cq[2];
        for (double ky = ky0; ky <= ky1; ky++)
            for (double kx = kx0; kx <= kx1; kx++) {
                // The polygon in this cell's frame, clipped to it (a side the polygon lies wholly within leaves it
                // as it is: aclip would return the same corners in the same order).
                APoly *q = &cq[0], *t = &cq[1];
                *q = P;
                const double sx = kx * N.xs, sy = ky * N.ys;
                for (int i = 0; i < q->n; i++) { q->x[i] -= sx; q->y[i] -= sy; }
                auto clip = [&](int axis, double v, bool ge) {
                    if (q->n >= 3) {
                        const double *c = axis ? q->y : q->x;
                        int i = 0;
                        while (i < q->n && (ge ? c[i] >= v : c[i] <= v)) i++;
                        if (i == q->n) return;
                    }
                    aclip(*q, axis, v, ge, t);
                    std::swap(q, t);
                };
                clip(0, N.bx0, true); clip(0, N.bx0 + N.xs, false);
                clip(1, N.by0, true); clip(1, N.by0 + N.ys, false);
                if (q->n == 0) continue;
                const double qa = q->area();
                if (!(qa > 0)) continue;
                if (qa >= cell_area * (1 - 1e-9)) {  // the whole cell: its exact mean
                    for (int c = 0; c < 4; c++) acc[c] += double(N.avg[size_t(c)]) * qa;
                    continue;
                }
                // Pieces not yet covered by an op above.
                nfl = NS;
                for (int i = 0; i < NS; i++) fl[i] = NS - 1 - i;
                int *rest = lista, *next = listb;
                int nr = 1;
                rest[0] = fl[--nfl];
                pool[rest[0]] = *q;
                const Rect b0 = q->box();
                pbx[rest[0]] = {b0.x0, b0.y0, b0.x1, b0.y1};
                for (size_t k = N.hot.size(); k-- > 0 && nr > 0;) {
                    const auto &o = N.hot[k];
                    if (o.kind == PatternCtx::SampHot::Poly && !o.nhp) {
                        for (int r = 0; r < nr; r++) {
                            const Box rb = pbx[rest[r]];
                            if (!(rb.x1 < o.b.x0 || rb.x0 > o.b.x1 || rb.y1 < o.b.y0 || rb.y0 > o.b.y1)) return false;
                        }
                        continue;
                    }
                    const Rect *rs = o.kind == PatternCtx::SampHot::RectSet ? o.rects : &o.b;
                    const u32 nrs = o.kind == PatternCtx::SampHot::RectSet ? o.nrects : 1;
                    const PatternCtx::SampNode *C = o.child >= 0 ? &pc_->samp[size_t(o.child)] : nullptr;
                    if (C && C->avg[3] < 0.99999f) return false;  // see-through child: the ops below show
                    {
                        // No piece meets the box of the op's rectangles: every rectangle passes them all on.
                        bool meet = false;
                        for (int r = 0; r < nr && !meet; r++) {
                            const Box rb = pbx[rest[r]];
                            meet = !(rb.x1 <= o.ub.x0 || rb.x0 >= o.ub.x1 || rb.y1 <= o.ub.y0 || rb.y0 >= o.ub.y1);
                        }
                        if (!meet) continue;
                    }
                    // The piece inside rectangle R of this op: colour, mean, or the child over it.
                    auto take = [&](const APoly &in, double ia) -> bool {
                        if (!C) {
                            for (int c = 0; c < 3; c++) acc[c] += double(o.col[c]) * ia;
                            acc[3] += ia;
                            return true;
                        }
                        const double cpix = pix * C->inv_ex;
                        if (depth > 96 || !(std::max(C->xs, C->ys) >= samp_cut() * cpix)) {
                            for (int c = 0; c < 4; c++) acc[c] += double(C->avg[size_t(c)]) * ia;
                            return true;
                        }
                        APoly cp;
                        cp.n = in.n;
                        for (int i = 0; i < in.n; i++) {
                            const Pt w = C->inv.apply({in.x[i], in.y[i]});
                            cp.x[i] = w.x;
                            cp.y[i] = w.y;
                        }
                        double ca[4] = {0, 0, 0, 0};
                        if (!samp_area(o.child, cp, cpix, depth + 1, ca, budget)) return false;
                        const double j = std::fabs(C->inv.det());  // child area per unit of this one
                        for (int c = 0; c < 4; c++) acc[c] += ca[c] / j;
                        return true;
                    };
                    if (o.kind == PatternCtx::SampHot::Poly)
                      for (u32 sp = 0; sp < o.nhp && nr > 0; sp++) {
                        // A convex subpath: each piece cut along the sides that cross it; what is outside a side
                        // goes on to the next subpath and the ops below, the rest is inside. (The subpaths do not
                        // overlap: a piece outside one may be inside another.)
                        const Rect sb = o.op->hp_box[sp];
                        const auto *hp = o.op->hp.data() + o.op->hp_off[sp];
                        const u32 nh = o.op->hp_off[sp + 1] - o.op->hp_off[sp];
                        int nn = 0;
                        for (int r = 0; r < nr; r++) {
                            const int sl = rest[r];
                            const Box rb = pbx[sl];
                            if (rb.x1 <= sb.x0 || rb.x0 >= sb.x1 || rb.y1 <= sb.y0 || rb.y0 >= sb.y1) {
                                if (nn == NL) return false;
                                next[nn++] = sl;
                                continue;
                            }
                            if (--budget < 0) return false;
                            APoly mt[2];
                            int mi = 0;
                            const APoly *m1 = &pool[sl];
                            bool all_out = false;
                            for (u32 e = 0; e < nh && m1->n; e++) {
                                const auto &h = hp[e];
                                bool any_in = false, any_out = false;
                                for (int i = 0; i < m1->n; i++) {
                                    const double f = h[0] * m1->x[i] + h[1] * m1->y[i] - h[2];
                                    any_in |= f > 0;
                                    any_out |= f < 0;
                                }
                                if (!any_out) continue;
                                if (!any_in) { all_out = true; break; }
                                const int a = fl[--nfl];
                                hclip(*m1, h, false, &pool[a]);
                                if (pool[a].n) {
                                    if (nn == NL) return false;
                                    const Rect ba = pool[a].box();
                                    pbx[a] = {ba.x0, ba.y0, ba.x1, ba.y1};
                                    next[nn++] = a;
                                } else {
                                    fl[nfl++] = a;
                                }
                                hclip(*m1, h, true, &mt[mi]);
                                m1 = &mt[mi];
                                mi ^= 1;
                            }
                            if (apoly_over()) return false;
                            if (all_out && m1 == &pool[sl]) {  // wholly outside: on as it is
                                if (nn == NL) return false;
                                next[nn++] = sl;
                                continue;
                            }
                            if (all_out) {  // the rest of it outside: on as a new piece
                                APoly rest_out = *m1;
                                fl[nfl++] = sl;
                                const int a = fl[--nfl];
                                pool[a] = rest_out;
                                const Rect ba = pool[a].box();
                                pbx[a] = {ba.x0, ba.y0, ba.x1, ba.y1};
                                if (nn == NL) return false;
                                next[nn++] = a;
                                continue;
                            }
                            fl[nfl++] = sl;
                            if (!m1->n) continue;
                            const double ia = m1->area();
                            if (ia > 0 && !take(*m1, ia)) return false;
                        }
                        nr = nn;
                        std::swap(rest, next);
                      }
                    if (o.kind == PatternCtx::SampHot::Poly) continue;
                    for (u32 ri = 0; ri < nrs && nr > 0; ri++) {
                        const Rect &R = rs[ri];
                        int nn = 0;
                        for (int r = 0; r < nr; r++) {
                            const int sl = rest[r];
                            const Box rb = pbx[sl];
                            if (rb.x1 <= R.x0 || rb.x0 >= R.x1 || rb.y1 <= R.y0 || rb.y0 >= R.y1) {
                                if (nn == NL) return false;
                                next[nn++] = sl;
                                continue;
                            }
                            if (--budget < 0) return false;
                            if (rb.x0 >= R.x0 && rb.x1 <= R.x1 && rb.y0 >= R.y0 && rb.y1 <= R.y1) {  // wholly inside
                                const double ia = pool[sl].area();
                                if (ia > 0 && !take(pool[sl], ia)) return false;
                                fl[nfl++] = sl;
                                continue;
                            }
                            // Outside pieces (left, right, then below and above within [x0, x1]), only across
                            // the sides of R that cut the piece; the rest is inside.
                            const APoly *m1 = &pool[sl];
                            APoly mt[2];
                            int mi = 0;
                            auto cut = [&](int axis, double v, bool out_ge) -> bool {
                                const int a = fl[--nfl];
                                aclip(*m1, axis, v, out_ge, &pool[a]);
                                if (pool[a].n) {
                                    if (nn == NL) return false;
                                    const Rect ba = pool[a].box();
                                    pbx[a] = {ba.x0, ba.y0, ba.x1, ba.y1};
                                    next[nn++] = a;
                                } else {
                                    fl[nfl++] = a;
                                }
                                aclip(*m1, axis, v, !out_ge, &mt[mi]);
                                m1 = &mt[mi];
                                mi ^= 1;
                                return true;
                            };
                            if (rb.x0 < R.x0 && !cut(0, R.x0, false)) return false;
                            if (rb.x1 > R.x1 && !cut(0, R.x1, true)) return false;
                            if (rb.y0 < R.y0 && !cut(1, R.y0, false)) return false;
                            if (rb.y1 > R.y1 && !cut(1, R.y1, true)) return false;
                            fl[nfl++] = sl;
                            if (!m1->n) continue;
                            const double ia = m1->area();
                            if (ia > 0 && !take(*m1, ia)) return false;
                        }
                        nr = nn;
                        std::swap(rest, next);
                    }
                }
                // What no op covers stays transparent.
            }
        return true;
    }
    // The box-filtered colour of pixel (x, y) from a sampling start (its footprint lies in one cell chain down to
    // st.node); false when samp_area gives up.
    bool pixel_area(const SampStart &st, int x, int y, float out[4]) const {
        APoly P;
        P.n = 4;
        const Pt c[4] = {st.m.apply({double(x), double(y)}), st.m.apply({x + 1.0, double(y)}), st.m.apply({x + 1.0, y + 1.0}),
                         st.m.apply({double(x), y + 1.0})};
        for (int i = 0; i < 4; i++) { P.x[i] = c[i].x; P.y[i] = c[i].y; }
        const double a = P.area();
        if (!(a > 0)) return false;
        double acc[4] = {0, 0, 0, 0};
        int budget = 512;
        apoly_over() = false;
        if (!samp_area(st.node, P, st.pix, 0, acc, budget) || apoly_over()) return false;
        for (int k = 0; k < 4; k++) out[k] = float(std::clamp(acc[k] / a, 0.0, 1.0));
        return true;
    }
    // Consecutive opaque-colour text fills with the same colour, alpha and clip are rasterised together.
    struct TextBatch {
        Polys polys;
        float col[3] = {0, 0, 0};
        float alpha = 1;
        std::shared_ptr<SpanMask> clip;
        bool active = false;
        int wind = 0;  // the winding of the glyphs in it (+1/-1, 0 none yet)
    } tb_;
    std::unordered_map<u64, std::unique_ptr<FontEntry>> fonts_;
    int pending_clip_ = -1;  // -1 none, 0 nonzero, 1 even-odd
    std::unordered_set<i64> form_stack_;
    Polys scratch_;
    std::unordered_map<u64, std::shared_ptr<Type4>> fn_cache_;
    PatternCtx own_pc_;
    PatternCtx *pc_;
    bool fine_on_ = false;  // the fill being shaded reads the fine tables (paint_pattern)
    Mat pat_base_;  // pattern space parent: the page's default matrix, or the enclosing tile's

    struct PatInfo {
        Obj obj;
        double bbox[4], xstep, ystep;
        Mat m;  // pattern space → device
        Obj res;
        bool uncol = false;  // PaintType 2: painted in `col`
        float col[3] = {0, 0, 0};
        u64 ckey = 0;        // cache key: the pattern, and its colour when uncoloured
        // The cell's starting graphics state: the colour fixed when uncoloured.
        const GState *base(GState &tmp) const {
            if (!uncol) return nullptr;
            tmp = GState{};
            for (int k = 0; k < 3; k++) tmp.fill[k] = tmp.stroke[k] = col[k];
            tmp.col_locked = true;
            return &tmp;
        }
    };

    Result<bool> pattern_info(const Obj &pat, PatInfo &pi, const float *ucol = nullptr) {
        if (!pat.is(Kind::Stream)) return false;
        TRY(pt, doc_.get(pat, st_.intern("PatternType")));
        TRY(pty, doc_.get(pat, st_.intern("PaintType")));
        if (!pt.is(Kind::Int) || pt.i != 1 || !pty.is(Kind::Int) || (pty.i != 1 && pty.i != 2)) return false;
        pi.uncol = pty.i == 2;
        pi.ckey = pat.u;
        if (pi.uncol) {
            if (ucol) for (int k = 0; k < 3; k++) pi.col[k] = ucol[k];
            u64 h = pi.ckey;
            for (int k = 0; k < 3; k++) {
                u32 b;
                std::memcpy(&b, &pi.col[k], 4);
                h = (h ^ b) * 0x100000001b3ull;
            }
            pi.ckey = h;
        }
        TRY(bb, doc_.get(pat, st_.intern("BBox")));
        TRY(xs, doc_.get(pat, st_.intern("XStep")));
        TRY(ys, doc_.get(pat, st_.intern("YStep")));
        if (!bb.is(Kind::Array) || bb.a != 4 || !xs.is_num() || !ys.is_num()) return false;
        for (int i = 0; i < 4; i++) pi.bbox[i] = rnum(st_.array(bb)[size_t(i)]);
        if (pi.bbox[0] > pi.bbox[2]) std::swap(pi.bbox[0], pi.bbox[2]);
        if (pi.bbox[1] > pi.bbox[3]) std::swap(pi.bbox[1], pi.bbox[3]);
        pi.xstep = std::fabs(xs.num());
        pi.ystep = std::fabs(ys.num());
        if (!(pi.xstep > 0) || !(pi.ystep > 0) || !std::isfinite(pi.xstep) || !std::isfinite(pi.ystep)) return false;
        Mat pm;
        TRY(mo, doc_.get(pat, st_.intern("Matrix")));
        if (mo.is(Kind::Array) && mo.a == 6) {
            auto a = st_.array(mo);
            pm = {a[0].num(), a[1].num(), a[2].num(), a[3].num(), a[4].num(), a[5].num()};
        }
        pi.m = pm.then(pat_base_);
        if (!pi.m.finite()) return false;
        TRY(r, doc_.get(pat, st_.intern("Resources")));
        pi.res = r;
        pi.obj = pat;
        return true;
    }

    // Renders one cell [bx0, bx0+xstep) × [by0, by0+ystep) at `res` pixels per pattern unit.
    Result<std::shared_ptr<Tile>> render_tile(const PatInfo &pi, double res) {
        auto t = std::make_shared<Tile>();
        t->xstep = pi.xstep;
        t->ystep = pi.ystep;
        t->bx0 = pi.bbox[0];
        t->by0 = pi.bbox[1];
        t->res = res;
        t->w = std::max(1, int(std::ceil(pi.xstep * res)));
        t->h = std::max(1, int(std::ceil(pi.ystep * res)));
        pc_->pixels += u64(t->w) * u64(t->h);
        if (pc_->pixels > (u64(1) << 28)) return fail(Err::Budget, "pattern tiles too large");
        double sx = t->w / pi.xstep, sy = t->h / pi.ystep;
        t->to_tile = {sx, 0, 0, -sy, -t->bx0 * sx, (t->by0 + pi.ystep) * sy};
        Canvas tc(t->w, t->h, true);
        auto data = doc_.stream_data(pi.obj);
        if (data) {
            u64 key = pi.obj.u;
            pc_->active.insert(key);
            pc_->depth++;
            Interp sub(doc_, tc, pc_, t->to_tile);
            TRY(rr, doc_.resolve(pi.res));
            double bb[4] = {pi.bbox[0], pi.bbox[1], pi.bbox[2], pi.bbox[3]};
            GState gb;
            auto r = sub.run_tile(Bytes{data->data(), data->size()}, rr, t->to_tile, bb, nullptr, pi.base(gb));
            pc_->depth--;
            pc_->active.erase(key);
            if (!r) return std::unexpected(r.error());
        }
        tc.flush();
        t->rgba.resize(size_t(t->w) * size_t(t->h) * 4);
        for (size_t i = 0; i < size_t(t->w) * size_t(t->h); i++) {
            t->rgba[i * 4] = tc.rgb[i * 3];
            t->rgba[i * 4 + 1] = tc.rgb[i * 3 + 1];
            t->rgba[i * 4 + 2] = tc.rgb[i * 3 + 2];
            t->rgba[i * 4 + 3] = tc.alpha[i];
        }
        return t;
    }

    // Average premultiplied colour of one cell (LOD for cells below a few pixels).
    Result<std::array<float, 4>> pattern_average(const PatInfo &pi) {
        u64 key = pi.ckey;
        auto it = pc_->avg.find(key);
        if (it != pc_->avg.end()) return it->second;
        std::array<float, 4> a{0, 0, 0, 0};
        if (pc_->depth < 64 && !pc_->active.count(pi.obj.u)) {
            static const double avg_px = getenv("PARROCHA_PATAVG") ? atof(getenv("PARROCHA_PATAVG")) : 16.0;
            double res = avg_px / std::max(pi.xstep, pi.ystep);
            TRY(t, render_tile(pi, res));
            double acc[4] = {0, 0, 0, 0};
            size_t n = size_t(t->w) * size_t(t->h);
            for (size_t i = 0; i < n; i++)
                for (int k = 0; k < 4; k++) acc[k] += t->rgba[i * 4 + size_t(k)];
            for (int k = 0; k < 4; k++) a[size_t(k)] = float(acc[k] / double(n));
        }
        pc_->avg[key] = a;
        return a;
    }

    // Whether the device box of a pattern cell's BBox under `cell`, widened by a pixel, is clear of the pixel box
    // [x0, x1) × [y0, y1). False when unsure (non-finite coordinates).
    static bool cell_misses(const Mat &cell, const double bb[4], int x0, int y0, int x1, int y1) {
        double cx0 = 1e300, cy0 = 1e300, cx1 = -1e300, cy1 = -1e300;
        for (Pt c : {Pt{bb[0], bb[1]}, Pt{bb[2], bb[1]}, Pt{bb[0], bb[3]}, Pt{bb[2], bb[3]}}) {
            const Pt q = cell.apply(c);
            if (!std::isfinite(q.x) || !std::isfinite(q.y)) return false;
            cx0 = std::min(cx0, q.x); cx1 = std::max(cx1, q.x);
            cy0 = std::min(cy0, q.y); cy1 = std::max(cy1, q.y);
        }
        return cx1 + 1 < x0 || cx0 - 1 > x1 || cy1 + 1 < y0 || cy0 - 1 > y1;
    }
    static inline const bool no_cull_ = getenv("PARROCHA_NOCELLCULL") != nullptr;
    // Paints mask `m` with the tiling pattern `pat`.
    // A shading's /BBox (in shading space, mapped to the device by `to_dev`) as a mask; false when it has none.
    bool shading_bbox(const Obj &sh, const Mat &to_dev, SpanMask *out) {
        auto bo = doc_.get(sh, st_.intern("BBox"));
        if (!bo || !bo->is(Kind::Array) || bo->a != 4) return false;
        double b[4];
        for (int i = 0; i < 4; i++) {
            auto v = doc_.resolve(st_.array(*bo)[size_t(i)]);
            if (!v || !v->is_num() || !std::isfinite(v->num())) return false;
            b[i] = v->num();
        }
        Path p;
        p.move({b[0], b[1]});
        p.line({b[2], b[1]});
        p.line({b[2], b[3]});
        p.line({b[0], b[3]});
        p.close();
        Polys poly;
        flatten(p, to_dev, tol(), poly);
        *out = rasterize(poly, Rule::NonZero, cv_.w, cv_.h);
        return true;
    }

    Result<bool> paint_pattern(const SpanMask &m, const Obj &pat, float ga, const float *ucol) {
        if (m.empty()) return true;
        if (pat.is(Kind::Dict)) {  // shading pattern (PatternType 2)
            TRY(pt, doc_.get(pat, st_.intern("PatternType")));
            TRY(sh, doc_.get(pat, st_.intern("Shading")));
            TRY(ty, doc_.get(sh, st_.intern("ShadingType")));
            if (!pt.is(Kind::Int) || pt.i != 2 || !ty.is(Kind::Int) || ty.i < 1 || ty.i > 7) { stats.skipped++; return true; }
            Mat pm;
            TRY(mo, doc_.get(pat, st_.intern("Matrix")));
            if (mo.is(Kind::Array) && mo.a == 6) {
                auto a = st_.array(mo);
                pm = {a[0].num(), a[1].num(), a[2].num(), a[3].num(), a[4].num(), a[5].num()};
            }
            SpanMask bbm;
            const bool has_bb = shading_bbox(sh, pm.then(pat_base_), &bbm);
            if (ty.i == 2 || ty.i == 3) {
                if (has_bb) return shade_axial_radial(sh, int(ty.i), pm.then(pat_base_), intersect(m, bbm), ga, true);
                return shade_axial_radial(sh, int(ty.i), pm.then(pat_base_), m, ga, true);
            }
            // Function-based and mesh shadings: drawn as by sh, in pattern space, clipped to the filled area.
            GState saved = g();
            g().clip = std::make_shared<SpanMask>(g().clip ? intersect(m, *g().clip) : m);
            if (has_bb) g().clip = std::make_shared<SpanMask>(intersect(*g().clip, bbm));
            g().ctm = pm.then(pat_base_);
            g().fa = ga;
            auto r = shade_obj(sh, Obj::null());
            g() = std::move(saved);
            return r;
        }
        PatInfo pi;
        TRY(ok, pattern_info(pat, pi, ucol));
        if (!ok) { stats.skipped++; return true; }
        u64 key = pi.obj.u;
        GState gb;
        const GState *base = pi.base(gb);
        if (pc_->active.count(key) || pc_->depth >= 64) return true;  // a pattern painting itself
        double ex = pi.m.expansion();
        double cell = ex * std::max(pi.xstep, pi.ystep);  // device pixels per cell
        static const bool no_samp = getenv("PARROCHA_NOPATSAMP") != nullptr;
        double ts0 = now();
        const int sn = no_samp || pi.uncol ? -1 : samp_compile(pi.obj);
        double ts1 = now();
        if (sn >= 0) samp_means(sn);
        const bool tr_compiled = sn >= 0 && getenv("PARROCHA_TRAZA") && now() - ts0 > 0.001;
        if (tr_compiled)
            fprintf(stderr, "pattern sampler: %zu nodes, compile %.3fs, means %.3fs\n", pc_->samp.size(), ts1 - ts0, now() - ts1);
        if (tr_compiled) {
            size_t mx = 0, tot = 0, rs = 0, rsn = 0, poly = 0, pat = 0;
            for (const auto &N : pc_->samp) {
                mx = std::max(mx, N.ops.size());
                tot += N.ops.size();
                for (const auto &o : N.ops) {
                    if (o.rectset) { rs++; rsn += o.rects.size(); }
                    else if (!o.rect) poly++;
                    pat += o.child >= 0;
                }
            }
            fprintf(stderr, "pattern sampler: ops %zu (max %zu per node), rectsets %zu (%zu rects), polys %zu, pattern-filled %zu\n", tot, mx, rs, rsn, poly, pat);
        }
        if (sn >= 0 && cell < samp_lod()) {
            const auto &a = pc_->samp[size_t(sn)].avg;
            if (a[3] <= 0.f) return true;
            float col[3] = {a[0] / a[3], a[1] / a[3], a[2] / a[3]};
            cv_.paint(m, col, ga * a[3], g().clip.get());
            return true;
        }
        static const double lod_px = getenv("PARROCHA_PATLOD") ? atof(getenv("PARROCHA_PATLOD")) : 3.0;
        if (sn < 0 && cell < lod_px) {
            TRY(a, pattern_average(pi));
            if (a[3] <= 0.f) return true;
            float col[3] = {a[0] / a[3], a[1] / a[3], a[2] / a[3]};
            cv_.paint(m, col, ga * a[3], g().clip.get());
            return true;
        }
        Mat inv;
        if (!pi.m.invert(&inv)) return true;
        // Direct mode: when few cells cover the area, draw them in device space (no resampling, and exact for
        // deep zooms where one cell is astronomically larger than the page).
        {
            int bx0 = cv_.w, by0 = m.y0, bx1 = 0, by1 = m.y0 + m.h;
            for (const Span &sp : m.spans) { bx0 = std::min(bx0, int(sp.x0)); bx1 = std::max(bx1, int(sp.x1)); }
            if (bx1 > bx0 && by1 > by0) {
                double kx0 = 1e300, kx1 = -1e300, ky0 = 1e300, ky1 = -1e300;
                for (Pt c : {Pt{double(bx0), double(by0)}, Pt{double(bx1), double(by0)}, Pt{double(bx0), double(by1)},
                             Pt{double(bx1), double(by1)}}) {
                    Pt q = inv.apply(c);
                    double kx = std::floor((q.x - pi.bbox[0]) / pi.xstep), ky = std::floor((q.y - pi.bbox[1]) / pi.ystep);
                    kx0 = fmin_i(kx0, kx); kx1 = fmax_i(kx1, kx);
                    ky0 = fmin_i(ky0, ky); ky1 = fmax_i(ky1, ky);
                }
                // A cell's BBox may overhang its step: widen by one cell on each side.
                kx0 -= 1; ky0 -= 1;
                if (std::isfinite(kx0) && std::isfinite(ky0) && (kx1 - kx0 + 1) * (ky1 - ky0 + 1) <= 16 && ga >= 1.f) {
                    // Opaque pattern: paint the cells straight onto the page, clipped to the filled area. Same pixels
                    // as compositing an intermediate canvas (normal blending), without allocating one per level.
                    auto clip0 = std::make_shared<SpanMask>(g().clip ? intersect(m, *g().clip) : m);
                    TRY(rr, doc_.resolve(pi.res));
                    auto data = doc_.stream_data(pi.obj);
                    if (data) {
                        pc_->active.insert(key);
                        pc_->depth++;
                        for (double ky = ky0; ky <= ky1; ky++)
                            for (double kx = kx0; kx <= kx1; kx++) {
                                Mat cell = Mat{1, 0, 0, 1, kx * pi.xstep, ky * pi.ystep}.then(pi.m);
                                // Everything a cell paints is clipped to its BBox: a cell whose BBox (one pixel wider
                                // for antialiasing) misses the filled area's box paints nothing. At deep zooms most of
                                // the widened grid is off the page, and each cell costs a run of its content.
                                if (!no_cull_ && cell_misses(cell, pi.bbox, bx0, by0, bx1, by1)) continue;
                                Interp sub(doc_, cv_, pc_, cell);
                                double bb[4] = {pi.bbox[0], pi.bbox[1], pi.bbox[2], pi.bbox[3]};
                                (void)sub.run_tile(Bytes{data->data(), data->size()}, rr, cell, bb, clip0, base);
                            }
                        pc_->depth--;
                        pc_->active.erase(key);
                    }
                    return true;
                }
                if (std::isfinite(kx0) && std::isfinite(ky0) && (kx1 - kx0 + 1) * (ky1 - ky0 + 1) <= 16) {
                    int w = bx1 - bx0, h = by1 - by0;
                    Canvas sc(w, h, true);
                    Mat shift{1, 0, 0, 1, -double(bx0), -double(by0)};
                    TRY(rr, doc_.resolve(pi.res));
                    auto data = doc_.stream_data(pi.obj);
                    if (data) {
                        pc_->active.insert(key);
                        pc_->depth++;
                        for (double ky = ky0; ky <= ky1; ky++)
                            for (double kx = kx0; kx <= kx1; kx++) {
                                Mat cell = Mat{1, 0, 0, 1, kx * pi.xstep, ky * pi.ystep}.then(pi.m).then(shift);
                                Interp sub(doc_, sc, pc_, cell);
                                double bb[4] = {pi.bbox[0], pi.bbox[1], pi.bbox[2], pi.bbox[3]};
                                (void)sub.run_tile(Bytes{data->data(), data->size()}, rr, cell, bb, nullptr, base);
                            }
                        pc_->depth--;
                        pc_->active.erase(key);
                    }
                    sc.flush();
                    auto shader = [&](int y, int x0, int x1, float *out) {
                        for (int x = x0; x < x1; x++, out += 4) {
                            int sx = x - bx0, sy = y - by0;
                            if (sx < 0 || sy < 0 || sx >= w || sy >= h) { out[0] = out[1] = out[2] = out[3] = 0; continue; }
                            size_t i = size_t(sy) * size_t(w) + size_t(sx);
                            out[0] = sc.rgb[i * 3]; out[1] = sc.rgb[i * 3 + 1]; out[2] = sc.rgb[i * 3 + 2];
                            out[3] = sc.alpha[i];
                        }
                    };
                    cv_.paint_shader(m, shader, ga, g().clip.get());
                    return true;
                }
            }
        }
        if (sn >= 0) {
            const double pix = 1.0 / ex;  // a device pixel in pattern units
            static const bool no_uniform = getenv("PARROCHA_NOSAMPUNI") != nullptr;
            // Box filter of each pixel (samp_area) where the pattern allows it; PARROCHA_NOSAMPAREA=1: 16 samples.
            static const bool area_on = !no_uniform && getenv("PARROCHA_NOSAMPAREA") == nullptr;
            static const bool tr_samp = getenv("PARROCHA_TRAZA") != nullptr;
            static const bool no_period = getenv("PARROCHA_NOPATPERIOD") != nullptr;
            const double spx = std::fabs(pi.m.a * pi.xstep), spy = std::fabs(pi.m.d * pi.ystep);
            const double rpx = std::round(spx), rpy = std::round(spy);
            int bx0 = cv_.w, bx1 = 0;
            for (const Span &sp : m.spans) { bx0 = std::min(bx0, int(sp.x0)); bx1 = std::max(bx1, int(sp.x1)); }
            const double area = double(std::max(0, bx1 - bx0)) * double(m.h);
            const bool periodic = !no_period && pi.m.b == 0 && pi.m.c == 0 && rpx >= 4 && rpy >= 4 && rpx <= 4096 && rpy <= 4096 &&
                std::fabs(spx - rpx) <= 1e-9 * rpx && std::fabs(spy - rpy) <= 1e-9 * rpy && rpx * rpy * 8 <= area;
            // Speed first: the filter costs a few times the samples per pixel. A periodic fill shades one period of
            // pixels (below), so there its cost is bounded; elsewhere it is kept for fills up to
            // PARROCHA_SAMPAREAPX pixels (default 16384; 0: no limit) and larger ones take the 16 samples. The rule
            // depends only on the fill's geometry: the output does not vary between runs.
            static const double area_px = getenv("PARROCHA_SAMPAREAPX") ? atof(getenv("PARROCHA_SAMPAREAPX")) : 16384;
            u64 fill_px = 0;
            for (const Span &sp : m.spans) fill_px += u64(sp.x1 - sp.x0);
            bool box_filter = area_on && (periodic || area_px <= 0 || double(fill_px) <= area_px);
            // Fine tables (fine_prepare) take the cost of the cells a few pixels across, most of the filter's: with
            // them, the larger fills are box-filtered too. Only those read them (the others integrate exactly).
            fine_on_ = area_on && !box_filter;  // (the tables read the finer ones below them as they are built)
            if (fine_on_) fine_on_ = fine_prepare(sn, pix, inv);
            if (fine_on_) box_filter = true;
            if (tr_samp && area_on)
                fprintf(stderr, "pattern sampler: box filter %s (%s, %llu px)\n", box_filter ? "on" : "off",
                        periodic ? "periodic" : "not periodic", (unsigned long long)fill_px);
            std::atomic<u64> uni_hits{0}, uni_miss{0};
            auto shader = [&, sn, pix](int y, int x0, int x1, float *out) {
#ifdef __AVX2__
                static const bool scalar = getenv("PARROCHA_NOSAMPSIMD") != nullptr;
                if (!no_uniform && !scalar) {
                    auto quad = [](const Mat &t, double xa, double xb, double ya, double yb, __m256d *qx, __m256d *qy) {
                        const __m256d X = _mm256_setr_pd(xa, xb, xb, xa), Y = _mm256_setr_pd(ya, ya, yb, yb);
                        *qx = affine4(t.a, t.c, t.e, X, Y);
                        *qy = affine4(t.b, t.d, t.f, X, Y);
                    };
                    for (int x = x0; x < x1; x++, out += 4) {
                        __m256d qx, qy;
                        if (!box_filter) quad(inv, x + 0.125, x + 0.875, y + 0.125, y + 0.875, &qx, &qy);
                        if (box_filter) quad(inv, x, x + 1.0, y, y + 1.0, &qx, &qy);  // the whole pixel
                        SampPath path;
                        if (samp_uniform4(sn, qx, qy, pix, 0, out, &path, box_filter ? samp_cut() : samp_lod())) { if (tr_samp) uni_hits++; continue; }
                        if (tr_samp) uni_miss++;
                        const SampStart st = path.start(sn, inv, pix, *pc_);
                        if (box_filter && pixel_area(st, x, y, out)) continue;
                        __m128 acc = _mm_setzero_ps();
                        for (int qj = 0; qj < 2; qj++)
                            for (int qi = 0; qi < 2; qi++) {
                                // The quarter's samples are its four corners.
                                const double a0 = qi * 0.5 + 0.125, b0 = qj * 0.5 + 0.125;
                                quad(st.m, x + a0, x + (a0 + 0.25), y + b0, y + (b0 + 0.25), &qx, &qy);
                                float c[4];
                                if (samp_uniform4(st.node, qx, qy, st.pix, 0, c, nullptr, samp_lod())) {
                                    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_set1_ps(4.f), _mm_loadu_ps(c)));
                                    continue;
                                }
                                __m128 l[4];
                                samp_at4(st.node, qx, qy, st.pix, 0, 15, l);
                                for (int k : {0, 1, 3, 2}) acc = _mm_add_ps(acc, l[k]);  // in rows, as the scalar loop
                            }
                        _mm_storeu_ps(out, _mm_div_ps(acc, _mm_set1_ps(16.f)));
                    }
                    return;
                }
#endif
                for (int x = x0; x < x1; x++, out += 4) {
                    SampStart st{sn, inv, pix};
                    if (!no_uniform) {
                        // The footprint of the 16 samples (their convex hull, inset from the pixel's corners), or
                        // for the box filter the whole pixel.
                        const double e0 = box_filter ? 0.0 : 0.125, e1 = box_filter ? 1.0 : 0.875;
                        const Pt c[4] = {inv.apply({x + e0, y + e0}), inv.apply({x + e1, y + e0}),
                                         inv.apply({x + e1, y + e1}), inv.apply({x + e0, y + e1})};
                        SampPath path;
                        if (samp_uniform(sn, c, pix, 0, out, &path, box_filter ? samp_cut() : samp_lod())) { if (tr_samp) uni_hits++; continue; }
                        if (tr_samp) uni_miss++;
                        st = path.start(sn, inv, pix, *pc_);
                        if (box_filter && pixel_area(st, x, y, out)) continue;
                    }
                    const Mat &sm = st.m;
                    // Quarter by quarter (4 samples each): a uniform quarter needs no sampling either.
                    float acc[4] = {0, 0, 0, 0};
                    for (int qj = 0; qj < 2; qj++)
                        for (int qi = 0; qi < 2; qi++) {
                            const double a0 = qi * 0.5 + 0.125, a1 = a0 + 0.25, b0 = qj * 0.5 + 0.125, b1 = b0 + 0.25;
                            if (!no_uniform) {
                                const Pt c[4] = {sm.apply({x + a0, y + b0}), sm.apply({x + a1, y + b0}),
                                                 sm.apply({x + a1, y + b1}), sm.apply({x + a0, y + b1})};
                                float l[4];
                                if (samp_uniform(st.node, c, st.pix, 0, l, nullptr, samp_lod())) {
                                    for (int k = 0; k < 4; k++) acc[k] += 4 * l[k];
                                    continue;
                                }
                            }
                            for (int j = 2 * qj; j < 2 * qj + 2; j++)
                                for (int i = 2 * qi; i < 2 * qi + 2; i++) {
                                    Pt q = sm.apply({x + (i + 0.5) / 4, y + (j + 0.5) / 4});
                                    float l[4];
                                    samp_at(st.node, q.x, q.y, st.pix, 0, l);
                                    for (int k = 0; k < 4; k++) acc[k] += l[k];
                                }
                        }
                    for (int k = 0; k < 4; k++) out[k] = acc[k] / 16.f;
                }
            };
            double tp0 = now();
            // Periodic tiling: when one step of the pattern is a whole number of device pixels along each axis
            // (no rotation or shear), pixel (x + px, y) samples the pattern at the same cell positions as (x, y),
            // so one period of pixels is sampled and repeated. The repeated colours are those of the cell
            // positions themselves: they can differ from sampling each pixel only where rounding of the device ->
            // pattern transform would put a sample on the other side of an edge. PARROCHA_NOPATPERIOD=1 turns
            // it off.
            if (periodic) {
                const int px = int(rpx), py = int(rpy), X0 = bx0, Y0 = m.y0;
                std::vector<float> tile(size_t(px) * size_t(py) * 4);
                Pool::get().parallel_for(py, [&](int j) { shader(Y0 + j, X0, X0 + px, tile.data() + size_t(j) * size_t(px) * 4); });
                auto rep = [&](int y, int x0, int x1, float *out) {
                    const int j = ((y - Y0) % py + py) % py;
                    const float *row = tile.data() + size_t(j) * size_t(px) * 4;
                    int i = ((x0 - X0) % px + px) % px;
                    for (int x = x0; x < x1;) {  // whole runs of the tile row
                        const int k = std::min(px - i, x1 - x);
                        std::memcpy(out, row + size_t(i) * 4, size_t(k) * 4 * sizeof(float));
                        out += size_t(k) * 4;
                        x += k;
                        i = 0;
                    }
                };
                cv_.paint_shader(m, rep, ga, g().clip.get());
                if (tr_samp) fprintf(stderr, "pattern sampler: period %dx%d px, shade %.3fs, uniform %llu px, sampled %llu px\n", px, py, now() - tp0, (unsigned long long)uni_hits.load(), (unsigned long long)uni_miss.load());
                return true;
            }
            // A sampled pixel costs a few hundred ns: spread even small areas over the workers.
            cv_.paint_shader(m, shader, ga, g().clip.get(), 1024);
            if (getenv("PARROCHA_TRAZA")) fprintf(stderr, "pattern sampler: shade %.3fs, uniform %llu px, sampled %llu px\n", now() - tp0, (unsigned long long)uni_hits.load(), (unsigned long long)uni_miss.load());
            return true;
        }
        static const double res_k = getenv("PARROCHA_PATRES") ? atof(getenv("PARROCHA_PATRES")) : 2.0;
        double res = std::min(res_k * ex, 2048.0 / std::max(pi.xstep, pi.ystep));
        // Reuse a tile rendered for the same pattern at (nearly) the same resolution.
        u64 tkey = pi.ckey * 1315423911u ^ u64(std::llround(std::log2(res) * 16));
        std::shared_ptr<Tile> tile;
        auto it = pc_->tiles.find(tkey);
        if (it != pc_->tiles.end()) tile = it->second;
        else {
            TRY(t, render_tile(pi, res));
            tile = t;
            pc_->tiles[tkey] = tile;
        }
        const Tile &T = *tile;
        const double ixs = 1.0 / T.xstep, iys = 1.0 / T.ystep;
        auto shader = [&](int y, int x0, int x1, float *out) {
            for (int x = x0; x < x1; x++, out += 4) {
                float acc[4] = {0, 0, 0, 0};
                for (int j = 0; j < 4; j++)
                    for (int i = 0; i < 4; i++) {
                        Pt q = inv.apply({x + (i + 0.5) / 4, y + (j + 0.5) / 4});
                        double du = q.x - T.bx0, dv = q.y - T.by0;
                        double u = du - std::floor(du * ixs) * T.xstep, v = dv - std::floor(dv * iys) * T.ystep;
                        int tx = std::clamp(int(u / T.xstep * T.w), 0, T.w - 1);
                        int ty = std::clamp(int((1 - v / T.ystep) * T.h), 0, T.h - 1);
                        const float *p = T.rgba.data() + (size_t(ty) * size_t(T.w) + size_t(tx)) * 4;
                        acc[0] += p[0]; acc[1] += p[1]; acc[2] += p[2]; acc[3] += p[3];
                    }
                for (int k = 0; k < 4; k++) out[k] = acc[k] / 16.f;
            }
        };
        cv_.paint_shader(m, shader, ga, g().clip.get());
        return true;
    }

    // Loads a function usable for shading: a single FunctionType 4 for now.
    Result<std::shared_ptr<Type4>> load_function(const Obj &ref, int nin) {
        TRY(f, doc_.resolve(ref));
        if (!f.is(Kind::Stream)) return fail(Err::Unsupported, "function: only type 4 streams so far");
        u64 key = f.u;
        auto it = fn_cache_.find(key);
        if (it != fn_cache_.end()) return it->second;
        TRY(ft, doc_.get(f, st_.intern("FunctionType")));
        if (!ft.is(Kind::Int) || ft.i != 4) return fail(Err::Unsupported, "function: only type 4 so far");
        TRY(dom, doc_.get(f, st_.intern("Domain")));
        TRY(rng, doc_.get(f, st_.intern("Range")));
        if (!dom.is(Kind::Array) || !rng.is(Kind::Array) || dom.a != u32(2 * nin) || rng.a % 2 || rng.a == 0 ||
            rng.a > 32)
            return fail(Err::Syntax, "function: bad Domain/Range");
        auto code = doc_.stream_data(f);
        if (!code) return fail(Err::Syntax, "function: unreadable stream");
        double t0 = now();
        double dom_v[64] = {};
        for (u32 i = 0; i < dom.a && i < 16; i++) dom_v[i] = st_.array(dom)[i].num();
        TRY(fn, compile_type4(Bytes{code->data(), code->size()}, nin, int(rng.a / 2), dom_v));
        for (u32 i = 0; i < dom.a && i < 16; i++) fn->domain[i] = st_.array(dom)[i].num();
        for (u32 i = 0; i < rng.a; i++) fn->range[i] = st_.array(rng)[i].num();
        if (getenv("PARROCHA_TRAZA"))
            fprintf(stderr, "type4: %zu bytes → %zu units, %zu programs, %.3fs\n", code->size(), fn->units(),
                    fn->programs(), now() - t0);
        std::shared_ptr<Type4> sp(std::move(fn));
        fn_cache_[key] = sp;
        return sp;
    }

    // Any PDF function (or array of 1-output functions), for point evaluation. nin: expected inputs.
    Result<std::unique_ptr<PdfFn>> load_pdffn(const Obj &ref, int nin, int depth = 0) {
        if (depth > 8) return fail(Err::Budget, "function nesting");
        TRY(f, doc_.resolve(ref));
        auto F = std::make_unique<PdfFn>();
        F->nin = nin;
        if (f.is(Kind::Array)) {
            F->type = -1;
            for (const Obj &e : arr(f)) {
                TRY(sub, load_pdffn(e, nin, depth + 1));
                // ISO 32000 §7.10: an array of functions holds n one-output functions; of a member with more,
                // its first output is used (PdfFn::eval).
                F->subs.push_back(std::move(sub));
            }
            if (F->subs.empty() || F->subs.size() > size_t(PdfFn::kMaxOut))
                return fail(Err::Syntax, "function array: empty or too many members");
            F->nout = int(F->subs.size());
            for (int i = 0; i < 2 * nin && i < 64; i++) F->dom[i] = (i & 1) ? 1e300 : -1e300;
            return F;
        }
        if (!f.is(Kind::Dict) && !f.is(Kind::Stream)) return fail(Err::Syntax, "function: not a dictionary");
        auto nums = [&](const char *k) -> Result<std::vector<double>> {
            TRY(a, doc_.get(f, st_.intern(k)));
            std::vector<double> v;
            if (a.is(Kind::Array))
                for (const Obj &e : arr(a)) { TRY(r, doc_.resolve(e)); v.push_back(r.num()); }
            return v;
        };
        TRY(ft, doc_.get(f, st_.intern("FunctionType")));
        if (!ft.is(Kind::Int)) return fail(Err::Syntax, "function: no FunctionType");
        F->type = int(ft.i);
        TRY(dom, nums("Domain"));
        if (dom.size() >= 2) { nin = std::min(int(dom.size() / 2), 32); F->nin = nin; }
        for (int i = 0; i < 2 * nin && i < 64; i++) F->dom[i] = i < int(dom.size()) ? dom[size_t(i)] : (i & 1);
        TRY(rng, nums("Range"));
        if (rng.size() >= 2) {
            F->has_rng = true;
            F->nout = std::min(int(rng.size() / 2), 16);
            for (int i = 0; i < 2 * F->nout; i++) F->rng[i] = rng[size_t(i)];
        }
        switch (F->type) {
        case 2: {
            TRY(c0, nums("C0"));
            TRY(c1, nums("C1"));
            F->c0 = c0.empty() ? std::vector<double>{0} : c0;
            F->c1 = c1.empty() ? std::vector<double>{1} : c1;
            F->nout = int(std::max(F->c0.size(), F->c1.size()));
            if (F->nout > PdfFn::kMaxOut) return fail(Err::Syntax, "function 2: too many outputs");
            TRY(n, doc_.get(f, st_.intern("N")));
            F->N = n.num();
            return F;
        }
        case 3: {
            TRY(fs, doc_.get(f, st_.intern("Functions")));
            if (!fs.is(Kind::Array) || fs.a == 0) return fail(Err::Syntax, "function 3: no Functions");
            for (const Obj &e : arr(fs)) {
                TRY(sub, load_pdffn(e, 1, depth + 1));
                F->subs.push_back(std::move(sub));
            }
            TRY(b, nums("Bounds"));
            TRY(e, nums("Encode"));
            F->bounds = b;
            F->enc = e;
            if (F->bounds.size() + 1 != F->subs.size() || F->enc.size() < 2 * F->subs.size())
                return fail(Err::Syntax, "function 3: bad Bounds/Encode");
            if (!F->has_rng) F->nout = F->subs[0]->nout;
            if (F->nout > PdfFn::kMaxOut) return fail(Err::Syntax, "function 3: too many outputs");
            return F;
        }
        case 4: {
            auto t4r = load_function(f, nin);
            if (!t4r) {
                // Programs outside the compiler's model (a stack depth that depends on the branch taken) are
                // interpreted point by point.
                if (!f.is(Kind::Stream) || !F->has_rng) return std::unexpected(t4r.error());
                auto code = doc_.stream_data(f);
                if (!code) return std::unexpected(t4r.error());
                auto ps = std::make_shared<PsCalc>();
                if (!ps->parse(Bytes{code->data(), code->size()})) return std::unexpected(t4r.error());
                if (getenv("PARROCHA_TRAZA")) fprintf(stderr, "type4: interpreted (%s)\n", t4r.error().what);
                F->ps = std::move(ps);
                return F;
            }
            auto t4 = *t4r;
            if (t4->nout > PdfFn::kMaxOut) return fail(Err::Syntax, "function 4: too many outputs");
            F->t4 = t4;
            F->nout = t4->nout;
            F->t4s = t4->make_scratch();
            F->t4in.assign(size_t(nin) * Type4::LANES, 0.0);
            F->t4out.assign(size_t(F->nout) * Type4::LANES, 0.0);
            return F;
        }
        case 0: {
            if (!f.is(Kind::Stream) || !F->has_rng) return fail(Err::Syntax, "function 0: not a stream");
            TRY(sz, nums("Size"));
            TRY(bps, doc_.get(f, st_.intern("BitsPerSample")));
            int bits = bps.is(Kind::Int) ? int(bps.i) : 8;
            if (nin > 8 || int(sz.size()) != nin || !(bits == 1 || bits == 2 || bits == 4 || bits == 8 || bits == 12 || bits == 16 || bits == 24 || bits == 32))
                return fail(Err::Syntax, "function 0: bad Size/BitsPerSample");
            size_t total = size_t(F->nout);
            for (double s : sz) {
                if (!(s >= 1 && s <= 1 << 20)) return fail(Err::Syntax, "function 0: bad Size");
                F->size.push_back(int(s));
                total *= size_t(s);
                if (total > (1u << 24)) return fail(Err::Budget, "function 0: too many samples");
            }
            TRY(en, nums("Encode"));
            TRY(de, nums("Decode"));
            F->encode = en;
            if (F->encode.size() < size_t(2 * nin)) {
                F->encode.clear();
                for (int s : F->size) { F->encode.push_back(0); F->encode.push_back(s - 1); }
            }
            F->decode = de.size() >= size_t(2 * F->nout) ? de : std::vector<double>(F->rng, F->rng + 2 * F->nout);
            auto data = doc_.stream_data(f);
            if (!data) return fail(Err::Syntax, "function 0: unreadable samples");
            const std::vector<u8> &d = *data;
            F->samples.resize(total);
            double mx = std::ldexp(1.0, bits) - 1;
            u64 bitpos = 0;
            for (size_t i = 0; i < total; i++, bitpos += u64(bits)) {
                u64 v = 0;
                for (int b = 0; b < bits; b++) {
                    u64 p = bitpos + u64(b);
                    int bit = p / 8 < d.size() ? (d[p / 8] >> (7 - p % 8)) & 1 : 0;
                    v = v << 1 | u64(bit);
                }
                F->samples[i] = double(v) / mx;
            }
            return F;
        }
        }
        return fail(Err::Unsupported, "function type");
    }

    // Resolves a colour space object (name or array) to its component count and converter.
    Result<CSInfo> parse_cs(const Obj &csr, const Obj &res, int depth = 0) {
        CSInfo ci;
        if (depth > 8) return ci;
        TRY(cs, doc_.resolve(csr));
        Obj fam = cs;
        if (cs.is(Kind::Array) && cs.a > 0) { TRY(f0, doc_.resolve(st_.array(cs)[0])); fam = f0; }
        if (!fam.is(Kind::Name)) return ci;
        auto f = st_.name_str(fam.a);
        auto arg = [&](size_t i) -> Result<Obj> {
            if (!cs.is(Kind::Array) || cs.a <= i) return Obj::null();
            return doc_.resolve(st_.array(cs)[i]);
        };
        auto device = [&](int n) { ci.n = n; return ci; };
        if (f == "DeviceGray" || f == "G") return device(1);
        if (f == "DeviceRGB" || f == "RGB") return device(3);
        if (f == "CalRGB" || f == "CalGray") {
            // PARROCHA_NOCAL=1: as DeviceRGB / DeviceGray.
            static const bool nocal = getenv("PARROCHA_NOCAL") != nullptr;
            const bool rgbk = f == "CalRGB";
            TRY(d, arg(1));
            if (nocal || !d.is(Kind::Dict)) return device(rgbk ? 3 : 1);
            auto conv = std::make_shared<ColorConv>();
            conv->k = ColorConv::Cal;
            conv->nin = rgbk ? 3 : 1;
            auto nums = [&](const char *key, double *dst, u32 n) -> Result<bool> {
                TRY(a, doc_.get(d, st_.intern(key)));
                if (n == 1 && a.is_num()) { dst[0] = a.num(); return true; }
                if (!a.is(Kind::Array) || a.a != n) return false;
                for (u32 i = 0; i < n; i++) {
                    TRY(e, doc_.resolve(st_.array(a)[i]));
                    if (!e.is_num() || !std::isfinite(e.num())) return false;
                    dst[i] = e.num();
                }
                return true;
            };
            TRY(okw, nums("WhitePoint", conv->wp, 3));
            if (!okw || conv->wp[1] <= 0) return device(rgbk ? 3 : 1);
            TRYV(nums("Gamma", conv->gamma, rgbk ? 3 : 1));
            if (rgbk) TRYV(nums("Matrix", conv->mtx, 9));
            for (double &gm : conv->gamma) if (!(gm > 0 && gm < 100)) gm = 1;
            ci.n = conv->nin;
            ci.conv = conv;
            return ci;
        }
        if (f == "DeviceCMYK" || f == "CMYK") return device(4);
        if (f == "Pattern") {
            if (cs.is(Kind::Array) && cs.a >= 2) {
                TRY(b, arg(1));
                TRY(bci, parse_cs(b, res, depth + 1));
                if (!bci.pattern && bci.n >= 1) { ci.under_n = bci.n; ci.under_conv = bci.conv; }
            }
            ci.pattern = true;
            ci.n = 0;
            return ci;
        }
        if (!cs.is(Kind::Array)) {
            // A named resource (e.g. /CS0 inside an Indexed base).
            TRY(r, resource(res, "ColorSpace", Bytes{reinterpret_cast<const u8 *>(f.data()), f.size()}));
            if (r.is(Kind::Null)) return device(1);
            return parse_cs(r, res, depth + 1);
        }
        if (f == "ICCBased") {
            TRY(icc, arg(1));
            Obj nn = st_.get(icc, n_N_);
            return device(nn.is(Kind::Int) && (nn.i == 1 || nn.i == 3 || nn.i == 4) ? int(nn.i) : 3);
        }
        auto conv = std::make_shared<ColorConv>();
        if (f == "Lab") {
            conv->k = ColorConv::Lab;
            conv->nin = 3;
            TRY(d, arg(1));
            if (d.is(Kind::Dict)) {
                TRY(wp, doc_.get(d, st_.intern("WhitePoint")));
                if (wp.is(Kind::Array) && wp.a == 3) for (int i = 0; i < 3; i++) conv->wp[i] = st_.array(wp)[size_t(i)].num();
                TRY(rg, doc_.get(d, st_.intern("Range")));
                if (rg.is(Kind::Array) && rg.a == 4) for (int i = 0; i < 4; i++) conv->range[i] = st_.array(rg)[size_t(i)].num();
            }
            conv->init[1] = std::clamp(0.0, conv->range[0], conv->range[1]);
            conv->init[2] = std::clamp(0.0, conv->range[2], conv->range[3]);
        } else if (f == "Separation" || f == "DeviceN") {
            conv->k = ColorConv::Tint;
            TRY(names, arg(1));
            conv->nin = f == "Separation" ? 1 : names.is(Kind::Array) ? std::clamp(int(names.a), 1, 32) : 1;  // DeviceN: up to 32 colorants
            TRY(alt, arg(2));
            TRY(altci, parse_cs(alt, res, depth + 1));
            if (altci.pattern || altci.n < 1) return device(1);
            conv->base = altci.conv;
            if (!conv->base) {
                conv->base = std::make_shared<ColorConv>();
                conv->base->dev_n = altci.n;
                conv->base->nin = altci.n;
            }
            TRY(fr, arg(3));
            auto fn = load_pdffn(fr, conv->nin);
            if (!fn) return device(1);
            conv->fn = std::move(*fn);
            for (int i = 0; i < conv->nin; i++) conv->init[i] = 1;
        } else if (f == "Indexed" || f == "I") {
            conv->k = ColorConv::Indexed;
            conv->nin = 1;
            TRY(b, arg(1));
            TRY(bci, parse_cs(b, res, depth + 1));
            if (bci.pattern || bci.n < 1) return device(1);
            conv->base = bci.conv;
            if (!conv->base) {
                conv->base = std::make_shared<ColorConv>();
                conv->base->dev_n = bci.n;
                conv->base->nin = bci.n;
            }
            TRY(hv, arg(2));
            conv->hival = std::clamp(int(hv.num()), 0, 255);
            TRY(lk, arg(3));
            if (lk.is(Kind::String)) {
                auto s = st_.str(lk);
                conv->lut.assign(s.begin(), s.end());
            } else if (lk.is(Kind::Stream)) {
                auto d = doc_.stream_data(lk);
                if (d) conv->lut = std::move(*d);
            }
        } else {
            return device(1);
        }
        ci.n = conv->nin;
        ci.conv = conv;
        return ci;
    }

    // Free-form (4) and lattice (5) Gouraud meshes, point-sampled at pixel centres in painter's order. Triangles in
    // such meshes are usually smaller than a pixel; each covers the centres inside it with its interpolated colour.
    Result<bool> shade_mesh(const Obj &sh, int type) {
        if (!sh.is(Kind::Stream)) return true;
        struct MT {
            double t0 = now();
            ~MT() { if (getenv("PARROCHA_TRAZA")) fprintf(stderr, "shade_mesh total %.3fs\n", now() - t0); }
        } mt_total;
        auto geti = [&](const char *k, i64 def) -> i64 {
            auto v = doc_.get(sh, st_.intern(k));
            return v && v->is(Kind::Int) ? v->i : def;
        };
        int bpc = int(geti("BitsPerCoordinate", 0)), bpcomp = int(geti("BitsPerComponent", 0));
        int bpf = int(geti("BitsPerFlag", 8));
        i64 vpr = geti("VerticesPerRow", 0);
        TRY(fo, doc_.get(sh, st_.intern("Function")));
        TRY(cso, doc_.get(sh, st_.intern("ColorSpace")));
        int nc = 3;
        if (cso.is(Kind::Name)) {
            auto f = st_.name_str(cso.a);
            nc = f == "DeviceGray" ? 1 : f == "DeviceCMYK" ? 4 : 3;
        }
        // Parametric meshes (one t per vertex, through /Function) and special colour spaces: colours through
        // PdfFn and the space's converter. Device spaces without a function keep the plain path.
        std::unique_ptr<PdfFn> mfn;
        std::shared_ptr<ColorConv> mconv;
        int mspace = nc;
        {
            CSInfo mci;
            if (cso.is(Kind::Array)) { TRY(c, parse_cs(cso, Obj::null())); mci = c; }
            else if (cso.is(Kind::Name)) mci.n = nc;
            if (mci.pattern || mci.n < 1) { stats.skipped++; return true; }
            mconv = mci.conv;
            mspace = mci.n;
            if (!mconv) nc = mspace == 1 || mspace == 3 || mspace == 4 ? mspace : 3;
            if (!fo.is(Kind::Null)) {
                auto f = load_pdffn(fo, 1);
                if (!f || (*f)->nout < mspace) { stats.skipped++; return true; }
                mfn = std::move(*f);
                nc = 1;
            } else if (mconv) {
                nc = mspace;
            }
            if (nc > 6) { stats.skipped++; return true; }
        }
        std::mutex mfn_mu;
        auto mesh_rgb = [&](const double *c, float *out) {
            if (mfn) {
                double o[32] = {};
                {
                    std::lock_guard<std::mutex> lk(mfn_mu);
                    mfn->eval(c, o);
                }
                if (mconv) mconv->rgb(o, out);
                else to_rgb(o, mspace, out);
            } else if (mconv) {
                mconv->rgb(c, out);
            } else {
                to_rgb(c, nc, out);
            }
        };
        TRY(dec, doc_.get(sh, st_.intern("Decode")));
        if (!dec.is(Kind::Array) || dec.a < u32(4 + 2 * nc)) return true;
        double D[16];
        for (int i = 0; i < 4 + 2 * nc && i < 16; i++) D[i] = st_.array(dec)[size_t(i)].num();
        bool ok_bits = (bpc == 1 || bpc == 2 || bpc == 4 || bpc == 8 || bpc == 12 || bpc == 16 || bpc == 24 || bpc == 32) &&
                       (bpcomp >= 1 && bpcomp <= 16) && (type == 5 ? vpr >= 2 : (bpf == 2 || bpf == 4 || bpf == 8));
        if (!ok_bits) return true;
        double mtd = now();
        if (getenv("PARROCHA_TRAZA")) fprintf(stderr, "shade_mesh setup %.3fs\n", mtd - mt_total.t0);
        static const bool no_mesh_cache = getenv("PARROCHA_NOMESHCACHE") != nullptr;
        const StreamInfo &msi = st_.stream(sh);
        const Mat &CM = g().ctm;
        const double mkey[6] = {CM.a, CM.b, CM.c, CM.d, CM.e, CM.f};
        for (const auto &e : pc_->meshes) {
            if (no_mesh_cache || e.off != msi.offset || e.len != msi.length || e.type != type || e.W != cv_.w ||
                e.H != cv_.h || std::memcmp(e.m, mkey, sizeof mkey) != 0)
                continue;
            cv_.blend = g().bm;
            cv_.img_alpha = g().fa;
            cv_.paint_image(0, 0, cv_.w, cv_.h, e.img->data(), e.valid->data(), g().clip.get());
            cv_.blend = 0;
            cv_.img_alpha = 1;
            if (getenv("PARROCHA_TRAZA")) fprintf(stderr, "mesh type %d: reused from the mesh cache\n", type);
            return true;
        }
        // Lattice (type 5) set-up that needs no data, so the inflater's threads can measure each row as they
        // deliver it (below).
        const size_t bpv5 = size_t(2 * bpc + nc * bpcomp);
        double cmax = std::ldexp(1.0, bpc) - 1, kmax = std::ldexp(1.0, bpcomp) - 1;
        const Mat &M = g().ctm;
        auto rd_at = [](const u8 *base, size_t &pos, int nb) -> u64 {
            u64 v = 0;
            if (!(pos & 7) && !(nb & 7)) {
                const u8 *q = base + (pos >> 3);
                for (int i = 0; i < nb; i += 8) v = (v << 8) | *q++;
            } else {
                for (int i = 0; i < nb; i++, pos++) v = (v << 1) | ((base[pos >> 3] >> (7 - (pos & 7))) & 1);
                return v;
            }
            pos += size_t(nb);
            return v;
        };
        const bool c16 = bpc == 16 && bpv5 % 8 == 0;
        const double dx0 = D[0], dx1 = D[1] - D[0], dy0 = D[2], dy1 = D[3] - D[2], cm = cmax;
        const Mat MM = M;
        // Coordinates by table: a field of at most 16 bits takes at most 65536 values, so its decode (a
        // division) and its matrix products are computed once per value instead of at every vertex visit
        // (each vertex is visited about four times). The arithmetic is the same: M.apply is (a*x + c*y) + e
        // (no contraction), so ttx/tty hold the products and the sums are done as before. With an
        // axis-aligned matrix c*y is ±0, which leaves a*x unchanged unless a*x is 0 (then the sum is e, the
        // same, unless e is 0 too): there the device coordinate is one float per value (ftx/fty).
        static const bool no_tab = getenv("PARROCHA_NOMESHTAB") != nullptr;
        const bool tab = type == 5 && !no_tab && bpc <= 16 && (size_t(1) << bpc) <= std::max<u64>(256, msi.length / 16);
        // The tables are sized here and filled by build_tables, on its own thread while a big stream is inflated
        // (the inflater's first deliveries wait for it; PARROCHA_NOMESHTABASYNC builds them first).
        const size_t nv = tab ? size_t(1) << bpc : 0;
        std::vector<double, Canvas::NoInit<double>> ttx(2 * nv), tty(2 * nv);  // per value: {a*x, b*x} and {c*y, d*y}
        std::vector<float, Canvas::NoInit<float>> ftx(nv), fty(nv);
        bool ftab = false;
        // A float table that only rises (1) or only falls (-1), with no NaN and no -0 (equal entries are then the
        // same bits): the least and greatest of its values over a set of raw values are its values at their
        // least and greatest raw value.
        static const bool no_raw_rng = getenv("PARROCHA_NOMESHRAWRANGE") != nullptr;
        auto monotone = [](const auto &t) -> int {
            bool up = true, down = true;
            for (size_t u = 0; u < t.size(); u++) {
                if (t[u] != t[u] || (t[u] == 0 && std::signbit(t[u]))) return 0;
                if (u) {
                    up = up && t[u - 1] <= t[u];
                    down = down && t[u - 1] >= t[u];
                }
            }
            return up ? 1 : down ? -1 : 0;
        };
        int mono_x = 0, mono_y = 0;
        bool raw_rng = false;
        double mtt = 0;  // trace: time to build the tables
        std::atomic<bool> tables_ready{!tab};
        auto build_tables = [&](bool async) {
            const double t0 = now();
            std::atomic<bool> fok{MM.b == 0 && MM.c == 0};
            // On its own thread: the worker pool is started first if it was not yet (its workers then set up
            // while the probe runs; started later, they did so as the inflate ended, 2-5 ms in the way of the
            // passes after it), then one pass.
            if (async) Pool::get();
            const int ns = async ? 1 : int(std::min<size_t>(16, nv / 256 + 1));
            auto part = [&](int s) {
                bool ok = true;
                for (size_t u = nv * size_t(s) / size_t(ns); u < nv * size_t(s + 1) / size_t(ns); u++) {
                    const double x = dx0 + double(u) * dx1 / cm, y = dy0 + double(u) * dy1 / cm;
                    ttx[2 * u] = MM.a * x;
                    ttx[2 * u + 1] = MM.b * x;
                    tty[2 * u] = MM.c * y;
                    tty[2 * u + 1] = MM.d * y;
                    ftx[u] = float(ttx[2 * u] + MM.e);  // used only if fok
                    fty[u] = float(tty[2 * u + 1] + MM.f);
                    ok = ok && std::isfinite(x) && std::isfinite(y) && (ttx[2 * u] != 0 || MM.e != 0) &&
                         (tty[2 * u + 1] != 0 || MM.f != 0);
                }
                if (!ok) fok = false;
            };
            if (async) part(0);
            else Pool::get().parallel_for(ns, part);
            ftab = fok;
            mono_x = ftab && c16 && !no_raw_rng ? monotone(ftx) : 0;
            mono_y = mono_x ? monotone(fty) : 0;
            raw_rng = mono_x && mono_y;
            mtt = now() - t0;
            tables_ready.store(true, std::memory_order_release);
        };
        static const bool no_tab_async = getenv("PARROCHA_NOMESHTABASYNC") != nullptr;
        struct Joiner {
            std::thread t;
            ~Joiner() { if (t.joinable()) t.join(); }
        } tables_th;
        bool tab_async = false;
        if (tab) {
            tab_async = !no_tab_async && msi.length >= (u64(4) << 20);
            if (tab_async) tables_th.t = std::thread(build_tables, true);
            else build_tables(false);
        }
        const double *TX = ttx.data(), *TY = tty.data();
        const float *FX = ftx.data(), *FY = fty.data();
        auto xy_at = [&, c16, dx0, dx1, dy0, dy1, cm, MM, tab, TX, TY, FX, FY](const u8 *bp, size_t &pos, float *dx, float *dy) {
            if (tab) {
                unsigned u, v;
                if (c16) {
                    const u8 *q = bp + (pos >> 3);
                    u = (unsigned(q[0]) << 8) | q[1];
                    v = (unsigned(q[2]) << 8) | q[3];
                    pos += 32;
                } else {
                    u = unsigned(rd_at(bp, pos, bpc));
                    v = unsigned(rd_at(bp, pos, bpc));
                }
                if (ftab) {
                    *dx = FX[u];
                    *dy = FY[v];
                } else {
                    *dx = float((TX[2 * u] + TY[2 * v]) + MM.e);
                    *dy = float((TX[2 * u + 1] + TY[2 * v + 1]) + MM.f);
                }
                return;
            }
            double x, y;
            if (c16) {  // byte-aligned 16-bit coordinates (same arithmetic as the generic reader)
                const u8 *q = bp + (pos >> 3);
                x = dx0 + double((unsigned(q[0]) << 8) | q[1]) * dx1 / cm;
                y = dy0 + double((unsigned(q[2]) << 8) | q[3]) * dy1 / cm;
                pos += 32;
            } else {
                x = D[0] + double(rd_at(bp, pos, bpc)) * (D[1] - D[0]) / cmax;
                y = D[2] + double(rd_at(bp, pos, bpc)) * (D[3] - D[2]) / cmax;
            }
            Pt d = MM.apply({x, y});
            *dx = float(d.x);
            *dy = float(d.y);
        };
        constexpr i64 CW = 16;
        const i64 nck = type == 5 && vpr >= 2 ? (vpr - 1 + CW - 1) / CW : 0;
        // Each row's chunk ranges (4 floats per chunk: y lo, y hi, x lo, x hi over the chunk's vertices of that
        // row, NaN skipped: the running value never is one), from the vertices' device coordinates.
        auto row_ranges = [&](const u8 *base, size_t r, float *xs, float *ys, float *out) {
            if (raw_rng) {
                // Monotone coordinate tables: each chunk's least and greatest 16-bit raw values, looked up once.
                const size_t S = bpv5 / 8;
                const u8 *row = base + r * size_t(vpr) * S;
                for (i64 k = 0; k < nck; k++) {
                    const i64 ie = std::min(vpr - 1, (k + 1) * CW);
                    i64 i = k * CW;
                    unsigned ul = 65535, uh = 0, vl = 65535, vh = 0;
#if defined(__AVX2__)
                    if (S == 7 && ie - i == CW) {
                        // Four vertices per pair of 16-byte loads (bytes 0-13 and 14-27): their big-endian x and
                        // y as eight u16 lanes (x, y, x, y, ...); the chunk's shared last vertex below.
                        static_assert(CW == 16);
                        const __m128i sw = _mm_setr_epi8(1, 0, 3, 2, 8, 7, 10, 9, -1, -1, -1, -1, -1, -1, -1, -1);
                        __m128i lo = _mm_set1_epi16(-1), hi = _mm_setzero_si128();
                        const u8 *q = row + size_t(i) * 7;
                        for (int j = 0; j < CW; j += 4) {
                            const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i *>(q + 7 * j));
                            const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i *>(q + 7 * j + 14));
                            const __m128i xy = _mm_unpacklo_epi64(_mm_shuffle_epi8(a, sw), _mm_shuffle_epi8(b, sw));
                            lo = _mm_min_epu16(lo, xy);
                            hi = _mm_max_epu16(hi, xy);
                        }
                        lo = _mm_min_epu16(lo, _mm_srli_si128(lo, 8));
                        hi = _mm_max_epu16(hi, _mm_srli_si128(hi, 8));
                        lo = _mm_min_epu16(lo, _mm_srli_si128(lo, 4));
                        hi = _mm_max_epu16(hi, _mm_srli_si128(hi, 4));
                        ul = unsigned(_mm_extract_epi16(lo, 0));
                        vl = unsigned(_mm_extract_epi16(lo, 1));
                        uh = unsigned(_mm_extract_epi16(hi, 0));
                        vh = unsigned(_mm_extract_epi16(hi, 1));
                        i = ie;
                    }
#endif
                    for (; i <= ie; i++) {
                        const u8 *q = row + size_t(i) * S;
                        const unsigned u = (unsigned(q[0]) << 8) | q[1], v = (unsigned(q[2]) << 8) | q[3];
                        ul = std::min(ul, u);
                        uh = std::max(uh, u);
                        vl = std::min(vl, v);
                        vh = std::max(vh, v);
                    }
                    out[4 * k] = mono_y > 0 ? FY[vl] : FY[vh];
                    out[4 * k + 1] = mono_y > 0 ? FY[vh] : FY[vl];
                    out[4 * k + 2] = mono_x > 0 ? FX[ul] : FX[uh];
                    out[4 * k + 3] = mono_x > 0 ? FX[uh] : FX[ul];
                }
                return;
            }
            for (i64 i = 0; i < vpr; i++) {
                size_t pos = (r * size_t(vpr) + size_t(i)) * bpv5;
                xy_at(base, pos, &xs[size_t(i)], &ys[size_t(i)]);
            }
            for (i64 k = 0; k < nck; k++) {
                float lo = INFINITY, hi = -INFINITY, l = INFINITY, h = -INFINITY;
                const i64 ie = std::min(vpr - 1, (k + 1) * CW);
                i64 i = k * CW;
#if defined(__AVX2__)
                static_assert(CW == 16);
                if (ie - i == CW) {  // full chunk: 16 vertices in two vectors, then the shared last one
                    // min_ps(v, m) is v < m ? v : m, as below (NaN lanes keep m).
                    auto hmin = [](__m256 v) {
                        __m128 m = _mm_min_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
                        m = _mm_min_ps(m, _mm_movehl_ps(m, m));
                        return _mm_cvtss_f32(_mm_min_ss(m, _mm_shuffle_ps(m, m, 1)));
                    };
                    auto hmax = [](__m256 v) {
                        __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
                        m = _mm_max_ps(m, _mm_movehl_ps(m, m));
                        return _mm_cvtss_f32(_mm_max_ss(m, _mm_shuffle_ps(m, m, 1)));
                    };
                    const __m256 y0 = _mm256_loadu_ps(&ys[size_t(i)]), y1 = _mm256_loadu_ps(&ys[size_t(i) + 8]);
                    const __m256 x0 = _mm256_loadu_ps(&xs[size_t(i)]), x1 = _mm256_loadu_ps(&xs[size_t(i) + 8]);
                    const __m256 pinf = _mm256_set1_ps(INFINITY), ninf = _mm256_set1_ps(-INFINITY);
                    lo = hmin(_mm256_min_ps(y1, _mm256_min_ps(y0, pinf)));
                    hi = hmax(_mm256_max_ps(y1, _mm256_max_ps(y0, ninf)));
                    l = hmin(_mm256_min_ps(x1, _mm256_min_ps(x0, pinf)));
                    h = hmax(_mm256_max_ps(x1, _mm256_max_ps(x0, ninf)));
                    i = ie;
                }
#endif
                for (; i <= ie; i++) {
                    const float y = ys[size_t(i)], x = xs[size_t(i)];
                    lo = y < lo ? y : lo;
                    hi = y > hi ? y : hi;
                    l = x < l ? x : l;
                    h = x > h ? x : h;
                }
                out[4 * k] = lo;
                out[4 * k + 1] = hi;
                out[4 * k + 2] = l;
                out[4 * k + 3] = h;
            }
        };
        // Rows measured on the inflater's threads as they arrive (the bytes are still in cache), kept in a
        // reserved mapping sized for the largest output big_stream accepts (untouched pages cost nothing). A row
        // split between deliveries counts its bytes as they come; the delivery that completes it measures it.
        static const bool no_fuse = getenv("PARROCHA_NOMESHFUSE") != nullptr;
        const size_t row_bits = bpv5 * size_t(std::max<i64>(vpr, 0));
        const bool fuse = type == 5 && !no_fuse && nck > 0 && msi.length >= (u64(4) << 20) && row_bits % 8 == 0 && row_bits / 8 >= 64 && row_bits / 8 < (u64(1) << 31);
        std::unique_ptr<u8, MapFree> rmap{nullptr, MapFree{}};
        float *rrng = nullptr;
        std::atomic<u32> *rgot = nullptr;  // per row: bytes delivered so far, row_bits / 8 once measured
        size_t rcap = 0;
        // Also the strips' chunk ranges (srng: y lo, y hi, x lo, x hi, as four arrays of nrows * nck), mapped with
        // it before the inflate: mapped after it, as its buffers were being freed, they waited up to 4 ms.
        float *srng = nullptr;
        auto row_store = [&](size_t nrows) {
            const size_t n = nrows * (size_t(nck) * 32 + sizeof(u32));
            void *mp = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | PARROCHA_MAP_NORESERVE, -1, 0);
            if (mp == MAP_FAILED) return false;
            rmap = std::unique_ptr<u8, MapFree>(static_cast<u8 *>(mp), MapFree{n});
            rgot = reinterpret_cast<std::atomic<u32> *>(mp);  // zero pages: all counts 0
            rrng = reinterpret_cast<float *>(static_cast<u8 *>(mp) + nrows * sizeof(u32));
            srng = rrng + nrows * size_t(nck) * 4;
            rcap = nrows;
            return true;
        };
        std::function<void(const u8 *, u64, size_t)> on_rows = [&](const u8 *B, u64 pos, size_t n) {
            while (!tables_ready.load(std::memory_order_acquire)) std::this_thread::yield();
            const u64 RB = row_bits / 8;
            std::vector<float> xs(static_cast<size_t>(vpr)), ys(static_cast<size_t>(vpr));
            for (u64 r = pos / RB; r < rcap && r * RB < pos + n; r++) {
                const u64 a = std::max(pos, r * RB), b = std::min(pos + n, (r + 1) * RB);
                // memcpy above, then this add: whoever brings the count to RB sees all of the row's bytes.
                if (rgot[r].fetch_add(u32(b - a), std::memory_order_acq_rel) + (b - a) == RB)
                    row_ranges(B, size_t(r), xs.data(), ys.data(), rrng + size_t(r) * size_t(nck) * 4);
            }
        };
        // The output, mapped before the inflate (as it ends, its buffers are being freed: mappings made then wait).
        int W = cv_.w, H = cv_.h;
        std::vector<float, Canvas::NoInit<float>> img(size_t(W) * size_t(H) * 3);  // read only where valid: no zero fill
        std::vector<u8> valid(size_t(W) * size_t(H));
        // big_stream's output cap (64x the compressed length, at most 48 GiB): no more rows than that.
        const bool fused = fuse && row_store(size_t(std::min<u64>(msi.length * 64 + 1, u64(48) << 30) / (row_bits / 8) + 1));
        auto big = big_stream(sh, u64(4) << 20, fused ? &on_rows : nullptr);
        if (tables_th.t.joinable()) tables_th.t.join();
        decltype(doc_.stream_data(sh)) data;
        const u8 *bp;
        size_t nbits, bit = 0;
        if (big) {
            bp = big->b.p;
            nbits = big->b.n * 8;
        } else {
            data = doc_.stream_data(sh);
            if (!data) return true;
            bp = data->data();
            nbits = data->size() * 8;
        }
        if (getenv("PARROCHA_TRAZA")) fprintf(stderr, "mesh stream: %zu bytes, parallel %d, %.3fs\n", nbits / 8, int(bool(big)), now() - mtd);
        auto rd = [&](int nb, bool *ok) -> u64 {
            if (bit + size_t(nb) > nbits) { *ok = false; return 0; }
            u64 v = 0;
            if (!(bit & 7) && !(nb & 7)) {  // byte-aligned fast path (8/16/24/32-bit fields)
                const u8 *q = bp + (bit >> 3);
                for (int i = 0; i < nb; i += 8) v = (v << 8) | *q++;
                bit += size_t(nb);
                return v;
            }
            for (int i = 0; i < nb; i++, bit++) v = (v << 1) | ((bp[bit >> 3] >> (7 - (bit & 7))) & 1);
            return v;
        };
        // col: bit position of the colour components still to decode (lattice vertices decoded on the fly get
        // their colour only once a triangle sets a pixel); SIZE_MAX once c holds it.
        struct V { float x, y; mutable float c[3]; mutable size_t col = SIZE_MAX; };
        // Gray and RGB components of at most 8 bits by table: the same decode and clamp as to_rgb, per value.
        static const bool no_ctab = getenv("PARROCHA_NOMESHCTAB") != nullptr;
        const bool ctab = !no_ctab && !mfn && !mconv && (nc == 1 || nc == 3) && bpcomp <= 8;
        float ctv[3][256];
        if (ctab)
            for (int c = 0; c < nc; c++)
                for (int r = 0; r < (1 << bpcomp); r++) {
                    const double x = D[4 + 2 * c] + double(r) * (D[5 + 2 * c] - D[4 + 2 * c]) / kmax;
                    ctv[c][r] = float(std::clamp(std::isfinite(x) ? x : 0.0, 0.0, 1.0));
                }
        auto fill_c = [&](const V &v) {
            size_t pos = v.col;
            if (ctab) {
                for (int c = 0; c < nc; c++) {
                    unsigned r = 0;
                    if (!(pos & 7) && bpcomp == 8) r = bp[pos >> 3], pos += 8;
                    else
                        for (int i = 0; i < bpcomp; i++, pos++) r = (r << 1) | ((bp[pos >> 3] >> (7 - (pos & 7))) & 1);
                    v.c[c] = ctv[c][r];
                }
                if (nc == 1) v.c[1] = v.c[2] = v.c[0];
                v.col = SIZE_MAX;
                return;
            }
            double comp[8];
            for (int c = 0; c < nc; c++) {
                u64 r = 0;
                if (!(pos & 7) && !(bpcomp & 7)) {
                    const u8 *q = bp + (pos >> 3);
                    for (int i = 0; i < bpcomp; i += 8) r = (r << 8) | *q++;
                    pos += size_t(bpcomp);
                } else {
                    for (int i = 0; i < bpcomp; i++, pos++) r = (r << 1) | ((bp[pos >> 3] >> (7 - (pos & 7))) & 1);
                }
                comp[c] = D[4 + 2 * c] + double(r) * (D[5 + 2 * c] - D[4 + 2 * c]) / kmax;
            }
            mesh_rgb(comp, v.c);
            v.col = SIZE_MAX;
        };
        auto read_vertex = [&](V *v) -> bool {
            bool ok = true;
            double x = D[0] + double(rd(bpc, &ok)) * (D[1] - D[0]) / cmax;
            double y = D[2] + double(rd(bpc, &ok)) * (D[3] - D[2]) / cmax;
            double comp[8];
            for (int k = 0; k < nc; k++) comp[k] = D[4 + 2 * k] + double(rd(bpcomp, &ok)) * (D[5 + 2 * k] - D[4 + 2 * k]) / kmax;
            if (!ok) return false;
            Pt d = M.apply({x, y});
            v->x = float(d.x);
            v->y = float(d.y);
            mesh_rgb(comp, v->c);
            return true;
        };
        u64 tris = 0;
        // rev: triangles arrive in reverse painter's order, so a pixel already set keeps its value (the last
        // triangle over it in painter's order got there first) and is skipped before any arithmetic.
        static const bool sign_pre = getenv("PARROCHA_NOMESHPRE") == nullptr;
        // tl: the band's count of unset pixels per 8x8 tile (tw tiles a row), kept up to date when given.
        auto tri_band = [&](const V &a, const V &b, const V &c, int ylo, int yhi, bool rev = false, u8 *tl = nullptr,
                            int tw = 0) -> u32 {
            u32 set = 0;
            float y0 = fmin_i(a.y, fmin_i(b.y, c.y)), y1 = fmax_i(a.y, fmax_i(b.y, c.y));
            if (!(y1 >= float(ylo) && y0 <= float(yhi) + 1.f)) return 0;
            float x0 = fmin_i(a.x, fmin_i(b.x, c.x)), x1 = fmax_i(a.x, fmax_i(b.x, c.x));
            int ix0 = std::max(0, int(std::ceil(x0 - 0.5f))), ix1 = std::min(W - 1, int(std::floor(x1 - 0.5f)));
            int iy0 = std::max(ylo, int(std::ceil(y0 - 0.5f))), iy1 = std::min(yhi, int(std::floor(y1 - 0.5f)));
            if (ix0 > ix1 || iy0 > iy1) return 0;
            double area = double(b.x - a.x) * (c.y - a.y) - double(b.y - a.y) * (c.x - a.x);
            if (area == 0 || !std::isfinite(area)) return 0;
            bool have_c = false;
            for (int y = iy0; y <= iy1; y++)
                for (int x = ix0; x <= ix1; x++) {
                    if (rev && valid[size_t(y) * size_t(W) + size_t(x)]) continue;
                    double px = x + 0.5, py = y + 0.5;
                    const double n0 = double(b.x - px) * (c.y - py) - double(b.y - py) * (c.x - px);
                    const double n1 = double(c.x - px) * (a.y - py) - double(c.y - py) * (a.x - px);
                    // n / area < 0 exactly when n and area have opposite signs: with float inputs |area| < 2^260
                    // and a nonzero |n| > 2^-160, so the quotient never rounds to zero (NaN passes either way).
                    // Outside pixels skip the divisions.
                    if (sign_pre && (area > 0 ? (n0 < 0 || n1 < 0) : (n0 > 0 || n1 > 0))) continue;
                    double w0 = n0 / area;
                    double w1 = n1 / area;
                    double w2 = 1 - w0 - w1;
                    if (w0 < 0 || w1 < 0 || w2 < 0) continue;
                    if (!have_c) {
                        if (a.col != SIZE_MAX) fill_c(a);
                        if (b.col != SIZE_MAX) fill_c(b);
                        if (c.col != SIZE_MAX) fill_c(c);
                        have_c = true;
                    }
                    size_t i = size_t(y) * size_t(W) + size_t(x);
                    for (int k = 0; k < 3; k++) img[i * 3 + size_t(k)] = float(w0 * a.c[k] + w1 * b.c[k] + w2 * c.c[k]);
                    if (valid[i] == 0) {
                        set++;
                        if (tl) tl[size_t((y - ylo) >> 3) * size_t(tw) + size_t(x >> 3)]--;
                    }
                    valid[i] = 1;
                }
            return set;
        };
        auto tri = [&](const V &a, const V &b, const V &c) { tris++; tri_band(a, b, c, 0, H - 1); };
        if (type == 5) {
            // Decode the whole lattice, then rasterise in horizontal bands in parallel: each band walks the
            // triangles in painter's order, so every pixel sees the same sequence as a serial pass.
            // Lattice vertices are fixed-size bit records (no flags): rows decode in parallel from their offsets.
            const size_t bpv = bpv5;
            const size_t rows = nbits / (bpv * size_t(vpr));
            // Vertices are decoded where the rasteriser needs them, straight from the stream bytes: no lattice
            // array (180 MB of fresh pages for a 3000² mesh), and each vertex costs a few multiply-adds.
            auto dev_xy = [&](size_t &pos, float *dx, float *dy) { xy_at(bp, pos, dx, dy); };
            auto vtx = [&](size_t k, V &v) {
                size_t pos = k * bpv;
                dev_xy(pos, &v.x, &v.y);
                v.col = pos;
            };
            const int nchunks = int(std::min<size_t>(rows, 256));
            double mt0 = now();
            tris = rows > 1 ? u64(rows - 1) * u64(vpr - 1) * 2 : 0;
            // y-range of each strip (lattice rows r-1, r), in chunks of columns: a band skips whole chunks whose
            // range misses it (the chunk range contains each of its triangles' ranges: same result).
            // In the row store (made below if the inflate did not): all written (strips 1..rows-1) before read.
            float *clo = nullptr, *chi = nullptr, *cxl = nullptr, *cxh = nullptr;
            // And their x-range, for the culled reverse walk (bands' chunk lists, tiles).
            static const bool no_cull = getenv("PARROCHA_NOMESHCULL") != nullptr;
            const bool tiles = !no_cull && !getenv("PARROCHA_MESHFWD") && rows * size_t(nck) < (size_t(1) << 32);
            const int nb = std::max(1, std::min(int(cpu_count()) * 2, H / 8));
            auto band_lo = [&](int bi) { return int(i64(H) * bi / nb); };
            // Rows of pixel centres a chunk's box holds, on the canvas; false if none (or no column either):
            // then none of its triangles can set a pixel.
            auto chunk_px = [&](size_t o, int &py0, int &py1) -> bool {
                const float cy0 = std::ceil(clo[o] - 0.5f), cy1 = std::floor(chi[o] - 0.5f);
                const float cx0 = std::ceil(cxl[o] - 0.5f), cx1 = std::floor(cxh[o] - 0.5f);
                if (!(cy0 <= cy1 && cy0 <= float(H - 1) && cy1 >= 0.f && cx0 <= cx1 && cx0 <= float(W - 1) && cx1 >= 0.f))
                    return false;
                py0 = cy0 <= 0.f ? 0 : int(cy0);
                py1 = cy1 >= float(H - 1) ? H - 1 : int(cy1);
                return true;
            };
            std::vector<int> bandof(tiles ? size_t(H) : 0);
            for (int bi = 0; bi < nb && tiles; bi++)
                for (int y = band_lo(bi); y < band_lo(bi + 1); y++) bandof[size_t(y)] = bi;
            // Each band's chunks, in painter's order (walked backwards), listed by the pass below per row group
            // (groups in order, each in order). A band then visits only chunks that reach it.
            std::vector<std::vector<u32>> glist(tiles ? size_t(nchunks) * size_t(nb) : 0);
            // Rows not measured during the inflate (all of them without the parallel inflater; then the store is
            // made now: a failed parallel attempt's rows are not trusted).
            if ((!big || !fused) && !row_store(std::max<size_t>(rows, 1))) return true;
            clo = srng;
            chi = srng + rcap * size_t(nck);
            cxl = srng + 2 * rcap * size_t(nck);
            cxh = srng + 3 * rcap * size_t(nck);
            const bool measured = big && fused;
            const u32 RB32 = u32(row_bits / 8);
            size_t fused_rows = 0;
            if (getenv("PARROCHA_TRAZA") && measured)
                for (size_t r = 0; r < rows; r++) fused_rows += rgot[r].load() == RB32;
            Pool::get().parallel_for(nchunks, [&](int ci) {
                size_t r0 = rows * size_t(ci) / size_t(nchunks), r1 = rows * size_t(ci + 1) / size_t(nchunks);
                std::vector<float> xs(static_cast<size_t>(vpr)), ys(static_cast<size_t>(vpr));
                for (size_t r = r0; r < r1; r++)
                    if (!measured || rgot[r].load(std::memory_order_relaxed) != RB32) row_ranges(bp, r, xs.data(), ys.data(), rrng + r * size_t(nck) * 4);
            });
            const double mta = now();
            // A strip's chunk range joins its two rows'.
            Pool::get().parallel_for(nchunks, [&](int ci) {
                size_t r0 = std::max<size_t>(1, rows * size_t(ci) / size_t(nchunks)), r1 = rows * size_t(ci + 1) / size_t(nchunks);
                for (size_t r = r0; r < r1; r++) {
                    const float *prv = rrng + (r - 1) * size_t(nck) * 4, *cur = rrng + r * size_t(nck) * 4;
                    for (i64 k = 0; k < nck; k++) {
                        const size_t o = r * size_t(nck) + size_t(k);
                        clo[o] = std::min(prv[4 * k], cur[4 * k]);
                        chi[o] = std::max(prv[4 * k + 1], cur[4 * k + 1]);
                        if (tiles) {
                            cxl[o] = std::min(prv[4 * k + 2], cur[4 * k + 2]);
                            cxh[o] = std::max(prv[4 * k + 3], cur[4 * k + 3]);
                            int py0, py1;
                            if (chunk_px(o, py0, py1))
                                for (int bi = bandof[size_t(py0)]; bi <= bandof[size_t(py1)]; bi++) glist[size_t(ci) * size_t(nb) + size_t(bi)].push_back(u32(o));
                        }
                    }
                }
            });
            std::vector<size_t> blen(static_cast<size_t>(nb));  // chunks per band
            for (size_t g = 0; g < glist.size(); g++) blen[g % size_t(nb)] += glist[g].size();
            double mt1 = now();
            std::atomic<int> nextb{0};
            std::atomic<u64> busy_sum{0}, busy_max{0};
#if defined(__AVX2__) && defined(__BMI2__)
            // The boxes of a full chunk's 32 triangles, 8 cells at a time: a triangle whose box holds no pixel
            // centre of the band is dropped here instead of in tri_band (same float min/max, ceil and floor:
            // the same verdict), saving its call and its unpredictable branches. Chunks with a coordinate that
            // is NaN or beyond ±1e9 (where tri_band's int conversions differ) keep every triangle.
            static const bool simd_pre = getenv("PARROCHA_NOMESHPRE") == nullptr;
            auto chunk_mask = [&](const V *P, const V *R, int ylo, int yhi) -> u32 {
                alignas(32) float px[CW + 8], py[CW + 8], rx[CW + 8], ry[CW + 8];
                for (int i = 0; i <= CW; i++) {
                    px[i] = P[i].x; py[i] = P[i].y; rx[i] = R[i].x; ry[i] = R[i].y;
                }
                const __m256 big = _mm256_set1_ps(1e9f), nbig = _mm256_set1_ps(-1e9f);
                __m256 okv = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
                u32 m1 = 0, m2 = 0;  // first / second triangle of each cell
                const __m256 h = _mm256_set1_ps(0.5f), fylo = _mm256_set1_ps(float(ylo)), fyhi = _mm256_set1_ps(float(yhi));
                const __m256 z = _mm256_setzero_ps(), fw = _mm256_set1_ps(float(W - 1));
                for (int i = 0; i < CW; i += 8) {
                    const __m256 p0x = _mm256_loadu_ps(px + i), p1x = _mm256_loadu_ps(px + i + 1);
                    const __m256 r0x = _mm256_loadu_ps(rx + i), r1x = _mm256_loadu_ps(rx + i + 1);
                    const __m256 p0y = _mm256_loadu_ps(py + i), p1y = _mm256_loadu_ps(py + i + 1);
                    const __m256 r0y = _mm256_loadu_ps(ry + i), r1y = _mm256_loadu_ps(ry + i + 1);
                    // Every coordinate within ±1e9 (false for NaN).
                    auto in = [&](__m256 v) { return _mm256_and_ps(_mm256_cmp_ps(v, big, _CMP_LT_OQ), _mm256_cmp_ps(v, nbig, _CMP_GT_OQ)); };
                    okv = _mm256_and_ps(okv, _mm256_and_ps(_mm256_and_ps(in(p0x), in(p1x)), _mm256_and_ps(in(r0x), in(r1x))));
                    okv = _mm256_and_ps(okv, _mm256_and_ps(_mm256_and_ps(in(p0y), in(p1y)), _mm256_and_ps(in(r0y), in(r1y))));
                    // Empty box: max(ylo, ceil(y0 - .5)) > min(yhi, floor(y1 - .5)), or the same in x over [0, W-1].
                    auto empty = [&](__m256 x0, __m256 x1, __m256 y0, __m256 y1) {
                        const __m256 cx0 = _mm256_max_ps(z, _mm256_round_ps(_mm256_sub_ps(x0, h), _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC));
                        const __m256 cx1 = _mm256_min_ps(fw, _mm256_round_ps(_mm256_sub_ps(x1, h), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC));
                        const __m256 cy0 = _mm256_max_ps(fylo, _mm256_round_ps(_mm256_sub_ps(y0, h), _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC));
                        const __m256 cy1 = _mm256_min_ps(fyhi, _mm256_round_ps(_mm256_sub_ps(y1, h), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC));
                        return _mm256_or_ps(_mm256_cmp_ps(cx0, cx1, _CMP_GT_OQ), _mm256_cmp_ps(cy0, cy1, _CMP_GT_OQ));
                    };
                    // (P[i+1], R[i+1], R[i]) and (P[i], P[i+1], R[i]).
                    const __m256 e1 = empty(_mm256_min_ps(p1x, _mm256_min_ps(r1x, r0x)), _mm256_max_ps(p1x, _mm256_max_ps(r1x, r0x)),
                                            _mm256_min_ps(p1y, _mm256_min_ps(r1y, r0y)), _mm256_max_ps(p1y, _mm256_max_ps(r1y, r0y)));
                    const __m256 e2 = empty(_mm256_min_ps(p0x, _mm256_min_ps(p1x, r0x)), _mm256_max_ps(p0x, _mm256_max_ps(p1x, r0x)),
                                            _mm256_min_ps(p0y, _mm256_min_ps(p1y, r0y)), _mm256_max_ps(p0y, _mm256_max_ps(p1y, r0y)));
                    m1 |= u32(~_mm256_movemask_ps(e1) & 0xff) << i;
                    m2 |= u32(~_mm256_movemask_ps(e2) & 0xff) << i;
                }
                if (_mm256_movemask_ps(okv) != 0xff) return ~u32(0);
                return _pdep_u32(m1, 0xaaaaaaaau) | _pdep_u32(m2, 0x55555555u);
            };
#endif
            // Bands by decreasing length of their chunk list (their work, roughly): the longest start first, so
            // the short ones fill in at the end instead of one long band finishing alone.
            std::vector<int> border(static_cast<size_t>(nb));
            for (int bi = 0; bi < nb; bi++) border[size_t(bi)] = bi;
            if (tiles)
                std::stable_sort(border.begin(), border.end(), [&](int a, int b) {
                    return blen[size_t(a)] > blen[size_t(b)];
                });
            std::atomic<u64> visited_all{0};
            constexpr size_t PFD = 4;  // chunks ahead (2..8 measured alike)
            Pool::get().parallel_for(std::min(nb, int(cpu_count())), [&](int) {
              u64 visited = 0;
              std::vector<u8> tlv;
              struct VA { std::atomic<u64> &a; u64 &v; ~VA() { a += v; } } va{visited_all, visited};
              // Trace: busy time of the workers (sum and longest), against the wall time of the pass.
              struct BT { double t0 = now(); std::atomic<u64> &s, &m; ~BT() { u64 d = u64((now() - t0) * 1e6); s += d; for (u64 o = m.load(); d > o && !m.compare_exchange_weak(o, d);) {} } } bt{now(), busy_sum, busy_max};
              static const bool fwd = getenv("PARROCHA_MESHFWD") != nullptr;
              for (int bj; (bj = nextb.fetch_add(1)) < nb;) {
                const int bi = border[size_t(bj)];
                int ylo = int(i64(H) * bi / nb), yhi = int(i64(H) * (bi + 1) / nb) - 1;
                if (fwd) {
                    for (size_t r = 1; r < rows; r++) {
                        const size_t pb = (r - 1) * size_t(vpr), rb = r * size_t(vpr);
                        for (i64 k = 0; k < nck; k++) {
                            float lo = clo[r * size_t(nck) + size_t(k)], hi = chi[r * size_t(nck) + size_t(k)];
                            if (!(hi >= float(ylo) && lo <= float(yhi) + 1.f)) continue;  // all-NaN chunks draw nothing anyway
                            visited += u64(std::min(vpr - 1, (k + 1) * CW) - k * CW) * 2;
                            V P[2], R[2];
                            int cu = 0;
                            vtx(pb + size_t(k * CW), P[0]);
                            vtx(rb + size_t(k * CW), R[0]);
                            for (i64 i = k * CW; i < std::min(vpr - 1, (k + 1) * CW); i++) {
                                const int nx = cu ^ 1;
                                vtx(pb + size_t(i + 1), P[nx]);
                                vtx(rb + size_t(i + 1), R[nx]);
                                tri_band(P[cu], P[nx], R[cu], ylo, yhi);
                                tri_band(P[nx], R[nx], R[cu], ylo, yhi);
                                cu = nx;
                            }
                        }
                    }
                    continue;
                }
                // Reverse painter's order; once every pixel of the band is set, nothing below can show.
                u64 left = u64(W) * u64(yhi - ylo + 1);
                if (tiles) {
                    // The same per 8x8 tile: a chunk whose pixel centres in the band all lie in finished tiles
                    // cannot set a pixel (its triangles' boxes lie in the chunk's box), so it is skipped without
                    // decoding its vertices. The band walks only its own chunk list. The same pixels, the same values.
                    const int tw = (W + 7) >> 3, th = (yhi - ylo + 8) >> 3;
                    tlv.resize(size_t(tw) * size_t(th));
                    for (int ty = 0; ty < th; ty++)
                        for (int tx = 0; tx < tw; tx++)
                            tlv[size_t(ty) * size_t(tw) + size_t(tx)] = u8(std::min(8, W - 8 * tx) * std::min(8, yhi - ylo + 1 - 8 * ty));
                    u8 *tl = tlv.data();
                    for (int ci = nchunks - 1; ci >= 0 && left; ci--) {
                        const std::vector<u32> &gl = glist[size_t(ci) * size_t(nb) + size_t(bi)];
                        for (size_t j = gl.size(); j-- > 0 && left;) {
                            if (j >= PFD) {  // the vertex bytes of a chunk a few steps ahead (two rows, far apart)
                                const size_t o2 = gl[j - PFD], r2 = o2 / size_t(nck), k2 = o2 % size_t(nck);
                                const u8 *q0 = bp + (((r2 - 1) * size_t(vpr) + k2 * CW) * bpv >> 3);
                                const u8 *q1 = bp + ((r2 * size_t(vpr) + k2 * CW) * bpv >> 3);
                                const size_t span = (size_t(CW + 1) * bpv + 7) >> 3;
                                for (size_t q = 0; q < span; q += 64) {
                                    __builtin_prefetch(q0 + q);
                                    __builtin_prefetch(q1 + q);
                                }
                            }
                            const size_t o = gl[j], r = o / size_t(nck);
                            const i64 k = i64(o % size_t(nck));
                            // Pixel centres of the chunk's box in the band (it holds some: the list says so), a superset
                            // of what its triangles can set (their ranges come the same way from inner boxes).
                            int py0, py1;
                            chunk_px(o, py0, py1);
                            py0 = std::max(py0, ylo);
                            py1 = std::min(py1, yhi);
                            const float cx0 = std::ceil(cxl[o] - 0.5f), cx1 = std::floor(cxh[o] - 0.5f);
                            const int px0 = cx0 <= 0.f ? 0 : int(cx0), px1 = cx1 >= float(W - 1) ? W - 1 : int(cx1);
                            bool open = false;
                            for (int ty = (py0 - ylo) >> 3; ty <= (py1 - ylo) >> 3 && !open; ty++)
                                for (int tx = px0 >> 3; tx <= px1 >> 3; tx++)
                                    if (tl[size_t(ty) * size_t(tw) + size_t(tx)]) { open = true; break; }
                            if (!open) continue;
                            const size_t pb = (r - 1) * size_t(vpr) + size_t(k * CW), rb = r * size_t(vpr) + size_t(k * CW);
                            const int n = int(std::min(vpr - 1, (k + 1) * CW) - k * CW);  // cells in the chunk
                            visited += u64(n) * 2;
                            // The chunk's vertices (cell i: P[i], P[i+1] above R[i], R[i+1]); its triangles in reverse
                            // order: for i = n-1 .. 0, (P[i+1], R[i+1], R[i]) then (P[i], P[i+1], R[i]).
                            V P[CW + 1], R[CW + 1];
                            for (int i = 0; i <= n; i++) {
                                vtx(pb + size_t(i), P[i]);
                                vtx(rb + size_t(i), R[i]);
                            }
                            // mask bit 2i+1: first triangle of cell i may set a pixel; bit 2i: the second.
                            u32 mask = 2 * n >= 32 ? ~u32(0) : (u32(1) << (2 * n)) - 1;
#if defined(__AVX2__) && defined(__BMI2__)
                            if (n == CW && simd_pre) mask = chunk_mask(P, R, ylo, yhi);
#endif
                            while (mask) {
                                const int bit = 31 - __builtin_clz(mask);
                                mask &= ~(u32(1) << bit);
                                const int i = bit >> 1;
                                // Odd bit: (P[i+1], R[i+1], R[i]); even: (P[i], P[i+1], R[i]) (selected, not branched).
                                const V *va = bit & 1 ? &P[i + 1] : &P[i], *vb = bit & 1 ? &R[i + 1] : &P[i + 1];
                                left -= tri_band(*va, *vb, R[i], ylo, yhi, true, tl, tw);
                            }
                        }
                    }
                    continue;
                }
                for (size_t r = rows - 1; rows >= 2 && r >= 1 && left; r--) {
                    const size_t pb = (r - 1) * size_t(vpr), rb = r * size_t(vpr);
                    for (i64 k = nck - 1; k >= 0; k--) {
                        float lo = clo[r * size_t(nck) + size_t(k)], hi = chi[r * size_t(nck) + size_t(k)];
                        if (!(hi >= float(ylo) && lo <= float(yhi) + 1.f)) continue;  // all-NaN chunks draw nothing anyway
                        visited += u64(std::min(vpr - 1, (k + 1) * CW) - k * CW) * 2;
                        const i64 ie = std::min(vpr - 1, (k + 1) * CW);
                        // Two vertex slots per row, alternating (no struct copies between steps).
                        V P[2], R[2];
                        int cu = 0;
                        vtx(pb + size_t(ie), P[0]);
                        vtx(rb + size_t(ie), R[0]);
                        for (i64 i = ie - 1; i >= k * CW; i--) {
                            const int nx = cu ^ 1;
                            vtx(pb + size_t(i), P[nx]);
                            vtx(rb + size_t(i), R[nx]);
                            left -= tri_band(P[cu], R[cu], R[nx], ylo, yhi, true);
                            left -= tri_band(P[nx], P[cu], R[nx], ylo, yhi, true);
                            cu = nx;
                        }
                        if (!left) break;
                    }
                }
              }
            });
            if (getenv("PARROCHA_TRAZA")) fprintf(stderr, "mesh lattice %zu x %lld: coordinates %s (tables %.4fs%s), %zu rows measured while inflating; decode %.3fs (rows %.3fs, strips %.3fs), raster %.3fs (workers busy %.3fs, longest %.3fs), %llu triangle visits in %d bands\n", rows, (long long)vpr, ftab ? (raw_rng ? "by monotone float table" : "by float table") : tab ? "by table" : "computed", mtt, !tab_async ? "" : ", beside the inflate", fused_rows, mt1 - mt0, mta - mt0, mt1 - mta, now() - mt1, double(busy_sum.load()) / 1e6, double(busy_max.load()) / 1e6, (unsigned long long)visited_all.load(), nb);
        } else if (type == 6 || type == 7) {
            // Coons (6) and tensor-product (7) patches: each patch is evaluated as a bicubic tensor surface (a
            // Coons patch through its equivalent interior points, §8.7.4.5.7) on an n×n grid sized to ~4 device
            // px per cell, with bilinear corner colours, and drawn as Gouraud triangles.
            struct P2 { double x, y; };
            P2 bnd[12], prevb[12];
            double col[4][8], prevc[4][8];
            bool have_prev = false;
            auto read_pt = [&](P2 *p) -> bool {
                bool ok = true;
                p->x = D[0] + double(rd(bpc, &ok)) * (D[1] - D[0]) / cmax;
                p->y = D[2] + double(rd(bpc, &ok)) * (D[3] - D[2]) / cmax;
                return ok;
            };
            auto read_col = [&](double *c) -> bool {
                bool ok = true;
                for (int k = 0; k < nc; k++) c[k] = D[4 + 2 * k] + double(rd(bpcomp, &ok)) * (D[5 + 2 * k] - D[4 + 2 * k]) / kmax;
                return ok;
            };
            for (int guard = 0; guard < (1 << 24); guard++) {
                bool ok = true;
                u64 f = rd(bpf, &ok);
                if (!ok) break;
                int first = 0, firstc = 0;
                if (f != 0) {
                    if (!have_prev || f > 3) break;
                    static const int seg[4][4] = {{0, 0, 0, 0}, {3, 4, 5, 6}, {6, 7, 8, 9}, {9, 10, 11, 0}};
                    static const int cseg[4][2] = {{0, 0}, {1, 2}, {2, 3}, {3, 0}};
                    for (int i = 0; i < 4; i++) bnd[i] = prevb[seg[f][i]];
                    for (int k = 0; k < 4; k++) { col[0][k] = prevc[cseg[f][0]][k]; col[1][k] = prevc[cseg[f][1]][k]; }
                    first = 4;
                    firstc = 2;
                }
                P2 inner[4];
                bool good = true;
                for (int i = first; i < 12 && good; i++) good = read_pt(&bnd[i]);
                if (type == 7) for (int i = 0; i < 4 && good; i++) good = read_pt(&inner[i]);
                for (int i = firstc; i < 4 && good; i++) good = read_col(col[i]);
                if (!good) break;
                bit = (bit + 7) & ~size_t(7);  // patches start on byte boundaries
                std::copy(bnd, bnd + 12, prevb);
                std::memcpy(prevc, col, sizeof col);
                have_prev = true;
                // Control grid P[i][j]: i along u (left edge → right edge), j along v (bottom → top).
                P2 P[4][4];
                P[0][0] = bnd[0]; P[0][1] = bnd[1]; P[0][2] = bnd[2]; P[0][3] = bnd[3];
                P[1][3] = bnd[4]; P[2][3] = bnd[5]; P[3][3] = bnd[6];
                P[3][2] = bnd[7]; P[3][1] = bnd[8]; P[3][0] = bnd[9];
                P[2][0] = bnd[10]; P[1][0] = bnd[11];
                if (type == 7) {
                    P[1][1] = inner[0]; P[1][2] = inner[1]; P[2][2] = inner[2]; P[2][1] = inner[3];
                } else {
                    auto in = [&](P2 A, P2 B, P2 C, P2 Dd, P2 E, P2 F, P2 G, P2 Hh) {
                        return P2{(-4 * A.x + 6 * (B.x + C.x) - 2 * (Dd.x + E.x) + 3 * (F.x + G.x) - Hh.x) / 9,
                                  (-4 * A.y + 6 * (B.y + C.y) - 2 * (Dd.y + E.y) + 3 * (F.y + G.y) - Hh.y) / 9};
                    };
                    P[1][1] = in(P[0][0], P[0][1], P[1][0], P[0][3], P[3][0], P[3][1], P[1][3], P[3][3]);
                    P[1][2] = in(P[0][3], P[0][2], P[1][3], P[0][0], P[3][3], P[3][2], P[1][0], P[3][0]);
                    P[2][2] = in(P[3][3], P[3][2], P[2][3], P[3][0], P[0][3], P[2][0], P[0][2], P[0][0]);
                    P[2][1] = in(P[3][0], P[3][1], P[2][0], P[3][3], P[0][0], P[0][1], P[2][3], P[0][3]);
                }
                // Grid density from the device size of the control hull.
                double mnx = 1e300, mny = 1e300, mxx = -1e300, mxy = -1e300;
                for (auto &r : P) for (auto &q : r) {
                    Pt d = M.apply({q.x, q.y});
                    mnx = fmin_i(mnx, d.x); mxx = fmax_i(mxx, d.x); mny = fmin_i(mny, d.y); mxy = fmax_i(mxy, d.y);
                }
                if (!(mxx >= 0 && mny <= H && mxy >= 0 && mnx <= W)) continue;
                int n = std::clamp(int(std::ceil(std::fmax(mxx - mnx, mxy - mny) / 4)), 1, 64);
                auto bern = [](double t, double b[4]) {
                    double s = 1 - t;
                    b[0] = s * s * s; b[1] = 3 * t * s * s; b[2] = 3 * t * t * s; b[3] = t * t * t;
                };
                std::vector<V> grid(size_t(n + 1) * size_t(n + 1));
                for (int a = 0; a <= n; a++)
                    for (int b = 0; b <= n; b++) {
                        double u = double(a) / n, v = double(b) / n, bu[4], bv[4];
                        bern(u, bu);
                        bern(v, bv);
                        double x = 0, y = 0;
                        for (int i = 0; i < 4; i++)
                            for (int j = 0; j < 4; j++) { x += bu[i] * bv[j] * P[i][j].x; y += bu[i] * bv[j] * P[i][j].y; }
                        double c[8];
                        for (int k = 0; k < nc; k++)
                            c[k] = (1 - u) * (1 - v) * col[0][k] + (1 - u) * v * col[1][k] + u * v * col[2][k] + u * (1 - v) * col[3][k];
                        V &o = grid[size_t(a) * size_t(n + 1) + size_t(b)];
                        Pt d = M.apply({x, y});
                        o.x = float(d.x);
                        o.y = float(d.y);
                        mesh_rgb(c, o.c);
                    }
                for (int a = 0; a < n; a++)
                    for (int b = 0; b < n; b++) {
                        const V &p00 = grid[size_t(a) * size_t(n + 1) + size_t(b)], &p01 = grid[size_t(a) * size_t(n + 1) + size_t(b + 1)];
                        const V &p10 = grid[size_t(a + 1) * size_t(n + 1) + size_t(b)], &p11 = grid[size_t(a + 1) * size_t(n + 1) + size_t(b + 1)];
                        tri(p00, p10, p11);
                        tri(p00, p11, p01);
                    }
            }
        } else {
            V va{}, vb{}, vc{};
            int have = 0;
            for (;;) {
                bool ok = true;
                u64 f = rd(bpf, &ok);
                V v{};
                if (!ok || !read_vertex(&v)) break;
                bit = (bit + 7) & ~size_t(7);  // each vertex is byte aligned
                if (f == 0 || have < 2) {
                    if (f == 0) have = have >= 3 ? 1 : have + 1;
                    if (have <= 1) { va = v; have = 1; continue; }
                    if (have == 2 && f == 0 && vb.x == 0 && vb.y == 0 && false) {}
                }
                // Simplified flag handling: f = 0 starts/continues a fresh triangle; 1 and 2 share edges.
                if (f == 0) {
                    if (have == 2) { vb = v; continue; }
                    vc = v;
                    tri(va, vb, vc);
                    have = 3;
                } else if (f == 1) {
                    va = vb; vb = vc; vc = v;
                    tri(va, vb, vc);
                } else {
                    vb = vc; vc = v;
                    tri(va, vb, vc);
                }
            }
        }
        double mt2 = now();
        cv_.blend = g().bm;
        cv_.img_alpha = g().fa;
        cv_.paint_image(0, 0, W, H, img.data(), valid.data(), g().clip.get());
        cv_.blend = 0;
        cv_.img_alpha = 1;
        if (getenv("PARROCHA_TRAZA")) fprintf(stderr, "mesh type %d: %llu triangles, paint %.3fs\n", type, (unsigned long long)tris, now() - mt2);
        if (!no_mesh_cache && msi.length >= (u64(1) << 20)) {  // only meshes worth keeping
            if (pc_->meshes.size() >= 2) pc_->meshes.erase(pc_->meshes.begin());
            PatternCtx::MeshImg e{msi.offset, msi.length, type, W, H, {}, std::make_shared<std::vector<float, Canvas::NoInit<float>>>(std::move(img)),
                                  std::make_shared<std::vector<u8>>(std::move(valid))};
            std::memcpy(e.m, mkey, sizeof mkey);
            pc_->meshes.push_back(std::move(e));
        }
        return true;
    }

    SpanMask full_mask() const {
        SpanMask m;
        m.y0 = 0;
        m.h = cv_.h;
        m.row.resize(size_t(cv_.h) + 1);
        m.spans.reserve(size_t(cv_.h));
        for (int y = 0; y < cv_.h; y++) {
            m.row[size_t(y)] = u32(y);
            m.spans.push_back({0, cv_.w, 1.f});
        }
        m.row[size_t(cv_.h)] = u32(cv_.h);
        return m;
    }

    // Axial (2) and radial (3) shadings over the mask m: one sample per pixel centre into a 1024-entry colour
    // table over the parameter domain. to_dev maps shading space to device space.
    // `pattern`: painted as a shading pattern, where /Background fills what the shading leaves (not with `sh`).
    Result<bool> shade_axial_radial(const Obj &sh, int type, const Mat &to_dev, const SpanMask &m, float alpha, bool pattern = false) {
        if (m.empty()) return true;
        auto nums = [&](const char *k) -> Result<std::vector<double>> {
            TRY(a, doc_.get(sh, st_.intern(k)));
            std::vector<double> v;
            if (a.is(Kind::Array)) for (const Obj &e : arr(a)) { TRY(r, doc_.resolve(e)); v.push_back(r.num()); }
            return v;
        };
        TRY(co, nums("Coords"));
        if (co.size() != (type == 2 ? 4u : 6u)) { stats.skipped++; return true; }
        TRY(dm, nums("Domain"));
        double t0 = dm.size() == 2 ? dm[0] : 0, t1 = dm.size() == 2 ? dm[1] : 1;
        TRY(exo, doc_.get(sh, st_.intern("Extend")));
        bool e0 = false, e1 = false;
        if (exo.is(Kind::Array) && exo.a == 2) {
            e0 = st_.array(exo)[0].kind == Kind::Bool && st_.array(exo)[0].i;
            e1 = st_.array(exo)[1].kind == Kind::Bool && st_.array(exo)[1].i;
        }
        TRY(cso, doc_.get(sh, st_.intern("ColorSpace")));
        TRY(ci, parse_cs(cso, Obj::null()));
        if (ci.pattern || ci.n < 1) { stats.skipped++; return true; }
        TRY(fo, doc_.get(sh, st_.intern("Function")));
        auto fnr = load_pdffn(fo, 1);
        if (!fnr) { stats.skipped++; return true; }
        std::unique_ptr<PdfFn> fn = std::move(*fnr);
        constexpr int LUT = 1024;
        std::vector<float> lut(size_t(LUT) * 3);
        for (int i = 0; i < LUT; i++) {
            double t = t0 + (t1 - t0) * i / (LUT - 1), c[16] = {};
            fn->eval(&t, c);
            float *o = &lut[size_t(i) * 3];
            if (ci.conv) ci.conv->rgb(c, o);
            else to_rgb(c, ci.n, o);
        }
        float bg[4] = {0, 0, 0, 0};
        if (pattern) {
            TRY(bgo, doc_.get(sh, st_.intern("Background")));
            if (bgo.is(Kind::Array) && bgo.a == u32(ci.n)) {
                double c[16] = {};
                auto a = arr(bgo);
                for (int k = 0; k < ci.n && k < 16; k++) { auto r = doc_.resolve(a[size_t(k)]); c[k] = r ? r->num() : 0; }
                if (ci.conv) ci.conv->rgb(c, bg);
                else to_rgb(c, ci.n, bg);
                bg[3] = 1;
            }
        }
        Mat inv;
        if (!to_dev.invert(&inv)) return true;
        double x0 = co[0], y0 = co[1];
        double dx = (type == 2 ? co[2] : co[3]) - x0, dy = (type == 2 ? co[3] : co[4]) - y0;
        double r0 = type == 3 ? co[2] : 0, dr = type == 3 ? co[5] - co[2] : 0;
        double den = dx * dx + dy * dy, qa = den - dr * dr;
        // Parameter s in [0, 1] (extended beyond when allowed) for a point in shading space; NaN: not painted.
        auto param = [=](double px, double py) -> double {
            double ox = px - x0, oy = py - y0;
            if (type == 2) {
                if (den == 0) return NAN;
                double s = (ox * dx + oy * dy) / den;
                if (s < 0) return e0 ? 0 : NAN;
                if (s > 1) return e1 ? 1 : NAN;
                return s;
            }
            double qb = ox * dx + oy * dy + r0 * dr, qc = ox * ox + oy * oy - r0 * r0;
            double cand[2];
            int nc = 0;
            if (std::fabs(qa) < 1e-12) {
                if (qb != 0) cand[nc++] = qc / (2 * qb);
            } else {
                double disc = qb * qb - qa * qc;
                if (disc < 0) return NAN;
                double sq = std::sqrt(disc);
                double s1 = (qb + sq) / qa, s2 = (qb - sq) / qa;
                cand[nc++] = fmax_i(s1, s2);
                cand[nc++] = fmin_i(s1, s2);
            }
            for (int i = 0; i < nc; i++) {
                double s = cand[i];
                if (r0 + s * dr < 0) continue;
                if (s > 1) { if (e1) return 1 + 0 * s; continue; }
                if (s < 0) { if (e0) return 0; continue; }
                return s;
            }
            return NAN;
        };
        // Extended radial: points beyond s=1 take the end colour only when they lie on an extended circle;
        // the candidate order above already prefers the larger s, so clamping the chosen s is what remains.
        auto shader = [&](int y, int xa, int xb, float *out) {
            for (int x = xa; x < xb; x++, out += 4) {
                Pt q = inv.apply({x + 0.5, y + 0.5});
                double s = param(q.x, q.y);
                if (std::isnan(s)) { for (int k = 0; k < 4; k++) out[k] = bg[k]; continue; }
                int i = std::clamp(round_nonneg(std::clamp(s, 0.0, 1.0) * (LUT - 1)), 0, LUT - 1);
                out[0] = lut[size_t(i) * 3]; out[1] = lut[size_t(i) * 3 + 1]; out[2] = lut[size_t(i) * 3 + 2];
                out[3] = 1;
            }
        };
        cv_.blend = g().bm;
        cv_.paint_shader(m, shader, alpha, g().clip.get());
        cv_.blend = 0;
        return true;
    }

    Result<bool> shade(const Obj &res, Bytes name) {
        if (oc_hidden_) return true;
        TRY(sh, resource(res, "Shading", name));
        if (!sh.is(Kind::Dict) && !sh.is(Kind::Stream)) return true;
        return shade_obj(sh, res);
    }
    Result<bool> shade_obj(const Obj &sh, const Obj &res) {
        if (SpanMask bbm; shading_bbox(sh, g().ctm, &bbm)) {  // sh clips to the shading's /BBox
            GState saved = g();
            g().clip = std::make_shared<SpanMask>(g().clip ? intersect(bbm, *g().clip) : bbm);
            auto r = shade_obj_in(sh, res);
            g() = std::move(saved);
            return r;
        }
        return shade_obj_in(sh, res);
    }
    Result<bool> shade_obj_in(const Obj &sh, const Obj &res) {
        TRY(ty, doc_.get(sh, st_.intern("ShadingType")));
        if (ty.is(Kind::Int) && ty.i >= 4 && ty.i <= 7) return shade_mesh(sh, int(ty.i));
        if (ty.is(Kind::Int) && (ty.i == 2 || ty.i == 3)) {
            SpanMask m = full_mask();
            return shade_axial_radial(sh, int(ty.i), g().ctm, m, g().fa);
        }
        if (!ty.is(Kind::Int) || ty.i != 1) { stats.skipped++; return true; }
        // Colour space: component count.
        TRY(cso, doc_.get(sh, st_.intern("ColorSpace")));
        int ncomp = 3;
        if (cso.is(Kind::Name)) {
            auto f = st_.name_str(cso.a);
            ncomp = f == "DeviceGray" ? 1 : f == "DeviceCMYK" ? 4 : 3;
        }
        double dom[4] = {0, 1, 0, 1};
        TRY(d, doc_.get(sh, st_.intern("Domain")));
        if (d.is(Kind::Array) && d.a == 4) for (int i = 0; i < 4; i++) dom[i] = st_.array(d)[size_t(i)].num();
        Mat sm;
        TRY(mo, doc_.get(sh, st_.intern("Matrix")));
        if (mo.is(Kind::Array) && mo.a == 6) {
            auto a = st_.array(mo);
            sm = {a[0].num(), a[1].num(), a[2].num(), a[3].num(), a[4].num(), a[5].num()};
        }
        TRY(fo, doc_.get(sh, st_.intern("Function")));
        auto fnr = load_function(fo, 2);
        if (!fnr || (*fnr)->nout != ncomp || !(cso.is(Kind::Name) || cso.is(Kind::Array))) {
            // Other functions (sampled, exponential, stitched, arrays of them, type 4 programs the compiler
            // rejects) and colour spaces (Separation, DeviceN, Indexed, Lab): evaluated point by point.
            if (getenv("PARROCHA_TRAZA") && !fnr) fprintf(stderr, "shading function: %s\n", fnr.error().what);
            return shade_fn_generic(sh, cso, fo, dom, sm, res);
        }
        if (cso.is(Kind::Array)) {  // a special space whose function happens to give its count: still generic
            auto f0 = doc_.resolve(st_.array(cso)[0]);
            if (f0 && f0->is(Kind::Name)) {
                auto fam = st_.name_str(f0->a);
                if (fam != "ICCBased") return shade_fn_generic(sh, cso, fo, dom, sm, res);
            }
        }
        std::shared_ptr<Type4> fn = *fnr;
        Mat full = sm.then(g().ctm), inv;  // domain space → device
        if (!full.invert(&inv)) return true;
        // Window: clip bounds, else the canvas.
        int x0 = 0, y0 = 0, x1 = cv_.w, y1 = cv_.h;
        const SpanMask *clip = g().clip.get();
        if (clip) {
            y0 = std::max(0, clip->y0);
            y1 = std::min(cv_.h, clip->y0 + clip->h);
            int mnx = cv_.w, mxx = 0;
            for (const Span &sp : clip->spans) { mnx = std::min(mnx, int(sp.x0)); mxx = std::max(mxx, int(sp.x1)); }
            x0 = mnx;
            x1 = mxx;
        }
        if (x1 <= x0 || y1 <= y0) return true;
        int w = x1 - x0, h = y1 - y0;
        // Each worker paints the rows it computed as it finishes them (paint_image_rows, the same per-row
        // compositing paint_image runs, rows being independent), from a buffer of those rows that is still in
        // its cache, instead of one image of the whole window painted afterwards. PARROCHA_NOROWPAINT=1: the
        // whole image, then paint_image.
        static const bool whole = getenv("PARROCHA_NOROWPAINT") != nullptr;
        std::vector<float, Canvas::NoInit<float>> img(whole ? size_t(w) * size_t(h) * 3 : 0);  // read only where valid
        std::vector<u8> valid(whole ? size_t(w) * size_t(h) : 0);
        std::atomic<int> next_row{0};
        const int batch = fn->batch_hint();
        const int rows_per = std::max(1, batch / std::max(1, w));  // a batch spans several rows
        if (!whole) {
            cv_.drain();
            cv_.blend = g().bm;
            cv_.img_alpha = g().fa;
        }
        auto work = [&]() {
            constexpr int L = Type4::LANES;
            auto scratch = fn->make_scratch();
            std::vector<double> in(2 * L), out(size_t(ncomp) * L);
            std::vector<size_t> idx(L);
            std::vector<float, Canvas::NoInit<float>> cimg(whole ? 0 : size_t(rows_per) * size_t(w) * 3);
            std::vector<u8> cvalid(whole ? 0 : size_t(rows_per) * size_t(w));
            float *im = whole ? img.data() : cimg.data();
            u8 *va = whole ? valid.data() : cvalid.data();
            int n = 0;
            auto flush = [&]() {
                if (!n) return;
                fn->eval(in.data(), out.data(), n, *scratch);
                if (ncomp == 3) {  // to_rgb's clamp inline: no round trip of each pixel through memory
                    auto cl = [](double x) { return float(std::clamp(std::isfinite(x) ? x : 0.0, 0.0, 1.0)); };
                    const double *o0 = out.data(), *o1 = o0 + L, *o2 = o1 + L;
                    for (int i = 0; i < n; i++) {
                        const size_t p = idx[size_t(i)];
                        im[p * 3] = cl(o0[i]);
                        im[p * 3 + 1] = cl(o1[i]);
                        im[p * 3 + 2] = cl(o2[i]);
                        va[p] = 1;
                    }
                    n = 0;
                    return;
                }
                for (int i = 0; i < n; i++) {
                    double v[4];
                    for (int k = 0; k < ncomp; k++) v[k] = out[size_t(k) * L + i];
                    float rgb[3];
                    to_rgb(v, ncomp, rgb);
                    size_t p = idx[size_t(i)];
                    im[p * 3] = rgb[0];
                    im[p * 3 + 1] = rgb[1];
                    im[p * 3 + 2] = rgb[2];
                    va[p] = 1;
                }
                n = 0;
            };
            for (int r0; (r0 = next_row.fetch_add(rows_per)) < h;) {
                const int r1 = std::min(h, r0 + rows_per), rb = whole ? 0 : r0;  // rb: the buffer's first row
                if (!whole) std::memset(va, 0, size_t(r1 - r0) * size_t(w));
                for (int r = r0; r < r1; r++) {
                    int y = y0 + r;
                    for (int x = x0; x < x1; x++) {
                        Pt q = inv.apply({x + 0.5, y + 0.5});
                        if (!(q.x >= dom[0] && q.x <= dom[1] && q.y >= dom[2] && q.y <= dom[3])) continue;
                        in[size_t(n)] = q.x;
                        in[size_t(L) + size_t(n)] = q.y;
                        idx[size_t(n)] = size_t(r - rb) * size_t(w) + size_t(x - x0);
                        if (++n == batch) flush();
                    }
                }
                flush();
                if (!whole) cv_.paint_image_rows(x0, y0 + r0, w, r1 - r0, im, va, clip, 0, r1 - r0);
            }
        };
        // Threads only pay off for large areas: small shadings (often thousands per page) run inline.
        size_t px = size_t(w) * size_t(h);
        // Threads by work as well as pixels: one per 32K pixels, or one per 2M pixel-instructions, whichever asks
        // for more (a 100K-instruction function wants every core even on a small canvas).
        const double fwork = double(px) * double(std::min<size_t>(fn->cost_hint(), size_t(1) << 20));
        const unsigned by_px = unsigned(px / 32768 + 1), by_work = unsigned(std::min(fwork / (32768.0 * 64.0), 1e6)) + 1;
        unsigned nt = std::max(1u, std::min({32u, cpu_count(), std::max(by_px, by_work), unsigned(h)}));
        Pool::get().parallel_for(int(nt), [&](int) { work(); });
        if (whole) {
            cv_.blend = g().bm;
            cv_.img_alpha = g().fa;
            cv_.paint_image(x0, y0, w, h, img.data(), valid.data(), clip);
        }
        cv_.blend = 0;
        cv_.img_alpha = 1;
        return true;
    }

    // Function-based shading through PdfFn and the colour space's converter, one point per pixel centre.
    Result<bool> shade_fn_generic(const Obj &sh, const Obj &cso, const Obj &fo, const double dom[4], const Mat &sm,
                                  const Obj &res) {
        (void)sh;
        TRY(ci, parse_cs(cso, res));
        if (ci.pattern || ci.n < 1) { stats.skipped++; return true; }
        auto pfr = load_pdffn(fo, 2);
        if (!pfr || (*pfr)->nout < ci.n) { stats.skipped++; return true; }
        PdfFn &pf = **pfr;
        Mat full = sm.then(g().ctm), inv;
        if (!full.invert(&inv)) return true;
        int x0 = 0, y0 = 0, x1 = cv_.w, y1 = cv_.h;
        const SpanMask *clip = g().clip.get();
        if (clip) {
            y0 = std::max(0, clip->y0);
            y1 = std::min(cv_.h, clip->y0 + clip->h);
            int mnx = cv_.w, mxx = 0;
            for (const Span &sp : clip->spans) { mnx = std::min(mnx, int(sp.x0)); mxx = std::max(mxx, int(sp.x1)); }
            x0 = std::max(0, mnx);
            x1 = std::min(cv_.w, mxx);
        }
        // The domain's device box bounds the work too.
        {
            double bx0 = 1e300, by0 = 1e300, bx1 = -1e300, by1 = -1e300;
            for (Pt c : {Pt{dom[0], dom[2]}, Pt{dom[1], dom[2]}, Pt{dom[0], dom[3]}, Pt{dom[1], dom[3]}}) {
                Pt q = full.apply(c);
                bx0 = std::min(bx0, q.x); bx1 = std::max(bx1, q.x);
                by0 = std::min(by0, q.y); by1 = std::max(by1, q.y);
            }
            if (!(bx1 >= bx0) || !(by1 >= by0)) return true;
            x0 = std::max(x0, int(std::clamp(std::floor(bx0), -1.0, double(cv_.w))));
            x1 = std::min(x1, int(std::clamp(std::ceil(bx1), -1.0, double(cv_.w))));
            y0 = std::max(y0, int(std::clamp(std::floor(by0), -1.0, double(cv_.h))));
            y1 = std::min(y1, int(std::clamp(std::ceil(by1), -1.0, double(cv_.h))));
        }
        if (x1 <= x0 || y1 <= y0) return true;
        const int w = x1 - x0, h = y1 - y0;
        std::vector<float> img(size_t(w) * size_t(h) * 3);
        std::vector<u8> valid(size_t(w) * size_t(h), 0);
        double in[2], out[32];
        for (int r = 0; r < h; r++)
            for (int c = 0; c < w; c++) {
                Pt q = inv.apply({x0 + c + 0.5, y0 + r + 0.5});
                if (!(q.x >= std::min(dom[0], dom[1]) && q.x <= std::max(dom[0], dom[1]) &&
                      q.y >= std::min(dom[2], dom[3]) && q.y <= std::max(dom[2], dom[3])))
                    continue;
                in[0] = q.x;
                in[1] = q.y;
                for (double &o : out) o = 0;
                pf.eval(in, out);
                float *o = &img[(size_t(r) * size_t(w) + size_t(c)) * 3];
                if (ci.conv) ci.conv->rgb(out, o);
                else to_rgb(out, ci.n, o);
                valid[size_t(r) * size_t(w) + size_t(c)] = 1;
            }
        cv_.drain();
        cv_.blend = g().bm;
        cv_.img_alpha = g().fa;
        cv_.paint_image(x0, y0, w, h, img.data(), valid.data(), clip);
        cv_.blend = 0;
        cv_.img_alpha = 1;
        return true;
    }

    GState &g() { return gs_.back(); }

    // A number from an array item that may be an indirect reference (some writers put one in a /BBox).
    double rnum(const Obj &o) {
        if (!o.is(Kind::Ref)) return o.num();
        auto r = doc_.resolve(o);
        return r && r->is_num() ? r->num() : 0;
    }

    double tol() const { return 0.2; }

    void paint_polys(const Polys &p, Rule rule, const float col[3], float alpha) {
        if (painter_ && !(g().bm && !getenv_nobm_)) {
            defer_fill(p, rule, col, alpha, g().clip);
            return;
        }
        sync_canvas();
        if (g().bm && !getenv_nobm_) {
            SpanMask m = rasterize(p, rule, cv_.w, cv_.h);
            const float c[3] = {col[0], col[1], col[2]};
            auto shader = [c](int, int xa, int xb, float *out) {
                for (int x = xa; x < xb; x++, out += 4) { out[0] = c[0]; out[1] = c[1]; out[2] = c[2]; out[3] = 1; }
            };
            cv_.blend = g().bm;
            cv_.paint_shader(m, shader, alpha, g().clip.get());
            cv_.blend = 0;
            return;
        }
        paint_polys_at(p, rule, col, alpha, g().clip);
    }
    // The plain (normal blend) part of paint_polys; runs on the painter thread when painting is deferred, so it
    // reads no graphics state (the clip comes as an argument).
    void paint_polys_at(const Polys &p, Rule rule, const float col[3], float alpha, const std::shared_ptr<SpanMask> &clip) {
        if (small_cover(p, small_m_)) {
            if (!small_m_.spans.empty()) cv_.paint(small_m_, col, alpha, clip.get());
            return;
        }
        paint_polys_rest(p, rule, col, alpha, clip);
    }
    // Sub-pixel shapes (whole bbox inside one pixel): coverage is the enclosed area, no scan conversion.
    // Exact for one simple polygon; for several overlapping pieces (stroke quads) the summed area, capped at
    // one, slightly overestimates the union (LOD, abismo's ~1 px octagons and hairline cells).
    // Generalised to bboxes spanning up to 2×2 pixels: each subpath is clipped to each cell
    // (Sutherland–Hodgman) and its area taken there; per cell the subpath areas add up, capped at 1.
    // True when p takes this path; m is then its coverage (possibly no spans). Reads no interpreter state.
    bool small_cover(const Polys &p, SpanMask &m) const {
        if (!p.pts.empty() && p.bbox.x0 >= 0 && p.bbox.y0 >= 0 && p.bbox.x1 <= cv_.w && p.bbox.y1 <= cv_.h &&
            !small_off_) {
            double fx = std::floor(p.bbox.x0), fy = std::floor(p.bbox.y0);
            int nx = p.bbox.x1 <= fx + 1 ? 1 : p.bbox.x1 <= fx + 2 ? 2 : 0;
            int ny = p.bbox.y1 <= fy + 1 ? 1 : p.bbox.y1 <= fy + 2 ? 2 : 0;
            if (nx && ny) {
                static const bool quad_split = getenv("PARROCHA_NOQUADSPLIT") == nullptr;
                double cov[2][2] = {{0, 0}, {0, 0}};
                Pt bufA[64], bufB[64];
                for (size_t k = 0; k < p.subpaths(); k++) {
                    auto sp = p.sub(k);
                    if (sp.size() < 3) continue;
                    if (nx == 1 && ny == 1) {
                        double a = 0;
                        for (size_t i = 0; i < sp.size(); i++) {
                            const Pt &A = sp[i], &B = sp[i + 1 < sp.size() ? i + 1 : 0];
                            a += A.x * B.y - B.x * A.y;
                        }
                        cov[0][0] += std::fabs(a) * 0.5;
                        continue;
                    }
                    if (sp.size() > 24) { nx = 0; break; }  // too long for the stack buffers: general path
                    if (quad_split) {
                        // The box lies inside the block, so only the inner lines x = fx + 1 and y = fy + 1 cut it:
                        // signed areas of the whole subpath (T), its part left of the vertical line (L), above the
                        // horizontal one (U) and both (LU) give the cells by inclusion-exclusion (the pieces of one
                        // simple subpath keep its orientation). 0 to 3 half-plane clips instead of 16.
                        const double MX = fx + 1, MY = fy + 1;
                        auto area = [](const Pt *q, int n) {
                            double a = 0;
                            for (int i = 0; i < n; i++) {
                                const Pt &A = q[i], &B = q[i + 1 < n ? i + 1 : 0];
                                a += A.x * B.y - B.x * A.y;
                            }
                            return a * 0.5;
                        };
                        // Keeps the part of in[0, n) with coordinate (x if vx else y) <= v; returns its size.
                        auto clip_le = [](const Pt *in, int n, bool vx, double v, Pt *out) {
                            int m = 0;
                            for (int i = 0; i < n; i++) {
                                const Pt &P = in[i], &Q = in[i + 1 < n ? i + 1 : 0];
                                const double cp = vx ? P.x : P.y, cq = vx ? Q.x : Q.y;
                                const bool ip = cp <= v, iq = cq <= v;
                                if (ip) out[m++] = P;
                                if (ip != iq) {
                                    const double t = (v - cp) / (cq - cp);
                                    out[m++] = vx ? Pt{v, P.y + (Q.y - P.y) * t} : Pt{P.x + (Q.x - P.x) * t, v};
                                }
                            }
                            return m;
                        };
                        const int n0 = int(sp.size());
                        const double T = area(sp.data(), n0);
                        double L = T, U = T, LU = T;
                        if (nx == 2) {
                            const int nl = clip_le(sp.data(), n0, true, MX, bufA);
                            L = area(bufA, nl);
                            if (ny == 2) {
                                const int nlu = clip_le(bufA, nl, false, MY, bufB);
                                LU = area(bufB, nlu);
                            } else {
                                LU = L;
                            }
                        }
                        if (ny == 2) {
                            const int nu = clip_le(sp.data(), n0, false, MY, bufA);
                            U = area(bufA, nu);
                            if (nx == 1) LU = U;
                        }
                        cov[0][0] += std::fabs(LU);
                        if (nx == 2) cov[0][1] += std::fabs(U - LU);
                        if (ny == 2) cov[1][0] += std::fabs(L - LU);
                        if (nx == 2 && ny == 2) cov[1][1] += std::fabs(T - L - U + LU);
                        continue;
                    }
                    for (int cy = 0; cy < ny; cy++)
                        for (int cx = 0; cx < nx; cx++) {
                            double X0 = fx + cx, X1 = X0 + 1, Y0 = fy + cy, Y1 = Y0 + 1;
                            int n = int(sp.size());
                            for (int i = 0; i < n; i++) bufA[i] = sp[size_t(i)];
                            Pt *in = bufA, *out = bufB;
                            // Clip against the 4 cell edges.
                            for (int e = 0; e < 4 && n > 0; e++) {
                                int m = 0;
                                auto inside = [&](const Pt &q) {
                                    return e == 0 ? q.x >= X0 : e == 1 ? q.x <= X1 : e == 2 ? q.y >= Y0 : q.y <= Y1;
                                };
                                auto cut = [&](const Pt &P, const Pt &Q) {
                                    double t;
                                    if (e < 2) { double X = e == 0 ? X0 : X1; t = (X - P.x) / (Q.x - P.x); return Pt{X, P.y + (Q.y - P.y) * t}; }
                                    double Y = e == 2 ? Y0 : Y1;
                                    t = (Y - P.y) / (Q.y - P.y);
                                    return Pt{P.x + (Q.x - P.x) * t, Y};
                                };
                                for (int i = 0; i < n; i++) {
                                    const Pt &P = in[i], &Q = in[(i + 1) % n];
                                    bool ip = inside(P), iq = inside(Q);
                                    if (ip) out[m++] = P;
                                    if (ip != iq) out[m++] = cut(P, Q);
                                }
                                std::swap(in, out);
                                n = m;
                            }
                            double a = 0;
                            for (int i = 0; i < n; i++) {
                                const Pt &A = in[i], &B = in[(i + 1) % n];
                                a += A.x * B.y - B.x * A.y;
                            }
                            cov[cy][cx] += std::fabs(a) * 0.5;
                        }
                }
                if (nx) {
                    m.y0 = int(fy);
                    m.h = ny;
                    m.row.clear();
                    m.spans.clear();
                    for (int cy = 0; cy < ny; cy++) {
                        m.row.push_back(u32(m.spans.size()));
                        for (int cx = 0; cx < nx; cx++) {
                            float c = float(fmin_i(1.0, cov[cy][cx]));
                            if (c > 0) m.spans.push_back(Span{i32(fx) + cx, i32(fx) + cx + 1, c});
                        }
                    }
                    m.row.push_back(u32(m.spans.size()));
                    return true;
                }
            }
        }
        return false;
    }
    // take: p itself, which the canvas may keep (moved) instead of copying it.
    void paint_polys_rest(const Polys &p, Rule rule, const float col[3], float alpha, const std::shared_ptr<SpanMask> &clip, Polys *take = nullptr) {
        if (rect_mask(p, small_m_)) {
            if (op_prof_) rect_hits_++;
            // A rectangle continuing a run of its colour goes with the run (abutting edges join without a seam).
            static const bool no_rect_run = getenv("PARROCHA_NORECTRUN") != nullptr;
            if (!no_rect_run && !small_m_.spans.empty() && cv_.joins_run(col)) {
                cv_.fill(p, rule, col, alpha, clip);
                return;
            }
            cv_.note_colour(col);
            if (!small_m_.spans.empty()) cv_.paint(small_m_, col, alpha, clip.get());
            return;
        }
        if (op_prof_ && p.subpaths() == 1 && p.sub(0).size() <= 5 && rect_miss_print_++ < 2) {
            for (const Pt &q : p.sub(0)) fprintf(stderr, "  miss pt %.17g %.17g\n", q.x, q.y);
        }
        if (take) cv_.fill(std::move(*take), rule, col, alpha, clip);
        else cv_.fill(p, rule, col, alpha, clip);
    }

    // One axis-aligned rectangle (4 or 5 points): exact area coverage without scan conversion.
    bool rect_mask(const Polys &p, SpanMask &m) {
        if (p.subpaths() != 1 || small_off_) return false;
        auto sp = p.sub(0);
        size_t n = sp.size();
        if (n == 5 && sp[4].x == sp[0].x && sp[4].y == sp[0].y) n = 4;
        if (n != 4) return false;
        const Rect &b = p.bbox;
        for (size_t i = 0; i < 4; i++)
            if (!((sp[i].x == b.x0 || sp[i].x == b.x1) && (sp[i].y == b.y0 || sp[i].y == b.y1))) return false;
        // The four points must be the four distinct corners.
        if (!(b.x1 > b.x0 && b.y1 > b.y0)) { m.spans.clear(); m.row.clear(); m.h = 0; return true; }
        for (size_t i = 0; i < 4; i++)
            if (sp[i].x == sp[(i + 1) % 4].x && sp[i].y == sp[(i + 1) % 4].y) return false;
        double x0 = std::max(0.0, b.x0), x1 = std::min(double(cv_.w), b.x1);
        double y0 = std::max(0.0, b.y0), y1 = std::min(double(cv_.h), b.y1);
        m.spans.clear();
        m.row.clear();
        if (!(x1 > x0 && y1 > y0)) { m.h = 0; return true; }
        int iy0 = int(std::floor(y0)), iy1 = int(std::ceil(y1));
        int ix0 = int(std::floor(x0)), ix1 = int(std::ceil(x1));
        m.y0 = iy0;
        m.h = iy1 - iy0;
        for (int y = iy0; y < iy1; y++) {
            m.row.push_back(u32(m.spans.size()));
            double fy = std::min(y1, double(y + 1)) - std::max(y0, double(y));
            if (fy <= 0) continue;
            if (ix1 - ix0 == 1) {
                float c = float(fy * (x1 - x0));
                if (c > 0) m.spans.push_back(Span{ix0, ix1, c});
                continue;
            }
            double fl = double(ix0 + 1) - x0, fr = x1 - double(ix1 - 1);
            if (fl > 0) m.spans.push_back(Span{ix0, ix0 + 1, float(fy * fl)});
            if (ix1 - 1 > ix0 + 1) m.spans.push_back(Span{ix0 + 1, ix1 - 1, float(fy)});
            if (fr > 0) m.spans.push_back(Span{ix1 - 1, ix1, float(fy * fr)});
        }
        m.row.push_back(u32(m.spans.size()));
        return true;
    }

    u64 ft_n_ = 0, ft_cyc_ = 0, ft_pts_ = 0;
    void flush_text() {
        flush_dots();
        if (!tb_.active) return;
        tb_.active = false;
        if (tb_.polys.pts.empty()) return;
        u64 c0 = cycles();
        ft_n_++; ft_pts_ += tb_.polys.pts.size();
        if (painter_) {
            std::array<float, 3> c{tb_.col[0], tb_.col[1], tb_.col[2]};
            defer([this, pc = std::move(tb_.polys), c, a = tb_.alpha, clip = tb_.clip] {
                SpanMask m = rasterize(pc, Rule::NonZero, cv_.w, cv_.h);
                cv_.paint(m, c.data(), a, clip.get());
            });
            tb_.polys = Polys{};
        } else {
            SpanMask m = rasterize(tb_.polys, Rule::NonZero, cv_.w, cv_.h);
            u64 c1 = cycles();
            cv_.paint(m, tb_.col, tb_.alpha, tb_.clip.get());
            if (trace_glyphs_) fprintf(stderr, "flush_text: rasterize %.1fM cyc (%zu spans, %d rows, bbox %.0f-%.0f x %.0f-%.0f), paint %.1fM\n", double(c1 - c0) / 1e6, m.spans.size(), m.h,
                                       tb_.polys.bbox.x0, tb_.polys.bbox.x1, tb_.polys.bbox.y0, tb_.polys.bbox.y1, double(cycles() - c1) / 1e6);
        }
        ft_cyc_ += cycles() - c0;
        tb_.polys.pts.clear();
        tb_.polys.starts.clear();
        tb_.polys.bbox = Rect::none();
        tb_.clip.reset();
    }

    // Adds the current path (glyph outlines) to the text batch.
    void batch_text_fill() {
        stats.fills++;
        flatten(path_, g().ctm, tol(), scratch_);
        const GState &G = g();
        bool same = tb_.active && tb_.alpha == G.fa && tb_.clip == G.clip && tb_.col[0] == G.fill[0] &&
                    tb_.col[1] == G.fill[1] && tb_.col[2] == G.fill[2];
        // Glyphs wound the other way (a TrueType and a Type 1 font, or a mirrored matrix) do not join the batch:
        // under one nonzero fill an overlap of the two would cancel to a hole. PARROCHA_NOWINDBATCH=1: they join.
        static const bool no_wind = getenv("PARROCHA_NOWINDBATCH") != nullptr;
        int wind = 0;
        if (!no_wind) {
            double a2 = 0;
            for (size_t i = 0; i < scratch_.subpaths(); i++) {
                auto sp = scratch_.sub(i);
                for (size_t k = 0, n = sp.size(); k < n; k++) {
                    const Pt &p = sp[k], &q = sp[(k + 1) % n];
                    a2 += p.x * q.y - q.x * p.y;
                }
            }
            wind = a2 > 0 ? 1 : a2 < 0 ? -1 : 0;
            if (same && wind && tb_.wind && wind != tb_.wind) same = false;
        }
        if (!same || tb_.polys.pts.size() > (1u << 22)) {
            flush_text();
            tb_.wind = 0;
            tb_.active = true;
            tb_.alpha = G.fa;
            tb_.clip = G.clip;
            std::copy(G.fill, G.fill + 3, tb_.col);
        }
        if (!tb_.wind) tb_.wind = wind;
        u32 base = u32(tb_.polys.pts.size());
        for (u32 st : scratch_.starts) tb_.polys.starts.push_back(base + st);
        tb_.polys.pts.insert(tb_.polys.pts.end(), scratch_.pts.begin(), scratch_.pts.end());
        if (!scratch_.pts.empty()) {
            tb_.polys.bbox.add({scratch_.bbox.x0, scratch_.bbox.y0});
            tb_.polys.bbox.add({scratch_.bbox.x1, scratch_.bbox.y1});
        }
    }

    void fill(Rule rule) {
        if (nested_) {
            if (oc_hidden_) return;  // hidden optional content paints nothing (its clips still apply, as below)
            // Only opaque solid fills that cover every live sample.
            flatten(path_, g().ctm, tol(), scratch_);
            bool rect = scratch_.subpaths() == 1 && scratch_.pts.size() >= 4 && scratch_.pts.size() <= 5;
            if (rect) {
                for (const Pt &p : scratch_.pts)
                    if (!((p.x == scratch_.bbox.x0 || p.x == scratch_.bbox.x1) && (p.y == scratch_.bbox.y0 || p.y == scratch_.bbox.y1))) rect = false;
            }
            auto covers_rect = [&](const Rect &lv) {
                return lv.empty() || (scratch_.bbox.x0 <= lv.x0 && scratch_.bbox.x1 >= lv.x1 && scratch_.bbox.y0 <= lv.y0 && scratch_.bbox.y1 >= lv.y1);
            };
            // Cheap superset first; the exact bounds (a replay of the logged clips) only when it does not decide.
            bool covers = covers_rect(nested_->live_bound()) || covers_rect(nested_->live());
            if (!rect || !covers || g().fill_pattern || g().fa < 1) {
                if (getenv("PARROCHA_TRAZA")) fprintf(stderr, "nested clips: abort at a fill (rect %d covers %d pattern %d fa %g)\n", int(rect), int(covers), int(g().fill_pattern), double(g().fa));
                nested_abort_ = true;
            }
            else nested_->set_col(g().fill);
            (void)rule;
            return;
        }
        if (oc_hidden_) return;
        if (rec_) { rec_fill(rule == Rule::EvenOdd); return; }
        flush_text();
        stats.fills++;
        if (painter_ && !g().fill_pattern && !(g().bm && !getenv_nobm_)) {
            defer_path_fill(path_, g().ctm, rule, g().fill, g().fa, g().clip);
            return;
        }
        flatten(path_, g().ctm, tol(), scratch_);
        if (g().fill_pattern) {
            sync_canvas();
            if (g().fill_pat.is(Kind::Null)) { stats.skipped++; return; }
            SpanMask m = rasterize(scratch_, rule, cv_.w, cv_.h);
            if (!paint_pattern(m, g().fill_pat, g().fa, g().fill_pcol)) stats.skipped++;
            return;
        }
        paint_polys(scratch_, rule, g().fill, g().fa);
    }

    void stroke() {
        if (oc_hidden_) return;
        if (rec_) { rec_stroke(); return; }
        if (dot_stroke()) return;
        flush_text();
        stats.strokes++;
        if (g().stroke_pattern && g().stroke_pat.is(Kind::Null)) { stats.skipped++; return; }
        const Mat &m = g().ctm;
        double ex = m.expansion();
        if (!(ex > 0) || !std::isfinite(ex)) return;
        StrokeStyle ss = g().ss;
        double w = ss.width;
        if (w <= 0) w = 1.0 / ex;  // thinnest line: one device pixel
        float alpha = g().sa;
        // Dash level of detail: a period far below a pixel draws as a solid line with the dash duty cycle.
        std::vector<double> dash = ss.dash;
        double on = 0, total = 0;
        for (size_t i = 0; i < dash.size(); i++) {
            total += dash[i];
            if (i % 2 == 0) on += dash[i];
        }
        if (dash.size() % 2 == 1) { on = total; total *= 2; }  // odd arrays repeat: on/off swap
        bool dashing = !dash.empty() && total > 0;
        if (dashing && total * ex < 0.125) {
            alpha *= float(on / total);
            dashing = false;
        }
        // A big hairline path (an abismo level: a million cell outlines) is flattened and deposited on a job
        // thread while the interpreter goes on; the painter paints its mask at this point of the display list.
        if (w * ex < 0.25 && !g().stroke_pattern && !no_hair_ && painter_ && !no_hair_async_ &&
            path_.pts.size() >= 4096 && size_t(cv_.w) * size_t(cv_.h) <= (size_t(16) << 20)) {
            hairline_async(m, w, ex, dashing ? float(0) : alpha, dashing, dash, total);
            return;
        }
        u64 c0 = cycles();
        Polys user;
        std::vector<bool> closed;
        flatten(path_, Mat{}, tol() / ex, user, &closed);
        u64 c1 = cycles();
        // LOD "hairline area": strokes under 0.25 px are their ink area (w · length · |det|) spread along the
        // pixels each segment crosses, capped at 1 per pixel. Joins and caps (O(w²)) are dropped.
        if (w * ex < 0.25 && !g().stroke_pattern && !no_hair_) {
            hairline_area(user, closed, m, w, dashing ? float(0) : alpha, dashing, dash, total, ss);
            return;
        }
        Polys out;
        // (clamped before the conversion: a width of 10^24 pt would overflow int)
        const double arc_n = w * ex * 2 + 8;
        Stroker sk{out, m, w / 2, std::isfinite(arc_n) ? int(std::clamp(arc_n, 8.0, 128.0)) : 128, w * ex < 0.5};
        for (size_t i = 0; i < user.subpaths(); i++) {
            auto sp = user.sub(i);
            if (!dashing) {
                sk.polyline(sp, closed[i], ss);
                continue;
            }
            dash_polyline(sk, sp, closed[i], ss, dash, total);
        }
        u64 c2 = cycles();
        if (op_prof_) {
            fprintf(stderr, "stroke: %zu pts %zu subpaths, dev width %.3f, dashing %d: flatten %.0fM stroker %.0fM cyc, out %zu pts",
                    user.pts.size(), user.subpaths(), w * ex, int(dashing), double(c1 - c0) / 1e6, double(c2 - c1) / 1e6, out.pts.size());
        }
        struct PT { bool on; u64 c; ~PT() { if (on) fprintf(stderr, " paint %.0fM\n", double(cycles() - c) / 1e6); } } pt{op_prof_, c2};
        if (g().stroke_pattern) {
            sync_canvas();
            SpanMask mk = rasterize(out, Rule::NonZero, cv_.w, cv_.h);
            if (!paint_pattern(mk, g().stroke_pat, alpha, g().stroke_pcol)) stats.skipped++;
            return;
        }
        if (stroke_capture_) { *stroke_capture_ = std::move(out); stroke_captured_ = true; return; }
        paint_polys(out, Rule::NonZero, g().stroke, alpha);
    }
    // B, B*, b, b* (the path closed first by the caller). With transparency in effect the fill and the stroke are
    // one object (§11.7.4.4, a knockout group of the two): where the stroke covers, only the stroke is seen over
    // the backdrop. The fill is painted outside the stroke's outline (its coverage times one minus the stroke's),
    // then the stroke (PARROCHA_NOFILLSTROKEKO=1: the fill and then the stroke over it).
    Polys *stroke_capture_ = nullptr;
    bool stroke_captured_ = false;
    const bool no_fsko_ = getenv("PARROCHA_NOFILLSTROKEKO") != nullptr;
    void fill_stroke(Rule rule) {
        const GState &G = g();
        const bool transp = G.fa < 1.f || G.sa < 1.f || G.bm != 0;
        if (!transp || no_fsko_ || oc_hidden_ || rec_ || G.stroke_pattern || G.ss.width * G.ctm.expansion() < 0.25) {
            fill(rule);
            stroke();
            return;
        }
        Polys outline;
        stroke_capture_ = &outline;
        stroke_captured_ = false;
        stroke();
        stroke_capture_ = nullptr;
        if (!stroke_captured_) {  // took another route (and painted): the fill goes under it as before
            fill(rule);
            return;
        }
        sync_canvas();
        const SpanMask sm = rasterize(outline, Rule::NonZero, cv_.w, cv_.h);
        std::shared_ptr<SpanMask> saved = g().clip;
        g().clip = std::make_shared<SpanMask>(subtract(saved.get(), sm, cv_.w, cv_.h));
        fill(rule);
        g().clip = std::move(saved);
        stroke();
    }


    // ---- hairline area deposit
    std::vector<float> hair_acc_;
    std::vector<u32> hair_touch_;
    const bool no_hair_ = getenv("PARROCHA_NOHAIR") != nullptr;
    void hairline_area(const Polys &user, const std::vector<bool> &closed, const Mat &m, double w, float alpha,
                       bool dashing, const std::vector<double> &dash, double total, const StrokeStyle &ss) {
        alpha = hair_alpha(alpha, dashing, dash, total);
        std::optional<SpanMask> mk = hair_mask(user, closed, m, w, ss.cap == 1, cv_.w, cv_.h, hair_acc_, hair_touch_);
        if (!mk) return;
        if (painter_) {
            std::array<float, 3> c{g().stroke[0], g().stroke[1], g().stroke[2]};
            defer([this, mk = std::move(*mk), c, alpha, clip = g().clip] { cv_.paint(mk, c.data(), alpha, clip.get()); });
        } else {
            cv_.paint(*mk, g().stroke, alpha, g().clip.get());
        }
    }
    // ---- dot batches (LOD): a run of hairline strokes made only of round-capped degenerate subpaths (dots: a
    // point stroked with a round cap paints a disc) with the same colour, alpha and clip is one coverage buffer,
    // each dot its disc's ink area in the pixel it sits in, capped at 1 per pixel and painted once when anything
    // else comes (flush_text). One mask per stroke costs ~0.3 us; a drawing can hold tens of millions of dots.
    // PARROCHA_NODOTS paints each stroke on its own (hairline_area).
    const bool no_dots_ = getenv("PARROCHA_NODOTS") != nullptr;
    struct DotBatch {
        bool active = false;
        float col[3] = {0, 0, 0};
        float alpha = 1;
        std::shared_ptr<SpanMask> clip;  // held: a freed clip's address cannot come back as a false match
        std::vector<u32> touch;
    } db_;
    bool dot_stroke() {
        const GState &G = g();
        if (no_dots_ || no_hair_ || G.ss.cap != 1 || G.stroke_pattern || G.bm || !G.ss.dash.empty()) return false;
        const Mat &m = G.ctm;
        const double ex = m.expansion();
        if (!(ex > 0) || !std::isfinite(ex)) return false;
        const double w = G.ss.width > 0 ? G.ss.width : 1.0 / ex;
        if (!(w * ex < 0.25)) return false;
        // Every subpath one point (moveto, then linetos to the same point and/or closepath); a lone moveto paints
        // nothing. Anything else, curves included, takes the general path.
        const std::vector<Verb> &vb = path_.verbs;
        const std::vector<Pt> &pt = path_.pts;
        if (vb.empty() || vb[0] != Verb::Move) return false;
        size_t k = 0;
        for (Verb v : vb) {
            if (v == Verb::Move) k++;
            else if (v == Verb::Line) {
                if (pt[k].x != pt[k - 1].x || pt[k].y != pt[k - 1].y) return false;
                k++;
            } else if (v != Verb::Close) return false;
        }
        if (tb_.active) flush_text();  // text queued before these dots paints first (the batch is empty then)
        const bool same = db_.active && db_.alpha == G.sa && db_.clip == G.clip && db_.col[0] == G.stroke[0] &&
                          db_.col[1] == G.stroke[1] && db_.col[2] == G.stroke[2];
        if (!same) {
            flush_dots();
            db_.active = true;
            std::copy_n(G.stroke, 3, db_.col);
            db_.alpha = G.sa;
            db_.clip = G.clip;
        }
        stats.strokes++;
        const int W = cv_.w, H = cv_.h;
        if (hair_acc_.size() != size_t(W) * size_t(H)) hair_acc_.assign(size_t(W) * size_t(H), 0.f);
        const float area = float(PI * (w / 2) * (w / 2) * std::fabs(m.det()));
        k = 0;
        for (size_t i = 0; i < vb.size(); i++) {
            if (vb[i] != Verb::Move) {
                if (vb[i] == Verb::Line) k++;
                continue;
            }
            const size_t at = k++;
            if (i + 1 == vb.size() || vb[i + 1] == Verb::Move) continue;  // a lone moveto
            const Pt c = m.apply(pt[at]);
            if (!(c.x >= 0 && c.x < W && c.y >= 0 && c.y < H)) continue;
            const size_t idx = size_t(std::min(H - 1, int(c.y))) * size_t(W) + size_t(std::min(W - 1, int(c.x)));
            if (hair_acc_[idx] == 0.f) db_.touch.push_back(u32(idx));
            hair_acc_[idx] += area;
        }
        return true;
    }
    void flush_dots() {
        if (!db_.active) return;
        db_.active = false;
        std::shared_ptr<SpanMask> clip = std::move(db_.clip);
        if (db_.touch.empty()) return;
        SpanMask mk = touch_mask(db_.touch, hair_acc_, cv_.w);
        db_.touch.clear();
        if (painter_) {
            std::array<float, 3> c{db_.col[0], db_.col[1], db_.col[2]};
            defer([this, mk = std::move(mk), c, a = db_.alpha, clip = std::move(clip)] { cv_.paint(mk, c.data(), a, clip.get()); });
        } else {
            cv_.paint(mk, db_.col, db_.alpha, clip.get());
        }
    }
    // ---- stray dots in parallel (dotpipe.hpp): a streamed page that is mostly dot strokes is scanned by workers,
    // and the dots of each batch (as above: same colour, alpha and clip) are counted per pixel instead of summed.
    // A batch's dots all have the same ink area a (or the scan stops), so a pixel's sum is a added c times in a
    // row from 0: the same float whatever the order the dots came in, which is what lets them be counted on any
    // thread. Each batch is painted, in order, once its counting is done; the batch still open when the scan stops
    // becomes db_ with exactly the sums dot_stroke would have, and run() goes on. PARROCHA_NODOTPIPE=1: off.
    const bool no_dotpipe_ = getenv("PARROCHA_NODOTPIPE") != nullptr;
    struct DotLayer {
        float col[3] = {0, 0, 0};
        float alpha = 1;
        float area = 0;
        std::shared_ptr<SpanMask> clip;
        u32 *cnt = nullptr;  // W·H counts (fresh zero pages)
        size_t bytes = 0;
        std::atomic<u32> lo{~u32(0)}, hi{0};  // touched index range
        std::atomic<int> pending{0};          // deposit jobs not done
        // The touched indices (with repeats) while they are few: a layer of a few dots is then read back from
        // them, not by scanning its whole range. Past W·H/32 of them the layer is dense and they are dropped.
        std::mutex mu;
        std::vector<u32> list;
        bool dense = false;
        ~DotLayer() { if (cnt) munmap(cnt, bytes); }
    };
    static bool dot_op_ok(u32 op) {
        switch (op) {
        case opcode("q"): case opcode("Q"): case opcode("cm"): case opcode("m"): case opcode("l"): case opcode("c"):
        case opcode("v"): case opcode("y"): case opcode("h"): case opcode("re"): case opcode("n"): case opcode("W"):
        case opcode("W*"): case opcode("w"): case opcode("J"): case opcode("j"): case opcode("M"): case opcode("i"):
        case opcode("g"): case opcode("G"): case opcode("rg"): case opcode("RG"): case opcode("k"): case opcode("K"):
        case opcode("cs"): case opcode("CS"): case opcode("sc"): case opcode("scn"): case opcode("SC"): case opcode("SCN"):
            return true;
        default: return false;
        }
    }
    // One of dot_op_ok's operators, exactly as run() applies it (with no name: cs and CS with one are applied
    // by the caller).
    void dot_exec(u32 op, const double *num, int nn, size_t q_base) {
        auto arg = [&](int i, int count) { return num[nn - count + i]; };
        switch (op) {
        case opcode("q"): if (gs_.size() < 4096) gs_.push_back(g()); break;
        case opcode("Q"): if (gs_.size() > q_base) gs_.pop_back(); break;
        case opcode("m"): if (nn >= 2) path_.move({arg(0, 2), arg(1, 2)}); break;
        case opcode("l"): if (nn >= 2) path_.line({arg(0, 2), arg(1, 2)}); break;
        case opcode("c"):
            if (nn >= 6) path_.cubic({arg(0, 6), arg(1, 6)}, {arg(2, 6), arg(3, 6)}, {arg(4, 6), arg(5, 6)});
            break;
        case opcode("v"): if (nn >= 4) path_.cubic(path_.cur, {arg(0, 4), arg(1, 4)}, {arg(2, 4), arg(3, 4)}); break;
        case opcode("y"):
            if (nn >= 4) path_.cubic({arg(0, 4), arg(1, 4)}, {arg(2, 4), arg(3, 4)}, {arg(2, 4), arg(3, 4)});
            break;
        case opcode("h"): path_.close(); break;
        case opcode("n"): end_path(); break;
        case opcode("W"): pending_clip_ = 0; break;
        case opcode("W*"): pending_clip_ = 1; break;
        case opcode("w"): if (nn >= 1) g().ss.width = std::fabs(arg(0, 1)); break;
        case opcode("J"): if (nn >= 1) g().ss.cap = std::clamp(int(arg(0, 1)), 0, 2); break;
        case opcode("j"): if (nn >= 1) g().ss.join = std::clamp(int(arg(0, 1)), 0, 2); break;
        case opcode("M"): if (nn >= 1) g().ss.miter = arg(0, 1); break;
        case opcode("i"): break;
        case opcode("g"): if (nn >= 1) device_color(false, 1, num, nn); break;
        case opcode("G"): if (nn >= 1) device_color(true, 1, num, nn); break;
        case opcode("rg"): if (nn >= 3) device_color(false, 3, num, nn); break;
        case opcode("RG"): if (nn >= 3) device_color(true, 3, num, nn); break;
        case opcode("k"): if (nn >= 4) device_color(false, 4, num, nn); break;
        case opcode("K"): if (nn >= 4) device_color(true, 4, num, nn); break;
        case opcode("sc"): case opcode("scn"): if (nn > 0) set_color(false, num, nn); break;
        case opcode("SC"): case opcode("SCN"): if (nn > 0) set_color(true, num, nn); break;
        case opcode("re"):
            if (nn >= 4) {
                double x = arg(0, 4), y = arg(1, 4), w = arg(2, 4), h = arg(3, 4);
                path_.move({x, y});
                path_.line({x + w, y});
                path_.line({x + w, y + h});
                path_.line({x, y + h});
                path_.close();
            }
            break;
        case opcode("cm"):
            if (nn >= 6) {
                Mat m{arg(0, 6), arg(1, 6), arg(2, 6), arg(3, 6), arg(4, 6), arg(5, 6)};
                Mat r = m.then(g().ctm);
                if (r.finite()) g().ctm = r;
            }
            break;
        default: break;
        }
    }
    // a added c times to base, in float, as dot_stroke's sums do (past 1 the sum only matters as "at least 1").
    static float dot_sum(float base, float a, u32 c) {
        if (!(a > 0)) return c && a != 0 ? base + a : base;  // a is never NaN or negative here; 0 adds nothing
        float s = base;
        for (u32 i = 0; i < c && s < 1.f; i++) s += a;
        return s;
    }
    // Counts n dots (user-space points P) of a layer, through m (the dots' CTM); any thread, with others.
    static void dot_deposit(const Mat &m, DotLayer &L, const double *P, u32 n, int W, int H, size_t dense_at,
                            std::vector<u32> &seen) {
        u32 *cnt = L.cnt;
        u32 lo = ~u32(0), hi = 0, run_i = ~u32(0), run_n = 0;
        seen.clear();
        for (u32 i = 0; i < n; i++) {
            // As dot_stroke places a dot.
            const Pt q = m.apply({P[2 * i], P[2 * i + 1]});
            if (!(q.x >= 0 && q.x < W && q.y >= 0 && q.y < H)) continue;
            const u32 idx = u32(std::min(H - 1, int(q.y))) * u32(W) + u32(std::min(W - 1, int(q.x)));
            if (idx == run_i) { run_n++; continue; }  // neighbouring dots share a pixel
            if (run_n) std::atomic_ref<u32>(cnt[run_i]).fetch_add(run_n, std::memory_order_relaxed);
            run_i = idx;
            run_n = 1;
            lo = std::min(lo, idx);
            hi = std::max(hi, idx);
            if (seen.size() <= dense_at) seen.push_back(idx);
        }
        if (run_n) std::atomic_ref<u32>(cnt[run_i]).fetch_add(run_n, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(L.mu);
            if (!L.dense && L.list.size() + seen.size() > dense_at) {
                L.dense = true;
                std::vector<u32>().swap(L.list);
            }
            if (!L.dense) L.list.insert(L.list.end(), seen.begin(), seen.end());
        }
        if (lo <= hi) {
            u32 v = L.lo.load();
            while (lo < v && !L.lo.compare_exchange_weak(v, lo)) {}
            v = L.hi.load();
            while (hi > v && !L.hi.compare_exchange_weak(v, hi)) {}
        }
    }
    // Moves a layer's counts into hair_acc_ (zero there) as sums, leaving its counts zero; returns the touched
    // pixels in order.
    std::vector<u32> dot_layer_sums(DotLayer &L) {
        std::vector<u32> touch;
        auto take = [&](u32 i) {
            const u32 c = L.cnt[i];
            touch.push_back(i);
            hair_acc_[i] = dot_sum(hair_acc_[i], L.area, c);
            L.cnt[i] = 0;
        };
        if (!L.dense) {
            std::sort(L.list.begin(), L.list.end());
            L.list.erase(std::unique(L.list.begin(), L.list.end()), L.list.end());
            for (u32 i : L.list) take(i);
            L.list.clear();
        } else {
            const u32 lo = L.lo.load(), hi = L.hi.load();
            for (u32 i = lo; i <= hi && lo <= hi; i++)
                if (L.cnt[i]) take(i);
        }
        return touch;
    }
    // The layer as dot_stroke's open batch (db_ inactive before).
    void dot_layer_to_batch(DotLayer &L) {
        db_.active = true;
        std::copy_n(L.col, 3, db_.col);
        db_.alpha = L.alpha;
        db_.clip = L.clip;
        db_.touch = dot_layer_sums(L);
    }
    // Where run() goes on: 0 when the page is not one for the scan (nothing done), else the place the scan
    // stopped at (the content's end when it got there), with every dot before it painted or in db_.
    u64 dots_stream(Bytes content, const Obj &res, size_t q_base) {
        Feed *f = feed_.get();
        if (no_dotpipe_ || no_dots_ || no_hair_ || nested_ || rec_ || db_.active || tb_.active || oc_hidden_ ||
            !path_.verbs.empty() || pending_clip_ >= 0 || cv_.w <= 0 || cv_.h <= 0 ||
            size_t(cv_.w) * size_t(cv_.h) > (size_t(16) << 20))
            return 0;
        const bool tr = getenv("PARROCHA_TRAZA") != nullptr;
        const auto t0 = std::chrono::steady_clock::now();
        auto since = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
        TokenPipe::Avail av = [f](u64 upto) -> u64 {
            std::unique_lock<std::mutex> lk(f->mu);
            f->cv.wait(lk, [&] { return f->done || f->avail >= upto || f->cancel; });
            return f->done ? f->final_n : f->avail;
        };
        // Only if the first 64 KiB are nothing but numbers, names and the scan's operators, a quarter of them S.
        {
            const u64 PROBE = u64(64) << 10;
            const u64 n = av(PROBE), m = std::min(n, PROBE);
            Lexer lx(Bytes{content.p, size_t(m)});
            u64 kws = 0, ss = 0;
            for (;;) {
                Token t = lx.next();
                if (t.t == Tok::End || (lx.pos() >= m && n > m)) break;  // the end, or a token maybe cut short
                if (t.t == Tok::Int || t.t == Tok::Real || t.t == Tok::Name) continue;
                if (t.t != Tok::Keyword) return 0;
                const auto k = t.text.sv();
                const u32 op = k.size() <= 3 ? opcode_rt(k) : 0xFFFFFFFFu;
                kws++;
                if (op == opcode("S")) ss++;
                else if (!dot_op_ok(op)) return 0;
            }
            if (kws < 256 || ss * 4 < kws) return 0;
        }
        static const unsigned nth = getenv("PARROCHA_DOT_THREADS") ? unsigned(std::max(1, atoi(getenv("PARROCHA_DOT_THREADS"))))
                                                                    : std::clamp(cpu_count(), 2u, 12u);
        static const unsigned nin = getenv("PARROCHA_DOT_INFLATE") ? unsigned(std::max(1, atoi(getenv("PARROCHA_DOT_INFLATE"))))
                                                                    : std::clamp(cpu_count() / 2, 2u, 8u);
        const size_t C = size_t(2) << 20, window = size_t(nth) * 3;
        f->threads_hint = nin;
        f->window = u64(window + 8) * C + (u64(32) << 20);
        f->cv.notify_all();
        const int W = cv_.w, H = cv_.h;
        if (hair_acc_.size() != size_t(W) * size_t(H)) hair_acc_.assign(size_t(W) * size_t(H), 0.f);
        // Batches are painted on the painter thread, as run() would (it keeps it for the rest of the page).
        if (!painter_ && !getenv("PARROCHA_NOPIPE") && !getenv("PARROCHA_NOPAINTER")) start_painter();
        const size_t cnt_bytes = size_t(W) * size_t(H) * sizeof(u32);
        const size_t dense_at = size_t(W) * size_t(H) / 32;
        // Count buffers come back zeroed when their layer is painted, and are reused.
        std::vector<u32 *> pool;
        struct PoolFree {
            std::vector<u32 *> &p;
            size_t bytes;
            ~PoolFree() { for (u32 *b : p) munmap(b, bytes); }
        } pool_free{pool, cnt_bytes};
        DotPipe pipe(content, av, dot_op_ok, nth, C, window);
        std::deque<std::unique_ptr<DotLayer>> closed;  // in paint order
        std::unique_ptr<DotLayer> cur;
        auto paint_front = [&] {  // the oldest closed layer, once its counts are in
            DotLayer &L = *closed.front();
            pipe.wait([&] { return L.pending.load() == 0; });
            dot_layer_to_batch(L);
            flush_dots();
            pool.push_back(L.cnt);
            L.cnt = nullptr;
            closed.pop_front();
        };
        struct Dep { Mat m; DotLayer *L; u32 a, n; };
        constexpr u32 INLINE_DOTS = 512;  // runs this short are counted here: a job for them costs more
        std::vector<u32> seen_here;
        u64 at = 0, nchunks = 0, ndots = 0;
        for (u64 k = 0;; k++) {
            DotChunk *c = pipe.get(k);
            if (!c) break;  // (never: the pipe is not stopped before)
            nchunks++;
            u64 stop = c->stop;
            std::vector<Dep> deps;
            // The chunk's slot is released when the interpreter and every deposit job of it are done with it.
            auto left = std::make_shared<std::atomic<int>>(1);
            // Hands the deposits gathered so far to the workers: before any wait on a layer's counts (they may be
            // among them) and at the end of the chunk.
            auto post_deps = [&] {
                if (deps.empty()) return;
                left->fetch_add(1, std::memory_order_relaxed);
                pipe.post([&pipe, c, k, W, H, dense_at, left, deps = std::move(deps)] {
                    std::vector<u32> seen;
                    for (const Dep &d : deps) dot_deposit(d.m, *d.L, c->pts.data() + 2 * size_t(d.a), d.n, W, H, dense_at, seen);
                    for (const Dep &d : deps) d.L->pending.fetch_sub(1, std::memory_order_acq_rel);
                    if (left->fetch_sub(1, std::memory_order_acq_rel) == 1) pipe.release(k);
                    pipe.notify();  // the interpreter may wait on these layers
                });
                deps.clear();
            };
            // Ends the open batch. At most 16 wait to be painted (each holds a W·H count buffer).
            auto close_cur = [&] {
                if (cur) closed.push_back(std::move(cur));
                if (closed.size() > 16) {
                    post_deps();
                    while (closed.size() > 16) paint_front();
                }
            };
            for (const DotChunk::Item &it : c->items) {
                if (it.kind == DotChunk::Op) {
                    if (it.has_name) {
                        // A device space (set_colorspace looks nothing up for these); others go on in run().
                        const Bytes nm{content.p + it.name, it.name_n};
                        const auto v = nm.sv();
                        if (v != "DeviceRGB" && v != "DeviceGray" && v != "DeviceCMYK" && v != "RGB" && v != "G" && v != "CMYK") {
                            stop = it.pos;
                            break;
                        }
                        (void)set_colorspace(it.op == opcode("CS"), nm, res);
                    } else {
                        dot_exec(it.op, c->nums.data() + it.a, it.nn, q_base);
                    }
                    stats.ops++;
                    continue;
                }
                // A run of dots: dot_stroke's conditions, the same for all of them (nothing changes in between).
                const GState &G = g();
                const Mat &m = G.ctm;
                const double ex = m.expansion();
                const double w = G.ss.width > 0 ? G.ss.width : 1.0 / ex;
                if (oc_hidden_ || !path_.verbs.empty() || pending_clip_ >= 0 || G.stroke_pattern || !G.ss.dash.empty() ||
                    !(ex > 0) || !std::isfinite(ex) || !(w * ex < 0.25) || (G.ss.cap == 1 && G.bm)) {
                    stop = it.pos;
                    break;
                }
                const Pt last{c->pts[2 * (it.a + it.n - 1)], c->pts[2 * (it.a + it.n - 1) + 1]};
                if (G.ss.cap != 1) {
                    // Square or butt caps: a stroke of no length paints nothing (stroke() takes it as a hairline
                    // with no segments), but it ends the batch before it (flush_text).
                    close_cur();
                    stats.ops += it.ops;
                    stats.strokes += it.n;
                    path_.cur = path_.start = last;
                    continue;
                }
                const float area = float(PI * (w / 2) * (w / 2) * std::fabs(m.det()));
                const bool same = cur && cur->alpha == G.sa && cur->clip == G.clip && cur->col[0] == G.stroke[0] &&
                                  cur->col[1] == G.stroke[1] && cur->col[2] == G.stroke[2];
                if (same && cur->area != area) {  // one batch, two sizes of dot: the sums need their order
                    stop = it.pos;
                    break;
                }
                if (!same) {
                    close_cur();
                    cur = std::make_unique<DotLayer>();
                    std::copy_n(G.stroke, 3, cur->col);
                    cur->alpha = G.sa;
                    cur->clip = G.clip;
                    cur->area = area;
                    if (!pool.empty()) {
                        cur->cnt = pool.back();
                        pool.pop_back();
                    } else {
                        void *mp = mmap(nullptr, cnt_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | PARROCHA_MAP_NORESERVE, -1, 0);
                        if (mp == MAP_FAILED) { cur.reset(); stop = it.pos; break; }
                        cur->cnt = static_cast<u32 *>(mp);
                    }
                    cur->bytes = cnt_bytes;
                }
                if (it.n < INLINE_DOTS) {
                    dot_deposit(m, *cur, c->pts.data() + 2 * size_t(it.a), it.n, W, H, dense_at, seen_here);
                } else {
                    cur->pending++;
                    deps.push_back({m, cur.get(), it.a, it.n});
                }
                stats.ops += it.ops;
                stats.strokes += it.n;
                ndots += it.n;
                // What the last stroke leaves: its point is the current point (v reads it after the clear).
                path_.cur = path_.start = last;
            }
            const bool last = c->last;
            const u64 end = c->end;
            post_deps();
            if (left->fetch_sub(1, std::memory_order_acq_rel) == 1) pipe.release(k);
            if (stop != ~u64(0)) { at = stop; break; }
            feed_release(std::min<u64>(end, (k + 1) * C));
            if (last) { at = end; break; }
            while (!closed.empty() && closed.front()->pending.load() == 0) paint_front();
        }
        const double t_scan = since();
        while (!closed.empty()) paint_front();
        if (cur) {
            pipe.wait([&] { return cur->pending.load() == 0; });
            dot_layer_to_batch(*cur);
        }
        pipe.stop();
        f->threads_hint = 0;
        f->window = u64(64) << 20;
        f->cv.notify_all();
        if (tr) fprintf(stderr, "dot scan: %llu chunks, %llu dots, run() goes on at %llu; %.3fs, painted %.3fs\n",
                        (unsigned long long)nchunks, (unsigned long long)ndots, (unsigned long long)at, t_scan, since());
        return at;
    }
    // Dashed thin strokes: the dash duty cycle as alpha (dash LOD at this scale).
    float hair_alpha(float alpha, bool dashing, const std::vector<double> &dash, double total) {
        if (!dashing) return alpha;
        double on = 0;
        for (size_t i = 0; i < dash.size(); i++) if (i % 2 == 0) on += dash[i];
        if (dash.size() % 2 == 1) on = total / 2;
        return g().sa * float(total > 0 ? on / total : 1);
    }
    // The hairline coverage of a flattened path: each segment's ink area spread over the pixels it crosses, capped
    // at 1 per pixel (acc: W·H zeros, left zeroed; touch: scratch). Nothing when no pixel is touched. With round
    // caps a degenerate subpath (see Stroker::polyline) is a dot: its disc's ink area in the pixel it sits in.
    static std::optional<SpanMask> hair_mask(const Polys &user, const std::vector<bool> &closed, const Mat &m, double w,
                                             bool round, int W, int H, std::vector<float> &acc, std::vector<u32> &touch) {
        auto segs = [&](auto &&dep, auto &&dot, int) {
            for (size_t i = 0; i < user.subpaths(); i++) {
                auto sp = user.sub(i);
                size_t q = 1;
                while (q < sp.size() && sp[q].x == sp[0].x && sp[q].y == sp[0].y) q++;
                if (q == sp.size()) {  // one place: its segments have no length
                    if (round && (sp.size() >= 2 || closed[i])) dot(sp[0]);
                    continue;
                }
                for (size_t q = 0; q + 1 < sp.size(); q++) dep(sp[q], sp[q + 1]);
                if (closed[i] && sp.size() > 2) dep(sp.back(), sp.front());
            }
        };
        return hair_mask_g(segs, hair_bands(user.pts.size(), H), m, w, W, H, acc, touch);
    }
    // The same for a path, flattened on the fly (each band walks it; nothing is stored): the segments
    // hair_mask(flatten(p, identity, tol)) would see, in the same order.
    static std::optional<SpanMask> hair_mask_path(const Path &p, double tol, const Mat &m, double w, bool round, int W,
                                                  int H, std::vector<float> &acc, std::vector<u32> &touch) {
        const int nb = hair_bands(p.pts.size(), H);
        // Each band walks only the subpaths (Move to Move) that may reach its rows: one pass bounds each subpath's
        // device rows by its points (a curve stays within its control points), with two rows of slack beyond the
        // band test's own; the walk keeps the path order. A subpath with a non-finite point reaches every band.
        struct Range { size_t v0 = 0, k0 = 0, v1 = 0; bool any = false; };
        std::vector<Range> rg(static_cast<size_t>(nb));
        if (nb > 1) {
            auto band_of = [&](i64 r) {
                r = std::clamp<i64>(r, 0, H - 1);
                int b = int(r * nb / H);
                while (b > 0 && i64(H) * b / nb > r) b--;
                while (b + 1 < nb && i64(H) * (b + 1) / nb <= r) b++;
                return b;
            };
            size_t v = 0, k = 0;
            const size_t nv = p.verbs.size();
            while (v < nv) {
                const size_t sv = v, sk = k;
                double lo = 1e300, hi = -1e300;
                bool bad = false;
                do {
                    const int np = p.verbs[v] == Verb::Cubic ? 3 : p.verbs[v] == Verb::Close ? 0 : 1;
                    for (int j = 0; j < np; j++, k++) {
                        const double y = m.b * p.pts[k].x + m.d * p.pts[k].y + m.f;
                        if (!std::isfinite(y)) bad = true;
                        lo = y < lo ? y : lo;
                        hi = y > hi ? y : hi;
                    }
                    v++;
                } while (v < nv && p.verbs[v] != Verb::Move);
                int b0 = 0, b1 = nb - 1;
                if (!bad) {
                    if (hi < lo) continue;  // no points
                    const double flo = std::floor(lo) - 3, fhi = std::floor(hi) + 3;
                    if (fhi < 0 || flo >= H) continue;
                    b0 = band_of(i64(std::max(flo, -1.0)));
                    b1 = band_of(i64(std::min(fhi, double(H))));
                }
                for (int b = b0; b <= b1; b++) {
                    Range &r = rg[size_t(b)];
                    if (!r.any) { r.any = true; r.v0 = sv; r.k0 = sk; }
                    r.v1 = v;
                }
            }
        } else {
            rg[0] = {0, 0, p.verbs.size(), true};
        }
        auto segs = [&](auto &&dep, auto &&dot, int band) {
            const Range &r = rg[size_t(band)];
            if (!r.any) return;
            Pt first{}, prev{};
            size_t cnt = 0;
            bool cl = false, moved = false, same = true;
            auto endsub = [&] {
                if (cl && cnt > 2) dep(prev, first);
                if (same && round && (cnt >= 2 || cl)) dot(first);
            };
            flatten_visit_range(
                p, Mat{}, tol, r.v0, r.v1, r.k0,
                [&](Pt q) {
                    if (moved) endsub();
                    first = prev = q;
                    cnt = 1;
                    cl = false;
                    moved = true;
                    same = true;
                },
                [&](Pt q) {
                    if (cnt == 0) { first = prev = q; cnt = 1; return; }
                    if (q.x != first.x || q.y != first.y) same = false;
                    dep(prev, q);
                    prev = q;
                    cnt++;
                },
                [&] {
                    if (moved) cl = true;
                });
            if (moved) endsub();
        };
        return hair_mask_g(segs, nb, m, w, W, H, acc, touch);
    }
    // Row bands for a hairline mask: big paths are deposited band by band in parallel.
    static int hair_bands(size_t npts, int H) {
        return npts >= (size_t(1) << 16) && H >= 64 ? int(std::clamp(cpu_count(), 1u, 16u)) : 1;
    }
    template <class Segs>
    static std::optional<SpanMask> hair_mask_g(Segs &segs, int nb, const Mat &m, double w, int W, int H,
                                               std::vector<float> &acc, std::vector<u32> &touch) {
        if (acc.size() != size_t(W) * size_t(H)) acc.assign(size_t(W) * size_t(H), 0.f);
        const double det = std::fabs(m.det());
        auto deposit = [&](Pt ua, Pt ub, int ylo, int yhi, std::vector<u32> &touch) {
            Pt a = m.apply(ua), b = m.apply(ub);
            // Rows this segment can touch (one row of slack); a band skips the others.
            if (std::floor(std::max(a.y, b.y)) + 1 < ylo || std::floor(std::min(a.y, b.y)) - 1 >= yhi) return;
            double ulen = std::hypot(ub.x - ua.x, ub.y - ua.y);
            if (!(ulen > 0)) return;
            double area = w * ulen * det;
            // Clip to the canvas (parametric), then walk the grid.
            double t0 = 0, t1 = 1, dx = b.x - a.x, dy = b.y - a.y;
            auto clipt = [&](double p, double q) {
                if (p == 0) return q >= 0;
                double r = q / p;
                if (p < 0) { if (r > t1) return false; if (r > t0) t0 = r; }
                else { if (r < t0) return false; if (r < t1) t1 = r; }
                return true;
            };
            if (!clipt(-dx, a.x) || !clipt(dx, W - a.x) || !clipt(-dy, a.y) || !clipt(dy, H - a.y)) return;
            if (t1 <= t0) return;
            double x = a.x + dx * t0, y = a.y + dy * t0;
            int ix = std::min(W - 1, std::max(0, int(std::floor(x)))), iy = std::min(H - 1, std::max(0, int(std::floor(y))));
            int sx = dx > 0 ? 1 : dx < 0 ? -1 : 0, sy = dy > 0 ? 1 : dy < 0 ? -1 : 0;
            double tdx = sx ? std::fabs(1.0 / dx) : 1e300, tdy = sy ? std::fabs(1.0 / dy) : 1e300;
            double tmx = sx > 0 ? (ix + 1 - a.x) / dx : sx < 0 ? (ix - a.x) / dx : 1e300;
            double tmy = sy > 0 ? (iy + 1 - a.y) / dy : sy < 0 ? (iy - a.y) / dy : 1e300;
            double t = t0;
            for (int guard = 0; guard < 4 * (W + H) && t < t1; guard++) {
                double tn = std::min({tmx, tmy, t1});
                float add = float(area * (tn - t));
                if (iy >= ylo && iy < yhi) {
                    size_t idx = size_t(iy) * size_t(W) + size_t(ix);
                    if (acc[idx] == 0.f) touch.push_back(u32(idx));
                    acc[idx] += add;
                }
                t = tn;
                if (t >= t1) break;
                if (tmx < tmy) { ix += sx; tmx += tdx; if (ix < 0 || ix >= W) break; }
                else { iy += sy; tmy += tdy; if (iy < 0 || iy >= H) break; }
            }
        };
        // A round dot: the disc's ink area, in the pixel holding its centre.
        const float dot_area = float(PI * (w / 2) * (w / 2) * det);
        auto dot = [&](Pt uc, int ylo, int yhi, std::vector<u32> &touch) {
            const Pt c = m.apply(uc);
            if (!(c.x >= 0 && c.x < W && c.y >= 0 && c.y < H)) return;
            const int ix = std::min(W - 1, int(c.x)), iy = std::min(H - 1, int(c.y));
            if (iy < ylo || iy >= yhi) return;
            const size_t idx = size_t(iy) * size_t(W) + size_t(ix);
            if (acc[idx] == 0.f) touch.push_back(u32(idx));
            acc[idx] += dot_area;
        };
        // Big paths: row bands in parallel. Each band walks the segments in order (all those that may reach it) but
        // deposits only in its own rows, so every pixel adds the same terms in the same order as one pass would.
        auto touches = std::vector<std::vector<u32>>(size_t(nb));
        auto masks = std::vector<SpanMask>(size_t(nb));
        std::vector<char> any(size_t(nb), 0);
        auto band = [&](int k) {
            const int ylo = int(i64(H) * k / nb), yhi = int(i64(H) * (k + 1) / nb);
            std::vector<u32> &tc = nb == 1 ? touch : touches[size_t(k)];
            tc.clear();
            segs([&](Pt ua, Pt ub) { deposit(ua, ub, ylo, yhi, tc); }, [&](Pt uc) { dot(uc, ylo, yhi, tc); }, k);
            if (tc.empty()) return;
            any[size_t(k)] = 1;
            masks[size_t(k)] = touch_mask(tc, acc, W);
        };
        if (nb == 1) band(0);
        else Pool::get().parallel_for(nb, band);
        // Stitch the bands (rows ascending): the mask one pass would build.
        int first = -1, last = -1;
        for (int k = 0; k < nb; k++) if (any[size_t(k)]) { if (first < 0) first = k; last = k; }
        if (first < 0) return std::nullopt;
        if (first == last) return std::move(masks[size_t(first)]);
        SpanMask mk;
        mk.y0 = masks[size_t(first)].y0;
        const int yend = masks[size_t(last)].y0 + masks[size_t(last)].h;
        mk.h = yend - mk.y0;
        mk.row.assign(size_t(mk.h) + 1, 0);
        u32 base = 0;
        int filled = mk.y0;
        for (int k = first; k <= last; k++) {
            if (!any[size_t(k)]) continue;
            const SpanMask &bm = masks[size_t(k)];
            for (int y = filled; y < bm.y0; y++) mk.row[size_t(y - mk.y0)] = base;
            for (int y = bm.y0; y < bm.y0 + bm.h; y++) mk.row[size_t(y - mk.y0)] = base + bm.row[size_t(y - bm.y0)];
            filled = bm.y0 + bm.h;
            mk.spans.insert(mk.spans.end(), bm.spans.begin(), bm.spans.end());
            base += u32(bm.spans.size());
        }
        mk.row[size_t(mk.h)] = base;
        return mk;
    }
    // The mask of the touched pixels (their coverage capped at 1); zeroes them in acc.
    static SpanMask touch_mask(std::vector<u32> &touch, std::vector<float> &acc, int W) {
        // Rows touched often enough (a fine grid seen from afar) are scanned instead of sorting the touches: the
        // pixels with ink, in the same order, give the same spans. PARROCHA_NOHAIRSCAN=1: always sorted.
        static const bool no_scan = getenv("PARROCHA_NOHAIRSCAN") != nullptr;
        if (!no_scan) {
            const auto [lo, hi] = std::minmax_element(touch.begin(), touch.end());
            const int y0 = int(*lo / u32(W)), y1 = int(*hi / u32(W));
            if (touch.size() * 32 >= size_t(y1 - y0 + 1) * size_t(W)) {  // at least 1 in 32 touched
                SpanMask mk;
                mk.y0 = y0;
                mk.h = y1 - y0 + 1;
                mk.row.assign(size_t(mk.h) + 1, 0);
                for (int y = y0; y <= y1; y++) {
                    const u32 r0 = u32(mk.spans.size());
                    mk.row[size_t(y - y0)] = r0;
                    float *r = acc.data() + size_t(y) * size_t(W);
                    for (int x = 0; x < W; x++) {
                        if (r[x] == 0.f) continue;
                        const float c = std::min(1.f, r[x]);
                        r[x] = 0.f;
                        if (!(c > 0)) continue;
                        if (mk.spans.size() > r0 && mk.spans.back().x1 == x && mk.spans.back().a == c) mk.spans.back().x1++;
                        else mk.spans.push_back(Span{x, x + 1, c});
                    }
                }
                mk.row[size_t(mk.h)] = u32(mk.spans.size());
                return mk;
            }
        }
        std::sort(touch.begin(), touch.end());
        SpanMask mk;
        mk.y0 = int(touch.front() / u32(W));
        int ylast = int(touch.back() / u32(W));
        mk.h = ylast - mk.y0 + 1;
        mk.row.assign(size_t(mk.h) + 1, 0);
        int cur = mk.y0;
        mk.row[0] = 0;
        for (u32 idx : touch) {
            int y = int(idx / u32(W)), x = int(idx % u32(W));
            while (cur < y) { cur++; mk.row[size_t(cur - mk.y0)] = u32(mk.spans.size()); }
            float c = std::min(1.f, acc[idx]);
            acc[idx] = 0.f;
            if (!(c > 0)) continue;
            if (!mk.spans.empty() && int(idx / u32(W)) == y && mk.spans.back().x1 == x && mk.spans.back().a == c &&
                mk.row[size_t(y - mk.y0)] < mk.spans.size())
                mk.spans.back().x1++;
            else mk.spans.push_back(Span{x, x + 1, c});
        }
        while (cur < ylast + 1) { cur++; mk.row[size_t(cur - mk.y0)] = u32(mk.spans.size()); }
        return mk;
    }
    struct Jobs {
        std::vector<std::thread> th;
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::function<void()>> q;
        bool stop = false;
        explicit Jobs(unsigned n) {
            for (unsigned i = 0; i < n; i++)
                th.emplace_back([this] {
                    for (;;) {
                        std::function<void()> f;
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            cv.wait(lk, [&] { return stop || !q.empty(); });
                            if (q.empty()) return;
                            f = std::move(q.front());
                            q.pop_front();
                        }
                        f();
                    }
                });
        }
        void submit(std::function<void()> f) {
            {
                std::lock_guard<std::mutex> lk(mu);
                q.push_back(std::move(f));
            }
            cv.notify_one();
        }
        ~Jobs() {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv.notify_all();
            for (auto &t : th) t.join();
        }
    };
    std::unique_ptr<Jobs> jobs_;
    Jobs &jobs() {
        if (!jobs_) jobs_ = std::make_unique<Jobs>(std::clamp(cpu_count() / 3, 2u, 4u));
        return *jobs_;
    }
    const bool no_hair_async_ = getenv("PARROCHA_NOHAIRASYNC") != nullptr;
    void hairline_async(const Mat &m, double w, double ex, float alpha, bool dashing, const std::vector<double> &dash, double total) {
        alpha = hair_alpha(alpha, dashing, dash, total);
        Path p;
        if (pending_clip_ >= 0) p = path_;  // the clip still needs it
        else {
            p = std::move(path_);
            path_.clear();
        }
        const double tl = tol() / ex;
        const int W = cv_.w, H = cv_.h;
        const bool round = g().ss.cap == 1;
        auto task = std::make_shared<std::packaged_task<std::optional<SpanMask>()>>([p = std::move(p), m, w, tl, W, H, round] {
            Polys user;
            std::vector<bool> closed;
            static const bool tr = getenv("PARROCHA_TRAZA") != nullptr;
            const double t0 = tr ? now() : 0;
            thread_local std::vector<float> acc;
            thread_local std::vector<u32> touch;
            std::optional<SpanMask> r;
            if (p.pts.size() >= (size_t(1) << 16)) r = hair_mask_path(p, tl, m, w, round, W, H, acc, touch);
            else {
                flatten(p, Mat{}, tl, user, &closed);
                r = hair_mask(user, closed, m, w, round, W, H, acc, touch);
            }
            if (tr) fprintf(stderr, "hair job: %zu path pts, %.4fs\n", p.pts.size(), now() - t0);
            return r;
        });
        std::shared_future<std::optional<SpanMask>> fut = task->get_future().share();
        jobs().submit([task] { (*task)(); });
        std::array<float, 3> c{g().stroke[0], g().stroke[1], g().stroke[2]};
        defer([this, fut, c, alpha, clip = g().clip] {
            const std::optional<SpanMask> &mk = fut.get();
            if (mk) cv_.paint(*mk, c.data(), alpha, clip.get());
        });
    }

    void dash_polyline(Stroker &sk, std::span<const Pt> sp, bool closed, const StrokeStyle &ss,
                       const std::vector<double> &dash, double total) {
        std::vector<Pt> pts(sp.begin(), sp.end());
        if (closed && !pts.empty()) pts.push_back(pts.front());
        std::vector<double> d = dash;
        if (d.size() % 2 == 1) d.insert(d.end(), dash.begin(), dash.end());  // sums to `total`
        double ph0 = std::fmod(ss.phase, total);
        if (ph0 < 0) ph0 += total;
        size_t di = 0;
        double left = 0;
        bool on = true;
        // The dash state at a distance `dist` from the start of the subpath: it depends on nothing else.
        auto state_at = [&](double dist) {
            double u = std::fmod(ph0 + dist, total);
            if (!(u >= 0)) u = 0;
            di = 0;
            while (di + 1 < d.size() && d[di] <= u) { u -= d[di]; di++; }
            left = std::max(d[di] - u, 0.0);
            on = di % 2 == 0;
        };
        state_at(0);
        // Dash culling: the part of a segment that stays farther from the canvas than the stroke can reach (half
        // the width times the miter limit, plus a margin) paints nothing, so the dashes there are not made: the
        // walk jumps to the dash state where the segment comes into view and leaves it where it goes out (a line
        // dashed to 10^9 pt off the page costs its visible dashes). PARROCHA_NODASHCULL=1 makes them all.
        static const bool cull_on = getenv("PARROCHA_NODASHCULL") == nullptr;
        const double reach = sk.hw * sk.m.expansion() * std::max(1.0, ss.miter) + 4;
        const bool cull = cull_on && std::isfinite(reach) && reach < 1e7;
        const double X0 = -reach, Y0 = -reach, X1 = cv_.w + reach, Y1 = cv_.h + reach;
        // The visible parameter interval [t0, t1] of the device segment a -> b (Liang-Barsky); false: none.
        auto visible = [&](Pt a, Pt b, double &t0, double &t1) {
            const Pt A = sk.m.apply(a), B = sk.m.apply(b);
            t0 = 0;
            t1 = 1;
            const double dx = B.x - A.x, dy = B.y - A.y;
            const double p[4] = {-dx, dx, -dy, dy}, q[4] = {A.x - X0, X1 - A.x, A.y - Y0, Y1 - A.y};
            for (int k = 0; k < 4; k++) {
                if (p[k] == 0) {
                    if (q[k] < 0) return false;
                    continue;
                }
                const double r = q[k] / p[k];
                if (p[k] < 0) t0 = std::max(t0, r);
                else t1 = std::min(t1, r);
            }
            return t0 <= t1;
        };
        std::vector<Pt> run;
        if (on && !pts.empty()) run.push_back(pts[0]);
        u64 pieces = 0;
        double travelled = 0;  // distance from the subpath's start to the current segment's start
        for (size_t i = 0; i + 1 < pts.size(); i++) {
            Pt a = pts[i], b = pts[i + 1];
            double len = std::hypot(b.x - a.x, b.y - a.y), pos = 0, end = len;
            auto at = [&](double s) {
                const double t = s / len;
                return Pt{a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t};
            };
            if (cull && len > 0 && std::isfinite(len)) {
                double t0, t1;
                if (!visible(a, b, t0, t1)) t0 = t1 = 1;  // nothing of it shows: straight to its end
                // Jump to where it comes into view (when that is past the current dash piece).
                if (t0 * len > pos + left) {
                    if (on && run.size() > 1) sk.polyline(run, false, ss);
                    run.clear();
                    pos = t0 * len;
                    state_at(travelled + pos);
                    if (on) run.push_back(at(pos));
                }
                end = std::max(pos, t1 * len);
            }
            while (end - pos > left) {
                pos += left;
                Pt c = at(pos);
                if (on) {
                    run.push_back(c);
                    sk.polyline(run, false, ss);
                    run.clear();
                } else {
                    run.push_back(c);
                }
                on = !on;
                di = (di + 1) % d.size();
                left = d[di];
                if (++pieces > 20000000) return;  // budget: tens of millions of dashes
            }
            if (end < len) {
                // Out of view for the rest of the segment: close the visible piece and carry the state to its end.
                if (on && run.size() > 1) { run.push_back(at(end)); sk.polyline(run, false, ss); }
                run.clear();
                state_at(travelled + len);
                if (on) run.push_back(b);
            } else {
                left -= len - pos;
                if (on) run.push_back(b);
            }
            travelled += len;
        }
        if (on && run.size() > 1) sk.polyline(run, false, ss);
    }

    void apply_clip() {
        if (pending_clip_ < 0) return;
        stats.clips++;
        if (nested_) {
            static const bool eager = getenv("PARROCHA_NC_EAGER") != nullptr;
            if (eager) {
                flatten(path_, g().ctm, NestedClips::TOL, scratch_);
                if (!nested_->clip(scratch_, pending_clip_ != 0)) nested_abort_ = true;
            } else if (!nested_->clip_path(path_, g().ctm, pending_clip_ != 0)) nested_abort_ = true;
            g().nested_clips++;
            pending_clip_ = -1;
            return;
        }
        flatten(path_, g().ctm, tol(), scratch_);
        SpanMask m = rasterize(scratch_, pending_clip_ ? Rule::EvenOdd : Rule::NonZero, cv_.w, cv_.h);
        auto nm = std::make_shared<SpanMask>(g().clip ? intersect(*g().clip, m) : std::move(m));
        g().clip = std::move(nm);
        pending_clip_ = -1;
    }

    void end_path() {
        apply_clip();
        path_.clear();
    }

    // ------------------------------------------------------------------------------------------ text

    std::shared_ptr<Type1Font> standard_font(const std::string &stem, std::unordered_map<std::string, double> *afm) {
        // The URW base-35 clones (.t1 + .afm): $PARROCHA_FONTS, the directory fixed at build time
        // (PARROCHA_FETCH_FONTS / PARROCHA_FONT_DIR), then the usual Linux and Homebrew places.
        static const std::string dir = [] {
            if (const char *e = getenv("PARROCHA_FONTS"); e && *e) return std::string(e);
            const char *cands[] = {
#ifdef PARROCHA_FONT_DIR
                PARROCHA_FONT_DIR,
#endif
                "/usr/share/fonts/type1/urw-base35", "/usr/share/fonts/urw-base35", "/usr/local/share/fonts/urw-base35",
                "/opt/homebrew/share/fonts/urw-base35"};
            for (const char *c : cands) {
                std::string probe = std::string(c) + "/NimbusSans-Regular.t1";
                if (FILE *fp = fopen(probe.c_str(), "rb")) { fclose(fp); return std::string(c); }
            }
            return std::string(cands[0]);
        }();
        // Process-wide: every page of a document (and every document) uses the same few files.
        static std::mutex smu;
        static std::unordered_map<std::string, std::shared_ptr<Type1Font>> loaded;
        static std::unordered_map<std::string, std::unordered_map<std::string, double>> afms;
        std::lock_guard<std::mutex> lk(smu);
        if (afm) {
            auto a = afms.find(stem);
            if (a == afms.end()) a = afms.emplace(stem, load_afm(dir + "/" + stem + ".afm")).first;
            *afm = a->second;
        }
        auto it = loaded.find(stem);
        if (it != loaded.end()) return it->second;
        std::shared_ptr<Type1Font> f;
        if (FILE *fp = fopen((dir + "/" + stem + ".t1").c_str(), "rb")) {
            std::vector<u8> buf;
            u8 tmp[65536];
            size_t k;
            while ((k = fread(tmp, 1, sizeof tmp, fp)) > 0) buf.insert(buf.end(), tmp, tmp + k);
            fclose(fp);
            auto r = Type1Font::load(Bytes{buf.data(), buf.size()});
            if (r) f = std::shared_ptr<Type1Font>(std::move(*r));
        }
        loaded[stem] = f;
        return f;
    }

    // A TrueType font installed on the system under the name of one that is not embedded (Impact, Arial Narrow,
    // Times New Roman...), as PDFium, Poppler and PDFKit find it: the name without subset prefix and without its
    // PostScript tails (MT, PS), family and style (",Bold", "-BoldItalic"), matched against the file names of
    // the usual font folders with spaces and case ignored. Only single-font .ttf files. Null when there is none.
    // PARROCHA_NOSYSFONTS=1: never (the standard clones and /Flags as before).
    static std::shared_ptr<TrueTypeFont> system_font(const std::string &basefont, bool alias_ok) {
        static const bool off = getenv("PARROCHA_NOSYSFONTS") != nullptr;
        if (off || basefont.empty()) return nullptr;
        auto key = [](std::string_view v) {
            std::string k;
            for (char c : v)
                if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) k += c;
                else if (c >= 'A' && c <= 'Z') k += char(c - 'A' + 'a');
            return k;
        };
        static const std::unordered_map<std::string, std::string> index = [&] {
            std::unordered_map<std::string, std::string> m;
            std::vector<std::string> dirs = {"/System/Library/Fonts/Supplemental", "/System/Library/Fonts", "/Library/Fonts",
                                             "/usr/share/fonts/truetype", "/usr/share/fonts/TTF", "/usr/local/share/fonts"};
            if (const char *h = getenv("HOME"); h && *h) dirs.push_back(std::string(h) + "/Library/Fonts");
            for (const std::string &d : dirs) {
                std::error_code ec;
                for (auto it = std::filesystem::recursive_directory_iterator(d, ec); !ec && it != std::filesystem::recursive_directory_iterator();
                     it.increment(ec)) {
                    if (it.depth() > 2) { it.disable_recursion_pending(); continue; }
                    const auto &pth = it->path();
                    std::string ext = pth.extension().string();
                    if (ext != ".ttf" && ext != ".TTF") continue;
                    m.emplace(key(pth.stem().string()), pth.string());
                }
            }
            return m;
        }();
        std::string n = basefont;
        if (n.size() > 7 && n[6] == '+') n = n.substr(7);
        size_t cut = n.find_first_of(",-");
        std::string fam = n.substr(0, cut), sty = cut == std::string::npos ? std::string() : n.substr(cut + 1);
        auto drop_tail = [](std::string &v) {
            for (const char *t : {"PSMT", "MT", "PS"})
                if (v.size() > strlen(t) && v.compare(v.size() - strlen(t), std::string::npos, t) == 0) { v.resize(v.size() - strlen(t)); break; }
        };
        drop_tail(fam), drop_tail(sty);
        if (!alias_ok && !standard14_file(basefont).empty()) return nullptr;
        std::string kf = key(fam), ks = key(sty);
        if (ks == "regular" || ks == "roman" || ks == "normal" || ks == "book") ks.clear();
        if (ks == "oblique") ks = "italic";
        if (ks == "boldoblique") ks = "bolditalic";
        auto it = index.find(kf + ks);
        if (it == index.end() && ks.empty()) it = index.find(kf + "regular");
        if (it == index.end()) return nullptr;
        static std::mutex mu;
        static std::unordered_map<std::string, std::shared_ptr<std::vector<u8>>> files;
        std::shared_ptr<std::vector<u8>> buf;
        {
            std::lock_guard<std::mutex> lk(mu);
            auto &slot = files[it->second];
            if (!slot) {
                slot = std::make_shared<std::vector<u8>>();
                if (FILE *fp = fopen(it->second.c_str(), "rb")) {
                    u8 tmp[65536];
                    size_t k;
                    while ((k = fread(tmp, 1, sizeof tmp, fp)) > 0) slot->insert(slot->end(), tmp, tmp + k);
                    fclose(fp);
                }
            }
            buf = slot;
        }
        if (buf->empty()) return nullptr;
        // Each document gets its own object (the glyph cache is not shared between threads); the bytes are read once.
        auto r = TrueTypeFont::load(Bytes{buf->data(), buf->size()});
        if (!r || !(*r)->has_unicode_cmap()) return nullptr;
        return std::shared_ptr<TrueTypeFont>(std::move(*r));
    }

    // Glyph name → Unicode for simple TrueType fonts (single characters, uniXXXX, uXXXX, the WinAnsi names).
    static u32 glyph_unicode(const std::string &n) {
        if (n.size() == 1) return u8(n[0]);
        auto hex = [](std::string_view h) -> u32 {
            if (h.empty() || h.size() > 6) return 0;
            u32 v = 0;
            for (char ch : h) {
                int d = ch >= '0' && ch <= '9' ? ch - '0' : ch >= 'A' && ch <= 'F' ? ch - 'A' + 10 : ch >= 'a' && ch <= 'f' ? ch - 'a' + 10 : -1;
                if (d < 0) return 0;
                v = v * 16 + u32(d);
            }
            return v;
        };
        if (n.size() == 7 && n.compare(0, 3, "uni") == 0) return hex(std::string_view(n).substr(3));
        if (n.size() >= 5 && n.size() <= 7 && n[0] == 'u') return hex(std::string_view(n).substr(1));
        static const std::unordered_map<std::string, u32> table = [] {
            std::unordered_map<std::string, u32> t;
            for (int c = 32; c < 256; c++) {
                if (c >= 127 && c < 160) continue;
                if (const char *nm = win_ansi_name(c)) t.emplace(nm, u32(c));
            }
            // Every other glyph name of the URW fonts, with the code point their own TrueType versions give it.
            static const std::pair<const char *, u32> ext[] = {
#include "glyph_names.inc"
            };
            for (const auto &[nm, u] : ext) t.emplace(nm, u);
            return t;
        }();
        auto it = table.find(n);
        return it == table.end() ? 0 : it->second;
    }

    // Type0 (composite) font: one descendant CIDFont with an embedded TrueType or CFF program. Codes are two
    // bytes (Identity-H/V and other 2-byte CMaps read as CID = code).
    // An embedded CMap stream: codespace ranges, cidrange / cidchar mappings, WMode, and a usecmap of the
    // Identity CMaps (others are not available: their codes map to CID 0 unless mapped here).
    void parse_cmap(Bytes text, FontEntry &fe, int depth) {
        Lexer lx(text);
        enum { Other, Space, Range, Char } sect = Other;
        std::vector<Token> args;
        fe.cmap_identity = false;
        auto code_of = [](const Token &t, int *n, u32 *v) {
            if (t.t != Tok::HexString && t.t != Tok::String) return false;
            std::string b = t.t == Tok::HexString ? decode_hex_string(t.text) : decode_literal_string(t.text);
            if (b.empty() || b.size() > 4) return false;
            *n = int(b.size());
            *v = 0;
            for (unsigned char c : b) *v = *v << 8 | c;
            return true;
        };
        for (int guard = 0; guard < (1 << 22); guard++) {
            Token t = lx.next();
            if (t.t == Tok::End || t.t == Tok::Bad) break;
            if (t.t != Tok::Keyword) { args.push_back(t); if (args.size() > 8) args.erase(args.begin()); continue; }
            const std::string_view k = t.text.sv();
            if (k == "begincodespacerange") sect = Space;
            else if (k == "begincidrange") sect = Range;
            else if (k == "begincidchar") sect = Char;
            else if (k == "endcodespacerange" || k == "endcidrange" || k == "endcidchar") sect = Other;
            else if (k == "usecmap" && !args.empty() && args.back().t == Tok::Name) {
                const std::string nm = decode_name(args.back().text);
                if (nm == "Identity-H" || nm == "Identity-V") {
                    fe.cmap_identity = true;
                    if (fe.codespace.empty()) fe.codespace.push_back({2, {0, 0}, {255, 255}});
                    if (nm == "Identity-V") fe.vertical = true;
                }
            } else if (k == "def" && args.size() >= 2 && args[args.size() - 2].t == Tok::Name &&
                       decode_name(args[args.size() - 2].text) == "WMode" && args.back().t == Tok::Int) {
                fe.vertical = args.back().i == 1;
            }
            args.clear();
            (void)depth;
            continue;
        }
        (void)sect;
        // Second pass for the sections' operands (the loop above keeps only the last few tokens).
        Lexer lx2(text);
        sect = Other;
        std::vector<Token> ops;
        for (int guard = 0; guard < (1 << 22); guard++) {
            Token t = lx2.next();
            if (t.t == Tok::End || t.t == Tok::Bad) break;
            if (t.t == Tok::Keyword) {
                const std::string_view k = t.text.sv();
                if (k == "begincodespacerange") { sect = Space; ops.clear(); continue; }
                if (k == "begincidrange") { sect = Range; ops.clear(); continue; }
                if (k == "begincidchar") { sect = Char; ops.clear(); continue; }
                if (k == "endcodespacerange" || k == "endcidrange" || k == "endcidchar") { sect = Other; ops.clear(); continue; }
                ops.clear();
                continue;
            }
            if (sect == Other) continue;
            ops.push_back(t);
            const size_t want = sect == Range ? 3 : 2;
            if (ops.size() < want) continue;
            int n0, n1;
            u32 a, b;
            if (sect == Space && code_of(ops[0], &n0, &a) && code_of(ops[1], &n1, &b) && n0 == n1 && fe.codespace.size() < 4096) {
                FontEntry::CodeSpace c{n0, {}, {}};
                for (int i = 0; i < n0; i++) { c.lo[i] = u8(a >> (8 * (n0 - 1 - i))); c.hi[i] = u8(b >> (8 * (n0 - 1 - i))); }
                fe.codespace.push_back(c);
            } else if (sect == Range && code_of(ops[0], &n0, &a) && code_of(ops[1], &n1, &b) && ops[2].t == Tok::Int && ops[2].i >= 0 && fe.cidmap.size() < (1u << 20)) {
                fe.cidmap.push_back({n0, a, b, u32(ops[2].i)});
            } else if (sect == Char && code_of(ops[0], &n0, &a) && ops[1].t == Tok::Int && ops[1].i >= 0 && fe.cidmap.size() < (1u << 20)) {
                fe.cidmap.push_back({n0, a, a, u32(ops[1].i)});
            }
            ops.clear();
        }
    }

    // A /ToUnicode CMap's bfchar and bfrange mappings: code → the first Unicode character of its string.
    static std::vector<std::pair<u32, u32>> parse_tounicode(Bytes b) {
        std::vector<std::pair<u32, u32>> out;
        struct Tk { int kind; u32 v; size_t n; std::string s; };  // 0 hex string (v: value, n: bytes), 1 '[', 2 ']', 3 word
        std::vector<Tk> toks;
        for (size_t i = 0; i < b.n && toks.size() < (size_t(1) << 20);) {
            const u8 c = b.p[i];
            if (c == '<' && i + 1 < b.n && b.p[i + 1] != '<') {
                std::string hex;
                for (i++; i < b.n && b.p[i] != '>'; i++)
                    if (std::isxdigit(b.p[i])) hex.push_back(char(b.p[i]));
                i++;
                Tk t{0, 0, (hex.size() + 1) / 2, hex};
                toks.push_back(t);
            } else if (c == '[' || c == ']') {
                toks.push_back({c == '[' ? 1 : 2, 0, 0, {}});
                i++;
            } else if (std::isalnum(c) || c == '.') {
                size_t j = i;
                while (j < b.n && (std::isalnum(b.p[j]) || b.p[j] == '.')) j++;
                toks.push_back({3, 0, 0, std::string(reinterpret_cast<const char *>(b.p + i), j - i)});
                i = j;
            } else if (c == '%') {
                while (i < b.n && b.p[i] != '\n' && b.p[i] != '\r') i++;
            } else {
                i++;
            }
        }
        auto num = [](const std::string &h) { u32 v = 0; for (size_t k = 0; k < h.size() && k < 8; k++) v = v << 4 | u32(std::isdigit(h[k]) ? h[k] - '0' : (std::tolower(h[k]) - 'a' + 10)); return v; };
        auto first_char = [](const std::string &h) -> u32 {  // UTF-16BE: the first character (a surrogate pair too)
            auto unit = [&](size_t at) -> u32 {
                u32 v = 0;
                for (size_t k = at; k < at + 4 && k < h.size(); k++) v = v << 4 | u32(std::isdigit(h[k]) ? h[k] - '0' : (std::tolower(h[k]) - 'a' + 10));
                return v;
            };
            if (h.size() < 4) return h.empty() ? 0 : unit(0);
            const u32 a = unit(0);
            if (a >= 0xD800 && a < 0xDC00 && h.size() >= 8) return 0x10000 + ((a - 0xD800) << 10) + (unit(4) - 0xDC00);
            return a;
        };
        for (size_t i = 0; i < toks.size(); i++) {
            if (toks[i].kind != 3) continue;
            if (toks[i].s == "beginbfchar") {
                for (i++; i + 1 < toks.size() && toks[i].kind == 0 && toks[i + 1].kind == 0; i += 2)
                    out.push_back({num(toks[i].s), first_char(toks[i + 1].s)});
            } else if (toks[i].s == "beginbfrange") {
                for (i++; i + 2 < toks.size() && toks[i].kind == 0 && toks[i + 1].kind == 0;) {
                    const u32 lo = num(toks[i].s), hi = num(toks[i + 1].s);
                    if (hi < lo || hi - lo > 65535) break;
                    if (toks[i + 2].kind == 0) {
                        const u32 d = first_char(toks[i + 2].s);
                        for (u32 c = lo; c <= hi; c++) out.push_back({c, d + (c - lo)});
                        i += 3;
                    } else if (toks[i + 2].kind == 1) {
                        size_t j = i + 3;
                        for (u32 c = lo; j < toks.size() && toks[j].kind == 0; j++, c++) out.push_back({c, first_char(toks[j].s)});
                        i = j + 1;
                    } else break;
                }
            }
        }
        return out;
    }

    Result<bool> load_type0(const Obj &fd, FontEntry &fe) {
        fe.cid = true;
        TRY(enc, doc_.get(fd, st_.intern("Encoding")));
        if (enc.is(Kind::Name)) {
            const std::string_view nm = st_.name_str(enc.a);
            fe.vertical = nm.size() >= 2 && nm.substr(nm.size() - 2) == "-V";
        } else if (enc.is(Kind::Stream)) {
            if (auto data = doc_.stream_data(enc)) parse_cmap(Bytes{data->data(), data->size()}, fe, 0);
            if (auto wm = doc_.get(enc, st_.intern("WMode")); wm && wm->is(Kind::Int)) fe.vertical = wm->i == 1;
            if (fe.codespace.empty()) fe.cmap_identity = true;  // nothing usable: as Identity
        }
        TRY(dfa, doc_.get(fd, st_.intern("DescendantFonts")));
        if (!dfa.is(Kind::Array) || dfa.a < 1) return true;
        TRY(cf, doc_.resolve(st_.array(dfa)[0]));
        if (!cf.is(Kind::Dict)) return true;
        TRY(dwo, doc_.get(cf, st_.intern("DW")));
        if (dwo.is_num()) fe.dw = dwo.num() / 1000.0;
        TRY(wo, doc_.get(cf, st_.intern("W")));
        if (wo.is(Kind::Array)) {
            const std::vector<Obj> w = arr(wo);
            for (size_t i = 0; i + 1 < w.size();) {
                TRY(a0, doc_.resolve(w[i]));
                TRY(a1, doc_.resolve(w[i + 1]));
                if (!a0.is_num()) break;
                u32 first = u32(std::max(0.0, a0.num()));
                if (a1.is(Kind::Array)) {
                    const std::vector<Obj> ws = arr(a1);
                    for (size_t k = 0; k < ws.size() && k < 65536; k++) {
                        TRY(wv, doc_.resolve(ws[k]));
                        if (wv.is_num()) fe.cidw[first + u32(k)] = wv.num() / 1000.0;
                    }
                    i += 2;
                } else if (i + 2 < w.size()) {
                    TRY(a2, doc_.resolve(w[i + 2]));
                    if (!a1.is_num() || !a2.is_num()) break;
                    u32 last = u32(std::max(0.0, a1.num()));
                    for (u32 c = first; c <= last && c - first < 65536; c++) fe.cidw[c] = a2.num() / 1000.0;
                    i += 3;
                } else break;
            }
        }
        if (fe.vertical) {
            TRY(dw2o, doc_.get(cf, st_.intern("DW2")));
            if (dw2o.is(Kind::Array) && dw2o.a == 2) {
                auto a = arr(dw2o);
                fe.dw2[0] = a[0].num() / 1000.0;
                fe.dw2[1] = a[1].num() / 1000.0;
            }
            TRY(w2o, doc_.get(cf, st_.intern("W2")));
            if (w2o.is(Kind::Array)) {
                const std::vector<Obj> w = arr(w2o);
                for (size_t i = 0; i + 1 < w.size();) {
                    TRY(a0, doc_.resolve(w[i]));
                    TRY(a1, doc_.resolve(w[i + 1]));
                    if (!a0.is_num()) break;
                    const u32 first = u32(std::max(0.0, a0.num()));
                    if (a1.is(Kind::Array)) {
                        const std::vector<Obj> ws = arr(a1);
                        for (size_t k = 0; k + 2 < ws.size() + 0 && k / 3 < 65536; k += 3)
                            fe.w2[first + u32(k / 3)] = {ws[k].num() / 1000.0, ws[k + 1].num() / 1000.0, ws[k + 2].num() / 1000.0};
                        i += 2;
                    } else if (i + 4 < w.size()) {
                        const u32 last = u32(std::max(0.0, a1.num()));
                        const std::array<double, 3> v{w[i + 2].num() / 1000.0, w[i + 3].num() / 1000.0, w[i + 4].num() / 1000.0};
                        for (u32 c = first; c <= last && c - first < 65536; c++) fe.w2[c] = v;
                        i += 5;
                    } else break;
                }
            }
        }
        TRY(c2g, doc_.get(cf, st_.intern("CIDToGIDMap")));
        if (c2g.is(Kind::Stream))
            if (auto data = doc_.stream_data(c2g)) {
                fe.cid2gid.resize(data->size() / 2);
                for (size_t i = 0; i < fe.cid2gid.size(); i++) fe.cid2gid[i] = u16((*data)[2 * i] << 8 | (*data)[2 * i + 1]);
            }
        TRY(desc, doc_.get(cf, st_.intern("FontDescriptor")));
        if (!desc.is(Kind::Dict)) return true;
        TRY(ff2, doc_.get(desc, st_.intern("FontFile2")));
        if (ff2.is(Kind::Stream))
            if (auto data = doc_.stream_data(ff2)) {
                auto r = TrueTypeFont::load(Bytes{data->data(), data->size()});
                if (r) fe.tt = std::shared_ptr<TrueTypeFont>(std::move(*r));
            }
        // An OpenType CFF filed as /FontFile2: its CFF outlines, each CID taken as Unicode through the font's
        // cmap, as the readers draw it (PARROCHA_NOOTTO2=1: substituted).
        static const bool no_otto2 = getenv("PARROCHA_NOOTTO2") != nullptr;
        if (!fe.tt && !no_otto2 && ff2.is(Kind::Stream))
            if (auto data = doc_.stream_data(ff2); data && data->size() > 12 && std::memcmp(data->data(), "OTTO", 4) == 0) {
                const Bytes b{data->data(), data->size()};
                auto c = CffFont::load(b);
                auto t = TrueTypeFont::load(b, true);
                if (c && !(*c)->cid_keyed()) {
                    fe.cff = std::shared_ptr<CffFont>(std::move(*c));
                    if (c2g.is(Kind::Null) && t && (*t)->has_unicode_cmap()) {
                        fe.cid2gid.assign(65536, 0);
                        for (u32 u = 0; u < 65536; u++) fe.cid2gid[u] = u16(std::min<u32>((*t)->unicode_cmap(u), 65535));
                    }
                }
            }
        TRY(ff3, doc_.get(desc, st_.intern("FontFile3")));
        if (!fe.tt && !fe.cff && ff3.is(Kind::Stream))
            if (auto data = doc_.stream_data(ff3)) {
                auto r = CffFont::load(Bytes{data->data(), data->size()});
                if (r) fe.cff = std::shared_ptr<CffFont>(std::move(*r));
            }
        // A Type 1 program under a CIDFontType0 (/FontFile): glyphs by index in CharStrings order, as FreeType
        // numbers them (PARROCHA_NOCIDTYPE1=1: not drawn).
        static const bool no_cidt1 = getenv("PARROCHA_NOCIDTYPE1") != nullptr;
        TRY(ff1, doc_.get(desc, st_.intern("FontFile")));
        if (!fe.tt && !fe.cff && !no_cidt1 && ff1.is(Kind::Stream))
            if (auto data = doc_.stream_data(ff1)) {
                auto r = Type1Font::load(Bytes{data->data(), data->size()});
                if (r) { fe.t1 = std::shared_ptr<Type1Font>(std::move(*r)); fe.t1_by_index = true; }
                else if (auto c = CffFont::load(Bytes{data->data(), data->size()})) fe.cff = std::shared_ptr<CffFont>(std::move(*c));
            }
        return true;
    }

    // Whether an installed font also replaces the clone of a name the standard 14 alias (Arial, Times New Roman,
    // Courier New...). PARROCHA_NOSYSALIAS=1: those keep their clone.
    static bool sysfont_alias() {
        static const bool no = getenv("PARROCHA_NOSYSALIAS") != nullptr;
        return !no;
    }

    // A standard font in place of one that is not there: the family from the descriptor's /Flags (FixedPitch 1,
    // Serif 2, else sans), the style from the name, the way MuPDF substitutes. `desc` may be null.
    Result<std::string> flags_stem(const Obj &desc, const std::string &basefont) {
        i64 flags = 0;
        if (desc.is(Kind::Dict)) {
            TRY(fl, doc_.get(desc, st_.intern("Flags")));
            if (fl.is_num()) flags = i64(fl.num());
        }
        const bool bold = basefont.find("Bold") != std::string::npos || basefont.find("Black") != std::string::npos;
        const bool ital = basefont.find("Italic") != std::string::npos || basefont.find("Oblique") != std::string::npos;
        const std::string fam = flags & 1 ? "Courier" : flags & 2 ? "Times" : "Helvetica";
        return standard14_file(fam + (bold ? "Bold" : "") + (ital ? "Italic" : ""));
    }

    Result<FontEntry *> load_font(const Obj &fd) {
        u64 key = fd.u;
        if (auto it = fonts_.find(key); it != fonts_.end()) return it->second.get();
        auto fe = std::make_unique<FontEntry>();
        for (double &w : fe->widths) w = -1;
        auto name_of = [&](const Obj &o) { return o.is(Kind::Name) ? std::string(st_.name_str(o.a)) : std::string(); };
        TRY(sub, doc_.get(fd, st_.intern("Subtype")));
        TRY(base, doc_.get(fd, st_.intern("BaseFont")));
        std::string subtype = name_of(sub), basefont = name_of(base);
        std::unordered_map<std::string, double> afm;
        bool embedded = false, tt_symbolic = false;
        // A font that is not there and not standard 14: a standard one by its flags (PARROCHA_NOFONTSUBST=1: none).
        static const bool no_subst_any = getenv("PARROCHA_NOFONTSUBST") != nullptr;
        TRY(desc_any, doc_.get(fd, st_.intern("FontDescriptor")));
        if (subtype == "Type1" || subtype == "MMType1") {
            TRY(desc, doc_.get(fd, st_.intern("FontDescriptor")));
            if (desc.is(Kind::Dict)) {
                TRY(ff, doc_.get(desc, st_.intern("FontFile")));
                if (ff.is(Kind::Stream)) {
                    embedded = true;
                    if (auto data = doc_.stream_data(ff)) {
                        auto r = Type1Font::load(Bytes{data->data(), data->size()});
                        if (r) fe->t1 = std::shared_ptr<Type1Font>(std::move(*r));
                        // A CFF program filed as /FontFile (PARROCHA_NOCIDTYPE1=1 also turns this off).
                        else if (static const bool no_t1c = getenv("PARROCHA_NOCIDTYPE1") != nullptr; !no_t1c)
                            if (auto c = CffFont::load(Bytes{data->data(), data->size()})) fe->cff = std::shared_ptr<CffFont>(std::move(*c));
                    }
                }
                TRY(ff3, doc_.get(desc, st_.intern("FontFile3")));
                if (!fe->t1 && ff3.is(Kind::Stream)) {
                    embedded = true;
                    if (auto data = doc_.stream_data(ff3)) {
                        auto r = CffFont::load(Bytes{data->data(), data->size()});
                        if (r) fe->cff = std::shared_ptr<CffFont>(std::move(*r));
                    }
                }
            }
            if (!embedded) {
                std::string stem = standard14_file(basefont);
                if (stem.empty() && !no_subst_any) { TRY(fs, flags_stem(desc_any, basefont)); stem = fs; fe->stretch = true; }
                if (!stem.empty()) fe->t1 = standard_font(stem, &afm);
            }
        } else if (subtype == "Type3") {
            fe->t3 = true;
            TRY(fmo, doc_.get(fd, st_.intern("FontMatrix")));
            if (fmo.is(Kind::Array) && fmo.a == 6)
                for (int i = 0; i < 6; i++) { TRY(x, doc_.resolve(st_.array(fmo)[size_t(i)])); fe->t3m[i] = x.num(); }
            TRY(cp, doc_.get(fd, st_.intern("CharProcs")));
            fe->t3procs = cp;
            TRY(r3, doc_.get(fd, st_.intern("Resources")));
            fe->t3res = r3;
        } else if (subtype == "Type0") {
            TRYV(load_type0(fd, *fe));
            // No program (not embedded, or one that does not load) under a standard name: the URW clone, each
            // code through /ToUnicode to the clone's glyph of that character (MuPDF substitutes the same way).
            // PARROCHA_NOFONTSUBST=1: draw nothing, as before.
            static const bool no_subst0 = getenv("PARROCHA_NOFONTSUBST") != nullptr;
            // An installed font of that name first, each CID through /ToUnicode to its glyph of that character.
            if (!fe->tt && !fe->cff && !fe->t1 && fe->cmap_identity && fe->cidmap.empty())
                if (auto sf = system_font(basefont, sysfont_alias())) {
                    TRY(tu, doc_.get(fd, st_.intern("ToUnicode")));
                    if (tu.is(Kind::Stream))
                        if (auto data = doc_.stream_data(tu)) {
                            std::vector<u16> map(65536, 0);
                            bool any = false;
                            for (const auto &[code, uni] : parse_tounicode(Bytes{data->data(), data->size()}))
                                if (code < 65536)
                                    if (u32 g = sf->unicode_cmap(uni); g && g < 65536) map[code] = u16(g), any = true;
                            if (any) fe->tt = sf, fe->cid2gid = std::move(map);
                        }
                }
            if (!fe->tt && !fe->cff && !fe->t1 && !no_subst0 && fe->cmap_identity && fe->cidmap.empty()) {
                // The family from the descendant's /Flags, as for a simple font below.
                std::string stem;
                {
                    Obj desc;
                    TRY(dfa, doc_.get(fd, st_.intern("DescendantFonts")));
                    if (dfa.is(Kind::Array) && dfa.a >= 1) {
                        TRY(cf, doc_.resolve(st_.array(dfa)[0]));
                        if (cf.is(Kind::Dict)) { TRY(d, doc_.get(cf, st_.intern("FontDescriptor"))); desc = d; }
                    }
                    // A standard name (Times New Roman, Arial...) gives its own clone, as for a simple TrueType font;
                    // PARROCHA_NOCIDNAMESUBST=1: always by /Flags, as before.
                    static const bool no_cidname = getenv("PARROCHA_NOCIDNAMESUBST") != nullptr;
                    if (!no_cidname) stem = standard14_file(basefont);
                    if (stem.empty()) { TRY(fs, flags_stem(desc, basefont)); stem = fs; }
                }
                TRY(tu, doc_.get(fd, st_.intern("ToUnicode")));
                if (!stem.empty() && tu.is(Kind::Stream))
                    if (auto t1 = standard_font(stem, nullptr))
                        if (auto data = doc_.stream_data(tu)) {
                            std::unordered_map<u32, std::string> by_uni;
                            for (const std::string &n : t1->glyph_names())
                                if (u32 u = glyph_unicode(n)) by_uni.emplace(u, n);
                            for (const auto &[code, uni] : parse_tounicode(Bytes{data->data(), data->size()}))
                                if (auto it = by_uni.find(uni); it != by_uni.end()) fe->cid_names[code] = it->second;
                            if (!fe->cid_names.empty()) fe->t1 = t1, fe->stretch = true;
                        }
            }
            FontEntry *r0 = fe.get();
            fonts_[key] = std::move(fe);
            return r0;
        } else if (subtype == "TrueType") {
            // Non-embedded TrueType with a standard name (Arial, Times New Roman...) maps to the URW clones.
            TRY(desc, doc_.get(fd, st_.intern("FontDescriptor")));
            bool has_file = false;
            if (desc.is(Kind::Dict)) {
                TRY(ff2, doc_.get(desc, st_.intern("FontFile2")));
                has_file = !ff2.is(Kind::Null);
                if (ff2.is(Kind::Stream))
                    if (auto data = doc_.stream_data(ff2)) {
                        auto r = TrueTypeFont::load(Bytes{data->data(), data->size()});
                        if (r) { fe->tt = std::shared_ptr<TrueTypeFont>(std::move(*r)); embedded = true; }
                    }
                TRY(ff3, doc_.get(desc, st_.intern("FontFile3")));  // OpenType/CFF under a TrueType dict
                if (!fe->tt && ff3.is(Kind::Stream))
                    if (auto data = doc_.stream_data(ff3)) {
                        auto r = CffFont::load(Bytes{data->data(), data->size()});
                        if (r) { fe->cff = std::shared_ptr<CffFont>(std::move(*r)); embedded = true; has_file = true; }
                    }
                TRY(fl, doc_.get(desc, st_.intern("Flags")));
                if (fl.is_num()) tt_symbolic = (i64(fl.num()) & 4) != 0;
            }
            // An embedded program that does not load, or whose cmap is unusable: the standard font of its name,
            // as MuPDF does (PARROCHA_NOFONTSUBST=1: draw nothing, as before).
            static const bool no_subst = getenv("PARROCHA_NOFONTSUBST") != nullptr;
            if (has_file && !no_subst && fe->tt && fe->tt->cmap_broken()) fe->tt.reset(), embedded = false;
            if (has_file && !no_subst && !fe->tt && !fe->cff) has_file = false;
            if (!has_file && (fe->tt = system_font(basefont, sysfont_alias()))) has_file = true;
            if (!has_file) {
                std::string stem = standard14_file(basefont);
                if (stem.empty() && !no_subst_any) { TRY(fs, flags_stem(desc_any, basefont)); stem = fs; fe->stretch = true; }
                if (!stem.empty()) fe->t1 = standard_font(stem, &afm);
            }
        }
        // Encoding: base table, then /Differences.
        bool symbolic = basefont.find("Symbol") != std::string::npos || basefont.find("Dingbats") != std::string::npos;
        TRY(enc, doc_.get(fd, st_.intern("Encoding")));
        Obj base_enc = enc, diffs;
        if (enc.is(Kind::Dict)) {
            TRY(be, doc_.get(enc, st_.intern("BaseEncoding")));
            base_enc = be;
            TRY(d, doc_.get(enc, st_.intern("Differences")));
            diffs = d;
        }
        std::string ben = name_of(base_enc);
        for (int c = 0; c < 256; c++) {
            const char *n = nullptr;
            if (ben == "WinAnsiEncoding") n = win_ansi_name(c);
            else if (ben == "StandardEncoding") n = standard_name(c);
            // MacRomanEncoding (PARROCHA_NOMACROMAN=1: StandardEncoding names, as before).
            else if (ben == "MacRomanEncoding") n = no_macroman_ ? standard_name(c) : mac_roman_name(c);
            if (n) fe->names[c] = n;
            else if (fe->t1 && (embedded || symbolic || ben.empty())) fe->names[c] = fe->t1->builtin_name(c);
            else if (fe->cff && (embedded || symbolic || ben.empty())) fe->names[c] = fe->cff->builtin_name(c);
        }
        if (diffs.is(Kind::Array)) {
            int code = 0;
            for (const Obj &o : st_.array(diffs)) {
                if (o.is_num()) code = int(o.num());
                else if (o.is(Kind::Name) && code >= 0 && code < 256) fe->names[code++] = std::string(st_.name_str(o.a));
            }
        }
        if (fe->tt) {
            TrueTypeFont &T = *fe->tt;
            // The Unicode subtable is (3,1), else (3,10) or one of platform 0 (PARROCHA_NOUNICMAP0=1: (3,1) only).
            static const bool only31 = getenv("PARROCHA_NOUNICMAP0") != nullptr;
            bool u31 = only31 ? T.has_cmap(3, 1) : T.has_unicode_cmap(), u30 = T.has_cmap(3, 0), m10 = T.has_cmap(1, 0);
            auto uni = [&](u32 code) { return only31 ? T.cmap(3, 1, code) : T.unicode_cmap(code); };
            for (int c = 0; c < 256; c++) {
                u32 g = 0;
                if (!tt_symbolic && u31) {
                    u32 uc = fe->names[c].empty() ? (ben.empty() ? u32(c) : 0) : glyph_unicode(fe->names[c]);
                    if (uc) g = uni(uc);
                }
                // A name g<digits> (or glyph<digits>) the font does not know is that glyph index: how converters name
                // glyphs of fonts without a 'post' table (pdf.js, PDFium and PDFKit read it so). PARROCHA_NOGNAMES=1:
                // the code goes on to the cmaps by code.
                static const bool no_gnames = getenv("PARROCHA_NOGNAMES") != nullptr;
                if (!g && !no_gnames && !tt_symbolic) {
                    const std::string &n = fe->names[c];
                    const size_t k = n.compare(0, 5, "glyph") == 0 ? 5 : n.size() > 1 && n[0] == 'g' ? 1 : 0;
                    if (k && n.size() > k && n.size() - k <= 6 &&
                        std::all_of(n.begin() + std::ptrdiff_t(k), n.end(), [](char ch) { return ch >= '0' && ch <= '9'; }) &&
                        !T.gid_by_name(n)) {
                        const u32 v = u32(std::stoul(n.substr(k)));
                        if (v > 0 && v < T.num_glyphs()) g = v;
                    }
                }
                if (!g && u30)
                    for (u32 base : {0u, 0xF000u, 0xF100u, 0xF200u})
                        if ((g = T.cmap(3, 0, base + u32(c)))) break;
                if (!g && m10) g = T.cmap(1, 0, u32(c));
                if (!g && u31 && tt_symbolic) g = uni(u32(c));
                // By glyph name through the 'post' table (ISO 32000-1 9.6.6.4, for fonts without a usable cmap).
                // PARROCHA_NOPOSTNAMES=1: off.
                static const bool no_post = getenv("PARROCHA_NOPOSTNAMES") != nullptr;
                if (!g && !no_post && !fe->names[c].empty() && fe->names[c] != "#") g = T.gid_by_name(fe->names[c]);
                if (!g && !u31 && !u30 && !m10 && u32(c) < T.num_glyphs()) g = u32(c);
                // A (3,0) subtable that maps the code to glyph 0 on purpose: a subset font whose glyph 0 is a
                // real character (MuPDF and PDFium draw it). PARROCHA_NOGID0=1: glyph 0 never drawn.
                static const bool no_gid0 = getenv("PARROCHA_NOGID0") != nullptr;
                if (!g && u30 && !no_gid0)
                    for (u32 base : {0u, 0xF000u, 0xF100u, 0xF200u})
                        if (T.cmap_maps_to_zero(3, 0, base + u32(c))) { fe->gid0[c] = true; break; }
                fe->gid[c] = g;
                if ((g || fe->gid0[c]) && fe->names[c].empty()) fe->names[c] = "#";  // drawable code without a glyph name
            }
        }
        TRY(fc, doc_.get(fd, st_.intern("FirstChar")));
        TRY(wa, doc_.get(fd, st_.intern("Widths")));
        if (wa.is(Kind::Array)) {
            int first = fc.is_num() ? int(fc.num()) : 0;
            const std::vector<Obj> ws = arr(wa);
            for (size_t i = 0; i < ws.size(); i++) {
                int c = first + int(i);
                if (c < 0 || c > 255) continue;
                auto w = doc_.resolve(ws[i]);
                if (w && w->is_num()) fe->widths[c] = fe->t3 ? w->num() * fe->t3m[0] : w->num() / 1000.0;
            }
            // Codes outside FirstChar..LastChar: the descriptor's /MissingWidth when it gives one (§9.6.2.1).
            // PARROCHA_NOMISSINGWIDTH=1: their width from the font program, as before.
            static const bool no_mw = getenv("PARROCHA_NOMISSINGWIDTH") != nullptr;
            if (!fe->t3 && !no_mw && desc_any.is(Kind::Dict)) {
                TRY(mw, doc_.get(desc_any, st_.intern("MissingWidth")));
                if (mw.is_num())
                    for (int c = 0; c < 256; c++)
                        if (c < first || c >= first + int(ws.size())) fe->widths[c] = mw.num() / 1000.0;
            }
        }
        for (int c = 0; c < 256; c++) {
            static const bool no_ttadv = getenv("PARROCHA_NOTTADVANCE") != nullptr;
            if (fe->widths[c] >= 0) continue;
            fe->widths[c] = 0;
            if (fe->names[c].empty()) continue;
            if (auto it = afm.find(fe->names[c]); it != afm.end()) fe->widths[c] = it->second / 1000.0;
            else if (fe->t1) {
                // TODO: the glyph_for fallback only runs for Type 1 fonts whose glyph is missing (as first written,
                // by a dangling else); fonts without a Type 1 program probably want it too: test before changing.
                if (const GlyphPath *gp = fe->t1->glyph(fe->names[c])) fe->widths[c] = gp->width * fe->t1->matrix[0];
                else if (const GlyphPath *gp = fe->glyph_for((unsigned char)c)) fe->widths[c] = gp->width * fe->fm()[0];
            } else if (fe->tt && fe->gid[c] && !no_ttadv) {
                // A TrueType program and no /Widths for the code: its own advance (hmtx), as the other readers do.
                // PARROCHA_NOTTADVANCE=1: zero, as before.
                fe->widths[c] = fe->tt->advance(fe->gid[c]) * fe->tt->matrix[0];
            }
        }
        FontEntry *r = fe.get();
        fonts_[key] = std::move(fe);
        return r;
    }

    // Small glyphs keep their ink: below kGlyphAreaEm px a glyph's curves are flattened here, each piece a chord
    // pair through an apex at the piece's middle pushed 4/3 of the way from the chord to the curve (the triangle
    // then has the area between the curve and its chord, exactly for quadratics, so TrueType glyphs keep their
    // exact area). Plain chords lose that area on every convex side and gain it on every concave one, which
    // cancels for ordinary strokes but not for a thin crescent: at 1.6 px a Noto ‿ or ⁀ under the 0.2 px
    // tolerance flattens to 0.43 of its ink. Pieces are cut as flatten() would (same tolerance, device space);
    // the apex is affine-invariant, so it is computed in glyph space. PARROCHA_NOGLYPHAREA=1 turns it off.
    static constexpr double kGlyphAreaEm = 16;
    const bool no_glyph_area_ = getenv("PARROCHA_NOGLYPHAREA") != nullptr;
    void add_glyph_area(const GlyphPath *gp, const Mat &gm, const Mat &dev) {
        const float *pp = gp->pts.data();
        Pt cur{}, start{};
        const double tl = tol();
        for (u8 v : gp->verbs) {
            switch (v) {
            case 0:
                cur = start = {pp[0], pp[1]};
                path_.move(gm.apply(cur));
                pp += 2;
                break;
            case 1:
                cur = {pp[0], pp[1]};
                path_.line(gm.apply(cur));
                pp += 2;
                break;
            case 2: {
                const Pt a = cur, b{pp[0], pp[1]}, c{pp[2], pp[3]}, d{pp[4], pp[5]};
                pp += 6;
                const Pt da = dev.apply_vec(a), db = dev.apply_vec(b), dc = dev.apply_vec(c), dd = dev.apply_vec(d);
                const double ddx = std::max(std::fabs(da.x - 2 * db.x + dc.x), std::fabs(db.x - 2 * dc.x + dd.x));
                const double ddy = std::max(std::fabs(da.y - 2 * db.y + dc.y), std::fabs(db.y - 2 * dc.y + dd.y));
                const double h = std::hypot(ddx, ddy);
                int n = std::isfinite(h) ? std::clamp(int(std::ceil(std::sqrt(0.75 * h / tl))), 1, 512) : 1;
                auto at = [&](double t) {
                    const double u = 1 - t, w0 = u * u * u, w1 = 3 * u * u * t, w2 = 3 * u * t * t, w3 = t * t * t;
                    return Pt{w0 * a.x + w1 * b.x + w2 * c.x + w3 * d.x, w0 * a.y + w1 * b.y + w2 * c.y + w3 * d.y};
                };
                Pt p0 = a;
                for (int i = 1; i <= n; i++) {
                    const Pt p1 = i == n ? d : at(double(i) / n), m = at((i - 0.5) / n);
                    const Pt mid{(p0.x + p1.x) / 2, (p0.y + p1.y) / 2};
                    path_.line(gm.apply({mid.x + 4.0 / 3 * (m.x - mid.x), mid.y + 4.0 / 3 * (m.y - mid.y)}));
                    path_.line(gm.apply(p1));
                    p0 = p1;
                }
                cur = d;
                break;
            }
            default:
                path_.close();
                cur = start;
                break;
            }
        }
    }

    // Shows one string: glyph outlines go into one path, filled once (opaque same-colour glyphs paint the same
    // pixels as glyph-by-glyph painting, up to anti-aliasing at overlaps).
    void show_text(const std::string &str) {
        tm_settle();
        if (oc_hidden_) return;
        GState &G = g();
        FontEntry *fe = G.font;
        if (!fe) { stats.skipped++; return; }
        if (fe->t3) { show_text_t3(fe, str); return; }
        if (fe->cid) { show_text_cid(fe, str); return; }
        bool ink = fe->outline() && G.tr != 3;
        const double *fm = fe->fm();
        Mat trm0{G.tfs * G.th, 0, 0, G.tfs, 0, G.rise};
        double W = cv_.w, H = cv_.h;
        const bool dust_ok = !no_dust_ && G.tr == 0 && !G.fill_pattern && !nested_;
        // Fast path for strings of dust glyphs. Within one string the glyphs differ only by a translation X along
        // the baseline in text space, so the device origin and the dust matrix are those of X = 0 shifted by
        // X·(M0.a, M0.b), M0 = Tm·CTM; the glyph size (em) is the same for all of them. Same arithmetic as the
        // general loop up to rounding of the composed matrices.
        if (ink && dust_ok && !trace_glyphs_ && !getenv_nofastdust_) {
            const Mat M0 = tm_.then(G.ctm);
            const Mat dev0 = trm0.then(M0);
            const double em = dev0.expansion();
            if (std::isfinite(em) && em > 0.05 && em < 0.5) {
                const Mat D0 = Mat{fm[0], fm[1], fm[2], fm[3], fm[4], fm[5]}.then(trm0).then(M0);
                const Pt o0 = dev0.apply({0, 0});
                const double r = 2 * em + 2;
                // With the painter, the glyph loop itself runs on a job thread (expand_gstr); here only what later
                // operators see: the text matrix, and the font's dust cache (filled for the string's glyphs first,
                // so the job only reads it). A pending text batch of another colour keeps the loop here (it must be
                // flushed exactly when the first dust glyph paints).
                const bool tb_other = tb_.active && !(tb_.alpha == G.fa && tb_.clip == G.clip && tb_.col[0] == G.fill[0] &&
                                                      tb_.col[1] == G.fill[1] && tb_.col[2] == G.fill[2]);
                if (painter_ && !tb_other && !no_text_defer_) {
                    for (unsigned char ch : str) {
                        if (!fe->dust_have[ch] && !fe->names[ch].empty()) {
                            if (const GlyphPath *gp = fe->glyph_for(ch)) {
                                const GlyphDust &gd = glyph_dust(gp);
                                fe->dust_area[ch] = gd.area;
                                fe->dust_cx[ch] = gd.cx;
                                fe->dust_cy[ch] = gd.cy;
                                fe->dust_have[ch] = true;
                            }
                        }
                    }
                    // The text matrix advances glyph by glyph only if something reads it (BT, Td, Tm... overwrite it).
                    tm_pend_ = true;
                    tmp_.fe = fe;
                    tmp_.tfs = G.tfs;
                    tmp_.tc = G.tc;
                    tmp_.tw = G.tw;
                    tmp_.th = G.th;
                    tmp_.str = str;
                    defer_gstr(GStrRec{D0, M0.a, M0.b, o0.x, o0.y, em, r, G.tfs, G.tc, G.tw, G.th, fe, 0, 0}, str, G.fill, G.fa, G.clip);
                    return;  // the current path was not touched
                }
                Path saved;
                std::swap(saved, path_);
                double X = 0;
                for (unsigned char ch : str) {
                    const double ox = o0.x + X * M0.a, oy = o0.y + X * M0.b;
                    if (ox > -r && oy > -r && ox < W + r && oy < H + r && !fe->names[ch].empty()) {
                        if (const GlyphPath *gp = fe->glyph_for(ch)) {
                            if (!fe->dust_have[ch]) {
                                const GlyphDust &gd = glyph_dust(gp);
                                fe->dust_area[ch] = gd.area;
                                fe->dust_cx[ch] = gd.cx;
                                fe->dust_cy[ch] = gd.cy;
                                fe->dust_have[ch] = true;
                            }
                            Mat Dk = D0;
                            Dk.e += X * M0.a;
                            Dk.f += X * M0.b;
                            (void)paint_glyph_dust(GlyphDust{fe->dust_area[ch], fe->dust_cx[ch], fe->dust_cy[ch]}, Dk, em);
                        }
                    }
                    double tx = (fe->widths[ch] * G.tfs + G.tc + (ch == 32 ? G.tw : 0)) * G.th;
                    X += tx;
                    tm_ = Mat{1, 0, 0, 1, tx, 0}.then(tm_);
                }
                path_ = std::move(saved);
                return;
            }
        }
        Path saved;  // glyph outlines are built in path_; the current path is kept aside
        std::swap(saved, path_);
        for (unsigned char ch : str) {
            Mat trm = trm0.then(tm_);
            if (ink) {
                Mat dev = trm.then(G.ctm);
                double em = dev.expansion();
                Pt o = dev.apply({0, 0});
                double r = 2 * em + 2;
                bool visible = std::isfinite(em) && em > 0.05 && o.x > -r && o.y > -r && o.x < W + r && o.y < H + r;
                if (visible && !fe->names[ch].empty()) {
                    if (trace_glyphs_) {
                        static u64 hist[8];
                        static bool reg = [] { atexit([] { fprintf(stderr, "glyph em px: <0.5 %llu, <1 %llu, <2 %llu, <4 %llu, <8 %llu, <16 %llu, <64 %llu, >=64 %llu\n",
                            (unsigned long long)hist[0], (unsigned long long)hist[1], (unsigned long long)hist[2], (unsigned long long)hist[3], (unsigned long long)hist[4], (unsigned long long)hist[5], (unsigned long long)hist[6], (unsigned long long)hist[7]); }); return true; }();
                        (void)reg;
                        hist[em < 0.5 ? 0 : em < 1 ? 1 : em < 2 ? 2 : em < 4 ? 3 : em < 8 ? 4 : em < 16 ? 5 : em < 64 ? 6 : 7]++;
                    }
                    if (const GlyphPath *gp = fe->glyph_for(ch)) {
                        Mat gm = Mat{fm[0], fm[1], fm[2], fm[3], fm[4], fm[5]}.then(trm);
                        if (fe->stretch && gp->width > 0 && fe->widths[ch] > 0)
                            gm = Mat{fe->widths[ch] / (gp->width * fm[0]), 0, 0, 1, 0, 0}.then(gm);
                        // LOD "glyph dust": a glyph under half a pixel is its ink area, spread as a box of side
                        // em/2 around its ink centroid (the expectation of point-sampled coverage).
                        if (em < 0.5 && dust_ok) {
                            if (!fe->dust_have[ch]) {
                                const GlyphDust &gd = glyph_dust(gp);
                                fe->dust_area[ch] = gd.area;
                                fe->dust_cx[ch] = gd.cx;
                                fe->dust_cy[ch] = gd.cy;
                                fe->dust_have[ch] = true;
                            }
                        }
                        if (em < 0.5 && dust_ok && paint_glyph_dust(GlyphDust{fe->dust_area[ch], fe->dust_cx[ch], fe->dust_cy[ch]}, gm.then(G.ctm), em)) {
                            double tx0 = (fe->widths[ch] * G.tfs + G.tc + (ch == 32 ? G.tw : 0)) * G.th;
                            tm_ = Mat{1, 0, 0, 1, tx0, 0}.then(tm_);
                            continue;
                        }
                        if (em < kGlyphAreaEm && !no_glyph_area_) {
                            add_glyph_area(gp, gm, gm.then(G.ctm));
                            double tx = (fe->widths[ch] * G.tfs + G.tc + (ch == 32 ? G.tw : 0)) * G.th;
                            tm_ = Mat{1, 0, 0, 1, tx, 0}.then(tm_);
                            continue;
                        }
                        bool chords = em * 0.25 < tol();
                        const float *pp = gp->pts.data();
                        for (u8 v : gp->verbs) {
                            switch (v) {
                            case 0: path_.move(gm.apply({pp[0], pp[1]})); pp += 2; break;
                            case 1: path_.line(gm.apply({pp[0], pp[1]})); pp += 2; break;
                            case 2:
                                // A glyph curve bulges at most ~em/4 from its chord: under the flattening tolerance
                                // for glyphs below 0.8 px the chord is the flattened curve (reached only with
                                // PARROCHA_NOGLYPHAREA: add_glyph_area takes glyphs under kGlyphAreaEm).
                                if (chords) path_.line(gm.apply({pp[4], pp[5]}));
                                else path_.cubic(gm.apply({pp[0], pp[1]}), gm.apply({pp[2], pp[3]}), gm.apply({pp[4], pp[5]}));
                                pp += 6;
                                break;
                            default: path_.close(); break;
                            }
                        }
                    }
                }
            }
            double tx = (fe->widths[ch] * G.tfs + G.tc + (ch == 32 ? G.tw : 0)) * G.th;
            tm_ = Mat{1, 0, 0, 1, tx, 0}.then(tm_);
        }
        if (G.tr >= 4) add_text_clip();
        if (!path_.verbs.empty()) {
            Mat ctm = G.ctm;
            (void)ctm;
            bool f = G.tr == 0 || G.tr == 2 || G.tr == 4 || G.tr == 6;
            if (f && !G.fill_pattern) batch_text_fill();
            else if (f) fill(Rule::NonZero);
            if (G.tr == 1 || G.tr == 2 || G.tr == 5 || G.tr == 6) stroke();
        }
        path_ = std::move(saved);
    }


    // Composite-font text: 2-byte codes = CIDs; glyph outlines into one path, filled once (like show_text).
    void show_text_cid(FontEntry *fe, const std::string &str) {
        GState &G = g();
        bool ink = fe->outline() && G.tr != 3;
        const double *fm = fe->fm();
        Mat trm0{G.tfs * G.th, 0, 0, G.tfs, 0, G.rise};
        Path saved;
        std::swap(saved, path_);
        double W = cv_.w, H = cv_.h;
        for (size_t i = 0, len = 1; i < str.size(); i += len) {
            const u32 c = fe->next_cid(str, i, &len);
            const bool space = len == 1 && u8(str[i]) == 32;
            std::array<double, 3> v2{fe->dw2[1], fe->cid_width(c) / 2, fe->dw2[0]};
            if (fe->vertical)
                if (auto it = fe->w2.find(c); it != fe->w2.end()) v2 = it->second;
            // Vertical: the glyph's origin moves to the current point minus its position vector (vx, vy).
            Mat trm = fe->vertical ? Mat{G.tfs * G.th, 0, 0, G.tfs, -v2[1] * G.tfs, -v2[2] * G.tfs + G.rise}.then(tm_) : trm0.then(tm_);
            if (ink) {
                Mat dev = trm.then(G.ctm);
                double em = dev.expansion();
                Pt o = dev.apply({0, 0});
                double r = 2 * em + 2;
                if (std::isfinite(em) && em > 0.05 && o.x > -r && o.y > -r && o.x < W + r && o.y < H + r)
                    if (const GlyphPath *gp = fe->glyph_cid(c)) {
                        Mat gm = Mat{fm[0], fm[1], fm[2], fm[3], fm[4], fm[5]}.then(trm);
                        // A substituted font: each glyph stretched to the advance /W gives it, as MuPDF does.
                        if (fe->stretch && gp->width > 0 && !fe->vertical)
                            gm = Mat{fe->cid_width(c) * 1000.0 / gp->width, 0, 0, 1, 0, 0}.then(gm);
                        if (em < kGlyphAreaEm && !no_glyph_area_) {
                            add_glyph_area(gp, gm, gm.then(G.ctm));
                        } else {
                            const float *pp = gp->pts.data();
                            for (u8 v : gp->verbs) {
                                switch (v) {
                                case 0: path_.move(gm.apply({pp[0], pp[1]})); pp += 2; break;
                                case 1: path_.line(gm.apply({pp[0], pp[1]})); pp += 2; break;
                                case 2: path_.cubic(gm.apply({pp[0], pp[1]}), gm.apply({pp[2], pp[3]}), gm.apply({pp[4], pp[5]})); pp += 6; break;
                                default: path_.close(); break;
                                }
                            }
                        }
                    }
            }
            if (fe->vertical) {
                const double ty = v2[0] * G.tfs + G.tc + (space ? G.tw : 0);
                tm_ = Mat{1, 0, 0, 1, 0, ty}.then(tm_);
            } else {
                double tx = (fe->cid_width(c) * G.tfs + G.tc + (space ? G.tw : 0)) * G.th;
                tm_ = Mat{1, 0, 0, 1, tx, 0}.then(tm_);
            }
        }
        if (G.tr >= 4) add_text_clip();
        if (!path_.verbs.empty()) {
            bool f = G.tr == 0 || G.tr == 2 || G.tr == 4 || G.tr == 6;
            if (f && !G.fill_pattern) batch_text_fill();
            else if (f) fill(Rule::NonZero);
            if (G.tr == 1 || G.tr == 2 || G.tr == 5 || G.tr == 6) stroke();
        }
        path_ = std::move(saved);
    }

    // Text clipping (modes 4-7): the glyph outlines of the text object, in device space, applied at ET.
    Polys text_clip_;
    bool text_clip_on_ = false;
    void add_text_clip() {
        text_clip_on_ = true;
        if (path_.verbs.empty()) return;
        Polys t;
        flatten(path_, g().ctm, tol(), t);
        const u32 base = u32(text_clip_.pts.size());
        for (u32 st : t.starts) text_clip_.starts.push_back(base + st);
        for (const Pt &q : t.pts) { text_clip_.pts.push_back(q); text_clip_.bbox.add(q); }
    }
    void end_text_object() {
        if (!text_clip_on_) return;
        flush_text();
        SpanMask m = rasterize(text_clip_, Rule::NonZero, cv_.w, cv_.h);
        g().clip = std::make_shared<SpanMask>(g().clip ? intersect(*g().clip, m) : std::move(m));
        text_clip_ = Polys{};
        text_clip_on_ = false;
    }

    // Type 3 text: each glyph's CharProc runs as a content stream under FontMatrix × text rendering matrix.
    int t3_depth_ = 0;
    void show_text_t3(FontEntry *fe, const std::string &str) {
        flush_text();
        const bool draw = g().tr != 3 && g().tr != 7 && fe->t3procs.is(Kind::Dict) && t3_depth_ < 8;
        for (unsigned char ch : str) {
            GState &G = g();
            Mat trm = Mat{G.tfs * G.th, 0, 0, G.tfs, 0, G.rise}.then(tm_);
            if (draw && !fe->names[ch].empty()) {
                auto proc = doc_.get(fe->t3procs, st_.intern(fe->names[ch]));
                if (proc && proc->is(Kind::Stream)) {
                    if (auto data = doc_.stream_data(*proc)) {
                        Mat saved_tm = tm_, saved_tlm = tlm_;
                        Mat gctm = Mat{fe->t3m[0], fe->t3m[1], fe->t3m[2], fe->t3m[3], fe->t3m[4], fe->t3m[5]}.then(trm).then(G.ctm);
                        GState copy = G;
                        gs_.push_back(std::move(copy));
                        g().ctm = gctm;
                        Path saved;
                        std::swap(saved, path_);
                        t3_depth_++;
                        // A Type 3 font without /Resources uses those of the content showing it (§9.6.5;
                        // PARROCHA_NOT3INHERIT=1: none).
                        static const bool no_t3inh = getenv("PARROCHA_NOT3INHERIT") != nullptr;
                        const Obj t3r = fe->t3res.is(Kind::Dict) || no_t3inh ? fe->t3res : run_res_;
                        t3_glyph_++;
                        (void)run(Bytes{data->data(), data->size()}, t3r, 32);
                        t3_glyph_--;
                        t3_depth_--;
                        path_ = std::move(saved);
                        gs_.pop_back();
                        tm_ = saved_tm;
                        tlm_ = saved_tlm;
                    }
                }
            }
            double tx = (fe->widths[ch] * g().tfs + g().tc + (ch == 32 ? g().tw : 0)) * g().th;
            tm_ = Mat{1, 0, 0, 1, tx, 0}.then(tm_);
        }
    }

    // ---- glyph dust (LOD for glyphs under half a pixel)
    struct GlyphDust { double area = 0, cx = 0, cy = 0; };
    std::unordered_map<const GlyphPath *, GlyphDust> dust_;
    const bool no_dust_ = getenv("PARROCHA_NODUST") != nullptr;
    const bool getenv_nofastdust_ = getenv("PARROCHA_NOFASTDUST") != nullptr;
    const GlyphDust &glyph_dust(const GlyphPath *gp) {
        auto it = dust_.find(gp);
        if (it != dust_.end()) return it->second;
        double A = 0, CX = 0, CY = 0;
        Pt cur{}, start{};
        auto seg = [&](Pt a, Pt b) {
            double cr = a.x * b.y - b.x * a.y;
            A += cr;
            CX += (a.x + b.x) * cr;
            CY += (a.y + b.y) * cr;
        };
        const float *pp = gp->pts.data();
        for (u8 v : gp->verbs) {
            switch (v) {
            case 0:
                seg(cur, start);
                cur = start = {pp[0], pp[1]};
                pp += 2;
                break;
            case 1: {
                Pt b{pp[0], pp[1]};
                seg(cur, b);
                cur = b;
                pp += 2;
                break;
            }
            case 2: {
                Pt p1{pp[0], pp[1]}, p2{pp[2], pp[3]}, p3{pp[4], pp[5]}, p0 = cur;
                for (int k = 1; k <= 16; k++) {
                    double t = k / 16.0, u = 1 - t;
                    Pt q{u * u * u * p0.x + 3 * u * u * t * p1.x + 3 * u * t * t * p2.x + t * t * t * p3.x,
                         u * u * u * p0.y + 3 * u * u * t * p1.y + 3 * u * t * t * p2.y + t * t * t * p3.y};
                    seg(cur, q);
                    cur = q;
                }
                pp += 6;
                break;
            }
            default:
                seg(cur, start);
                cur = start;
                break;
            }
        }
        seg(cur, start);
        GlyphDust d;
        d.area = std::fabs(A) * 0.5;
        if (std::fabs(A) > 1e-12) { d.cx = CX / (3 * A); d.cy = CY / (3 * A); }
        return dust_.emplace(gp, d).first->second;
    }
    // One sub-pixel glyph as a b×b box at (x0, y0) with density inv: up to 2×2 pixels.
    static void dust_cover(Canvas &cv, const SpanMask *clip, double bx0, double by0, double b, double inv, const float col[3], float alpha) {
        int ix0 = int(std::floor(bx0)), iy0 = int(std::floor(by0));
        for (int yy = iy0; yy <= iy0 + 1; yy++) {
            double oy = std::min(by0 + b, double(yy + 1)) - std::max(by0, double(yy));
            if (oy <= 0 || yy < 0 || yy >= cv.h) continue;
            Span sp[2];
            int ns = 0;
            for (int xx = ix0; xx <= ix0 + 1; xx++) {
                double ox = std::min(bx0 + b, double(xx + 1)) - std::max(bx0, double(xx));
                if (ox <= 0 || xx < 0 || xx >= cv.w) continue;
                float cov = float(std::min(1.0, ox * oy * inv));
                if (clip) {
                    if (yy < clip->y0 || yy >= clip->y0 + clip->h) continue;
                    float ca = 0;
                    for (const Span &cs : clip->at_row(yy))
                        if (xx >= cs.x0 && xx < cs.x1) { ca = cs.a; break; }
                    cov *= ca;
                }
                if (cov > 0) sp[ns++] = Span{xx, xx + 1, cov};
            }
            if (ns) cv.paint_spans(yy, std::span<const Span>(sp, size_t(ns)), col, alpha);
        }
    }
    bool paint_glyph_dust(const GlyphDust &d, const Mat &full, double em) {
        double a = d.area * std::fabs(full.det());
        if (!(a >= 0) || !std::isfinite(a)) return false;
        if (a <= 0) return true;
        const GState &G = g();
        // Keep painting order: a pending text batch of another colour goes first.
        bool same = tb_.active && tb_.alpha == G.fa && tb_.clip == G.clip && tb_.col[0] == G.fill[0] &&
                    tb_.col[1] == G.fill[1] && tb_.col[2] == G.fill[2];
        if (tb_.active && !same) flush_text();
        Pt c = full.apply({d.cx, d.cy});
        double b = std::max(0.05, em * 0.5);
        double bx0 = c.x - b / 2, by0 = c.y - b / 2;
        double inv = std::min(1.0, a) / (b * b);
        if (painter_) {  // coverage, clip and paint happen on the painter
            defer_gdust(GDustRec{bx0, by0, b, inv}, G.fill, G.fa, G.clip);
            return true;
        }
        dust_cover(cv_, G.clip.get(), bx0, by0, b, inv, G.fill, G.fa);
        return true;
    }

    // A copy of an array's items. Store::array is a view into the store, which loading an object (resolve, get)
    // may reallocate: loops that load while they walk an array walk a copy.
    std::vector<Obj> arr(const Obj &a) const {
        auto s = st_.array(a);
        return {s.begin(), s.end()};
    }
    Result<Obj> resource(const Obj &res, const char *cat, Bytes name) {
        if (!res.is(Kind::Dict)) return Obj::null();
        TRY(c, doc_.get(res, st_.intern(cat)));
        if (!c.is(Kind::Dict)) return Obj::null();
        return doc_.resolve(st_.get(c, st_.intern(decode_name(name))));
    }

    void set_color(bool stroke_side, const double *v, int n) {
        if (g().col_locked) return;
        float *dst = stroke_side ? g().stroke : g().fill;
        int want = stroke_side ? g().stroke_n : g().fill_n;
        const ColorConv *cv = (stroke_side ? g().stroke_conv : g().fill_conv).get();
        if (n < want || want < 1) return;
        if (cv) cv->rgb(v + (n - want), dst);
        else to_rgb(v + (n - want), want, dst);
    }
    // Device colour operators (g, rg, k and stroking forms) select a device space.
    // The colour given with an uncoloured pattern's name, in the underlying space (black when missing).
    static void pattern_color(float *dst, int un, const ColorConv *cv, const double *v, int n) {
        dst[0] = dst[1] = dst[2] = 0;
        if (un < 1 || n < un) return;
        if (cv) cv->rgb(v + (n - un), dst);
        else to_rgb(v + (n - un), un, dst);
    }
    void device_color(bool stroke_side, int n, const double *v, int nn) {
        if (g().col_locked) return;
        (stroke_side ? g().stroke_n : g().fill_n) = n;
        (stroke_side ? g().stroke_pattern : g().fill_pattern) = false;
        (stroke_side ? g().stroke_conv : g().fill_conv).reset();
        set_color(stroke_side, v, nn);
    }

    std::unordered_map<u64, std::shared_ptr<SpanMask>> smask_cache_;
    // Optional content (§8.11): marked-content stack; painting is suppressed while inside an OFF group.
    std::vector<bool> mc_;
    int oc_hidden_ = 0;
    Obj run_res_;  // resources of the content being run
    int t3_glyph_ = 0;  // Type 3 glyph procedures running
    const bool no_macroman_ = getenv("PARROCHA_NOMACROMAN") != nullptr;
    const bool no_vert_tj_ = getenv("PARROCHA_NOVERTTJ") != nullptr;
    bool oc_loaded_ = false, oc_base_off_ = false;
    std::unordered_set<i64> oc_off_set_, oc_on_set_;
    bool ocg_off(const Obj &ref) {
        if (!oc_loaded_) {
            oc_loaded_ = true;
            auto ocp = doc_.get(doc_.root(), st_.intern("OCProperties"));
            if (ocp && ocp->is(Kind::Dict)) {
                auto d = doc_.get(*ocp, st_.intern("D"));
                if (d && d->is(Kind::Dict)) {
                    auto bs = doc_.get(*d, st_.intern("BaseState"));
                    oc_base_off_ = bs && bs->is(Kind::Name) && st_.name_str(bs->a) == "OFF";
                    for (const char *k : {"OFF", "ON"}) {
                        auto a = doc_.get(*d, st_.intern(k));
                        if (a && a->is(Kind::Array))
                            for (const Obj &e : st_.array(*a))
                                if (e.is(Kind::Ref)) (k[1] == 'F' ? oc_off_set_ : oc_on_set_).insert(e.i);
                    }
                }
            }
        }
        if (!ref.is(Kind::Ref)) return false;
        if (oc_off_set_.count(ref.i)) return true;
        return oc_base_off_ && !oc_on_set_.count(ref.i);
    }
    // A /Properties entry naming an OCG, or an OCMD (visible when any of its OCGs is on: /P AnyOn).
    bool oc_off(const Obj &res, Bytes name) {
        if (!res.is(Kind::Dict)) return false;
        auto pr = doc_.get(res, st_.intern("Properties"));
        if (!pr || !pr->is(Kind::Dict)) return false;
        return oc_ref_off(st_.get(*pr, st_.intern(decode_name(name))));
    }
    // An optional content group or membership dictionary (as /OC of an XObject or annotation, or by BDC).
    bool oc_ref_off(const Obj &ref) {
        auto o = doc_.resolve(ref);
        if (!o || !o->is(Kind::Dict)) return false;
        auto ty = doc_.get(*o, st_.intern("Type"));
        if (ty && ty->is(Kind::Name) && st_.name_str(ty->a) == "OCMD") return !ocmd_visible(*o);
        return ocg_off(ref);
    }
    // An OCMD: its /VE expression if it has a valid one, else /P (AnyOn by default) over /OCGs.
    bool ocmd_visible(const Obj &md) {
        auto ve = doc_.get(md, st_.intern("VE"));
        if (ve && ve->is(Kind::Array) && ve->a >= 2) {
            int r = ve_eval(*ve, 0);
            if (r >= 0) return r;
        }
        std::vector<Obj> gs;
        Obj g0 = st_.get(md, st_.intern("OCGs"));
        if (g0.is(Kind::Ref)) {
            auto r = doc_.resolve(g0);
            if (r && r->is(Kind::Array)) for (const Obj &e : arr(*r)) gs.push_back(e);
            else gs.push_back(g0);
        } else if (g0.is(Kind::Array)) {
            for (const Obj &e : arr(g0)) gs.push_back(e);
        }
        if (gs.empty()) return true;  // no OCGs: no effect on visibility
        std::string p = "AnyOn";
        if (auto po = doc_.get(md, st_.intern("P")); po && po->is(Kind::Name)) p = std::string(st_.name_str(po->a));
        int on = 0;
        for (const Obj &e : gs) on += ocg_off(e) ? 0 : 1;
        const int n = int(gs.size());
        if (p == "AllOn") return on == n;
        if (p == "AnyOff") return on < n;
        if (p == "AllOff") return on == 0;
        return on > 0;
    }
    // A visibility expression: 1 visible, 0 hidden, -1 malformed.
    int ve_eval(const Obj &e, int depth) {
        if (depth > 32) return -1;
        if (e.is(Kind::Ref)) {
            auto r = doc_.resolve(e);
            if (r && r->is(Kind::Array)) return ve_eval(*r, depth + 1);
            return ocg_off(e) ? 0 : 1;
        }
        if (!e.is(Kind::Array) || e.a < 2) return -1;
        auto a = arr(e);
        if (!a[0].is(Kind::Name)) return -1;
        const std::string op(st_.name_str(a[0].a));
        if (op == "Not") {
            int r = ve_eval(a[1], depth + 1);
            return r < 0 ? -1 : !r;
        }
        if (op != "And" && op != "Or") return -1;
        bool acc = op == "And";
        for (size_t i = 1; i < a.size(); i++) {
            int r = ve_eval(a[i], depth + 1);
            if (r < 0) return -1;
            acc = op == "And" ? acc && r : acc || r;
        }
        return acc;
    }

    // Named colour spaces resolved once per (resource dictionary, name).
    std::unordered_map<std::string, CSInfo> cs_cache_;
    const bool trace_glyphs_ = getenv("PARROCHA_TRAZA") != nullptr;
    SpanMask small_m_;
    std::unordered_map<std::string, FontEntry *> font_cache_;
    struct { decltype(Obj{}.u) u{}; decltype(Obj{}.a) a{}; Kind kind{}; std::string name; FontEntry *font = nullptr; } tf_memo_;
    const bool op_prof_ = getenv("PARROCHA_OPPROF") != nullptr;
    std::string prof_prev_;
    u64 prof_t_ = 0;
    std::unordered_map<std::string, std::pair<u64, u64>> prof_;
    u64 lex_cyc_ = 0, rect_hits_ = 0;
    int rect_miss_print_ = 0;
    void dump_prof() {
        if (!op_prof_) return;
        fprintf(stderr, "lexer: %.0fM cycles, rect fast path %llu\n", double(lex_cyc_) / 1e6, (unsigned long long)rect_hits_);
        std::vector<std::pair<std::string, std::pair<u64, u64>>> v(prof_.begin(), prof_.end());
        std::sort(v.begin(), v.end(), [](auto &a, auto &b) { return a.second.first > b.second.first; });
        u64 tot = 0;
        for (auto &e : v) tot += e.second.first;
        for (size_t i = 0; i < v.size() && i < 14; i++)
            fprintf(stderr, "op %-4s %6.1f%%  %10llu calls  %8.0f cyc/call\n", v[i].first.c_str(), 100.0 * double(v[i].second.first) / double(tot),
                    (unsigned long long)v[i].second.second, double(v[i].second.first) / double(v[i].second.second));
    }
    const bool small_off_ = getenv("PARROCHA_NOSMALL") != nullptr;
    const bool getenv_nobm_ = getenv("PARROCHA_NOBM") != nullptr;
    static std::string cs_key(const Obj &res, std::string_view nm) {
        std::string k(sizeof(u64) + sizeof(u32) + 1, '\0');
        std::memcpy(k.data(), &res.u, sizeof(u64));
        std::memcpy(k.data() + sizeof(u64), &res.a, sizeof(u32));
        k[sizeof(u64) + sizeof(u32)] = char(res.kind);
        k.append(nm);
        return k;
    }
    Result<bool> set_colorspace(bool stroke_side, Bytes name, const Obj &res) {
        if (g().col_locked) return true;
        auto nm = name.sv();
        CSInfo ci;
        if (nm == "DeviceGray" || nm == "G") ci.n = 1;
        else if (nm == "DeviceRGB" || nm == "RGB") ci.n = 3;
        else if (nm == "DeviceCMYK" || nm == "CMYK") ci.n = 4;
        else if (nm == "Pattern") { ci.pattern = true; ci.n = 0; }
        else if (auto it = cs_cache_.find(cs_key(res, nm)); it != cs_cache_.end()) ci = it->second;
        else {
            TRY(cs, resource(res, "ColorSpace", name));
            if (!cs.is(Kind::Null)) { TRY(c, parse_cs(cs, res)); ci = c; }
            cs_cache_.emplace(cs_key(res, nm), ci);
        }
        int n = ci.pattern ? 0 : std::max(ci.n, 1);
        float *dst = stroke_side ? g().stroke : g().fill;
        (stroke_side ? g().stroke_n : g().fill_n) = n;
        (stroke_side ? g().stroke_pattern : g().fill_pattern) = ci.pattern;
        (stroke_side ? g().stroke_conv : g().fill_conv) = ci.conv;
        (stroke_side ? g().stroke_un : g().fill_un) = ci.pattern ? ci.under_n : 0;
        (stroke_side ? g().stroke_uconv : g().fill_uconv) = ci.pattern ? ci.under_conv : nullptr;
        dst[0] = dst[1] = dst[2] = 0;  // initial colour: black (DeviceCMYK 0 0 0 1 too)
        if (ci.conv) ci.conv->rgb(ci.conv->init, dst);
        return true;
    }

    // Soft mask (§11.6.5.2): the mask group is rendered at page resolution over its backdrop; its luminosity
    // (or alpha) becomes fractional clip coverage, so every later paint in this graphics state is masked.
    // A soft mask set by gs is built when something is painted under it (lazily: PARROCHA_NOLAZYSMASK=1 builds it
    // at once). A form XObject builds only the part under its BBox, for itself: a mask group painted over a whole
    // page or group for one small form (pdf-arena's fractal: every level, for its centre copy) costs that form's area.
    Result<bool> materialize_smask(const Rect *region) {
        std::shared_ptr<const PendingSMask> p = std::move(g().psm);
        g().psm.reset();
        TRYV(apply_smask(p->sm, p->res, p->ctm, region));
        g().clip_masked = g().clip;
        return true;
    }
    // gs /SMask: a mask dictionary replaces the current soft mask, /None removes it (§11.6.5.2). The mask
    // is in the clip, so it comes out by going back to the clip before it; when a clip was added since (W at
    // the same level), it stays (PARROCHA_NOSMASKNONE=1: a soft mask is never removed).
    bool drop_smask() {
        static const bool off = getenv("PARROCHA_NOSMASKNONE") != nullptr;
        GState &G = g();
        if (off || !G.smask_on) return false;
        if (G.psm) {
            G.psm.reset();
        } else if (G.clip == G.clip_masked) {
            G.clip = G.clip_unmasked;
        } else {
            return false;
        }
        G.smask_on = false;
        G.clip_unmasked.reset();
        G.clip_masked.reset();
        return true;
    }
    Result<bool> apply_smask(const Obj &sm, const Obj &res, const Mat &ctm0, const Rect *region = nullptr) {
        TRY(so, doc_.get(sm, st_.intern("S")));
        TRY(gf, doc_.get(sm, st_.intern("G")));
        if (!so.is(Kind::Name) || !gf.is(Kind::Stream)) return true;
        const bool lumin = st_.name_str(so.a) == "Luminosity";
        u64 key = gf.u;
        if (pc_->active.count(key) || pc_->depth >= 16) return true;
        float bc[3] = {0, 0, 0};
        TRY(bco, doc_.get(sm, st_.intern("BC")));
        // No /BC: zero in every component of the group's colour space, as MuPDF and PDFium read it: white for a
        // DeviceCMYK group (PARROCHA_NOBCCMYK=1: black).
        static const bool no_bccmyk = getenv("PARROCHA_NOBCCMYK") != nullptr;
        if (!bco.is(Kind::Array) && !no_bccmyk) {
            TRY(grp, doc_.get(gf, st_.intern("Group")));
            if (grp.is(Kind::Dict)) {
                TRY(gcs, doc_.get(grp, st_.intern("CS")));
                if (gcs.is(Kind::Name) && (st_.name_str(gcs.a) == "DeviceCMYK" || st_.name_str(gcs.a) == "CMYK")) {
                    const double z[4] = {0, 0, 0, 0};
                    to_rgb(z, 4, bc);
                }
            }
        }
        if (bco.is(Kind::Array)) {
            double c[4] = {};
            int n = std::min<int>(int(bco.a), 4);
            for (int i = 0; i < n; i++) c[i] = st_.array(bco)[size_t(i)].num();
            to_rgb(c, n == 1 || n == 3 || n == 4 ? n : 1, bc);
        }
        // /TR: a transfer function applied to the mask values (as 8-bit levels, like the coverage below).
        std::array<u8, 256> trl;
        bool has_tr = false;
        TRY(tro, doc_.get(sm, st_.intern("TR")));
        if (tro.is(Kind::Dict) || tro.is(Kind::Stream)) {
            auto f = load_pdffn(tro, 1);
            if (f && *f) {
                for (int i = 0; i < 256; i++) {
                    double x = i / 255.0, y[16] = {};
                    (*f)->eval(&x, y);
                    trl[size_t(i)] = u8(std::lround(std::clamp(std::isfinite(y[0]) ? y[0] : 0.0, 0.0, 1.0) * 255));
                }
                has_tr = true;
            }
        }
        Mat fm;
        TRY(mo, doc_.get(gf, st_.intern("Matrix")));
        if (mo.is(Kind::Array) && mo.a == 6) {
            auto a = st_.array(mo);
            fm = {a[0].num(), a[1].num(), a[2].num(), a[3].num(), a[4].num(), a[5].num()};
        }
        double bb[4] = {-1e9, -1e9, 1e9, 1e9};
        TRY(bbo, doc_.get(gf, st_.intern("BBox")));
        if (bbo.is(Kind::Array) && bbo.a == 4) for (int i = 0; i < 4; i++) bb[i] = rnum(st_.array(bbo)[size_t(i)]);
        const Mat mm = fm.then(ctm0);
        // Cache: the same mask group under the same matrix and backdrop gives the same coverage.
        u64 ck = key * 0x9E3779B97F4A7C15ull ^ u64(lumin);
        auto mix = [&](double d) { u64 u; std::memcpy(&u, &d, 8); ck = (ck ^ u) * 0x100000001B3ull; };
        for (double d : {mm.a, mm.b, mm.c, mm.d, mm.e, mm.f, double(bc[0]), double(bc[1]), double(bc[2])}) mix(d);
        if (has_tr)
            for (int i = 0; i < 256; i++) mix(double(trl[size_t(i)]));
        if (region) for (double d : {region->x0, region->y0, region->x1, region->y1}) mix(d + 0.25);
        static u64 sm_calls = 0, sm_hits = 0, sm_px = 0;
        static bool sm_reg = [] { if (getenv("PARROCHA_TRAZA")) atexit([] { fprintf(stderr, "smask: %llu calls, %llu cache hits, %llu px rendered\n", (unsigned long long)sm_calls, (unsigned long long)sm_hits, (unsigned long long)sm_px); }); return true; }();
        (void)sm_reg;
        sm_calls++;
        std::shared_ptr<SpanMask> m;
        if (auto it = smask_cache_.find(ck); it != smask_cache_.end()) { m = it->second; sm_hits++; }
        else {
            // Only the device box of the group's BBox is rendered: outside it the mask is the backdrop.
            float bv = 0;
            if (lumin) bv = 0.3f * bc[0] + 0.59f * bc[1] + 0.11f * bc[2];
            int qb = int(std::lround(std::clamp(bv, 0.f, 1.f) * 255));
            if (has_tr) qb = trl[size_t(qb)];
            int bx0 = 0, by0 = 0, bx1 = cv_.w, by1 = cv_.h;
            if (bb[0] > -1e8) {
                double mnx = 1e300, mny = 1e300, mxx = -1e300, mxy = -1e300;
                for (Pt c : {Pt{bb[0], bb[1]}, Pt{bb[2], bb[1]}, Pt{bb[0], bb[3]}, Pt{bb[2], bb[3]}}) {
                    Pt d = mm.apply(c);
                    mnx = fmin_i(mnx, d.x); mxx = fmax_i(mxx, d.x); mny = fmin_i(mny, d.y); mxy = fmax_i(mxy, d.y);
                }
                if (std::isfinite(mnx) && std::isfinite(mxx) && std::isfinite(mny) && std::isfinite(mxy)) {
                    bx0 = std::clamp(int(std::floor(mnx)), 0, cv_.w); bx1 = std::clamp(int(std::ceil(mxx)), 0, cv_.w);
                    by0 = std::clamp(int(std::floor(mny)), 0, cv_.h); by1 = std::clamp(int(std::ceil(mxy)), 0, cv_.h);
                }
            }
            if (region && qb == 0) {
                bx0 = std::clamp(int(region->x0), bx0, std::max(bx0, bx1)); bx1 = std::clamp(int(region->x1), bx0, std::max(bx0, bx1));
                by0 = std::clamp(int(region->y0), by0, std::max(by0, by1)); by1 = std::clamp(int(region->y1), by0, std::max(by0, by1));
            }
            const int bw = std::max(0, bx1 - bx0), bh = std::max(0, by1 - by0);
            sm_px += u64(bw) * u64(bh);
            std::unique_ptr<Canvas> tc;
            if (bw > 0 && bh > 0) {
                tc = std::make_unique<Canvas>(bw, bh, true);
                TRY(fres, doc_.get(gf, st_.intern("Resources")));
                auto data = doc_.stream_data(gf);
                if (data) {
                    pc_->active.insert(key);
                    pc_->depth++;
                    Interp sub(doc_, *tc, pc_, pat_base_);
                    Mat shift{1, 0, 0, 1, -double(bx0), -double(by0)};
                    (void)sub.run_tile(Bytes{data->data(), data->size()}, fres.is(Kind::Dict) ? fres : res, mm.then(shift), bb);
                    pc_->depth--;
                    pc_->active.erase(key);
                }
                tc->flush();
            }
            m = std::make_shared<SpanMask>();
            // Outside the box the coverage is the constant backdrop value qb: a zero backdrop (the usual black
            // for Luminosity, always for Alpha) leaves only the box rows; otherwise full rows with constant ends.
            const int ry0 = qb == 0 ? by0 : 0, ry1 = qb == 0 ? std::max(by0, by1) : cv_.h;
            const float fb = qb >= 255 ? 1.f : float(qb) / 255.f;
            // Rows convert independently: big masks are converted in row bands on the pool (build_mask), whose
            // counting pass keeps each pixel's level in `lv` for its writing pass (the group canvas is read once).
            static const bool serial_conv = getenv("PARROCHA_SMASKSERIAL") != nullptr;
            const bool big = !serial_conv && cpu_count() > 1 && u64(bw) * u64(bh) >= 65536;
            std::vector<u8, Canvas::NoInit<u8>> lv;
            if (big && tc) lv.resize(size_t(bw) * size_t(bh));
            auto conv_row = [&](int y, auto &out) {
                const bool in = tc && y >= by0 && y < by1;
                if (!in) {
                    if (qb > 0) out.put(Span{0, cv_.w, fb});
                    return;
                }
                using Out = std::decay_t<decltype(out)>;
                constexpr bool counting = std::is_same_v<Out, SpanCount<false>>, writing = std::is_same_v<Out, SpanWrite<false>>;
                u8 *lr = lv.empty() ? nullptr : lv.data() + size_t(y - by0) * size_t(bw);
                int run_q = qb, run_x = 0;
                for (int x = bx0; x <= bx1; x++) {
                    int q;
                    if (x == bx1) q = qb;
                    else if (writing && lr) q = lr[x - bx0];
                    else {
                        size_t i = size_t(y - by0) * size_t(bw) + size_t(x - bx0);
                        float a = tc->alpha[i];
                        float v = a;
                        if (lumin) {
                            float r = tc->rgb[i * 3] + bc[0] * (1 - a), gg = tc->rgb[i * 3 + 1] + bc[1] * (1 - a), b = tc->rgb[i * 3 + 2] + bc[2] * (1 - a);
                            v = 0.3f * r + 0.59f * gg + 0.11f * b;
                        }
                        q = round_nonneg(std::clamp(v, 0.f, 1.f) * 255);
                        if (has_tr) q = trl[size_t(q)];
                        if (counting && lr) lr[x - bx0] = u8(q);
                    }
                    if (q != run_q) {
                        if (run_q > 0 && x > run_x) out.put(Span{run_x, x, run_q >= 255 ? 1.f : float(run_q) / 255.f});
                        run_q = q;
                        run_x = x;
                    }
                }
                if (run_q > 0 && cv_.w > run_x) out.put(Span{run_x, cv_.w, run_q >= 255 ? 1.f : float(run_q) / 255.f});
            };
            build_mask<false>(*m, ry0, ry1 - ry0, big, conv_row);
            if (smask_cache_.size() < 4096) smask_cache_.emplace(ck, m);
        }
        g().clip = g().clip ? std::make_shared<SpanMask>(intersect(*g().clip, *m)) : m;
        return true;
    }

    Result<bool> ext_gstate(const Obj &res, Bytes name) {
        TRY(gsd, resource(res, "ExtGState", name));
        if (!gsd.is(Kind::Dict)) return true;
        for (const DictEntry &e : dict_copy(gsd)) {
            auto k = st_.name_str(e.key);
            TRY(v, doc_.resolve(e.val));
            if (k == "CA" && v.is_num()) g().sa = float(std::clamp(v.num(), 0.0, 1.0));
            else if (k == "ca" && v.is_num()) g().fa = float(std::clamp(v.num(), 0.0, 1.0));
            else if (k == "LW" && v.is_num()) g().ss.width = std::fabs(v.num());
            else if (k == "LC" && v.is(Kind::Int)) g().ss.cap = int(std::clamp<i64>(v.i, 0, 2));
            else if (k == "LJ" && v.is(Kind::Int)) g().ss.join = int(std::clamp<i64>(v.i, 0, 2));
            else if (k == "ML" && v.is_num()) g().ss.miter = v.num();
            else if (k == "SMask" && v.is(Kind::Dict)) {
                static const bool eager = getenv("PARROCHA_NOLAZYSMASK") != nullptr;
                // The mask it replaces could not be taken out: it stays, and the new one starts from here.
                if (!drop_smask()) g().smask_on = false;
                if (g().psm) TRYV(materialize_smask(nullptr));
                g().smask_on = true;
                g().clip_unmasked = g().clip;
                if (eager) {
                    TRYV(apply_smask(v, res, g().ctm));
                    g().clip_masked = g().clip;
                } else {
                    g().psm = std::make_shared<const PendingSMask>(PendingSMask{v, res, g().ctm});
                }
            }
            else if (k == "SMask" && v.is(Kind::Name) && st_.name_str(v.a) == "None") {
                drop_smask();
            }
            else if (k == "BM") {
                Obj b = v;
                if (b.is(Kind::Array) && b.a > 0) b = st_.array(b)[0];
                if (b.is(Kind::Name)) {
                    static const char *modes[] = {"Normal", "Multiply", "Screen", "Overlay", "Darken", "Lighten", "ColorDodge", "ColorBurn",
                                                  "HardLight", "SoftLight", "Difference", "Exclusion", "Hue", "Saturation", "Color", "Luminosity"};
                    auto nm = st_.name_str(b.a);
                    g().bm = 0;
                    for (int i = 0; i < 16; i++) if (nm == modes[i]) g().bm = i;
                    if (nm == "Compatible") g().bm = 0;
                }
            }
        }
        return true;
    }

    // LOD (after galgo's form textures): a form at most 64 device px across is rendered once per power-of-two size
    // (and inherited colours/alpha) into an S×S texture and resampled at each use (2×2 samples per pixel).
    // Nested forms inside the texture use their own textures, so recursive forms cost per distinct size, not per
    // instance. Approximation: resampling blur, like any texture cache.
    // Large transparency groups (`group`, up to 2048 px across): the group is rendered once per size and colour,
    // neutral (alpha 1, Normal, no clip), and each instance composites it with its own blend mode, alpha and
    // clip/soft mask, as a group is composited. Rotated or reflected copies of a group reuse the same texture.
    bool form_texture(const Obj &xo, const double v[4], const Obj &parent_res, const Rect &dr, bool group = false, bool knock = false) {
        double ext = std::fmax(dr.x1 - dr.x0, dr.y1 - dr.y0);
        static const bool no_big = getenv("PARROCHA_NOBIGTEX") != nullptr;
        if (ext > 64 && (!group || no_big || !(ext <= 2048))) return false;
        // `big`: group semantics (neutral texture, composited with the instance's blend/alpha/clip), for
        // transparency groups of any size; plain forms keep the baked small-texture path.
        const bool big = group && !no_big;
        if (!(ext <= 2048) || pc_->depth >= 48) return false;
        u64 id = xo.u;
        if (pc_->active.count(id)) return false;
        const GState &G = g();
        int S = 8;
        double need = 0, dev_need = 0, lvl_os = 1;
        int qstep = 0;
        auto qsize = [](int k) { return (int(std::ceil(64.0 * std::exp2(k / 4.0))) + 7) & ~7; };
        // A page-level group (depth 0) is rendered in the device frame instead: its texture is the device box,
        // painted 1:1. Resampling a texture rotated by an arbitrary angle, or a quarter-octave size not equal to
        // the device size, at ~1 texel per pixel blurs and aliases every edge (a second filter on top of the
        // rendering's own antialiasing); its children are textured as before (rotated inside it). A page-level
        // group is rarely drawn twice at one place, so little reuse is lost (PARROCHA_TEXDEV=1: rotated only).
        static const int tex_dev = [] { const char *e = getenv("PARROCHA_TEXDEV"); return e ? std::atoi(e) : 2; }();
        const bool axis = (std::fabs(G.ctm.b) < 1e-9 && std::fabs(G.ctm.c) < 1e-9) || (std::fabs(G.ctm.a) < 1e-9 && std::fabs(G.ctm.d) < 1e-9);
        const bool dev = big && pc_->depth == 0 && pc_->dev_tex < 8 && (tex_dev >= 2 || (tex_dev == 1 && !axis));
        double dox = 0, doy = 0;
        if (dev) {
            dox = std::floor(dr.x0);
            doy = std::floor(dr.y0);
            S = (int(std::ceil(std::fmax(dr.x1 - dox, dr.y1 - doy))) + 7) & ~7;
            if (S > 2048) return false;
        } else if (big) {
            // Size from the form's own scale (not the rotated device box), in quarter-octave steps.
            double sxn = std::hypot(G.ctm.a, G.ctm.b) * std::fabs(v[2] - v[0]), syn = std::hypot(G.ctm.c, G.ctm.d) * std::fabs(v[3] - v[1]);
            static const double tex_os = [] { const char *e = getenv("PARROCHA_TEXOS"); return e ? std::atof(e) : 2.0; }();
            static const int tex_osmin = [] { const char *e = getenv("PARROCHA_TEXOSMIN"); return e ? std::atoi(e) : 1; }();
            // Inside a texture built `tex_scale` times finer than the device, sizes are in device pixels again.
            dev_need = std::fmax(sxn, syn) / pc_->tex_scale;
            static const double tex_osmax = [] { const char *e = getenv("PARROCHA_TEXOSMAX"); return e ? std::atof(e) : 600.0; }();
            lvl_os = pc_->depth >= tex_osmin && dev_need * tex_os <= tex_osmax ? tex_os : 1.0;
            need = std::fmax(64.0, dev_need * lvl_os);
            qstep = int(std::ceil(4.0 * std::log2(need / 64.0)));
            S = qsize(qstep);
            if (S > (tex_os > 1 ? 8192 : 2048)) return false;
        } else {
            while (S < ext) S *= 2;
        }
        auto hf = [](float f) { u32 u; std::memcpy(&u, &f, 4); return u64(u); };
        auto key_of = [&](int s) {
            u64 k = id * 0x9E3779B97F4A7C15ull ^ u64(s) * 0xC2B2AE3D27D4EB4Full;
            for (float f : {G.fill[0], G.fill[1], G.fill[2], G.stroke[0], G.stroke[1], G.stroke[2], big ? 1.f : G.fa, big ? 1.f : G.sa})
                k = (k ^ hf(f)) * 0x100000001B3ull;
            if (big) k = (k ^ 0xB16) * 0x100000001B3ull;
            if (dev)
                for (double f : {G.ctm.a, G.ctm.b, G.ctm.c, G.ctm.d, G.ctm.e - dox, G.ctm.f - doy}) {
                    u64 u;
                    std::memcpy(&u, &f, 8);
                    k = (k ^ u ^ 0xDE7) * 0x100000001B3ull;
                }
            if (knock) k = (k ^ 0x4B0) * 0x100000001B3ull;
            return k;
        };
        u64 key = key_of(S);
        std::shared_ptr<PatternCtx::FormTex> tex;
        // Group textures come in quarter-octave sizes; instances whose scales straddle a step would rebuild the
        // whole nested chain at both sizes. A cached neighbour is used instead when it is larger (sampled finer
        // than needed) or at most 3% short of the needed size.
        static const bool no_near = getenv("PARROCHA_NONEARTEX") != nullptr;
        if (big && !dev && !no_near && !pc_->form_tex.count(key)) {
            const int up = qsize(qstep + 1), dn = qstep > 0 ? qsize(qstep - 1) : 0;
            if (up <= 8192) {
                if (auto it = pc_->form_tex.find(key_of(up)); it != pc_->form_tex.end() && it->second->S == up) { S = up; key = key_of(up); }
            }
            if (!pc_->form_tex.count(key) && dn >= 64 && dn >= 0.97 * need) {
                if (auto it = pc_->form_tex.find(key_of(dn)); it != pc_->form_tex.end() && it->second->S == dn) { S = dn; key = key_of(dn); }
            }
        }
        static u64 cyc_build = 0, cyc_paint = 0, n_build = 0, n_paint = 0;
        static bool reg = [] { if (getenv("PARROCHA_OPPROF")) atexit([] { fprintf(stderr, "form_texture: build %llu x %.0fM cyc total, paint %llu x %.0fM cyc total\n", (unsigned long long)n_build, double(cyc_build) / 1e6, (unsigned long long)n_paint, double(cyc_paint) / 1e6); }); return true; }();
        (void)reg;
        u64 fc0 = cycles();
        if (auto it = pc_->form_tex.find(key); it != pc_->form_tex.end()) tex = it->second;
        else {
            n_build++;
            if (dev) pc_->dev_tex++;
            Canvas tc(S, S, true);
            tc.knockout = knock;
            double x0 = std::fmin(v[0], v[2]), x1 = std::fmax(v[0], v[2]);
            double y0 = std::fmin(v[1], v[3]), y1 = std::fmax(v[1], v[3]);
            double sx = S / (x1 - x0), sy = S / (y1 - y0);
            Mat m = dev ? G.ctm.then(Mat{1, 0, 0, 1, -dox, -doy}) : Mat{sx, 0, 0, -sy, -x0 * sx, y1 * sy};
            auto data = doc_.stream_data_shared(xo);  // decoded once: a form is often textured at several sizes or colours
            auto fres = doc_.get(xo, st_.intern("Resources"));
            if (data) {
                pc_->active.insert(id);
                pc_->depth++;
                const double ts0 = pc_->tex_scale;
                if (dev) pc_->tex_scale = 1;
                else if (big) pc_->tex_scale = lvl_os;
                if (big) pc_->group_tex++;
                Interp sub(doc_, tc, pc_, m);
                double bb[4] = {x0, y0, x1, y1};
                GState base = G;
                base.clip.reset();
                if (big) { base.fa = base.sa = 1; base.bm = 0; }
                (void)sub.run_tile(Bytes{data->data(), data->size()}, fres && fres->is(Kind::Dict) ? *fres : parent_res, m, bb,
                                   nullptr, &base);
                pc_->tex_scale = ts0;
                if (big) pc_->group_tex--;
                pc_->depth--;
                pc_->active.erase(id);
            }
            tc.flush();
            tex = std::make_shared<PatternCtx::FormTex>();
            tex->S = S;
            tex->rgba.resize(size_t(S) * size_t(S) * 4);  // uninitialised: every element is written below
            {
                const size_t np = size_t(S) * size_t(S);
                auto copy = [&](size_t i0, size_t i1) {
                    float *d = tex->rgba.data();
                    for (size_t i = i0; i < i1; i++) {
                        for (int k = 0; k < 3; k++) d[i * 4 + size_t(k)] = tc.rgb[i * 3 + size_t(k)];
                        d[i * 4 + 3] = tc.alpha[i];
                    }
                };
                const unsigned hw = cpu_count();
                if (np >= (size_t(1) << 18) && hw > 1) {
                    const int nb = int(std::min(hw, 16u)) * 2;
                    std::atomic<int> next{0};
                    Pool::get().parallel_for(int(std::min(hw, 16u)), [&](int) {
                        for (int k; (k = next.fetch_add(1)) < nb;) copy(np * size_t(k) / size_t(nb), np * size_t(k + 1) / size_t(nb));
                    });
                } else {
                    copy(0, np);
                }
            }
            pc_->form_tex[key] = tex;
            cyc_build += cycles() - fc0;
            if (op_prof_) fprintf(stderr, "form_texture build: form %llu S %d (device ext %.1f, big %d, depth %d) %.1fM cyc\n", (unsigned long long)id, S, ext, int(big), pc_->depth, double(cycles() - fc0) / 1e6);
        }
        u64 fc1 = cycles();
        n_paint++;
        struct PaintT { u64 c; u64 &acc; ~PaintT() { acc += cycles() - c; } } paint_t{fc1, cyc_paint};
        // Device → texture: inverse CTM (device → form space), then BBox → [0,S]².
        Mat inv;
        if (!G.ctm.invert(&inv)) return true;
        double x0 = std::fmin(v[0], v[2]), x1 = std::fmax(v[0], v[2]);
        double y0 = std::fmin(v[1], v[3]), y1 = std::fmax(v[1], v[3]);
        double sx = S / (x1 - x0), sy = S / (y1 - y0);
        Mat d2t = dev ? Mat{1, 0, 0, 1, -dox, -doy} : inv.then(Mat{sx, 0, 0, -sy, -x0 * sx, y1 * sy});
        path_.clear();
        path_.move({v[0], v[1]});
        path_.line({v[2], v[1]});
        path_.line({v[2], v[3]});
        path_.line({v[0], v[3]});
        path_.close();
        flatten(path_, G.ctm, tol(), scratch_);
        path_.clear();
        SpanMask mk = rasterize(scratch_, Rule::NonZero, cv_.w, cv_.h);
        const PatternCtx::FormTex &T = *tex;
        static const int tex_ns = [] { const char *e = getenv("PARROCHA_TEXNS"); return e ? std::atoi(e) : 2; }();
        static const bool tex_bil = getenv("PARROCHA_TEXBIL") != nullptr;
        // Group textures (and forms inside them) are resampled with a cubic (Catmull-Rom) where a pixel spans
        // fewer than 1.5 texels, and with n×n bilinear samples (n ≈ texels a pixel) where it spans more; a texture
        // in the device frame is copied (PARROCHA_NOTEXCUB=1: 2×2 nearest samples, as forms). Nearest samples of a
        // texture of about one texel a pixel move each texel by up to half a pixel: a blur that compounds through
        // every level of nested groups.
        static const bool tex_cub = getenv("PARROCHA_NOTEXCUB") == nullptr;
        const bool cub = tex_cub && (big || pc_->group_tex > 0);
        const double tps = std::sqrt(std::fabs(d2t.a * d2t.d - d2t.b * d2t.c));  // texels per device pixel
        const bool exact = d2t.a == 1 && d2t.b == 0 && d2t.c == 0 && d2t.d == 1 && d2t.e == std::floor(d2t.e) &&
                           d2t.f == std::floor(d2t.f) && std::fabs(d2t.e) < 1e9 && std::fabs(d2t.f) < 1e9;
        const int cub_n = tps < 1.5 ? 1 : std::max(2, int(tps + 0.5));
        auto shader_c = [L = T.S, tx = T.rgba.data(), e = d2t, exact, n = cub_n](int y, int xa, int xb, float *out) {
            typedef float v4f __attribute__((vector_size(16)));
            const size_t row = size_t(L) * 4;
            auto ld = [](const float *p) { v4f r; std::memcpy(&r, p, 16); return r; };
            auto st = [](float *o, v4f a) {
                // Cubic lobes overshoot: back to a valid premultiplied colour.
                const float al = std::clamp(a[3], 0.f, 1.f);
                o[0] = std::clamp(a[0], 0.f, al);
                o[1] = std::clamp(a[1], 0.f, al);
                o[2] = std::clamp(a[2], 0.f, al);
                o[3] = al;
            };
            if (exact) {
                const int u0 = int(e.e), v = y + int(e.f);
                for (int x = xa; x < xb; x++, out += 4) {
                    const int u = x + u0;
                    v4f a = {0, 0, 0, 0};
                    if (u >= 0 && u < L && v >= 0 && v < L) a = ld(tx + size_t(v) * row + size_t(u) * 4);
                    std::memcpy(out, &a, 16);
                }
                return;
            }
            // Integer part by truncation of a shifted positive value (no floor call): coordinates below -8 are
            // outside anyway.
            auto split = [](double u, int &i, float &f) {
                const double s = u + 8.0;
                i = int(s);
                f = float(s - i);
                i -= 8;
            };
            if (n == 1) {
                double u = e.a * (xa + 0.5) + e.c * (y + 0.5) + e.e - 0.5, v = e.b * (xa + 0.5) + e.d * (y + 0.5) + e.f - 0.5;
                for (int x = xa; x < xb; x++, out += 4, u += e.a, v += e.b) {
                    v4f acc = {0, 0, 0, 0};
                    if (!(u > -3 && v > -3 && u < L + 2 && v < L + 2)) { std::memcpy(out, &acc, 16); continue; }
                    int iu, iv;
                    float t, s2;
                    split(u, iu, t);
                    split(v, iv, s2);
                    iu--;
                    iv--;
                    const float wx[4] = {t * ((2 - t) * t - 1) * 0.5f, (t * t * (3 * t - 5) + 2) * 0.5f, t * ((4 - 3 * t) * t + 1) * 0.5f,
                                         t * t * (t - 1) * 0.5f};
                    const float wy[4] = {s2 * ((2 - s2) * s2 - 1) * 0.5f, (s2 * s2 * (3 * s2 - 5) + 2) * 0.5f,
                                         s2 * ((4 - 3 * s2) * s2 + 1) * 0.5f, s2 * s2 * (s2 - 1) * 0.5f};
                    if (iu >= 0 && iv >= 0 && iu + 3 < L && iv + 3 < L) {
                        const float *r = tx + size_t(iv) * row + size_t(iu) * 4;
                        for (int j = 0; j < 4; j++, r += row)
                            acc += (ld(r) * wx[0] + ld(r + 4) * wx[1] + ld(r + 8) * wx[2] + ld(r + 12) * wx[3]) * wy[j];
                    } else {
                        for (int j = 0; j < 4; j++) {
                            const int vv = iv + j;
                            if (vv < 0 || vv >= L) continue;
                            v4f h = {0, 0, 0, 0};
                            for (int i = 0; i < 4; i++)
                                if (iu + i >= 0 && iu + i < L) h += ld(tx + size_t(vv) * row + size_t(iu + i) * 4) * wx[i];
                            acc += h * wy[j];
                        }
                    }
                    st(out, acc);
                }
                return;
            }
            // n×n bilinear samples (at most 4×4), each stepped by the matrix's x column from pixel to pixel.
            const int nn = std::min(n, 4);
            const float inv = 1.f / float(nn * nn);
            double su[16], sv[16];
            for (int j = 0; j < nn; j++)
                for (int i = 0; i < nn; i++) {
                    const double px = xa + (i + 0.5) / nn, py = y + (j + 0.5) / nn;
                    su[j * nn + i] = e.a * px + e.c * py + e.e - 0.5;
                    sv[j * nn + i] = e.b * px + e.d * py + e.f - 0.5;
                }
            const int ns = nn * nn;
            for (int x = xa; x < xb; x++, out += 4) {
                v4f acc = {0, 0, 0, 0};
                for (int k = 0; k < ns; k++) {
                    const double u = su[k], v = sv[k];
                    su[k] += e.a;
                    sv[k] += e.b;
                    if (!(u > -2 && v > -2 && u < L + 1 && v < L + 1)) continue;
                    int iu, iv;
                    float t, s2;
                    split(u, iu, t);
                    split(v, iv, s2);
                    if (iu >= 0 && iv >= 0 && iu + 1 < L && iv + 1 < L) {
                        const float *r = tx + size_t(iv) * row + size_t(iu) * 4;
                        const v4f top = ld(r) + (ld(r + 4) - ld(r)) * t, bot = ld(r + row) + (ld(r + row + 4) - ld(r + row)) * t;
                        acc += top + (bot - top) * s2;
                    } else {
                        const float w[4] = {(1 - t) * (1 - s2), t * (1 - s2), (1 - t) * s2, t * s2};
                        for (int q = 0; q < 4; q++) {
                            const int uu = iu + (q & 1), vv = iv + (q >> 1);
                            if (uu >= 0 && uu < L && vv >= 0 && vv < L) acc += ld(tx + size_t(vv) * row + size_t(uu) * 4) * w[q];
                        }
                    }
                }
                acc *= inv;
                std::memcpy(out, &acc, 16);
            }
        };
        auto shader_n = [&](int y, int xa, int xb, float *out) {
            const int n = tex_ns;
            const int S1 = T.S - 1;
            const double S1d = double(S1);
            auto ix = [S1d](double v) { return int(v > 0 ? (v < S1d ? v : S1d) : 0.0); };
            for (int x = xa; x < xb; x++, out += 4) {
                float a[4] = {0, 0, 0, 0};
                for (int j = 0; j < n; j++)
                    for (int i = 0; i < n; i++) {
                        Pt q = d2t.apply({x + (i + 0.5) / n, y + (j + 0.5) / n});
                        if (tex_bil) {
                            double u = q.x - 0.5, v = q.y - 0.5;
                            double fu = std::floor(u), fv = std::floor(v);
                            int u0 = int(fu), v0 = int(fv);
                            float wu = float(u - fu), wv = float(v - fv);
                            for (int dj = 0; dj < 2; dj++)
                                for (int di = 0; di < 2; di++) {
                                    int uu = u0 + di, vv = v0 + dj;
                                    if (uu < 0 || vv < 0 || uu > S1 || vv > S1) continue;
                                    float w = (di ? wu : 1 - wu) * (dj ? wv : 1 - wv);
                                    const float *p = T.rgba.data() + (size_t(vv) * size_t(T.S) + size_t(uu)) * 4;
                                    for (int k = 0; k < 4; k++) a[k] += p[k] * w;
                                }
                            continue;
                        }
                        const float *p = T.rgba.data() + (size_t(ix(q.y)) * size_t(T.S) + size_t(ix(q.x))) * 4;
                        for (int k = 0; k < 4; k++) a[k] += p[k];
                    }
                for (int k = 0; k < 4; k++) out[k] = a[k] / float(n * n);
            }
        };
        auto shader = [&](int y, int xa, int xb, float *out) {
            if (cub) return shader_c(y, xa, xb, out);
            if (tex_ns != 2) return shader_n(y, xa, xb, out);
            // The 4 sample positions of pixel xa, stepped by the matrix's x column for each next pixel.
            Pt q[4];
            for (int j = 0; j < 2; j++)
                for (int i = 0; i < 2; i++) q[j * 2 + i] = d2t.apply({xa + 0.25 + 0.5 * i, y + 0.25 + 0.5 * j});
            const double ax = d2t.a, bx = d2t.b;
            const int S1 = T.S - 1;
            const double S1d = double(S1);
            const float *tex = T.rgba.data();
            for (int x = xa; x < xb; x++, out += 4) {
                float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                for (int k = 0; k < 4; k++) {
                    // clamp(int(floor(v)), 0, S1) as trunc of v clamped to [0, S1] (NaN → 0, as before).
                    auto ix = [S1d](double v) { return int(v > 0 ? (v < S1d ? v : S1d) : 0.0); };
                    int tx = ix(q[k].x), ty = ix(q[k].y);
                    const float *p = tex + (size_t(ty) * size_t(T.S) + size_t(tx)) * 4;
                    a0 += p[0]; a1 += p[1]; a2 += p[2]; a3 += p[3];
                    q[k].x += ax;
                    q[k].y += bx;
                }
                out[0] = a0 * 0.25f; out[1] = a1 * 0.25f; out[2] = a2 * 0.25f; out[3] = a3 * 0.25f;
            }
        };
        if (big) {
            sync_canvas();
            cv_.blend = G.bm;
            static const unsigned tex_ppt = [] { const char *e = getenv("PARROCHA_TEXPPT"); return e ? unsigned(std::atoi(e)) : 2048u; }();
            cv_.paint_shader(mk, shader, G.fa, G.clip.get(), cub ? tex_ppt : 16384u);
            cv_.blend = 0;
        } else {
            cv_.paint_shader(mk, shader, 1.f, G.clip.get());
        }
        return true;
    }

    Result<std::array<float, 4>> form_average(const Obj &xo, const double v[4], const Obj &parent_res) {
        u64 key = xo.u;
        auto it = pc_->form_avg.find(key);
        if (it != pc_->form_avg.end()) return it->second;
        std::array<float, 4> a{0, 0, 0, 0};
        if (pc_->depth < 64 && !pc_->active.count(key)) {
            constexpr int N = 16;
            Canvas tc(N, N, true);
            double x0 = std::fmin(v[0], v[2]), x1 = std::fmax(v[0], v[2]);
            double y0 = std::fmin(v[1], v[3]), y1 = std::fmax(v[1], v[3]);
            double sx = N / (x1 - x0), sy = N / (y1 - y0);
            Mat m{sx, 0, 0, -sy, -x0 * sx, y1 * sy};
            auto data = doc_.stream_data_shared(xo);
            TRY(fres, doc_.get(xo, st_.intern("Resources")));
            if (data) {
                pc_->active.insert(key);
                pc_->depth++;
                Interp sub(doc_, tc, pc_, m);
                double bb[4] = {x0, y0, x1, y1};
                auto r = sub.run_tile(Bytes{data->data(), data->size()}, fres.is(Kind::Dict) ? fres : parent_res, m, bb);
                pc_->depth--;
                pc_->active.erase(key);
                (void)r;  // a broken form averages what it drew
            }
            tc.flush();
            double acc[4] = {0, 0, 0, 0};
            for (int i = 0; i < N * N; i++) {
                for (int k = 0; k < 3; k++) acc[k] += tc.rgb[size_t(i) * 3 + size_t(k)];
                acc[3] += tc.alpha[size_t(i)];
            }
            for (int k = 0; k < 4; k++) a[size_t(k)] = float(acc[k] / (N * N));
        }
        pc_->form_avg[key] = a;
        return a;
    }

    // Image XObjects: 8-bit Gray/RGB/CMYK (ICCBased by N), Decode arrays. Point-sampled 4×4 per device pixel
    // like the reference. Large Flate images (no predictor) are inflated as a stream: samples are bucketed by
    // source row and filled as rows come out, so memory stays bounded whatever the image size.
    // xo: the image stream, or (inline images) a dictionary with full key names and the raw data in `inl`.
    // A mask image (/SMask, or a stencil /Mask) as 8-bit opacity per sample: an /SMask's gray value, or 255
    // where a stencil mask paints (its sample 0 after /Decode). Empty when it cannot be read.
    struct MaskImg { i64 w = 0, h = 0; std::vector<u8> a; };
    MaskImg decode_mask_image(const Obj &mo, bool stencil) {
        MaskImg out;
        auto num = [&](const char *k, i64 dflt) -> i64 {
            auto r = doc_.get(mo, st_.intern(k));
            return r && r->is(Kind::Int) ? r->i : dflt;
        };
        const i64 W = num("Width", 0), H = num("Height", 0), bpc = stencil ? 1 : num("BitsPerComponent", 8);
        if (!(bpc == 1 || bpc == 2 || bpc == 4 || bpc == 8 || bpc == 16) || W <= 0 || H <= 0 || W > (1 << 16) || H > (1 << 16)) return out;
        double dl = 0, dh = 1;
        if (auto dec = doc_.get(mo, st_.intern("Decode")); dec && dec->is(Kind::Array) && dec->a >= 2) {
            dl = st_.array(*dec)[0].num();
            dh = st_.array(*dec)[1].num();
        }
        const size_t srow = (size_t(W) * size_t(bpc) + 7) / 8;
        auto d = doc_.stream_data(mo, u64(srow) * u64(H) * 2 + 65536, true);
        if (!d) return out;
        const double mx = std::ldexp(1.0, int(bpc)) - 1;
        out.w = W;
        out.h = H;
        out.a.resize(size_t(W) * size_t(H));
        for (i64 r = 0; r < H; r++)
            for (i64 c = 0; c < W; c++) {
                const size_t bit = size_t(c) * size_t(bpc), at = size_t(r) * srow + bit / 8;
                u32 v = 0;
                if (bpc == 16) v = at + 1 < d->size() ? u32((*d)[at]) << 8 | (*d)[at + 1] : 0;
                else if (at < d->size()) v = ((*d)[at] >> (8 - int(bpc) - int(bit % 8))) & ((1u << bpc) - 1);
                const double x = dl + double(v) / mx * (dh - dl);
                out.a[size_t(r) * size_t(W) + size_t(c)] =
                    stencil ? (x < 0.5 ? 255 : 0) : u8(round_nonneg(float(std::clamp(x, 0.0, 1.0)) * 255));
            }
        return out;
    }

    Result<bool> draw_image(const Obj &xo, const Obj &res, const Bytes *inl = nullptr) {
        if (oc_hidden_) return true;
        flush_text();
        auto num = [&](const char *k, i64 dflt) -> i64 {
            auto r = doc_.get(xo, st_.intern(k));
            return r && r->is(Kind::Int) ? r->i : dflt;
        };
        i64 IW = num("Width", 0), IH = num("Height", 0), bpc = num("BitsPerComponent", 8);
        auto im = doc_.get(xo, st_.intern("ImageMask"));
        const bool mask = im && im->is(Kind::Bool) && im->i;
        if (mask) bpc = 1;
        // JPXDecode (ISO 32000-1 §7.4.9): decoded here, as the size, the colour space (when /ColorSpace is absent)
        // and the opacity (/SMaskInData) come from the JPEG 2000 data; /BitsPerComponent is ignored.
        bool is_jpx = false;
        std::vector<u8> jpx;  // its samples: ci.n 8-bit components per pixel
        MaskImg jpx_alpha;
        CSInfo ci;
        if (!mask) {
            auto sp = doc_.filter_specs(xo);
            is_jpx = sp && !sp->empty() && sp->back().name == n_JPXDecode;
            if (is_jpx) {
                TRY(cs, doc_.get(xo, st_.intern("ColorSpace")));
                const bool have_cs = cs.is(Kind::Name) || cs.is(Kind::Array);
                if (have_cs) { TRY(c, parse_cs(cs, res)); ci = c; }
                JpxOptions jo;
                jo.indexed = have_cs && ci.conv && ci.conv->k == ColorConv::Indexed;
                // Resolution levels finer than the device size need not be decoded.
                const Mat &M = g().ctm;
                const double dw = std::hypot(M.a, M.b), dh = std::hypot(M.c, M.d);
                if (dw >= 1 && dh >= 1 && dw < 1e6 && dh < 1e6) { jo.max_w = int(dw) + 1; jo.max_h = int(dh) + 1; }
                std::vector<u8> src;
                if (inl) {
                    std::vector<FilterSpec> s2(sp->begin(), sp->end() - 1);
                    auto d = decode_filters(*inl, s2, u64(256) << 20, false);
                    if (d) src = std::move(*d);
                } else if (auto d = doc_.jpx_source(xo, u64(256) << 20)) {
                    src = std::move(*d);
                }
                JpxInfo info;
                auto px = jpx_decode(Bytes{src.data(), src.size()}, u64(1) << 30, &info, jo);
                if (!px || info.width <= 0 || info.height <= 0 || info.ncolor < 1) { stats.skipped++; return true; }
                if (!have_cs) ci.n = info.ncolor == 1 || info.ncolor == 3 || info.ncolor == 4 ? info.ncolor : 1;
                if (ci.pattern || ci.n < 1 || ci.n > 8) { stats.skipped++; return true; }
                IW = info.width;
                IH = info.height;
                bpc = 8;
                // Exactly ci.n components per pixel: extra colour channels dropped, missing ones repeat the first.
                const size_t np = size_t(IW) * size_t(IH), sn = size_t(info.ncolor + (info.alpha ? 1 : 0)), dn = size_t(ci.n);
                jpx.resize(np * dn);
                for (size_t i = 0; i < np; i++)
                    for (size_t k = 0; k < dn; k++) jpx[i * dn + k] = (*px)[i * sn + (int(k) < info.ncolor ? k : 0)];
                TRY(smd, doc_.get(xo, st_.intern("SMaskInData")));
                if (info.alpha && smd.is(Kind::Int) && smd.i > 0) {
                    jpx_alpha.w = IW;
                    jpx_alpha.h = IH;
                    jpx_alpha.a.resize(np);
                    for (size_t i = 0; i < np; i++) jpx_alpha.a[i] = (*px)[i * sn + sn - 1];
                }
            }
        }
        if (!(bpc == 1 || bpc == 2 || bpc == 4 || bpc == 8 || bpc == 16) || IW <= 0 || IH <= 0 || IW > (1 << 20) ||
            IH > (1 << 20)) {
            stats.skipped++;
            return true;
        }
        if (!mask && !is_jpx) {
            TRY(cs, doc_.get(xo, st_.intern("ColorSpace")));
            if (cs.is(Kind::Name) || cs.is(Kind::Array)) { TRY(c, parse_cs(cs, res)); ci = c; }
        }
        if (!mask && (ci.pattern || ci.n < 1 || ci.n > 8 || (!ci.conv && ci.n != 1 && ci.n != 3 && ci.n != 4))) { stats.skipped++; return true; }
        const int ncs = mask ? 1 : ci.n;  // components per source sample
        double dl[8], dh[8];              // Decode ranges
        for (int k = 0; k < ncs; k++) {
            dl[k] = 0;
            dh[k] = ci.conv && ci.conv->k == ColorConv::Indexed ? std::ldexp(1.0, int(bpc)) - 1
                  : ci.conv && ci.conv->k == ColorConv::Lab ? (k == 0 ? 100 : 0) : 1;
            if (ci.conv && ci.conv->k == ColorConv::Lab && k > 0) { dl[k] = ci.conv->range[2 * (k - 1)]; dh[k] = ci.conv->range[2 * (k - 1) + 1]; }
        }
        {
            TRY(dec, doc_.get(xo, st_.intern("Decode")));
            if (dec.is(Kind::Array) && dec.a >= u32(2 * ncs)) {
                auto a = st_.array(dec);
                for (int k = 0; k < ncs; k++) { dl[k] = a[size_t(2 * k)].num(); dh[k] = a[size_t(2 * k + 1)].num(); }
            }
        }
        // Soft and explicit masks, and colour-key masking: an opacity byte per sample (RGBA below).
        MaskImg smi;
        std::vector<std::pair<u32, u32>> ckey;  // per component: masked when every sample is in its [min, max]
        if (!mask && !inl) {
            if (auto sm = doc_.get(xo, st_.intern("SMask")); sm && sm->is(Kind::Stream)) smi = decode_mask_image(*sm, false);
            else if (auto mk = doc_.get(xo, st_.intern("Mask")); mk && mk->is(Kind::Stream)) {
                // A mask image not flagged /ImageMask is read as a soft mask (its samples are opacity), as MuPDF
                // and PDFium read it (PARROCHA_NOMASKASSOFT=1: a stencil all the same).
                static const bool no_soft = getenv("PARROCHA_NOMASKASSOFT") != nullptr;
                auto imk = doc_.get(*mk, st_.intern("ImageMask"));
                const bool stencil = no_soft || (imk && imk->is(Kind::Bool) && imk->i);
                smi = decode_mask_image(*mk, stencil);
            }
            else if (mk && mk->is(Kind::Array) && mk->a >= u32(2 * ncs)) {
                auto a = st_.array(*mk);
                for (int k = 0; k < ncs; k++)
                    ckey.push_back({u32(std::max<i64>(0, a[size_t(2 * k)].is(Kind::Int) ? a[size_t(2 * k)].i : i64(a[size_t(2 * k)].num()))),
                                    u32(std::max<i64>(0, a[size_t(2 * k + 1)].is(Kind::Int) ? a[size_t(2 * k + 1)].i : i64(a[size_t(2 * k + 1)].num())))});
            }
            if (smi.a.empty() && !jpx_alpha.a.empty()) smi = std::move(jpx_alpha);
        }
        const bool has_alpha = !smi.a.empty() || !ckey.empty();
        // Fast path: 8-bit device samples, streamed. Everything else is decoded whole and expanded here to 8-bit
        // RGB (or, for stencil masks, 8-bit coverage; with a mask, RGB plus opacity), then sampled the same way.
        const bool direct = !mask && !ci.conv && bpc == 8 && !inl && !has_alpha && !doc_.encrypted() && !is_jpx;
        int nc = direct ? ci.n : mask ? 1 : has_alpha ? 4 : 3;
        float dlo[4] = {0, 0, 0, 0}, dsc[4] = {1, 1, 1, 1};
        if (direct)
            for (int k = 0; k < nc; k++) { dlo[k] = float(dl[k]); dsc[k] = float(dh[k] - dl[k]); }
        std::vector<u8> pre;  // expanded samples when !direct
        if (!direct) {
            const size_t srow = (size_t(IW) * size_t(ncs) * size_t(bpc) + 7) / 8;
            const u64 rawtot = u64(srow) * u64(IH);
            if (rawtot > (u64(256) << 20)) { stats.skipped++; return true; }
            std::vector<u8> data;
            if (is_jpx) {
                data = std::move(jpx);
            } else if (inl) {
                TRY(sp, doc_.filter_specs(xo));
                auto d = decode_filters(*inl, sp, rawtot * 2 + 65536, true);
                if (!d) { stats.skipped++; return true; }
                data = std::move(*d);
            } else {
                auto d = doc_.stream_data(xo, rawtot * 2 + 65536, true);
                if (!d) { stats.skipped++; return true; }
                data = std::move(*d);
            }
            pre.resize(size_t(IW) * size_t(IH) * size_t(nc));
            const double mx = std::ldexp(1.0, int(bpc)) - 1;
            for (i64 r = 0; r < IH; r++) {
                const size_t avail = data.size() > size_t(r) * srow ? data.size() - size_t(r) * srow : 0;
                const u8 *row = avail ? data.data() + size_t(r) * srow : nullptr;  // read only below avail
                auto sample = [&](size_t idx) -> u32 {
                    size_t bit = idx * size_t(bpc);
                    if (bit / 8 >= avail) return 0;
                    if (bpc == 8) return row[idx];
                    if (bpc == 16) return bit / 8 + 1 < avail ? u32(row[bit / 8]) << 8 | row[bit / 8 + 1] : 0;
                    return (row[bit / 8] >> (8 - int(bpc) - int(bit % 8))) & ((1u << bpc) - 1);
                };
                for (i64 c = 0; c < IW; c++) {
                    double v[8];
                    bool keyed = !ckey.empty();
                    for (int k = 0; k < ncs; k++) {
                        const u32 sv = sample(size_t(c) * size_t(ncs) + size_t(k));
                        if (keyed && !(sv >= ckey[size_t(k)].first && sv <= ckey[size_t(k)].second)) keyed = false;
                        v[k] = dl[k] + double(sv) / mx * (dh[k] - dl[k]);
                    }
                    u8 *o = pre.data() + (size_t(r) * size_t(IW) + size_t(c)) * size_t(nc);
                    if (mask) { o[0] = v[0] < 0.5 ? 255 : 0; continue; }  // sample 0 (after Decode) paints
                    if (has_alpha) {
                        u8 a = keyed ? 0 : 255;
                        if (!smi.a.empty()) {  // the mask covers the same unit square: its sample at this one's centre
                            const i64 mr = std::min(smi.h - 1, i64((double(r) + 0.5) * double(smi.h) / double(IH)));
                            const i64 mc = std::min(smi.w - 1, i64((double(c) + 0.5) * double(smi.w) / double(IW)));
                            a = smi.a[size_t(mr) * size_t(smi.w) + size_t(mc)];
                        }
                        o[3] = a;
                    }
                    float rgb[3];
                    if (ci.conv) ci.conv->rgb(v, rgb);
                    else to_rgb(v, ci.n, rgb);
                    for (int k = 0; k < 3; k++) o[k] = u8(round_nonneg(std::clamp(rgb[k], 0.f, 1.f) * 255));
                }
            }
            // A soft mask finer than its image (both cover the unit square): the image goes to the mask's grid,
            // each sample's colour by nearest and its own opacity, so the mask keeps its detail (text drawn as a
            // tiny image under a full-resolution mask). PARROCHA_NOSMASKRES=1: the mask at the image's grid.
            static const bool no_smres = getenv("PARROCHA_NOSMASKRES") != nullptr;
            if (!no_smres && has_alpha && !smi.a.empty() && nc == 4 && (smi.w > IW || smi.h > IH) &&
                u64(smi.w) * u64(smi.h) <= (u64(64) << 20)) {
                std::vector<u8> up(size_t(smi.w) * size_t(smi.h) * 4);
                for (i64 r = 0; r < smi.h; r++) {
                    const i64 sr = std::min(IH - 1, i64((double(r) + 0.5) * double(IH) / double(smi.h)));
                    for (i64 c = 0; c < smi.w; c++) {
                        const i64 sc = std::min(IW - 1, i64((double(c) + 0.5) * double(IW) / double(smi.w)));
                        const u8 *src = pre.data() + (size_t(sr) * size_t(IW) + size_t(sc)) * 4;
                        u8 *o = up.data() + (size_t(r) * size_t(smi.w) + size_t(c)) * 4;
                        o[0] = src[0]; o[1] = src[1]; o[2] = src[2];
                        o[3] = src[3] == 0 && !ckey.empty() ? 0 : smi.a[size_t(r) * size_t(smi.w) + size_t(c)];
                    }
                }
                pre = std::move(up);
                IW = smi.w;
                IH = smi.h;
            }
        }
        Mat inv;
        if (!g().ctm.invert(&inv)) return true;
        // Device window: the image's bounding box ∩ canvas ∩ clip bounds.
        double bx0 = 1e300, by0 = 1e300, bx1 = -1e300, by1 = -1e300;
        for (Pt q : {Pt{0, 0}, Pt{1, 0}, Pt{0, 1}, Pt{1, 1}}) {
            Pt d = g().ctm.apply(q);
            bx0 = std::min(bx0, d.x); by0 = std::min(by0, d.y); bx1 = std::max(bx1, d.x); by1 = std::max(by1, d.y);
        }
        // Clamped to the canvas before the conversion (far-off or NaN corners: an empty window).
        auto toi = [](double v, int lo, int hi) { return !(v > lo) ? lo : v >= hi ? hi : int(v); };
        int x0 = toi(std::floor(bx0), 0, cv_.w), y0 = toi(std::floor(by0), 0, cv_.h);
        int x1 = toi(std::ceil(bx1), 0, cv_.w), y1 = toi(std::ceil(by1), 0, cv_.h);
        const SpanMask *clip = g().clip.get();
        if (clip) { y0 = std::max(y0, clip->y0); y1 = std::min(y1, clip->y0 + clip->h); }
        if (x1 <= x0 || y1 <= y0) return true;
        int w = x1 - x0, h = y1 - y0;
        stats.images++;
        const bool trc = getenv("PARROCHA_TRAZA") != nullptr;
        auto clk = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        double ti0 = clk();
        // Exact box filter for large axis-aligned downscaled device images (gray or RGB, 8-bit, streamed): every
        // decoded byte goes into the device pixel(s) its sample overlaps, weighted by the overlapped fraction of the
        // sample (16-bit fixed point, so sums are integers: exact and independent of delivery order). Each sample
        // overlaps at most 2 pixels a way. Accumulated per output row under striped locks, from per-delivery
        // partial sums; no buffer of the source. Default (PARROCHA_NOIMGBOX=1: the 4×4 point sampler below, which
        // reads only the sampled bytes): on pdf-arena's gigapixel it costs ~0.2 s of 1.5 s (resolving every window
        // marker of the parallel inflate, ~15% of its output), for a difference to the reference of 0.000 instead
        // of 1.47 (point sampling: moiré); with the PNG-predictor image, 2.2 → 2.95 s and 2.35 → 0.000.
        static const bool img_box = getenv("PARROCHA_NOIMGBOX") == nullptr;
        if (img_box && direct && (nc == 1 || nc == 3) && u64(IW) * u64(nc) * u64(IH) > (u64(256) << 20) &&
            g().ctm.b == 0 && g().ctm.c == 0 && std::fabs(g().ctm.a) * 2 <= double(IW) && std::fabs(g().ctm.d) * 2 <= double(IH)) {
            auto sp = doc_.filter_specs(xo);
            const StreamInfo &si = st_.stream(xo);
            Bytes f = doc_.file();
            // PNG predictors (8-bit samples) too: rows undone as they stream (inflate_parallel_png), all of them.
            const bool bpng = sp && sp->size() == 1 && (*sp)[0].predictor >= 10 && (*sp)[0].predictor <= 15 && (*sp)[0].bpc == 8 &&
                              (*sp)[0].colors >= 1 && (*sp)[0].colors <= 32 && (*sp)[0].columns >= 1 && (*sp)[0].columns <= (1 << 24);
            if (sp && sp->size() == 1 && (*sp)[0].name == st_.intern("FlateDecode") && ((*sp)[0].predictor <= 1 || bpng) && si.offset < f.n) {
                const Mat &M = g().ctm;
                // Per source column (row): first device pixel (relative to the window, -1 / w when outside) and
                // the share (of 65536) of the sample in it; the rest goes to the next pixel.
                struct Cut { i32 p; u32 q; };
                auto cuts = [](i64 n, double scale, double off, int lo, int len) {
                    std::vector<Cut> v(static_cast<size_t>(n));
                    for (i64 i = 0; i < n; i++) {
                        double a = scale * double(i) / double(n) + off, b = scale * double(i + 1) / double(n) + off;
                        if (a > b) std::swap(a, b);
                        a -= lo; b -= lo;
                        double fp = std::floor(a);
                        u32 q = 65536;
                        if (fp + 1 < b) q = u32(std::lround((fp + 1 - a) / (b - a) * 65536.0));
                        i32 p = i32(std::clamp(fp, -2.0, double(len) + 1));
                        v[size_t(i)] = {p, q};
                    }
                    return v;
                };
                // Columns: u.x = c / IW → x = a·u.x + e. Rows: source row r spans u.y ∈ [1 − (r+1)/IH, 1 − r/IH].
                std::vector<Cut> cc = cuts(IW, M.a, M.e, x0, w);
                std::vector<Cut> rc = cuts(IH, -M.d, M.d + M.f, y0, h);
                // Weight sums per device column / row (for the average and the coverage).
                std::vector<u64> wx(size_t(w), 0), wy(size_t(h), 0);
                auto addw = [](std::vector<u64> &W, const Cut &k, int len) {
                    if (k.p >= 0 && k.p < len) W[size_t(k.p)] += k.q;
                    if (k.q < 65536 && k.p + 1 >= 0 && k.p + 1 < len) W[size_t(k.p + 1)] += 65536 - k.q;
                };
                for (const Cut &k : cc) addw(wx, k, w);
                for (const Cut &k : rc) addw(wy, k, h);
                std::vector<u64> accb(size_t(w) * size_t(h) * size_t(nc), 0);
                constexpr int NL = 256;
                std::vector<std::mutex> locks(NL);
                const size_t rowbytes = size_t(IW) * size_t(nc);
                // One source row's bytes [o0, o1) (offsets in the row): column sums into the pixels they touch.
                auto do_seg = [&](const Cut rk, size_t o0, size_t o1, auto &&get, std::vector<u64> &X) {
                    const bool in0 = rk.p >= 0 && rk.p < h, in1 = rk.q < 65536 && rk.p + 1 >= 0 && rk.p + 1 < h;
                    if (!in0 && !in1) return;
                    const i64 c0 = i64(o0 / size_t(nc)), c1 = i64((o1 - 1) / size_t(nc));
                    const int pa = std::max(0, std::min(cc[size_t(c0)].p, cc[size_t(c1)].p)), pb = std::min(w - 1, std::max(cc[size_t(c0)].p, cc[size_t(c1)].p) + 1);
                    if (pb < pa) return;
                    X.assign(size_t(pb - pa + 1) * size_t(nc), 0);
                    size_t o = o0;
                    while (o < o1) {
                        const i64 c = i64(o / size_t(nc));
                        const Cut k = cc[size_t(c)];
                        if (k.q == 65536) {
                            // A run of whole columns in pixel k.p: plain sums.
                            i64 ce = c + 1;
                            while (ce < IW && ce * nc < i64(o1) && cc[size_t(ce)].p == k.p && cc[size_t(ce)].q == 65536) ce++;
                            const size_t oe = std::min(o1, size_t(ce) * size_t(nc));
                            if (k.p >= pa && k.p <= pb) {
                                u64 *x = X.data() + size_t(k.p - pa) * size_t(nc);
                                if (nc == 1) {
                                    u64 s = 0;
                                    for (size_t j = o; j < oe; j++) s += get(j);
                                    x[0] += s << 16;
                                } else {
                                    u64 s[3] = {0, 0, 0};
                                    size_t j = o;
                                    int ch = int(j % 3);
                                    for (; j < oe && ch != 0; j++, ch = ch == 2 ? 0 : ch + 1) s[ch] += get(j);
                                    for (; j + 3 <= oe; j += 3) { s[0] += get(j); s[1] += get(j + 1); s[2] += get(j + 2); }
                                    for (; j < oe; j++, ch++) s[ch] += get(j);
                                    for (int q = 0; q < 3; q++) x[q] += s[q] << 16;
                                }
                            }
                            o = oe;
                        } else {
                            const size_t oe = std::min(o1, size_t(c + 1) * size_t(nc));
                            for (; o < oe; o++) {
                                const int ch = int(o % size_t(nc));
                                const u64 v = get(o);
                                if (k.p >= pa && k.p <= pb) X[size_t(k.p - pa) * size_t(nc) + size_t(ch)] += v * k.q;
                                if (k.p + 1 >= pa && k.p + 1 <= pb) X[size_t(k.p + 1 - pa) * size_t(nc) + size_t(ch)] += v * (65536 - k.q);
                            }
                        }
                    }
                    auto add_row = [&](int py, u64 wq) {
                        std::lock_guard<std::mutex> lk(locks[size_t(py) % NL]);
                        u64 *a = accb.data() + (size_t(py) * size_t(w) + size_t(pa)) * size_t(nc);
                        for (size_t i = 0; i < X.size(); i++) a[i] += X[i] * wq >> 16;
                    };
                    if (in0) add_row(rk.p, rk.q);
                    if (in1) add_row(rk.p + 1, 65536 - rk.q);
                };
                // Whole source rows (the rest of a band's rows, ~all of them) are summed column-wise per thread
                // into a row of u32 for the output row they fall in (vectorised: no per-byte bookkeeping), and
                // that row is reduced to pixels only when the thread moves to another output row, or at the end.
                struct BandAcc { int band = -1; size_t lo = SIZE_MAX, hi = 0; std::vector<u32> buf; std::vector<u64> X; };
                std::vector<std::unique_ptr<BandAcc>> bands;
                std::mutex bands_mu;
                static std::atomic<u64> box_gen{0};
                const u64 gen = ++box_gen;
                auto mine = [&]() -> BandAcc & {
                    static thread_local BandAcc *a = nullptr;
                    static thread_local u64 a_gen = 0;
                    if (a_gen != gen) {
                        auto n = std::make_unique<BandAcc>();
                        n->buf.assign(rowbytes, 0);
                        a = n.get();
                        a_gen = gen;
                        std::lock_guard<std::mutex> lk(bands_mu);
                        bands.push_back(std::move(n));
                    }
                    return *a;
                };
                auto flush = [&](BandAcc &A) {
                    if (A.band >= 0 && A.lo < A.hi) {
                        const u32 *b = A.buf.data();
                        do_seg(Cut{A.band, 65536}, A.lo, A.hi, [b](size_t o) -> u32 { return b[o]; }, A.X);
                        std::memset(A.buf.data() + A.lo, 0, (A.hi - A.lo) * sizeof(u32));
                    }
                    A.lo = SIZE_MAX;
                    A.hi = 0;
                };
                auto put = [&](u64 pos, size_t n, auto &&get, auto &&vadd) {
                    static thread_local std::vector<u64> X;
                    u64 end = pos + n;
                    for (i64 r = i64(pos / rowbytes); r < IH && u64(r) * rowbytes < end; r++) {
                        const u64 rb = u64(r) * rowbytes;
                        const size_t o0 = size_t(std::max(pos, rb) - rb), o1 = size_t(std::min<u64>(end, rb + rowbytes) - rb);
                        if (o1 <= o0) continue;
                        const Cut rk = rc[size_t(r)];
                        if (rk.q == 65536) {
                            if (rk.p < 0 || rk.p >= h) continue;
                            BandAcc &A = mine();
                            if (A.band != rk.p) { flush(A); A.band = rk.p; }
                            vadd(A.buf.data() + o0, size_t(rb + o0 - pos), o1 - o0);
                            A.lo = std::min(A.lo, o0);
                            A.hi = std::max(A.hi, o1);
                        } else {
                            do_seg(rk, o0, o1, [&](size_t o) -> u32 { return get(rb + o - pos); }, X);
                        }
                    }
                };
                std::function<void(u64, const u8 *, size_t)> deliver_b = [&](u64 pos, const u8 *p, size_t n) {
                    put(pos, n, [p](u64 k) -> u32 { return p[k]; }, [p](u32 *d, size_t at, size_t m) {
                        const u8 *q = p + at;
                        for (size_t i = 0; i < m; i++) d[i] += q[i];
                    });
                };
                std::function<void(u64, const u16 *, size_t, const u8 *)> deliver_b16 = [&](u64 pos, const u16 *p, size_t n, const u8 *win) {
#if defined(__AVX2__)
                    // The window, padded for 4-byte gathers (markers index at most 32767 bytes into it).
                    static thread_local std::vector<u8> wpad;
                    wpad.resize(32768 + 4);
                    std::memcpy(wpad.data(), win, 32768);
                    const int *wp = reinterpret_cast<const int *>(wpad.data());
#endif
                    put(pos, n, [p, win](u64 k) -> u32 { const u16 v = p[k]; return v < 256 ? v : win[v - 256]; }, [&, p, win](u32 *d, size_t at, size_t m) {
                        const u16 *q = p + at;
                        size_t i = 0;
#if defined(__AVX2__)
                        const __m256i hi8 = _mm256_set1_epi16(short(0xFF00)), c255 = _mm256_set1_epi32(255), c256 = _mm256_set1_epi32(256),
                                      cff = _mm256_set1_epi32(0xFF);
                        auto resolve = [&](__m256i v32) {  // markers (≥ 256) to their window byte
                            const __m256i mk = _mm256_cmpgt_epi32(v32, c255);
                            const __m256i idx = _mm256_and_si256(_mm256_sub_epi32(v32, c256), mk);
                            const __m256i gb = _mm256_and_si256(_mm256_i32gather_epi32(wp, idx, 1), cff);
                            return _mm256_blendv_epi8(v32, gb, mk);
                        };
                        for (; i + 16 <= m; i += 16) {
                            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q + i));
                            __m256i lo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(v)), hi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(v, 1));
                            if (!_mm256_testz_si256(v, hi8)) {  // a window reference among them
                                lo = resolve(lo);
                                hi = resolve(hi);
                            }
                            __m256i *o = reinterpret_cast<__m256i *>(d + i);
                            _mm256_storeu_si256(o, _mm256_add_epi32(_mm256_loadu_si256(o), lo));
                            _mm256_storeu_si256(o + 1, _mm256_add_epi32(_mm256_loadu_si256(o + 1), hi));
                        }
#endif
                        for (; i < m; i++) d[i] += q[i] < 256 ? q[i] : win[q[i] - 256];
                    });
                };
                Bytes raw = f.sub(size_t(si.offset), size_t(std::min<u64>(si.length, f.n - si.offset)));
                unsigned nt = std::max(1u, std::min(64u, cpu_count()));
                const size_t prow = bpng ? size_t((*sp)[0].colors) * size_t((*sp)[0].columns) : 0, pbpp = bpng ? size_t((*sp)[0].colors) : 0;
                bool ok = !getenv("PARROCHA_NOPINFLATE") &&
                          (bpng ? inflate_parallel_png(raw, nt, prow, pbpp, deliver_b, true, u64(256) << 20)
                                : inflate_parallel(raw, nt, deliver_b, nullptr, true, nullptr, 0, &deliver_b16));
                if (!ok) {
                    for (auto &a : bands) { a->band = -1; a->lo = SIZE_MAX; a->hi = 0; std::fill(a->buf.begin(), a->buf.end(), 0); }
                    std::fill(accb.begin(), accb.end(), 0);
                    if (bpng) {
                        inflate_png_seq(raw, prow, pbpp, deliver_b);
                    } else {
                        u64 pos = 0;
                        std::function<void(const u8 *, size_t)> sink = [&](const u8 *p, size_t n) { deliver_b(pos, p, n); pos += n; };
                        inflate(raw, 0, 0, &sink);
                    }
                }
                for (auto &a : bands) flush(*a);
                if (trc) fprintf(stderr, "image %lldx%lld: box-filtered (parallel %d) at %.3fs\n", (long long)IW, (long long)IH, int(ok), clk() - ti0);
                // Average, Decode, to RGB. Pixels the image covers whole are drawn as an image; the ones on its
                // edge, as a mask with their coverage (so they mix with what is under them, like the box filter).
                const double fx = double(IW) / std::fabs(M.a) * 65536.0, fy = double(IH) / std::fabs(M.d) * 65536.0;
                std::vector<float> img(size_t(w) * size_t(h) * 3);
                std::vector<u8> valid(size_t(w) * size_t(h));
                SpanMask edge;
                edge.y0 = y0;
                edge.h = h;
                edge.row.resize(size_t(h) + 1);
                for (int py = 0; py < h; py++) {
                    edge.row[size_t(py)] = u32(edge.spans.size());
                    for (int px = 0; px < w; px++) {
                        const size_t i = size_t(py) * size_t(w) + size_t(px);
                        const double W = double(wx[size_t(px)]) * double(wy[size_t(py)]);
                        const double cov = W / (fx * fy);
                        valid[i] = cov > 0.9999;
                        if (cov <= 1e-6) continue;
                        if (!valid[i]) edge.spans.push_back({x0 + px, x0 + px + 1, float(cov)});
                        float v[3];
                        for (int k = 0; k < nc; k++) v[k] = dlo[k] + dsc[k] * float(double(accb[i * size_t(nc) + size_t(k)]) * 65536.0 / W / 255.0);
                        if (nc == 1) v[1] = v[2] = v[0];
                        for (int k = 0; k < 3; k++) img[i * 3 + size_t(k)] = v[k];
                    }
                }
                edge.row[size_t(h)] = u32(edge.spans.size());
                cv_.blend = g().bm;
                cv_.img_alpha = g().fa;
                cv_.paint_image(x0, y0, w, h, img.data(), valid.data(), clip);
                if (!edge.spans.empty()) {
                    auto shader = [&](int y, int xa, int xb, float *out) {
                        for (int x = xa; x < xb; x++, out += 4) {
                            const float *c = img.data() + (size_t(y - y0) * size_t(w) + size_t(x - x0)) * 3;
                            out[0] = c[0]; out[1] = c[1]; out[2] = c[2]; out[3] = 1;
                        }
                    };
                    cv_.paint_shader(edge, shader, g().fa, clip);
                }
                cv_.blend = 0;
                cv_.img_alpha = 1;
                return true;
            }
        }
        // Samples: source (row, col) for each of the 16 sub-positions of every pixel, bucketed by row.
        const size_t npx = size_t(w) * size_t(h);
        std::vector<u32> cnt(size_t(IH) + 1, 0);
        // Uninitialised: the fill pass writes every entry, so its threads fault the pages in (zeroing ~100 MB on
        // this thread first cost gigapixel ~25 ms).
        std::vector<u32, NoInitAlloc<u32>> scol, spix;
        auto sample_rc = [&](int px, int py, int k, i64 *row, i64 *col) {
            Pt u = inv.apply({px + (k % 4 + 0.5) / 4.0, py + (k / 4 + 0.5) / 4.0});
            if (!(u.x >= 0 && u.x < 1 && u.y > 0 && u.y <= 1)) return false;
            *col = std::min<i64>(IW - 1, i64(u.x * double(IW)));
            *row = std::min<i64>(IH - 1, i64((1 - u.y) * double(IH)));
            return true;
        };
        // Two passes over the device rows, split statically across threads (deterministic order): count per
        // (thread, source row), prefix in (row, thread) order, then fill. Afterwards tc[t][r] is the end of
        // thread t's samples in row r (they start where thread t - 1's end, or at cnt[r]).
        const int NT = int(std::max(1u, std::min({32u, cpu_count(), unsigned(h)})));
        std::vector<std::vector<u32>> tc(static_cast<size_t>(NT));
        auto rows_of = [&](int t, int *a0, int *a1) {
            *a0 = y0 + int(i64(h) * t / NT);
            *a1 = y0 + int(i64(h) * (t + 1) / NT);
        };
        {
            Pool::get().parallel_for(NT, [&](int t) {
                std::vector<u32> &c = tc[size_t(t)];
                c.assign(size_t(IH), 0);
                int a0, a1;
                rows_of(t, &a0, &a1);
                for (int py = a0; py < a1; py++)
                    for (int px = x0; px < x1; px++)
                        for (int k = 0; k < 16; k++) {
                            i64 r, cc;
                            if (sample_rc(px, py, k, &r, &cc)) c[size_t(r)]++;
                        }
            });
            // cnt[r] = start of row r; tc[t][r] becomes thread t's write cursor inside row r.
            u32 run = 0;
            for (size_t r = 0; r < size_t(IH); r++) {
                cnt[r] = run;
                for (int t = 0; t < NT; t++) {
                    u32 n = tc[size_t(t)][r];
                    tc[size_t(t)][r] = run;
                    run += n;
                }
            }
            cnt[size_t(IH)] = run;
            scol.resize(run);
            spix.resize(run);
            Pool::get().parallel_for(NT, [&](int t) {
                std::vector<u32> &fp = tc[size_t(t)];
                int a0, a1;
                rows_of(t, &a0, &a1);
                for (int py = a0; py < a1; py++)
                    for (int px = x0; px < x1; px++)
                        for (int k = 0; k < 16; k++) {
                            i64 r, cc;
                            if (!sample_rc(px, py, k, &r, &cc)) continue;
                            u32 at = fp[size_t(r)]++;
                            scol[at] = u32(cc);
                            spix[at] = u32(size_t(py - y0) * size_t(w) + size_t(px - x0));
                        }
            });
        }
        const size_t rowbytes = size_t(IW) * size_t(nc);
        if (trc) fprintf(stderr, "image %lldx%lld: %zu samples bucketed in %.3fs\n", (long long)IW, (long long)IH, scol.size(), clk() - ti0);
        // Each sample owns nc byte slots: deliveries (possibly concurrent, any order, any split) copy the
        // bytes of the samples they cover. No shared accumulation, so no races.
        std::vector<u8, NoInitAlloc<u8>> sbytes(scol.size() * size_t(nc));
        Pool::get().parallel_for(NT, [&](int t) {
            const size_t a = sbytes.size() * size_t(t) / size_t(NT), b = sbytes.size() * size_t(t + 1) / size_t(NT);
            std::memset(sbytes.data() + a, 0, b - a);
        });
        // get(k): byte pos + k of the decoded stream.
        auto put = [&](u64 pos, size_t n, auto &&get) {
            if (!n) return;
            u64 end = pos + n;
            i64 r0 = i64(pos / rowbytes), r1 = std::min<i64>(IH - 1, i64((end - 1) / rowbytes));
            for (i64 r = r0; r <= r1; r++) {
                u32 i0 = cnt[size_t(r)], i1 = cnt[size_t(r) + 1];
                if (i0 == i1) continue;
                u64 rb = u64(r) * rowbytes;
                bool whole = rb >= pos && rb + rowbytes <= end;
                for (u32 i = i0; i < i1; i++) {
                    u64 b0 = rb + u64(scol[i]) * u64(nc);
                    u8 *dst = sbytes.data() + size_t(i) * size_t(nc);
                    if (whole || (b0 >= pos && b0 + u64(nc) <= end)) {
                        for (int k = 0; k < nc; k++) dst[k] = get(b0 - pos + u64(k));
                    } else {
                        for (int k = 0; k < nc; k++)
                            if (b0 + u64(k) >= pos && b0 + u64(k) < end) dst[k] = get(b0 + u64(k) - pos);
                    }
                }
            }
        };
        auto deliver = [&](u64 pos, const u8 *p, size_t n) { put(pos, n, [p](u64 k) { return p[k]; }); };
        // Parallel inflate's marker form, read in place: only the sampled bytes are ever resolved (a few % of a
        // huge image), instead of converting every wanted 64 KiB piece to bytes first.
        std::function<void(u64, const u16 *, size_t, const u8 *)> deliver16 = [&](u64 pos, const u16 *p, size_t n, const u8 *win) {
            put(pos, n, [p, win](u64 k) { const u16 v = p[k]; return v < 256 ? u8(v) : win[v - 256]; });
        };
        const u64 total = u64(rowbytes) * u64(IH);
        if (!direct) {
            deliver(0, pre.data(), pre.size());
        } else if (total > (u64(256) << 20)) {
            auto sp = doc_.filter_specs(xo);
            bool streamed = false;
            // PNG predictors (8-bit samples): rows are undone as they come out, zone by zone (inflate_parallel_png).
            const FilterSpec *png = sp && sp->size() == 1 && (*sp)[0].name == st_.intern("FlateDecode") && (*sp)[0].predictor >= 10 &&
                                            (*sp)[0].predictor <= 15 && (*sp)[0].bpc == 8 && (*sp)[0].colors >= 1 && (*sp)[0].colors <= 32 &&
                                            (*sp)[0].columns >= 1 && (*sp)[0].columns <= (1 << 24)
                                        ? &(*sp)[0]
                                        : nullptr;
            if (png) {
                const StreamInfo &si = st_.stream(xo);
                Bytes f = doc_.file();
                if (si.offset < f.n) {
                    Bytes raw = f.sub(size_t(si.offset), size_t(std::min<u64>(si.length, f.n - si.offset)));
                    unsigned nt = std::max(1u, std::min(64u, cpu_count()));
                    const size_t prow = size_t(png->colors) * size_t(png->columns), pbpp = size_t(png->colors);
                    // Rows that all use the row above wait in memory until the zones ahead are done; past this
                    // much, the stream is decoded again on one thread.
                    // Rows with no sample are left undone unless a sampled row below needs them.
                    std::function<bool(u64, u64)> need = [&](u64 pos, u64 n) {
                        i64 r0 = i64(pos / rowbytes), r1 = std::min<i64>(IH - 1, i64((pos + n - 1) / rowbytes));
                        return r0 < IH && cnt[size_t(r1) + 1] > cnt[size_t(r0)];
                    };
                    streamed = !getenv("PARROCHA_NOPINFLATE") &&
                               inflate_parallel_png(raw, nt, prow, pbpp, deliver, true, u64(256) << 20, &need);
                    if (getenv("PARROCHA_TRAZA")) fprintf(stderr, "image: parallel inflate+png %s at %.3fs\n", streamed ? "yes" : "no", clk() - ti0);
                    if (!streamed) {
                        inflate_png_seq(raw, prow, pbpp, deliver);
                        streamed = true;
                    }
                }
            }
            if (!png && sp && sp->size() == 1 && (*sp)[0].name == st_.intern("FlateDecode") && (*sp)[0].predictor <= 1) {
                const StreamInfo &si = st_.stream(xo);
                Bytes f = doc_.file();
                if (si.offset < f.n) {
                    Bytes raw = f.sub(size_t(si.offset), size_t(std::min<u64>(si.length, f.n - si.offset)));
                    unsigned nt = std::max(1u, std::min(64u, cpu_count()));
                    // Pieces that touch no sampled row are never resolved.
                    std::function<bool(u64, u64)> want = [&](u64 pos, u64 n) {
                        i64 r0 = i64(pos / rowbytes), r1 = std::min<i64>(IH - 1, i64((pos + n - 1) / rowbytes));
                        return r0 < IH && cnt[size_t(r1) + 1] > cnt[size_t(r0)];
                    };
                    streamed = !getenv("PARROCHA_NOPINFLATE") && inflate_parallel(raw, nt, deliver, want, true, nullptr, 0, &deliver16);
                    if (getenv("PARROCHA_TRAZA")) fprintf(stderr, "image: parallel inflate %s at %.3fs\n", streamed ? "yes" : "no", clk() - ti0);
                    if (!streamed) {
                        u64 pos = 0;
                        std::function<void(const u8 *, size_t)> sink = [&](const u8 *p, size_t n) {
                            deliver(pos, p, n);
                            pos += n;
                        };
                        inflate(raw, 0, 0, &sink);
                        streamed = true;
                    }
                }
            }
            if (!streamed) { stats.skipped++; return true; }
        } else {
            // Budget: predictor rows carry a tag byte, so allow some slack; only `total` bytes are used.
            auto data = doc_.stream_data(xo, total + u64(IH) * 8 + 65536, true);
            if (!data) { stats.skipped++; return true; }
            deliver(0, data->data(), std::min<size_t>(data->size(), size_t(total)));
        }
        if (trc) fprintf(stderr, "image: decoded+sampled at %.3fs\n", clk() - ti0);
        if (mask) {
            // Stencil: coverage = painting samples / 16, in the current fill colour.
            std::vector<float> cov(npx, 0.f);
            for (size_t i = 0; i < scol.size(); i++) cov[spix[i]] += sbytes[i] * (1.f / (255.f * 16.f));
            if (g().fill_pattern) {  // a stencil filled with a pattern: its coverage as a mask
                if (g().fill_pat.is(Kind::Null)) { stats.skipped++; return true; }
                SpanMask pm;
                pm.y0 = y0;
                pm.h = h;
                pm.row.resize(size_t(h) + 1);
                for (int r = 0; r < h; r++) {
                    pm.row[size_t(r)] = u32(pm.spans.size());
                    const float *cr = cov.data() + size_t(r) * size_t(w);
                    for (int c = 0; c < w;) {
                        const float a = std::min(1.f, cr[c]);
                        int e = c + 1;
                        while (e < w && std::min(1.f, cr[e]) == a) e++;
                        if (a > 0) pm.spans.push_back({x0 + c, x0 + e, a});
                        c = e;
                    }
                }
                pm.row[size_t(h)] = u32(pm.spans.size());
                if (!paint_pattern(pm, g().fill_pat, g().fa, g().fill_pcol)) stats.skipped++;
                return true;
            }
            const float fc[3] = {g().fill[0], g().fill[1], g().fill[2]};
            SpanMask m;
            m.y0 = y0;
            m.h = h;
            m.row.resize(size_t(h) + 1);
            for (int r = 0; r < h; r++) {
                m.row[size_t(r)] = u32(m.spans.size());
                m.spans.push_back({x0, x1, 1.f});
            }
            m.row[size_t(h)] = u32(m.spans.size());
            auto shader = [&](int y, int xa, int xb, float *out) {
                for (int x = xa; x < xb; x++, out += 4) {
                    float a = std::min(1.f, cov[size_t(y - y0) * size_t(w) + size_t(x - x0)]);
                    out[0] = fc[0] * a; out[1] = fc[1] * a; out[2] = fc[2] * a; out[3] = a;
                }
            };
            cv_.paint_shader(m, shader, g().fa, clip);
            return true;
        }
        if (has_alpha) {
            // Premultiplied average of the 16 sample positions (a missing sample is transparent).
            std::vector<float> rgba(npx * 4, 0.f);
            for (size_t i = 0; i < scol.size(); i++) {
                const u8 *pz = sbytes.data() + i * 4;
                const float a = pz[3] * (1.f / 255.f);
                float *o = rgba.data() + size_t(spix[i]) * 4;
                for (int k = 0; k < 3; k++) o[k] += a * (pz[k] * (1.f / 255.f));
                o[3] += a;
            }
            SpanMask m;
            m.y0 = y0;
            m.h = h;
            m.row.resize(size_t(h) + 1);
            for (int r = 0; r < h; r++) {
                m.row[size_t(r)] = u32(m.spans.size());
                m.spans.push_back({x0, x1, 1.f});
            }
            m.row[size_t(h)] = u32(m.spans.size());
            auto shader = [&](int y, int xa, int xb, float *out) {
                for (int x = xa; x < xb; x++, out += 4) {
                    const float *p = rgba.data() + (size_t(y - y0) * size_t(w) + size_t(x - x0)) * 4;
                    for (int k = 0; k < 4; k++) out[k] = std::min(1.f, p[k] * (1.f / 16.f));
                }
            };
            cv_.blend = g().bm;
            cv_.paint_shader(m, shader, g().fa, clip);
            cv_.blend = 0;
            return true;
        }
        // Per pixel: average of its samples. Thread t takes the device rows whose samples it bucketed: their
        // samples are exactly its sub-range of every source row, visited in the same order as one pass over all
        // samples, so each pixel sums the same values in the same order (identical floats), with no races.
        std::vector<float> acc(npx * 3, 0.f);
        std::vector<u8> nsm(npx, 0);
        std::vector<float> img(npx * 3);
        std::vector<u8> valid(npx);
        static const bool avg_serial = getenv("PARROCHA_NOPARAVG") != nullptr;  // the same bands, one after another
        auto average = [&](int t) {
            for (size_t r = 0; r < size_t(IH); r++) {
                const u32 i0 = t ? tc[size_t(t) - 1][r] : cnt[r], i1 = tc[size_t(t)][r];
                for (size_t i = i0; i < i1; i++) {
                    const u8 *pz = sbytes.data() + i * size_t(nc);
                    float v[4];
                    for (int k = 0; k < nc; k++) v[k] = dlo[k] + dsc[k] * (float(pz[k]) * (1.f / 255.f));
                    float rgb[3];
                    if (nc == 1) rgb[0] = rgb[1] = rgb[2] = v[0];
                    else if (nc == 3) { rgb[0] = v[0]; rgb[1] = v[1]; rgb[2] = v[2]; }
                    else { double c4[4] = {v[0], v[1], v[2], v[3]}; cmyk_rgb(c4, rgb); }
                    float *a = acc.data() + size_t(spix[i]) * 3;
                    a[0] += rgb[0]; a[1] += rgb[1]; a[2] += rgb[2];
                    nsm[spix[i]]++;
                }
            }
            int a0, a1;
            rows_of(t, &a0, &a1);
            for (size_t i = size_t(a0 - y0) * size_t(w); i < size_t(a1 - y0) * size_t(w); i++) {
                if (!nsm[i]) continue;
                float inv_n = 1.f / float(nsm[i]);
                img[i * 3] = acc[i * 3] * inv_n;
                img[i * 3 + 1] = acc[i * 3 + 1] * inv_n;
                img[i * 3 + 2] = acc[i * 3 + 2] * inv_n;
                valid[i] = nsm[i] >= 8;
            }
        };
        if (avg_serial)
            for (int t = 0; t < NT; t++) average(t);
        else
            Pool::get().parallel_for(NT, average);
        if (trc) fprintf(stderr, "image: averaged at %.3fs\n", clk() - ti0);
        cv_.blend = g().bm;
        cv_.img_alpha = g().fa;
        cv_.paint_image(x0, y0, w, h, img.data(), valid.data(), clip);
        if (trc) fprintf(stderr, "image: painted at %.3fs\n", clk() - ti0);
        cv_.blend = 0;
        cv_.img_alpha = 1;
        return true;
    }

    Result<bool> do_xobject(const Obj &res, Bytes name, u32 depth) {
        if (oc_hidden_) return true;
        auto ro = resource(res, "XObject", name);
        if (!ro || !ro->is(Kind::Stream)) return true;
        return draw_xobject(*ro, res, depth);
    }

    // The page's annotations, after its content: each one's normal appearance (/AP /N, or its /AS state) as a
    // form placed by Algorithm 8.1 (the transformed /BBox fitted to /Rect). Hidden and NoView ones are not drawn.
    Result<bool> draw_annotations(const PageInfo &pg, const Mat &base, const Obj &res) {
        TRY(ann, doc_.get(pg.page, st_.intern("Annots")));
        if (!ann.is(Kind::Array)) return true;
        const std::vector<Obj> list = arr(ann);
        for (size_t i = 0; i < list.size() && i < 100000; i++) {
            auto a = doc_.resolve(list[i]);
            if (!a || !a->is(Kind::Dict)) continue;
            auto f = doc_.get(*a, st_.intern("F"));
            const i64 flags = f && f->is(Kind::Int) ? f->i : 0;
            if (flags & (2 | 32)) continue;  // Hidden, NoView
            if (static const bool no_aoc = getenv("PARROCHA_NOXOBJOC") != nullptr; !no_aoc)
                if (Obj oc = st_.get(*a, st_.intern("OC")); !oc.is(Kind::Null) && oc_ref_off(oc)) continue;  // hidden OC
            auto sub = doc_.get(*a, st_.intern("Subtype"));
            if (sub && sub->is(Kind::Name) && st_.name_str(sub->a) == "Popup") continue;
            auto ap = doc_.get(*a, st_.intern("AP"));
            if (!ap || !ap->is(Kind::Dict)) continue;
            auto n = doc_.get(*ap, st_.intern("N"));
            if (!n) continue;
            Obj form = *n;
            if (form.is(Kind::Dict)) {  // appearance states: the one named by /AS
                auto as = doc_.get(*a, st_.intern("AS"));
                if (!as || !as->is(Kind::Name)) continue;
                auto st = doc_.get(form, as->a);
                if (!st || !st->is(Kind::Stream)) continue;
                form = *st;
            }
            if (!form.is(Kind::Stream)) continue;
            auto rect = doc_.get(*a, st_.intern("Rect"));
            auto bbo = doc_.get(form, st_.intern("BBox"));
            if (!rect || !rect->is(Kind::Array) || rect->a != 4 || !bbo || !bbo->is(Kind::Array) || bbo->a != 4) continue;
            double r[4], b[4];
            for (int k = 0; k < 4; k++) { r[k] = rnum(st_.array(*rect)[size_t(k)]); b[k] = rnum(st_.array(*bbo)[size_t(k)]); }
            Mat fm;
            if (auto mo = doc_.get(form, st_.intern("Matrix")); mo && mo->is(Kind::Array) && mo->a == 6) {
                auto v = st_.array(*mo);
                fm = {v[0].num(), v[1].num(), v[2].num(), v[3].num(), v[4].num(), v[5].num()};
            }
            Rect tb = Rect::none();
            for (Pt c : {Pt{b[0], b[1]}, Pt{b[2], b[1]}, Pt{b[0], b[3]}, Pt{b[2], b[3]}}) tb.add(fm.apply(c));
            const double rx0 = std::min(r[0], r[2]), rx1 = std::max(r[0], r[2]), ry0 = std::min(r[1], r[3]), ry1 = std::max(r[1], r[3]);
            if (!(tb.x1 > tb.x0) || !(tb.y1 > tb.y0)) continue;
            const double sx = (rx1 - rx0) / (tb.x1 - tb.x0), sy = (ry1 - ry0) / (tb.y1 - tb.y0);
            const Mat A{sx, 0, 0, sy, rx0 - tb.x0 * sx, ry0 - tb.y0 * sy};
            GState gst;
            gst.ctm = A.then(base);
            gs_.push_back(gst);
            auto rr = draw_xobject(form, res, 1);
            gs_.pop_back();
            flush_text();
            if (!rr) continue;
        }
        return true;
    }

    Result<bool> draw_xobject(const Obj &xo0, const Obj &res, u32 depth) {
        Obj xo = xo0;
        // An XObject in a hidden optional content group draws nothing (§8.11.3.3; PARROCHA_NOXOBJOC=1: drawn).
        static const bool no_xoc = getenv("PARROCHA_NOXOBJOC") != nullptr;
        if (!no_xoc) {
            Obj oc = st_.get(xo, st_.intern("OC"));
            if (!oc.is(Kind::Null) && oc_ref_off(oc)) return true;
        }
        Obj sub = st_.get(xo, st_.intern("Subtype"));
        if (sub.is(Kind::Name) && st_.name_str(sub.a) == "Image") {
            if (g().psm) TRYV(materialize_smask(nullptr));
            return draw_image(xo, res);
        }
        if (!sub.is(Kind::Name) || st_.name_str(sub.a) != "Form") {
            stats.skipped++;
            return true;
        }
        if (depth >= 64) return fail(Err::Budget, "form nesting too deep");
        // Cycle guard: identify the form by its stream index in the store.
        i64 id = i64(xo.u);
        if (!form_stack_.insert(id).second) return true;  // a form drawing itself: draw nothing more
        stats.forms++;
        GState saved = g();
        gs_.push_back(saved);
        Obj mo = st_.get(xo, st_.intern("Matrix"));
        TRY(mr, doc_.resolve(mo));
        if (mr.is(Kind::Array) && mr.a == 6) {
            const std::vector<Obj> a = arr(mr);
            double v[6];
            bool ok = true;
            for (int i = 0; i < 6; i++) {
                TRY(x, doc_.resolve(a[size_t(i)]));
                if (!x.is_num()) ok = false;
                v[i] = x.num();
            }
            if (ok) g().ctm = Mat{v[0], v[1], v[2], v[3], v[4], v[5]}.then(g().ctm);
        }
        TRY(bb, doc_.get(xo, st_.intern("BBox")));
        if (g().psm && !(bb.is(Kind::Array) && bb.a == 4)) TRYV(materialize_smask(nullptr));
        if (bb.is(Kind::Array) && bb.a == 4) {
            auto a = st_.array(bb);
            double v[4];
            for (int i = 0; i < 4; i++) v[i] = rnum(a[size_t(i)]);
            // Device bounds of the BBox: forms entirely off the canvas or the clip draw nothing (exact cull).
            Rect dr = Rect::none();
            for (Pt c : {Pt{v[0], v[1]}, Pt{v[2], v[1]}, Pt{v[2], v[3]}, Pt{v[0], v[3]}}) dr.add(g().ctm.apply(c));
            if (g().psm) {  // the form paints inside its BBox: the soft mask there, for this form only
                const Rect rg{std::floor(dr.x0) - 2, std::floor(dr.y0) - 2, std::ceil(dr.x1) + 2, std::ceil(dr.y1) + 2};
                if (std::isfinite(rg.x0) && std::isfinite(rg.x1) && std::isfinite(rg.y0) && std::isfinite(rg.y1)) TRYV(materialize_smask(&rg));
            }
            Rect lim{0, 0, double(cv_.w), double(cv_.h)};
            if (const SpanMask *cl = g().clip.get()) {
                lim.y0 = std::fmax(lim.y0, cl->y0);
                lim.y1 = std::fmin(lim.y1, cl->y0 + cl->h);
                if (cl->empty()) lim.y1 = lim.y0;
            }
            if (!(dr.x1 > lim.x0 && dr.x0 < lim.x1 && dr.y1 > lim.y0 && dr.y0 < lim.y1)) {
                gs_.pop_back();
                form_stack_.erase(id);
                return true;
            }
            // LOD: a form under 4 device pixels is drawn as its average colour over its BBox. The average is
            // rendered once per form object at 16 px (recursively, so nested forms cost linear, not exponential).
            if (std::fmax(dr.x1 - dr.x0, dr.y1 - dr.y0) < 4.0 && v[2] != v[0] && v[3] != v[1]) {
                auto avg = form_average(xo, v, res);
                if (avg && (*avg)[3] > 0.f) {
                    path_.clear();
                    path_.move({v[0], v[1]});
                    path_.line({v[2], v[1]});
                    path_.line({v[2], v[3]});
                    path_.line({v[0], v[3]});
                    path_.close();
                    flatten(path_, g().ctm, tol(), scratch_);
                    float col[3] = {(*avg)[0] / (*avg)[3], (*avg)[1] / (*avg)[3], (*avg)[2] / (*avg)[3]};
                    paint_polys(scratch_, Rule::NonZero, col, (*avg)[3] * g().fa);
                    path_.clear();
                }
                gs_.pop_back();
                form_stack_.erase(id);
                return true;
            }
            static const bool no_tex = getenv("PARROCHA_NOFORMTEX") != nullptr;
            bool tgroup = false, isolated = false, knock = false;
            if (Obj gr = st_.get(xo, st_.intern("Group")); true) {
                auto grd = doc_.resolve(gr);
                if (grd && grd->is(Kind::Dict)) {
                    Obj sv = st_.get(*grd, st_.intern("S"));
                    tgroup = sv.is(Kind::Name) && st_.name_str(sv.a) == "Transparency";
                    auto io = doc_.get(*grd, st_.intern("I"));
                    auto ko = doc_.get(*grd, st_.intern("K"));
                    isolated = io && io->is(Kind::Bool) && io->i;
                    knock = ko && ko->is(Kind::Bool) && ko->i;
                }
            }
            // A non-isolated group (the default) composites its elements with its backdrop. Its texture (an
            // isolated rendering) gives the same pixels only when every blend inside is Normal: with another
            // blend mode, and nothing to apply to the group as a whole, its elements are painted in place.
            // A plain form (no group) blends its elements with the backdrop too: the same check
            // (PARROCHA_NOPLAINBM=1: a plain form is textured whatever its blend modes, as before).
            static const bool no_plain_bm = getenv("PARROCHA_NOPLAINBM") != nullptr;
            bool in_place = false;
            if ((tgroup && !isolated && !knock && g().bm == 0 && g().fa >= 1.f && g().sa >= 1.f) || (!tgroup && !no_plain_bm)) {
                auto fr = doc_.get(xo, st_.intern("Resources"));
                // A form without /Resources uses the ones it is drawn with (as `run` does below).
                const Obj rs = fr && fr->is(Kind::Dict) ? *fr : res;
                auto eg = rs.is(Kind::Dict) ? doc_.get(rs, st_.intern("ExtGState")) : Result<Obj>(Obj::null());
                if (eg && eg->is(Kind::Dict))
                    for (const DictEntry &e : dict_copy(*eg)) {
                        auto gsd = doc_.resolve(e.val);
                        if (!gsd || !gsd->is(Kind::Dict)) continue;
                        auto bm = doc_.get(*gsd, st_.intern("BM"));
                        Obj b0 = bm && bm->is(Kind::Array) && bm->a > 0 ? st_.array(*bm)[0] : bm ? *bm : Obj::null();
                        if (b0.is(Kind::Name) && st_.name_str(b0.a) != "Normal" && st_.name_str(b0.a) != "Compatible") in_place = true;
                    }
            }
            if (!no_tex && !in_place && v[2] != v[0] && v[3] != v[1] && form_texture(xo, v, res, dr, tgroup, knock)) {
                gs_.pop_back();
                form_stack_.erase(id);
                return true;
            }
            path_.clear();
            path_.move({v[0], v[1]});
            path_.line({v[2], v[1]});
            path_.line({v[2], v[3]});
            path_.line({v[0], v[3]});
            path_.close();
            pending_clip_ = 0;
            end_path();
        }
        TRY(fres, doc_.get(xo, st_.intern("Resources")));
        auto data = doc_.stream_data_shared(xo);
        Result<bool> r = true;
        // Patterns used in a form map to the form's space as painted by Do (ISO 32000-1 §8.7.3.1).
        const Mat pb = pat_base_;
        pat_base_ = g().ctm;
        if (data) r = run(Bytes{data->data(), data->size()}, fres.is(Kind::Dict) ? fres : res, depth + 1);
        pat_base_ = pb;
        // A path or a W the form leaves unpainted ends with it: it does not clip or fill what the caller draws
        // next (PDFium and PDFKit drop it). PARROCHA_NOFORMPATHEND=1: it carries on, as before.
        static const bool no_fpe = getenv("PARROCHA_NOFORMPATHEND") != nullptr;
        if (!no_fpe) path_.clear(), pending_clip_ = -1;
        gs_.pop_back();
        form_stack_.erase(id);
        return r;
    }

    // Operators that paint nothing and leave the clip alone: a pending soft mask waits through them (Do builds
    // the part under the form's BBox itself).
    static bool smask_waits(u32 opc) {
        switch (opc) {
        case opcode("m"): case opcode("l"): case opcode("c"): case opcode("v"): case opcode("y"): case opcode("h"):
        case opcode("re"): case opcode("q"): case opcode("Q"): case opcode("cm"): case opcode("g"): case opcode("G"):
        case opcode("rg"): case opcode("RG"): case opcode("k"): case opcode("K"): case opcode("w"): case opcode("J"):
        case opcode("j"): case opcode("M"): case opcode("d"): case opcode("i"): case opcode("ri"): case opcode("BMC"):
        case opcode("BDC"): case opcode("EMC"): case opcode("MP"): case opcode("DP"): case opcode("cs"): case opcode("CS"):
        case opcode("sc"): case opcode("SC"): case opcode("scn"): case opcode("SCN"): case opcode("gs"): case opcode("Do"):
            return true;
        default: return false;
        }
    }
    // Operators that never touch the canvas themselves, or only through the deferred paths.
    static bool painter_safe(u32 opc) {
        switch (opc) {
        case opcode("m"): case opcode("l"): case opcode("c"): case opcode("v"): case opcode("y"): case opcode("h"):
        case opcode("re"): case opcode("f"): case opcode("F"): case opcode("f*"): case opcode("S"): case opcode("s"):
        case opcode("B"): case opcode("B*"): case opcode("b"): case opcode("b*"): case opcode("n"): case opcode("W"):
        case opcode("W*"): case opcode("q"): case opcode("Q"): case opcode("cm"): case opcode("g"): case opcode("G"):
        case opcode("rg"): case opcode("RG"): case opcode("k"): case opcode("K"): case opcode("w"): case opcode("J"):
        case opcode("j"): case opcode("M"): case opcode("d"): case opcode("i"): case opcode("ri"): case opcode("BT"):
        case opcode("ET"): case opcode("Tf"): case opcode("Td"): case opcode("TD"): case opcode("Tm"):
        case opcode("T*"): case opcode("Tc"): case opcode("Tw"): case opcode("Tz"): case opcode("TL"):
        case opcode("Ts"): case opcode("Tr"): case opcode("Tj"): case opcode("TJ"): case opcode("'"):
        case opcode("\""): case opcode("BMC"): case opcode("BDC"): case opcode("EMC"): case opcode("MP"):
        case opcode("DP"): case opcode("cs"): case opcode("CS"): case opcode("sc"): case opcode("SC"):
        case opcode("scn"): case opcode("SCN"):
            return true;
        default: return false;
        }
    }
    struct TJItem { bool is_str; double n; std::string s; };
    void begin_text() {
        tm_ = tlm_ = Mat{};
        tm_pend_ = false;
        text_clip_ = Polys{};
        text_clip_on_ = false;
    }
    // Tf with its name and size.
    Result<bool> select_font(const Obj &res, Bytes name, double size) {
        g().tfs = size;
        // Labels re-select the same font over and over: the last answer, for the same resources and name.
        const auto nm = name.sv();
        if (tf_memo_.font && tf_memo_.u == res.u && tf_memo_.a == res.a && tf_memo_.kind == res.kind && tf_memo_.name == nm) {
            g().font = tf_memo_.font;
            return true;
        }
        std::string key = cs_key(res, nm);
        if (auto it = font_cache_.find(key); it != font_cache_.end()) g().font = it->second;
        else {
            TRY(fd, resource(res, "Font", name));
            if (fd.is(Kind::Dict)) { TRY(fe, load_font(fd)); g().font = fe; }
            else g().font = nullptr;
            font_cache_.emplace(std::move(key), g().font);
        }
        if (g().font && nm.size() <= 32) tf_memo_ = {res.u, res.a, res.kind, std::string(nm), g().font};
        return true;
    }
    void show_tj(const std::vector<TJItem> &tj) {
        for (const auto &it : tj) {
            if (it.is_str) show_text(it.s);
            // Vertical writing: the number moves the text down the column (PARROCHA_NOVERTTJ=1: across).
            else if (g().font && g().font->cid && g().font->vertical && !no_vert_tj_)
                tm_settle(), tm_ = Mat{1, 0, 0, 1, 0, -it.n / 1000 * g().tfs}.then(tm_);
            else tm_settle(), tm_ = Mat{1, 0, 0, 1, -it.n / 1000 * g().tfs * g().th, 0}.then(tm_);
        }
    }
    // A PathOps token from the pipe: the path operators the run loop would apply, with the same calls (none of
    // them touches the canvas or the graphics state).
    [[gnu::noinline]] void path_run(const TokenPipe &pipe, const Token &t) {
        const TokenPipe::PathRun &pr = pipe.path_run(t);
        const u8 *o = pipe.path_ops(pr);
        const double *v = pipe.path_nums(pr);
        for (u32 j = 0; j < pr.nop; j++) {
            switch (o[j]) {
            case TokenPipe::PM: path_.move({v[0], v[1]}); v += 2; break;
            case TokenPipe::PL: path_.line({v[0], v[1]}); v += 2; break;
            case TokenPipe::PC: path_.cubic({v[0], v[1]}, {v[2], v[3]}, {v[4], v[5]}); v += 6; break;
            case TokenPipe::PV: path_.cubic(path_.cur, {v[0], v[1]}, {v[2], v[3]}); v += 4; break;
            case TokenPipe::PY: path_.cubic({v[0], v[1]}, {v[2], v[3]}, {v[2], v[3]}); v += 4; break;
            case TokenPipe::PH: path_.close(); break;
            default: {
                const double x = v[0], y = v[1], w = v[2], h = v[3];
                v += 4;
                path_.move({x, y});
                path_.line({x + w, y});
                path_.line({x + w, y + h});
                path_.line({x, y + h});
                path_.close();
                break;
            }
            }
        }
        stats.ops += pr.nop;
    }
    // The same inside an array or after many leftover operands: each operator exactly as run() would take its
    // numbers (into the array, or onto the operand stack up to maxop) and then apply it.
    [[gnu::noinline]] void path_run_plain(const TokenPipe &pipe, const Token &t, double *num, int &nn, int maxop, bool in_arr,
                                          std::vector<double> &arr, std::vector<TJItem> &tj) {
        const TokenPipe::PathRun &pr = pipe.path_run(t);
        const u8 *o = pipe.path_ops(pr);
        const double *v = pipe.path_nums(pr);
        for (u32 j = 0; j < pr.nop; j++) {
            const int k = TokenPipe::path_arity[o[j]];
            for (int i = 0; i < k; i++) {
                if (in_arr) {
                    arr.push_back(v[i]);
                    tj.push_back({false, v[i], {}});
                } else if (nn < maxop) num[nn++] = v[i];
            }
            v += k;
            auto arg = [&](int i, int count) { return num[nn - count + i]; };
            switch (o[j]) {
            case TokenPipe::PM: if (nn >= 2) path_.move({arg(0, 2), arg(1, 2)}); break;
            case TokenPipe::PL: if (nn >= 2) path_.line({arg(0, 2), arg(1, 2)}); break;
            case TokenPipe::PC:
                if (nn >= 6) path_.cubic({arg(0, 6), arg(1, 6)}, {arg(2, 6), arg(3, 6)}, {arg(4, 6), arg(5, 6)});
                break;
            case TokenPipe::PV: if (nn >= 4) path_.cubic(path_.cur, {arg(0, 4), arg(1, 4)}, {arg(2, 4), arg(3, 4)}); break;
            case TokenPipe::PY: if (nn >= 4) path_.cubic({arg(0, 4), arg(1, 4)}, {arg(2, 4), arg(3, 4)}, {arg(2, 4), arg(3, 4)}); break;
            case TokenPipe::PH: path_.close(); break;
            default:
                if (nn >= 4) {
                    const double x = arg(0, 4), y = arg(1, 4), w = arg(2, 4), h = arg(3, 4);
                    path_.move({x, y});
                    path_.line({x + w, y});
                    path_.line({x + w, y + h});
                    path_.line({x, y + h});
                    path_.close();
                }
                break;
            }
            stats.ops++;
            nn = 0;
        }
    }
    Result<bool> run(Bytes content, const Obj &res, u32 depth) {
        // The resources in force, for what is drawn from inside without its own (Type 3 glyphs).
        struct ResGuard { Obj &slot; Obj saved; ~ResGuard() { slot = saved; } } res_guard{run_res_, run_res_};
        run_res_ = res;
        Lexer lx(content);
        const bool fed = feed_ && depth == 0 && content.p == feed_->buf;
        size_t q_base = gs_.size();  // (before the dot scan: the q it applies are this content's)
        // A page of stray dots: scanned in parallel up to where it stops being one; the rest goes on below.
        const u64 from = fed ? dots_stream(content, res, q_base) : 0;
        if (from) lx.seek(size_t(from));
        // Large page content: lexed ahead on helper threads (the interpreter only consumes tokens).
        std::unique_ptr<TokenPipe> pipe;
        if (depth == 0 && (fed || content.n >= (size_t(8) << 20)) && !getenv("PARROCHA_NOPIPE")) {
            TokenPipe::Avail av;
            if (fed) {
                Feed *f = feed_.get();
                av = [f](u64 upto) -> u64 {
                    std::unique_lock<std::mutex> lk(f->mu);
                    f->cv.wait(lk, [&] { return f->done || f->avail >= upto || f->cancel; });
                    return f->done ? f->final_n : f->avail;  // less than upto only when cancelled (run() is over)
                };
            } else {
                const u64 n = content.n;
                av = [n](u64) -> u64 { return n; };
            }
            // Runs of path operators come fused (PathOps), except where operators are checked one by one. The
            // interpreter then consumes faster, and a fourth lexing thread keeps up with it (abismo -4%).
            static const bool no_pathrun = getenv("PARROCHA_NOPATHRUN") != nullptr;
            const bool fuse = !no_pathrun && !nested_ && !rec_ && !op_prof_;
            unsigned nt = unsigned(std::clamp(getenv("PARROCHA_PIPE_THREADS") ? atoi(getenv("PARROCHA_PIPE_THREADS")) : fuse ? 4 : 3, 1, 16));
            pipe = std::make_unique<TokenPipe>(content, std::move(av), nt, size_t(512) << 10, from, fuse);
            if (!painter_ && !nested_ && !getenv("PARROCHA_NOPAINTER")) start_painter();
        }
        struct PainterStop {
            Interp *in;
            bool on;
            ~PainterStop() { if (on) in->stop_painter(); }
        } painter_stop{this, painter_ != nullptr && depth == 0};
        constexpr int MAXOP = 64;
        double num[MAXOP];
        Token names[MAXOP];
        int nn = 0, nnames = 0;
        std::vector<double> arr;
        std::vector<TJItem> tj;
        std::string str;
        bool in_arr = false;
        for (;;) {
            u64 lc0 = op_prof_ ? cycles() : 0;
            Token t;
            if (pipe) {
                t = pipe->next();
                if (fed) feed_release(pipe->pos());
            } else {
                if (fed) feed_wait(lx, false);
                t = lx.next();
            }
            if (op_prof_) lex_cyc_ += cycles() - lc0;
            if (t.t == Tok::End) break;
            switch (t.t) {
            case Tok::Int:
            case Tok::Real:
                if (in_arr) {
                    arr.push_back(t.t == Tok::Int ? double(t.i) : t.r);
                    tj.push_back({false, arr.back(), {}});
                } else if (nn < MAXOP) num[nn++] = t.t == Tok::Int ? double(t.i) : t.r;
                continue;
            case Tok::Name:
                if (nnames < MAXOP) names[nnames++] = t;
                continue;
            case Tok::ArrayOpen: in_arr = true; arr.clear(); tj.clear(); continue;
            case Tok::String:
            case Tok::HexString: {
                std::string d = t.t == Tok::String ? decode_literal_string(t.text) : decode_hex_string(t.text);
                if (in_arr) tj.push_back({true, 0, std::move(d)});
                else str = std::move(d);
                continue;
            }
            case Tok::ArrayClose: in_arr = false; continue;
            case Tok::OpNums: {  // the pipe's run of numbers and the keyword after them: as if read one by one
                const double *v = pipe->nums(t);
                const int k = int(TokenPipe::nums_count(t));
                if (in_arr) {
                    for (int j = 0; j < k; j++) {
                        arr.push_back(v[j]);
                        tj.push_back({false, v[j], {}});
                    }
                } else {
                    const int m = std::min(k, MAXOP - nn);
                    std::memcpy(num + nn, v, size_t(m) * sizeof(double));
                    nn += m;
                }
                t.t = Tok::Keyword;
                break;
            }
            case Tok::TextBlock: {
                // BT /F s Tf (Tm | Td) (Tj | TJ) ET from the pipe, applied here at once: the same calls as its
                // tokens one by one. Inside an array, or with a soft mask waiting, its tokens come one by one.
                if (in_arr || g().psm) continue;
                const size_t n = size_t(t.i);
                const Token &tf = pipe->ahead(2), &tmt = pipe->ahead(3), &shw = pipe->ahead(n - 2);
                stats.ops += 5;
                begin_text();
                TRYV(select_font(res, pipe->ahead(1).text, pipe->nums(tf)[0]));
                const double *v = pipe->nums(tmt);
                if (tmt.text.p[1] == 'm') tlm_ = Mat{v[0], v[1], v[2], v[3], v[4], v[5]};
                else tlm_ = Mat{1, 0, 0, 1, v[0], v[1]}.then(tlm_);
                tm_ = tlm_;
                tm_pend_ = false;
                if (shw.text.p[1] == 'j') {
                    const Token &st = pipe->ahead(4);
                    str = st.t == Tok::String ? decode_literal_string(st.text) : decode_hex_string(st.text);
                    show_text(str);
                } else {
                    arr.clear();
                    tj.clear();
                    for (size_t k = 5; k + 3 < n; k++) {
                        const Token &it = pipe->ahead(k);
                        if (it.t == Tok::Int || it.t == Tok::Real) {
                            arr.push_back(it.t == Tok::Int ? double(it.i) : it.r);
                            tj.push_back({false, arr.back(), {}});
                        } else {
                            tj.push_back({true, 0, it.t == Tok::String ? decode_literal_string(it.text) : decode_hex_string(it.text)});
                        }
                    }
                    show_tj(tj);
                }
                end_text_object();
                nn = 0;
                nnames = 0;
                pipe->skip(n);
                continue;
            }
            case Tok::PathOps:
                // Operands left over (fewer than MAXOP - 6) are dropped by the first operator, as they would be.
                if (!in_arr && nn <= MAXOP - 6) path_run(*pipe, t);
                else path_run_plain(*pipe, t, num, nn, MAXOP, in_arr, arr, tj);
                nn = 0;
                nnames = 0;
                continue;
            case Tok::Keyword: break;
            default: continue;  // strings, dicts: operands of ops we do not draw yet
            }
            stats.ops++;
            auto op = t.text.sv();
            if (op_prof_) {
                // Cycles from one operator to the next, charged to the earlier one (includes lexing its successor's
                // operands, so a rough split).
                u64 now = cycles();
                if (!prof_prev_.empty()) { auto &e = prof_[prof_prev_]; e.first += now - prof_t_; e.second++; }
                prof_prev_.assign(op);
                prof_t_ = now;
            }
            if (nested_) {
                static const std::unordered_set<std::string_view> ok_ops = {
                    "q", "m", "l", "c", "v", "y", "h", "re", "W", "W*", "n", "f", "F", "f*", "cm", "g", "rg", "k",
                    "cs", "sc", "scn", "w", "J", "j", "M", "d", "i", "ri",
                    // A Q that keeps the clip (checked below) and marked content (hidden fills paint nothing).
                    "Q", "BMC", "BDC", "EMC"};
                if (nested_abort_ || !ok_ops.count(op)) {
                    if (!nested_abort_ && getenv("PARROCHA_TRAZA")) fprintf(stderr, "nested clips: abort at operator %.*s\n", int(op.size()), op.data());
                    nested_abort_ = true;
                    return fail(Err::Unsupported, "nested clips: outside the model");
                }
            }
            if (rec_) {
                static const std::unordered_set<std::string_view> rec_ops = {
                    "q", "Q", "m", "l", "c", "v", "y", "h", "re", "n", "f", "F", "f*", "S", "s", "B", "B*", "b", "b*",
                    "cm", "g", "G", "rg", "RG", "k", "K", "cs", "CS", "sc", "SC", "scn", "SCN", "w", "J", "j", "M",
                    "d", "i", "ri"};
                if (rec_bad_ || !rec_ops.count(op)) {
                    rec_bad_ = true;
                    return fail(Err::Unsupported, "pattern sampler: outside the model");
                }
            }
            const u32 opc = op.size() <= 3 ? opcode_rt(op) : 0xFFFFFFFFu;
            if (g().psm && !smask_waits(opc)) TRYV(materialize_smask(nullptr));
            if (painter_ && !painter_safe(opc)) sync_canvas();
            auto arg = [&](int i, int count) { return nn >= count ? num[nn - count + i] : 0.0; };
            bool ok_args = true;
            auto need = [&](int c) { ok_args = nn >= c; return ok_args; };
            // ' and " are text operators, handled with the others below.
            if (op.size() == 1 && op[0] != '\'' && op[0] != '"') {
                switch (op[0]) {
                case 'q':
                    if (gs_.size() < 4096) gs_.push_back(g());
                    break;
                case 'Q':
                    if (nested_ && gs_.size() > q_base && gs_.size() >= 2 && gs_[gs_.size() - 2].nested_clips != g().nested_clips) {
                        nested_abort_ = true;
                        return fail(Err::Unsupported, "nested clips: Q restores a wider clip");
                    }
                    if (gs_.size() > q_base) gs_.pop_back();
                    break;
                case 'm': if (need(2)) path_.move({arg(0, 2), arg(1, 2)}); break;
                case 'l': if (need(2)) path_.line({arg(0, 2), arg(1, 2)}); break;
                case 'c':
                    if (need(6)) path_.cubic({arg(0, 6), arg(1, 6)}, {arg(2, 6), arg(3, 6)}, {arg(4, 6), arg(5, 6)});
                    break;
                case 'v':
                    if (need(4)) path_.cubic(path_.cur, {arg(0, 4), arg(1, 4)}, {arg(2, 4), arg(3, 4)});
                    break;
                case 'y':
                    if (need(4)) path_.cubic({arg(0, 4), arg(1, 4)}, {arg(2, 4), arg(3, 4)}, {arg(2, 4), arg(3, 4)});
                    break;
                case 'h': path_.close(); break;
                case 'S': stroke(); end_path(); break;
                case 's': path_.close(); stroke(); end_path(); break;
                case 'f': case 'F': fill(Rule::NonZero); end_path(); break;
                case 'B': fill_stroke(Rule::NonZero); end_path(); break;
                case 'b': path_.close(); fill_stroke(Rule::NonZero); end_path(); break;
                case 'n': end_path(); break;
                case 'W': pending_clip_ = 0; break;
                case 'w': if (need(1)) g().ss.width = std::fabs(arg(0, 1)); break;
                case 'J': if (need(1)) g().ss.cap = std::clamp(int(arg(0, 1)), 0, 2); break;
                case 'j': if (need(1)) g().ss.join = std::clamp(int(arg(0, 1)), 0, 2); break;
                case 'M': if (need(1)) g().ss.miter = arg(0, 1); break;
                case 'd':
                    g().ss.dash = arr;
                    if (nn >= 1) g().ss.phase = arg(0, 1);
                    for (double x : g().ss.dash) if (!(x >= 0) || !std::isfinite(x)) { g().ss.dash.clear(); break; }
                    break;
                case 'g': if (need(1)) device_color(false, 1, num, nn); break;
                case 'G': if (need(1)) device_color(true, 1, num, nn); break;
                case 'k': if (need(4)) device_color(false, 4, num, nn); break;
                case 'K': if (need(4)) device_color(true, 4, num, nn); break;
                case 'i': break;
                default: stats.skipped++; break;
                }
            } else if (opc == opcode("re")) {
                if (need(4)) {
                    double x = arg(0, 4), y = arg(1, 4), w = arg(2, 4), h = arg(3, 4);
                    path_.move({x, y});
                    path_.line({x + w, y});
                    path_.line({x + w, y + h});
                    path_.line({x, y + h});
                    path_.close();
                }
            } else if (opc == opcode("cm")) {
                if (need(6)) {
                    Mat m{arg(0, 6), arg(1, 6), arg(2, 6), arg(3, 6), arg(4, 6), arg(5, 6)};
                    Mat r = m.then(g().ctm);
                    if (r.finite()) g().ctm = r;
                }
            } else if (opc == opcode("f*")) { fill(Rule::EvenOdd); end_path(); }
            else if (opc == opcode("B*")) { fill_stroke(Rule::EvenOdd); end_path(); }
            else if (opc == opcode("b*")) { path_.close(); fill_stroke(Rule::EvenOdd); end_path(); }
            else if (opc == opcode("W*")) pending_clip_ = 1;
            else if (opc == opcode("rg")) { if (need(3)) device_color(false, 3, num, nn); }
            else if (opc == opcode("RG")) { if (need(3)) device_color(true, 3, num, nn); }
            else if (opc == opcode("cs") || opc == opcode("CS")) {
                if (nnames > 0) TRYV(set_colorspace(opc == opcode("CS"), names[nnames - 1].text, res));
            } else if (opc == opcode("sc") || opc == opcode("scn")) {
                if (g().col_locked) {
                } else if (g().fill_pattern && nnames > 0) {
                    TRY(po, resource(res, "Pattern", names[nnames - 1].text));
                    g().fill_pat = po;
                    pattern_color(g().fill_pcol, g().fill_un, g().fill_uconv.get(), num, nn);
                } else if (nn > 0) set_color(false, num, nn);
            } else if (opc == opcode("SC") || opc == opcode("SCN")) {
                if (g().col_locked) {
                } else if (g().stroke_pattern && nnames > 0) {
                    TRY(po, resource(res, "Pattern", names[nnames - 1].text));
                    g().stroke_pat = po;
                    pattern_color(g().stroke_pcol, g().stroke_un, g().stroke_uconv.get(), num, nn);
                } else if (nn > 0) set_color(true, num, nn);
            } else if (opc == opcode("gs")) {
                if (nnames > 0) TRYV(ext_gstate(res, names[nnames - 1].text));
            } else if (opc == opcode("sh")) {
                flush_text();
                if (nnames > 0) TRYV(shade(res, names[nnames - 1].text));
            } else if (opc == opcode("Do")) {
                flush_text();
                if (nnames > 0) TRYV(do_xobject(res, names[nnames - 1].text, depth));
            } else if (opc == opcode("BT")) begin_text();
            else if (opc == opcode("d1")) {
                // A Type 3 glyph declared uncoloured: it paints in the colour it is shown with, and its own colour
                // operators are ignored (§9.6.5; PARROCHA_NOD1LOCK=1: they apply).
                static const bool no_d1 = getenv("PARROCHA_NOD1LOCK") != nullptr;
                if (t3_glyph_ > 0 && !no_d1) g().col_locked = true;
            }
            else if (opc == opcode("ET")) { end_text_object(); }
            else if (opc == opcode("Tf")) {
                if (nnames > 0 && nn >= 1) TRYV(select_font(res, names[nnames - 1].text, arg(0, 1)));
            } else if (opc == opcode("Td") || opc == opcode("TD")) {
                if (need(2)) {
                    if (opc == opcode("TD")) g().tl = -arg(1, 2);
                    tlm_ = Mat{1, 0, 0, 1, arg(0, 2), arg(1, 2)}.then(tlm_);
                    tm_ = tlm_;
                    tm_pend_ = false;
                }
            } else if (opc == opcode("Tm")) {
                if (need(6)) {
                    tlm_ = Mat{arg(0, 6), arg(1, 6), arg(2, 6), arg(3, 6), arg(4, 6), arg(5, 6)};
                    tm_ = tlm_;
                    tm_pend_ = false;
                }
            } else if (opc == opcode("T*")) {
                tlm_ = Mat{1, 0, 0, 1, 0, -g().tl}.then(tlm_);
                tm_ = tlm_;
                tm_pend_ = false;
            }
            else if (opc == opcode("Tc")) { if (need(1)) g().tc = arg(0, 1); }
            else if (opc == opcode("Tw")) { if (need(1)) g().tw = arg(0, 1); }
            else if (opc == opcode("Tz")) { if (need(1)) g().th = arg(0, 1) / 100; }
            else if (opc == opcode("TL")) { if (need(1)) g().tl = arg(0, 1); }
            else if (opc == opcode("Ts")) { if (need(1)) g().rise = arg(0, 1); }
            else if (opc == opcode("Tr")) { if (need(1)) g().tr = int(arg(0, 1)); }
            else if (opc == opcode("Tj")) show_text(str);
            else if (opc == opcode("'") || opc == opcode("\"")) {
                if (opc == opcode("\"") && nn >= 2) { g().tw = arg(0, 2); g().tc = arg(1, 2); }
                tlm_ = Mat{1, 0, 0, 1, 0, -g().tl}.then(tlm_);
                tm_ = tlm_;
                tm_pend_ = false;
                show_text(str);
            } else if (opc == opcode("TJ")) {
                show_tj(tj);
            } else if (opc == opcode("BDC") || opc == opcode("BMC")) {
                bool hide = opc == opcode("BDC") && nnames >= 2 && names[0].text.sv() == "OC" && oc_off(res, names[1].text);
                mc_.push_back(hide);
                oc_hidden_ += hide;
            } else if (opc == opcode("EMC")) {
                if (!mc_.empty()) { oc_hidden_ -= mc_.back(); mc_.pop_back(); }
            } else if (opc == opcode("BI")) {
                // Inline image: the dictionary up to ID (abbreviated keys expanded), data up to an "EI" delimited
                // by white space, then drawn like an image XObject.
                if (pipe) {  // inline data breaks the pipe's stateless lexing: the rest is lexed here
                    u64 p = pipe->pos();
                    pipe->stop();
                    pipe.reset();
                    lx.seek(size_t(p));
                }
                if (fed) feed_wait(lx, true);  // its data may be longer than the margin
                Bytes b = lx.bytes();
                Lexer sub(b, lx.pos());
                Parser ps(st_, sub, 16);
                std::vector<DictEntry> ents;
                bool ok = false;
                for (int guard = 0; guard < 64; guard++) {
                    Token t = sub.next();
                    if (t.t == Tok::Keyword && t.text.sv() == "ID") { ok = true; break; }
                    if (t.t != Tok::Name) break;
                    std::string key = decode_name(t.text);
                    static const std::pair<const char *, const char *> abbr[] = {
                        {"W", "Width"}, {"H", "Height"}, {"BPC", "BitsPerComponent"}, {"CS", "ColorSpace"},
                        {"D", "Decode"}, {"DP", "DecodeParms"}, {"F", "Filter"}, {"IM", "ImageMask"}, {"I", "Interpolate"}};
                    for (auto &ab : abbr) if (key == ab.first) { key = ab.second; break; }
                    auto v = ps.object();
                    if (!v) break;
                    ents.push_back({st_.intern(key), *v});
                }
                auto sv = b.sv();
                size_t ds = std::min(sub.pos() + 1, b.n), at = ds, end = b.n;
                for (;;) {
                    size_t e = sv.find("EI", at);
                    if (e == std::string_view::npos) { lx.seek(b.n); break; }
                    if (e > 0 && is_white(b.p[e - 1]) && (e + 2 >= b.n || is_white(b.p[e + 2]) || is_delim(b.p[e + 2]))) {
                        end = e;
                        lx.seek(e + 2);
                        break;
                    }
                    at = e + 2;
                }
                if (ok && end > ds) {
                    Obj d = st_.add_dict(ents);
                    Bytes data = b.sub(ds, end - ds);
                    flush_text();
                    TRYV(draw_image(d, res, &data));
                } else {
                    stats.skipped++;
                }
            } else {
                stats.skipped++;  // text, shadings, marked content: later milestones
            }
            nn = 0;
            nnames = 0;
        }
        while (gs_.size() > q_base) gs_.pop_back();  // unbalanced q inside a form or page
        return true;
    }
};

}  // namespace

// Nested-clip pages: big content whose first operators are mostly clips, with no Q early on.
static bool nested_candidate(Document &doc, const PageInfo &page) {
    bool tr = getenv("PARROCHA_TRAZA") != nullptr;
    auto c = doc.get(page.page, doc.store().intern("Contents"));
    if (c && c->is(Kind::Array) && c->a > 0) c = doc.resolve(doc.store().array(*c)[0]);
    if (!c || !c->is(Kind::Stream)) { if (tr) fprintf(stderr, "nested: contents not a stream\n"); return false; }
    auto data = doc.stream_data(*c, 1 << 16, true);
    if (!data || data->size() < 60000) { if (tr) fprintf(stderr, "nested: small/broken stream %d\n", data ? int(data->size()) : -1); return false; }
    Lexer lx(Bytes{data->data(), data->size()});
    int kws = 0, clips = 0;
    std::vector<int> qclips;  // clips seen at each open q: a Q after none of them keeps the clip (the run allows it)
    for (Token t; (t = lx.next()).t != Tok::End && kws < 256;) {
        if (t.t != Tok::Keyword) continue;
        kws++;
        auto k = t.text.sv();
        if (k == "q") qclips.push_back(clips);
        bool keep_q = k == "Q" && !qclips.empty() && qclips.back() == clips;
        if (keep_q) qclips.pop_back();
        if ((k == "Q" && !keep_q) || k == "BT" || k == "Do" || k == "sh" || k == "gs") { if (tr) fprintf(stderr, "nested: early %.*s\n", int(k.size()), k.data()); return false; }
        if (k == "W" || k == "W*") clips++;
    }
    if (tr) fprintf(stderr, "nested: %d clips in %d ops\n", clips, kws);
    return clips >= 8;
}

Result<RenderStats> draw_page(Document &doc, const PageInfo &page, const Mat &base, Canvas &cv) {
    if (!getenv("PARROCHA_NONESTED") && nested_candidate(doc, page)) {
        Interp nin(doc, cv);
        auto r = nin.try_nested(page, base);
        if (r && *r) {
            if (auto an = doc.get(page.page, doc.store().intern("Annots")); an && an->is(Kind::Array) && an->a > 0) {
                Interp ain(doc, cv);
                (void)ain.run_annotations(page, base);
            }
            return nin.stats;
        }
    }
    Interp in(doc, cv);
    TRYV(in.run_page(page, base));
    return in.stats;
}

}  // namespace parrocha
