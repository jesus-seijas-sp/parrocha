// Exact-area coverage rasteriser producing sparse span masks, and an RGB float canvas.
//
// Cost model: rasterising is O(perimeter) (cells sorted per row, then swept into spans), clip intersection is
// O(spans), and painting an opaque span over the previous opaque span of the same row is O(changed pixels)
// thanks to one deferred solid run per row. Nested clips + full-page fills (thousands of layers) stay cheap.
#pragma once
#include <cstring>
#include <functional>
#include <thread>
#include <memory>
#include <type_traits>

#include "geom.hpp"
#include "../base/pool.hpp"

namespace parrocha {

enum class Rule : u8 { NonZero, EvenOdd, Dust };  // Dust: internal, non-zero with overlaps measured (raster.cpp)

struct Span {
    i32 x0, x1;  // [x0, x1)
    float a;     // coverage in (0, 1]
};

// Allocator that leaves elements uninitialised (pages are only touched when written).
template <class T>
struct NoInitAlloc : std::allocator<T> {
    template <class U> struct rebind { using other = NoInitAlloc<U>; };
    NoInitAlloc() = default;
    template <class U> NoInitAlloc(const NoInitAlloc<U> &) {}
    template <class U> void construct(U *p) { ::new (static_cast<void *>(p)) U; }
    template <class U, class... A> void construct(U *p, A &&...a) { ::new (static_cast<void *>(p)) U(std::forward<A>(a)...); }
};

// Coverage over rows [y0, y0 + h); row r has spans[row[r] .. row[r+1]) sorted and disjoint.
struct SpanMask {
    int y0 = 0, h = 0;
    std::vector<u32> row;  // h + 1 entries when h > 0
    std::vector<Span, NoInitAlloc<Span>> spans;  // resize() leaves new spans unset (build_mask writes them all)
    bool empty() const { return spans.empty(); }
    std::span<const Span> at_row(int y) const {
        int r = y - y0;
        if (r < 0 || r >= h) return {};
        return {spans.data() + row[size_t(r)], row[size_t(r) + 1] - row[size_t(r)]};
    }
};

// Coverage values at or above this are treated as full (error < 1/20000 of a level).
constexpr float SOLID = 0.99995f;

SpanMask rasterize(const Polys &p, Rule rule, int W, int H);
// Non-zero coverage of a path of thousands of thin needles over window rows [y0, y0 + h) by the expected cover of
// random overlaps, 1 − exp(−area), with the true union in the tiles where that model does not hold (needles.cpp).
// False, leaving m alone, when the path is not such a path.
bool needle_model(const Polys &p, int W, int y0, int h, SpanMask &m);
SpanMask intersect(const SpanMask &a, const SpanMask &b);
// Coverage a · (1 − b) over a W × H canvas; a null `a` is the whole canvas.
SpanMask subtract(const SpanMask *a, const SpanMask &b, int W, int H);

// Where a mask row's spans go (see build_mask). Merge: a span that touches the row's last one with the same
// coverage extends it (as rasterize and intersect build their rows); otherwise every span is kept as given.
template <bool Merge> struct SpanCount {
    u32 n = 0;
    Span last{};
    void put(const Span &s) {
        if (Merge && n && last.x1 == s.x0 && last.a == s.a) last.x1 = s.x1;
        else { last = s; n++; }
    }
};
template <bool Merge> struct SpanWrite {
    Span *o;
    u32 n = 0;
    void put(const Span &s) {
        if (Merge && n && o[n - 1].x1 == s.x0 && o[n - 1].a == s.a) o[n - 1].x1 = s.x1;
        else o[n++] = s;
    }
};
template <bool Merge> struct SpanAppend {
    std::vector<Span, NoInitAlloc<Span>> &v;
    size_t first;
    void put(const Span &s) {
        if (Merge && v.size() > first && v.back().x1 == s.x0 && v.back().a == s.a) v.back().x1 = s.x1;
        else v.push_back(s);
    }
};

// Fills m with rows [y0, y0 + h): gen(y, sink) puts row y's spans, left to right, into sink (sink.put(span)).
// The same mask as one serial pass (sink: SpanAppend). A `big` mask is built on the pool in two passes over row
// bands, counting each row's spans (SpanCount) and then writing them in place (SpanWrite), so gen may keep what
// the first call for a row computed for the second: no per-band vectors to grow and concatenate (a 1000² soft
// mask has ~300k spans, and growing and copying them cost more than computing them).
template <bool Merge, class Gen>
void build_mask(SpanMask &m, int y0, int h, bool big, Gen &&gen) {
    m.y0 = y0;
    m.h = h;
    m.row.assign(size_t(h) + 1, 0);
    m.spans.clear();
    const unsigned nt = std::min(cpu_count(), 32u);
    if (!big || nt < 2 || h < 32 || !Pool::get().idle()) {
        for (int r = 0; r < h; r++) {
            m.row[size_t(r)] = u32(m.spans.size());
            SpanAppend<Merge> out{m.spans, m.spans.size()};
            gen(y0 + r, out);
        }
        m.row[size_t(h)] = u32(m.spans.size());
        return;
    }
    const int nb = std::min(h / 8, int(nt) * 4);
    auto bands = [&](auto &&f) {
        std::atomic<int> next{0};
        Pool::get().parallel_for(int(nt), [&](int) {
            for (int k; (k = next.fetch_add(1)) < nb;) f(int(i64(h) * k / nb), int(i64(h) * (k + 1) / nb));
        });
    };
    bands([&](int ra, int rb) {
        for (int r = ra; r < rb; r++) {
            SpanCount<Merge> c;
            gen(y0 + r, c);
            m.row[size_t(r) + 1] = c.n;
        }
    });
    for (int r = 0; r < h; r++) m.row[size_t(r) + 1] += m.row[size_t(r)];
    m.spans.resize(m.row[size_t(h)]);
    bands([&](int ra, int rb) {
        for (int r = ra; r < rb; r++) {
            SpanWrite<Merge> w{m.spans.data() + m.row[size_t(r)]};
            gen(y0 + r, w);
        }
    });
}

struct Canvas {
    int w = 0, h = 0;
    template <class T> using NoInit = NoInitAlloc<T>;
    // Device RGB 0..1, row-major (premultiplied when `alpha` is used). Opaque canvases start as one deferred
    // white run per row: memory under a deferred run is not valid until materialised.
    std::vector<float, NoInit<float>> rgb;
    std::vector<float, NoInit<float>> alpha;  // only for transparent canvases (pattern tiles); empty for pages

    Canvas(int w_, int h_, bool transparent = false);
    ~Canvas();
    Canvas(const Canvas &) = delete;
    Canvas &operator=(const Canvas &) = delete;
    // Fills premultiplied RGBA for pixels [x0, x1) of row y (4 floats per pixel).
    using Shader = std::function<void(int y, int x0, int x1, float *rgba)>;
    // Blend mode for paint_shader (ISO 32000 §11.3.5): 0 Normal, 1 Multiply, 2 Screen, 3 Overlay, 4 Darken,
    // 5 Lighten, 6 ColorDodge, 7 ColorBurn, 8 HardLight, 9 SoftLight, 10 Difference, 11 Exclusion, 12 Hue,
    // 13 Saturation, 14 Color, 15 Luminosity. Against the (opaque) canvas backdrop.
    int blend = 0;
    float img_alpha = 1;  // constant opacity applied by paint_image (fill alpha /ca)
    // Knockout group (transparent canvases only): each fill or shader replaces what is under it in proportion
    // to its shape (coverage), composited over the group's initial (transparent) backdrop, ISO 32000 §11.4.8.
    bool knockout = false;
    // `px_per_thread`: pixels per worker below which fewer threads are used (lower for costly shaders).
    void paint_shader(const SpanMask &m, const Shader &sh, float alpha, const SpanMask *clip, unsigned px_per_thread = 16384);
    // dst = dst·(1 − α·cov·clip) + color·α·cov·clip.
    void paint(const SpanMask &m, const float color[3], float alpha, const SpanMask *clip);
    void to_rgb8(std::vector<u8, NoInit<u8>> &out);
    void flush();
    // Per-pixel colours for the window [x0, x0+w) × [y0, y0+h); pixels with valid == 0 are left untouched.
    void paint_image(int x0, int y0, int w, int h, const float *rgb, const u8 *valid, const SpanMask *clip);
    void paint_image_rows(int x0, int y0, int iw, int ih, const float *src, const u8 *valid, const SpanMask *clip, int ra, int rb);
    // A few spans of one row, coverage already including any clip.
    void paint_spans(int y, std::span<const Span> spans, const float color[3], float alpha) {
        if (!q_.empty()) drain();
        paint_row(y, spans, color, alpha);
    }
    // Same result as paint(rasterize(p, rule, w, h), color, alpha, clip), but may be deferred: queued fills are
    // rasterised in parallel and painted in order before any other change to (or read of) the canvas.
    void fill(const Polys &p, Rule rule, const float color[3], float alpha, const std::shared_ptr<SpanMask> &clip);
    // The same, taking p's points if it is queued (no copy of a big outline).
    void fill(Polys &&p, Rule rule, const float color[3], float alpha, const std::shared_ptr<SpanMask> &clip);
    // Whether a fill of this colour would continue the current same-colour run (see drain); note_colour records a
    // fill painted outside fill() (a rectangle) as the last one.
    bool joins_run(const float color[3]) const {
        return !q_.empty() ? std::memcmp(q_.back().c, color, sizeof q_.back().c) == 0
                           : std::memcmp(last_small_c_, color, sizeof last_small_c_) == 0;
    }
    void note_colour(const float color[3]) { std::memcpy(last_small_c_, color, sizeof last_small_c_); }
    void drain();

private:
    struct QFill {
        Polys p;
        Rule rule;
        float c[3];
        float a;
        std::shared_ptr<SpanMask> clip;
    };
    std::vector<QFill> q_;
    template <class P> void fill_(P &&p, Rule rule, const float color[3], float alpha, const std::shared_ptr<SpanMask> &clip);
    size_t q_pts_ = 0;
    float last_small_c_[3] = {-1.f, -1.f, -1.f};  // colour of the last fill() call
    struct Deferred {
        i32 x0 = 0, x1 = 0;  // empty when x1 <= x0
        float c[3] = {0, 0, 0};
    };
    std::vector<Deferred> def_;
    std::vector<std::thread> prefault_;  // background threads populating rgb's pages (contents untouched)
    void paint_row(int y, std::span<const Span> spans, const float color[3], float alpha);
    void materialize(int y, i32 a, i32 b);  // writes the deferred colour on [a, b) ∩ deferred
    void shade_row(int y, std::span<const Span> spans, const Shader &sh, float alpha);
    std::vector<float> sbuf_;
};

}  // namespace parrocha
