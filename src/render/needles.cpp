// Coverage model for non-zero fills made of a great many thin needles (needle_model in raster.hpp).
//
// The path is first split into the loops that really paint: a stretch followed by its exact reverse (a bridge
// walked there and back) changes no winding number and cancels, points along a straight run (a Bézier with its
// controls on its ends, flattened) merge, and what closes is a loop. Every loop must be convex and turn the same
// way, so the non-zero union is the union of their interiors. A thin triangle (base at most 0.5 px and a tenth of
// its length) is a needle; any other loop is a shape.
//
// Each needle spreads its area along its axis, from the middle of its base to its tip, with weight 1 − s (it
// narrows to the tip), over the pixels the axis crosses; a pixel's coverage is 1 − exp(−area / pixel area): the
// expected cover of pieces that overlap at random, the model of pdf-arena's ovillo reference (`ref_ovillo` in
// medir/referencia.py). It holds only where the needles do lie at random, so the page is cut into tiles of 16 px
// and the true union is computed (16×16 samples a pixel) in every tile a shape touches, in tiles with few
// needles, and in tiles where nearly all needles share one or two directions (combs, fans, bundles, copies). A
// sampled comparison over the page (32 rows and 32 columns of exact samples against the model) must also agree,
// and the directions must be varied, or nothing is drawn here and the caller computes the exact union.
//
// The idea and its thresholds follow teseo (src/render/fast/density*), another reader in the arena; the code is
// ours. Sums are integers and bit unions, so the result does not depend on the threads.
#include "raster.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace parrocha {
namespace {

constexpr size_t MIN_NEEDLES = 4096;
constexpr size_t MAX_PIXELS = size_t(1) << 22;
constexpr double MAX_BASE = 0.5;
constexpr double MIN_LENGTH = 0.05;
constexpr double MAX_WIDTH_RATIO = 0.1;
constexpr double MAX_DOMINANCE = 0.4;
constexpr double UNIT = 65536.0;  // area units per square pixel
constexpr int TILE = 16;          // exact tiles, px
constexpr int SUB = 16;           // exact samples per pixel and axis
constexpr int TS = TILE * SUB;    // samples along a tile side (4 words)
constexpr int MAX_SIDES = 8;
constexpr int BINS = 32, WINDOW = 3;
constexpr u32 SPARSE = 48;
constexpr double ONE_DIRECTION = 0.8, TWO_DIRECTIONS = 0.92;
// The sampled check.
constexpr int LINES = 32, POINTS = 8, SEGMENT = 512;
constexpr double MIN_INK = 0.1, FLOOR = 0.001, QUIET = 0.05, MAX_SEGMENT_DIFF = 0.34, MAX_MEAN_DIFF = 0.23;

struct Tri {
    Pt p[3];
};

struct Geo {
    int W, h, y0, tcols, trows;
};

// Calls f(tile) for every tile the convex polygon (window coordinates, y from the window's top) touches.
template <class F>
void touched(const Pt *pts, int n, const Geo &g, F &&f) {
    double lo = HUGE_VAL, hi = -HUGE_VAL;
    for (int i = 0; i < n; i++) lo = std::min(lo, pts[i].y), hi = std::max(hi, pts[i].y);
    if (!(hi > 0) || !(lo < g.h)) return;
    const int r0 = int(std::max(lo, 0.0) / TILE), r1 = std::min(int(hi / TILE), g.trows - 1);
    for (int r = r0; r <= r1; r++) {
        const double top = double(r * TILE), bot = top + TILE;
        double left = HUGE_VAL, right = -HUGE_VAL;
        for (int i = 0; i < n; i++) {
            const Pt &a = pts[i], &b = pts[(i + 1) % n];
            const double ya = std::min(a.y, b.y), yb = std::max(a.y, b.y);
            const double from = std::max(ya, top), to = std::min(yb, bot);
            if (from > to) continue;
            double x0, x1;
            if (yb > ya) {
                const double sl = (b.x - a.x) / (b.y - a.y);
                x0 = a.x + (from - a.y) * sl, x1 = a.x + (to - a.y) * sl;
            } else {
                x0 = a.x, x1 = b.x;
            }
            left = std::min(left, std::min(x0, x1));
            right = std::max(right, std::max(x0, x1));
        }
        if (!(right > 0) || !(left < g.W) || left > right) continue;
        const int c0 = int(std::max(left, 0.0) / TILE), c1 = std::min(int(right / TILE), g.tcols - 1);
        for (int c = c0; c <= c1; c++) f(r * g.tcols + c);
    }
}

// Direction bin of an axis (no sense), by the diamond pseudo-angle.
int bin_of(double dx, double dy) {
    if (dy < 0) dx = -dx, dy = -dy;
    const double turn = 1.0 - dx / std::max(std::fabs(dx) + dy, 1e-300);
    return std::min(int(turn * (BINS / 2)), BINS - 1);
}

// Nearly all of a tile's needles go one or two ways.
bool ordered(const u32 *bins) {
    double total = 0;
    for (int i = 0; i < BINS; i++) total += bins[i];
    auto window = [&](int from) {
        double s = 0;
        for (int i = from; i < from + WINDOW; i++) s += bins[i % BINS];
        return s;
    };
    int best = 0;
    for (int b = 1; b < BINS; b++)
        if (window(b) > window(best)) best = b;
    const double one = window(best);
    double other = 0;
    for (int step = WINDOW; step <= BINS - WINDOW; step++) other = std::max(other, window(best + step));
    return one > ONE_DIRECTION * total || one + other > TWO_DIRECTIONS * total;
}

// Sign of a convex simple loop: +1/-1, 0 without area, 2 if not convex.
int convex_sign(const Pt *p, int n) {
    bool left = false, right = false;
    int flips = 0, heading = -1;
    for (int i = 0; i < 2 * n; i++) {
        const Pt &a = p[i % n], &b = p[(i + 1) % n], &c = p[(i + 2) % n];
        const double cr = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
        if (!std::isfinite(cr)) return 2;
        left |= cr > 0;
        right |= cr < 0;
        if (b.x != a.x) {
            const int now = b.x > a.x;
            if (i >= n && heading != now) flips++;
            heading = now;
        }
    }
    if (left && right) return 2;
    if (flips > 2) return 2;
    return left ? 1 : right ? -1 : 0;
}

struct Worker {
    std::vector<u32> grid;    // model area units, W × h
    std::vector<u32> counts;  // per tile and direction bin: needles touching it
    std::vector<Tri> needles;
    std::vector<Pt> corners;  // the shapes' vertices
    std::vector<u32> ends;    // end of each shape in corners
    std::vector<std::vector<u64>> lines;  // the check's samples: LINES rows, then LINES columns
    int sign = 0;
    u64 oct[8] = {};
    size_t n = 0;
    std::vector<Pt> stack;
};

struct Decomposer {
    const Geo &g;
    Worker &w;

    bool agree(int s) {
        if (!w.sign) w.sign = s;
        return w.sign == s;
    }

    // Area of a needle along its axis, over the pixels the axis crosses: ∫ |cross| (1 − s) ds per pixel.
    void deposit(const Pt &B, double dx, double dy, double cr) {
        const double W = g.W, top = g.y0, bot = double(g.y0 + g.h);
        double sa = 0, sb = 1;
        auto clip = [&](double p, double q) {  // p s <= q
            if (p == 0) return q >= 0;
            const double r = q / p;
            if (p < 0) sa = std::max(sa, r);
            else sb = std::min(sb, r);
            return true;
        };
        if (!clip(-dx, B.x) || !clip(dx, W - B.x) || !clip(-dy, B.y - top) || !clip(dy, bot - B.y) || !(sb > sa)) return;
        // The cell where the clipped axis starts (on the window's edge when clipped: kept inside).
        int ix = std::clamp(int(std::floor(B.x + dx * sa)), 0, g.W - 1);
        int iy = std::clamp(int(std::floor(B.y + dy * sa)) - g.y0, 0, g.h - 1);
        const int stx = dx > 0 ? 1 : -1, sty = dy > 0 ? 1 : -1;
        const double tdx = dx != 0 ? 1.0 / std::fabs(dx) : HUGE_VAL, tdy = dy != 0 ? 1.0 / std::fabs(dy) : HUGE_VAL;
        double nx = dx > 0 ? (ix + 1 - B.x) / dx : dx < 0 ? (ix - B.x) / dx : HUGE_VAL;
        double ny = dy > 0 ? (iy + g.y0 + 1 - B.y) / dy : dy < 0 ? (iy + g.y0 - B.y) / dy : HUGE_VAL;
        double s = sa;
        u32 *grid = w.grid.data();
        for (int guard = 0; guard < 4 * (g.W + g.h) + 8; guard++) {
            const double sn = std::min(std::min(nx, ny), sb);
            if (sn > s) {
                const double amt = cr * ((sn - s) - 0.5 * (sn * sn - s * s));
                grid[size_t(iy) * size_t(g.W) + size_t(ix)] += u32(amt * UNIT + 0.5);
                s = sn;
            }
            if (s >= sb) break;
            if (nx <= ny) {
                ix += stx;
                nx += tdx;
                if (ix < 0 || ix >= g.W) break;
            } else {
                iy += sty;
                ny += tdy;
                if (iy < 0 || iy >= g.h) break;
            }
        }
    }

    // The check's samples: where the triangle cuts the sample rows and columns.
    void sample(const Pt (&p)[3]) {
        if (w.lines.empty()) {
            const size_t wr = (size_t(g.W) * POINTS + 63) / 64, wc = (size_t(g.h) * POINTS + 63) / 64;
            for (int k = 0; k < LINES; k++) w.lines.emplace_back(wr, 0);
            for (int k = 0; k < LINES; k++) w.lines.emplace_back(wc, 0);
        }
        for (int axis = 0; axis < 2; axis++) {
            const int size = axis == 0 ? g.h : g.W, across = axis == 0 ? g.W : g.h;
            const double step = double(std::max(size / LINES, 1)), first = std::floor(step / 2) + 0.5;
            double lo_[LINES], hi_[LINES];
            for (int k = 0; k < LINES; k++) lo_[k] = HUGE_VAL, hi_[k] = -HUGE_VAL;
            for (int i = 0; i < 3; i++) {
                const Pt a = p[i], b = p[(i + 1) % 3];
                const double ax = axis == 0 ? a.x : a.y - g.y0, ay = axis == 0 ? a.y - g.y0 : a.x;
                const double bx = axis == 0 ? b.x : b.y - g.y0, by = axis == 0 ? b.y - g.y0 : b.x;
                const double l = std::min(ay, by), hgh = std::max(ay, by);
                const double fr = std::max(std::ceil((l - first) / step), 0.0);
                const int to = int(std::min(std::ceil((hgh - first) / step), double(LINES)));
                if (!(fr < to)) continue;
                const double sl = (bx - ax) / (by - ay);
                for (int k = int(fr); k < to; k++) {
                    const double x = ax + (first + k * step - ay) * sl;
                    lo_[k] = std::min(lo_[k], x);
                    hi_[k] = std::max(hi_[k], x);
                }
            }
            for (int k = 0; k < LINES; k++) {
                if (!(hi_[k] > lo_[k])) continue;
                std::vector<u64> &bits = w.lines[size_t(axis * LINES + k)];
                const double hgh = std::min(hi_[k], double(across));
                const size_t a = size_t(std::max(std::ceil(std::max(lo_[k], 0.0) * POINTS - 0.5), 0.0));
                const size_t e = std::min(size_t(std::max(std::ceil(hgh * POINTS - 0.5), 0.0)), bits.size() * 64);
                for (size_t i = a; i < e; i++) bits[i / 64] |= u64(1) << (i % 64);
            }
        }
    }

    bool add_tri(const Pt &a, const Pt &b, const Pt &c) {
        const Pt p[3] = {a, b, c};
        const double cr = (p[1].x - p[0].x) * (p[2].y - p[0].y) - (p[1].y - p[0].y) * (p[2].x - p[0].x);
        if (!std::isfinite(cr)) return false;
        auto side = [](const Pt &u, const Pt &v) { return (v.x - u.x) * (v.x - u.x) + (v.y - u.y) * (v.y - u.y); };
        const double sides[3] = {side(p[1], p[2]), side(p[2], p[0]), side(p[0], p[1])};
        if (cr == 0 || (sides[0] < MIN_LENGTH * MIN_LENGTH && sides[1] < MIN_LENGTH * MIN_LENGTH && sides[2] < MIN_LENGTH * MIN_LENGTH))
            return true;  // nothing to see
        if (!agree(cr > 0 ? 1 : -1)) return false;
        const int apex = sides[0] <= sides[1] && sides[0] <= sides[2] ? 0 : sides[1] <= sides[2] ? 1 : 2;
        const Pt &u = p[(apex + 1) % 3], &v = p[(apex + 2) % 3];
        const Pt base{0.5 * (u.x + v.x), 0.5 * (u.y + v.y)};
        const double dx = p[apex].x - base.x, dy = p[apex].y - base.y, len = std::sqrt(dx * dx + dy * dy);
        const double width = std::fabs(cr) / len;
        if (!(len > 0 && width <= MAX_BASE && width <= len * MAX_WIDTH_RATIO)) return shape(p, 3);
        const int o = int(std::fabs(dx) > std::fabs(dy)) | int((dx > 0) == (dy > 0)) << 1 |
                      int(std::min(std::fabs(dx), std::fabs(dy)) > 0.414 * std::max(std::fabs(dx), std::fabs(dy))) << 2;
        w.oct[o]++;
        w.n++;
        sample(p);
        Pt local[3];
        for (int i = 0; i < 3; i++) local[i] = {p[i].x, p[i].y - g.y0};
        const int bn = bin_of(dx, dy);
        if (w.counts.empty()) w.counts.assign(size_t(g.tcols) * size_t(g.trows) * BINS, 0);
        touched(local, 3, g, [&](int t) { w.counts[size_t(t) * BINS + size_t(bn)]++; });
        w.needles.push_back({{local[0], local[1], local[2]}});
        deposit(base, dx, dy, std::fabs(cr));
        return true;
    }

    bool shape(const Pt *p, int n) {
        for (int i = 0; i < n; i++) w.corners.push_back({p[i].x, p[i].y - g.y0});
        w.ends.push_back(u32(w.corners.size()));
        return w.ends.size() < (size_t(1) << 22);
    }

    // The stack of open points, with an index of where each point last stands in it (prev links to the one
    // before, -1 for none): a loop's start is found however long its sides (flattened curves) are.
    struct Key {
        u64 x, y;
        bool operator==(const Key &o) const { return x == o.x && y == o.y; }
    };
    struct KeyHash {
        size_t operator()(const Key &k) const { return size_t((k.x * 0x9E3779B97F4A7C15ull) ^ (k.y + 0x632BE59BD9B4E019ull + (k.x >> 7))); }
    };
    static Key key(const Pt &p) {
        const double x = p.x + 0.0, y = p.y + 0.0;  // -0 as +0, as == compares
        u64 a, b;
        std::memcpy(&a, &x, 8);
        std::memcpy(&b, &y, 8);
        return {a, b};
    }
    std::unordered_map<Key, i32, KeyHash> &where;
    std::vector<i32> &prev;
    void push(const Pt &q) {
        const i32 i = i32(w.stack.size());
        auto [it, fresh] = where.try_emplace(key(q), i);
        prev.push_back(fresh ? -1 : it->second);
        if (!fresh) it->second = i;
        w.stack.push_back(q);
    }
    void pop() {
        const i32 pv = prev.back();
        const Key k = key(w.stack.back());
        if (pv < 0) where.erase(k);
        else where[k] = pv;
        prev.pop_back();
        w.stack.pop_back();
    }

    // The loop from stack[at] to the top closes: points along a straight side (a flattened straight Bézier) are
    // dropped; three corners left make a triangle, more a convex shape.
    bool close_loop(size_t at) {
        auto &pts = loop;
        pts.clear();
        for (size_t i = at; i < w.stack.size(); i++) {
            const Pt &q = w.stack[i];
            if (!pts.empty() && pts.back().x == q.x && pts.back().y == q.y) continue;
            pts.push_back(q);
            while (pts.size() >= 3 && between(pts[pts.size() - 3], pts[pts.size() - 2], pts.back())) pts.erase(pts.end() - 2);
        }
        while (w.stack.size() > at + 1) pop();
        for (bool again = true; again && pts.size() > 3;) {  // around the start
            again = false;
            const size_t n = pts.size();
            if (between(pts[n - 2], pts[n - 1], pts[0])) pts.pop_back(), again = true;
            else if (between(pts[n - 1], pts[0], pts[1])) pts.erase(pts.begin()), again = true;
        }
        const int n = int(pts.size());
        if (n < 3) return true;
        if (n == 3) return add_tri(pts[0], pts[1], pts[2]);
        if (n > MAX_SIDES) return false;
        const int s = convex_sign(pts.data(), n);
        if (s == 2) return false;
        if (s != 0) {
            if (!agree(s)) return false;
            return shape(pts.data(), n);
        }
        return true;
    }
    std::vector<Pt> &loop;

    // q strictly inside the straight run p → t (a flattened straight Bézier, a point on a side).
    static bool between(const Pt &p, const Pt &q, const Pt &t) {
        const double ax = q.x - p.x, ay = q.y - p.y, bx = t.x - q.x, by = t.y - q.y;
        const double cr = ax * by - ay * bx, dot = ax * bx + ay * by;
        return dot > 0 && std::fabs(cr) <= 1e-9 * std::sqrt((ax * ax + ay * ay) * (bx * bx + by * by));
    }

    bool visit(const Pt &to) {
        auto &st = w.stack;
        if (st.empty()) return false;
        const size_t n = st.size();
        if (st[n - 1].x == to.x && st[n - 1].y == to.y) return true;
        const auto it = where.find(key(to));
        if (it == where.end()) {
            push(to);
            return true;
        }
        const size_t i = size_t(it->second);
        if (i + 2 == n) {  // back along the last stretch: it cancels
            pop();
            return true;
        }
        return close_loop(i);
    }

    // One subpath (closed implicitly): it must come down to loops.
    bool subpath(std::span<const Pt> sp) {
        if (sp.empty()) return true;
        w.stack.clear();
        where.clear();
        prev.clear();
        push(sp[0]);
        for (size_t i = 1; i < sp.size(); i++)
            if (!visit(sp[i])) return false;
        if (!visit(sp[0])) return false;
        return w.stack.size() == 1;
    }
};

}  // namespace

bool needle_model(const Polys &p, int W, int y0, int h, SpanMask &m) {
    static const bool trace = getenv("PARROCHA_TRAZA") != nullptr;
    auto no = [&](const char *why) {
        if (trace) fprintf(stderr, "needle model: %s\n", why);
        return false;
    };
    if (W <= 0 || h <= 0 || size_t(W) * size_t(h) > MAX_PIXELS || p.pts.size() < 3 * MIN_NEEDLES) return no("size");
    for (const Pt &q : p.pts)
        if (!std::isfinite(q.x) || !std::isfinite(q.y)) return no("not finite");
    const Geo g{W, h, y0, (W + TILE - 1) / TILE, (h + TILE - 1) / TILE};
    const size_t npx = size_t(W) * size_t(h), ntiles = size_t(g.tcols) * size_t(g.trows);
    // Jobs of whole subpaths, about 8192 points each; a few workers, each with its own grid, take them in turn.
    std::vector<size_t> jobs{0};
    for (size_t s = 0, pts = 0; s < p.subpaths(); s++) {
        pts += p.sub(s).size();
        if (pts >= 8192) jobs.push_back(s + 1), pts = 0;
    }
    if (jobs.back() != p.subpaths()) jobs.push_back(p.subpaths());
    const int nslots = int(std::clamp<unsigned>(cpu_count(), 1u, 8u));
    std::vector<Worker> ws(static_cast<size_t>(nslots));
    std::vector<std::mutex> mx(static_cast<size_t>(nslots));
    std::atomic<bool> failed{false};
    std::atomic<size_t> next{0};
    const size_t nj = jobs.size() - 1;
    Pool::get().parallel_for(int(std::min<size_t>(std::min(32u, cpu_count()), nj)), [&](int) {
        std::unordered_map<Decomposer::Key, i32, Decomposer::KeyHash> where;
        std::vector<i32> prev;
        std::vector<Pt> loop;
        for (size_t j; !failed.load(std::memory_order_relaxed) && (j = next.fetch_add(1)) < nj;) {
            const size_t k = j % size_t(nslots);
            std::lock_guard<std::mutex> lk(mx[k]);
            Worker &w = ws[k];
            if (w.grid.empty()) w.grid.assign(npx, 0);
            Decomposer d{g, w, where, prev, loop};
            for (size_t s = jobs[j]; s < jobs[j + 1]; s++)
                if (!d.subpath(p.sub(s))) {
                    if (trace) fprintf(stderr, "needle model: subpath %zu of %zu points does not come down to loops (stack %zu)\n", s, p.sub(s).size(), w.stack.size());
                    failed = true;
                    return;
                }
        }
    });
    if (failed) return no("a subpath is not loops");
    // One sense, enough needles, varied directions.
    size_t needles = 0;
    int sign = 0;
    u64 oct[8] = {};
    for (const Worker &w : ws) {
        needles += w.n;
        if (w.sign) {
            if (sign && sign != w.sign) return no("both senses");
            sign = w.sign;
        }
        for (int i = 0; i < 8; i++) oct[i] += w.oct[i];
    }
    if (needles < MIN_NEEDLES || !sign) return no("few needles");
    if (double(*std::max_element(oct, oct + 8)) > MAX_DOMINANCE * double(needles)) return no("one direction dominates");
    // The model's area per pixel (row bands in parallel).
    std::vector<u32> area(npx, 0);
    {
        const int nb = std::max(1, std::min(h, 64));
        Pool::get().parallel_for(nb, [&](int b) {
            const size_t a0 = npx * size_t(b) / size_t(nb), a1 = npx * size_t(b + 1) / size_t(nb);
            for (const Worker &w : ws)
                if (!w.grid.empty())
                    for (size_t i = a0; i < a1; i++) area[i] += w.grid[i];
        });
        for (Worker &w : ws) std::vector<u32>().swap(w.grid);
    }
    auto model = [](u32 a) { return 1.0 - std::exp(-double(a) / UNIT); };
    // The sampled check: exact union of the needles on 32 rows and 32 columns against the model, in stretches of
    // 512 px, compared as equivalent areas −ln(1 − cover).
    {
        std::vector<std::vector<u64>> lines;
        for (const Worker &w : ws) {
            if (w.lines.empty()) continue;
            if (lines.empty()) lines = w.lines;
            else
                for (size_t i = 0; i < lines.size(); i++)
                    for (size_t j = 0; j < lines[i].size(); j++) lines[i][j] |= w.lines[i][j];
        }
        if (lines.empty()) return no("no samples");
        auto gain = [](double c) { return std::log((1.0 + FLOOR) / (1.0 - c + FLOOR)); };
        double worst = 0, sum = 0;
        size_t cnt = 0;
        for (int axis = 0; axis < 2; axis++) {
            const int size = axis == 0 ? W : h, other = axis == 0 ? h : W;
            const int step = std::max(other / LINES, 1);
            for (int k = 0; k < LINES; k++) {
                const int at = std::min(k * step + step / 2, other - 1);
                const std::vector<u64> &bits = lines[size_t(axis * LINES + k)];
                for (int s0 = 0; s0 < size; s0 += SEGMENT) {
                    const int s1 = std::min(size, s0 + SEGMENT);
                    double e = 0, mo = 0;
                    for (int i = s0; i < s1; i++) {
                        int marked = 0;
                        for (int q = i * POINTS; q < (i + 1) * POINTS; q++) marked += int(bits[size_t(q) / 64] >> (q % 64) & 1);
                        e += double(marked) / POINTS;
                        mo += model(area[axis == 0 ? size_t(at) * size_t(W) + size_t(i) : size_t(i) * size_t(W) + size_t(at)]);
                    }
                    e /= double(s1 - s0), mo /= double(s1 - s0);
                    if (std::max(e, mo) >= MIN_INK) {
                        const double r = std::log((gain(e) + QUIET) / (gain(mo) + QUIET));
                        worst = std::max(worst, std::fabs(r));
                        sum += r;
                        cnt++;
                    }
                }
            }
        }
        if (trace) fprintf(stderr, "needle model: check worst %.3f mean %.3f over %zu stretches, %zu needles\n", worst, cnt ? sum / double(cnt) : 0.0, cnt, needles);
        if (worst > MAX_SEGMENT_DIFF || (cnt && std::fabs(sum / double(cnt)) > MAX_MEAN_DIFF)) return no("the check fails");
    }
    // Tiles computed exactly: touched by a shape, or with few needles, or with needles in one or two directions.
    std::vector<u32> bins(ntiles * BINS, 0);
    for (const Worker &w : ws)
        if (!w.counts.empty())
            for (size_t i = 0; i < bins.size(); i++) bins[i] += w.counts[i];
    std::vector<u8> want(ntiles, 0);
    for (size_t t = 0; t < ntiles; t++) {
        u32 n = 0;
        for (int b = 0; b < BINS; b++) n += bins[t * BINS + size_t(b)];
        want[t] = n > 0 && (n <= SPARSE || ordered(&bins[t * BINS]));
    }
    for (const Worker &w : ws)
        for (size_t i = 0, from = 0; i < w.ends.size(); from = w.ends[i++])
            touched(&w.corners[from], int(w.ends[i] - from), g, [&](int t) { want[size_t(t)] = 1; });
    std::vector<int> slot(ntiles, -1);
    std::vector<int> chosen;
    for (size_t t = 0; t < ntiles; t++)
        if (want[t]) slot[t] = int(chosen.size()), chosen.push_back(int(t));
    // Per chosen tile, the loops that touch it; then its samples, the union of their interiors.
    std::vector<u16> lev16;  // per chosen tile, TILE × TILE pixels: covered samples (0..SUB²)
    if (!chosen.empty()) {
        struct Ref { int tile; u32 worker; u32 index; bool shape; };
        std::vector<Ref> refs;
        // Chosen tiles summed over [0, c) × [0, r): a needle whose box holds none is passed over at once.
        const size_t sc = size_t(g.tcols) + 1;
        std::vector<u32> pre(sc * (size_t(g.trows) + 1), 0);
        for (int r = 0; r < g.trows; r++)
            for (int c = 0; c < g.tcols; c++)
                pre[size_t(r + 1) * sc + size_t(c + 1)] = pre[size_t(r) * sc + size_t(c + 1)] + pre[size_t(r + 1) * sc + size_t(c)] -
                                                          pre[size_t(r) * sc + size_t(c)] + u32(want[size_t(r) * size_t(g.tcols) + size_t(c)]);
        auto any_in = [&](const Pt *q) {
            const double x0 = std::min({q[0].x, q[1].x, q[2].x}), x1 = std::max({q[0].x, q[1].x, q[2].x});
            const double v0 = std::min({q[0].y, q[1].y, q[2].y}), v1 = std::max({q[0].y, q[1].y, q[2].y});
            if (!(x1 >= 0) || !(v1 >= 0) || !(x0 < W) || !(v0 < h)) return false;
            const size_t c0 = size_t(std::max(x0, 0.0) / TILE), c1 = size_t(std::min(int(x1 / TILE), g.tcols - 1)) + 1;
            const size_t r0 = size_t(std::max(v0, 0.0) / TILE), r1 = size_t(std::min(int(v1 / TILE), g.trows - 1)) + 1;
            return pre[r1 * sc + c1] - pre[r0 * sc + c1] - pre[r1 * sc + c0] + pre[r0 * sc + c0] > 0;
        };
        for (u32 wi = 0; wi < ws.size(); wi++) {
            const Worker &w = ws[wi];
            for (u32 i = 0; i < w.needles.size(); i++)
                if (any_in(w.needles[i].p))
                    touched(w.needles[i].p, 3, g, [&](int t) { if (slot[size_t(t)] >= 0) refs.push_back({slot[size_t(t)], wi, i, false}); });
            for (u32 i = 0, from = 0; i < w.ends.size(); from = w.ends[i++])
                touched(&w.corners[from], int(w.ends[i] - from), g, [&](int t) { if (slot[size_t(t)] >= 0) refs.push_back({slot[size_t(t)], wi, i, true}); });
        }
        std::stable_sort(refs.begin(), refs.end(), [](const Ref &a, const Ref &b) { return a.tile < b.tile; });
        std::vector<size_t> rs(chosen.size() + 1, 0);
        for (const Ref &r : refs) rs[size_t(r.tile) + 1]++;
        for (size_t i = 0; i < chosen.size(); i++) rs[i + 1] += rs[i];
        lev16.assign(chosen.size() * TILE * TILE, 0);
        Pool::get().parallel_for(int(chosen.size()), [&](int ci) {
            const int t = chosen[size_t(ci)];
            const double ox = double(t % g.tcols * TILE), oy = double(t / g.tcols * TILE);
            u64 mask[TS][TS / 64] = {};
            auto fill = [&](const Pt *pts, int n) {
                Pt loc[MAX_SIDES];
                double lo = HUGE_VAL, hi = -HUGE_VAL;
                for (int i = 0; i < n; i++) {
                    loc[i] = {(pts[i].x - ox) * SUB, (pts[i].y - oy) * SUB};
                    lo = std::min(lo, loc[i].y), hi = std::max(hi, loc[i].y);
                }
                auto first = [](double v) { return int(std::clamp(std::ceil(v - 0.5), 0.0, double(TS))); };
                for (int r = first(lo); r < first(hi); r++) {
                    const double y = r + 0.5;
                    double left = HUGE_VAL, right = -HUGE_VAL;
                    for (int i = 0; i < n; i++) {
                        const Pt &a = loc[i], &b = loc[(i + 1) % n];
                        if ((a.y <= y) != (b.y <= y)) {
                            const double x = a.x + (y - a.y) * (b.x - a.x) / (b.y - a.y);
                            left = std::min(left, x), right = std::max(right, x);
                        }
                    }
                    if (!(left < right)) continue;
                    const int a = first(left), e = first(right);
                    for (int i = a; i < e;) {
                        const int wd = i / 64, b0 = i % 64, nb = std::min(64 - b0, e - i);
                        mask[r][wd] |= (nb == 64 ? ~u64(0) : ((u64(1) << nb) - 1)) << b0;
                        i += nb;
                    }
                }
            };
            for (size_t k = rs[size_t(ci)]; k < rs[size_t(ci) + 1]; k++) {
                const Ref &r = refs[k];
                const Worker &w = ws[r.worker];
                if (r.shape) {
                    const u32 from = r.index ? w.ends[r.index - 1] : 0;
                    fill(&w.corners[from], int(w.ends[r.index] - from));
                } else {
                    fill(w.needles[r.index].p, 3);
                }
            }
            u16 *lv = &lev16[size_t(ci) * TILE * TILE];
            for (int py = 0; py < TILE; py++)
                for (int px = 0; px < TILE; px++) {
                    int c = 0;
                    for (int r = py * SUB; r < (py + 1) * SUB; r++) {
                        const int b = px * SUB;
                        c += __builtin_popcountll((mask[r][b / 64] >> (b % 64)) & ((u64(1) << SUB) - 1));
                    }
                    lv[py * TILE + px] = u16(c);
                }
        });
    }
    // The mask: per pixel the exact tile's samples or the model.
    m.y0 = y0;
    m.h = h;
    m.row.assign(size_t(h) + 1, 0);
    const int nb = std::max(1, std::min(h / 16, 32));
    std::vector<std::vector<Span>> parts(static_cast<size_t>(nb));
    Pool::get().parallel_for(nb, [&](int b) {
        const int ra = int(i64(h) * b / nb), rb = int(i64(h) * (b + 1) / nb);
        auto &sp = parts[size_t(b)];
        for (int r = ra; r < rb; r++) {
            const u32 first = u32(sp.size());
            m.row[size_t(r)] = first;
            for (int x = 0; x < W; x++) {
                const int s = slot[size_t(r / TILE) * size_t(g.tcols) + size_t(x / TILE)];
                const float a = s >= 0 ? float(lev16[size_t(s) * TILE * TILE + size_t(r % TILE) * TILE + size_t(x % TILE)]) / float(SUB * SUB)
                                       : float(model(area[size_t(r) * size_t(W) + size_t(x)]));
                if (!(a > 0.f)) continue;
                if (sp.size() > first && sp.back().x1 == x && sp.back().a == a) sp.back().x1 = x + 1;
                else sp.push_back({x, x + 1, a});
            }
        }
    });
    size_t tot = 0;
    for (const auto &v : parts) tot += v.size();
    m.spans.reserve(tot);
    for (int b = 0; b < nb; b++) {
        const int ra = int(i64(h) * b / nb), rb = int(i64(h) * (b + 1) / nb);
        const u32 base = u32(m.spans.size());
        for (int r = ra; r < rb; r++) m.row[size_t(r)] += base;
        m.spans.insert(m.spans.end(), parts[size_t(b)].begin(), parts[size_t(b)].end());
    }
    m.row[size_t(h)] = u32(m.spans.size());
    return true;
}

}  // namespace parrocha
