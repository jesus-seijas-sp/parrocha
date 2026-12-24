#include "raster.hpp"
#include "../base/pool.hpp"
#include <atomic>
#include <chrono>
#include <memory>
#include <thread>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(__linux__)
#include <sys/mman.h>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace parrocha {
namespace {

// PARROCHA_NOSTEEP4=1: the walk's batched steep runs off (Acc::queue).
const bool no_steep4 = getenv("PARROCHA_NOSTEEP4") != nullptr;
// PARROCHA_NORUN4AVX=1: the batched steep rows computed lane by lane in plain C++ (Acc::run4_avx2).
[[maybe_unused]] const bool no_run4avx = getenv("PARROCHA_NORUN4AVX") != nullptr;
// PARROCHA_NOSHALLOW4=1: shallow edges are not batched (Acc::Run).
[[maybe_unused]] const bool no_shallow4 = getenv("PARROCHA_NOSHALLOW4") != nullptr;

struct Cell {
    i32 x;
    float d;
};

// Canvas rows where painting starts a group of rows (Canvas::drain: its bands' chunks), sorted.
struct RowGrid {
    std::vector<int> at;
    std::vector<int> last;  // per canvas row: index in `at` of the last grid row at or above it (-1: none)
    void build(int H) {
        last.assign(size_t(H) + 1, -1);
        for (size_t k = 0, y = 0; y <= size_t(H); y++) {
            while (k < at.size() && size_t(at[k]) <= y) k++;
            last[y] = int(k) - 1;
        }
    }
};

// A sparse path's edges, recorded instead of walked (rasterize with a plan): its cells can then be produced a few
// rows at a time (plan_rows, plan_runs), each row the same cells as the whole walk gives it, without holding the
// path's mask. seg() steps x from row to row (x += dxdy·dy); the walk is replayed from a checkpoint of x kept at
// each grid row the segment crosses, so the painting's row groups start right there.
struct SparsePlan {
    bool on = false;  // set by rasterize_plan when it recorded the path
    int y0 = 0, h = 0;  // the path's window rows (Acc's)
    double W = 0;
    Rule rule = Rule::NonZero;
    struct Seg {
        double px, py, qy, dxdy, dir;
        int ystart, yend;
        u32 ck;  // checkpoints in `ck`: x where the segment enters grid rows k0, k0 + 1, ... (window rows > ystart)
        int k0;
    };
    std::vector<Seg> segs;
    std::vector<double> ck;
    const RowGrid *grid = nullptr;
    void clear() { segs.clear(); ck.clear(); }
    void checkpoints(const RowGrid &g);
    // Window row and x of the latest checkpoint (or the start) of s at or above window row r (>= s.ystart).
    void from(const Seg &s, int r, int &y, double &x) const {
        y = s.ystart, x = s.px;
        const int k = grid->last[size_t(y0 + r)];
        if (k >= s.k0) y = grid->at[size_t(k)] - y0, x = ck[s.ck + u32(k - s.k0)];
    }
};

// Signed-area accumulation (font-rs style), but sparse: every "row[x] += d" becomes a cell of its row.
// A running sum of a row's cells sorted by x gives each pixel's winding-weighted coverage.
struct Acc {
    int y0, h;
    double W;  // canvas width: x is clamped to [0, W]
    std::vector<u32> row_of;  // per cell (sparse mode)
    std::vector<Cell> cells;
    std::vector<float> dense;  // dense mode: (W + 2) × h; used when the path touches many pixels
    size_t stride = 0;
    float *dp = nullptr;  // dense rows [y0, y0 + h) (dense.data() or a band of another Acc's buffer)
    // Optional run buffer beside dp (same layout): a constant c over cells [a, b) of a row is dd[a] += c,
    // dd[b] -= c; the cell values are then dp[x] + (prefix sum of dd up to x). Long shallow edges cost O(1)/row.
    float *ddp = nullptr;
    SparsePlan *plan = nullptr;  // record the segments (and x checkpoints) instead of walking them

    [[gnu::always_inline]] void put(int y, int x, double d) {
        if (stride) {
            dp[size_t(y) * stride + size_t(x)] += float(d);
            return;
        }
        row_of.push_back(u32(y));
        cells.push_back({x, float(d)});
    }

    void line(double ax, double ay, double bx, double by) {
        ay -= y0;
        by -= y0;
        if (ay == by) return;
        double dir = 1;
        if (ay > by) {
            std::swap(ax, bx);
            std::swap(ay, by);
            dir = -1;
        }
        if (by <= 0 || ay >= h) return;
        double dxdy = (bx - ax) / (by - ay);
        if (ay < 0) {
            ax += -ay * dxdy;
            ay = 0;
        }
        if (by > h) {
            bx -= (by - h) * dxdy;
            by = h;
        }
        // Split at x = 0 and x = W; parts outside are pinned to the edge (left: keeps winding for the row,
        // right: contributes to no visible pixel).
        double ts[4];
        int nt = 0;
        ts[nt++] = 0;
        if ((ax - 0) * (bx - 0) < 0) ts[nt++] = (0 - ax) / (bx - ax);
        if ((ax - W) * (bx - W) < 0) ts[nt++] = (W - ax) / (bx - ax);
        ts[nt++] = 1;
        if (nt == 4 && ts[1] > ts[2]) std::swap(ts[1], ts[2]);
        for (int k = 0; k + 1 < nt; k++) {
            double t0 = ts[k], t1 = ts[k + 1];
            double px = std::clamp(ax + (bx - ax) * t0, 0.0, W), py = ay + (by - ay) * t0;
            double qx = std::clamp(ax + (bx - ax) * t1, 0.0, W), qy = ay + (by - ay) * t1;
            if (nt == 2 && queue(px, py, qx, qy, dir)) return;
            flush();
            seg(px, py, qx, qy, dir);
        }
    }

    // x after row y (dy of the row inside [py, qy]), as every row of seg steps it.
    [[gnu::always_inline]] double next_x(int y, double x, double py, double qy, double dxdy) const {
        double dy = std::min(double(y + 1), qy) - std::max(double(y), py);
        return std::clamp(x + dxdy * dy, 0.0, W);
    }

    // The cells of row y of a segment (as step), with put(y, x, d) taking each cell. x is where it enters the row;
    // it moves on to where it leaves.
    template <class P>
    [[gnu::always_inline]] void step_to(int y, double &x, double py, double qy, double dxdy, double dir, P &&put) {
        double dy = std::min(double(y + 1), qy) - std::max(double(y), py);
        double xnext = std::clamp(x + dxdy * dy, 0.0, W);
        double d = dy * dir;
        double x0 = std::min(x, xnext), x1 = std::max(x, xnext);
        double x0f = std::floor(x0);
        int x0i = int(x0f);
        int x1i = int(std::ceil(x1));
        if (x1i <= x0i + 1) {
            double xmf = 0.5 * (x + xnext) - x0f;
            put(y, x0i, d - d * xmf);
            put(y, x0i + 1, d * xmf);
        } else {
            double s = 1.0 / (x1 - x0);
            double x0fr = x0 - x0f;
            double a0 = 0.5 * s * (1 - x0fr) * (1 - x0fr);
            double x1f = x1 - std::ceil(x1) + 1;
            double am = 0.5 * s * x1f * x1f;
            put(y, x0i, d * a0);
            if (x1i == x0i + 2) {
                put(y, x0i + 1, d * (1 - a0 - am));
            } else {
                double a1 = s * (1.5 - x0fr);
                put(y, x0i + 1, d * (a1 - a0));
                if (ddp && x1i - x0i > 10) {
                    float *dr = ddp + size_t(y) * stride;
                    dr[x0i + 2] += float(d * s);
                    dr[x1i - 1] -= float(d * s);
                } else {
                    for (int xi = x0i + 2; xi < x1i - 1; xi++) put(y, xi, d * s);
                }
                double a2 = a1 + double(x1i - x0i - 3) * s;
                put(y, x1i - 1, d * (1 - a2 - am));
            }
            put(y, x1i, d * am);
        }
        x = xnext;
    }

    // Rows [r0, r1) of a recorded segment: x from its checkpoint, stepped (without cells) up to r0.
    void replay(const SparsePlan &pl, const SparsePlan::Seg &s, int r0, int r1) {
        int y;
        double x;
        pl.from(s, std::max(r0, s.ystart), y, x);
        for (; y < r0; y++) x = next_x(y, x, s.py, s.qy, s.dxdy);
        for (const int e = std::min(r1, s.yend); y < e; y++) step(y, x, s.dxdy, s.py, s.qy, s.dir);
    }

    // Steep runs, four edges at a time. A long steep edge spends its time in the dense loop of seg(), one row after
    // another, each row's x waiting on the last (add, then clamp). Four consecutive edges that share rows instead
    // step together, row by row in path order, so their chains overlap and their arithmetic vectorises. Every cell
    // still takes its additions in the order of the path: an edge adds to a cell once per row, and at each row the
    // four edges add in their order; rows outside the shared ones run edge by edge, as in seg(). Only edges whose
    // x stays a pixel or two inside the canvas qualify (no clamp to drop), so each value is computed exactly as
    // seg() computes it: the same image.
    //
    // Shallow runs (1 <= |dx/dy| <= 5, x moving one to five pixels a row) batch the same way where AVX2 is at hand:
    // at each whole row the four edges' values are computed together, each edge's cells (at most seven) are one
    // vector, and the four are added in order into a 16-cell window held in registers (Acc::run4s_avx2). Their x
    // stays 20 pixels inside the right edge, so the window never reaches past the row. PARROCHA_NOSHALLOW4=1.
    struct Run {
        double px, py, qx, qy, dir, dxdy, x;
        int ystart, yend, ya, yb;
        bool steep;
    };
    Run q_[4];
    int nq_ = 0;
    bool batch = false;  // set by the walk for big dense paths

    bool queue(double px, double py, double qx, double qy, double dir) {
        if (!batch || !stride) return false;
        if (qy <= py) return true;  // adds nothing (as seg())
        Run r{px, py, qx, qy, dir, (qx - px) / (qy - py), px, std::max(0, int(std::floor(py))), std::min(h, int(std::ceil(qy))), 0, 0, true};
        r.ya = std::max(0, int(std::ceil(py)));
        r.yb = std::min(r.yend, int(std::floor(qy)));
        if (r.yb - r.ya < 8 || !(std::fmin(px, qx) >= 1)) return false;
        const double adx = std::fabs(r.dxdy);
        if (adx < 1) {
            if (!(std::fmax(px, qx) <= W - 2)) return false;
        } else {
#if defined(__AVX2__)
            if (no_shallow4 || !(adx <= 5) || !(std::fmax(px, qx) <= W - 20)) return false;
            r.steep = false;
#else
            return false;
#endif
        }
        if (nq_ && q_[0].steep != r.steep) flush();  // a batch is of one kind
        q_[nq_++] = r;
        if (nq_ == 4) run4();
        return true;
    }

    // The queued edges, in order (before any edge that does not queue).
    void flush() {
        for (int k = 0; k < nq_; k++) seg(q_[k].px, q_[k].py, q_[k].qx, q_[k].qy, q_[k].dir);
        nq_ = 0;
    }

    void run4() {
        nq_ = 0;
        int Y0 = 0, Y1 = h;
        for (const Run &r : q_) Y0 = std::max(Y0, r.ya), Y1 = std::min(Y1, r.yb);
        if (Y1 - Y0 < 4) {
            for (const Run &r : q_) seg(r.px, r.py, r.qx, r.qy, r.dir);
            return;
        }
        for (Run &r : q_) seg_rows(r, r.ystart, Y0);
        double x[4], dd[4], dir[4];
        for (int k = 0; k < 4; k++) x[k] = q_[k].x, dd[k] = q_[k].dxdy, dir[k] = q_[k].dir;
#if defined(__AVX2__)
        if (!q_[0].steep) {
            run4s_avx2(Y0, Y1, x, dd, dir);
            for (int k = 0; k < 4; k++) q_[k].x = x[k];
            for (Run &r : q_) seg_rows(r, Y1, r.yend);
            return;
        }
#endif
#if defined(__AVX2__)
        if (!no_run4avx) {
            run4_avx2(Y0, Y1, x, dd, dir);
            Y0 = Y1;
        }
#endif
        for (int y = Y0; y < Y1; y++) {
            float *rb = dp + size_t(y) * stride;
            float v0[4], v1[4], v2[4];
            int xi[4];
            for (int k = 0; k < 4; k++) {  // seg()'s dense steep row, both cases computed, one kept
                double xnext = x[k] + dd[k];  // stays in [1, W - 2]: the clamp is a no-op
                double x0 = std::min(x[k], xnext), x1 = std::max(x[k], xnext);
                double x0f = std::floor(x0);
                double xmf = 0.5 * (x[k] + xnext) - x0f;
                double s = 1.0 / (x1 - x0);
                double x0fr = x0 - x0f;
                double a0 = 0.5 * s * (1 - x0fr) * (1 - x0fr);
                double c1 = std::ceil(x1);
                double x1f = x1 - c1 + 1;
                double am = 0.5 * s * x1f * x1f;
                const bool two = c1 <= x0f + 1;
                v0[k] = two ? float(dir[k] - dir[k] * xmf) : float(dir[k] * a0);
                v1[k] = two ? float(dir[k] * xmf) : float(dir[k] * (1 - a0 - am));
                v2[k] = two ? 0.f : float(dir[k] * am);  // + 0 leaves a cell as it is (a cell is never -0)
                xi[k] = int(x0f);
                x[k] = xnext;
            }
            // The four edges mostly share their cells (a needle's two sides, its neighbour's): adding them one after
            // the other in memory chains each cell's load on the last store. Within a 4-cell window their sums are
            // taken in registers, in the same order (+ 0 where an edge adds nothing), and stored once.
            const int base = std::min(std::min(xi[0], xi[1]), std::min(xi[2], xi[3]));
            if (std::max(std::max(xi[0], xi[1]), std::max(xi[2], xi[3])) - base <= 1) {
                float *row = rb + base;
                float w0 = row[0], w1 = row[1], w2 = row[2], w3 = row[3];
                for (int k = 0; k < 4; k++) {
                    const bool o = xi[k] != base;
                    w0 += o ? 0.f : v0[k];
                    w1 += o ? v0[k] : v1[k];
                    w2 += o ? v1[k] : v2[k];
                    w3 += o ? v2[k] : 0.f;
                }
                row[0] = w0, row[1] = w1, row[2] = w2, row[3] = w3;
            } else {
                for (int k = 0; k < 4; k++) {
                    float *row = rb + xi[k];
                    row[0] += v0[k];
                    row[1] += v1[k];
                    row[2] += v2[k];
                }
            }
        }
        for (int k = 0; k < 4; k++) q_[k].x = x[k];
        for (Run &r : q_) seg_rows(r, Y1, r.yend);
    }

#if defined(__AVX2__)
    // run4()'s rows [Y0, Y1), the four edges in the lanes of one vector: the same operations on each lane (min and
    // max as std::min/max pick, IEEE double throughout, then rounded to float), so the same values. In the 4-cell
    // window each edge's three values are one vector, shifted one cell where it starts one further right, and the
    // window takes the four in order.
    [[gnu::noinline]] void run4_avx2(int Y0, int Y1, double *xs, const double *dds, const double *dirs) {
        __m256d x = _mm256_loadu_pd(xs);
        const __m256d dd = _mm256_loadu_pd(dds), dir = _mm256_loadu_pd(dirs);
        const __m256d one = _mm256_set1_pd(1.0), half = _mm256_set1_pd(0.5);
        for (int y = Y0; y < Y1; y++) {
            float *rb = dp + size_t(y) * stride;
            const __m256d xnext = _mm256_add_pd(x, dd);
            const __m256d x0 = _mm256_min_pd(xnext, x), x1 = _mm256_max_pd(xnext, x);
            const __m256d x0f = _mm256_floor_pd(x0);
            const __m256d xmf = _mm256_sub_pd(_mm256_mul_pd(half, _mm256_add_pd(x, xnext)), x0f);
            const __m256d s = _mm256_div_pd(one, _mm256_sub_pd(x1, x0));
            const __m256d x0fr = _mm256_sub_pd(x0, x0f);
            const __m256d hs = _mm256_mul_pd(half, s), u = _mm256_sub_pd(one, x0fr);
            const __m256d a0 = _mm256_mul_pd(_mm256_mul_pd(hs, u), u);
            const __m256d c1 = _mm256_ceil_pd(x1);
            const __m256d x1f = _mm256_add_pd(_mm256_sub_pd(x1, c1), one);
            const __m256d am = _mm256_mul_pd(_mm256_mul_pd(hs, x1f), x1f);
            const __m256d two = _mm256_cmp_pd(c1, _mm256_add_pd(x0f, one), _CMP_LE_OQ);
            const __m256d dxm = _mm256_mul_pd(dir, xmf);
            const __m128 v0 = _mm256_cvtpd_ps(_mm256_blendv_pd(_mm256_mul_pd(dir, a0), _mm256_sub_pd(dir, dxm), two));
            const __m128 v1 = _mm256_cvtpd_ps(
                _mm256_blendv_pd(_mm256_mul_pd(dir, _mm256_sub_pd(_mm256_sub_pd(one, a0), am)), dxm, two));
            const __m128 v2 = _mm256_cvtpd_ps(_mm256_blendv_pd(_mm256_mul_pd(dir, am), _mm256_setzero_pd(), two));
            const __m128i xi = _mm256_cvttpd_epi32(x0f);
            x = xnext;
            alignas(16) int xa[4];
            _mm_store_si128(reinterpret_cast<__m128i *>(xa), xi);
            // Lane minimum and maximum of xi.
            __m128i mn = _mm_min_epi32(xi, _mm_shuffle_epi32(xi, 0x4E)), mx = _mm_max_epi32(xi, _mm_shuffle_epi32(xi, 0x4E));
            mn = _mm_min_epi32(mn, _mm_shuffle_epi32(mn, 0xB1));
            mx = _mm_max_epi32(mx, _mm_shuffle_epi32(mx, 0xB1));
            const int base = _mm_cvtsi128_si32(mn);
            if (_mm_cvtsi128_si32(mx) - base <= 1) {
                __m128 t0 = v0, t1 = v1, t2 = v2, t3 = _mm_setzero_ps();
                _MM_TRANSPOSE4_PS(t0, t1, t2, t3);  // t_k = (v0[k], v1[k], v2[k], 0)
                const __m128 o = _mm_castsi128_ps(_mm_cmpgt_epi32(xi, mn));  // lanes one cell further right
                float *row = rb + base;
                __m128 w = _mm_loadu_ps(row);
                const __m128 tk[4] = {t0, t1, t2, t3};
                for (int k = 0; k < 4; k++) {
                    const __m128 sh = _mm_castsi128_ps(_mm_slli_si128(_mm_castps_si128(tk[k]), 4));
                    const __m128 ok = _mm_castsi128_ps(_mm_shuffle_epi32(_mm_castps_si128(o), k * 0x55));
                    w = _mm_add_ps(w, _mm_blendv_ps(tk[k], sh, ok));
                }
                _mm_storeu_ps(row, w);
            } else {
                alignas(16) float a[3][4];
                _mm_store_ps(a[0], v0);
                _mm_store_ps(a[1], v1);
                _mm_store_ps(a[2], v2);
                for (int k = 0; k < 4; k++) {
                    float *row = rb + xa[k];
                    row[0] += a[0][k];
                    row[1] += a[1][k];
                    row[2] += a[2][k];
                }
            }
        }
        _mm256_storeu_pd(xs, x);
    }
#endif

#if defined(__AVX2__)
    // run4()'s whole rows [Y0, Y1) of four shallow edges (see Run). Per row, the values of seg()'s step() for a
    // whole row (dy = 1, d = dir, no clamp), lane by lane as step_to() computes them, rounded to float; then each
    // edge's cells as a vector (cell j from its first: 0 and 1 the ends' neighbours, then the middle ones, the
    // second last and the last; + 0 past its end) shifted into the window. A row whose edges spread over more than
    // 8 cells, or with an edge of more than 8 cells, runs edge by edge through step().
    [[gnu::noinline]] void run4s_avx2(int Y0, int Y1, double *xs, const double *dds, const double *dirs) {
        __m256d x = _mm256_loadu_pd(xs);
        const __m256d dd = _mm256_loadu_pd(dds), dir = _mm256_loadu_pd(dirs);
        const __m256d one = _mm256_set1_pd(1.0), half = _mm256_set1_pd(0.5), three = _mm256_set1_pd(3.0),
                      onehalf = _mm256_set1_pd(1.5);
        const __m256i jv = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), seven = _mm256_set1_epi32(7),
                      eight = _mm256_set1_epi32(8);
        const __m256i ge2 = _mm256_cmpgt_epi32(jv, _mm256_set1_epi32(1));
        for (int y = Y0; y < Y1; y++) {
            const __m256d xnext = _mm256_add_pd(x, dd);
            const __m256d x0 = _mm256_min_pd(xnext, x), x1 = _mm256_max_pd(xnext, x);
            const __m256d x0f = _mm256_floor_pd(x0), c1 = _mm256_ceil_pd(x1);
            const __m128i xi0 = _mm256_cvttpd_epi32(x0f), nv = _mm_sub_epi32(_mm256_cvttpd_epi32(c1), xi0);
            __m128i mn = _mm_min_epi32(xi0, _mm_shuffle_epi32(xi0, 0x4E)), mx = _mm_max_epi32(xi0, _mm_shuffle_epi32(xi0, 0x4E));
            mn = _mm_min_epi32(mn, _mm_shuffle_epi32(mn, 0xB1));
            mx = _mm_max_epi32(mx, _mm_shuffle_epi32(mx, 0xB1));
            __m128i nmx = _mm_max_epi32(nv, _mm_shuffle_epi32(nv, 0x4E));
            nmx = _mm_max_epi32(nmx, _mm_shuffle_epi32(nmx, 0xB1));
            const int base = _mm_cvtsi128_si32(mn);
            if (_mm_cvtsi128_si32(mx) - base > 8 || _mm_cvtsi128_si32(nmx) > 7) {
                alignas(32) double xa[4];
                _mm256_store_pd(xa, x);
                for (int k = 0; k < 4; k++) step(y, xa[k], q_[k].dxdy, q_[k].py, q_[k].qy, q_[k].dir);
                x = _mm256_load_pd(xa);
                continue;
            }
            const __m256d xmf = _mm256_sub_pd(_mm256_mul_pd(half, _mm256_add_pd(x, xnext)), x0f);
            const __m256d s = _mm256_div_pd(one, _mm256_sub_pd(x1, x0));
            const __m256d x0fr = _mm256_sub_pd(x0, x0f);
            const __m256d hs = _mm256_mul_pd(half, s), u = _mm256_sub_pd(one, x0fr);
            const __m256d a0 = _mm256_mul_pd(_mm256_mul_pd(hs, u), u);
            const __m256d x1f = _mm256_add_pd(_mm256_sub_pd(x1, c1), one);
            const __m256d am = _mm256_mul_pd(_mm256_mul_pd(hs, x1f), x1f);
            const __m256d a1 = _mm256_mul_pd(s, _mm256_sub_pd(onehalf, x0fr));
            const __m256d nd = _mm256_cvtepi32_pd(nv);
            const __m256d a2 = _mm256_add_pd(a1, _mm256_mul_pd(_mm256_sub_pd(nd, three), s));
            const __m256d two = _mm256_cmp_pd(nd, one, _CMP_LE_OQ), n2 = _mm256_cmp_pd(nd, _mm256_set1_pd(2.0), _CMP_EQ_OQ);
            const __m256d dxm = _mm256_mul_pd(dir, xmf);
            const __m128 F0 = _mm256_cvtpd_ps(_mm256_blendv_pd(_mm256_mul_pd(dir, a0), _mm256_sub_pd(dir, dxm), two));
            const __m256d f1n = _mm256_blendv_pd(_mm256_mul_pd(dir, _mm256_sub_pd(a1, a0)),
                                                 _mm256_mul_pd(dir, _mm256_sub_pd(_mm256_sub_pd(one, a0), am)), n2);
            const __m128 F1 = _mm256_cvtpd_ps(_mm256_blendv_pd(f1n, dxm, two));
            const __m128 Fm = _mm256_cvtpd_ps(_mm256_mul_pd(dir, s));
            const __m128 Fl2 = _mm256_cvtpd_ps(_mm256_mul_pd(dir, _mm256_sub_pd(_mm256_sub_pd(one, a2), am)));
            const __m128 Fl = _mm256_cvtpd_ps(_mm256_mul_pd(dir, am));
            x = xnext;
            alignas(16) int na[4], oa[4];
            _mm_store_si128(reinterpret_cast<__m128i *>(na), nv);
            _mm_store_si128(reinterpret_cast<__m128i *>(oa), _mm_sub_epi32(xi0, mn));
            float *row = dp + size_t(y) * stride + base;
            __m256 wlo = _mm256_loadu_ps(row), whi = _mm256_loadu_ps(row + 8);
            auto lane = [](__m128 v, int k) {
                switch (k) {
                case 0: return _mm256_broadcastss_ps(v);
                case 1: return _mm256_broadcastss_ps(_mm_shuffle_ps(v, v, 0x55));
                case 2: return _mm256_broadcastss_ps(_mm_shuffle_ps(v, v, 0xAA));
                default: return _mm256_broadcastss_ps(_mm_shuffle_ps(v, v, 0xFF));
                }
            };
            for (int k = 0; k < 4; k++) {
                const __m256i n = _mm256_set1_epi32(na[k]), o = _mm256_set1_epi32(oa[k]);
                const __m256i mid = _mm256_and_si256(ge2, _mm256_cmpgt_epi32(_mm256_sub_epi32(n, _mm256_set1_epi32(1)), jv));
                const __m256i l2 = _mm256_and_si256(ge2, _mm256_cmpeq_epi32(jv, _mm256_sub_epi32(n, _mm256_set1_epi32(1))));
                const __m256i l1 = _mm256_and_si256(ge2, _mm256_cmpeq_epi32(jv, n));
                __m256 v = _mm256_and_ps(lane(Fm, k), _mm256_castsi256_ps(mid));
                v = _mm256_blendv_ps(v, lane(Fl2, k), _mm256_castsi256_ps(l2));
                v = _mm256_blendv_ps(v, lane(Fl, k), _mm256_castsi256_ps(l1));
                v = _mm256_blend_ps(v, lane(F1, k), 0x02);
                v = _mm256_blend_ps(v, lane(F0, k), 0x01);
                // Cell j of the edge is window cell o + j: the low half takes j = p - o, the high one j = p + 8 - o.
                const __m256 lo = _mm256_and_ps(_mm256_permutevar8x32_ps(v, _mm256_and_si256(_mm256_sub_epi32(jv, o), seven)),
                                                _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_add_epi32(jv, _mm256_set1_epi32(1)), o)));
                const __m256 hi = _mm256_and_ps(_mm256_permutevar8x32_ps(v, _mm256_and_si256(_mm256_sub_epi32(_mm256_add_epi32(jv, eight), o), seven)),
                                                _mm256_castsi256_ps(_mm256_cmpgt_epi32(o, jv)));
                wlo = _mm256_add_ps(wlo, lo);
                whi = _mm256_add_ps(whi, hi);
            }
            _mm256_storeu_ps(row, wlo);
            _mm256_storeu_ps(row + 8, whi);
        }
        _mm256_storeu_pd(xs, x);
    }
#endif

    // seg()'s rows [ya, yb) of a queued edge, continuing its x.
    void seg_rows(Run &r, int ya, int yb) {
        double x = r.x;
        const double dxdy = r.dxdy, py = r.py, qy = r.qy, dir = r.dir;
        for (int y = std::max(ya, r.ystart); y < yb; y++) {
            if (!r.steep || y < r.ya || y >= r.yb) {
                step(y, x, dxdy, py, qy, dir);
                continue;
            }
            double xnext = std::clamp(x + dxdy, 0.0, W);
            double x0 = std::min(x, xnext), x1 = std::max(x, xnext);
            double x0f = std::floor(x0);
            int x0i = int(x0f);
            float *row = dp + size_t(y) * stride + size_t(x0i);
            if (int(std::ceil(x1)) <= x0i + 1) {
                double xmf = 0.5 * (x + xnext) - x0f;
                row[0] += float(dir - dir * xmf);
                row[1] += float(dir * xmf);
            } else {
                double s = 1.0 / (x1 - x0);
                double x0fr = x0 - x0f;
                double a0 = 0.5 * s * (1 - x0fr) * (1 - x0fr);
                double x1f = x1 - std::ceil(x1) + 1;
                double am = 0.5 * s * x1f * x1f;
                row[0] += float(dir * a0);
                row[1] += float(dir * (1 - a0 - am));
                row[2] += float(dir * am);
            }
            x = xnext;
        }
        r.x = x;
    }

    void seg(double px, double py, double qx, double qy, double dir) {
        if (qy <= py) return;
        double dxdy = (qx - px) / (qy - py);
        double x = px;
        int yend = std::min(h, int(std::ceil(qy)));
        int ystart = std::max(0, int(std::floor(py)));
        if (plan) {  // checkpoints: SparsePlan::checkpoints, after the walk
            if (yend > ystart) plan->segs.push_back({px, py, qy, dxdy, dir, ystart, yend, 0, 0});
            return;
        }
        int y = ystart;
        // Dense steep runs: whole rows (dy = 1) whose x moves less than one pixel put two or three cells; the same
        // arithmetic as step(), without its per-row branches.
        if (stride && std::fabs(dxdy) < 1) {
            int ya = std::max(0, int(std::ceil(py))), yb = std::min(yend, int(std::floor(qy)));
            for (; y < ya && y < yend; y++) step(y, x, dxdy, py, qy, dir);
            for (; y < yb; y++) {
                double xnext = std::clamp(x + dxdy, 0.0, W);
                double x0 = std::min(x, xnext), x1 = std::max(x, xnext);
                double x0f = std::floor(x0);
                int x0i = int(x0f);
                float *row = dp + size_t(y) * stride + size_t(x0i);
                if (int(std::ceil(x1)) <= x0i + 1) {
                    double xmf = 0.5 * (x + xnext) - x0f;
                    row[0] += float(dir - dir * xmf);
                    row[1] += float(dir * xmf);
                } else {
                    double s = 1.0 / (x1 - x0);
                    double x0fr = x0 - x0f;
                    double a0 = 0.5 * s * (1 - x0fr) * (1 - x0fr);
                    double x1f = x1 - std::ceil(x1) + 1;
                    double am = 0.5 * s * x1f * x1f;
                    row[0] += float(dir * a0);
                    row[1] += float(dir * (1 - a0 - am));
                    row[2] += float(dir * am);
                }
                x = xnext;
            }
        }
        for (; y < yend; y++) step(y, x, dxdy, py, qy, dir);
    }

    // One row of an edge (y in [py, qy)), from x on; x moves on to the row's end.
    inline void step(int y, double &x, double dxdy, double py, double qy, double dir) {
        step_to(y, x, py, qy, dxdy, dir, [this](int yy, int xx, double d) { put(yy, xx, d); });
    }
};

// x at each grid row of every segment: the rows' steps (Acc::next_x), four segments at a time (each is one long
// chain of dependent additions; interleaved, they overlap).
void SparsePlan::checkpoints(const RowGrid &g) {
    grid = &g;
    size_t nck = 0;
    for (Seg &s : segs) {
        // Grid rows strictly inside the segment's rows (ystart, yend).
        s.k0 = g.last[size_t(y0 + s.ystart)] + 1;
        const int k1 = g.last[size_t(y0 + s.yend - 1)] + 1;
        s.ck = u32(nck);
        nck += size_t(std::max(0, k1 - s.k0));
    }
    ck.resize(nck);
    Acc a{};
    a.W = W;
    const int ng_at = int(g.at.size());
    for (size_t gi = 0; gi < segs.size(); gi += 4) {
        const size_t ng = std::min<size_t>(4, segs.size() - gi);
        int y[4], e[4], k[4], tg[4];
        double x[4];
        int top = 0;
        for (size_t j = 0; j < 4; j++) {
            const Seg &s = segs[gi + std::min(j, ng - 1)];
            y[j] = s.ystart, e[j] = j < ng ? s.yend : s.ystart, x[j] = s.px, k[j] = s.k0;
            tg[j] = k[j] < ng_at ? g.at[size_t(k[j])] - y0 : INT32_MAX;
            top = std::max(top, e[j] - y[j]);
        }
        for (int i = 0; i < top; i++) {
            for (size_t j = 0; j < 4; j++) {
                if (y[j] >= e[j]) continue;
                const Seg &s = segs[gi + j];
                if (y[j] == tg[j]) {
                    ck[s.ck + u32(k[j] - s.k0)] = x[j];
                    k[j]++;
                    tg[j] = k[j] < ng_at ? g.at[size_t(k[j])] - y0 : INT32_MAX;
                }
                x[j] = a.next_x(y[j], x[j], s.py, s.qy, s.dxdy);
                y[j]++;
            }
        }
    }
}

// Non-zero union of a path whose pieces overlap below pixel scale (Rule::Dust). The cell accumulation gives each
// pixel the exact signed area S of its pieces, which is the coverage of their union only where no two of them
// overlap: where they do, the shared ink is counted once per piece (and opposite windings cancel). So the winding
// number is also followed along sample lines, horizontal and vertical, L per pixel row and per pixel column: the
// path's crossings of a line, in cells of 1/256 px, summed from the left. Per pixel, GU is the length where the
// winding is non-zero and GS the winding-weighted length. Both sample the same places, so GU/|GS| is the share of
// the ink that is not counted twice, and the union's coverage is |S|·GU/|GS| (union_cover). Where nothing overlaps
// GU = |GS| exactly (whole cells), so a pixel keeps its exact area: shapes that only touch fill solid, with no
// seam. Where pieces do overlap, what is counted twice is measured, never assumed from the area. Lines in both
// directions: a sliver lying along one direction, which its lines may miss, is crossed by those of the other.
//
// Over the canvas rows [y0, y0 + H) of width W; writes GU and GS, averaged over the lines, to gu_out/gs_out (H rows
// of W, zeroed: the rows' share, then finish() adds the columns'). In tasks, so that it can share one parallel loop
// with other work (the walk, in rasterize): task(k) for every k < tasks(), each once, on any thread, taken in order
// of k; then finish(). union_lines() runs them on their own.
struct UnionLines {
    struct E {
        double x;   // x at line lf
        float dxl;  // its change per line (x is off by at most 1e-7 of the edge's run)
        i32 lf;     // lines [lf, ll)
        i32 ll : 31;
        u32 up : 1;  // direction bit
    };
    // One direction: the lines are rows 0..n-1 (line l at y = oy + (l + 0.5) / L) of the path, with x and y swapped
    // for the columns (tr), crossed over x in [0, w).
    struct Dir {
        bool tr;
        int n, w, fb, T, nb;
        double oy, ox, fx;
        i64 NL;
        std::vector<E> sorted;  // the edges that cross a line, by first line
        std::vector<i32> ends;  // sorted[i].ll, compact for the bands' scans
        std::vector<u32> first;  // per line: the first edge in sorted that starts there
        bool lanes32;
        std::vector<std::vector<E>> part;  // the preparation's chunks: their edges, their counts per first line
        std::vector<std::vector<u32>> cnt;
    };
    static constexpr int BL = 16, TS = 6, TW = 1 << TS;  // a band is 16 lines; a tile, 64 px
    // A thread's buffers, reused over the bands it runs.
    struct Scratch {
        // Per tile: the band's edges crossing in it, as indices into sorted (4 bytes a visit: a copy of the edge
        // would take hundreds of MB over the threads).
        std::vector<std::vector<u32>> tl;
        // Winding change per cell and line, the 16 lines of a cell side by side (64 bytes): a steep edge's crossings
        // of the band fall in one or two cache lines, and the 16 lines are summed from the left together. Spare
        // cells past the tile's end take what falls elsewhere; they rotate over 16, as adding into the one just
        // written would wait on that store.
        std::vector<i32> grid;
        u32 spare = 0;
    };

    const Polys &p;
    const int y0, H, W;
    float *gu_out, *gs_out;
    int L = 1, C = 1, nt = 0, m2 = 0;
    Dir dirs[2];
    std::vector<float> vu, vs;  // the columns' share, apart: the sum keeps the order rows + columns
    std::chrono::steady_clock::time_point t0;
    // Progress of the preparation: stage-1 chunks left per direction, stage-2 chunks left; state: which stages
    // are done (MID0, MID1: a direction's offsets; S2: all of stage 2) or CANCEL. Waits sleep on state.
    std::atomic<int> s1left[2], s2left{0};
    enum : u32 { MID0 = 1, MID1 = 2, S2 = 4, CANCEL = 8 };
    std::atomic<u32> state{0};
    void set(u32 bit) {
        state.fetch_or(bit, std::memory_order_acq_rel);
        state.notify_all();
    }
    bool wait(u32 bit) {  // false if cancelled first
        for (u32 st = state.load(std::memory_order_acquire); !(st & bit); st = state.load(std::memory_order_acquire)) {
            if (st & CANCEL) return false;
            state.wait(st, std::memory_order_acquire);
        }
        return true;
    }

    UnionLines(const Polys &p_, int y0_, int H_, int W_, float *gu_out_, float *gs_out_)
        : p(p_), y0(y0_), H(H_), W(W_), gu_out(gu_out_), gs_out(gs_out_) {
        static const int Lc = [] {
            // Two lines a pixel by default: with one, a direction whose lines run along thin overlapping slivers
            // sees them wholly or not at all (the ovillo's needle box came out striped; seed 164844808 at 1008 px,
            // dif 1.45 -> 1.01 for +35% of that page's time).
            const char *e = getenv("PARROCHA_UNIONLINES");
            if (!e) return 2;
            int l = 1;  // a power of two up to 16 (a band is 16 lines)
            while (l < 16 && 2 * l <= atoi(e)) l *= 2;
            return l;
        }();
        L = Lc;
        t0 = std::chrono::steady_clock::now();
        for (int di = 0; di < 2; di++) s1left[di] = 0;
        const size_t NP = p.pts.size();
        if (NP < 2 || p.starts.empty()) return;
        C = int(std::min<size_t>(64, NP / 8192 + 1));
        for (int di = 0; di < 2; di++) {
            Dir &D = dirs[di];
            const bool tr = di == 1;
            D.tr = tr;
            D.n = tr ? W : H;
            D.w = tr ? H : W;
            D.oy = tr ? 0.0 : double(y0);
            D.ox = tr ? double(y0) : 0.0;
            D.NL = i64(D.n) * L;
            // Crossings in cells of 1/2^fb px.
            int wb = 1;
            while ((i64(1) << wb) < i64(D.w)) wb++;
            D.fb = std::max(2, std::min(8, 19 - wb));
            D.fx = std::ldexp(1.0, D.fb);
            D.T = (D.w + TW - 1) >> TS;
            D.nb = (D.n + BL / L - 1) / (BL / L);
            D.part.resize(size_t(C));
            D.cnt.resize(size_t(C));
            s1left[di] = C;
        }
        s2left = 2 * C;
        nt = dirs[0].nb + dirs[1].nb;
        m2 = 2 * std::min(dirs[0].nb, dirs[1].nb);
    }
    // The preparation's chunks (stage 1, then 2, per direction), then the bands: task(k) for k < tasks(), taken
    // in order (a task waits for the earlier ones it needs, which are under way). tasks_prep() of them prepare.
    int tasks() const { return nt ? 4 * C + nt : 0; }
    int tasks_prep() const { return nt ? 4 * C : 0; }
    void cancel() { set(CANCEL); }
    // False if it stopped waiting because of cancel() (the task is then not done). sc: for the bands.
    bool task(Scratch *sc, int k) {
        // Rows, then columns: each direction's stage-1 chunks, then its stage-2 chunks (which free the first's
        // edge lists: the two directions' lists are not held at once).
        if (k < 4 * C) {
            const int di = k / (2 * C), c = k % (2 * C);
            if (c < C) {
                stage1(dirs[di], c);
                if (s1left[di].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    offsets(dirs[di]);
                    set(di ? MID1 : MID0);
                }
                return true;
            }
            if (!wait(di ? MID1 : MID0)) return false;
            stage2(dirs[di], c - C);
            if (s2left.fetch_sub(1, std::memory_order_acq_rel) == 1) set(S2);
            return true;
        }
        if (!wait(S2)) return false;
        run_band(*sc, k - 4 * C);
        return true;
    }

    // The edges that cross a line, in parallel chunks of the point list, each with its count per first line
    // (stage 1); then sorted by first line (counting sort, in parallel by chunk: the same order as one pass).
    void stage1(Dir &D, int c) {
        const size_t NP = p.pts.size();
        const bool tr = D.tr;
        const i64 NL = D.NL;
        const double oy = D.oy, ox = D.ox;
        const size_t i0 = NP * size_t(c) / size_t(C), i1 = NP * size_t(c + 1) / size_t(C);
        std::vector<E> &v = D.part[size_t(c)];
        std::vector<u32> &h = D.cnt[size_t(c)];
        h.assign(size_t(NL), 0);
        size_t s = size_t(std::upper_bound(p.starts.begin(), p.starts.end(), u32(i0)) - p.starts.begin());
        s = s ? s - 1 : 0;
        for (size_t i = i0; i < i1; i++) {
            while (s + 1 < p.starts.size() && p.starts[s + 1] <= i) s++;
            const size_t sb = p.starts[s], se = s + 1 < p.starts.size() ? p.starts[s + 1] : NP;
            if (i < sb || se - sb < 2) continue;
            const Pt &A0 = p.pts[i], &B0 = p.pts[i + 1 < se ? i + 1 : sb];  // implicit close
            const Pt A = tr ? Pt{A0.y - ox, A0.x} : A0, B = tr ? Pt{B0.y - ox, B0.x} : B0;
            if (!(std::isfinite(A.x) && std::isfinite(A.y) && std::isfinite(B.x) && std::isfinite(B.y)) || A.y == B.y)
                continue;
            const Pt &lo = A.y < B.y ? A : B, &hi = A.y < B.y ? B : A;
            // Lines with lo.y <= y < hi.y: a vertex shared by two edges is crossed once.
            double lf = std::ceil((lo.y - oy) * L - 0.5), ll = std::ceil((hi.y - oy) * L - 0.5);
            lf = std::max(lf, 0.0);
            ll = std::min(ll, double(NL));
            if (!(lf < ll)) continue;
            const double dxdy = (hi.x - lo.x) / (hi.y - lo.y), y = oy + (lf + 0.5) / L;
            // Swapping x and y reverses the orientation: undone, so both directions count windings alike.
            v.push_back({lo.x + (y - lo.y) * dxdy, float(dxdy / L), i32(lf), i32(ll), (A.y < B.y) != tr ? 1u : 0u});
            h[size_t(lf)]++;
        }
    }
    void offsets(Dir &D) {
        const i64 NL = D.NL;
        D.first.assign(size_t(NL) + 1, 0);
        u32 at = 0;
        for (i64 l = 0; l < NL; l++) {  // each chunk's offset per line, in place of its count
            D.first[size_t(l)] = at;
            for (int c = 0; c < C; c++) {
                const u32 k = D.cnt[size_t(c)][size_t(l)];
                D.cnt[size_t(c)][size_t(l)] = at;
                at += k;
            }
        }
        D.first[size_t(NL)] = at;
        D.sorted.resize(at);
        D.ends.resize(at);
        D.lanes32 = at < (u32(1) << 23);  // windings below 2^23: a pixel's 2^fb cells sum below 2^31
        if (D.tr) {
            vu.assign(size_t(H) * size_t(W), 0.f);
            vs.assign(size_t(H) * size_t(W), 0.f);
        }
    }
    void stage2(Dir &D, int c) {
        std::vector<u32> &h = D.cnt[size_t(c)];
        for (const E &e : D.part[size_t(c)]) {
            const u32 k = h[size_t(e.lf)]++;
            D.sorted[k] = e;
            D.ends[k] = e.ll;
        }
        std::vector<E>().swap(D.part[size_t(c)]);
        std::vector<u32>().swap(h);
    }

    // Bands of 16 lines (16/L rows or columns), both directions; each band in tiles of 64 px from left to right. A
    // band's edges are listed per tile their crossings fall in (x is monotone along an edge); then each tile's
    // crossings go straight into the cells of the band's 16 lines (64 px: 1 MiB, in cache), which are summed from
    // the left, each line's winding number carried into the next tile.
    void run_band(Scratch &sc_, int k) {
        auto &tl = sc_.tl;
        auto &spare = sc_.spare;
        alignas(32) i32 wc[BL];  // per line: the winding number at the tile's left edge
        i64 wcl[BL];             // the same, without the 2^23 bound
        {
            // The directions alternate, so both finish together.
            const int di = k < m2 ? (k & 1) : (dirs[0].nb > dirs[1].nb ? 0 : 1), band = k < m2 ? k >> 1 : (k - m2) / 1 + m2 / 2;
            const Dir &D = dirs[di];
            const int n = D.n, w = D.w, fb = D.fb, T = D.T, B = BL / L;
            const size_t tcells = size_t(TW) << fb;
            const double fx = D.fx, wd = double(w), sc = 1.0 / (fx * L);
            const u32 cmax = (u32(w) << fb) - 1;
            const i32 icmax = i32(cmax);  // x < w keeps x·2^fb below 2^31: an i32 conversion gives the same cell
            const i32 full = 1 << fb;
            if (tl.size() < size_t(T)) tl.resize(size_t(T));
            // The cell of e's crossing of line l, or -1 right of the canvas (changes no visible pixel); left of it,
            // the first cell.
            auto cell = [&](const E &e, i64 l) -> i64 {
                const double x = e.x + double(l - e.lf) * double(e.dxl);
                if (!(x < wd)) return -1;
                return x > 0 ? i64(std::min(u32(x * fx), cmax)) : 0;
            };
            const int ra = band * B, rb = std::min(n, ra + B);
            const i64 la = i64(ra) * L, lb = i64(rb) * L;
            const int nl = int(lb - la);
            for (int t = 0; t < T; t++) tl[size_t(t)].clear();
            for (u32 i = 0; i < D.first[size_t(lb)]; i++) {  // begun before the band's end, still running in it
                if (D.ends[i] <= la) continue;
                const E &e = D.sorted[i];
                const i64 a = std::max<i64>(e.lf, la), b = std::min<i64>(e.ll, lb);
                const i64 c0 = cell(e, a), c1 = cell(e, b - 1);
                if (c0 < 0 && c1 < 0) continue;
                const int t0 = c0 < 0 ? T - 1 : int(c0 >> (fb + TS)), t1 = c1 < 0 ? T - 1 : int(c1 >> (fb + TS));
                for (int t = std::min(t0, t1); t <= std::max(t0, t1); t++) tl[size_t(t)].push_back(i);
            }
            std::fill(wc, wc + BL, 0);
            std::fill(wcl, wcl + BL, 0);
            // Each pixel is summed once per band (the tiles split the line), so its rows' GU and GS go straight out.
            float *ou = D.tr ? vu.data() : gu_out, *os = D.tr ? vs.data() : gs_out;
            auto out = [&](int px, int r, i64 u, i64 g) {
                const size_t o = D.tr ? size_t(px) * size_t(W) + size_t(ra + r) : size_t(ra + r) * size_t(W) + size_t(px);
                ou[o] = float(double(u) * sc);
                os[o] = float(double(g) * sc);
            };
            // One tile: its edges' crossings into the cells, then the cells summed from the left.
            auto tile = [&](int t, i32 *grid) {
                const i32 itb = i32(i64(t) << (fb + TS)), ic = i32(tcells);
                const double X0 = t == 0 ? -HUGE_VAL : double(t * TW), X1 = t == T - 1 ? HUGE_VAL : double((t + 1) * TW);
                for (const u32 i : tl[size_t(t)]) {
                    const E &f = D.sorted[i];
                    const i64 fa = std::max<i64>(f.lf, la);
                    const struct {
                        double x;
                        float dxl;
                        i32 k0;       // the band's first line it crosses, minus lf
                        i32 j0, cnt;  // that line within the band; how many lines it crosses
                        i32 d;        // +1 or -1
                    } e{f.x, f.dxl, i32(fa - f.lf), i32(fa - la), i32(std::min<i64>(f.ll, lb) - fa), f.up ? 1 : -1};
                    i32 a = 0, b = e.cnt;  // of the edge's lines in the band
                    if (std::fabs(double(e.dxl)) * double(b) > TW / 2) {
                        // Crosses several tiles in the band: only the lines near this one (then checked exactly).
                        double p0 = (X0 - e.x) / double(e.dxl) - e.k0, p1 = (X1 - e.x) / double(e.dxl) - e.k0;
                        if (p0 > p1) std::swap(p0, p1);
                        const double hi = double(b);
                        a = i32(std::fmin(std::fmax(std::floor(p0) - 2, 0.0), hi));
                        b = i32(std::fmax(std::fmin(std::ceil(p1) + 3, hi), 0.0));
                        if (b <= a) continue;
                    }
                    // All 16 lines of the band at once, branch-free (vectorises): the lines the edge does not cross
                    // in this tile go to a spare cell.
                    const i32 d = e.d, lo = e.j0 + a, hi = e.j0 + b, is = ic + i32(spare++ & 15);
                    const i32 kq = e.k0 - e.j0;  // line la + q is line lf + kq + q
                    const double ex = e.x, dx = double(e.dxl), lfx = fx, lwd = wd, lmax = double(icmax);
                    alignas(32) i32 gi[BL], dd[BL];
                    for (i32 q = 0; q < BL; q++) {
                        const double x = ex + double(kq + q) * dx;
                        const i32 c = i32(std::min(std::max(x * lfx, 0.0), lmax)) - itb;
                        const bool ok = q >= lo && q < hi && x < lwd && u32(c) < u32(ic);
                        gi[q] = (ok ? c : is) * BL + q;
                        dd[q] = ok ? d : 0;
                    }
                    for (int q = 0; q < BL; q++) grid[size_t(gi[q])] += dd[q];
                }
                const int px0 = t * TW, px1 = std::min(w, px0 + TW);
                for (int px = px0; px < px1; px++) {
                    i32 *c = grid + (size_t(px - px0) << fb) * BL;
                    i64 u[BL], g[BL];
                    if (D.lanes32) {
                        // The winding number of each line, summed from the left, 8 lines per vector.
                        typedef i32 v8 __attribute__((vector_size(32)));
                        constexpr int NV = BL / 8;
                        v8 wv[NV], z[NV] = {}, gv[NV] = {};
                        std::memcpy(wv, wc, sizeof wv);
                        for (int q = 0; q < full; q++, c += BL) {
                            v8 av[NV];
                            std::memcpy(av, c, sizeof av);
                            std::memset(c, 0, sizeof av);
                            for (int v = 0; v < NV; v++) {
                                wv[v] += av[v];
                                z[v] += (wv[v] == 0);  // -1 per cell at winding 0
                                gv[v] += wv[v];
                            }
                        }
                        std::memcpy(wc, wv, sizeof wv);
                        for (int j = 0; j < BL; j++) u[j] = full + z[j / 8][j % 8], g[j] = gv[j / 8][j % 8];
                    } else {
                        std::fill(u, u + BL, 0);
                        std::fill(g, g + BL, 0);
                        for (int q = 0; q < full; q++, c += BL)
                            for (int j = 0; j < BL; j++) {
                                wcl[j] += c[j];
                                c[j] = 0;
                                u[j] += wcl[j] != 0;
                                g[j] += wcl[j];
                            }
                    }
                    for (int r = 0; r * L < nl; r++) {  // a row's L lines
                        i64 su = 0, sg = 0;
                        for (int j = r * L; j < std::min(nl, (r + 1) * L); j++) su += u[j], sg += g[j];
                        out(px, r, su, sg);
                    }
                }
            };
            if (sc_.grid.size() < (tcells + 16) * BL) sc_.grid.assign((tcells + 16) * BL, 0);
            for (int t = 0; t < T; t++) tile(t, sc_.grid.data());
        }
    }

    void finish() {
        if (!nt) return;
        if (!(state.load() & S2)) return;  // cancelled before its bands
        for (size_t i = 0; i < size_t(H) * size_t(W); i++) {
            gu_out[i] += vu[i];
            gs_out[i] += vs[i];
        }
        static const bool trace = getenv("PARROCHA_TRAZA") != nullptr;
        if (trace)
            fprintf(stderr, "union lines: %zu + %zu edges, %d chunks, %d bands, %.4fs\n", dirs[0].sorted.size(), dirs[1].sorted.size(),
                    C, nt, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
};

void union_lines(const Polys &p, int y0, int H, int W, float *gu_out, float *gs_out) {
    UnionLines u(p, y0, H, W, gu_out, gs_out);
    // Stage by stage (each loop ends when its tasks are done: none waits).
    const int C = u.C;
    const int ends[] = {C, 2 * C, 3 * C, 4 * C, u.tasks()};
    int k0 = 0;
    for (int e : ends) {
        if (e <= k0) continue;
        std::atomic<int> next{k0};
        Pool::get().parallel_for(int(std::min<unsigned>(cpu_count(), std::min(32u, unsigned(e - k0)))), [&](int) {
            std::unique_ptr<UnionLines::Scratch> sc;
            for (int k; (k = next.fetch_add(1)) < e;) {
                if (k >= u.tasks_prep() && !sc) sc = std::make_unique<UnionLines::Scratch>();
                u.task(sc.get(), k);
            }
        });
        k0 = e;
    }
    u.finish();
}

// The union's coverage from the exact signed area S and the line samples GU, GS (union_lines). Where the lines
// cross no ink there is nothing to correct; where windings of both signs meet (|GS| < GU: they cancel in S) the
// ink lost to the cancellation is added back instead.
inline double union_cover(double S, float GU, float GS) {
    const double a = std::fabs(S), u = GU, g = std::fabs(double(GS));
    if (u == g) return a;  // no overlap seen (or no ink on the lines): S is the union
    if (g > u) return a * (u / g);
    return a + (u - g) / 2;  // GU, GS sum two directions
}

inline float apply_rule(double sum, Rule rule) {
    double c = std::fabs(sum);
    if (rule == Rule::EvenOdd) {
        c = std::fmod(c, 2.0);
        if (c > 1) c = 2 - c;
    } else if (c > 1) {
        c = 1;
    }
    if (c >= SOLID) return 1.f;
    if (c < 1e-6) return 0.f;
    return float(c);
}

// Whether subpath `sp` stays more than a pixel away from the box [X0, X1] × [Y0, Y1]: its own box misses it, or
// one of its edges' lines has all its points on one side and the box's corners well on the other (then so is
// its convex hull, which holds the polygon). Such a subpath adds no winding inside the box. The tolerances
// cover rounding at the coordinates' scale (shapes 1e20 px wide in deep pattern zooms).
static bool sub_off_box(std::span<const Pt> sp, double X0, double Y0, double X1, double Y1) {
    Rect b = Rect::none();
    for (const Pt &q : sp) {
        if (!std::isfinite(q.x) || !std::isfinite(q.y)) return false;
        b.add(q);
    }
    if (b.x1 < X0 - 2 || b.x0 > X1 + 2 || b.y1 < Y0 - 2 || b.y0 > Y1 + 2) return true;
    if (sp.size() < 3 || sp.size() > 16) return false;
    double M = std::max({std::fabs(X0), std::fabs(X1), std::fabs(Y0), std::fabs(Y1)});
    for (const Pt &q : sp) M = std::max({M, std::fabs(q.x), std::fabs(q.y)});
    const Pt box[4] = {{X0, Y0}, {X1, Y0}, {X0, Y1}, {X1, Y1}};
    for (size_t i = 0; i < sp.size(); i++) {
        const Pt A = sp[i], B = sp[i + 1 < sp.size() ? i + 1 : 0];
        const double dx = B.x - A.x, dy = B.y - A.y, L = std::fabs(dx) + std::fabs(dy);
        if (!(L > 0)) continue;
        const double tol = 1e-9 * M * L, far = 2 * L + tol;  // |side| > 2L: over 2 px from the line
        auto side = [&](const Pt &P) { return dx * (P.y - A.y) - dy * (P.x - A.x); };
        double lo = 0, hi = 0;
        for (const Pt &q : sp) { const double v = side(q); lo = std::min(lo, v); hi = std::max(hi, v); }
        double blo = 1e308, bhi = -1e308;
        for (const Pt &q : box) { const double v = side(q); blo = std::min(blo, v); bhi = std::max(bhi, v); }
        if ((lo >= -tol && bhi < -far) || (hi <= tol && blo > far)) return true;
    }
    return false;
}

// Whether subpath `sp` is a convex polygon holding the box [X0, X1] × [Y0, Y1] more than a pixel inside each of
// its edges (every edge's line has all the points on one side, the box's corners well on the same side, the same
// side for all edges). Its winding number inside the box goes to `*wn` (a convex outline can be run round twice).
static bool sub_holds_box(std::span<const Pt> sp, double X0, double Y0, double X1, double Y1, int *wn) {
    if (sp.size() < 3 || sp.size() > 16) return false;
    double M = std::max({std::fabs(X0), std::fabs(X1), std::fabs(Y0), std::fabs(Y1)});
    for (const Pt &q : sp) {
        if (!std::isfinite(q.x) || !std::isfinite(q.y)) return false;
        M = std::max({M, std::fabs(q.x), std::fabs(q.y)});
    }
    const Pt box[4] = {{X0, Y0}, {X1, Y0}, {X0, Y1}, {X1, Y1}};
    int sign = 0, edges = 0;
    for (size_t i = 0; i < sp.size(); i++) {
        const Pt A = sp[i], B = sp[i + 1 < sp.size() ? i + 1 : 0];
        const double dx = B.x - A.x, dy = B.y - A.y, L = std::fabs(dx) + std::fabs(dy);
        if (!(L > 0)) continue;
        const double tol = 1e-9 * M * L, far = 2 * L + tol;
        auto side = [&](const Pt &P) { return dx * (P.y - A.y) - dy * (P.x - A.x); };
        double lo = 0, hi = 0;
        for (const Pt &q : sp) { const double v = side(q); lo = std::min(lo, v); hi = std::max(hi, v); }
        double blo = 1e308, bhi = -1e308;
        for (const Pt &q : box) { const double v = side(q); blo = std::min(blo, v); bhi = std::max(bhi, v); }
        int s = 0;
        if (lo >= -tol && blo > far) s = 1;
        else if (hi <= tol && bhi < -far) s = -1;
        if (s == 0 || (sign != 0 && s != sign)) return false;
        sign = s;
        edges++;
    }
    if (edges < 3) return false;
    // Winding round the box's centre (far from every edge): signed crossings of the ray towards +x.
    const double cx = (X0 + X1) / 2, cy = (Y0 + Y1) / 2;
    int w = 0;
    for (size_t i = 0; i < sp.size(); i++) {
        const Pt A = sp[i], B = sp[i + 1 < sp.size() ? i + 1 : 0];
        if ((A.y <= cy) == (B.y <= cy)) continue;
        const double x = A.x + (cy - A.y) * ((B.x - A.x) / (B.y - A.y));
        if (x > cx) w += B.y > A.y ? 1 : -1;
    }
    if (w == 0) return false;
    *wn = w;
    return true;
}

}  // namespace

// One row of a sparse path: its cells sorted by x, summed from the left; emit(x0, x1, a) for each covered run,
// left to right (touching runs may have the same coverage).
// libstdc++'s std::sort of 16 elements or fewer is a plain insertion sort, which keeps equal x in put order; other
// libraries may order them otherwise (their sum, in double, could then round differently), so they get std::sort.
#if defined(__GLIBCXX__)
constexpr bool kStableSmallSort = true;
#else
constexpr bool kStableSmallSort = false;
#endif

template <class E>
void sparse_runs(Cell *b, Cell *e, int W, Rule rule, E &&emit) {
    if (kStableSmallSort && e - b <= 16) {
        // What std::sort does here, without its calls: rows of a thin path have a few cells, mostly in order.
        for (Cell *i = b + 1; i < e; i++) {
            const Cell v = *i;
            Cell *j = i;
            for (; j > b && v.x < j[-1].x; j--) *j = j[-1];
            *j = v;
        }
    } else {
        std::sort(b, e, [](const Cell &u, const Cell &v) { return u.x < v.x; });
    }
    double sum = 0;
    for (Cell *c = b; c < e;) {
        i32 x = c->x;
        while (c < e && c->x == x) sum += (c++)->d;
        if (x >= W) break;
        i32 xn = c < e ? c->x : W;
        float a = apply_rule(sum, rule);
        i32 sx = std::max(x, 0), ex = std::min(xn, W);
        if (a > 0.f && ex > sx) emit(sx, ex, a);
    }
}

// The same row as spans appended to `out` (those from `first` on are the row's), touching equal runs joined.
template <class V>
void sparse_row(Cell *b, Cell *e, int W, Rule rule, V &out, size_t first) {
    sparse_runs(b, e, W, rule, [&](i32 sx, i32 ex, float a) {
        if (out.size() > first && out.back().x1 == sx && out.back().a == a)
            out.back().x1 = ex;
        else
            out.push_back({sx, ex, a});
    });
}

// rasterize; with a plan, a path that would take the sparse walk only has its segments recorded (plan->on).
SpanMask rasterize_plan(const Polys &p, Rule rule, int W, int H, SparsePlan *plan, const RowGrid *grid) {
    SpanMask m;
    if (p.pts.empty() || !(p.bbox.x1 >= p.bbox.x0) || !(p.bbox.y1 >= p.bbox.y0)) return m;
    if (p.bbox.x1 < 0 || p.bbox.x0 > W) return m;  // closed paths entirely left/right of the canvas
    // (Bounded on both sides before the conversion: a shape far above or below would overflow it.)
    int y0 = std::max(0, int(std::floor(std::fmin(std::fmax(p.bbox.y0, -1.0), double(H) + 1))));
    int y1 = std::min(H, int(std::ceil(std::fmax(std::fmin(p.bbox.y1, double(H) + 1), -1.0))));
    if (y1 <= y0) return m;
    // Every subpath clear of the window: nothing to walk (a huge shape off the page still costs its rows; deep
    // pattern zooms draw cells 1e20 px wide).
    // Or all clear of it but one convex subpath that holds it: every pixel is covered (winding ±1, or any
    // non-zero winding under the non-zero rule), one full span a row.
    static const bool no_offbox = getenv("PARROCHA_NOOFFBOX") != nullptr;
    if (!no_offbox && p.subpaths() <= 64 && W > 0 && (rule == Rule::NonZero || rule == Rule::EvenOdd)) {
        int holds = 0, wn = 0;
        bool ok = true;
        for (size_t s = 0; s < p.subpaths() && ok; s++) {
            if (sub_off_box(p.sub(s), 0, double(y0), double(W), double(y1))) continue;
            ok = holds == 0 && sub_holds_box(p.sub(s), 0, double(y0), double(W), double(y1), &wn);
            holds++;
        }
        const bool full = holds == 1 && (rule == Rule::NonZero || wn == 1 || wn == -1);
        if (ok && (holds == 0 || full)) {  // the same rows and spans as the walk would give
            m.y0 = y0;
            m.h = y1 - y0;
            m.row.resize(size_t(m.h) + 1);
            for (int r = 0; r <= m.h; r++) m.row[size_t(r)] = full ? u32(r) : 0;
            if (full) m.spans.assign(size_t(m.h), Span{0, W, 1.f});
            return m;
        }
    }
    Acc acc{y0, y1 - y0, double(W), {}, {}, {}, 0};
    // Per-thread scratch reused across calls (abismo makes ~1M small rasterisations): no allocation per call.
    thread_local std::vector<u32> tl_row_of;
    thread_local std::vector<Cell> tl_cells, tl_sorted;
    thread_local std::vector<u32> tl_start;
    acc.row_of.swap(tl_row_of);
    acc.cells.swap(tl_cells);
    acc.row_of.clear();
    acc.cells.clear();
    struct GiveBack {
        Acc &a;
        ~GiveBack() { a.row_of.swap(tl_row_of); a.cells.swap(tl_cells); }
    } give_back{acc};
    // Estimate the cells this path produces; above a fraction of the window area, dense accumulation wins.
    double est = 0, abs_area = 0;
    // Edges [i0, i1) of subpath s: their signed area (twice) and estimate, added to sa and est.
    auto part_est = [&](size_t s, size_t i0, size_t i1, double &sa, double &est) {
        auto sp = p.sub(s);
        for (size_t i = i0; i < i1; i++) {
            const Pt &A = sp[i], &B = sp[i + 1 < sp.size() ? i + 1 : 0];
            sa += A.x * B.y - B.x * A.y;
            // Cells come only from the part of the edge within the window's rows, with x pinned to [0, W]
            // (huge shapes whose edges mostly lie off the window are cheap in sparse mode).
            double ay = A.y, by = B.y, ax = A.x, bx = B.x;
            if (!(std::isfinite(ax) && std::isfinite(ay) && std::isfinite(bx) && std::isfinite(by))) continue;
            if (fmax_i(ay, by) <= double(y0) || fmin_i(ay, by) >= double(y1)) continue;
            if (ay != by) {
                const double ylo = double(y0), yhi = double(y1);
                auto at = [&](double yy) { return ax + (bx - ax) * ((yy - ay) / (by - ay)); };
                double cax = ax, cay = ay, cbx = bx, cby = by;
                if (cay < ylo) { cax = at(ylo); cay = ylo; } else if (cay > yhi) { cax = at(yhi); cay = yhi; }
                if (cby < ylo) { cbx = at(ylo); cby = ylo; } else if (cby > yhi) { cbx = at(yhi); cby = yhi; }
                ax = cax; ay = cay; bx = cbx; by = cby;
            }
            double dy = std::fabs(by - ay);
            double dx = std::fabs(std::clamp(bx, 0.0, double(W)) - std::clamp(ax, 0.0, double(W)));
            if (std::isfinite(dx) && std::isfinite(dy)) est += 2 * (dx + dy) + 2;
        }
    };
    // A big path: pieces of 64k edges (within a subpath) in parallel, their sums added in order. Both sums only
    // meet thresholds (and the trace), where regrouping their additions changes nothing. PARROCHA_NOPAREST=1: one
    // pass.
    static const bool no_par_est = getenv("PARROCHA_NOPAREST") != nullptr;
    if (!no_par_est && p.pts.size() >= (size_t(1) << 18) && cpu_count() > 1) {
        struct Piece { size_t s, i0, i1; double sa = 0, est = 0; };
        std::vector<Piece> pcs;
        constexpr size_t PS = size_t(1) << 16;
        for (size_t s = 0; s < p.subpaths(); s++)
            for (size_t i = 0, n = p.sub(s).size(); i < n; i += PS) pcs.push_back({s, i, std::min(n, i + PS)});
        std::atomic<size_t> nxt{0};
        Pool::get().parallel_for(int(std::min<size_t>({cpu_count(), 32u, pcs.size()})), [&](int) {
            for (size_t k; (k = nxt.fetch_add(1)) < pcs.size();) part_est(pcs[k].s, pcs[k].i0, pcs[k].i1, pcs[k].sa, pcs[k].est);
        });
        double sa = 0;
        for (size_t k = 0; k < pcs.size(); k++) {
            est += pcs[k].est;
            sa += pcs[k].sa;
            if (k + 1 == pcs.size() || pcs[k + 1].s != pcs[k].s) {
                if (std::isfinite(sa)) abs_area += std::fabs(sa) / 2;
                sa = 0;
            }
        }
    } else {
        for (size_t s = 0; s < p.subpaths(); s++) {
            double sa = 0;
            part_est(s, 0, p.sub(s).size(), sa, est);
            if (std::isfinite(sa)) abs_area += std::fabs(sa) / 2;
        }
    }
    // LOD "dust" candidate: ≥ 10k edges enclosing ≤ 1 px² per edge (hair, needles, dust). Decided after
    // accumulation (dense mode only), see below.
    size_t edges = p.pts.size();
    bool dust_candidate = edges >= 10000 && abs_area <= double(edges) && rule == Rule::NonZero;
    double area = double(W + 2) * double(y1 - y0);
    static const bool trace = getenv("PARROCHA_TRAZA") != nullptr;
    // A dust path of thin needles: the coverage model of random overlaps, with the true union where it does not
    // hold (needle_model). PARROCHA_OVILLO_EXACT=1: the exact union everywhere (below).
    static const bool exact_dust = getenv("PARROCHA_OVILLO_EXACT") != nullptr;
    if (dust_candidate && !exact_dust && est > area / 8) {
        auto t0 = std::chrono::steady_clock::now();
        if (needle_model(p, W, y0, y1 - y0, m)) {
            if (trace) fprintf(stderr, "needle model: %zu edges, %.4fs\n", edges, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            return m;
        }
        if (trace) fprintf(stderr, "needle model: not needles (%.4fs)\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    if (trace) {
        static std::atomic<u64> nd{0}, ns{0}, rows_d{0}, rows_s{0}, cells_est{0};
        static bool reg = [] { atexit([] { fprintf(stderr, "rasterize: dense %llu (%llu rows), sparse %llu (%llu rows, est cells %llu)\n",
            (unsigned long long)nd.load(), (unsigned long long)rows_d.load(), (unsigned long long)ns.load(), (unsigned long long)rows_s.load(), (unsigned long long)cells_est.load()); }); return true; }();
        (void)reg;
        if (est > area / 8) { nd++; rows_d += u64(y1 - y0); } else { ns++; rows_s += u64(y1 - y0); cells_est += u64(est); }
    }
    if (est > area / 8) {
        acc.stride = size_t(W) + 2;
        acc.dense.assign(acc.stride * size_t(y1 - y0), 0.f);
        acc.dp = acc.dense.data();
    }
    // Big dense paths also get the run buffer (its zeroing is not worth it for small ones).
    static const bool norun = getenv("PARROCHA_NORUNBUF") != nullptr;
    std::vector<float> runbuf;
    if (acc.stride && est > 2e6 && !norun) {
        runbuf.assign(acc.stride * size_t(y1 - y0), 0.f);
        acc.ddp = runbuf.data();
    }
    if (!acc.stride) {
        acc.cells.reserve(size_t(est));
        acc.row_of.reserve(size_t(est));
    }
    auto walk = [&](Acc &a) {
        for (size_t s = 0; s < p.subpaths(); s++) {
            auto sp = p.sub(s);
            if (sp.size() < 2) continue;
            for (size_t i = 0; i < sp.size(); i++) {
                const Pt &A = sp[i], &B = sp[i + 1 < sp.size() ? i + 1 : 0];  // implicit close
                if (std::isfinite(A.x) && std::isfinite(A.y) && std::isfinite(B.x) && std::isfinite(B.y))
                    a.line(A.x, A.y, B.x, B.y);
            }
        }
        a.flush();
    };
    if (plan && !acc.stride) {
        plan->clear();
        plan->y0 = y0;
        plan->h = y1 - y0;
        plan->W = double(W);
        plan->rule = rule;
        acc.plan = plan;
        walk(acc);
        plan->checkpoints(*grid);
        plan->on = true;
        return m;
    }
    // Big dense paths: row bands accumulate in parallel, each into its own rows of the buffer (every edge is
    // clipped to the band by line(); the band edge only re-derives x at its first row).
    static const bool noband = getenv("PARROCHA_NOBAND") != nullptr;
    unsigned hw = cpu_count();
    auto rt0 = std::chrono::steady_clock::now();
    struct RT {
        std::chrono::steady_clock::time_point t;
        const char *what;
        bool on;
        ~RT() { if (on) fprintf(stderr, "rasterize big: %s %.4fs\n", what, std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count()); }
    };
    const bool big_trace = trace && est > 2e6;
    // Dust: pieces overlap below pixel scale, so many pixels sum areas S above one layer, and min(1, |S|) would
    // count their shared ink twice. Such a path (overlaps in at least 1 pixel in 20 it covers) gets its union
    // followed on sample lines (UnionLines); a path whose pieces only touch keeps the plain sum. The pixels are
    // counted per row range, once its accumulation is done.
    std::atomic<u64> covered{0}, unit{0}, over{0};
    auto count_rows = [&](int ra, int rb) {
        u64 c = 0, un = 0, ov = 0;
        for (int r = ra; r < rb; r++) {
            const float *row = acc.dense.data() + size_t(r) * acc.stride;
            const float *rr = acc.ddp ? acc.ddp + size_t(r) * acc.stride : nullptr;
            double sum = 0, run = 0;
            for (i32 x = 0; x < W; x++) {
                if (rr) run += rr[x];
                sum += row[x] + run;
                double a = std::fabs(sum);
                if (a < 0.01) continue;
                c++;
                if (std::fabs(a - 1) < 1e-3) un++;
                else if (a > 1.01) ov++;
            }
        }
        covered += c, unit += un, over += ov;
    };
    auto is_dust = [&] { return covered.load() && over.load() * 20 > covered.load(); };
    int h = acc.h;
    std::vector<float> ugu, ugs;  // Rule::Dust: per pixel, GU and GS of union_lines
    bool counted = false, unioned = false;
    double union_s = 0;
    if (acc.stride && !noband && est > 2e6 && y1 - y0 >= 64) {  // one core too: the bands set the image
        // A fixed band count: a band re-derives x at its first row, so the bands, not the threads, set the
        // result; the same image whatever the core count. 16 keeps a 20-thread x86 as fast as its old 40 bands
        // (ovillo: 8 bands +24%) and still splits evenly over 4-10 Apple cores.
        const int nb = std::min(y1 - y0, 16);
        // A dust candidate's union (UnionLines: its preparation, then its bands) runs in the same loop, after the
        // walk's bands: threads with no walk band left (the bands are few, and cores differ) start on it before it
        // is known whether the path is dust; once the last walk band is counted and it is not, the rest is
        // skipped. PARROCHA_NOUNIONOVERLAP=1: after the walk, only for dust.
        static const bool no_overlap = getenv("PARROCHA_NOUNIONOVERLAP") != nullptr;
        std::unique_ptr<UnionLines> un;
        if (dust_candidate && !no_overlap) {
            auto t0 = std::chrono::steady_clock::now();
            ugu.assign(size_t(h) * size_t(W), 0.f);
            ugs.assign(size_t(h) * size_t(W), 0.f);
            un = std::make_unique<UnionLines>(p, y0, h, W, ugu.data(), ugs.data());
            union_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            counted = true;
        }
        const int nu = un ? un->tasks() : 0;
        std::atomic<int> next{0}, walked{0};
        std::atomic<int> verdict{0};  // 0 open, 1 dust, -1 not
        Pool::get().parallel_for(int(std::min(hw, 32u)), [&](int) {
            std::unique_ptr<UnionLines::Scratch> sc;
            for (int k; (k = next.fetch_add(1)) < nb + nu;) {
                if (k >= nb) {
                    if (verdict.load(std::memory_order_acquire) < 0) break;
                    if (k - nb >= un->tasks_prep() && !sc) sc = std::make_unique<UnionLines::Scratch>();
                    if (!un->task(sc.get(), k - nb)) break;
                    continue;
                }
                int ya = int(i64(y1 - y0) * k / nb), yb = int(i64(y1 - y0) * (k + 1) / nb);
                Acc b{y0 + ya, yb - ya, double(W), {}, {}, {}, acc.stride, acc.dense.data() + size_t(ya) * acc.stride};
                if (acc.ddp) b.ddp = acc.ddp + size_t(ya) * acc.stride;
                b.batch = !no_steep4;
                walk(b);
                if (un) {
                    count_rows(ya, yb);
                    if (walked.fetch_add(1, std::memory_order_acq_rel) + 1 == nb) {
                        const bool d = is_dust();
                        verdict.store(d ? 1 : -1, std::memory_order_release);
                        if (!d) un->cancel();
                    }
                }
            }
        });
        if (un && is_dust()) {
            un->finish();
            unioned = true;
        } else if (un) {
            un.reset();
            std::vector<float>().swap(ugu);
            std::vector<float>().swap(ugs);
        }
    } else {
        walk(acc);
    }
    if (big_trace) fprintf(stderr, "rasterize big: %zu edges, est %.0f cells, walk%s %.4fs\n", edges, est, counted ? " + union bands" : "",
                           std::chrono::duration<double>(std::chrono::steady_clock::now() - rt0).count());
    RT rt_rest{std::chrono::steady_clock::now(), "dust check + spans", big_trace};
    if (acc.stride && dust_candidate) {
        auto t0 = std::chrono::steady_clock::now();
        if (!counted) count_rows(0, h);
        if (is_dust()) {
            rule = Rule::Dust;
            if (!unioned) {
                ugu.assign(size_t(h) * size_t(W), 0.f);
                ugs.assign(size_t(h) * size_t(W), 0.f);
                union_lines(p, y0, h, W, ugu.data(), ugs.data());
            }
            if (trace)
                fprintf(stderr, "dust path: %zu edges, %.1f px², %llu covered, %llu unit, %llu over; union lines %.4fs%s\n",
                        edges, abs_area, (unsigned long long)covered.load(), (unsigned long long)unit.load(), (unsigned long long)over.load(),
                        union_s + std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                        unioned ? " (with the walk: set-up only)" : "");
        } else if (trace) {
            fprintf(stderr, "dust candidate, not dust: %zu edges, %llu covered, %llu over%s\n", edges,
                    (unsigned long long)covered.load(), (unsigned long long)over.load(), counted ? " (union prepared in vain)" : "");
        }
    }
    if (acc.stride) {
        m.y0 = y0;
        m.h = h;
        m.row.resize(size_t(h) + 1);
        // Rows [ra, rb) into spans (row[r]: offsets in spans, from 0).
        auto rows_to_spans = [&](int ra, int rb, auto &spans, u32 *rowo) {
            for (int r = ra; r < rb; r++) {
                u32 first = u32(spans.size());
                rowo[r - ra] = first;
                const float *row = acc.dense.data() + size_t(r) * acc.stride;
                const float *rr = acc.ddp ? acc.ddp + size_t(r) * acc.stride : nullptr;
                const float *cu = ugu.empty() ? nullptr : ugu.data() + size_t(r) * size_t(W);
                const float *cs = cu ? ugs.data() + size_t(r) * size_t(W) : nullptr;
                double sum = 0, run = 0;
                for (i32 x = 0; x < W; x++) {
                    if (rr) run += rr[x];
                    sum += row[x] + run;
                    float a = apply_rule(cu ? union_cover(sum, cu[x], cs[x]) : sum, rule);
                    if (a <= 0.f) continue;
                    if (spans.size() > first && spans.back().x1 == x && spans.back().a == a) spans.back().x1 = x + 1;
                    else spans.push_back({x, x + 1, a});
                }
            }
        };
        // A big path: bands of rows in parallel, joined in order (rows never share a span).
        if (est > 2e6 && h >= 64 && cpu_count() > 1 && !noband) {
            const int nk = std::min(h / 16, 32);
            std::vector<std::vector<Span>> sp(static_cast<size_t>(nk));
            std::atomic<int> nxt{0};
            Pool::get().parallel_for(int(std::min(hw, 32u)), [&](int) {
                for (int k; (k = nxt.fetch_add(1)) < nk;) {
                    const int ra = int(i64(h) * k / nk), rb = int(i64(h) * (k + 1) / nk);
                    rows_to_spans(ra, rb, sp[size_t(k)], m.row.data() + ra);
                }
            });
            size_t tot = 0;
            for (const auto &v : sp) tot += v.size();
            m.spans.reserve(tot);
            for (int k = 0; k < nk; k++) {
                const int ra = int(i64(h) * k / nk), rb = int(i64(h) * (k + 1) / nk);
                const u32 base = u32(m.spans.size());
                for (int r = ra; r < rb; r++) m.row[size_t(r)] += base;
                m.spans.insert(m.spans.end(), sp[size_t(k)].begin(), sp[size_t(k)].end());
            }
        } else {
            rows_to_spans(0, h, m.spans, m.row.data());
        }
        m.row[size_t(h)] = u32(m.spans.size());
        return m;
    }
    // Counting sort by row, then by x within each row.
    std::vector<u32> &start = tl_start;
    start.assign(size_t(h) + 1, 0);
    for (u32 r : acc.row_of) start[r + 1]++;
    for (int r = 0; r < h; r++) start[size_t(r) + 1] += start[size_t(r)];
    std::vector<Cell> &sorted = tl_sorted;
    sorted.resize(acc.cells.size());
    {
        thread_local std::vector<u32> fillp;
        fillp.assign(start.begin(), start.end() - 1);
        for (size_t i = 0; i < acc.cells.size(); i++) sorted[fillp[acc.row_of[i]]++] = acc.cells[i];
    }
    acc.cells.clear();
    acc.row_of.clear();
    m.y0 = y0;
    m.h = h;
    m.row.resize(size_t(h) + 1);
    for (int r = 0; r < h; r++) {
        u32 first = u32(m.spans.size());
        m.row[size_t(r)] = first;
        sparse_row(sorted.data() + start[size_t(r)], sorted.data() + start[size_t(r) + 1], W, rule, m.spans, first);
    }
    m.row[size_t(h)] = u32(m.spans.size());
    return m;
}

SpanMask rasterize(const Polys &p, Rule rule, int W, int H) { return rasterize_plan(p, rule, W, H, nullptr, nullptr); }

// Rows [ya, yb) (canvas rows) of a planned path, as rasterize would give them: spans appended to `spans`, row
// offsets (yb − ya + 1 entries, relative to spans' size on entry) to `row`. Scratch is per thread.
void plan_rows(const SparsePlan &pl, int ya, int yb, std::vector<Span> &spans, std::vector<u32> &row) {
    const int r0 = std::max(0, ya - pl.y0), r1 = std::min(pl.h, yb - pl.y0);
    const size_t base = spans.size();
    row.assign(size_t(std::max(0, yb - ya)) + 1, 0);
    if (r1 <= r0) return;
    thread_local Acc acc{};
    thread_local std::vector<Cell> sorted;
    thread_local std::vector<u32> start;
    acc.y0 = pl.y0;
    acc.h = pl.h;
    acc.W = pl.W;
    acc.cells.clear();
    acc.row_of.clear();
    for (const SparsePlan::Seg &sg : pl.segs)
        if (sg.yend > r0 && sg.ystart < r1) acc.replay(pl, sg, r0, r1);
    // The same per-row order as rasterize: cells counting-sorted by row, in the order they were put.
    const int n = r1 - r0;
    start.assign(size_t(n) + 1, 0);
    for (u32 r : acc.row_of) start[r - u32(r0) + 1]++;
    for (int r = 0; r < n; r++) start[size_t(r) + 1] += start[size_t(r)];
    sorted.resize(acc.cells.size());
    {
        thread_local std::vector<u32> fillp;
        fillp.assign(start.begin(), start.end() - 1);
        for (size_t i = 0; i < acc.cells.size(); i++) sorted[fillp[acc.row_of[i] - u32(r0)]++] = acc.cells[i];
    }
    const int lead = pl.y0 + r0 - ya;  // rows of [ya, yb) before the path's first
    for (int r = 0; r < lead; r++) row[size_t(r) + 1] = 0;
    for (int r = 0; r < n; r++) {
        const size_t first = spans.size();
        sparse_row(sorted.data() + start[size_t(r)], sorted.data() + start[size_t(r) + 1], int(pl.W), pl.rule, spans, first);
        row[size_t(lead + r) + 1] = u32(spans.size() - base);
    }
    for (size_t r = size_t(lead + n) + 1; r < row.size(); r++) row[r] = row[size_t(lead + n)];
}

// Rows [ya, yb) of a planned path row by row, without spans: f(y, x0, x1, a) for each covered run of canvas row y,
// left to right, as plan_rows' spans (before joining). Each row's cells are put by its segments in path order,
// the order the whole walk puts them in.
template <class F>
void plan_runs(const SparsePlan &pl, int ya, int yb, F &&f) {
    const int r0 = std::max(0, ya - pl.y0), r1 = std::min(pl.h, yb - pl.y0);
    if (r1 <= r0) return;
    thread_local Acc acc{};
    struct Live {
        const SparsePlan::Seg *s;
        double x;
    };
    thread_local std::vector<Live> live;
    acc.y0 = pl.y0;
    acc.h = pl.h;
    acc.W = pl.W;
    live.clear();
    for (const SparsePlan::Seg &sg : pl.segs) {
        if (sg.yend <= r0 || sg.ystart >= r1) continue;
        // x where the segment enters row max(r0, ystart): from its checkpoint, as replay steps it.
        int y;
        double x;
        pl.from(sg, std::max(r0, sg.ystart), y, x);
        for (; y < r0; y++) x = acc.next_x(y, x, sg.py, sg.qy, sg.dxdy);
        live.push_back({&sg, x});
    }
    const int W = int(pl.W);
    // A row's cells; a segment's step puts at most W + 2 (x in [0, W]): room for that is made before each step.
    thread_local std::vector<Cell> cells;
    const size_t room = size_t(W) + 3;
    if (cells.size() < 4 * room) cells.resize(4 * room);
    Cell tmp[16];
    for (int r = r0; r < r1; r++) {
        Cell *cb = cells.data(), *ce = cb, *mid = nullptr;
        int runs = 0;
        for (Live &l : live)
            if (r >= l.s->ystart && r < l.s->yend) {
                if (size_t(ce - cb) + room > cells.size()) {
                    const size_t used = size_t(ce - cb), m = mid ? size_t(mid - cb) : 0;
                    cells.resize(2 * cells.size() + room);
                    cb = cells.data(), ce = cb + used, mid = mid ? cb + m : nullptr;
                }
                if (++runs == 2) mid = ce;
                acc.step_to(r, l.x, l.s->py, l.s->qy, l.s->dxdy, l.s->dir, [&](int, int x, double d) { *ce++ = {x, float(d)}; });
            }
        if (ce == cb) continue;
        // Each segment puts its cells left to right, so a row of two segments is two sorted runs: merged with
        // ties to the first, they come out as sparse_runs' (stable) insertion sort leaves them.
        if (kStableSmallSort && runs == 2 && ce - cb <= 16 && mid > cb && mid < ce && mid->x < mid[-1].x) {
            const long na = mid - cb;
            std::copy(cb, mid, tmp);
            Cell *a = tmp, *ae = tmp + na, *b = mid, *o = cb;
            while (a < ae && b < ce) *o++ = b->x < a->x ? *b++ : *a++;
            while (a < ae) *o++ = *a++;
        }
        const int y = pl.y0 + r;
        sparse_runs(cb, ce, W, pl.rule, [&](i32 x0, i32 x1, float a) { f(y, x0, x1, a); });
    }
}

// Pixel coverage of A ∩ B is unknown from the two coverages alone; it lies in [max(0, a+b−1), min(a, b)].
// min(a, b) is exact when one shape contains the other inside the pixel (nested clips, the common case)
// and the product a·b is exact for independent orthogonal edges. We take min: nested clips (onion skins,
// clip-in-clip forms) would otherwise darken geometrically with depth.
SpanMask intersect(const SpanMask &a, const SpanMask &b) {
    SpanMask m;
    int y0 = std::max(a.y0, b.y0), y1 = std::min(a.y0 + a.h, b.y0 + b.h);
    if (y1 <= y0) return m;
    static const bool serial = getenv("PARROCHA_NOPARMASK") != nullptr;
    const bool big = !serial && a.spans.size() + b.spans.size() >= 65536;
    build_mask<true>(m, y0, y1 - y0, big, [&](int y, auto &out) {
        auto ra = a.at_row(y), rb = b.at_row(y);
        size_t i = 0, j = 0;
        while (i < ra.size() && j < rb.size()) {
            i32 x0 = std::max(ra[i].x0, rb[j].x0), x1 = std::min(ra[i].x1, rb[j].x1);
            if (x1 > x0) {
                float v = std::min(ra[i].a, rb[j].a);
                if (v > 0.f) out.put(Span{x0, x1, v});
            }
            if (ra[i].x1 < rb[j].x1) i++;
            else j++;
        }
    });
    return m;
}

SpanMask subtract(const SpanMask *a, const SpanMask &b, int W, int H) {
    SpanMask m;
    const int y0 = a ? a->y0 : 0, y1 = a ? a->y0 + a->h : H;
    if (y1 <= y0) return m;
    build_mask<true>(m, y0, y1 - y0, false, [&](int y, auto &out) {
        const Span whole{0, W, 1.f};
        std::span<const Span> ra = a ? a->at_row(y) : std::span<const Span>(&whole, W > 0 ? 1 : 0);
        auto rb = b.at_row(y);
        size_t j = 0;
        for (const Span &sa : ra) {
            i32 x = sa.x0;
            while (j < rb.size() && rb[j].x1 <= x) j++;
            size_t k = j;
            while (x < sa.x1) {
                if (k < rb.size() && rb[k].x0 < sa.x1) {
                    if (rb[k].x0 > x) { out.put(Span{x, rb[k].x0, sa.a}); x = rb[k].x0; }
                    const i32 e = std::min(rb[k].x1, sa.x1);
                    const float v = sa.a * (1.f - rb[k].a);
                    if (v > 1e-6f && e > x) out.put(Span{x, e, v});
                    x = std::max(x, e);
                    if (rb[k].x1 <= sa.x1) k++;
                    else break;
                } else {
                    out.put(Span{x, sa.x1, sa.a});
                    x = sa.x1;
                }
            }
        }
    });
    return m;
}

Canvas::Canvas(int w_, int h_, bool transparent) : w(w_), h(h_), def_(size_t(h_)) {
    if (transparent) {
        const size_t n = size_t(w_) * size_t(h_);
        static const bool no_pzero = getenv("PARROCHA_NOPZERO") != nullptr;
        if (!no_pzero && n >= (size_t(1) << 18) && cpu_count() > 1) {
            // Large textures and groups: zeroed in parallel, so their fresh pages fault in on many threads.
            rgb.resize(n * 3);
            alpha.resize(n);
            float *p = rgb.data(), *q = alpha.data();
            const int nc = int(std::min<size_t>(64, n * 3 / 16384));
            Pool::get().parallel_for(nc, [&](int k) {
                const size_t a = n * 3 * size_t(k) / size_t(nc), b = n * 3 * size_t(k + 1) / size_t(nc);
                std::memset(p + a, 0, (b - a) * sizeof(float));
                const size_t c = n * size_t(k) / size_t(nc), d = n * size_t(k + 1) / size_t(nc);
                std::memset(q + c, 0, (d - c) * sizeof(float));
            });
        } else {
            rgb.assign(n * 3, 0.f);
            alpha.assign(n, 0.f);
        }
    } else {
        rgb.resize(size_t(w_) * size_t(h_) * 3);  // uninitialised: every row is a deferred white run
        for (Deferred &d : def_) {
            d.x0 = 0;
            d.x1 = w_;
            d.c[0] = d.c[1] = d.c[2] = 1.f;
        }
#if defined(__linux__) && defined(MADV_POPULATE_WRITE)
        // Fresh pages fault in on first write, one by one on the interpreting thread (~1 µs each, thousands per
        // page canvas). Background threads populate them meanwhile; MADV_POPULATE_WRITE leaves contents alone, so
        // it is safe while the canvas is being painted.
        static const bool no_prefault = getenv("PARROCHA_NOPREFAULT") != nullptr;
        const size_t bytes = rgb.size() * sizeof(float);
        // Large canvases (zoomed views) are skipped: most of their rows stay deferred, and populating them all only
        // competes with drawing for memory bandwidth (pergamino at 4000 px: 42 → 27 ms).
        if (!no_prefault && bytes >= (size_t(4) << 20) && bytes <= (size_t(32) << 20)) {
            const uintptr_t pg = 4096, b0 = (reinterpret_cast<uintptr_t>(rgb.data()) + pg - 1) & ~(pg - 1);
            const uintptr_t b1 = (reinterpret_cast<uintptr_t>(rgb.data()) + bytes) & ~(pg - 1);
            const int nth = int(std::min<unsigned>(4, std::max(1u, cpu_count() / 2)));
            // One launcher thread starts the others: creating a thread takes the address-space lock, which running
            // populate calls hold, so spawning them all here would stall the caller for milliseconds.
            if (b1 > b0)
                prefault_.emplace_back([b0, b1, nth] {
                    auto run = [](uintptr_t a, uintptr_t b) {
                        for (uintptr_t p = a; p < b; p += (uintptr_t(1) << 20))
                            madvise(reinterpret_cast<void *>(p), std::min<uintptr_t>(uintptr_t(1) << 20, b - p), MADV_POPULATE_WRITE);
                    };
                    auto part = [&](int t) { return b0 + ((b1 - b0) / pg * size_t(t) / size_t(nth)) * pg; };
                    std::vector<std::thread> more;
                    for (int t = 1; t < nth; t++) more.emplace_back(run, part(t), part(t + 1));
                    run(part(0), part(1));
                    for (auto &th : more) th.join();
                });
        }
#endif
    }
}

Canvas::~Canvas() {
    for (auto &t : prefault_) t.join();
    // Unmapping a large, populated canvas costs milliseconds (pergamino at 4000 px: ~5 ms): hand it to a
    // background thread so the page is returned without waiting.
    static const bool sync_free = getenv("PARROCHA_SYNCFREE") != nullptr;
    if (!sync_free && rgb.capacity() * sizeof(float) >= (size_t(32) << 20)) {
        std::thread([a = std::move(rgb), b = std::move(alpha)]() mutable {
            a = {};
            b = {};
        }).detach();
    }
}

void Canvas::materialize(int y, i32 a, i32 b) {
    const Deferred &d = def_[size_t(y)];
    a = std::max(a, d.x0);
    b = std::min(b, d.x1);
    if (b <= a) return;
    float *p = rgb.data() + (size_t(y) * size_t(w) + size_t(a)) * 3;
    for (i32 x = a; x < b; x++, p += 3) {
        p[0] = d.c[0];
        p[1] = d.c[1];
        p[2] = d.c[2];
    }
    if (!alpha.empty()) std::fill_n(alpha.begin() + i64(size_t(y) * size_t(w) + size_t(a)), b - a, 1.f);
}

void Canvas::paint_row(int y, std::span<const Span> spans, const float col[3], float ga) {
    static const bool nopaint = getenv("PARROCHA_NOPAINT") != nullptr;  // profiling aid
    if (nopaint) return;
    Deferred &d = def_[size_t(y)];
    static const bool nomerge = getenv("PARROCHA_NOSOLIDMERGE") != nullptr;
    if (knockout && !alpha.empty()) {
        for (const Span &s : spans) {
            if (d.x1 > d.x0 && s.x0 < d.x1 && s.x1 > d.x0) { materialize(y, d.x0, d.x1); d.x1 = d.x0; }
            float *p = rgb.data() + (size_t(y) * size_t(w) + size_t(s.x0)) * 3;
            float *al = alpha.data() + size_t(y) * size_t(w);
            const float sh = s.a, a = ga * s.a;
            for (i32 x = s.x0; x < s.x1; x++, p += 3) {
                for (int k = 0; k < 3; k++) p[k] = p[k] * (1.f - sh) + col[k] * a;
                al[x] = al[x] * (1.f - sh) + a;
            }
        }
        return;
    }
    for (size_t k = 0; k < spans.size(); k++) {
        Span s = spans[k];
        float c = s.a * ga;
        // Touching solid spans paint the colour itself either way: one run, so that a fill's 1-px edge spans do
        // not write (and fault in) the first and last pixel of every row (a full-page background at 4000 px: 5 ms).
        if (c >= SOLID && !nomerge)
            while (k + 1 < spans.size() && spans[k + 1].x0 == s.x1 && spans[k + 1].a * ga >= SOLID) s.x1 = spans[++k].x1;
        if (c >= SOLID && s.x1 - s.x0 >= 2) {
            // Opaque run: becomes the row's deferred run; what the old one covered outside it gets written.
            if (d.x1 > d.x0) {
                materialize(y, d.x0, s.x0);
                materialize(y, s.x1, d.x1);
            }
            d.x0 = s.x0;
            d.x1 = s.x1;
            d.c[0] = col[0];
            d.c[1] = col[1];
            d.c[2] = col[2];
            continue;
        }
        static const bool nodefblend = getenv("PARROCHA_NODEFBLEND") != nullptr;
        if (!nodefblend && alpha.empty() && d.x1 > d.x0 && s.x0 <= d.x0 && s.x1 >= d.x1) {
            // The span covers the whole deferred run with one coverage: the run stays deferred, its colour
            // blended once (the same arithmetic as each of its pixels); only the span's pixels outside it are written.
            float *p = rgb.data() + size_t(y) * size_t(w) * 3;
            for (i32 x = s.x0; x < d.x0; x++) {
                float *q = p + size_t(x) * 3;
                q[0] += (col[0] - q[0]) * c; q[1] += (col[1] - q[1]) * c; q[2] += (col[2] - q[2]) * c;
            }
            for (i32 x = d.x1; x < s.x1; x++) {
                float *q = p + size_t(x) * 3;
                q[0] += (col[0] - q[0]) * c; q[1] += (col[1] - q[1]) * c; q[2] += (col[2] - q[2]) * c;
            }
            d.c[0] += (col[0] - d.c[0]) * c;
            d.c[1] += (col[1] - d.c[1]) * c;
            d.c[2] += (col[2] - d.c[2]) * c;
            continue;
        }
        if (d.x1 > d.x0 && s.x0 < d.x1 && s.x1 > d.x0) {
            // Blending over deferred pixels: write the overlap, keep the larger remaining side deferred.
            i32 oa = std::max(s.x0, d.x0), ob = std::min(s.x1, d.x1);
            materialize(y, oa, ob);
            if (oa - d.x0 >= d.x1 - ob) {
                materialize(y, ob, d.x1);
                d.x1 = oa;
            } else {
                materialize(y, d.x0, oa);
                d.x0 = ob;
            }
        }
        float *p = rgb.data() + (size_t(y) * size_t(w) + size_t(s.x0)) * 3;
        if (!alpha.empty()) {
            float *al = alpha.data() + size_t(y) * size_t(w);
            for (i32 x = s.x0; x < s.x1; x++) al[x] += (1.f - al[x]) * c;
        }
        if (c >= SOLID) {
            for (i32 x = s.x0; x < s.x1; x++, p += 3) {
                p[0] = col[0];
                p[1] = col[1];
                p[2] = col[2];
            }
        } else {
            for (i32 x = s.x0; x < s.x1; x++, p += 3) {
                p[0] += (col[0] - p[0]) * c;
                p[1] += (col[1] - p[1]) * c;
                p[2] += (col[2] - p[2]) * c;
            }
        }
    }
}

namespace {
float blend_sep(int mode, float b, float s) {
    switch (mode) {
    case 1: return b * s;
    case 2: return b + s - b * s;
    case 3: return blend_sep(8, s, b);  // Overlay = HardLight with operands swapped
    case 4: return std::min(b, s);
    case 5: return std::max(b, s);
    case 6: return b <= 0 ? 0 : s >= 1 ? 1 : std::min(1.f, b / (1 - s));
    case 7: return b >= 1 ? 1 : s <= 0 ? 0 : 1 - std::min(1.f, (1 - b) / s);
    case 8: return s <= 0.5f ? b * 2 * s : blend_sep(2, b, 2 * s - 1);
    case 9: {
        if (s <= 0.5f) return b - (1 - 2 * s) * b * (1 - b);
        float d = b <= 0.25f ? ((16 * b - 12) * b + 4) * b : std::sqrt(b);
        return b + (2 * s - 1) * (d - b);
    }
    case 10: return std::fabs(b - s);
    case 11: return b + s - 2 * b * s;
    default: return s;
    }
}
float lum(const float *c) { return 0.3f * c[0] + 0.59f * c[1] + 0.11f * c[2]; }
void clip_color(float *c) {
    float l = lum(c), n = std::min({c[0], c[1], c[2]}), x = std::max({c[0], c[1], c[2]});
    for (int k = 0; k < 3; k++) {
        if (n < 0) c[k] = l + (c[k] - l) * l / (l - n);
        if (x > 1) c[k] = l + (c[k] - l) * (1 - l) / (x - l);
    }
}
void set_lum(const float *c, float l, float *o) {
    float d = l - lum(c);
    for (int k = 0; k < 3; k++) o[k] = c[k] + d;
    clip_color(o);
}
float sat(const float *c) { return std::max({c[0], c[1], c[2]}) - std::min({c[0], c[1], c[2]}); }
void set_sat(const float *c, float s, float *o) {
    float mx = std::max({c[0], c[1], c[2]}), mn = std::min({c[0], c[1], c[2]});
    for (int k = 0; k < 3; k++) o[k] = mx > mn ? (c[k] - mn) * s / (mx - mn) : 0;
}
void blend_px(int mode, const float *b, const float *s, float *o) {
    if (mode <= 11) {
        for (int k = 0; k < 3; k++) o[k] = blend_sep(mode, b[k], s[k]);
        return;
    }
    float t[3];
    switch (mode) {
    case 12: set_sat(s, sat(b), t); set_lum(t, lum(b), o); return;
    case 13: set_sat(b, sat(s), t); set_lum(t, lum(b), o); return;
    case 14: set_lum(s, lum(b), o); return;
    default: set_lum(b, lum(s), o); return;
    }
}
}  // namespace

void Canvas::shade_row(int y, std::span<const Span> spans, const Shader &sh, float ga) {
    Deferred &d = def_[size_t(y)];
    thread_local std::vector<float> sbuf_;  // rows may shade in parallel
    for (const Span &s : spans) {
        if (d.x1 > d.x0 && s.x0 < d.x1 && s.x1 > d.x0) {  // per-pixel colours: write the deferred run out
            materialize(y, d.x0, d.x1);
            d.x1 = d.x0;
        }
        sbuf_.resize(size_t(s.x1 - s.x0) * 4);
        sh(y, s.x0, s.x1, sbuf_.data());
        float c = s.a * ga;
        float *p = rgb.data() + (size_t(y) * size_t(w) + size_t(s.x0)) * 3;
        float *al = alpha.empty() ? nullptr : alpha.data() + size_t(y) * size_t(w);
        if (knockout && al) {
            for (i32 x = s.x0; x < s.x1; x++, p += 3) {
                const float *q = sbuf_.data() + size_t(x - s.x0) * 4;
                for (int k = 0; k < 3; k++) p[k] = p[k] * (1.f - s.a) + q[k] * c;
                al[x] = al[x] * (1.f - s.a) + q[3] * c;
            }
            continue;
        }
        for (i32 x = s.x0; x < s.x1; x++, p += 3) {
            const float *q = sbuf_.data() + size_t(x - s.x0) * 4;  // premultiplied
            float bl[4];
            if (blend && q[3] > 0) {
                const float src[3] = {q[0] / q[3], q[1] / q[3], q[2] / q[3]};
                // ISO 32000 §11.3.6: the blend acts only where the backdrop has coverage:
                // mixed = (1 − αb)·Cs + αb·B(Cb, Cs), with Cb the backdrop colour (un-premultiplied).
                const float ab = al ? al[x] : 1.f;
                if (ab >= 1.f) blend_px(blend, p, src, bl);
                else if (ab > 0.f) {
                    const float cb[3] = {p[0] / ab, p[1] / ab, p[2] / ab};
                    blend_px(blend, cb, src, bl);
                    for (int k = 0; k < 3; k++) bl[k] = (1.f - ab) * src[k] + ab * bl[k];
                } else {
                    bl[0] = src[0]; bl[1] = src[1]; bl[2] = src[2];
                }
                bl[0] *= q[3]; bl[1] *= q[3]; bl[2] *= q[3]; bl[3] = q[3];
                q = bl;
            }
            float k = 1.f - q[3] * c;
            p[0] = p[0] * k + q[0] * c;
            p[1] = p[1] * k + q[1] * c;
            p[2] = p[2] * k + q[2] * c;
            if (al) al[x] = al[x] * k + q[3] * c;
        }
    }
}

void Canvas::paint_shader(const SpanMask &m0, const Shader &sh, float ga, const SpanMask *clip, unsigned px_per_thread) {
    if (!q_.empty()) drain();
    if (m0.empty() || !(ga > 0.f)) return;
    SpanMask xm;
    const SpanMask &m = clip ? (xm = intersect(m0, *clip), xm) : m0;
    // Rows are independent (each touches only its own canvas row): large areas shade in parallel.
    u64 px = 0;
    for (const Span &sp : m.spans) px += u64(sp.x1 - sp.x0);
    unsigned nt = std::max(1u, std::min({cpu_count(), 32u, unsigned(px / std::max(1u, px_per_thread) + 1), unsigned(m.h)}));
    if (nt == 1) {
        for (int r = 0; r < m.h; r++) shade_row(m.y0 + r, m.at_row(m.y0 + r), sh, ga);
        return;
    }
    std::atomic<int> next{0};
    // Costly shaders take a row at a time: a last batch of slow rows on a slow core would hold up the rest.
    const int batch = px_per_thread < 16384 ? 1 : 4;
    auto work = [&]() {
        for (int r; (r = next.fetch_add(batch)) < m.h;)
            for (int k = r; k < std::min(m.h, r + batch); k++) shade_row(m.y0 + k, m.at_row(m.y0 + k), sh, ga);
    };
    Pool::get().parallel_for(int(nt), [&](int) { work(); });
}

void Canvas::paint(const SpanMask &m, const float color[3], float alpha, const SpanMask *clip) {
    if (!q_.empty()) drain();
    if (m.empty() || !(alpha > 0.f)) return;
    if (clip) {
        SpanMask x = intersect(m, *clip);
        for (int r = 0; r < x.h; r++) paint_row(x.y0 + r, x.at_row(x.y0 + r), color, alpha);
        return;
    }
    for (int r = 0; r < m.h; r++) paint_row(m.y0 + r, m.at_row(m.y0 + r), color, alpha);
}

void Canvas::paint_image(int x0, int y0, int iw, int ih, const float *src, const u8 *valid, const SpanMask *clip) {
    if (!q_.empty()) drain();
    // Rows are independent (each touches only its own row of rgb/alpha and its deferred run): big images are
    // painted in row bands on the pool.
    static const bool serial = getenv("PARROCHA_IMGSERIAL") != nullptr;
    const unsigned hw = cpu_count();
    if (!serial && hw > 1 && ih >= 64 && u64(iw) * u64(ih) >= 65536) {
        const int nb = std::min(ih / 8, int(std::min(hw, 32u)) * 4);
        std::atomic<int> next{0};
        Pool::get().parallel_for(int(std::min(hw, 32u)), [&](int) {
            for (int k; (k = next.fetch_add(1)) < nb;)
                paint_image_rows(x0, y0, iw, ih, src, valid, clip, int(i64(ih) * k / nb), int(i64(ih) * (k + 1) / nb));
        });
        return;
    }
    paint_image_rows(x0, y0, iw, ih, src, valid, clip, 0, ih);
}

void Canvas::paint_image_rows(int x0, int y0, int iw, int ih, const float *src, const u8 *valid, const SpanMask *clip, int ra, int rb) {
    (void)ih;
    for (int r = ra; r < rb; r++) {
        int y = y0 + r;
        if (y < 0 || y >= h) continue;
        Deferred &d = def_[size_t(y)];
        if (d.x1 > d.x0) {
            materialize(y, d.x0, d.x1);
            d.x1 = d.x0;
        }
        auto put = [&](i32 xa, i32 xb, float cov) {
            xa = std::max(xa, std::max(x0, 0));
            xb = std::min(xb, std::min(x0 + iw, w));
            for (i32 x = xa; x < xb; x++) {
                size_t si = size_t(r) * size_t(iw) + size_t(x - x0);
                if (!valid[si]) continue;
                float *p = rgb.data() + (size_t(y) * size_t(w) + size_t(x)) * 3;
                const float *c = src + si * 3;
                float bl[3];
                if (blend) {
                    const float ab = alpha.empty() ? 1.f : alpha[size_t(y) * size_t(w) + size_t(x)];
                    if (ab >= 1.f) blend_px(blend, p, c, bl);
                    else if (ab > 0.f) {
                        const float cb[3] = {p[0] / ab, p[1] / ab, p[2] / ab};
                        blend_px(blend, cb, c, bl);
                        for (int k = 0; k < 3; k++) bl[k] = (1.f - ab) * c[k] + ab * bl[k];
                    } else {
                        bl[0] = c[0]; bl[1] = c[1]; bl[2] = c[2];
                    }
                    c = bl;
                }
                p[0] += (c[0] - p[0]) * cov;
                p[1] += (c[1] - p[1]) * cov;
                p[2] += (c[2] - p[2]) * cov;
                if (!alpha.empty()) alpha[size_t(y) * size_t(w) + size_t(x)] += (1.f - alpha[size_t(y) * size_t(w) + size_t(x)]) * cov;
            }
        };
        if (!clip) put(x0, x0 + iw, img_alpha);
        else for (const Span &sp : clip->at_row(y)) put(sp.x0, sp.x1, sp.a * img_alpha);
    }
}

void Canvas::fill(const Polys &p, Rule rule, const float color[3], float alpha, const std::shared_ptr<SpanMask> &clip) {
    fill_(p, rule, color, alpha, clip);
}
void Canvas::fill(Polys &&p, Rule rule, const float color[3], float alpha, const std::shared_ptr<SpanMask> &clip) {
    fill_(std::move(p), rule, color, alpha, clip);
}
template <class P>
void Canvas::fill_(P &&p, Rule rule, const float color[3], float alpha, const std::shared_ptr<SpanMask> &clip) {
    if (!(alpha > 0.f)) return;
    // Only fills tall enough to be worth a task are queued; the rest paint now (after the queue, keeping order).
    static const bool off = getenv("PARROCHA_NOQUEUE") != nullptr;
    double rows = std::fmin(p.bbox.y1, double(h)) - std::fmax(p.bbox.y0, 0.0);
    // A small fill also joins the queue when it continues a run of its colour (see drain), or may start one.
    const bool joins = !q_.empty() ? std::memcmp(q_.back().c, color, sizeof q_.back().c) == 0
                                   : std::memcmp(last_small_c_, color, sizeof last_small_c_) == 0;
    std::memcpy(last_small_c_, color, sizeof last_small_c_);
    if (off || (!(rows >= 24) && !joins) || cpu_count() < 2) {
        if (!q_.empty()) drain();
        SpanMask m = rasterize(p, rule, w, h);
        paint(m, color, alpha, clip.get());
        return;
    }
    const size_t np = p.pts.size();
    q_.push_back(QFill{std::forward<P>(p), rule, {color[0], color[1], color[2]}, alpha, clip});
    q_pts_ += np;
    if (q_.size() >= 1024 || q_pts_ >= (size_t(1) << 22)) drain();
}

void Canvas::drain() {
    if (q_.empty()) return;
    std::vector<QFill> q;
    q.swap(q_);
    q_pts_ = 0;
    const size_t n = q.size();
    static const bool tr = getenv("PARROCHA_TRAZA") != nullptr;
    const double dt0 = tr ? now() : 0;
    std::vector<SpanMask> masks(n);
    // Sparse fills without a clip keep only their plan (their edges) here and are rasterised by the painting bands
    // below, each band its own rows: the same spans, but no mask per fill (a thousand page-long strokes made
    // ~40 MB of masks, written once and read once, most of the time their page faults).
    static const bool noplan = getenv("PARROCHA_NOBANDRASTER") != nullptr;
    std::vector<SparsePlan> plans(noplan ? 0 : n);
    RowGrid grid;  // where the bands' row chunks start (built below, before any fill is planned)
    auto one = [&](size_t i) {
        SpanMask m = rasterize_plan(q[i].p, q[i].rule, w, h, noplan || q[i].clip ? nullptr : &plans[i], &grid);
        masks[i] = q[i].clip && !m.empty() ? intersect(m, *q[i].clip) : std::move(m);
    };
    auto planned = [&](size_t k) { return !plans.empty() && plans[k].on; };
    // Rows [ya, yb) of fill k: its mask's, or rasterised now from its plan into this thread's scratch (valid until
    // the next call).
    struct Rows {
        const Span *sp;
        const u32 *row;
        int y0, h;
        std::span<const Span> at(int y) const {
            const int r = y - y0;
            return {sp + row[size_t(r)], sp + row[size_t(r) + 1]};
        }
    };
    auto rows_of = [&](size_t k, int ya, int yb) -> Rows {
        if (!planned(k)) {
            const SpanMask &m = masks[k];
            return {m.spans.data(), m.row.data(), m.y0, m.h};
        }
        thread_local std::vector<Span> sp;
        thread_local std::vector<u32> row;
        sp.clear();
        plan_rows(plans[k], ya, yb, sp, row);
        return {sp.data(), row.data(), ya, yb - ya};
    };
    auto y0_of = [&](size_t k) { return planned(k) ? plans[k].y0 : masks[k].y0; };
    auto h_of = [&](size_t k) { return planned(k) ? plans[k].h : masks[k].h; };
    // Rasterising (or planning) the fills and painting the bands are one parallel job: a worker takes fills
    // first, then bands, waiting only on a fill not yet done (they are taken in order). One wake-up of the
    // workers, not two, and no idle gap between the phases.
    // A few small fills (a run of short ones ended by something else) are done here: waking the workers costs more.
    // Work: pixels of the fills' boxes (on the canvas) and their points.
    double work = 0;
    for (size_t i = 0; i < n && work < 65536; i++) {
        const Rect &b = q[i].p.bbox;
        const double rows = std::fmin(b.y1, double(h)) - std::fmax(b.y0, 0.0), cols = std::fmin(b.x1, double(w)) - std::fmax(b.x0, 0.0);
        work += (rows > 0 && cols > 0 ? (rows + 1) * (cols + 2) : 0.0) + 16 * double(q[i].p.pts.size());
    }
    static const bool no_serial = getenv("PARROCHA_NOSERIALDRAIN") != nullptr;
    const unsigned nt = work < 65536 && !no_serial ? 1u : std::min<unsigned>({cpu_count(), 32u, unsigned(n)});
    // Bands of rows painted as one job each, and chunks of CH rows within a band (see band).
    constexpr int CH = 16;
    const int nb = nt <= 1 ? 1 : int(nt) * 4;
    auto band_y = [&](int k) { return int(i64(h) * k / nb); };
    if (!plans.empty()) {
        for (int k = 0; k < nb; k++)
            for (int c = band_y(k); c < band_y(k + 1); c += CH) grid.at.push_back(c);
        grid.build(h);
    }
    std::atomic<size_t> next{0};
    std::unique_ptr<std::atomic<bool>[]> ready(new std::atomic<bool>[n]);
    for (size_t i = 0; i < n; i++) ready[i].store(false, std::memory_order_relaxed);
    auto prepare = [&] {
        for (size_t i; (i = next.fetch_add(1)) < n;) {
            one(i);
            ready[i].store(true, std::memory_order_release);
            ready[i].notify_all();
        }
    };
    // A fill still being rasterised is waited for asleep after a short spin: its worker may have been preempted
    // (the machine is shared), and spinning or yielding workers would keep it off the cores.
    auto wait = [&](size_t k) {
        for (int spins = 0; !ready[k].load(std::memory_order_acquire); spins++)
            if (spins > 256) ready[k].wait(false, std::memory_order_acquire);
    };
    struct DT { bool on; double t0; size_t n; ~DT() { if (on) fprintf(stderr, "drain %zu fills: %.4fs\n", n, now() - t0); } } dtr{tr, dt0, n};
    // Paint in queue order; rows are independent, so row bands paint in parallel with the same result.
    // Consecutive fills of one colour paint together: where their coverages at a pixel add up to at most 1 they
    // cannot overlap there, so their ink adds (Σ c·α, exact for shapes that only touch, with no seam where
    // antialiased edges meet); elsewhere they composite one over the other as before (1 − Π(1 − c·α)).
    static const bool noseam = getenv("PARROCHA_NOSEAMLESS") != nullptr;
    std::vector<size_t> run_end(n);
    for (size_t i = n; i-- > 0;)
        run_end[i] = i + 1 < n && !noseam && std::memcmp(q[i].c, q[i + 1].c, sizeof q[i].c) == 0 ? run_end[i + 1] : i + 1;
    // A run's inks are blended straight into an opaque canvas (paint_row's arithmetic, no spans).
    static const bool noink = getenv("PARROCHA_NOINKROW") != nullptr || getenv("PARROCHA_NOPAINT") != nullptr;
    const bool direct = !noink && alpha.empty() && !knockout;
    auto band = [&](int ya, int yb) {
        std::vector<float> sc, sa, pr;  // per row: Σ coverage, Σ coverage·alpha, Π(1 − coverage·alpha)
        std::vector<float> inkb;
        std::vector<i32> cx0, cx1, ctouch;
        std::vector<Span> out;
        for (size_t i = 0; i < n;) {
            const size_t j = run_end[i];
            if (j - i == 1) {
                wait(i);
                int a = std::max(ya, y0_of(i)), b = std::min(yb, y0_of(i) + h_of(i));
                if (b > a) {
                    const Rows m = rows_of(i, a, b);
                    for (int y = a; y < b; y++) paint_row(y, m.at(y), q[i].c, q[i].a);
                }
                i = j;
                continue;
            }
            // The whole band (rows no fill touches are skipped below): waiting for every fill of the run to
            // find its rows would hold the band until the last fill is rasterised.
            const int a = ya, b = yb;
            // Mask-major over chunks of rows: each mask's rows are read in order (per row, every mask of the
            // run would otherwise be visited, one cache miss each); per pixel the fills still add in queue order.
            if (sc.empty()) {
                if (direct) inkb.resize(size_t(w));
                sc.assign(size_t(w) * CH, 0.f), sa.assign(size_t(w) * CH, 0.f), pr.assign(size_t(w) * CH, 1.f);
                cx0.assign(CH, 0), cx1.assign(CH, 0), ctouch.assign(CH, 0);
            }
            for (int c0 = a; c0 < b; c0 += CH) {
                const int c1 = std::min(b, c0 + CH);
                for (int r = 0; r < c1 - c0; r++) cx0[size_t(r)] = w, cx1[size_t(r)] = 0, ctouch[size_t(r)] = 0;
                for (size_t k = i; k < j; k++) {
                    wait(k);
                    const int ra = std::max(c0, y0_of(k)), rb = std::min(c1, y0_of(k) + h_of(k));
                    if (rb <= ra) continue;
                    const float ga = q[k].a;
                    auto add = [&](size_t r, i32 x0, i32 x1, float c) {
                        float *scr = sc.data() + r * size_t(w), *sar = sa.data() + r * size_t(w), *prr = pr.data() + r * size_t(w);
                        cx0[r] = std::min(cx0[r], x0);
                        cx1[r] = std::max(cx1[r], x1);
                        const float ca = c * ga;
                        for (i32 x = x0; x < x1; x++) {
                            scr[x] += c;
                            sar[x] += ca;
                            prr[x] *= 1.f - ca;
                        }
                    };
                    if (planned(k)) {
                        // Straight from the plan's rows: no spans stored (a row counts once, at its first run).
                        int last = -1;
                        plan_runs(plans[k], ra, rb, [&](int y, i32 x0, i32 x1, float c) {
                            const size_t r = size_t(y - c0);
                            if (y != last) ctouch[r]++, last = y;
                            add(r, x0, x1, c);
                        });
                        continue;
                    }
                    const Rows m = rows_of(k, ra, rb);
                    for (int y = ra; y < rb; y++) {
                        auto row = m.at(y);
                        if (row.empty()) continue;
                        const size_t r = size_t(y - c0);
                        ctouch[r]++;
                        for (const Span &sp : row) add(r, sp.x0, sp.x1, sp.a);
                    }
                }
                for (int y = c0; y < c1; y++) {
                    const size_t r = size_t(y - c0);
                    if (ctouch[r] == 0) continue;
                    float *scr = sc.data() + r * size_t(w), *sar = sa.data() + r * size_t(w), *prr = pr.data() + r * size_t(w);
                    if (direct) {
                        // What paint_row does with these one-pixel spans, pixel by pixel: the deferred run is
                        // written where the row is painted (the larger side left of it stays deferred), then
                        // each pixel blends its ink.
                        Deferred &d = def_[size_t(y)];
                        if (d.x1 > d.x0 && cx0[r] < d.x1 && cx1[r] > d.x0) {
                            const i32 oa = std::max(cx0[r], d.x0), ob = std::min(cx1[r], d.x1);
                            materialize(y, oa, ob);
                            if (oa - d.x0 >= d.x1 - ob) {
                                materialize(y, ob, d.x1);
                                d.x1 = oa;
                            } else {
                                materialize(y, d.x0, oa);
                                d.x0 = ob;
                            }
                        }
                        const float *col = q[i].c;
                        const i32 x0 = cx0[r], nx = cx1[r] - x0;
                        // Inks first (no ink: 0, which leaves the pixel as it is), the accumulators reset.
                        float *ib = inkb.data();
                        for (i32 t = 0; t < nx; t++) {
                            const i32 x = x0 + t;
                            const float c = scr[x];
                            const float ink = c <= 1.0001f ? std::min(1.f, sar[x]) : 1.f - prr[x];
                            ib[t] = ink > 0.f ? std::min(ink, 1.f) : 0.f;
                            scr[x] = 0.f;
                            sar[x] = 0.f;
                            prr[x] = 1.f;
                        }
                        float *p = rgb.data() + (size_t(y) * size_t(w) + size_t(x0)) * 3;
                        i32 t = 0;
#if defined(__AVX2__)
                        // Eight pixels (24 floats) at a time: each ink spread over its pixel's 3 channels.
                        {
                            const __m256i i0 = _mm256_setr_epi32(0, 0, 0, 1, 1, 1, 2, 2), i1 = _mm256_setr_epi32(2, 3, 3, 3, 4, 4, 4, 5),
                                          i2 = _mm256_setr_epi32(5, 5, 6, 6, 6, 7, 7, 7);
                            const __m256 c0 = _mm256_setr_ps(col[0], col[1], col[2], col[0], col[1], col[2], col[0], col[1]),
                                         c1 = _mm256_setr_ps(col[2], col[0], col[1], col[2], col[0], col[1], col[2], col[0]),
                                         c2 = _mm256_setr_ps(col[1], col[2], col[0], col[1], col[2], col[0], col[1], col[2]);
                            const __m256 solid = _mm256_set1_ps(SOLID);
                            auto blend = [&](float *at, __m256 c, __m256 k) {
                                const __m256 v = _mm256_loadu_ps(at);
                                const __m256 o = _mm256_add_ps(v, _mm256_mul_ps(_mm256_sub_ps(c, v), k));
                                _mm256_storeu_ps(at, _mm256_blendv_ps(o, c, _mm256_cmp_ps(k, solid, _CMP_GE_OQ)));
                            };
                            for (; t + 8 <= nx; t += 8) {
                                const __m256 k = _mm256_loadu_ps(ib + t);
                                float *at = p + size_t(t) * 3;
                                blend(at, c0, _mm256_permutevar8x32_ps(k, i0));
                                blend(at + 8, c1, _mm256_permutevar8x32_ps(k, i1));
                                blend(at + 16, c2, _mm256_permutevar8x32_ps(k, i2));
                            }
                        }
#endif
                        for (; t < nx; t++) {
                            const float ink = ib[t];
                            float *px = p + size_t(t) * 3;
                            if (ink >= SOLID) {
                                px[0] = col[0];
                                px[1] = col[1];
                                px[2] = col[2];
                            } else {
                                px[0] += (col[0] - px[0]) * ink;
                                px[1] += (col[1] - px[1]) * ink;
                                px[2] += (col[2] - px[2]) * ink;
                            }
                        }
                        continue;
                    }
                    out.clear();
                    for (i32 x = cx0[r]; x < cx1[r]; x++) {
                        const float c = scr[x];
                        float ink = c <= 1.0001f ? std::min(1.f, sar[x]) : 1.f - prr[x];
                        scr[x] = 0.f;
                        sar[x] = 0.f;
                        prr[x] = 1.f;
                        if (!(ink > 0.f)) continue;
                        if (ink > 1.f) ink = 1.f;
                        if (!out.empty() && out.back().x1 == x && out.back().a == ink) out.back().x1 = x + 1;
                        else out.push_back(Span{x, x + 1, ink});
                    }
                    if (!out.empty()) paint_row(y, out, q[i].c, 1.f);
                }
            }
            i = j;
        }
    };
    if (nt <= 1) {
        prepare();
        band(0, h);
        return;
    }
    std::atomic<int> nextb{0};
    Pool::get().parallel_for(int(nt), [&](int) {
        prepare();
        for (int k; (k = nextb.fetch_add(1)) < nb;) band(band_y(k), band_y(k + 1));
    });
}

void Canvas::flush() {
    if (!q_.empty()) drain();
    for (int y = 0; y < h; y++) {
        Deferred &d = def_[size_t(y)];
        if (d.x1 > d.x0) materialize(y, d.x0, d.x1);
        d.x1 = d.x0;
    }
}

void Canvas::to_rgb8(std::vector<u8, NoInit<u8>> &out) {
    if (!q_.empty()) drain();
    // Deferred runs convert straight from their colour (never touching the float rows under them); rows in
    // parallel when the canvas is large.
    out.resize(rgb.size());
    auto cv8 = [](float v) { return u8(std::clamp(v, 0.f, 1.f) * 255.f + 0.5f); };
    // dst[i] = cv8(src[i]) for i < n (the compiler vectorises it; the conversion is bound by page faults).
    auto conv = [&](const float *src, u8 *dst, size_t n) {
        for (size_t i = 0; i < n; i++) dst[i] = cv8(src[i]);
    };
    auto row = [&](int y) {
        Deferred &d = def_[size_t(y)];
        const float *src = rgb.data() + size_t(y) * size_t(w) * 3;
        u8 *dst = out.data() + size_t(y) * size_t(w) * 3;
        i32 a = d.x1 > d.x0 ? d.x0 : w, b = d.x1 > d.x0 ? d.x1 : w;
        conv(src, dst, size_t(a) * 3);
        if (b > a) {
            u8 c0 = cv8(d.c[0]), c1 = cv8(d.c[1]), c2 = cv8(d.c[2]);
            if (c0 == c1 && c1 == c2) std::memset(dst + size_t(a) * 3, c0, size_t(b - a) * 3);  // grey (white pages)
            else for (i32 x = a; x < b; x++) {
                dst[size_t(x) * 3] = c0;
                dst[size_t(x) * 3 + 1] = c1;
                dst[size_t(x) * 3 + 2] = c2;
            }
        }
        conv(src + size_t(b) * 3, dst + size_t(b) * 3, size_t(w - b) * 3);
    };
    size_t px = size_t(w) * size_t(h);
    int nt = int(std::max(1u, std::min({16u, cpu_count(), unsigned(px / 65536 + 1), unsigned(std::max(1, h))})));
    if (nt == 1) {
        for (int y = 0; y < h; y++) row(y);
        return;
    }
    Pool::get().parallel_for(nt, [&](int t) {
        for (int y = int(i64(h) * t / nt); y < int(i64(h) * (t + 1) / nt); y++) row(y);
    });
}

}  // namespace parrocha
