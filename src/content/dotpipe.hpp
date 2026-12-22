// Parallel scan of a large content stream made of stray dots: millions of `x y m x y l S` strokes of no length.
//
// One interpreter thread cannot keep up with such a page (a CAD plot exported as 20 million dots is 600 MB of
// content: lexing it, building a path and stroking it per dot). Here the content is cut into chunks that workers
// scan in parallel into a compact list: runs of dots (their user-space points) and the few operators between them
// (with their operands). The interpreter takes the chunks in order, applies the operators to its state and turns
// each run into a deposit job, which the workers also run. Anything else ends the scan: the chunk stops at the
// start of that operator's operands, and the interpreter goes on from there as usual.
//
// Chunk k covers [s_k, s_{k+1}). s_0 = 0; s_k (k >= 1) is the byte after the first "S" keyword (white space on
// both sides) at or after k*C, searched over 1 MiB. Lexing is stateless outside strings, comments and inline
// images, and each of those stops the scan before it: so if chunks 0..k-1 were scanned to their ends, s_k is a
// token boundary of the sequential lexing with no operands pending. When no such "S" is found, chunk k-1 instead
// stops at its first operator boundary past k*C.
#pragma once
#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string_view>
#include <thread>
#include <vector>

#include "../syntax/lexer.hpp"

namespace parrocha {

struct DotChunk {
    // Item kinds, in content order: an operator (op: its first bytes as in opcode_rt, nn operands at nums[a]), or
    // a run of n dots (their points at pts[2a..2a+2n)). pos: where its operands start (a place to stop at). An
    // operator may have one name operand (cs and CS only): its bytes at name in the content.
    enum : u8 { Op = 0, Run = 1 };
    struct Item {
        u8 kind = Op, nn = 0;
        u32 op = 0;
        u32 a = 0, n = 0;
        u64 ops = 0;  // operators it stands for (statistics)
        u64 pos = 0;
        u64 name = 0;
        u32 name_n = 0;
        bool has_name = false;
    };
    std::vector<Item> items;
    std::vector<double> nums, pts;
    u64 stop = ~u64(0);  // where the scan stopped (the interpreter goes on from there); ~0: ran to its end
    bool last = false;   // the content ends with this chunk
    u64 end = 0;         // its end (s_{k+1}) when it ran to it
    void clear() {
        items.clear();
        nums.clear();
        pts.clear();
        stop = ~u64(0);
        last = false;
        end = 0;
    }
};

class DotPipe {
public:
    // A keyword packed as the interpreter's opcode_rt: its first three bytes and its length.
    static constexpr u32 pack(std::string_view s) {
        u32 v = u32(s.size()) << 24;
        for (size_t i = 0; i < s.size() && i < 3; i++) v |= u32(u8(s[i])) << (8 * i);
        return v;
    }
    // avail(upto): as TokenPipe's (blocks until [0, upto) is final or the input complete; returns bytes final).
    using Avail = std::function<u64(u64 upto)>;
    // ok(op): whether a keyword (packed as opcode_rt) is one the interpreter applies without painting.
    using OpOk = bool (*)(u32 op);

    DotPipe(Bytes buf, Avail avail, OpOk ok, unsigned nthreads, size_t chunk, size_t window)
        : buf_(buf), avail_(std::move(avail)), ok_(ok), C_(chunk), window_(window) {
        slots_.resize(window_);
        for (auto &s : slots_) s = std::make_unique<Slot>();
        for (unsigned t = 0; t < nthreads; t++) ths_.emplace_back([this] { work(); });
    }
    ~DotPipe() { stop(); }
    DotPipe(const DotPipe &) = delete;
    DotPipe &operator=(const DotPipe &) = delete;

    // Chunk k once scanned (k must be taken in order, each after the previous was released); null if stopped.
    DotChunk *get(u64 k) {
        Slot &s = *slots_[size_t(k % window_)];
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return (s.ready && s.k == k) || stop_; });
        return s.ready && s.k == k ? &s.c : nullptr;
    }
    // Chunk k is no longer needed: its slot takes a later chunk. (Any thread.)
    void release(u64 k) {
        Slot &s = *slots_[size_t(k % window_)];
        {
            std::lock_guard<std::mutex> lk(mu_);
            s.ready = false;
            s.k = ~u64(0);
            // Chunks are released out of order (by their deposit jobs): done_ only passes released ones, so
            // the slot a new chunk takes is always free.
            released_.push_back(k);
            std::push_heap(released_.begin(), released_.end(), std::greater<u64>());
            while (!released_.empty() && released_.front() == done_) {
                std::pop_heap(released_.begin(), released_.end(), std::greater<u64>());
                released_.pop_back();
                done_++;
            }
        }
        cv_.notify_all();
    }
    // A job for the workers, run before any further scanning.
    void post(std::function<void()> f) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            jobs_.push_back(std::move(f));
        }
        cv_.notify_all();
    }
    // Waits, under the pipe's lock, until pred() holds; jobs call notify() when they change what pred() reads.
    template <class P> void wait(P pred) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, pred);
    }
    void notify() {
        { std::lock_guard<std::mutex> lk(mu_); }
        cv_.notify_all();
    }
    // Stops scanning; posted jobs still run to the end before the workers leave.
    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto &t : ths_)
            if (t.joinable()) t.join();
        ths_.clear();
    }

private:
    static constexpr u32 P10I[8] = {1, 10, 100, 1000, 10000, 100000, 1000000, 10000000};
    // The bytes of w (first byte lowest) that are not ASCII digits: their high bits.
    [[gnu::always_inline]] static u64 nondigits(u64 w) {
        constexpr u64 H = 0x8080808080808080ull;
        const u64 ge0 = ((w | H) - 0x3030303030303030ull) & H;  // low 7 bits >= '0'
        const u64 gt9 = ((w & ~H) + 0x4646464646464646ull) & H;  // low 7 bits > '9'
        return ~(ge0 & ~gt9 & ~(w & H)) & H;
    }
    // The value of the first n (0..7) bytes of w, all digits (eight digits at once, as simdjson does).
    [[gnu::always_inline]] static u64 digits8(u64 w, int n) {
        w = ((w & 0x0F0F0F0F0F0F0F0Full) << (8 * (7 - n))) << 8;  // leading zeros (two shifts: n = 0 is all)
        w = (w * 2561) >> 8;
        w = ((w & 0x00FF00FF00FF00FFull) * 6553601) >> 16;
        return ((w & 0x0000FFFF0000FFFFull) * 42949672960001ull) >> 32;
    }
    // A number of up to 6 digits on each side of an optional point, then a byte that is not regular, read 8 bytes
    // at a time with few branches (24 bytes from p must be readable): the same mantissa and scale as
    // Lexer::number, so the same double. False (p unchanged) for anything else.
    [[gnu::always_inline]] static bool fast_num(const u8 *B, u64 &p, double &v) {
        constexpr u64 B7 = u64(0x80) << 56;  // a stop at byte 7: 7 digits or more fail below (byte 7 is regular)
        const u8 *q = B + p;
        const bool neg = *q == '-';
        q += *q == '-' || *q == '+';
        u64 w;
        std::memcpy(&w, q, 8);
        const int ni = __builtin_ctzll(nondigits(w) | B7) >> 3;
        const u64 ip = digits8(w, ni);
        q += ni;
        const bool dot = *q == '.';
        std::memcpy(&w, q + 1, 8);
        const int nf = dot ? __builtin_ctzll(nondigits(w) | B7) >> 3 : 0;
        const u64 frac = digits8(w, nf);
        q += int(dot) + nf;
        if (ni + nf == 0 || ni == 7 || nf == 7 || is_regular(*q)) return false;
        static const double p10[] = {1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6};
        const u64 mant = ip * u64(P10I[nf]) + frac;
        // With no fraction (none, or zeros) mant / 10^nf is the whole part exactly: no division needed. An
        // integer "-0" is 0 (Lexer's int), a real "-0." is -0.
        const double a = frac ? double(mant) / p10[nf] : double(ip);
        v = neg && (dot || ip) ? -a : a;
        p = u64(q - B);
        return true;
    }
    // One whole dot from p, "x y m x y l S" with white space between and after the operators: its point and
    // where it ends (after the S), reading below n only and ending by lim. False for anything else (the token
    // loop takes it then).
    static bool fast_dot(const u8 *B, u64 p, u64 n, u64 lim, double &x, double &y, u64 &end) {
        double x2, y2;
        auto num = [&](double &v) { return p + 24 <= n && fast_num(B, p, v); };
        auto ws = [&] {
            if (!is_white(B[p])) return false;
            do p++; while (p + 24 <= n && is_white(B[p]));
            return p + 24 <= n;
        };
        auto kw = [&](u8 k) {
            if (B[p] != k || !is_white(B[p + 1])) return false;
            p++;
            return ws();
        };
        if (!num(x) || !ws() || !num(y) || !ws() || !kw('m') || !num(x2) || !ws() || !num(y2) || !ws() || !kw('l') ||
            B[p] != 'S' || is_regular(B[p + 1]) || x != x2 || y != y2)
            return false;
        end = p + 1;
        return end <= lim;
    }
    struct Slot {
        u64 k = ~u64(0);
        bool ready = false;
        DotChunk c;
    };
    static constexpr u64 NONE = ~u64(0);
    static constexpr u64 CUT_SPAN = u64(1) << 20;
    Bytes buf_;
    Avail avail_;
    OpOk ok_;
    size_t C_, window_;
    std::vector<std::unique_ptr<Slot>> slots_;
    std::vector<std::thread> ths_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> jobs_;
    bool stop_ = false;
    u64 next_k_ = 0;  // next chunk to scan
    u64 done_ = 0;    // chunks below this were released
    std::vector<u64> released_;  // released chunks at or past done_ (a min-heap)

    // s_k given [0, n) final (complete: nothing follows). NONE when there is no cut in its span.
    u64 cut(u64 k, u64 n, bool complete) const {
        if (k == 0) return 0;
        const u64 a = k * C_;
        if (a >= n) return complete ? n : NONE;
        const u64 b = std::min<u64>(n, a + CUT_SPAN);
        const u8 *B = buf_.p;
        for (u64 i = std::max<u64>(a, 1); i < b;) {
            const void *q = std::memchr(B + i, 'S', size_t(b - i));
            if (!q) break;
            i = u64(static_cast<const u8 *>(q) - B);
            if (is_white(B[i - 1]) && (i + 1 < n ? is_white(B[i + 1]) : complete)) return i + 1;
            i++;
        }
        return NONE;
    }

    void work() {
        for (;;) {
            std::function<void()> job;
            u64 k = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return !jobs_.empty() || stop_ || next_k_ < done_ + window_; });
                if (!jobs_.empty()) {
                    job = std::move(jobs_.front());
                    jobs_.pop_front();
                } else if (stop_) {
                    return;
                } else {
                    k = next_k_++;
                }
            }
            if (job) {
                job();
                continue;
            }
            scan_chunk(k);
        }
    }

    void scan_chunk(u64 k) {
        // Through the next cut's span, plus slack.
        const u64 want = (k + 1) * C_ + CUT_SPAN + (u64(64) << 10);
        const u64 n = avail_(want);
        const bool complete = n < want;
        Slot &sl = *slots_[size_t(k % window_)];
        DotChunk &c = sl.c;
        c.clear();
        const u64 s0 = cut(k, n, complete), s1 = cut(k + 1, n, complete);
        if (s0 == NONE) c.stop = k * C_;  // never taken: chunk k-1 stopped before it
        else scan(c, s0, s1, n, complete, (k + 1) * C_);
        {
            std::lock_guard<std::mutex> lk(mu_);
            sl.k = k;
            sl.ready = true;
        }
        cv_.notify_all();
    }

    // Scans [s, e) (e NONE: up to the first operator boundary at or past soft) with bytes [0, n) final.
    void scan(DotChunk &c, u64 s, u64 e, u64 n, bool complete, u64 soft) {
        const u8 *B = buf_.p;
        const bool hard = e != NONE;
        const u64 view = hard ? e : n;   // a hard end follows a keyword and white space: no token crosses it
        const bool whole = hard || complete;  // a token reaching view is complete
        if (hard && e == n && complete) c.last = true;
        double num[8];
        int nn = 0;
        bool named = false;  // the operand group has a name (at name_at, name_n bytes)
        u64 name_at = 0;
        u32 name_n = 0;
        u64 grp = s;  // start of the current operand group (an operator boundary)
        // A stroke being recognised: "x y m" then one or more "x y l" to the same point, then "S".
        int cst = 0;  // 0 none, 1 after m, 2 after l
        double cx = 0, cy = 0;
        u64 cpos = 0;
        u32 cl = 0;   // its l count
        auto put_op = [&](u32 op, const double *v, int k, u64 pos) {
            DotChunk::Item it;
            it.kind = DotChunk::Op;
            it.op = op;
            it.nn = u8(k);
            it.a = u32(c.nums.size());
            it.ops = 1;
            it.pos = pos;
            c.nums.insert(c.nums.end(), v, v + k);
            c.items.push_back(it);
        };
        auto drop_cand = [&] {  // the stroke was not a dot: its operators as they are
            if (!cst) return;
            const double p[2] = {cx, cy};
            put_op(pack("m"), p, 2, cpos);
            for (u32 j = 0; j < cl; j++) put_op(pack("l"), p, 2, cpos);  // positions inside: never stopped at
            cst = 0;
        };
        auto halt = [&](u64 at) {
            drop_cand();
            c.stop = at;
        };
        u64 p = s;
        for (;;) {
            while (p < view && is_white(B[p])) p++;
            if (p >= view) {
                // A hard end comes right after an S (or is the end of the content): nothing should be pending.
                if (hard && !nn && !cst) c.end = e;
                else halt(grp);
                return;
            }
            if (!hard && nn == 0 && !cst && p >= soft) { c.stop = p; return; }
            if (nn == 0 && !cst && !named) {
                // The common case whole: a dot with nothing pending (the general path below gives the same).
                double x, y;
                u64 q;
                if (fast_dot(B, p, n, view, x, y, q)) {
                    if (c.items.empty() || c.items.back().kind != DotChunk::Run) {
                        DotChunk::Item it;
                        it.kind = DotChunk::Run;
                        it.a = u32(c.pts.size() / 2);
                        it.pos = p;
                        c.items.push_back(it);
                    }
                    DotChunk::Item &it = c.items.back();
                    it.n++;
                    it.ops += 3;
                    c.pts.push_back(x);
                    c.pts.push_back(y);
                    p = grp = q;
                    continue;
                }
            }
            const u8 ch = B[p];
            if ((ch >= '0' && ch <= '9') || ch == '+' || ch == '-' || ch == '.') {
                double v;
                if (p + 24 <= n && fast_num(B, p, v)) {  // 8 bytes at a time (they are final: n bytes are)
                    if (nn == 8) { halt(grp); return; }
                    num[nn++] = v;
                    continue;
                }
                // Lexer::number's fast path, verbatim: digits, an optional point and digits, then a byte that is
                // not regular. Anything else is lexed by the Lexer itself.
                static const double p10[] = {1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9,
                                             1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18};
                const u8 *q = B + p, *qe = B + view;
                bool neg = false;
                if (*q == '-' || *q == '+') { neg = *q == '-'; q++; }
                u64 mant = 0;
                int nd = 0, scale = 0;
                while (q < qe && u8(*q - '0') < 10 && nd < 18) { mant = mant * 10 + u64(*q - '0'); q++; nd++; }
                bool dot = false;
                if (q < qe && *q == '.') {
                    dot = true;
                    q++;
                    while (q < qe && u8(*q - '0') < 10 && nd < 18) { mant = mant * 10 + u64(*q - '0'); q++; nd++; scale++; }
                }
                if (nd > 0 && (q < qe ? !is_regular(*q) : whole) && mant < (u64(1) << 53)) {
                    v = !dot ? double(neg ? -i64(mant) : i64(mant)) : (neg ? -(double(mant) / p10[scale]) : double(mant) / p10[scale]);
                    p = u64(q - B);
                } else {
                    Lexer lx(Bytes{B, size_t(view)}, size_t(p));
                    Token t = lx.next();
                    if ((t.t != Tok::Int && t.t != Tok::Real) || (lx.pos() >= view && !whole)) { halt(grp); return; }
                    v = t.t == Tok::Int ? double(t.i) : t.r;
                    p = lx.pos();
                }
                if (nn == 8) { halt(grp); return; }
                num[nn++] = v;
                continue;
            }
            if (ch == '/') {  // a name: one per operator, for cs and CS
                u64 q = p + 1;
                while (q < view && is_regular(B[q])) q++;
                if ((q >= view && !whole) || named) { halt(grp); return; }
                named = true;
                name_at = p + 1;
                name_n = u32(q - p - 1);
                p = q;
                continue;
            }
            if (!is_regular(ch)) { halt(grp); return; }  // strings, arrays, dictionaries, comments
            u64 q = p;
            while (q < view && is_regular(B[q])) q++;
            if (q >= view && !whole) { halt(grp); return; }
            const std::string_view kw(reinterpret_cast<const char *>(B + p), size_t(q - p));
            const u32 op = kw.size() <= 3 ? pack(kw) : 0xFFFFFFFFu;
            if (named && op != pack("cs") && op != pack("CS")) {
                halt(grp);
                return;
            }
            if (named) {
                drop_cand();
                put_op(op, num, nn, grp);
                c.items.back().has_name = true;
                c.items.back().name = name_at;
                c.items.back().name_n = name_n;
            } else if (op == pack("m") && nn == 2) {
                drop_cand();
                cst = 1;
                cx = num[0], cy = num[1];
                cpos = grp;
                cl = 0;
            } else if (op == pack("l") && cst && nn == 2 && num[0] == cx && num[1] == cy) {
                cst = 2;
                cl++;
            } else if (op == pack("S") && cst == 2 && nn == 0) {
                if (c.items.empty() || c.items.back().kind != DotChunk::Run) {
                    DotChunk::Item it;
                    it.kind = DotChunk::Run;
                    it.a = u32(c.pts.size() / 2);
                    it.pos = cpos;
                    c.items.push_back(it);
                }
                DotChunk::Item &it = c.items.back();
                it.n++;
                it.ops += 2 + cl;
                c.pts.push_back(cx);
                c.pts.push_back(cy);
                cst = 0;
            } else if (op != 0xFFFFFFFFu && ok_(op)) {
                drop_cand();
                put_op(op, num, nn, grp);
            } else {
                halt(grp);
                return;
            }
            nn = 0;
            named = false;
            p = q;
            grp = q;
        }
    }
};

}  // namespace parrocha
