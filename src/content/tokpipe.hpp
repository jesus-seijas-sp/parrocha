// Parallel pre-tokenisation of one large content stream.
//
// The content is cut into chunks of about C bytes. Chunk k covers [s_k, s_{k+1}), where s_0 = 0 and s_k (k >= 1)
// is the byte after the first '\n' in [k*C, (k+1)*C), or (k+1)*C when there is none. A worker lexes chunk k
// from s_k and keeps the tokens that START before s_{k+1}; x_k is the start of the first token it did not keep.
// Lexing is stateless between tokens, so when the sequential stream reaches chunk k+1 at x_k and x_k is the
// first token start of chunk k+1 (or chunk k+1 is empty and x_k >= s_{k+2}), chunk k+1's tokens are exactly the
// sequential ones. Otherwise (a token spanning the cut) the consumer lexes sequentially from x_k until it meets
// one of a later chunk's token starts, and continues from there: the output is always the sequential stream.
// Inline images (BI) break the stateless rule: the interpreter stops the pipe there and lexes the rest itself.
//
// A pipe may start at a later place `start` (it is then s_0, and the cuts are at start + k*C).
//
// Workers stay at most `window` chunks ahead of the consumer: memory is bounded (about 56 B per token).
//
// With `fuse_paths`, a run of path construction operators each with exactly its operands (numbers only: x y m,
// x y l, 6 c, 4 v, 4 y, h, 4 re) comes as one PathOps token: its operators and their numbers in the pipe's
// arrays, its text the bytes of the run (they lex to the same tokens, for a consumer that must see them one by
// one). The interpreter applies such a run in one tight loop instead of a token at a time.
//
// Also with `fuse_paths`, a text block of the common form  BT /F size Tf (6 Tm | 2 Td) (string Tj | [...] TJ) ET
// (the array of strings and numbers only) gets a TextBlock token in front of its tokens: i = how many follow it,
// start and end both the start of BT. A consumer may apply the block at once and skip them, or ignore the header.
// PARROCHA_NOTEXTBLOCK=1: no headers.
#pragma once
#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "../syntax/lexer.hpp"

namespace parrocha {

class TokenPipe {
public:
    // avail(upto): blocks until bytes [0, upto) are final or the input is complete; returns how many bytes are
    // final (less than upto only when the input is complete and shorter).
    using Avail = std::function<u64(u64 upto)>;

    TokenPipe(Bytes buf, Avail avail, unsigned nthreads, size_t chunk = size_t(512) << 10, u64 start = 0,
              bool fuse_paths = false)
        : buf_(buf), avail_(std::move(avail)), C_(chunk), base_(start), fuse_paths_(fuse_paths), pos_(start) {
        window_ = std::max<size_t>(4, size_t(nthreads) * 2);
        slots_.resize(window_);
        for (auto &s : slots_) s = std::make_unique<Slot>();
        for (unsigned t = 0; t < nthreads; t++) ths_.emplace_back([this] { work(); });
    }
    ~TokenPipe() { stop(); }
    TokenPipe(const TokenPipe &) = delete;
    TokenPipe &operator=(const TokenPipe &) = delete;

    // Next token of the sequential stream (End at the end).
    // The fast path (the current chunk is ready and has tokens left: no lock) is small enough to inline.
    Token next() {
        if (cs_ && !seq_ && idx_ < cs_->toks.size()) [[likely]] {
            pos_ = cs_->ends[idx_];
            return cs_->toks[idx_++];
        }
        return next_slow();
    }
    // Where lexing continues after the last token returned.
    u64 pos() const { return pos_; }
    // The numbers of the OpNums token just returned (valid until the next call to next()).
    const double *nums(const Token &t) const { return cs_->nums.data() + (u64(t.i) >> 8); }
    static u32 nums_count(const Token &t) { return u32(t.i & 0xFF); }
    // Path operators of a PathOps token (PathOp codes; valid until the next call to next()), their numbers in
    // order (each operator takes its arity).
    enum PathOp : u8 { PM, PL, PC, PV, PY, PH, PRE };
    static constexpr u8 path_arity[7] = {2, 2, 6, 4, 4, 0, 4};
    struct PathRun { u32 op0, nop; u64 num0; };
    const PathRun &path_run(const Token &t) const { return cs_->pruns[size_t(t.i)]; }
    const u8 *path_ops(const PathRun &r) const { return cs_->pops.data() + r.op0; }
    const double *path_nums(const PathRun &r) const { return cs_->nums.data() + r.num0; }
    // After a TextBlock header: the k-th token after it (k < its count), and skipping them all.
    const Token &ahead(size_t k) const { return cs_->toks[idx_ + k]; }
    void skip(size_t n) {
        idx_ += n;
        pos_ = cs_->ends[idx_ - 1];
    }
    // Stops the workers; the caller lexes the rest itself from pos().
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
    [[gnu::noinline]] Token next_slow() {
        for (;;) {
            Slot *s = cs_ ? cs_ : (cs_ = ready_slot(cur_));
            if (!s) return Token{};
            if (seq_) {
                u64 p = seq_skip_ws();
                if (p >= s->n_end && !s->last) { advance(); continue; }
                if (!s->last) {
                    auto it = std::lower_bound(s->starts.begin(), s->starts.end(), p);
                    if (it != s->starts.end() && *it == p) {
                        idx_ = size_t(it - s->starts.begin());
                        seq_ = false;
                        continue;
                    }
                }
                return seq_next();
            }
            if (idx_ < s->toks.size()) {
                pos_ = s->ends[idx_];
                return s->toks[idx_++];
            }
            if (s->last) return Token{};
            u64 x = s->x;
            advance();
            Slot *n = cs_ = ready_slot(cur_);
            if (!n) return Token{};
            bool ok = n->starts.empty() ? (x >= n->n_end || n->last) : n->starts.front() == x;
            if (ok && n->starts.empty()) n->x = std::max(n->x, x);  // carry the sequential truth forward
            if (!ok || (n->starts.empty() && n->last)) start_seq(x);
        }
    }
    struct Slot {
        u64 k = ~u64(0);  // chunk held (~0: free)
        bool ready = false, last = false;
        u64 n_end = 0;    // s_{k+1}: tokens kept start before it
        u64 x = 0;        // start of the first token not kept
        std::vector<Token> toks;
        std::vector<u64> starts, ends;
        std::vector<double> nums;  // operands of OpNums and PathOps tokens
        std::vector<u8> pops;      // operators of PathOps tokens
        std::vector<PathRun> pruns;
    };
    Bytes buf_;
    Avail avail_;
    size_t C_, window_;
    u64 base_ = 0;  // s_0
    std::vector<std::unique_ptr<Slot>> slots_;
    std::vector<std::thread> ths_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool stop_ = false;
    const bool fuse_paths_;
    u64 next_k_ = 0;  // next chunk a worker takes
    u64 cur_ = 0;     // chunk the consumer reads
    size_t idx_ = 0;
    u64 pos_ = 0;
    Slot *cs_ = nullptr;  // the ready slot of chunk cur_ (consumer-owned until advance())
    // Sequential bridge.
    bool seq_ = false;
    Lexer lx_{Bytes{}, 0};
    u64 view_ = 0;        // bytes the bridge lexer may read (final)
    bool complete_ = false;

    Slot *ready_slot(u64 k) {
        Slot &s = *slots_[size_t(k % window_)];
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return (s.ready && s.k == k) || stop_; });
        return s.ready && s.k == k ? &s : nullptr;
    }
    void advance() {
        cs_ = nullptr;
        Slot &s = *slots_[size_t(cur_ % window_)];
        {
            std::lock_guard<std::mutex> lk(mu_);
            s.ready = false;
            s.k = ~u64(0);
            cur_++;
        }
        cv_.notify_all();
        idx_ = 0;
    }
    void start_seq(u64 x) {
        seq_ = true;
        view_ = 0;
        complete_ = false;
        lx_ = Lexer(Bytes{buf_.p, 0}, 0);
        ensure(x + (u64(4) << 20));
        lx_.seek(size_t(x));
        pos_ = x;
    }
    // Makes at least `upto` bytes visible to the bridge lexer (or all of them when the input ends first).
    void ensure(u64 upto) {
        if (complete_ || upto <= view_) return;
        u64 have = avail_(upto);
        if (have < upto) complete_ = true;
        if (have > view_) {
            view_ = have;
            size_t p = lx_.pos();
            lx_ = Lexer(Bytes{buf_.p, size_t(view_)}, p);
        }
    }
    u64 seq_skip_ws() {
        for (;;) {
            ensure(lx_.pos() + (u64(4) << 20));
            lx_.skip_ws();
            if (lx_.pos() < view_ || complete_) return lx_.pos();
        }
    }
    Token seq_next() {
        for (;;) {
            size_t p = lx_.pos();
            Token t = lx_.next();
            // A token that ran into the end of what is visible may be cut short: widen and lex it again.
            if (lx_.pos() >= view_ && !complete_) {
                ensure(view_ * 2 + (u64(4) << 20));
                lx_.seek(p);
                continue;
            }
            pos_ = lx_.pos();
            return t;
        }
    }
    // PathOp of a keyword, -1 if it is none.
    static int path_op(Bytes k) {
        if (k.n == 1) {
            switch (k.p[0]) {
            case 'm': return PM;
            case 'l': return PL;
            case 'c': return PC;
            case 'v': return PV;
            case 'y': return PY;
            case 'h': return PH;
            default: return -1;
            }
        }
        return k.n == 2 && k.p[0] == 'r' && k.p[1] == 'e' ? PRE : -1;
    }
    static bool kw2(const Token &t, char a, char b) {
        return t.t == Tok::Keyword && t.text.n == 2 && t.text.p[0] == a && t.text.p[1] == b;
    }
    static bool opnums2(const Token &t, char a, char b, u32 count) {
        return t.t == Tok::OpNums && t.text.n == 2 && t.text.p[0] == a && t.text.p[1] == b && nums_count(t) == count;
    }
    // The slot's last token is ET: if the tokens before it are a text block of the common form (see the header
    // comment), a TextBlock header goes in front of them.
    static void mark_text_block(Slot &sl, const u8 *bp) {
        const auto &T = sl.toks;
        const size_t e = T.size() - 1;  // ET
        if (e < 6) return;
        size_t j = e - 1, k;
        if (kw2(T[j], 'T', 'j')) {
            if (T[j - 1].t != Tok::String && T[j - 1].t != Tok::HexString) return;
            k = j - 1;
        } else if (kw2(T[j], 'T', 'J')) {
            if (T[j - 1].t != Tok::ArrayClose) return;
            k = j - 1;
            for (int guard = 0; k > 0 && guard < 256; guard++) {
                const Tok x = T[k - 1].t;
                if (x != Tok::String && x != Tok::HexString && x != Tok::Int && x != Tok::Real) break;
                k--;
            }
            if (k == 0 || T[k - 1].t != Tok::ArrayOpen) return;
            k--;
        } else {
            return;
        }
        if (k < 4) return;
        if (!opnums2(T[k - 1], 'T', 'm', 6) && !opnums2(T[k - 1], 'T', 'd', 2)) return;
        if (!opnums2(T[k - 2], 'T', 'f', 1) || T[k - 3].t != Tok::Name || !kw2(T[k - 4], 'B', 'T')) return;
        const size_t b = k - 4;
        Token h;
        h.t = Tok::TextBlock;
        h.i = i64(e - b + 1);
        h.text = Bytes{bp + sl.starts[b], size_t(sl.ends[e] - sl.starts[b])};
        const u64 at = sl.starts[b];
        sl.toks.insert(sl.toks.begin() + std::ptrdiff_t(b), h);
        sl.starts.insert(sl.starts.begin() + std::ptrdiff_t(b), at);
        sl.ends.insert(sl.ends.begin() + std::ptrdiff_t(b), at);
    }
    // s_k (see the header comment) given that bytes [0, n) are final.
    u64 cut(u64 k, u64 n) const {
        if (k == 0) return std::min(base_, n);
        u64 a = base_ + k * C_;
        if (a >= n) return n;
        u64 b = std::min<u64>(n, a + C_);
        const void *q = std::memchr(buf_.p + a, '\n', size_t(b - a));
        return q ? u64(static_cast<const u8 *>(q) - buf_.p) + 1 : b;
    }
    void work() {
        for (;;) {
            u64 k;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || next_k_ < cur_ + window_; });
                if (stop_) return;
                k = next_k_++;
            }
            // Through the next cut, plus slack for a token that crosses it.
            const u64 want = base_ + (k + 2) * C_ + (u64(64) << 10);
            const u64 n = avail_(want);
            const bool complete = n < want;
            const u64 s0 = cut(k, n), s1 = cut(k + 1, n);
            const bool last = complete && s1 >= n;
            Slot &sl = *slots_[size_t(k % window_)];
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || sl.k == ~u64(0); });
                if (stop_) return;
                sl.k = k;
                sl.ready = false;
            }
            sl.toks.clear();
            sl.starts.clear();
            sl.ends.clear();
            sl.nums.clear();
            sl.pops.clear();
            sl.pruns.clear();
            sl.last = last;
            sl.n_end = s1;
            // Lex only this chunk plus slack: a worker must not run on to the end of the buffer (a stream of nothing
            // but whitespace would make every chunk scan all of it). A token reaching the bound is not kept, and x
            // is then a lower bound of the next token start (the consumer bridges sequentially from it).
            const u64 e = last ? n : std::min<u64>(n, s1 + (u64(64) << 10));
            const bool cplt = complete && e == n;
            Lexer lx(Bytes{buf_.p, size_t(e)}, size_t(s0));
            u64 x = s1;
            // A run of numbers is held back here until the next token: a keyword takes them into one OpNums token;
            // anything else, the end of the chunk, or a full buffer lets them through as plain tokens. (Any split
            // is the same to the interpreter: it appends operands in order.)
            // Each number is kept as its value (and, for plain tokens, its integer and kind) rather than as a token:
            // most become operands.
            constexpr size_t RUN = 255;
            double run_v[RUN];
            i64 run_i[RUN];
            bool run_int[RUN];
            u64 run_s[RUN], run_e[RUN];
            size_t nrun = 0;
            auto num_token = [&](size_t k) {
                Token t;
                t.text = Bytes{buf_.p + run_s[k], size_t(run_e[k] - run_s[k])};
                if (run_int[k]) { t.t = Tok::Int; t.i = run_i[k]; }
                else { t.t = Tok::Real; t.r = run_v[k]; }
                return t;
            };
            // The open run of path operators (PathOps), emitted before any other token. (Members read per token
            // are copied first: the consumer writes its own members, next to them, on every token.)
            const bool fuse = fuse_paths_;
            static const bool no_text_block = getenv("PARROCHA_NOTEXTBLOCK") != nullptr;
            const bool fuse_text = fuse && !no_text_block;
            const u8 *const bp = buf_.p;
            bool pr_open = false;
            u64 pr_s = 0, pr_e = 0;
            auto close_run = [&] {
                if (!pr_open) return;
                Token t;
                t.t = Tok::PathOps;
                t.i = i64(sl.pruns.size() - 1);
                t.text = Bytes{bp + pr_s, size_t(pr_e - pr_s)};
                sl.toks.push_back(t);
                sl.starts.push_back(pr_s);
                sl.ends.push_back(pr_e);
                pr_open = false;
            };
            auto flush = [&] {
                close_run();
                for (size_t k = 0; k < nrun; k++) {
                    sl.toks.push_back(num_token(k));
                    sl.starts.push_back(run_s[k]);
                    sl.ends.push_back(run_e[k]);
                }
                nrun = 0;
            };
            for (;;) {
                lx.skip_ws();
                const u64 st = lx.pos();
                if (st >= s1 && !last) { x = st; break; }
                if (st >= e) { x = st; break; }
                {
                    const u8 c = bp[st];
                    double v;
                    i64 iv;
                    bool is_int;
                    if ((u8(c - '0') < 10 || c == '-' || c == '+' || c == '.') && lx.number_fast(&v, &iv, &is_int)) {
                        if (!cplt && lx.pos() >= e) { x = st; break; }  // may be cut short: the consumer re-lexes it
                        if (nrun == RUN) flush();
                        run_v[nrun] = is_int ? double(iv) : v;
                        run_i[nrun] = is_int ? iv : 0;
                        run_int[nrun] = is_int;
                        run_s[nrun] = st;
                        run_e[nrun] = lx.pos();
                        nrun++;
                        continue;
                    }
                }
                Token t = lx.next();
                if (t.t == Tok::End) { x = st; break; }
                if (!cplt && lx.pos() >= e) { x = st; break; }  // may be cut short: the consumer re-lexes it
                if (t.t == Tok::Int || t.t == Tok::Real) {
                    if (nrun == RUN) flush();
                    run_v[nrun] = t.t == Tok::Int ? double(t.i) : t.r;
                    run_i[nrun] = t.i;
                    run_int[nrun] = t.t == Tok::Int;
                    run_s[nrun] = st;
                    run_e[nrun] = lx.pos();
                    nrun++;
                    continue;
                }
                if (fuse && t.t == Tok::Keyword) {
                    const int k = path_op(t.text);
                    if (k >= 0 && nrun == path_arity[k]) {
                        if (pr_open && sl.pruns.back().nop >= 4096) close_run();  // runs of bounded size
                        if (!pr_open) {
                            pr_open = true;
                            pr_s = nrun ? run_s[0] : st;
                            sl.pruns.push_back(PathRun{u32(sl.pops.size()), 0, sl.nums.size()});
                        }
                        sl.nums.insert(sl.nums.end(), run_v, run_v + nrun);
                        sl.pops.push_back(u8(k));
                        sl.pruns.back().nop++;
                        pr_e = lx.pos();
                        nrun = 0;
                        continue;
                    }
                }
                if (t.t == Tok::Keyword && nrun > 0) {
                    close_run();
                    const u64 first = sl.nums.size();
                    sl.nums.insert(sl.nums.end(), run_v, run_v + nrun);
                    t.t = Tok::OpNums;
                    t.i = i64(u64(nrun) | first << 8);
                    sl.toks.push_back(t);
                    sl.starts.push_back(run_s[0]);
                    sl.ends.push_back(lx.pos());
                    nrun = 0;
                    continue;
                }
                flush();  // (closes the open path run)
                sl.toks.push_back(t);
                sl.starts.push_back(st);
                sl.ends.push_back(lx.pos());
                if (fuse_text && t.t == Tok::Keyword && t.text.n == 2 && t.text.p[0] == 'E' && t.text.p[1] == 'T') mark_text_block(sl, bp);
            }
            flush();
            sl.x = x;
            {
                std::lock_guard<std::mutex> lk(mu_);
                sl.ready = true;
                if (last) next_k_ = ~u64(0) >> 1;  // nothing after the last chunk
            }
            cv_.notify_all();
        }
    }
};

}  // namespace parrocha
