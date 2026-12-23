// Unit tests (no framework). Exit code = number of failures.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "../src/filter/inflate.hpp"
#include "../src/syntax/lexer.hpp"
#include "../src/content/tokpipe.hpp"
#include "../src/func/type4.hpp"
#include "../src/func/pscalc.hpp"
#include "../src/doc/document.hpp"
#include "../src/filter/jpx.hpp"
#include <random>
#include <string>

using namespace parrocha;

static int failures = 0;
#define CHECK(cond)                                                       \
    do {                                                                  \
        if (!(cond)) {                                                    \
            printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
            failures++;                                                   \
        }                                                                 \
    } while (0)

static Bytes B(const char *s) { return {reinterpret_cast<const u8 *>(s), strlen(s)}; }

static std::vector<u8> hex(const char *h) {
    std::vector<u8> v;
    for (size_t i = 0; h[i] && h[i + 1]; i += 2) {
        auto d = [](char c) { return c <= '9' ? c - '0' : c - 'a' + 10; };
        v.push_back(u8(d(h[i]) * 16 + d(h[i + 1])));
    }
    return v;
}

static void numbers() {
    bool is_int;
    i64 iv;
    double rv;
    CHECK(parse_number(B("+.850"), &is_int, &iv, &rv) && !is_int && rv == 0.85);
    CHECK(parse_number(B("-.0"), &is_int, &iv, &rv) && !is_int && rv == 0.0 && std::signbit(rv));
    CHECK(parse_number(B("4."), &is_int, &iv, &rv) && !is_int && rv == 4.0);
    CHECK(parse_number(B("00012"), &is_int, &iv, &rv) && is_int && iv == 12);
    CHECK(parse_number(B("-17"), &is_int, &iv, &rv) && is_int && iv == -17);
    CHECK(parse_number(B("0.1"), &is_int, &iv, &rv) && rv == 0.1);
    CHECK(parse_number(B("123.456"), &is_int, &iv, &rv) && rv == 123.456);
    CHECK(parse_number(B("18446744073709551615"), &is_int, &iv, &rv) && !is_int && rv == 18446744073709551615.0);
    CHECK(!parse_number(B("+"), &is_int, &iv, &rv));
    CHECK(!parse_number(B("."), &is_int, &iv, &rv));
    CHECK(!parse_number(B("1.2.3"), &is_int, &iv, &rv));
    CHECK(!parse_number(B("1e5"), &is_int, &iv, &rv));  // not PDF syntax
}

// The lexer's fast number path (8 digits at a time) against parse_number, bit for bit, at every length and cut.
static void lexer_numbers() {
    std::mt19937 rng(99);
    const char *ends[] = {" ", "\n", "/", "[", "(", "", "%", "]"};
    for (int it = 0; it < 200000; it++) {
        std::string n;
        if (rng() % 4 == 0) n += "-+"[rng() % 2];
        int a = int(rng() % 22), b = rng() % 3 ? int(rng() % 12) : -1;
        for (int k = 0; k < a; k++) n += char('0' + rng() % 10);
        if (b >= 0) {
            n += '.';
            for (int k = 0; k < b; k++) n += char('0' + rng() % 10);
        }
        std::string src = n + ends[rng() % 8];
        Lexer lx(Bytes{reinterpret_cast<const u8 *>(src.data()), src.size()});
        Token t = lx.next();
        bool is_int = false;
        i64 iv = 0;
        double rv = 0;
        const bool ok = parse_number(Bytes{reinterpret_cast<const u8 *>(n.data()), n.size()}, &is_int, &iv, &rv);
        if (!ok) continue;  // "+", ".", "-." and the like: not numbers either way
        bool same = std::string(t.text.sv()) == n && (is_int ? t.t == Tok::Int && t.i == iv
                                                             : t.t == Tok::Real && std::memcmp(&t.r, &rv, 8) == 0);
        CHECK(same);
        if (!same) { printf("  number %s\n", n.c_str()); return; }
    }
}

static void lexer() {
    Store st;
    const char *src = "<< /Type /Page /Kids [1 0 R 2 0 R] /N#20x (a\\(b\\)c) /H <414> /R 3.5 >>";
    Lexer lx(B(src));
    Parser ps(st, lx);
    auto o = ps.object();
    CHECK(o && o->is(Kind::Dict));
    if (!o) return;
    Obj kids = st.get(*o, n_Kids);
    CHECK(kids.is(Kind::Array) && kids.a == 2 && st.array(kids)[1].is(Kind::Ref) && st.array(kids)[1].i == 2);
    Obj sp = st.get(*o, st.intern("N x"));
    CHECK(sp.is(Kind::String) && st.str(sp) == "a(b)c");
    Obj r = st.get(*o, st.intern("R"));
    CHECK(r.is(Kind::Real) && r.r == 3.5);
    // Deep nesting is refused, not a stack overflow.
    std::string deep(100000, '[');
    Lexer l2(B(deep.c_str()));
    Parser p2(st, l2);
    CHECK(!p2.object());
}

static void inflate_tests() {
    auto a = hex("78dacb48cdc9c957c8402701680308b1");
    auto r = inflate(Bytes{a.data(), a.size()}, 1 << 20);
    CHECK(r.complete && std::string(r.out.begin(), r.out.end()) == "hello hello hello hello");
    auto c = inflate(Bytes{a.data(), a.size()}, 5);  // cap
    CHECK(c.capped && c.out.size() <= 5);
    std::vector<u8> junk(1000, 0xff);
    auto j = inflate(Bytes{junk.data(), junk.size()}, 1 << 20);  // must terminate, no crash
    CHECK(!j.complete || j.out.size() < (1 << 20));
}

// Streamed PNG predictor (inflate_png_seq) against unpredict(): random rows, each with a random filter (all five
// plus an unknown tag), forward-filtered here and wrapped in stored deflate blocks of awkward sizes.
static void png_stream() {
    u64 x = 0x9e3779b97f4a7c15ull;
    auto rnd = [&] { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x; };
    for (int t = 0; t < 12; t++) {
        const size_t bpp = size_t(1 + t % 4), cols = size_t(1 + rnd() % 300), row = bpp * cols, rows = size_t(1 + rnd() % 60);
        std::vector<u8> img(row * rows), filt;
        for (auto &v : img) v = u8(rnd() % 7 == 0 ? rnd() : (&v - img.data()) * 3 / bpp);
        std::vector<u8> zero(row, 0);
        for (size_t r = 0; r < rows; r++) {
            const u8 ft = u8(rnd() % 6 == 5 ? 7 : rnd() % 5);
            const u8 *cur = img.data() + r * row, *up = r ? cur - row : zero.data();
            filt.push_back(ft);
            for (size_t i = 0; i < row; i++) {
                const int a = i >= bpp ? cur[i - bpp] : 0, b = up[i], c = i >= bpp ? up[i - bpp] : 0;
                int pr = 0;
                if (ft == 1) pr = a;
                else if (ft == 2) pr = b;
                else if (ft == 3) pr = (a + b) >> 1;
                else if (ft == 4) {
                    const int pa = std::abs(b - c), pb = std::abs(a - c), pc = std::abs(a + b - 2 * c);
                    pr = (pa <= pb && pa <= pc) ? a : pb <= pc ? b : c;
                }
                filt.push_back(u8(cur[i] - pr));
            }
        }
        if (t % 3 == 0) filt.resize(filt.size() - 1 - rnd() % 3);  // a trailing partial row is dropped
        std::vector<u8> z = {0x78, 0x01};
        for (size_t o = 0; o < filt.size() || o == 0;) {
            const size_t n = std::min<size_t>(filt.size() - o, 1 + rnd() % 997);
            const bool last = o + n >= filt.size();
            z.push_back(last ? 1 : 0);
            z.push_back(u8(n)); z.push_back(u8(n >> 8)); z.push_back(u8(~n)); z.push_back(u8(~n >> 8));
            z.insert(z.end(), filt.begin() + ptrdiff_t(o), filt.begin() + ptrdiff_t(o + n));
            o += n;
            if (last) break;
        }
        std::vector<u8> want = filt;
        CHECK(unpredict(want, 15, int(bpp), 8, int(cols)).has_value());
        std::vector<u8> got(want.size(), 0xaa);
        size_t emitted = 0;
        std::function<void(u64, const u8 *, size_t)> emit = [&](u64 pos, const u8 *p, size_t n) {
            CHECK(n == row && pos % row == 0 && pos + n <= got.size());
            if (pos + n <= got.size()) std::memcpy(got.data() + pos, p, n);
            emitted += n;
        };
        inflate_png_seq(Bytes{z.data(), z.size()}, row, bpp, emit);
        CHECK(got == want && emitted == want.size());
    }
}

// TokenPipe must give exactly the sequential token stream, whatever crosses its chunk cuts. Numbers compare by
// value (the interpreter's view): the pipe may hand a run of them with the keyword after them as one OpNums token.
static std::pair<int, std::string> tok_key(const Token &t) {
    if (t.t == Tok::Int || t.t == Tok::Real) {
        char v[64];
        snprintf(v, sizeof v, "%.17g", t.t == Tok::Int ? double(t.i) : t.r);
        return {-1, v};
    }
    return {int(t.t), std::string(t.text.sv())};
}
static void token_pipe() {
    std::mt19937 rng(12345);
    const char *pieces[] = {"1 0 0 1 10.5 -3 cm\n", "/F1 12 Tf\n", "(a long\nstring (with) parens\n and more) Tj\n",
                            "% a comment\n", "<48656c6c6f> Tj\n", "[(x) -20 (y)] TJ\n", "0.25 g 1 2 3 4 re f\n",
                            "<< /K 1 >> BDC EMC\n", "q Q ", "12345678901234567890 ", "\n\n\n", "1 2 [3 4 Tj 5] 6 m\n",
                            "-.5 7 [8 ] 9 l ", "1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 c\n", "3.0 -0 +4 TL\n",
                            "1 2 m 3.5 4 l\n5 6 7 8 9 10 c h\n", "1 2 3 4 v 5 6 7 8 y 9 10 11 12 re ", "h h f\n",
                            "7 1 2 m (s) h /N 3 l\n", "1 2 3 l 4 m 0 0 m\n"};
    std::string many;  // a run of numbers too long to fuse
    for (int i = 0; i < 300; i++) many += std::to_string(i) + (i % 7 ? " " : ".5\n");
    many += "re\n";
    for (int round = 0; round < 40; round++) {
        std::string c;
        if (round % 4 == 3) c += many;
        int n = 50 + int(rng() % 400);
        for (int i = 0; i < n; i++) c += pieces[rng() % (sizeof(pieces) / sizeof(*pieces))];
        Bytes b{reinterpret_cast<const u8 *>(c.data()), c.size()};
        std::vector<std::pair<int, std::string>> seq, got;
        Lexer lx(b);
        for (Token t; (t = lx.next()).t != Tok::End;) seq.push_back(tok_key(t));
        size_t chunk = 16 + rng() % 200;
        unsigned th = 1 + rng() % 4;
        // Half the rounds reveal the bytes gradually (as the streaming inflater does).
        bool gradual = round % 2;
        std::atomic<u64> shown{gradual ? 0 : c.size()};
        std::thread feeder;
        if (gradual)
            feeder = std::thread([&] {
                for (u64 v = 0; v < c.size(); v += 37) { shown = v; std::this_thread::yield(); }
                shown = c.size();
            });
        TokenPipe::Avail av = [&](u64 upto) -> u64 {
            for (;;) {
                u64 v = shown.load();
                if (v >= upto || v == c.size()) return v;
                std::this_thread::yield();
            }
        };
        {
            const bool fuse = round % 3 != 0;
            TokenPipe tp(b, av, th, chunk, 0, fuse);
            for (Token t; (t = tp.next()).t != Tok::End;) {
                if (t.t == Tok::PathOps) {
                    // Its operators and numbers, and its bytes lexed again: both the sequential tokens.
                    CHECK(fuse);
                    const TokenPipe::PathRun &pr = tp.path_run(t);
                    const u8 *o = tp.path_ops(pr);
                    const double *v = tp.path_nums(pr);
                    static const char *const kw[] = {"m", "l", "c", "v", "y", "h", "re"};
                    std::vector<std::pair<int, std::string>> a, r;
                    for (u32 j = 0; j < pr.nop; j++) {
                        for (u32 k = 0; k < TokenPipe::path_arity[o[j]]; k++) {
                            Token n;
                            n.t = Tok::Real;
                            n.r = *v++;
                            a.push_back(tok_key(n));
                        }
                        a.push_back({int(Tok::Keyword), kw[o[j]]});
                    }
                    const size_t s0 = size_t(t.text.p - b.p);
                    Lexer rl(Bytes{b.p, s0 + t.text.n}, s0);
                    for (Token q; (q = rl.next()).t != Tok::End;) r.push_back(tok_key(q));
                    CHECK(a == r);
                    got.insert(got.end(), r.begin(), r.end());
                    continue;
                }
                if (t.t == Tok::OpNums) {
                    const double *v = tp.nums(t);
                    for (u32 k = 0; k < TokenPipe::nums_count(t); k++) {
                        Token n;
                        n.t = Tok::Real;
                        n.r = v[k];
                        got.push_back(tok_key(n));
                    }
                    t.t = Tok::Keyword;
                }
                got.push_back(tok_key(t));
            }
        }
        if (feeder.joinable()) feeder.join();
        CHECK(got == seq);
        if (got != seq) { printf("  round %d chunk %zu threads %u: %zu vs %zu tokens\n", round, chunk, th, got.size(), seq.size()); break; }
    }
}

// The type 4 interpreter: branches that leave different stack depths, outputs taken from the top.
static void pscalc_depth() {
    auto run = [](const char *code, std::initializer_list<double> in, int nout, double *out) {
        PsCalc c;
        if (!c.parse(Bytes{reinterpret_cast<const u8 *>(code), std::strlen(code)})) return false;
        std::vector<double> v(in);
        return c.eval(v.data(), int(v.size()), out, nout);
    };
    const char *p = "{ dup 0.5 gt { pop 1 0 0 -1 } { } ifelse dup 0 lt { pop } { 0 1 } ifelse }";
    double o[3];
    CHECK(run(p, {0.9}, 3, o) && o[0] == 1 && o[1] == 0 && o[2] == 0);
    CHECK(run(p, {0.2}, 3, o) && o[0] == 0.2 && o[1] == 0 && o[2] == 1);
    CHECK(run("{ 3 1 roll exch 2 copy add 3 index }", {1, 2, 3}, 2, o) && o[0] == 3 && o[1] == 3);  // 3 2 1 3 3
    CHECK(run("{ 7 2 idiv 7 2 mod 1 3 bitshift -8 -1 bitshift }", {}, 4, o) && o[0] == 3 && o[1] == 1 && o[2] == 8 && o[3] == 2147483644);  // logical shift
    CHECK(!run("{ pop pop }", {1}, 0, o));          // underflow
    CHECK(!run("{ 1 { 2 } }", {}, 1, o));           // a procedure without if
    CHECK(!run("{ 1 2 frobnicate }", {}, 1, o));    // unknown operator
}

// Type 4 runs of (b·b + K + a) mod p (the int16 Montgomery chains) against a direct evaluation.
static void type4_mod_chain() {
    std::mt19937 rng(7);
    for (int p : {4093, 16381, 101, 7919, 3}) {
        std::vector<int> K(40);
        std::string code = "{ cvi exch cvi exch\n";
        for (int &k : K) {
            k = int(rng() % 100000);
            code += "dup dup mul " + std::to_string(k) + " add 3 2 roll add " + std::to_string(p) + " mod\n";
        }
        code += std::to_string(p) + " div exch " + std::to_string(p) + " div exch }";
        const double dom[4] = {0, 2000, 0, 2000};
        auto f = compile_type4(Bytes{reinterpret_cast<const u8 *>(code.data()), code.size()}, 2, 2, dom);
        CHECK(f.has_value());
        if (!f) continue;
        Type4 &t = **f;
        for (int i = 0; i < 4; i++) t.range[i] = i & 1 ? 1 : 0;
        const int n = 1000;
        std::vector<double> in(size_t(2) * Type4::LANES), out(size_t(2) * Type4::LANES);
        for (int i = 0; i < n; i++) {
            in[size_t(i)] = double(rng() % 200000) / 100.0;
            in[size_t(Type4::LANES) + size_t(i)] = double(rng() % 200000) / 100.0;
        }
        auto s = t.make_scratch();
        t.eval(in.data(), out.data(), n, *s);
        int bad = 0;
        for (int i = 0; i < n; i++) {
            i64 a = i64(in[size_t(i)]), b = i64(in[size_t(Type4::LANES) + size_t(i)]);
            for (int k : K) {
                i64 c = (b * b + k + a) % p;
                a = b;
                b = c;
            }
            if (out[size_t(i)] != double(a) / p || out[size_t(Type4::LANES) + size_t(i)] != double(b) / p) bad++;
        }
        CHECK(bad == 0);
        if (bad) printf("  mod chain p %d: %d of %d lanes differ\n", p, bad, n);
    }
}

// Type 4 Feistel runs mixing (x + y·y + k) mod p and (x + c·y + k) mod p rounds (x86: linear chain steps, lazy
// reduction, constants folded into offsets), long and short, on random and edge inputs, against a direct
// evaluation; also runs the chain must refuse (a dividend that may be negative) and a modulus with large residues.
static void type4_mod_chain_mixed() {
    std::mt19937 rng(23);
    struct Case { int p, rounds, n; double lo, hi; };
    const Case cases[] = {{3457, 3000, 4072, 0, 1000},  {3001, 200, 1500, 0, 1000},   {4093, 64, 777, 0, 1000},
                          {16381, 300, 1000, 0, 30000}, {101, 100, 600, 0, 2000},     {3, 40, 100, 0, 50},
                          {7919, 120, 900, -1000, 1000}, {32749, 80, 500, 0, 40000}, {3467, 17, 300, 0, 1000}};
    for (const Case &cs : cases) {
        const int p = cs.p;
        std::vector<int> K(size_t(cs.rounds)), Cf(size_t(cs.rounds));
        std::string code = "{ cvi exch cvi exch\n";
        for (int r = 0; r < cs.rounds; r++) {
            const int pick = int(rng() % 8);
            K[size_t(r)] = pick == 0 ? 0 : pick == 1 ? p - 1 : int(rng() % u32(p));
            Cf[size_t(r)] = rng() % 2 ? 0 : pick == 2 ? p - 1 : pick == 3 ? 2 : 2 + int(rng() % u32(std::max(1, p - 2)));
            if (Cf[size_t(r)])
                code += "dup " + std::to_string(Cf[size_t(r)]) + " mul " + std::to_string(K[size_t(r)]) + " add 3 -1 roll add " + std::to_string(p) + " mod\n";
            else
                code += "dup dup mul " + std::to_string(K[size_t(r)]) + " add 3 2 roll add " + std::to_string(p) + " mod\n";
        }
        code += std::to_string(p) + " div exch " + std::to_string(p) + " div exch }";
        const double dom[4] = {cs.lo, cs.hi, cs.lo, cs.hi};
        auto f = compile_type4(Bytes{reinterpret_cast<const u8 *>(code.data()), code.size()}, 2, 2, dom);
        CHECK(f.has_value());
        if (!f) continue;
        Type4 &t = **f;
        for (int i = 0; i < 4; i++) t.range[i] = i & 1 ? 1 : 0;
        const int n = cs.n;
        std::vector<double> in(size_t(2) * Type4::LANES), out(size_t(2) * Type4::LANES);
        const double edge[] = {cs.lo, cs.hi, cs.lo + 0.5, cs.hi - 0.25, 0, double(p - 1), double(p), double(p / 2)};
        for (int i = 0; i < n; i++)
            for (int k = 0; k < 2; k++) {
                double v = rng() % 4 == 0 ? edge[rng() % 8] : cs.lo + (cs.hi - cs.lo) * double(rng() % 1000001) / 1e6;
                in[size_t(k) * Type4::LANES + size_t(i)] = std::clamp(v, cs.lo, cs.hi);
            }
        auto s = t.make_scratch();
        t.eval(in.data(), out.data(), n, *s);
        int bad = 0;
        for (int i = 0; i < n; i++) {
            i64 a = i64(in[size_t(i)]), b = i64(in[size_t(Type4::LANES) + size_t(i)]);
            for (int r = 0; r < cs.rounds; r++) {
                const i64 c = ((Cf[size_t(r)] ? i64(Cf[size_t(r)]) * b : b * b) + K[size_t(r)] + a) % p;  // truncated, as PostScript
                a = b;
                b = c;
            }
            if (out[size_t(i)] != double(a) / p || out[size_t(Type4::LANES) + size_t(i)] != double(b) / p) bad++;
        }
        CHECK(bad == 0);
        if (bad) printf("  mixed mod chain p %d, %d rounds: %d of %d lanes differ\n", p, cs.rounds, bad, n);
    }
}

// Type 4 escape-time loop whose test is spelt `4 lt` or `4 ge not` at random per iteration: they differ only for
// NaN, which the Domain rules out, so the NaN-blind merge leaves one loop program. NaN inputs take the unmerged
// sequence and keep each spelling's own NaN behaviour.
static void type4_nan_merge() {
    std::mt19937 rng(11);
    const int N = 300;
    std::vector<int> variant(N);
    std::string code = "{ 0 0 0\n";
    for (int &v : variant) {
        v = int(rng() % 2);
        code += "1 index dup mul 1 index dup mul add ";
        code += v ? "4 ge not" : "4 lt";
        code += " { 2 copy mul 2 mul 4 index add 3 1 roll dup mul exch dup mul exch sub 4 index add exch "
                "3 2 roll 1 add 3 1 roll } if\n";
    }
    code += "pop pop exch pop exch pop " + std::to_string(N) + " div }";
    const double dom[4] = {-2, 1, -1.5, 1.5};
    auto f = compile_type4(Bytes{reinterpret_cast<const u8 *>(code.data()), code.size()}, 2, 1, dom);
    CHECK(f.has_value());
    if (!f) return;
    Type4 &t = **f;
    t.range[0] = 0, t.range[1] = 1;
    const bool off = getenv("PARROCHA_NONANMERGE") != nullptr;
    CHECK(t.programs() == 4);                   // head, the two spellings, tail
    CHECK(t.programs_used() == (off ? 4 : 3));  // one spelling left
    for (int with_nan = 0; with_nan < 2; with_nan++) {
        const int n = 2000;
        std::vector<double> in(size_t{2} * Type4::LANES), out(size_t{Type4::LANES});
        for (int i = 0; i < n; i++) {
            in[size_t(i)] = -2 + 3 * double(rng() % 100000) / 100000.0;
            in[size_t(Type4::LANES) + size_t(i)] = -1.5 + 3 * double(rng() % 100000) / 100000.0;
            if (with_nan && i % 7 == 0) in[size_t(i % 2) * Type4::LANES + size_t(i)] = NAN;
        }
        auto s = t.make_scratch();
        t.eval(in.data(), out.data(), n, *s);
        int bad = 0;
        for (int i = 0; i < n; i++) {
            const double cx = in[size_t(i)], cy = in[size_t(Type4::LANES) + size_t(i)];
            double zx = 0, zy = 0, k = 0;
            for (int v : variant) {
                const double r = zx * zx + zy * zy;
                if (v ? !(4 <= r) : r < 4) {
                    const double y = zx * zy * 2 + cy;
                    zx = (zx * zx - zy * zy) + cx;
                    zy = y;
                    k += 1;
                }
            }
            if (out[size_t(i)] != k / N) bad++;
        }
        CHECK(bad == 0);
        if (bad) printf("  nan merge (nan inputs %d): %d of %d lanes differ\n", with_nan, bad, n);
    }
}

// A long run of one iterated unit (the streaming executor's one-program path: on x86-64 the loop kernel, its
// fixed points and in-kernel tortoise), then a run with a trap whose test multiplies two sines (settled by the
// static error bound): the counter and the final state against a scalar reference, bit for bit.
static void type4_orbit_runs() {
    const int N1 = 700, N2 = 300;
    const std::string step = " { 2 copy mul 2 mul 4 index add 3 1 roll dup mul exch dup mul exch sub 4 index add exch "
                             "3 2 roll 1 add 3 1 roll } if\n";
    const std::string esc = "1 index dup mul 1 index dup mul add 4 lt";
    std::string code = "{ 0 0 0\n";
    for (int i = 0; i < N1; i++) code += esc + step;
    for (int i = 0; i < N2; i++)
        code += "1 index 1677 mul sin 1 index 1677 mul sin mul 0.85 gt { pop 1e10 } if " + esc + step;
    code += "5 -2 roll pop pop }";  // outputs k, zx, zy (the stack after the units is cx cy k zx zy)
    const double dom[4] = {-2, 1, -1.5, 1.5};
    auto f = compile_type4(Bytes{reinterpret_cast<const u8 *>(code.data()), code.size()}, 2, 3, dom);
    CHECK(f.has_value());
    if (!f) return;
    Type4 &t = **f;
    for (int k = 0; k < 3; k++) t.range[2 * k] = -1e300, t.range[2 * k + 1] = 1e300;
    std::mt19937 rng(5);
    const int n = 3000;
    std::vector<double> in(size_t{2} * Type4::LANES), out(size_t{3} * Type4::LANES);
    for (int i = 0; i < n; i++) {
        // Mostly inside the main cardioid and the period-2 bulb (cycles), some outside (escapes).
        const double r = double(rng() % 100000) / 100000.0, a = double(rng() % 100000) / 100000.0 * 6.283185307179586;
        const bool bulb = i % 3 == 0;
        in[size_t(i)] = bulb ? -1 + 0.3 * r * std::cos(a) : 0.25 * r * std::cos(a);
        in[size_t(Type4::LANES) + size_t(i)] = (bulb ? 0.3 : 0.5) * r * std::sin(a);
    }
    auto s = t.make_scratch();
    t.eval(in.data(), out.data(), n, *s);
    auto sind = [](double x) { return std::sin(std::fmod(x, 360.0) * (3.14159265358979323846 / 180.0)); };
    int bad = 0;
    for (int i = 0; i < n; i++) {
        const double cx = in[size_t(i)], cy = in[size_t(Type4::LANES) + size_t(i)];
        double zx = 0, zy = 0, k = 0;
        for (int u = 0; u < N1 + N2; u++) {
            if (u >= N1 && sind(zx * 1677) * sind(zy * 1677) > 0.85) zy = 1e10;
            if (zx * zx + zy * zy < 4) {
                const double y = zx * zy * 2 + cy;
                zx = (zx * zx - zy * zy) + cx;
                zy = y;
                k += 1;
            }
        }
        if (out[size_t(i)] != k || out[size_t(Type4::LANES) + size_t(i)] != zx || out[size_t(2 * Type4::LANES) + size_t(i)] != zy) bad++;
    }
    CHECK(bad == 0);
    if (bad) printf("  orbit runs: %d of %d lanes differ\n", bad, n);
}

// The z² + c certificate (Type4::lanes_closed): a run of escape-time steps whose z is not read afterwards gives
// the same counts as iterating, for c deep inside the cardioid and the period-2 disc (closed early), near and on
// their boundaries (c = 1/4, the contact point −3/4, multipliers 1 − 10^-k: closed only when provable, else
// iterated), outside, with and without an orbit trap. A later test of z that the certificate decides on its
// discs (zx > 0) may let it close lanes; a run whose final z is read otherwise (an output, a later sum) must
// close nothing. The margin shortcut (Type4::lanes_margin, a level of detail) closes lanes only where nothing but
// the step is tested; here it agrees with iterating, the grid's near-boundary points included.
static void type4_mandel_runs() {
    const std::string step = " { 2 copy mul 2 mul 4 index add 3 1 roll dup mul exch dup mul exch sub 4 index add exch "
                             "3 2 roll 1 add 3 1 roll } if\n";
    const std::string esc = "1 index dup mul 1 index dup mul add 4 lt";
    const std::string trap = "1 index 1677 mul sin 1 index 1677 mul sin mul 0.85 gt { pop 1e10 } if ";
    const int N = 3000;
    // Inputs: c by its multiplier λ (cardioid: c = λ/2 − λ²/4; disc: c = λ/4 − 1), |λ| from 0 to 1 − 1e-9 and
    // exactly 1, plus random points around both and the two special points.
    std::mt19937 rng(7);
    std::vector<std::pair<double, double>> cs = {{0.25, 0}, {-0.75, 0}, {-0.75, 1e-9}, {0.25 - 1e-9, 0}, {0, 0}, {-1, 0}};
    for (int k = 0; k <= 9; k++)
        for (int a = 0; a < 24; a++) {
            const double m = k == 9 ? 1.0 : 1 - std::pow(10.0, -double(k) - 0.3 * (a % 3)), ang = a * 0.2617993877991494 + 0.01 * k;
            const double lx = m * std::cos(ang), ly = m * std::sin(ang);
            cs.push_back({lx / 2 - (lx * lx - ly * ly) / 4, ly / 2 - lx * ly / 2});  // cardioid
            cs.push_back({lx / 4 - 1, ly / 4});                                    // period-2 disc
        }
    while (cs.size() < 1500) {
        const double x = -2 + 2.6 * double(rng() % 100000) / 100000.0, y = -1.2 + 2.4 * double(rng() % 100000) / 100000.0;
        cs.push_back({x, y});
    }
    const int n = int(cs.size());
    std::vector<double> in(size_t{2} * Type4::LANES), out(size_t{3} * Type4::LANES);
    for (int i = 0; i < n; i++) in[size_t(i)] = cs[size_t(i)].first, in[size_t(Type4::LANES) + size_t(i)] = cs[size_t(i)].second;
    auto sind = [](double x) { return std::sin(std::fmod(x, 360.0) * (3.14159265358979323846 / 180.0)); };
    // with_trap: a trap before each step; tail: "" (k only), "z" (k, zx, zy out), "read" (a later test of zx),
    // "sum" (k + 1000·zx out).
    for (int with_trap = 0; with_trap < 2; with_trap++)
        for (const char *tail : {"", "z", "read", "sum"}) {
            std::string code = "{ 0 0 0\n";
            for (int i = 0; i < N; i++) code += (with_trap ? trap : "") + esc + step;
            const std::string t = tail;
            if (t == "z") code += "5 -2 roll pop pop }";
            else if (t == "read") code += "1 index 0 gt { 3 2 roll 1000 add 3 1 roll } if pop pop 3 1 roll pop pop }";
            else if (t == "sum") code += "pop 1000 mul add 3 1 roll pop pop }";
            else code += "pop pop 3 1 roll pop pop }";
            const int nout = t == "z" ? 3 : 1;
            const double dom[4] = {-2.5, 2.5, -2.5, 2.5};
            auto f = compile_type4(Bytes{reinterpret_cast<const u8 *>(code.data()), code.size()}, 2, nout, dom);
            CHECK(f.has_value());
            if (!f) continue;
            Type4 &ty = **f;
            for (int k = 0; k < nout; k++) ty.range[2 * k] = -1e300, ty.range[2 * k + 1] = 1e300;
            auto s = ty.make_scratch();
            const u64 before = Type4::lanes_closed(), mbefore = Type4::lanes_margin();
            ty.eval(in.data(), out.data(), n, *s);
            const u64 closed = Type4::lanes_closed() - before, margin = Type4::lanes_margin() - mbefore;
            int bad = 0;
            for (int i = 0; i < n; i++) {
                const double cx = cs[size_t(i)].first, cy = cs[size_t(i)].second;
                double zx = 0, zy = 0, k = 0;
                for (int u = 0; u < N; u++) {
                    if (with_trap && sind(zx * 1677) * sind(zy * 1677) > 0.85) zy = 1e10;
                    if (zx * zx + zy * zy < 4) {
                        const double y = zx * zy * 2 + cy;
                        zx = (zx * zx - zy * zy) + cx;
                        zy = y;
                        k += 1;
                    }
                }
                if (t == "read" && zx > 0) k += 1000;
                if (t == "sum") k = k + zx * 1000;
                bool ok = out[size_t(i)] == k;
                if (t == "z") ok = ok && out[size_t(Type4::LANES) + size_t(i)] == zx && out[size_t(2 * Type4::LANES) + size_t(i)] == zy;
                if (!ok && bad < 6) printf("    c %.17g %.17g: k %.17g out %.17g\n", cx, cy, k, out[size_t(i)]);
                bad += !ok;
            }
            CHECK(bad == 0);
            if (bad) printf("  mandel runs (trap %d, tail '%s'): %d of %d lanes differ\n", with_trap, tail, bad, n);
            const bool off = getenv("PARROCHA_NOMANDEL") || ((with_trap || t == "read") && getenv("PARROCHA_NOMANDELTRAP"));
            if (t.empty() || t == "read") CHECK(off ? closed == 0 : closed > 100);  // closed lanes (not near the boundaries)
            else CHECK(closed == 0);                            // z is read: it must not
            const bool moff = getenv("PARROCHA_NOMANDEL") || getenv("PARROCHA_NOMANDELMARGIN");
            if (t.empty() && !with_trap) CHECK(moff ? margin == 0 : margin > 100);
            else CHECK(margin == 0);  // a trap or a later test: the margin shortcut must not apply
        }
}

// The cycle certificate (box_cycle) for the components of period 3 and 4: around their centres, inside, near
// the boundary and outside, the counts are those of iterating, and lanes inside close early. The colouring of the
// count (a program reading the counter only) is looked up per value in a full batch (Type4::eval's table) and
// computed directly in batches of one lane: the same bits.
static void type4_mandel_cycles() {
    const std::string step = " { 2 copy mul 2 mul 4 index add 3 1 roll dup mul exch dup mul exch sub 4 index add exch "
                             "3 2 roll 1 add 3 1 roll } if\n";
    const std::string esc = "1 index dup mul 1 index dup mul add 4 lt";
    const int N = 3000;
    const double centres[][2] = {{-0.1225611668766536, 0.7448617666197442}, {-1.7548776662466927, 0},
                                 {-1.3107026413368328, 0}, {0.2822713907669139, 0.5300606175785253}};
    std::vector<std::pair<double, double>> cs;
    for (const auto &c0 : centres)
        for (double r : {0.0, 1e-4, 1e-3, 3e-3, 1e-2, 2e-2, 4e-2, 8e-2})
            for (int a = 0; a < 24; a++)
                cs.push_back({c0[0] + r * std::cos(a * 0.2617993877991494 + r), c0[1] + r * std::sin(a * 0.2617993877991494 + r)});
    const int n = int(cs.size());
    std::vector<double> in(size_t{2} * Type4::LANES), out(size_t{3} * Type4::LANES), one(size_t{3} * Type4::LANES);
    for (int i = 0; i < n; i++) in[size_t(i)] = cs[size_t(i)].first, in[size_t(Type4::LANES) + size_t(i)] = cs[size_t(i)].second;
    std::string body = "{ 0 0 0\n";
    for (int i = 0; i < N; i++) body += esc + step;
    const double dom[4] = {-2.5, 2.5, -2.5, 2.5};
    // Counts.
    {
        const std::string code = body + "pop pop 3 1 roll pop pop }";
        auto f = compile_type4(Bytes{reinterpret_cast<const u8 *>(code.data()), code.size()}, 2, 1, dom);
        CHECK(f.has_value());
        if (!f) return;
        Type4 &ty = **f;
        ty.range[0] = -1e300, ty.range[1] = 1e300;
        auto s = ty.make_scratch();
        const u64 before = Type4::lanes_closed(), mbefore = Type4::lanes_margin();
        ty.eval(in.data(), out.data(), n, *s);
        const u64 closed = Type4::lanes_closed() - before - (Type4::lanes_margin() - mbefore);  // not by the margin
        int bad = 0;
        for (int i = 0; i < n; i++) {
            const double cx = cs[size_t(i)].first, cy = cs[size_t(i)].second;
            double zx = 0, zy = 0, k = 0;
            for (int u = 0; u < N; u++)
                if (zx * zx + zy * zy < 4) {
                    const double y = zx * zy * 2 + cy;
                    zx = (zx * zx - zy * zy) + cx;
                    zy = y;
                    k += 1;
                }
            if (out[size_t(i)] != k && bad < 6) printf("    c %.17g %.17g: k %.17g out %.17g\n", cx, cy, k, out[size_t(i)]);
            bad += out[size_t(i)] != k;
        }
        CHECK(bad == 0);
        if (bad) printf("  mandel cycles: %d of %d lanes differ\n", bad, n);
        const bool off = getenv("PARROCHA_NOMANDEL") || getenv("PARROCHA_NOMANDELCYCLE");
        CHECK(off ? closed == 0 : closed > 30);  // the slow ones (Brent finds most cycles first)
    }
    // Colours.
    {
        const std::string code = body + "pop pop 3 1 roll pop pop dup 3000 ge { pop 0 0 0 } { sqrt 46.6 mul dup 135 add sin 1 exch "
                                        "add 2 div 2 1 roll dup 180 add sin 1 add 2 div exch 251 add sin 1 add 2 div } ifelse }";
        auto f = compile_type4(Bytes{reinterpret_cast<const u8 *>(code.data()), code.size()}, 2, 3, dom);
        CHECK(f.has_value());
        if (!f) return;
        Type4 &ty = **f;
        for (int k = 0; k < 3; k++) ty.range[2 * k] = 0, ty.range[2 * k + 1] = 1;
        auto s = ty.make_scratch();
        ty.eval(in.data(), out.data(), n, *s);
        int bad = 0;
        std::vector<double> in1(size_t{2} * Type4::LANES);
        for (int i = 0; i < n; i++) {
            in1[0] = in[size_t(i)], in1[size_t(Type4::LANES)] = in[size_t(Type4::LANES) + size_t(i)];
            ty.eval(in1.data(), one.data(), 1, *s);
            for (int k = 0; k < 3; k++) bad += std::memcmp(&one[size_t(k) * Type4::LANES], &out[size_t(k) * Type4::LANES + size_t(i)], 8) != 0;
        }
        CHECK(bad == 0);
        if (bad) printf("  mandel colours: %d values differ\n", bad);
    }
}

// mod of an overflowed square is NaN in the lane executor (inf - trunc(inf/7)*7): the comparisons after it may
// see a NaN, so the two spellings must not merge, and each keeps its own NaN behaviour.
static void type4_nan_merge_mod() {
    const std::string code = "{ dup dup mul 7 mod 3 gt { pop 5 } if dup dup mul 7 mod 3 le not { pop 5 } if }";
    const double dom[2] = {0, 1e300};
    auto f = compile_type4(Bytes{reinterpret_cast<const u8 *>(code.data()), code.size()}, 1, 1, dom);
    CHECK(f.has_value());
    if (!f) return;
    Type4 &t = **f;
    t.range[0] = 0, t.range[1] = 1e300;
    CHECK(t.programs_used() == 2);
    std::vector<double> in(size_t{Type4::LANES}), out(size_t{Type4::LANES});
    in[0] = 1e200;  // square overflows: mod gives NaN; `3 gt` false, `3 le not` true
    in[1] = 2;      // 4 mod 7 = 4: `3 gt` true, gives 5
    auto s = t.make_scratch();
    t.eval(in.data(), out.data(), 2, *s);
    CHECK(out[0] == 5);
    CHECK(out[1] == 5);
}


// The tree index's byte scanners on random page-tree-like dicts (random key order, spacing, values, the odd
// escape or string), placed at random offsets so the 128-byte masked window and the buffer's end fall anywhere:
// the masked dict scanner gives what the bytewise one gives, and the object prefilter matches a plain search.
static void tree_scanners() {
    std::mt19937 rng(1234);
    auto pick = [&](std::initializer_list<const char *> l) { return std::string(*(l.begin() + rng() % l.size())); };
    auto num = [&](int maxd) {
        std::string d;
        int n = 1 + int(rng() % unsigned(maxd));
        for (int i = 0; i < n; i++) d += char('0' + rng() % 10);
        return d;
    };
    auto sp = [&]() -> std::string { return rng() % 12 ? pick({" ", " ", " ", "\n", "\r\n", "\t", "  ", "\f", ""}) : std::string(1, '\0'); };
    auto value = [&](const std::string &key) -> std::string {
        if (key == "/Kids") {
            std::string v = "[" + sp();
            int n = int(rng() % 4);
            for (int i = 0; i < n; i++) v += num(rng() % 4 ? 7 : 19) + " " + num(rng() % 8 ? 1 : 3) + " R" + sp() + " ";
            return v + "]";
        }
        switch (rng() % 12) {
        case 0: return pick({"/Page", "/Pages", "/Pagex", "/P#61ge", "/Foo"});
        case 1: return (rng() % 5 ? "" : "-") + num(rng() % 6 ? 8 : 20);
        case 2: return num(7) + " 0 R";
        case 3: return num(7) + " " + num(2) + sp() + "R";
        case 4: return "[" + num(3) + " " + num(3) + sp() + num(4) + ".5 " + num(4) + "]";
        case 5: return "<< /Font << /F1 " + num(5) + " 0 R >> >>";
        case 6: return pick({"true", "false", "null", "(str)", "%c\n 1", "{x}", "+3", ".5", "-.25", "1.", "R"});
        case 7: return num(3) + " " + num(3);
        default: return key == "/Type" ? pick({"/Page", "/Pages"}) : num(9);
        }
    };
    int checked = 0, handled = 0;
    for (int iter = 0; iter < 40000; iter++) {
        std::string d = "<<" + sp();
        int nk = 1 + int(rng() % 6);
        for (int k = 0; k < nk; k++) {
            std::string key = pick({"/Type", "/Kids", "/Count", "/Parent", "/MediaBox", "/CropBox", "/Rotate", "/Resources",
                                    "/Contents", "/Typ", "/Kidsx", "/Cou#6et", "/UserUnit"});
            d += key + sp() + (rng() % 3 ? " " : "") + value(key) + sp();
        }
        d += rng() % 50 ? ">>" : ">";
        std::string buf(size_t(rng() % 160), ' ');
        const size_t pos = buf.size();
        buf += d;
        buf += std::string(size_t(rng() % 3 ? rng() % 200 : 0), rng() % 2 ? ' ' : 'x');
        Bytes src{reinterpret_cast<const u8 *>(buf.data()), buf.size()};
        NodeInfo a, b;
        const int ra = test_fast_peek(src, pos, &a, true), rb = test_fast_peek(src, pos, &b, false);
        bool same = ra == rb;
        if (same && ra >= 0) {
            same = a.has_kids == b.has_kids && a.typed_page == b.typed_page && a.typed_pages == b.typed_pages && a.count == b.count &&
                   a.has_attr == b.has_attr && a.kids.size() == b.kids.size();
            for (size_t i = 0; same && i < a.kids.size(); i++) same = a.kids[i].i == b.kids[i].i && a.kids[i].a == b.kids[i].a;
            handled++;
        }
        if (!same) printf("  fast_peek masked/bytewise differ (%d/%d) on: %s\n", ra, rb, d.c_str());
        CHECK(same);
        // Prefilter against a plain search over the object's bytes.
        const std::string_view o(d);
        auto has = [&](std::string_view w) { return o.find(w) != std::string_view::npos; };
        unsigned want = (has("/Type") ? 1u : 0u) | (has("/Kids") || has("#") ? 2u : 0u) |
                        (has("%") || has("(") || has("/Medi") || has("/Crop") || has("/Rota") || has("/Reso") ? 4u : 0u);
        const unsigned got = test_classify_obj(src.p + pos, d.size(), src.n - pos);
        if (got != want) printf("  classify_obj %u, want %u on: %s\n", got, want, d.c_str());
        CHECK(got == want);
        checked++;
    }
    CHECK(handled > checked / 4);  // the generator mostly makes dicts the scanner takes
    // Integers too long for 64 bits (upstream fuzz: a 25-digit /Count overflowed the old digit loop): the
    // scanner declines them (the lexer decides), in both modes, wherever the window ends.
    const std::string big = "1234567890123456789012345";
    for (const std::string &d : {"<< /Type /Pages /Count " + big + " /Kids [1 0 R] >>", "<< /Type /Page /Parent " + big + " 0 R >>",
                                  "<< /Kids [" + big + " 0 R 2 0 R] /Count 2 >>", "<< /Kids [3 " + big + " R] /Count 1 >>",
                                  "<< /Count -" + big + " /Kids [] >>", "<< /MediaBox [0 0 " + big + " 9] /Type /Page >>"}) {
        for (size_t pad : {size_t(0), size_t(200)}) {
            const std::string buf = d + std::string(pad, ' ');
            Bytes src{reinterpret_cast<const u8 *>(buf.data()), buf.size()};
            NodeInfo ni;
            CHECK(test_fast_peek(src, 0, &ni, true) == -1);
            CHECK(test_fast_peek(src, 0, &ni, false) == -1);
        }
    }
}

// JPXDecode: lossless codestreams made by tests/jpx_vectors.py, a small encoder written from T.800 for these tests
// (MQ and raw coders, EBCOT passes, forward 5/3 lifting, tag-tree packet headers), of the image
// v(x, y) = (37x + 11y + 20 * (xy mod 7)) mod 256. Arguments: width height levels [code-block style [1 PPM | 2 PPT]].
static void jpx_tests() {
    auto img = [](int x, int y) { return u8((x * 37 + y * 11 + (x * y) % 7 * 20) & 255); };
    struct Vec { int w, h; const char *hex; };
    const Vec vecs[] = {
        {8, 8,  // one decomposition level, 8 x 8
         "ff4fff510029000000000008000000080000000000000000000000080000000800000000000000000001070101ff5200"
         "0c00000001000104040001ff5c00074040484850ff90000a0000000000620001ff93df8098120c0c5a726bbca472f3ff"
         "7769ebdec9539a7fcfc04e7e0233f31221871d7e85b412972d9a04697028c59ee5a6df1eeeebe5292d7c7b013d66b1f5"
         "cf7ee9931bce71324d72590d7f8ddddf64fcbdbe67b8ffd9"},
        {13, 7,  // two levels, odd sizes (both filter parities)
         "ff4fff51002900000000000d0000000700000000000000000000000d0000000700000000000000000001070101ff5200"
         "0c00000001000204040001ff5c000a4040484850484850ff90000a00000000008d0001ff93cfb4240771f8d84749b51b"
         "81c7da113f00b8fc02000af2cd3803f4b5bf10611313977517c1ebd57f0b565249d346866fc7da371f68b4fcc54004a7"
         "c84c63f718c34ac40d77857e081da7dec8b0fa2856c9f1d97f18c5fd524a7a6a39a97cb20a7bbb0313a226cb74caaf18"
         "36801e6a824f4338631f56ef6439a8f812261c84ffd9"},
        {16, 12,  // code-block style: selective arithmetic coding bypass (raw passes, split codeword segments)
         "ff4fff5100290000000000100000000c0000000000000000000000100000000c00000000000000000001070101ff5200"
         "0c00000001000104040101ff5c00074040484850ff90000a0000000001200001ff93df81a74e9d32122836ae0c12d4ca"
         "62dc00c257a9a9b2a603981f8dd8b857efe9de8f5dccd502a4ff7f49d5eb7bfd5540ff7fa5eb27aeed5940ff7f34c84c"
         "250440ff7fcfc0d3a74c994fc0dba74e9d4fccbba74c993238bb918c1bfcaad6a31f3ab5efa2186a49d33133a5e96474"
         "0a086d6ea8e12ca540ff7f73027265e56b40ff7f15466fa06d29ff7f6e0d522e1a54ff7f1ee7c148adb90b958e12de5f"
         "4eac415704329323c1d824e0c2d537363816c1729bb0ff7f2f00f9b6784100ff7f103af32bf6d180ff7f0f9eaae1c1d6"
         "80ff7f1bbe08b29ac949036323be70d3f9358bab1435f23754cf14780212268840ff7f3020014418d300ff7f00019b66"
         "d157ff7f000e914a34a2ff7f000e9a6ae2a8ff7fffd9"},
        {16, 12,  // code-block style: bypass, context reset, termination on each pass, vertically causal
                  // contexts, predictable termination and segmentation symbols, all at once
         "ff4fff5100290000000000100000000c0000000000000000000000100000000c00000000000000000001070101ff5200"
         "0c00000001000104043f01ff5c00074040484850ff90000a0000000001440001ff93df817373329549c4e2311230b1f7"
         "d5dd41ff7f7f5b0da83fefdca09858178a086f5f47effba7f2473e5fc17fbfde8f5dccd502a4bf48757adeff2aa8bfa0"
         "5eb27aeed594bf34c84c250440bfcfc221196214512611611611619f82432b36174aa4e2719f99c33155170aa552a954"
         "8038c7737f18fa21c2ad11e09e653325010947ef46993f628bdf7fcc1446702fbf6d00dd51c2594a80bf70604e4cbcad"
         "68bf002a8cdf40da52bf00dc1aa45c34a8bf1ee7c1468f64e78f7f2974bd63216e953211db253f951dc0868c7fadb633"
         "5fbf3638002d82e53760bf2f000f9b678410bf101d7995fb68c0bf0ce7aab87075a0bf1bbe00a2954f1f7f158f9d7f88"
         "58819642867b61d7d74e792d8f9e5b3f14780212268840bf3020014418d300bf000019b66d1570bf0000e914a34a20bf"
         "0000e9a6ae2a80bfffd9"},
        {13, 7,  // the packet headers in the main header (PPM, split over two marker segments)
         "ff4fff51002900000000000d0000000700000000000000000000000d0000000700000000000000000001070101ff5200"
         "0c00000001000204040001ff5c000a4040484850484850ff60000f0000000015cfb424c7da113f00ff60001001b8fc02"
         "00c7da371f68b4fcc540ff90000a0000000000780001ff930771f8d84749b51b810af2cd3803f4b5bf10611313977517"
         "c1ebd57f0b565249d346866f04a7c84c63f718c34ac40d77857e081da7dec8b0fa2856c9f1d97f18c5fd524a7a6a39a9"
         "7cb20a7bbb0313a226cb74caaf1836801e6a824f4338631f56ef6439a8f812261c84ffd9"},
        {13, 7,  // the packet headers in the tile-part header (PPT, two marker segments)
         "ff4fff51002900000000000d0000000700000000000000000000000d0000000700000000000000000001070101ff5200"
         "0c00000001000204040001ff5c000a4040484850484850ff90000a0000000000970001ff61000d00cfb424c7da113f00"
         "b8fcff61000e010200c7da371f68b4fcc540ff930771f8d84749b51b810af2cd3803f4b5bf10611313977517c1ebd57f"
         "0b565249d346866f04a7c84c63f718c34ac40d77857e081da7dec8b0fa2856c9f1d97f18c5fd524a7a6a39a97cb20a7b"
         "bb0313a226cb74caaf1836801e6a824f4338631f56ef6439a8f812261c84ffd9"},
    };
    for (const Vec &v : vecs) {
        const std::vector<u8> cs = hex(v.hex);
        JpxInfo info;
        auto r = jpx_decode(Bytes{cs.data(), cs.size()}, 1 << 20, &info);
        CHECK(r && info.width == v.w && info.height == v.h && info.ncolor == 1 && !info.alpha && info.color == JpxColor::Gray);
        bool exact = r && r->size() == size_t(v.w * v.h);
        for (int y = 0; exact && y < v.h; y++)
            for (int x = 0; x < v.w; x++) exact = exact && (*r)[size_t(y * v.w + x)] == img(x, y);
        CHECK(exact);
        // The same codestream in a JP2 file (signature, ftyp, jp2h with ihdr and an sRGB colr, jp2c).
        std::vector<u8> jp2 = hex("0000000c6a5020200d0a870a00000014667479706a703220000000006a703220"
                                  "0000002d6a703268000000166968647200000000000000000001070000000000000f636f6c720100000000001000000000");
        jp2[jp2.size() - 4] = u8((cs.size() + 8) >> 24);
        jp2[jp2.size() - 3] = u8((cs.size() + 8) >> 16);
        jp2[jp2.size() - 2] = u8((cs.size() + 8) >> 8);
        jp2[jp2.size() - 1] = u8(cs.size() + 8);
        jp2.insert(jp2.end(), {'j', 'p', '2', 'c'});
        jp2.insert(jp2.end(), cs.begin(), cs.end());
        auto r2 = jpx_decode(Bytes{jp2.data(), jp2.size()}, 1 << 20, &info);
        // One channel against an sRGB colr: drawn as gray.
        CHECK(r && r2 && *r2 == *r && info.ncolor == 1);
        // Budget: the output does not fit.
        auto rb = jpx_decode(Bytes{cs.data(), cs.size()}, 16);
        CHECK(!rb && rb.error().kind == Err::Budget);
        // Truncated and damaged copies: an error or an image, never a crash (run under the sanitizers).
        for (size_t n = 0; n < cs.size(); n++) {
            auto t = jpx_decode(Bytes{cs.data(), n}, 1 << 20, &info);
            if (t) CHECK(t->size() == size_t(v.w * v.h));
        }
        std::mt19937 rng(7);
        for (int k = 0; k < 2000; k++) {
            std::vector<u8> d = cs;
            for (int f = 0; f < 1 + k % 4; f++) d[rng() % d.size()] ^= u8(1u << (rng() % 8));
            auto t = jpx_decode(Bytes{d.data(), d.size()}, 1 << 20, &info);
            if (t) CHECK(t->size() == size_t(info.width) * size_t(info.height) * size_t(info.ncolor + info.alpha));
        }
    }
    const u8 junk[] = {0xFF, 0x4F, 0xFF, 0x51, 0x00, 0x02, 0x00};
    CHECK(!jpx_decode(Bytes{junk, sizeof junk}, 1 << 20));
    CHECK(!jpx_decode(Bytes{}, 1 << 20));
}

int main() {
    pscalc_depth();
    type4_mod_chain();
    type4_mod_chain_mixed();
    type4_nan_merge();
    type4_nan_merge_mod();
    type4_orbit_runs();
    type4_mandel_runs();
    type4_mandel_cycles();
    token_pipe();
    numbers();
    lexer_numbers();
    lexer();
    inflate_tests();
    png_stream();
    tree_scanners();
    jpx_tests();
    printf("%s (%d failures)\n", failures ? "FAILED" : "OK", failures);
    return failures;
}
