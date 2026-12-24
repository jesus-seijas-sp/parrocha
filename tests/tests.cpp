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
#include "../src/filter/jbig2.hpp"
#include "../src/doc/crypt.hpp"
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
                            "7 1 2 m (s) h /N 3 l\n", "1 2 3 l 4 m 0 0 m\n",
                            "BT /F1 12 Tf 1 0 0 1 5.5 6 Tm (abc) Tj ET\n", "BT /F2 9 Tf 3 -4 Td [(a) -5 <4142> 7.5] TJ ET\n",
                            "BT /F1 12 Tf (x) Tj ET\n", "BT\n/F3 7\nTf 1 2 Td <41>Tj ET "};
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
        // The tokens of an OpNums token, as the sequential lexer gives them.
        auto add = [&](const TokenPipe &tp, Token t) {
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
        };
        {
            const bool fuse = round % 3 != 0;
            TokenPipe tp(b, av, th, chunk, 0, fuse);
            int blocks = 0;
            for (Token t; (t = tp.next()).t != Tok::End;) {
                if (t.t == Tok::TextBlock) {
                    // A header: its tokens follow, BT first and ET last. Taken through ahead() and skip() every
                    // other time, else left to come one by one.
                    CHECK(fuse);
                    const size_t n = size_t(t.i);
                    CHECK(n >= 7 && tp.ahead(0).text.sv() == "BT" && tp.ahead(n - 1).text.sv() == "ET");
                    if (blocks++ % 2) {
                        for (size_t k = 0; k < n; k++) add(tp, tp.ahead(k));
                        tp.skip(n);
                    }
                    continue;
                }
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
                add(tp, t);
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

// ---------------------------------------------------------------------------------------------- JBIG2

// The MQ encoder of T.88 Annex E (E.2), used to build arithmetic coded test streams.
struct MqEnc {
    struct Q { u16 qe; u8 nmps, nlps, sw; };
    static const Q *table() {
        static const Q t[47] = {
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
        return t;
    }
    std::vector<u8> out{0};  // out[0] stands for the byte before the first (BPST - 1)
    u32 a = 0x8000, c = 0;
    int ct = 12;
    std::vector<u8> idx, mps;
    explicit MqEnc(size_t nctx) : idx(nctx, 0), mps(nctx, 0) {}
    void byteout() {
        u8 &b = out.back();
        if (b == 0xFF) {
            out.push_back(u8(c >> 20));
            c &= 0xFFFFF;
            ct = 7;
        } else if (c < 0x8000000) {
            out.push_back(u8(c >> 19));
            c &= 0x7FFFF;
            ct = 8;
        } else {
            b++;
            if (b == 0xFF) {
                c &= 0x7FFFFFF;
                out.push_back(u8(c >> 20));
                c &= 0xFFFFF;
                ct = 7;
            } else {
                out.push_back(u8(c >> 19));
                c &= 0x7FFFF;
                ct = 8;
            }
        }
    }
    void renorm() {
        do {
            a <<= 1;
            c <<= 1;
            if (--ct == 0) byteout();
        } while (!(a & 0x8000));
    }
    void encode(size_t cx, int d) {
        const Q &q = table()[idx[cx]];
        if (d == mps[cx]) {
            a -= q.qe;
            if (!(a & 0x8000)) {
                if (a < q.qe) a = q.qe;
                else c += q.qe;
                idx[cx] = q.nmps;
                renorm();
            } else {
                c += q.qe;
            }
        } else {
            a -= q.qe;
            if (a < q.qe) c += q.qe;
            else a = q.qe;
            if (q.sw) mps[cx] = u8(1 - mps[cx]);
            idx[cx] = q.nlps;
            renorm();
        }
    }
    std::vector<u8> finish() {
        const u32 t = c + a;
        c |= 0xFFFF;
        if (c >= t) c -= 0x8000;
        c <<= ct;
        byteout();
        c <<= ct;
        byteout();
        if (out.back() != 0xFF) out.push_back(0xFF);
        out.push_back(0xAC);
        return std::vector<u8>(out.begin() + 1, out.end());
    }
};

static void put32(std::vector<u8> &v, u32 x) {
    for (int s = 24; s >= 0; s -= 8) v.push_back(u8(x >> s));
}

// A segment header (T.88 7.2) with no referred-to segments and a one-byte page association, then the data.
static void segment(std::vector<u8> &v, u32 num, u8 type, u32 page, const std::vector<u8> &data) {
    put32(v, num);
    v.push_back(type);
    v.push_back(0);
    v.push_back(u8(page));
    put32(v, u32(data.size()));
    v.insert(v.end(), data.begin(), data.end());
}

static std::vector<u8> page_info(u32 w, u32 h, u8 flags = 0) {
    std::vector<u8> d;
    put32(d, w);
    put32(d, h);
    put32(d, 0);
    put32(d, 0);
    d.push_back(flags);
    d.push_back(0);
    d.push_back(0);
    return d;
}

static std::vector<u8> region_info(u32 w, u32 h, u32 x, u32 y, u8 op) {
    std::vector<u8> d;
    put32(d, w);
    put32(d, h);
    put32(d, x);
    put32(d, y);
    d.push_back(op);
    return d;
}

static int jbig2_px(const std::vector<u8> &out, int w, int x, int y) {  // 1 = black (PDF sample 0)
    return ((out[size_t(y) * size_t((w + 7) / 8) + size_t(x >> 3)] >> (7 - (x & 7))) & 1) ^ 1;
}

static void jbig2_tests() {
    // The MQ coder test sequence of T.88 H.2: 256 decisions in one context.
    {
        const std::vector<u8> bits = hex("00020051000000c00352872aaaaaaaaa82c02000fcd79ef6bf7fed904f46a3bf");
        const std::vector<u8> want = hex("84c73bfce1a1430402200000410dbb86f4317fff88ff37471adb6adfffac");
        MqEnc e(1);
        for (int i = 0; i < 256; i++) e.encode(0, (bits[size_t(i >> 3)] >> (7 - (i & 7))) & 1);
        CHECK(e.finish() == want);
    }
    // The test data stream of T.88 H.1 (a JBIG2 file, sequential organisation, three pages). Pages 1 (Huffman
    // and MMR: symbol dictionary, text region, pattern dictionary, halftone and generic regions) and 2 (the same
    // with arithmetic coding) give the same 64 x 56 page; page 3 (refinement and aggregate symbol coding) is 37 x 8.
    const std::vector<u8> h1 = hex(
        "974a42320d0a1a0a0100000003000000000001000000001800010000000100000001e9cbf40026af04bff0782fe000400000000130000100"
        "00001300000040000000380000000000000000010000000000020001010000001c00010000000200000002e5cdf80079e0841081f0821086"
        "1079f000800000000307420002010000003100000025000000080000000400000001000c0900100000000501100000000000000000000000"
        "000000000c4007087041d0000000042700010000002c000000360000002c000000040000000b000126a071cea7ffffffffffffffffffffff"
        "fffffffffffffffff8f0000000051001010000002d0104040000000f20d184611845f2f97c8f11c39e45f2f97d42850aaa84622feeec4462"
        "22352a0a83b9dcee77800000000617200501000000570000002000000024000000100000000f000100000008000000090000000000000000"
        "04000000aaaaaaaa8008008036d5556b5ad40040042ee952d2d2d28aa54a00200223e09524b4928a4a925492d24a292a4940040040000000"
        "0731000100000000000000083000020000001300000040000000380000000000000000010000000000090001020000001b080002ff000000"
        "02000000024fe78c200e1dc7cf0111c4b26fffac0000000a07400009020000001f00000025000000080000000400000001000c0800000005"
        "8d6e5a124085ffac0000000b27000200000023000000360000002c000000040000000b000803fffdff02fefefe04eeed87fbcb2bffac0000"
        "000c1001020000001c0604040000000f90716b6d99a7aa497df2e5481fdc68bc6e40bbffac0000000d17200c020000003e00000020000000"
        "24000000100000000f0002000000080000000900000000000000000400000087cb821e66a414eb3c4a15faccd6f3b16f4cedbfa7bfffac00"
        "00000e310002000000000000000f30000300000013000000250000000800000000000000000100000000001000010000000016080002ff00"
        "000001000000014fe78d681b142f3fffac000000110021100300000020080202ffffffffff00000003000000024fe9d7d590c3b526a7fb6d"
        "14983fffac00000012072011030000002500000025000000080000000000000000008c1200000004a95c8bf4c37d966a28e5768fffac0000"
        "0013310003000000000000001433000000000000");
    const Bytes hb{h1.data(), h1.size()};
    int w1 = 0, hh1 = 0, w2 = 0, hh2 = 0, w3 = 0, hh3 = 0;
    auto p1 = jbig2_decode(hb, {}, 1 << 20, &w1, &hh1, 1, true);
    auto p2 = jbig2_decode(hb, {}, 1 << 20, &w2, &hh2, 2, true);
    auto p3 = jbig2_decode(hb, {}, 1 << 20, &w3, &hh3, 3, true);
    CHECK(p1 && p2 && p3 && w1 == 64 && hh1 == 56 && w2 == 64 && hh2 == 56 && w3 == 37 && hh3 == 8);
    CHECK(p1 && p2 && *p1 == *p2);
    if (p1 && p3) {
        int black1 = 0, black3 = 0;
        for (int y = 0; y < 56; y++)
            for (int x = 0; x < 64; x++) black1 += jbig2_px(*p1, 64, x, y);
        for (int y = 0; y < 8; y++)
            for (int x = 0; x < 37; x++) black3 += jbig2_px(*p3, 37, x, y);
        // The text "Cabac" line of page 3 equals the text region drawn on page 1 at (4, 1).
        bool same = true;
        for (int y = 0; y < 8; y++)
            for (int x = 0; x < 37; x++) same = same && jbig2_px(*p3, 37, x, y) == jbig2_px(*p1, 64, x + 4, y + 1);
        CHECK(same && black3 > 50 && black1 > black3);
        CHECK(jbig2_px(*p1, 64, 4, 11) == 1 && jbig2_px(*p1, 64, 0, 0) == 0);  // the frame of the generic region
    }
    // A PDF stream may not start with the file header.
    CHECK(!jbig2_decode(hb, {}, 1 << 20));

    // A generic region with arithmetic coding (template 0, nominal AT pixels, TPGDON), drawn with XOR onto a page
    // whose default pixel is black.
    auto pic = [](int x, int y) { return int(((x * 7 + y * 3) % 11 < 4) || (x - 20) * (x - 20) + (y - 12) * (y - 12) < 60); };
    const int gw = 45, gh = 27;
    {
        MqEnc e(1 << 16);
        auto get = [&](int x, int y) { return x < 0 || y < 0 || x >= gw ? 0 : pic(x, y); };
        int ltp = 0;
        for (int y = 0; y < gh; y++) {
            bool same = true;
            for (int x = 0; x < gw; x++) same = same && get(x, y) == (y ? get(x, y - 1) : 0);
            e.encode(0x9B25, int(same) ^ ltp);
            ltp = int(same);
            if (same) continue;
            for (int x = 0; x < gw; x++) {
                u32 cx = 0;
                for (int k = -2; k <= 2; k++) cx = cx << 1 | u32(get(x + k, y - 2));
                for (int k = -3; k <= 3; k++) cx = cx << 1 | u32(get(x + k, y - 1));
                for (int k = -4; k <= -1; k++) cx = cx << 1 | u32(get(x + k, y));
                e.encode(cx, get(x, y));
            }
        }
        std::vector<u8> gd = region_info(gw, gh, 3, 2, 2);
        gd.push_back(0x08);  // arithmetic, template 0, TPGDON
        for (int v : {3, -1, -3, -1, 2, -2, -2, -2}) gd.push_back(u8(v));
        const std::vector<u8> code = e.finish();
        gd.insert(gd.end(), code.begin(), code.end());
        std::vector<u8> s;
        segment(s, 0, 48, 1, page_info(50, 30, 0x04));
        segment(s, 1, 38, 1, gd);
        int w = 0, h = 0;
        auto r = jbig2_decode(Bytes{s.data(), s.size()}, {}, 1 << 16, &w, &h);
        bool ok = r && w == 50 && h == 30;
        for (int y = 0; ok && y < 30; y++)
            for (int x = 0; x < 50; x++) {
                const bool in = x >= 3 && y >= 2 && x < 3 + gw && y < 2 + gh;
                ok = ok && jbig2_px(*r, 50, x, y) == (in ? 1 - pic(x - 3, y - 2) : 1);
            }
        CHECK(ok);
        // A truncated or bit-flipped stream decodes to something, or to an error, never past its bounds.
        for (size_t n = 0; n < s.size(); n++) (void)jbig2_decode(Bytes{s.data(), n}, {}, 1 << 16);
        std::mt19937 rng(7);
        for (int i = 0; i < 400; i++) {
            std::vector<u8> m = s;
            for (int k = 0; k < 3; k++) m[rng() % m.size()] ^= u8(1 << (rng() % 8));
            (void)jbig2_decode(Bytes{m.data(), m.size()}, {}, 1 << 16);
        }
        // An immediate generic region of unknown length (7.2.7) whose data is cut short of its row count field.
        for (size_t extra = 0; extra < 8; extra++) {
            std::vector<u8> u;
            segment(u, 0, 48, 1, page_info(50, 30));
            const size_t head = u.size();
            segment(u, 1, 38, 1, std::vector<u8>(gd.begin(), gd.begin() + 26 + extra));
            for (size_t k = head + 7; k < head + 11; k++) u[k] = 0xFF;  // data length 0xffffffff
            (void)jbig2_decode(Bytes{u.data(), u.size()}, {}, 1 << 16);
        }
        // The page needs 50 x 30 bits: over the budget, an error.
        CHECK(!jbig2_decode(Bytes{s.data(), s.size()}, {}, 100));
    }
    // A generic region with MMR coding, 8 x 2: pixels 2-5 of both rows black.
    // Row 1: horizontal mode (001, white 2 = 0111, black 4 = 011), V0 (1); row 2: V0 V0 V0. Then an EOFB.
    {
        std::vector<u8> gd = region_info(8, 2, 0, 0, 4);
        gd.push_back(0x01);
        for (u8 b : hex("2efc00100100")) gd.push_back(b);
        std::vector<u8> s;
        segment(s, 0, 48, 1, page_info(8, 2));
        segment(s, 1, 38, 1, gd);
        auto r = jbig2_decode(Bytes{s.data(), s.size()}, {}, 1 << 10);
        CHECK(r && r->size() == 2 && (*r)[0] == 0xC3 && (*r)[1] == 0xC3);
    }
    // Truncations and bit flips of the H.1 stream (all three pages).
    {
        for (size_t n = 0; n < h1.size(); n += 3)
            for (u32 pg = 1; pg <= 3; pg++) (void)jbig2_decode(Bytes{h1.data(), n}, {}, 1 << 20, nullptr, nullptr, pg, true);
        std::mt19937 rng(11);
        for (int i = 0; i < 1500; i++) {
            std::vector<u8> m = h1;
            const int flips = 1 + int(rng() % 4);
            for (int k = 0; k < flips; k++) m[rng() % m.size()] ^= u8(1 << (rng() % 8));
            (void)jbig2_decode(Bytes{m.data(), m.size()}, {}, 1 << 20, nullptr, nullptr, 1 + u32(i % 3), true);
        }
        CHECK(true);
    }
}

// SHA-2 (FIPS 180-4 examples) and AES (FIPS-197 appendix C), as the AES-256 security handler uses them.
static void crypt_tests() {
    auto eq = [](const std::vector<u8> &a, const char *h) { return a == hex(h); };
    const std::string m1 = "abc", m2 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq", m3(200, 'a');
    auto P = [](const std::string &m) { return reinterpret_cast<const u8 *>(m.data()); };
    CHECK(eq(sha256(P(m1), m1.size()), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
    CHECK(eq(sha256(P(m2), m2.size()), "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"));
    CHECK(eq(sha256(P(m3), m3.size()), "c2a908d98f5df987ade41b5fce213067efbcc21ef2240212a41e54b5e7c28ae5"));
    CHECK(eq(sha512(P(m1), m1.size(), 384), "cb00753f45a35e8bb5a03d699ac65007272c32ab0eded1631a8b605a43ff5bed8086072ba1e7cc2358baeca134c825a7"));
    CHECK(eq(sha512(P(m2), m2.size(), 384), "3391fdddfc8dc7393707a65b1b4709397cf8b1d162af05abfe8f450de5f36bc6b0455a8520bc4e6f5fe95b1fe3c8452b"));
    CHECK(eq(sha512(P(m1), m1.size(), 512), "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"));
    CHECK(eq(sha512(P(m3), m3.size(), 512), "4b11459c33f52a22ee8236782714c150a3b2c60994e9acee17fe68947a3e6789f31e7668394592da7bef827cddca88c4e6f86e4df7ed1ae6cba71f3e98faee9f"));
    const std::vector<u8> pt = hex("00112233445566778899aabbccddeeff"), k32 = hex("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f");
    const u8 iv0[16] = {};
    CHECK(eq(aes_cbc_encrypt_nopad(k32.data(), 4, iv0, pt.data(), 16), "69c4e0d86a7b0430d8cdb78070b4c55a"));
    CHECK(eq(aes_cbc_encrypt_nopad(k32.data(), 8, iv0, pt.data(), 16), "8ea2b7ca516745bfeafc49904b496089"));
    // Decryption: an IV of zeros, the ciphertext, and a full block of padding (16 x 0x10) encrypted after it.
    std::vector<u8> plain = pt;
    plain.insert(plain.end(), 16, 0x10);
    const std::vector<u8> ct = aes_cbc_encrypt_nopad(k32.data(), 8, iv0, plain.data(), plain.size());
    std::vector<u8> in(16, 0);
    in.insert(in.end(), ct.begin(), ct.end());
    CHECK(aes256_cbc_decrypt(k32.data(), in.data(), in.size()) == pt);
    const std::vector<u8> ct128 = aes_cbc_encrypt_nopad(k32.data(), 4, iv0, plain.data(), plain.size());
    std::vector<u8> in128(16, 0);
    in128.insert(in128.end(), ct128.begin(), ct128.end());
    CHECK(aes128_cbc_decrypt(k32.data(), in128.data(), in128.size()) == pt);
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
    jbig2_tests();
    crypt_tests();
    printf("%s (%d failures)\n", failures ? "FAILED" : "OK", failures);
    return failures;
}
