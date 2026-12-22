// Unit tests (no framework). Exit code = number of failures.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "../src/filter/inflate.hpp"
#include "../src/syntax/lexer.hpp"
#include "../src/content/tokpipe.hpp"
#include "../src/func/type4.hpp"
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
                            "-.5 7 [8 ] 9 l ", "1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 c\n", "3.0 -0 +4 TL\n"};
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
            TokenPipe tp(b, av, th, chunk);
            for (Token t; (t = tp.next()).t != Tok::End;) {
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

int main() {
    type4_mod_chain();
    type4_mod_chain_mixed();
    type4_nan_merge();
    type4_nan_merge_mod();
    type4_orbit_runs();
    token_pipe();
    numbers();
    lexer_numbers();
    lexer();
    inflate_tests();
    printf("%s (%d failures)\n", failures ? "FAILED" : "OK", failures);
    return failures;
}
