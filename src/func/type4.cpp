#include "type4.hpp"
#include "a64.hpp"

#include <bit>
#include <algorithm>
#include <atomic>
#if defined(__AVX2__)
#include <immintrin.h>
#define PARROCHA_AVX2 1
#elif defined(__ARM_NEON) && !defined(PARROCHA_NO_NEON)
#include <arm_neon.h>
#define PARROCHA_NEON 1
#endif
#include <cfloat>
#include <cstddef>
#include <chrono>
#include <cmath>
#include <array>
#include <complex>
#include <limits>
#include <map>
#include <mutex>
#include <memory>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace parrocha {
namespace {

// ------------------------------------------------------------------------------------------ parsing

enum class Op : u8 {
    // leaves
    Slot, Const,
    // unary
    Abs, Neg, Ceil, Floor, Round, Trunc, Cvi, Sqrt, Sin, Cos, Ln, Log, Not, NotBool,
    // binary
    Add, Sub, Mul, Div, Idiv, Mod, Atan, Exp, Eq, Ne, Gt, Ge, Lt, Le, And, Or, Xor, AndBool, OrBool, XorBool,
    Shift,
    // ternary
    Select,
    // instruction-only (never graph nodes)
    ModK,     // a mod k, k a non-zero integer constant
    MulAddK,  // a·b + kb (fused Mul, Add-immediate on the same register)
    AddModK,  // (a + b) mod k, b or immediate kb (fused Add, ModK on the same register)
    // int32 forms (integer register file), chosen by range analysis where they are exact
    IAdd, ISub, IMul, IMulAddK, IAddModK, IModK, INeg,
    IMulAddAddModK,  // RI[d] = (RI[c] + RI[a]·RI[b] + kb) mod k: an IMulAddK whose result only feeds the next IAddModK
    ICvi,  // RI[d] = trunc(R[a])
    IToD,  // R[d] = RI[a]
    IModChain,  // a run of IMulAddAddModK with one small odd modulus, in int16 Montgomery form (see ModChain)
};

bool commutative(Op o) {
    return o == Op::Add || o == Op::Mul || o == Op::Eq || o == Op::Ne || o == Op::And || o == Op::Or ||
           o == Op::Xor || o == Op::AndBool || o == Op::OrBool || o == Op::XorBool;
}

enum class Ty : u8 { Real, Int, Bool };

struct Node {
    Op op;
    Ty ty;
    u32 a = 0, b = 0, c = 0;
    double k = 0;  // Const value / Slot index
};

struct Item {  // parsed program element (fields ordered for size: a large program has millions)
    double num = 0;
    std::string_view word;
    u32 p1 = 0, p2 = 0;  // procedure indices
    u32 end = 0;         // source offset just after the item
    enum Kind : u8 { Num, Word, If, IfElse } kind;
    bool is_int = false;
};

struct Parsed {
    std::vector<std::vector<Item>> procs;  // procs[0] is the top level
};

// unit: append to the top level (procs[0], which must exist) and return after its next if/ifelse, or at its
// closing brace (then *closed is set): the top level parsed one unit at a time, as one call would.
Result<u32> parse_proc(Bytes b, size_t &i, Parsed &out, int depth, bool unit = false, bool *closed = nullptr) {
    if (depth > 100) return fail(Err::Budget, "type 4 nesting too deep");
    u32 me = 0;
    if (!unit) {
        me = u32(out.procs.size());
        out.procs.emplace_back();
    }
    std::vector<u32> pending;  // procedures seen and not yet consumed by if/ifelse
    for (;;) {
        while (i < b.n && is_white(b.p[i])) i++;
        if (i >= b.n) return fail(Err::Syntax, "type 4: unterminated procedure");
        u8 c = b.p[i];
        if (c == '}') {
            i++;
            if (!pending.empty()) return fail(Err::Syntax, "type 4: procedure without if");
            if (closed) *closed = true;
            return me;
        }
        if (c == '{') {
            i++;
            TRY(p, parse_proc(b, i, out, depth + 1));
            pending.push_back(p);
            continue;
        }
        if (c == '%') {
            while (i < b.n && b.p[i] != '\n' && b.p[i] != '\r') i++;
            continue;
        }
        size_t s = i;
        while (i < b.n && !is_white(b.p[i]) && b.p[i] != '{' && b.p[i] != '}' && b.p[i] != '%') i++;
        std::string_view w(reinterpret_cast<const char *>(b.p + s), i - s);
        if (w.empty()) return fail(Err::Syntax, "type 4: bad token");
        Item it{};
        it.end = u32(i);
        if (w == "if") {
            if (pending.size() != 1) return fail(Err::Syntax, "type 4: if needs one procedure");
            it.kind = Item::If;
            it.p1 = pending[0];
            pending.clear();
        } else if (w == "ifelse") {
            if (pending.size() != 2) return fail(Err::Syntax, "type 4: ifelse needs two procedures");
            it.kind = Item::IfElse;
            it.p1 = pending[0];
            it.p2 = pending[1];
            pending.clear();
        } else {
            if (!pending.empty()) return fail(Err::Syntax, "type 4: stray procedure");
            const u8 c0 = u8(w[0]);
            if (!std::isdigit(c0) && c0 != '-' && c0 != '+' && c0 != '.') {  // not a number: strtod would refuse
                it.kind = Item::Word;
                it.word = w;
                out.procs[me].push_back(it);
                continue;
            }
            // Plain [-+]digits[.digits] with at most 15 digits: an exact integer over an exact power of ten, one
            // correctly rounded division, so the same double as strtod.
            {
                static const double p10[] = {1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15};
                size_t k = 0;
                const bool neg = w[0] == '-';
                if (w[0] == '-' || w[0] == '+') k++;
                u64 mant = 0;
                int nd = 0, scale = 0;
                bool dot = false, ok = true;
                for (; k < w.size(); k++) {
                    const char ch = w[k];
                    if (ch >= '0' && ch <= '9') {
                        mant = mant * 10 + u64(ch - '0');
                        nd++;
                        if (dot) scale++;
                    } else if (ch == '.' && !dot) {
                        dot = true;
                    } else {
                        ok = false;
                        break;
                    }
                }
                if (ok && nd > 0 && nd <= 15) {
                    const double v = double(mant) / p10[scale];
                    it.kind = Item::Num;
                    it.num = neg ? -v : v;
                    it.is_int = !dot;
                    out.procs[me].push_back(it);
                    continue;
                }
            }
            char *e = nullptr;
            std::string tmp(w);
            double v = strtod(tmp.c_str(), &e);
            if (e && *e == 0 && (std::isdigit(u8(w[0])) || w[0] == '-' || w[0] == '+' || w[0] == '.')) {
                it.kind = Item::Num;
                it.num = v;
                it.is_int = tmp.find_first_of(".eE") == std::string::npos;
            } else {
                it.kind = Item::Word;
                it.word = w;
            }
        }
        // Items are appended after nested parses, so re-index (the vector may have grown).
        out.procs[me].push_back(it);
        if (unit && (it.kind == Item::If || it.kind == Item::IfElse)) return me;
    }
}

// ------------------------------------------------------------------------------------------ symbolic compile

struct NodeKey {
    Op op;
    u32 a, b, c;
    u64 kbits;
    bool operator==(const NodeKey &o) const {
        return op == o.op && a == o.a && b == o.b && c == o.c && kbits == o.kbits;
    }
};
struct NodeKeyHash {
    size_t operator()(const NodeKey &k) const {
        u64 h = u64(k.op) * 0x9E3779B97F4A7C15ull;
        h ^= (u64(k.a) + 0x632BE59BD9B4E019ull + (h << 6) + (h >> 2));
        h ^= (u64(k.b) + 0x8CB92BA72F3D8DD7ull + (h << 6) + (h >> 2));
        h ^= (u64(k.c) + 0xA24BAED4963EE407ull + (h << 6) + (h >> 2));
        h ^= (k.kbits + (h << 6) + (h >> 2));
        return size_t(h);
    }
};

struct Graph {
    std::vector<Node> nodes;
    std::vector<u64> deps;  // stack slots (bit i = slot i, slots ≥ 63 share bit 63) each node depends on
    // Hash-consing table: open addressing, linear probing, at most half full. An entry is the node id in the low
    // 32 bits and the key's hash in the high 32 (~0 = empty): a probe reads a node only when the hashes agree,
    // so inserting a new node into a table far larger than the caches touches no node at all.
    std::vector<u64> memo;
    size_t memo_n = 0;

    u32 add(Op op, Ty ty, u32 a = 0, u32 b = 0, u32 c = 0, double k = 0) {
        if (commutative(op) && a > b) std::swap(a, b);
        u64 kb;
        std::memcpy(&kb, &k, 8);
        NodeKey key{op, a, b, c, kb};
        if (2 * (memo_n + 1) > memo.size()) {
            std::vector<u64> old(std::max<size_t>(1024, memo.size() * 2), ~u64(0));
            old.swap(memo);
            for (u64 e : old)
                if (e != ~u64(0)) {
                    size_t h = size_t(e >> 32) & (memo.size() - 1);
                    while (memo[h] != ~u64(0)) h = (h + 1) & (memo.size() - 1);
                    memo[h] = e;
                }
        }
        const u32 hk = hash_of(key);
        const u64 tag = u64(hk) << 32;
        size_t h = size_t(hk) & (memo.size() - 1);
        for (; memo[h] != ~u64(0); h = (h + 1) & (memo.size() - 1)) {
            if ((memo[h] & 0xFFFFFFFF00000000ull) != tag) continue;
            const u32 id = u32(memo[h]);
            const Node &q = nodes[id];
            u64 qb;
            std::memcpy(&qb, &q.k, 8);
            if (q.op == op && q.a == a && q.b == b && q.c == c && qb == kb) return id;
        }
        u32 id = u32(nodes.size());
        nodes.push_back({op, ty, a, b, c, k});
        u64 dp = 0;
        if (op == Op::Slot) dp = u64(1) << std::min(63, int(k));
        else if (op != Op::Const) {
            int ar = op == Op::Select ? 3 : (op >= Op::Add ? 2 : 1);
            dp = deps[a];
            if (ar >= 2) dp |= deps[b];
            if (ar >= 3) dp |= deps[c];
        }
        deps.push_back(dp);
        memo[h] = tag | id;
        memo_n++;
        return id;
    }
    // 32 bits of hash; the table index is its low bits (the table never exceeds 2^32 entries: ids are u32).
    static u32 hash_of(const NodeKey &key) {
        u64 x = NodeKeyHash{}(key);
        x ^= x >> 31;
        x *= 0xBF58476D1CE4E5B9ull;
        x ^= x >> 29;
        return u32(x);
    }
    u32 cnst(double v, Ty ty) { return add(Op::Const, ty, 0, 0, 0, v); }
    u32 slot(int i) { return add(Op::Slot, Ty::Real, 0, 0, 0, double(i)); }
    bool is_const(u32 n) const { return nodes[n].op == Op::Const; }
};

double eval1(Op op, double x, double y, double z);

struct Compiler {
    Graph &g;
    const Parsed &P;
    u64 budget = 1ull << 26;
    // The function uses no operator that can tell +0 from −0 by a result other than a zero (div, idiv, atan, exp):
    // then two values that differ only in the sign of a zero stay that way through every operation, compare equal,
    // and give the same colour, so −(a − b) may stand for b − a (they differ only when a = b: −0 against +0).
    bool zero_sign_free = false;

    Result<bool> fail_underflow() { return fail(Err::Syntax, "type 4: stack underflow"); }

    u32 unary(Op op, Ty ty, u32 a) {
        if (g.is_const(a)) return g.cnst(eval1(op, g.nodes[a].k, 0, 0), ty);
        static const bool no_canon = getenv("PARROCHA_NOCANON") != nullptr;
        if (!no_canon && zero_sign_free && op == Op::Neg && g.nodes[a].op == Op::Sub)
            return binary(Op::Sub, g.nodes[a].ty, g.nodes[a].b, g.nodes[a].a);
        return g.add(op, ty, a);
    }
    u32 binary(Op op, Ty ty, u32 a, u32 b) {
        if (g.is_const(a) && g.is_const(b)) return g.cnst(eval1(op, g.nodes[a].k, g.nodes[b].k, 0), ty);
        static const bool no_canon = getenv("PARROCHA_NOCANON") != nullptr;
        if (!no_canon) {
            // Bitwise-exact identities in IEEE arithmetic, so that equivalent spellings of one computation (`2 mul`
            // and `dup add`, `1 add` and `-1 sub`, `x 16 mul` and `16 x mul`) become the same node: units that only
            // differ in them then share a program, and the program sequence keeps its period (Brent, fused runs).
            // x − c = x + (−c) by definition; x + x = 2·x (one rounding of the same exact value); + and · commute.
            if (op == Op::Sub && g.is_const(b)) { op = Op::Add; b = g.cnst(-g.nodes[b].k, g.nodes[b].ty); }
            // x + (−y) = x − y and x − (−y) = x + y, by definition
            if (op == Op::Add && g.nodes[a].op == Op::Neg && !g.is_const(b)) std::swap(a, b);
            if ((op == Op::Add || op == Op::Sub) && g.nodes[b].op == Op::Neg && g.nodes[b].ty == ty) {
                op = op == Op::Add ? Op::Sub : Op::Add;
                b = g.nodes[b].a;
                if (op == Op::Sub && g.is_const(b)) { op = Op::Add; b = g.cnst(-g.nodes[b].k, g.nodes[b].ty); }
            }
            if (op == Op::Add && a == b) { op = Op::Mul; b = g.cnst(2, g.nodes[a].ty == Ty::Int ? Ty::Int : Ty::Real); }
            switch (op) {
            case Op::Add: case Op::Mul: case Op::Eq: case Op::Ne: case Op::And: case Op::Or: case Op::Xor:
            case Op::AndBool: case Op::OrBool: case Op::XorBool:
                // constants second (the immediate forms expect them there), otherwise by node id
                if (g.is_const(a) && !g.is_const(b)) std::swap(a, b);
                else if (!g.is_const(a) && !g.is_const(b) && a > b) std::swap(a, b);
                break;
            default: break;
            }
        }
        return g.add(op, ty, a, b);
    }
    // Comparisons are canonicalised: gt → lt with swapped operands, ge → le.
    u32 compare(std::string_view w, u32 a, u32 b) {
        if (w == "gt") return binary(Op::Lt, Ty::Bool, b, a);
        if (w == "ge") return binary(Op::Le, Ty::Bool, b, a);
        if (w == "lt") return binary(Op::Lt, Ty::Bool, a, b);
        if (w == "le") return binary(Op::Le, Ty::Bool, a, b);
        if (w == "eq") return binary(Op::Eq, Ty::Bool, a, b);
        return binary(Op::Ne, Ty::Bool, a, b);
    }

    Result<bool> run(u32 proc, std::vector<u32> &st, size_t from = 0, size_t to = SIZE_MAX) {
        const auto &items = P.procs[proc];
        to = std::min(to, items.size());
        for (size_t ii = from; ii < to; ii++) {
            const Item &it = items[ii];
            if (budget-- == 0) return fail(Err::Budget, "type 4: program too large");
            if (st.size() > 1000) return fail(Err::Budget, "type 4: stack too deep");
            if (it.kind == Item::Num) {
                st.push_back(g.cnst(it.num, it.is_int ? Ty::Int : Ty::Real));
                continue;
            }
            if (it.kind == Item::If || it.kind == Item::IfElse) {
                if (st.empty()) return fail_underflow();
                u32 cond = st.back();
                st.pop_back();
                std::vector<u32> t = st, e = st;
                TRYV(run(it.p1, t));
                if (it.kind == Item::IfElse) TRYV(run(it.p2, e));
                if (t.size() != e.size()) return fail(Err::Unsupported, "type 4: branches change depth differently");
                if (g.is_const(cond)) {
                    st = g.nodes[cond].k != 0 ? t : e;
                    continue;
                }
                for (size_t k = 0; k < t.size(); k++) {
                    if (t[k] == e[k]) continue;
                    Ty ty = g.nodes[t[k]].ty == g.nodes[e[k]].ty ? g.nodes[t[k]].ty : Ty::Real;
                    t[k] = g.add(Op::Select, ty, cond, t[k], e[k]);
                }
                st = std::move(t);
                continue;
            }
            TRYV(word(it.word, st));
        }
        return true;
    }

    Result<bool> word(std::string_view w, std::vector<u32> &st) {
        auto need = [&](size_t n) { return st.size() >= n; };
        auto pop = [&]() { u32 v = st.back(); st.pop_back(); return v; };
        auto ty = [&](u32 n) { return g.nodes[n].ty; };
        auto const_int = [&](u32 n, i64 *out) {
            if (!g.is_const(n)) return false;
            double v = g.nodes[n].k;
            if (!(v == std::floor(v)) || std::fabs(v) > 1e6) return false;
            *out = i64(v);
            return true;
        };
        // stack operators
        if (w == "pop") { if (!need(1)) return fail_underflow(); st.pop_back(); return true; }
        if (w == "dup") { if (!need(1)) return fail_underflow(); st.push_back(st.back()); return true; }
        if (w == "exch") { if (!need(2)) return fail_underflow(); std::swap(st[st.size() - 1], st[st.size() - 2]); return true; }
        if (w == "copy") {
            if (!need(1)) return fail_underflow();
            i64 n;
            if (!const_int(pop(), &n) || n < 0) return fail(Err::Unsupported, "type 4: copy count not constant");
            if (!need(size_t(n))) return fail_underflow();
            size_t s = st.size() - size_t(n);
            for (i64 i = 0; i < n; i++) st.push_back(st[s + size_t(i)]);
            return true;
        }
        if (w == "index") {
            if (!need(1)) return fail_underflow();
            i64 n;
            if (!const_int(pop(), &n) || n < 0) return fail(Err::Unsupported, "type 4: index not constant");
            if (!need(size_t(n) + 1)) return fail_underflow();
            st.push_back(st[st.size() - 1 - size_t(n)]);
            return true;
        }
        if (w == "roll") {
            if (!need(2)) return fail_underflow();
            i64 j, n;
            if (!const_int(pop(), &j) || !const_int(pop(), &n) || n < 0)
                return fail(Err::Unsupported, "type 4: roll arguments not constant");
            if (!need(size_t(n))) return fail_underflow();
            if (n == 0) return true;
            j %= n;
            if (j < 0) j += n;
            std::rotate(st.end() - n, st.end() - j, st.end());
            return true;
        }
        if (w == "true" || w == "false") { st.push_back(g.cnst(w == "true" ? 1 : 0, Ty::Bool)); return true; }
        // unary
        struct U { const char *n; Op op; int ty; };  // ty: 0 real, 1 int, 2 same as input, 3 bool
        static const U un[] = {{"abs", Op::Abs, 2},   {"neg", Op::Neg, 2},     {"ceiling", Op::Ceil, 2},
                               {"floor", Op::Floor, 2}, {"round", Op::Round, 2}, {"truncate", Op::Trunc, 2},
                               {"cvi", Op::Cvi, 1},   {"cvr", Op::Abs, 0},     {"sqrt", Op::Sqrt, 0},
                               {"sin", Op::Sin, 0},   {"cos", Op::Cos, 0},     {"ln", Op::Ln, 0},
                               {"log", Op::Log, 0},   {"not", Op::Not, 2}};
        for (const U &u : un) {
            if (w != u.n) continue;
            if (!need(1)) return fail_underflow();
            u32 a = pop();
            if (w == "cvr") { st.push_back(a); return true; }  // values are reals already
            Ty t = u.ty == 0 ? Ty::Real : u.ty == 1 ? Ty::Int : ty(a);
            Op op = u.op;
            if (op == Op::Not && ty(a) == Ty::Bool) op = Op::NotBool;
            st.push_back(unary(op, t, a));
            return true;
        }
        if (w == "eq" || w == "ne" || w == "gt" || w == "ge" || w == "lt" || w == "le") {
            if (!need(2)) return fail_underflow();
            u32 b = pop(), a = pop();
            st.push_back(compare(w, a, b));
            return true;
        }
        struct B { const char *n; Op op; int ty; };  // ty: 0 real, 1 int, 2 int if both int, 3 logic
        static const B bin[] = {{"add", Op::Add, 2}, {"sub", Op::Sub, 2}, {"mul", Op::Mul, 2},
                                {"div", Op::Div, 0}, {"idiv", Op::Idiv, 1}, {"mod", Op::Mod, 1},
                                {"atan", Op::Atan, 0}, {"exp", Op::Exp, 0}, {"and", Op::And, 3},
                                {"or", Op::Or, 3},   {"xor", Op::Xor, 3}, {"bitshift", Op::Shift, 1}};
        for (const B &bb : bin) {
            if (w != bb.n) continue;
            if (!need(2)) return fail_underflow();
            u32 b = pop(), a = pop();
            Op op = bb.op;
            Ty t = Ty::Real;
            if (bb.ty == 1) t = Ty::Int;
            else if (bb.ty == 2) t = ty(a) == Ty::Int && ty(b) == Ty::Int ? Ty::Int : Ty::Real;
            else if (bb.ty == 3) {
                bool bo = ty(a) == Ty::Bool && ty(b) == Ty::Bool;
                t = bo ? Ty::Bool : Ty::Int;
                if (bo) op = op == Op::And ? Op::AndBool : op == Op::Or ? Op::OrBool : Op::XorBool;
            }
            st.push_back(binary(op, t, a, b));
            return true;
        }
        return fail(Err::Unsupported, "type 4: unknown operator");
    }
};

inline double ps_round(double x) { return std::floor(x + 0.5); }
inline double deg(double x) { return std::fmod(x, 360.0) * (3.14159265358979323846 / 180.0); }
inline double to_i(double x) { return std::isfinite(x) ? std::trunc(x) : 0; }

double eval1(Op op, double x, double y, double z) {
    switch (op) {
    case Op::Abs: return std::fabs(x);
    case Op::Neg: return -x;
    case Op::Ceil: return std::ceil(x);
    case Op::Floor: return std::floor(x);
    case Op::Round: return ps_round(x);
    case Op::Trunc: return std::trunc(x);
    case Op::Cvi: return to_i(x);
    case Op::Sqrt: return std::sqrt(x);
    case Op::Sin: return std::sin(deg(x));
    case Op::Cos: return std::cos(deg(x));
    case Op::Ln: return std::log(x);
    case Op::Log: return std::log10(x);
    case Op::Not: return double(~i64(to_i(x)));
    case Op::NotBool: return x != 0 ? 0 : 1;
    case Op::Add: return x + y;
    case Op::Sub: return x - y;
    case Op::Mul: return x * y;
    case Op::Div: return x / y;
    case Op::Idiv: { double b = to_i(y); return b != 0 ? std::trunc(to_i(x) / b) : 0; }
    case Op::Mod: { double a = to_i(x), b = to_i(y); return b != 0 ? a - std::trunc(a / b) * b : 0; }
    case Op::Atan: { double a = std::atan2(x, y) * (180.0 / 3.14159265358979323846); return a < 0 ? a + 360 : a; }
    case Op::Exp: return std::pow(x, y);
    case Op::Eq: return x == y;
    case Op::Ne: return x != y;
    case Op::Gt: return x > y;
    case Op::Ge: return x >= y;
    case Op::Lt: return x < y;
    case Op::Le: return x <= y;
    case Op::And: return double(i64(to_i(x)) & i64(to_i(y)));
    case Op::Or: return double(i64(to_i(x)) | i64(to_i(y)));
    case Op::Xor: return double(i64(to_i(x)) ^ i64(to_i(y)));
    case Op::AndBool: return (x != 0) && (y != 0);
    case Op::OrBool: return (x != 0) || (y != 0);
    case Op::XorBool: return (x != 0) != (y != 0);
    case Op::Shift: {
        i64 a = i64(to_i(x)), s = i64(to_i(y));
        if (s >= 0) return double(i32(u32(a) << std::min<i64>(s, 31)));
        return double(i32(a) >> std::min<i64>(-s, 31));
    }
    case Op::Select: return x != 0 ? y : z;
    default: return 0;
    }
}

// ------------------------------------------------------------------------------------------ programs

using i16 = int16_t;
// A run of RI[d] = (RI[c] + RI[a]·RI[b] + kb) mod p (dividends proven >= 0, so every result is canonical), p odd
// and small. The run's registers are moved once into int16 Montgomery form x·2^16 mod p (centred), each step is
// d = reduce(mont(a·b) + K + c) on 16-bit lanes (16 per AVX2 op, no int32 multiplies, no float quotient), and the
// registers the run writes are moved back to canonical [0, p). Exact: every step is the same residue mod p, and
// the bounds (|value| <= red_max after each reduce, |a·b| < p·2^15 for the Montgomery step, sums inside int16)
// are certified when the chain is built, by trying every int16 input of the reduction. On x86 the chain takes
// more forms of step and chain_offsets / chain_bounds (below) decide its constants and reductions.
struct ModChain {
    i32 p = 0;
    i16 qinv = 0;          // p^-1 mod 2^16 (signed)
    i16 V = 0;             // Barrett: q = ((s·V >> 16) + (1 << (sh - 1))) >> sh ~ round(s / p)
    int sh = 0;
    i64 r_mod = 0;         // 2^16 mod p
    i64 rinv = 0;          // 2^-16 mod p
    std::vector<u16> regs;     // registers the run touches (local index = position)
    std::vector<u8> in, out;   // per local register: read before written / written
    // kind 0: d = c + a·b + k. x86 only: kind 1, d = c + a·m + k with m an integer constant, as C = m·2^16 mod p
    // (centred) and CQ = C·qinv mod 2^16, so the Montgomery product needs one multiply less; kind 2, kind 0 with
    // b = a (one load less); red = 0, the sum is left unreduced (chain_bounds proves every later use of it stays
    // inside int16); addk = 0, K is 0 and not added (see chain_offsets).
    struct Step { u8 d, a, b, c; i16 K; u8 kind = 0, red = 1, addk = 1; i16 C = 0, CQ = 0; };
    std::vector<Step> steps;
    std::vector<i32> off;  // per local register, empty for none: its final row holds x·2^16 + off (mod p)
    bool hrs = false;  // x86: reduce with q = round(s·W / 2^15) (one mulhrs) instead of Barrett
    i16 W = 0;
    int block = 0;     // lanes per exec block (0: the default) for long chains
};

// Constants folded into offsets (x86): a row may hold its value plus a known offset δ (mod p, in Montgomery units)
// as long as it is never an operand of an a·b step (the cross terms would need multiplies). With δ_a, δ_c the
// operands' offsets, a step computing c + a·m + K yields the true value plus δ_c + m·δ_a + K' − K, so a step whose
// result is never such an operand drops its constant (K' = 0, one add less per vector, a smaller bound) and its
// result carries δ = δ_c + m·δ_a − K; the others add K' = K − δ_c − m·δ_a and carry none. The registers' final
// offsets are taken out when the rows are moved back.
void chain_offsets(ModChain &C) {
    const i64 p = C.p;
    const size_t NR = C.regs.size(), n = C.steps.size();
    std::vector<u8> need0(NR, 0), zero(n);  // need0: the row's current value is an operand of a later a·b step
    for (size_t s = n; s-- > 0;) {
        const ModChain::Step &st = C.steps[s];
        zero[s] = need0[st.d];
        need0[st.d] = 0;
        if (st.kind != 1) need0[st.a] = need0[st.b] = 1;
    }
    std::vector<i64> d(NR, 0);
    auto centred = [&](i64 v) { v %= p; if (v < 0) v += p; return v > p / 2 ? v - p : v; };
    for (size_t s = 0; s < n; s++) {
        ModChain::Step &st = C.steps[s];
        i64 base = d[st.c];
        if (st.kind == 1) base += (i64(st.C) % p + p) % p * C.rinv % p * d[st.a];  // m = C·2^-16
        base %= p;
        if (zero[s]) {
            st.K = i16(centred(i64(st.K) - base));
            d[st.d] = 0;
        } else {
            d[st.d] = (base - st.K) % p;
            st.K = 0;
        }
        st.addk = st.K != 0;
    }
    C.off.assign(NR, 0);
    for (size_t r = 0; r < NR; r++) C.off[r] = i32(((d[r] % p) + p) % p);
}

// Lazy reduction (x86): which steps of C reduce their sum, from a bound on |value| per register. The Montgomery
// product (hi − hm) of any two int16 values is exact, (a·b − m·p) / 2^16 with |m| <= 2^15, so its magnitude is at
// most (|a|·|b| + 2^15·p) / 2^16 whatever the operands; a step's sum c + product + K is then exact while its bound
// stays inside int16 (the wrapping adds give the true value), and a reduction is needed only to keep later bounds
// small. A reduction need not be complete either: s − q·p with q = round(s·W / 2^15), W = round(2^15 / p), one
// mulhrs, leaves a little more than p/2 (|s|·|1 − W·p / 2^15| more), which the bounds take as they are; it is
// used unless Barrett (two operations more) makes the whole chain cheaper. A step reduces when its bound would
// pass a threshold T, tried over a range of values. Both reductions are certified (no wrap, the bound on their
// result for each bound on their input) over every int16 input. False: no schedule keeps every sum inside int16
// (the chain is not used).
bool chain_bounds(ModChain &C) {
    const i32 p = C.p, sh = C.sh;
    const i32 W = i32(std::lround(32768.0 / p));
    auto barrett = [&](i32 sv) { return i32(i16((i16((sv * C.V) >> 16) + (1 << (sh - 1))) >> sh)); };
    auto hrs = [&](i32 sv) { return i32(i16((sv * W + (1 << 14)) >> 15)); };  // vpmulhrsw
    struct Red {
        i32 s_ok = 32767;              // every |s| <= s_ok reduces without wrapping
        std::vector<i32> rb;           // rb[S]: the largest |result| for |s| <= S
    } red[2];
    for (int v = 0; v < 2; v++) {
        Red &R = red[v];
        for (i32 sv = -32768; sv <= 32767; sv++) {
            const i32 q = v ? hrs(sv) : barrett(sv);
            if (i32(i16(i16(sv) - i16(q * p))) != sv - q * p) R.s_ok = std::min(R.s_ok, std::abs(sv) - 1);
        }
        R.rb.assign(size_t(R.s_ok) + 1, 0);
        for (i32 S = 0; S <= R.s_ok; S++) {
            i32 m = S ? R.rb[size_t(S - 1)] : 0;
            for (i32 sv : {S, -S}) m = std::max(m, std::abs(sv - (v ? hrs(sv) : barrett(sv)) * p));
            R.rb[size_t(S)] = m;
        }
    }
    const size_t NR = C.regs.size();
    // Reductions for NT thresholds at once (independent bound chains: the walk is latency bound), or -1 where
    // some sum may leave int16; T < 0: every step reduces.
    constexpr int NT = 8;
    auto sim = [&](const Red &R, const i32 *T, i64 *nred) {
        i32 b[32][NT];
        for (size_t r = 0; r < NR; r++)
            for (int t = 0; t < NT; t++) b[r][t] = C.in[r] ? p / 2 : 0;
        bool bad[NT] = {};
        for (int t = 0; t < NT; t++) nred[t] = 0;
        for (const ModChain::Step &st : C.steps) {
            const i64 kc = st.kind == 1 ? std::abs(i64(st.C)) : -1;
            for (int t = 0; t < NT; t++) {
                const i64 prod = i64(b[st.a][t]) * (kc >= 0 ? kc : i64(b[st.b][t]));
                const i64 S = i64(u64(prod + 32768 * i64(p)) >> 16) + std::abs(i64(st.K)) + b[st.c][t];
                const bool r = S > T[t];
                bad[t] |= S > (r ? R.s_ok : 32767);
                b[st.d][t] = bad[t] ? 0 : r ? R.rb[size_t(S)] : i32(S);
                nred[t] += r;
            }
        }
        for (int t = 0; t < NT; t++)
            if (bad[t]) nred[t] = -1;
    };
    // Cost per reduction in vector operations: Barrett 5, mulhrs 3.
    int bestv = -1;
    i32 bestT = -1;
    i64 best = -1;
    auto consider = [&](int v, const i32 *T) {
        i64 n[NT];
        sim(red[v], T, n);
        for (int t = 0; t < NT; t++)
            if (n[t] >= 0 && (best < 0 || n[t] * (v ? 3 : 5) < best)) best = n[t] * (v ? 3 : 5), bestT = T[t], bestv = v;
    };
    for (int v = 0; v < 2; v++) {
        i32 T[NT];
        for (int t = 0; t < NT; t++) T[t] = t == 0 ? -1 : 32767 - 4096 * (t - 1);
        consider(v, T);
    }
    if (best < 0) return false;
    if (bestT >= 0) {
        i32 T[NT];
        for (int t = 0; t < NT; t++) T[t] = std::clamp(bestT - 1792 + 512 * t, 0, 32767);
        consider(bestv, T);
    }
    // The chosen schedule, recorded.
    {
        const Red &R = red[bestv];
        i64 b[32];
        for (size_t r = 0; r < NR; r++) b[r] = C.in[r] ? p / 2 : 0;
        for (ModChain::Step &st : C.steps) {
            const i64 prod = b[st.a] * (st.kind == 1 ? std::abs(i64(st.C)) : b[st.b]);
            const i64 S = i64(u64(prod + 32768 * i64(p)) >> 16) + std::abs(i64(st.K)) + b[st.c];
            st.red = S > bestT;
            b[st.d] = st.red ? R.rb[size_t(S)] : S;
        }
    }
    C.hrs = bestv == 1;
    C.W = i16(W);
    // A long chain amortises its per-step overhead (and the mispredicted branch on the step's form) over more
    // lanes: the executor hands it whole batches, which it walks in L1-sized blocks.
    if (C.steps.size() >= 1024) C.block = Type4::LANES;
    if (getenv("PARROCHA_TRAZA")) {
        i64 nred = 0;
        for (const ModChain::Step &st : C.steps) nred += st.red;
        fprintf(stderr, "type4: mod chain p %d: %zu steps, %lld reduced by %s (threshold %d)\n", p, C.steps.size(),
                (long long)nred, C.hrs ? "mulhrs" : "Barrett", bestT);
    }
    return true;
}

struct Instr {
    Op op;
    u16 dst, a, b, c;  // registers
    double k;
    bool bimm = false;  // operand b is the scalar kb (keeps the constant pool out of the cache)
    bool nonneg = false;  // IModK / IAddModK: the dividend is proven >= 0 (two of the four fix-ups suffice)
    double kb = 0;
    const ModChain *chain = nullptr;  // IModChain
};

// A program that is the escape-time step z ← z² + c (see box_certify): slots x, y hold z, cx, cy hold c; it takes
// the step while zx² + zy² < K (<= K: le). eta bounds the distance of the computed step from z² + c, and eta_cond
// that of the computed zx² + zy², for |zx|, |zy| <= ZB and |cx|, |cy| <= CB.
struct MandelStep {
    static constexpr double ZB = 2, CB = 2;
    bool ok = false, le = false;
    u8 x = 0, y = 0, cx = 0, cy = 0;
    double K = 0, eta = 0, eta_cond = 0;
};

// A trap test as teseo matches one (trap.rs, match_condition): the condition is u < sin(fx·z_sx) · sin(fy·z_sy)
// (or <=), sines in degrees, sx and sy stack slots, fx, fy and u constants. box_certify decides it on a disc from
// bounds on each sine over its angle's range (trap_never), far cheaper than box_affine. plan_trap.
struct TrapTest {
    bool ok = false;
    u8 sx = 0, sy = 0;
    double fx = 0, fy = 0, u = 0;
};

struct Program {
    // Registers 0..din-1 hold the incoming stack slots.
    u16 din = 0, nregs = 0;
    bool has_if = false, identity_on_false = false;
    std::vector<Instr> pre, then_, else_;
    u16 cond = 0;
    std::vector<u16> out_then, out_else;  // output stack (registers); for straight units out_then only
    // Cycle detection (Brent, per lane) inside runs of this program: valid when the unit maps a stack of depth din
    // to the same depth, is the identity on false, and `counters` are slots that only count (c + k when taken,
    // unchanged otherwise, read by nothing else). The other slots form the state compared bit for bit.
    bool brent = false;
    u64 counters = 0;
    u64 passive = 0;  // slots passed through unchanged on both branches and read by nothing
    // Fused AArch64 kernels over the streaming executor's register file (run_stream<32>), or null: `jpre` runs
    // `pre` and stores every register it writes; `jthen` runs `then_` and sets slot o to cond != 0 ? out_then[o]
    // : slot o. Each is checked bit for bit against exec_blk when compiled.
    // Each takes the number of groups of 4 lanes to run from the first (the x86-64 kernels; AArch64's run all).
    void (*jpre)(double *, int) = nullptr;
    void (*jthen)(double *, int) = nullptr;
    // `then_` storing slot o = out_then[o] in every lane, with no blend: for the one-program streaming path, where
    // every slot whose condition is false was emptied before `then` (its registers are never read again).
    void (*jthen_all)(double *, int) = nullptr;
    // The whole period loop of a one-program run on 4 lanes in vector registers (x86-64; see x64_emit_loop and
    // run_stream_loop), or null.
    u64 (*jloop)(double *, void *) = nullptr;
    // Settling `pre` without its exact sines (plan_skip, skip_approx_all). `pre` is +, -, ·, sin and cos ending
    // in the comparison that is the condition, its only result read afterwards; a cheap evaluation with a bound on
    // its error shows on most lanes which way the comparison goes, and only the others are evaluated exactly.
    // skip[i] is pre[i] with its operands as earlier ops (>= 0) or registers (-1 - r).
    struct SkipOp { Op op; bool bimm; i32 a, b; double kb; };
    std::vector<SkipOp> skip;                  // empty: not planned
    i32 skip_cond = -1;                        // the op computing cond
    // A static bound (plan_skip): while every register `skip` reads (skip_in) is within skip_G in magnitude, the
    // comparison's operands are within skip_E (rounded up, its margins included) of what exec_blk computes. -1:
    // none (errors are tracked per lane).
    std::vector<u16> skip_in;
    double skip_G = 0, skip_E = -1;
    int exec_block = 0;  // lanes per strip-mined block of `then_` (0: the default), set for long mod chains
    // For Impl::live and box_certify: the stack slots (bit i: slot i, slots >= 63 share bit 63) the condition reads,
    // and per output slot those its value reads on either branch; the slots `then` leaves as they are (keep); a
    // counter slot's increment (count_k[o] for bit o of `counters`). dep_out empty: unknown (every slot read).
    u64 dep_cond = 0, keep = 0;
    std::vector<u64> dep_out;
    std::vector<double> count_k;
    MandelStep mandel;  // plan_mandel
    TrapTest trap;      // plan_trap
    // The condition and every output read only this stack slot (< 63; -1: not so). Then the outputs are a pure
    // function of that slot's value, and Type4::eval looks them up per value (the colouring of an escape count).
    int memo_slot = -1;
};

// The tail of a run: the units after it up to where no changing slot is live. Each is the run's program (a
// one-program run) or one of `q`, programs whose condition reads only changing slots and slots the run never
// changes (not counters), and which box_certify shows false on every state the lane may be in. A lane closed
// early (its changing slots left as they are, not its final state) then runs the tail as usual, taking the
// same branches as from its final state and adding the same to its counters, and its changing slots are dead
// after. Cached per run end and program (Impl::box_tails).
struct BoxTail {
    bool ok = false;
    std::vector<u32> q;
    size_t dead = 0;  // the position where no changing slot is live any more
};

#include "type4_x64.inc"

}  // namespace

struct Type4::Impl {
    std::vector<Program> programs;
    std::vector<u32> seq;       // program per unit position
    std::vector<u32> run_end;   // first position after the run of identical programs starting here
    // live[p]: the stack slots (bit 63: slots >= 63) that units p.. or the outputs read before writing them; empty
    // when not computed (see plan_live). A run whose changing slots are not live at its end needs only its counters.
    std::vector<u64> live;
    mutable std::mutex box_mu;  // box_tails, filled during eval
    mutable std::map<std::pair<size_t, i64>, BoxTail> box_tails;
    u16 max_regs = 0;
    u16 max_depth = 0;
    std::vector<double> consts;  // pool, placed at registers [max_regs, max_regs + consts.size())
    std::vector<std::unique_ptr<ModChain>> chains;  // owned here, referenced by IModChain instructions
    bool has_int = false;        // some instructions use the integer register file
    std::vector<std::unique_ptr<a64::ExecMem>> jit;  // code of the programs' fused kernels
#if PARROCHA_X64_JIT
    std::vector<std::unique_ptr<X64Mem>> jit64;      // the same, on x86-64
#endif
    // The sequence before the NaN-blind merge (same programs, kernels owned above), or null: for batches with a
    // NaN input, where the merge's proof (which starts from the Domain) does not hold.
    std::unique_ptr<Impl> unmerged;
};

void plan_skip(Type4::Impl &I);     // fills Program::skip where `pre` qualifies
void plan_live(Type4::Impl &I, int nout);  // fills Impl::live
void plan_mandel(Type4::Impl &I);          // fills Program::mandel
void plan_trap(Type4::Impl &I);            // fills Program::trap
void jit_programs(Type4::Impl &I);  // fills Program::jpre / jthen where possible (AArch64; x86-64 with AVX2 on Linux)

Type4::Type4() = default;
Type4::~Type4() = default;
size_t Type4::units() const { return impl->seq.size(); }
static std::atomic<u64> g_boxed{0};  // lanes closed by the z² + c certificate (box_certify), all evaluations
static std::atomic<u64> g_margin{0};  // of those, closed by the margin shortcut (box_margin)
u64 Type4::lanes_closed() { return g_boxed.load(); }
u64 Type4::lanes_margin() { return g_margin.load(); }
size_t Type4::programs() const { return impl->programs.size(); }
size_t Type4::programs_used() const {
    std::vector<u8> used(impl->programs.size(), 0);
    size_t n = 0;
    for (u32 p : impl->seq) n += used[p] ? 0 : (used[p] = 1);
    return n;
}

size_t Type4::cost_hint() const {
    size_t c = 1;
    for (const Program &p : impl->programs) c = std::max(c, p.pre.size() + std::max(p.then_.size(), p.else_.size()));
    return c;
}

int Type4::batch_hint() const {
    for (const auto &p : impl->programs)
        if (p.has_if) return LANES;
    static const int straight = getenv("PARROCHA_LANES") ? atoi(getenv("PARROCHA_LANES")) : 256;
    // A long mod chain wants batches as large as they come (see chain_bounds): its per-step overhead, paid once
    // per batch, outweighs the coarser balance between threads.
    static const int chained = getenv("PARROCHA_CHAINLANES") ? atoi(getenv("PARROCHA_CHAINLANES")) : LANES;
    for (const auto &p : impl->programs)
        if (p.exec_block > 0) return std::clamp(chained, 8, LANES);
    return std::clamp(straight, 8, LANES);
}

std::unique_ptr<Type4::Scratch> Type4::make_scratch() const {
    auto s = std::make_unique<Scratch>();
    s->regs.assign((size_t(impl->max_regs) + impl->consts.size()) * LANES, 0.0);
    if (impl->has_int) s->iregs.assign(size_t(impl->max_regs) * LANES, 0);
    for (size_t c = 0; c < impl->consts.size(); c++)
        std::fill_n(s->regs.begin() + i64((impl->max_regs + c) * LANES), LANES, impl->consts[c]);
    s->regs2 = s->regs;
    s->idx.resize(LANES);
    s->stack[0].assign(size_t(impl->max_depth + 1) * LANES, 0.0);
    s->stack[1].assign(size_t(impl->max_depth + 1) * LANES, 0.0);
    return s;
}

namespace {

constexpr u16 CONST_FLAG = 0x8000;  // register refers to the constant pool (remapped after compilation)

// Linear-scan code generation for one unit: nodes in topological (id) order, registers reused after last use.
// Constants live in a shared pool (never allocated here), so values like a modulus used by every round do not
// pin registers across the program.
struct Gen {
    const Graph &g;
    Program &P;
    std::unordered_map<u32, u16> reg_of;
    std::vector<u16> free_regs;
    u16 next = 0;
    std::unordered_map<u64, u16> *pool;  // constant bits → pool index
    std::vector<double> *pool_vals;
    // Per-node scratch for collect/emit, valid where the stamp matches the current call (no clearing per call).
    std::vector<u32> seen_at, made_at, last_at, last_i;
    u32 stamp = 0;
    void scratch(size_t n) {
        if (seen_at.size() < n) { seen_at.resize(n, 0); made_at.resize(n, 0); last_at.resize(n, 0); last_i.resize(n, 0); }
        stamp++;
    }

    u16 alloc() {
        if (!free_regs.empty()) { u16 r = free_regs.back(); free_regs.pop_back(); return r; }
        return next++;
    }
    static int arity(Op op) { return op == Op::Select ? 3 : (op >= Op::Add ? 2 : 1); }

    u16 reg(u32 n) {
        const Node &nd = g.nodes[n];
        if (nd.op == Op::Const) {
            u64 kb;
            std::memcpy(&kb, &nd.k, 8);
            auto it = pool->find(kb);
            if (it != pool->end()) return it->second;
            u16 idx = u16(CONST_FLAG | pool_vals->size());
            pool_vals->push_back(nd.k);
            pool->emplace(kb, idx);
            return idx;
        }
        return reg_of.at(n);
    }

    void collect(const std::vector<u32> &roots, std::vector<u32> &order) {
        std::vector<u32> stack(roots.begin(), roots.end());
        while (!stack.empty()) {
            u32 n = stack.back();
            stack.pop_back();
            const Node &nd = g.nodes[n];
            if (nd.op == Op::Const || nd.op == Op::Slot || seen_at[n] == stamp || reg_of.count(n)) continue;
            seen_at[n] = stamp;
            order.push_back(n);
            int ar = arity(nd.op);
            stack.push_back(nd.a);
            if (ar >= 2) stack.push_back(nd.b);
            if (ar >= 3) stack.push_back(nd.c);
        }
        // Ascending ids (children have smaller ids than parents): a scan of the stamps when they are dense.
        if (!order.empty()) {
            auto [mn, mx] = std::minmax_element(order.begin(), order.end());
            const u32 lo = *mn, hi = *mx;
            if (u64(hi - lo) < u64(order.size()) * 8) {
                size_t k = 0;
                for (u32 n = lo; n <= hi; n++)
                    if (seen_at[n] == stamp) order[k++] = n;
            } else {
                std::sort(order.begin(), order.end());
            }
        }
    }

    // Emits code for `roots`; roots and `live_after` keep their registers.
    void emit(const std::vector<u32> &roots, std::vector<Instr> &code, const std::vector<u32> &live_after) {
        std::vector<u32> order;
        scratch(g.nodes.size());
        collect(roots, order);
        // last use (instruction index) of each operand; created: values computed here
        auto set_last = [&](u32 o, size_t i) { last_at[o] = stamp; last_i[o] = u32(i); };
        for (u32 n : order) made_at[n] = stamp;
        for (size_t i = 0; i < order.size(); i++) {
            const Node &nd = g.nodes[order[i]];
            int ar = arity(nd.op);
            set_last(nd.a, i);
            if (ar >= 2) set_last(nd.b, i);
            if (ar >= 3) set_last(nd.c, i);
        }
        for (u32 r : roots) last_at[r] = 0;
        for (u32 r : live_after) last_at[r] = 0;
        code.reserve(code.size() + order.size());  // one instruction per node: no copies while growing
        for (size_t i = 0; i < order.size(); i++) {
            u32 n = order[i];
            const Node &nd = g.nodes[n];
            int ar = arity(nd.op);
            Instr in{nd.op, 0, 0, 0, 0, nd.k};
            in.a = reg(nd.a);
            if (ar >= 2) in.b = reg(nd.b);
            if (ar >= 3) in.c = reg(nd.c);
            u32 ops[3] = {nd.a, ar >= 2 ? nd.b : nd.a, ar >= 3 ? nd.c : nd.a};
            for (int k = 0; k < ar; k++) {
                u32 o = ops[k];
                if (k > 0 && (o == ops[0] || (k == 2 && o == ops[1]))) continue;
                if (last_at[o] != stamp || last_i[o] != u32(i) || made_at[o] != stamp) continue;
                free_regs.push_back(reg_of.at(o));
                reg_of.erase(o);
                last_at[o] = 0;
            }
            if (ar == 2 && commutative(nd.op) && g.nodes[nd.a].op == Op::Const && g.nodes[nd.b].op != Op::Const)
                std::swap(in.a, in.b), std::swap(ops[0], ops[1]);
            if (ar == 2 && (nd.op == Op::Add || nd.op == Op::Sub || nd.op == Op::Mul || nd.op == Op::Lt ||
                            nd.op == Op::Le || nd.op == Op::Div)) {
                u32 bn = commutative(nd.op) && g.nodes[nd.a].op == Op::Const && g.nodes[nd.b].op != Op::Const ? nd.a : nd.b;
                if (g.nodes[bn].op == Op::Const) {
                    in.bimm = true;
                    in.kb = g.nodes[bn].k;
                }
            }
            if (nd.op == Op::Mod && g.nodes[nd.b].op == Op::Const) {
                double k = std::trunc(g.nodes[nd.b].k);
                if (k != 0 && std::fabs(k) < 2147483648.0) {
                    in.op = Op::ModK;
                    in.k = std::fabs(k);
                }
            }
            in.dst = alloc();
            reg_of[n] = in.dst;
            code.push_back(in);
        }
    }
};

// ------------------------------------------------------------------------------------------ NaN-blind merge
//
// `a b gt` and `a b le not` (likewise lt / ge not, ge / lt not, le / gt not) differ only when a or b is NaN, so they
// compile to different programs: Lt(b, a) against NotBool(Le(a, b)). When the spelling varies per iteration the
// program sequence loses its period and Brent never runs. A forward abstract interpretation of the straight-line
// unit sequence (an interval and a may-be-NaN flag per stack slot, from the Domain) proves which units never see a
// NaN operand in any comparison; programs equal up to that rewrite then share one program in those units. Exact:
// when no comparison operand is NaN every node of either program has the value of its rewritten image.

struct UnitRoots {  // a program's graph roots: cond (has_if) and the outputs on true / false (straight: t only)
    bool has_if = false;
    u32 din = 0;
    u32 cond = 0;
    std::vector<u32> t, e;
};

struct AV {  // abstract value: a superset of the numbers in [lo, hi] (empty when lo > hi), and NaN if `nan`
    double lo = -INFINITY, hi = INFINITY;
    bool nan = true;
};

// Outward margins: wider than any rounding of one operation (relative 2^-52, absolute subnormal ulp), so bounds
// computed in round-to-nearest stay bounds of the exact value. ±inf stay.
inline double dn_(double x) { return std::isfinite(x) ? x - (std::fabs(x) * 0x1p-40 + 0x1p-1000) : x; }
inline double up_(double x) { return std::isfinite(x) ? x + (std::fabs(x) * 0x1p-40 + 0x1p-1000) : x; }
inline AV av_mk(double lo, double hi, bool nan) {
    if (std::isnan(lo)) lo = -INFINITY;
    if (std::isnan(hi)) hi = INFINITY;
    return {dn_(lo), up_(hi), nan};
}
inline bool av_empty(const AV &v) { return !(v.lo <= v.hi); }
inline AV av_join(const AV &a, const AV &b) {
    if (av_empty(a)) return {b.lo, b.hi, a.nan || b.nan};
    if (av_empty(b)) return {a.lo, a.hi, a.nan || b.nan};
    return {std::min(a.lo, b.lo), std::max(a.hi, b.hi), a.nan || b.nan};
}
inline AV av_meet(const AV &a, const AV &b) { return {std::max(a.lo, b.lo), std::min(a.hi, b.hi), a.nan && b.nan}; }
inline bool av_same(const AV &a, const AV &b) { return a.lo == b.lo && a.hi == b.hi && a.nan == b.nan; }
inline bool av_const(const AV &v) { return !v.nan && v.lo == v.hi && std::isfinite(v.lo); }

// One program as a local DAG (operands are indices of earlier nodes) for the abstract interpretation.
struct AProg {
    struct N { Op op; i32 a = 0, b = 0, c = 0; double k = 0; };
    std::vector<N> n;
    bool has_if = false;
    i32 cond = -1;
    std::vector<i32> t, e;
    std::vector<i32> sites_pre, sites_then, sites_else;  // comparisons reachable from cond / t / e
    bool unknown = false;                                 // an operator the analysis does not model
    bool cond_bool = false;                               // cond is a Bool (0/1): else `if` tests != 0 and is not narrowed
};

inline bool is_cmp(Op o) { return o == Op::Lt || o == Op::Le || o == Op::Gt || o == Op::Ge; }

AProg build_aprog(const Graph &g, const UnitRoots &r) {
    AProg A;
    A.has_if = r.has_if;
    std::vector<u32> all;
    std::unordered_map<u32, i32> loc;
    {
        std::vector<u32> st;
        std::unordered_map<u32, bool> seen;
        auto push_roots = [&](u32 x) { st.push_back(x); };
        if (r.has_if) push_roots(r.cond);
        for (u32 x : r.t) push_roots(x);
        for (u32 x : r.e) push_roots(x);
        while (!st.empty()) {
            u32 x = st.back();
            st.pop_back();
            if (!seen.emplace(x, true).second) continue;
            all.push_back(x);
            const Node &nd = g.nodes[x];
            if (nd.op == Op::Const || nd.op == Op::Slot) continue;
            int ar = nd.op == Op::Select ? 3 : (nd.op >= Op::Add ? 2 : 1);
            st.push_back(nd.a);
            if (ar >= 2) st.push_back(nd.b);
            if (ar >= 3) st.push_back(nd.c);
        }
    }
    std::sort(all.begin(), all.end());  // children have smaller ids than parents
    for (u32 x : all) loc.emplace(x, i32(loc.size()));
    for (u32 x : all) {
        const Node &nd = g.nodes[x];
        AProg::N m{nd.op};
        m.k = nd.k;
        if (nd.op != Op::Const && nd.op != Op::Slot) {
            int ar = nd.op == Op::Select ? 3 : (nd.op >= Op::Add ? 2 : 1);
            m.a = loc.at(nd.a);
            if (ar >= 2) m.b = loc.at(nd.b);
            if (ar >= 3) m.c = loc.at(nd.c);
        }
        if (nd.op > Op::Select) A.unknown = true;
        A.n.push_back(m);
    }
    if (r.has_if) A.cond = loc.at(r.cond), A.cond_bool = g.nodes[r.cond].ty == Ty::Bool;
    for (u32 x : r.t) A.t.push_back(loc.at(x));
    for (u32 x : r.e) A.e.push_back(loc.at(x));
    // reachability per root set, in reverse topological order
    auto reach = [&](const std::vector<i32> &roots, std::vector<i32> &sites) {
        std::vector<u8> m(A.n.size(), 0);
        for (i32 x : roots) m[size_t(x)] = 1;
        for (size_t i = A.n.size(); i-- > 0;) {
            if (!m[i]) continue;
            const AProg::N &q = A.n[i];
            if (q.op == Op::Const || q.op == Op::Slot) continue;
            int ar = q.op == Op::Select ? 3 : (q.op >= Op::Add ? 2 : 1);
            m[size_t(q.a)] = 1;
            if (ar >= 2) m[size_t(q.b)] = 1;
            if (ar >= 3) m[size_t(q.c)] = 1;
            if (is_cmp(q.op)) sites.push_back(i32(i));
        }
    };
    if (r.has_if) reach({A.cond}, A.sites_pre);
    reach(A.t, A.sites_then);
    reach(A.e, A.sites_else);
    return A;
}

// Forward transfer of node i of A over the values v of its operands.
AV av_fwd(const AProg &A, size_t i, const std::vector<AV> &v) {
    const AProg::N &q = A.n[i];
    const AV top{};
    const AV boolv{0, 1, false};
    switch (q.op) {
    case Op::Const:
        if (std::isnan(q.k)) return {0, 0, true};
        return {q.k, q.k, false};
    case Op::Slot: return top;  // set by the caller
    default: break;
    }
    const AV &a = v[size_t(q.a)];
    const AV &b = q.op >= Op::Add ? v[size_t(q.b)] : a;
    const bool numeric_empty = av_empty(a) || (q.op >= Op::Add && q.op != Op::Select && av_empty(b));
    switch (q.op) {
    case Op::Eq: case Op::Ne: case Op::AndBool: case Op::OrBool: case Op::XorBool: return boolv;
    case Op::NotBool:
        if (!a.nan && a.lo >= 1) return {0, 0, false};
        if (!a.nan && a.hi <= 0 && a.lo >= 0) return {1, 1, false};
        return boolv;
    case Op::Lt: case Op::Le: case Op::Gt: case Op::Ge: {
        if (a.nan || b.nan || numeric_empty) return boolv;
        const AV &x = q.op == Op::Gt || q.op == Op::Ge ? b : a, &y = q.op == Op::Gt || q.op == Op::Ge ? a : b;
        const bool strict = q.op == Op::Lt || q.op == Op::Gt;  // x < y, else x <= y
        if (strict ? x.hi < y.lo : x.hi <= y.lo) return {1, 1, false};
        if (strict ? x.lo >= y.hi : x.lo > y.hi) return {0, 0, false};
        return boolv;
    }
    // Integer results. eval1 maps NaN and ±inf to 0 (to_i), but the lane executor truncates (inf mod 7 =
    // inf - inf*7 = NaN): never NaN only for finite number operands.
    case Op::Not: case Op::Idiv: case Op::Mod: case Op::And: case Op::Or: case Op::Xor: case Op::Shift: {
        const auto fin = [](const AV &x) { return !x.nan && std::isfinite(x.lo) && std::isfinite(x.hi); };
        return {-INFINITY, INFINITY, !(fin(a) && fin(b))};
    }
    case Op::Cvi: {
        if (numeric_empty) return {0, 0, false};
        double lo = std::isfinite(a.lo) ? std::trunc(a.lo) : -INFINITY, hi = std::isfinite(a.hi) ? std::trunc(a.hi) : INFINITY;
        if (a.nan || std::isinf(a.lo) || std::isinf(a.hi)) lo = std::min(lo, 0.0), hi = std::max(hi, 0.0);
        return {lo, hi, false};
    }
    case Op::Select: {
        const AV &c = a, &x = v[size_t(q.b)], &y = v[size_t(q.c)];
        if (!c.nan && !av_empty(c) && (c.lo > 0 || c.hi < 0)) return x;  // c != 0
        if (!c.nan && c.lo == 0 && c.hi == 0) return y;
        return av_join(x, y);
    }
    default: break;
    }
    if (numeric_empty) return top;
    switch (q.op) {
    case Op::Neg: return {-a.hi, -a.lo, a.nan};
    case Op::Abs:
        if (a.lo >= 0) return a;
        if (a.hi <= 0) return {-a.hi, -a.lo, a.nan};
        return {0, std::max(-a.lo, a.hi), a.nan};
    case Op::Floor: return av_mk(std::floor(a.lo), std::floor(a.hi), a.nan);
    case Op::Ceil: return av_mk(std::ceil(a.lo), std::ceil(a.hi), a.nan);
    case Op::Trunc: return av_mk(std::trunc(a.lo), std::trunc(a.hi), a.nan);
    case Op::Round: return av_mk(std::floor(a.lo + 0.5), std::floor(a.hi + 0.5), a.nan);
    case Op::Sqrt: return av_mk(std::sqrt(std::max(a.lo, 0.0)), std::sqrt(std::max(a.hi, 0.0)), a.nan || a.lo < 0);
    case Op::Sin: case Op::Cos:
        // the lane kernels reduce exactly for |x| < 2^52 (then |result| <= 1 + 1 ulp); beyond, no claim
        if (a.nan || !(a.lo > -0x1p50 && a.hi < 0x1p50)) return top;
        return {-1.0 - 0x1p-30, 1.0 + 0x1p-30, false};
    case Op::Ln: case Op::Log: {
        double lo = a.lo > 0 ? std::log(a.lo) : -INFINITY, hi = a.hi > 0 ? std::log(a.hi) : -INFINITY;
        if (q.op == Op::Log) lo = lo / std::log(10.0), hi = hi / std::log(10.0);
        return av_mk(lo - 1e-9 * std::fabs(lo), hi + 1e-9 * std::fabs(hi), a.nan || a.lo < 0);
    }
    case Op::Atan: return {0 - 1e-9, 360 + 1e-9, a.nan || b.nan};
    case Op::Add: case Op::Sub: {
        AV y = q.op == Op::Sub ? AV{-b.hi, -b.lo, b.nan} : b;
        bool nan = a.nan || y.nan || (a.hi == INFINITY && y.lo == -INFINITY) || (a.lo == -INFINITY && y.hi == INFINITY);
        return av_mk(a.lo + y.lo, a.hi + y.hi, nan);
    }
    case Op::Mul: {
        if (q.a == q.b) {  // a square
            double l2 = a.lo * a.lo, h2 = a.hi * a.hi;
            return av_mk(a.lo <= 0 && a.hi >= 0 ? 0.0 : std::min(l2, h2), std::max(l2, h2), a.nan);
        }
        auto has0 = [](const AV &x) { return x.lo <= 0 && x.hi >= 0; };
        auto inf = [](const AV &x) { return std::isinf(x.lo) || std::isinf(x.hi); };
        bool nan = a.nan || b.nan || (inf(a) && has0(b)) || (inf(b) && has0(a));
        double c[4] = {a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi};
        for (double x : c)
            if (std::isnan(x)) return {-INFINITY, INFINITY, true};
        return av_mk(std::min(std::min(c[0], c[1]), std::min(c[2], c[3])), std::max(std::max(c[0], c[1]), std::max(c[2], c[3])), nan);
    }
    case Op::Div: {
        if (b.nan || (b.lo <= 0 && b.hi >= 0) || std::isinf(b.lo) || std::isinf(b.hi)) return top;
        double c[4] = {a.lo / b.lo, a.lo / b.hi, a.hi / b.lo, a.hi / b.hi};
        for (double x : c)
            if (std::isnan(x)) return top;
        return av_mk(std::min(std::min(c[0], c[1]), std::min(c[2], c[3])), std::max(std::max(c[0], c[1]), std::max(c[2], c[3])), a.nan);
    }
    default: return top;  // exp and anything else: no claim
    }
}

// Narrows v (values of A's nodes) to the executions in which node i has a value in r, by backward propagation to
// its operands. Sound at every step (each narrowing is implied by the constraint), so it may stop anywhere: a
// budget bounds the work on shared subgraphs.
struct Refiner {
    const AProg &A;
    std::vector<AV> &v;
    int budget;
    void narrow(i32 i, AV r, int depth = 0) {
        if (--budget < 0 || depth > 64) return;
        const AV old = v[size_t(i)];
        const AV m = av_meet(old, r);
        if (av_same(m, old)) return;
        v[size_t(i)] = m;
        if (av_empty(m) && !m.nan) return;  // infeasible: the caller notices
        const AProg::N &q = A.n[size_t(i)];
        const AV nonnan{-INFINITY, INFINITY, false};
        const bool is_true = !m.nan && m.lo > 0, is_false = !m.nan && m.lo == 0 && m.hi == 0;
        switch (q.op) {
        case Op::NotBool:
            if (is_true) narrow(q.a, {0, 0, false}, depth + 1);
            else if (is_false) narrow(q.a, {1, 1, false}, depth + 1);
            return;
        case Op::AndBool:
            if (is_true) narrow(q.a, {1, 1, false}, depth + 1), narrow(q.b, {1, 1, false}, depth + 1);
            return;
        case Op::OrBool:
            if (is_false) narrow(q.a, {0, 0, false}, depth + 1), narrow(q.b, {0, 0, false}, depth + 1);
            return;
        case Op::Lt: case Op::Le: case Op::Gt: case Op::Ge: {
            // x < y (or <=): true implies neither is NaN; false implies x >= y only when neither is NaN
            const bool sw = q.op == Op::Gt || q.op == Op::Ge;
            const i32 xi = sw ? q.b : q.a, yi = sw ? q.a : q.b;
            const AV x = v[size_t(xi)], y = v[size_t(yi)];
            if (is_true) {
                narrow(xi, {-INFINITY, y.hi, false}, depth + 1);
                narrow(yi, {x.lo, INFINITY, false}, depth + 1);
            } else if (is_false && !x.nan && !y.nan) {
                narrow(xi, {y.lo, INFINITY, false}, depth + 1);
                narrow(yi, {-INFINITY, x.hi, false}, depth + 1);
            }
            return;
        }
        default: break;
        }
        if (m.nan) return;  // a NaN result says nothing about the operands
        // Add, Sub, Mul, Div, Neg, Abs propagate NaN: a number result means number operands; a finite one (but for
        // Div: x / inf = 0) means finite operands.
        const bool fin = std::isfinite(m.lo) && std::isfinite(m.hi);
        const AV opnd = fin ? AV{-DBL_MAX, DBL_MAX, false} : nonnan;
        // the exact value before rounding; a rounded ±inf only says |exact| > DBL_MAX
        const AV s{m.lo == INFINITY ? DBL_MAX : dn_(m.lo), m.hi == -INFINITY ? -DBL_MAX : up_(m.hi), false};
        auto bnd = [](double lo, double hi) { return av_mk(lo, hi, false); };
        switch (q.op) {
        case Op::Neg: narrow(q.a, av_meet(opnd, {-m.hi, -m.lo, false}), depth + 1); return;
        case Op::Abs: narrow(q.a, av_meet(opnd, {-m.hi, m.hi, false}), depth + 1); return;
        case Op::Add: {
            const AV a = v[size_t(q.a)], b = v[size_t(q.b)];
            narrow(q.a, av_meet(opnd, bnd(s.lo - b.hi, s.hi - b.lo)), depth + 1);
            narrow(q.b, av_meet(opnd, bnd(s.lo - a.hi, s.hi - a.lo)), depth + 1);
            return;
        }
        case Op::Sub: {
            const AV a = v[size_t(q.a)], b = v[size_t(q.b)];
            narrow(q.a, av_meet(opnd, bnd(s.lo + b.lo, s.hi + b.hi)), depth + 1);
            narrow(q.b, av_meet(opnd, bnd(a.lo - s.hi, a.hi - s.lo)), depth + 1);
            return;
        }
        case Op::Mul: {
            if (q.a == q.b) {
                AV r2 = opnd;
                if (s.hi >= 0) {
                    const double h = up_(std::sqrt(s.hi));
                    r2 = av_meet(r2, {-h, h, false});
                }
                narrow(q.a, r2, depth + 1);
                return;
            }
            const AV a = v[size_t(q.a)], b = v[size_t(q.b)];
            auto by_const = [&](i32 xi, double k) {
                double l = s.lo / k, h = s.hi / k;
                if (k < 0) std::swap(l, h);
                narrow(xi, av_meet(opnd, bnd(l, h)), depth + 1);
            };
            if (av_const(b) && b.lo != 0) by_const(q.a, b.lo);
            else if (av_const(a) && a.lo != 0) by_const(q.b, a.lo);
            else narrow(q.a, opnd, depth + 1), narrow(q.b, opnd, depth + 1);
            return;
        }
        case Op::Div: {
            const AV b = v[size_t(q.b)];
            if (av_const(b) && b.lo != 0) {
                double l = s.lo * b.lo, h = s.hi * b.lo;
                if (b.lo < 0) std::swap(l, h);
                narrow(q.a, av_meet(nonnan, bnd(l, h)), depth + 1);
            } else {
                narrow(q.a, nonnan, depth + 1), narrow(q.b, nonnan, depth + 1);
            }
            return;
        }
        default: return;
        }
    }
};

struct NanMergeStats { size_t classes = 0, merged = 0, remapped = 0, analysed = 0; bool ran = false; };

// Rewrites seq in place: units whose program equals another up to the NaN-blind comparison forms, and that are
// proven to never compare a NaN, take the class's first program. nin <= 8 slots start from the Domain.
NanMergeStats nan_merge(Graph &g, const std::vector<UnitRoots> &roots, std::vector<u32> &seq, int nin,
                        const double *domain) {
    NanMergeStats S;
    const size_t P = roots.size();
    if (P < 2 || nin > 8) return S;
    // NaN-blind images: NotBool(Le(a, b)) → Lt(b, a), NotBool(Lt(a, b)) → Le(b, a), Gt / Ge are never built.
    std::unordered_map<u32, u32> img;
    auto canon = [&](u32 root) {
        std::vector<u32> order, st{root};
        while (!st.empty()) {
            u32 x = st.back();
            st.pop_back();
            if (img.count(x)) continue;
            const Node &nd = g.nodes[x];
            if (nd.op == Op::Const || nd.op == Op::Slot) { img[x] = x; continue; }
            img[x] = ~0u;  // pending
            order.push_back(x);
            int ar = nd.op == Op::Select ? 3 : (nd.op >= Op::Add ? 2 : 1);
            st.push_back(nd.a);
            if (ar >= 2) st.push_back(nd.b);
            if (ar >= 3) st.push_back(nd.c);
        }
        std::sort(order.begin(), order.end());
        for (u32 x : order) {
            const Node nd = g.nodes[x];
            int ar = nd.op == Op::Select ? 3 : (nd.op >= Op::Add ? 2 : 1);
            const u32 a = img.at(nd.a), b = ar >= 2 ? img.at(nd.b) : 0, c = ar >= 3 ? img.at(nd.c) : 0;
            u32 r;
            const Node &an = g.nodes[a];
            if (nd.op == Op::NotBool && (an.op == Op::Le || an.op == Op::Lt))
                r = g.add(an.op == Op::Le ? Op::Lt : Op::Le, Ty::Bool, an.b, an.a);
            else if (a == nd.a && (ar < 2 || b == nd.b) && (ar < 3 || c == nd.c))
                r = x;
            else
                r = g.add(nd.op, nd.ty, a, ar >= 2 ? b : 0, ar >= 3 ? c : 0, nd.k);
            img[x] = r;
        }
        return img.at(root);
    };
    std::unordered_map<std::string, std::vector<u32>> cls;
    for (size_t p = 0; p < P; p++) {
        const UnitRoots &r = roots[p];
        std::string sig;
        auto put = [&](u32 v) { sig.append(reinterpret_cast<const char *>(&v), 4); };
        put(r.din);
        put(r.has_if);
        put(r.has_if ? canon(r.cond) : 0);
        put(u32(r.t.size()));
        for (u32 v : r.t) put(canon(v));
        put(u32(r.e.size()));
        for (u32 v : r.e) put(canon(v));
        cls[sig].push_back(u32(p));
    }
    std::vector<u32> rep(P);
    std::vector<u8> cand(P, 0);
    for (auto &[sig, mem] : cls) {
        for (u32 p : mem) rep[p] = mem[0];
        if (mem.size() < 2) continue;
        S.classes++;
        for (u32 p : mem) cand[p] = 1;
    }
    if (!S.classes) return S;
    S.ran = true;
    // The abstract run over the whole sequence (every unit moves the state).
    std::vector<AProg> A(P);
    for (size_t p = 0; p < P; p++) A[p] = build_aprog(g, roots[p]);
    std::vector<u8> ok(P, 1);
    size_t live = 0;
    for (size_t p = 0; p < P; p++) live += cand[p];
    std::vector<AV> st, nst, v0, vt, vf;
    for (int k = 0; k < nin; k++) {
        double lo = domain[2 * k], hi = domain[2 * k + 1];
        // eval() clamps each input to its Domain (a NaN bound never comes out of std::clamp); a NaN input switches
        // eval() to the unmerged sequence, so inputs are numbers here.
        if (std::isnan(lo) || std::isnan(hi)) st.push_back({-INFINITY, INFINITY, false});
        else st.push_back({std::min(lo, hi), std::max(lo, hi), false});
    }
    auto eval_all = [&](const AProg &a, std::vector<AV> &v, const std::vector<AV> &in) {
        v.resize(a.n.size());
        for (size_t i = 0; i < a.n.size(); i++) {
            if (a.n[i].op == Op::Slot) {
                const size_t s = size_t(a.n[i].k);
                v[i] = s < in.size() ? in[s] : AV{};
            } else {
                v[i] = av_fwd(a, i, v);
            }
        }
    };
    // v narrowed to the executions where cond == truth; false: no such execution
    auto branch = [&](const AProg &a, std::vector<AV> &v, bool truth) {
        Refiner R{a, v, int(4 * a.n.size() + 64)};
        if (a.cond_bool) R.narrow(a.cond, truth ? AV{1, 1, false} : AV{0, 0, false});
        for (size_t i = 0; i < a.n.size(); i++) {
            if (a.n[i].op != Op::Slot && a.n[i].op != Op::Const) v[i] = av_meet(av_fwd(a, i, v), v[i]);
            if (av_empty(v[i]) && !v[i].nan) return false;
        }
        return true;
    };
    auto sites_ok = [&](const std::vector<i32> &sites, const AProg &a, const std::vector<AV> &v) {
        for (i32 i : sites)
            if (v[size_t(a.n[size_t(i)].a)].nan || v[size_t(a.n[size_t(i)].b)].nan) return false;
        return true;
    };
    for (size_t u = 0; u < seq.size() && live; u++) {
        const u32 p = seq[u];
        const AProg &a = A[p];
        S.analysed++;
        if (a.unknown) {
            if (ok[p] && cand[p]) live--;
            ok[p] = 0;
        }
        eval_all(a, v0, st);
        bool good = !a.unknown;
        nst.clear();
        if (!a.has_if) {
            good = good && sites_ok(a.sites_then, a, v0);
            for (i32 x : a.t) nst.push_back(v0[size_t(x)]);
        } else {
            good = good && sites_ok(a.sites_pre, a, v0);
            vt = v0;
            vf = v0;
            const bool ft = branch(a, vt, true), ff = branch(a, vf, false);
            if (ft) good = good && sites_ok(a.sites_then, a, vt);
            if (ff) good = good && sites_ok(a.sites_else, a, vf);
            for (size_t k = 0; k < a.t.size(); k++) {
                if (ft && ff) nst.push_back(av_join(vt[size_t(a.t[k])], vf[size_t(a.e[k])]));
                else if (ft) nst.push_back(vt[size_t(a.t[k])]);
                else if (ff) nst.push_back(vf[size_t(a.e[k])]);
                else nst.push_back(av_join(v0[size_t(a.t[k])], v0[size_t(a.e[k])]));  // (imprecision) both refuted
            }
        }
        if (!good && ok[p]) {
            ok[p] = 0;
            if (cand[p]) live--;
        }
        st.swap(nst);
    }
    for (size_t p = 0; p < P; p++)
        if (cand[p] && ok[p] && rep[p] != p) S.merged++;
    if (!S.merged) return S;
    for (u32 &p : seq)
        if (cand[p] && ok[p] && rep[p] != p) p = rep[p], S.remapped++;
    return S;
}

}  // namespace

Result<std::unique_ptr<Type4>> compile_type4(Bytes code, int nin, int nout, const double *dom_in) {
    Parsed P;
    size_t i = 0;
    while (i < code.n && is_white(code.p[i])) i++;
    if (i >= code.n || code.p[i] != '{') return fail(Err::Syntax, "type 4: missing {");
    i++;
    if (code.n > 0xFFFFFFF0u) return fail(Err::Budget, "type 4: program too large");
    P.procs.emplace_back();  // the top level, parsed unit by unit below
    // Room for every token up front (address space only: pages are touched as items arrive), so a program of
    // millions of tokens is not copied, and its pages faulted in again, at each doubling.
    P.procs[0].reserve(code.n / 3 + 16);
    auto fn = std::make_unique<Type4>();
    fn->impl = std::make_unique<Type4::Impl>();
    fn->nin = nin;
    fn->nout = nout;
    for (int k = 0; k < 2 * std::min(nin, 8); k++) fn->domain[k] = dom_in ? dom_in[k] : (k % 2 ? INFINITY : -INFINITY);
    const double *domain = fn->domain;
    auto &I = *fn->impl;
    Graph g;
    Compiler C{g, P};
    {
        // div and idiv by a non-zero number literal keep a zero's sign as the only difference (±0 / c = ±0)
        bool sens = false;
        auto sens_word = [&](std::string_view w, std::string_view prev) {
            if (w == "div" || w == "idiv") {
                const std::string ps(prev);
                char *end = nullptr;
                const double v = std::strtod(ps.c_str(), &end);
                const bool num = end && *end == 0 && !ps.empty();
                return !(num && v != 0);
            }
            return w == "atan" || w == "exp";
        };
        static const bool slow_scan = getenv("PARROCHA_NOFASTSCAN") != nullptr;
        if (slow_scan) {
            std::string_view prev;  // the previous token, read as a number only before div / idiv
            for (size_t k = i; k < code.n && !sens;) {
                const u8 ch = code.p[k];
                if (is_white(ch) || ch == '{' || ch == '}') { k++; continue; }
                size_t e = k;
                while (e < code.n && !is_white(code.p[e]) && code.p[e] != '{' && code.p[e] != '}') e++;
                const std::string_view w(reinterpret_cast<const char *>(code.p) + k, e - k);
                sens = sens_word(w, prev);
                prev = w;
                k = e;
            }
        } else {
            // The same verdict without tokenizing megabytes: every token that can set it holds one of the byte
            // pairs "iv" (div, idiv), "an" (atan) or "xp" (exp). Blocks of 64 bytes are screened for those pairs
            // (vectorised); only the tokens around a hit are cut out and judged as above, with the token before.
            const u8 *p = code.p;
            const size_t n = code.n;
            auto dl = [&](u8 c) { return is_white(c) || c == '{' || c == '}'; };
            size_t done = i;  // tokens ending before this were judged
            for (size_t b = i; b + 1 < n && !sens; b += 64) {
                const size_t e = std::min(b + 64, n - 1);
                u8 acc = 0;
                for (size_t k = b; k < e; k++) {
                    const u8 c = p[k], d = p[k + 1];
                    acc |= u8((c == 'i') & (d == 'v')) | u8((c == 'a') & (d == 'n')) | u8((c == 'x') & (d == 'p'));
                }
                if (!acc) continue;
                for (size_t k = b; k < e && !sens; k++) {
                    const u8 c = p[k], d = p[k + 1];
                    if (!((c == 'i' && d == 'v') || (c == 'a' && d == 'n') || (c == 'x' && d == 'p'))) continue;
                    if (k < done) continue;
                    size_t ts = k, te = k + 1;
                    while (ts > i && !dl(p[ts - 1])) ts--;
                    while (te < n && !dl(p[te])) te++;
                    size_t ps = ts;  // the previous token: [ps, pe)
                    while (ps > i && dl(p[ps - 1])) ps--;
                    const size_t pe = ps;
                    while (ps > i && !dl(p[ps - 1])) ps--;
                    sens = sens_word(std::string_view(reinterpret_cast<const char *>(p) + ts, te - ts),
                                     std::string_view(reinterpret_cast<const char *>(p) + ps, pe - ps));
                    done = te;
                }
            }
        }
        C.zero_sign_free = !sens;
    }
    // Cut the top level into units ending at each if/ifelse.
    size_t depth = size_t(nin);
    std::unordered_map<std::string, u32> prog_of;  // signature → program
    std::vector<UnitRoots> roots;                  // per program, for the NaN-blind merge
    std::unordered_map<u64, u16> pool;
    std::vector<double> pool_vals;
    // A unit's program and output depth depend only on its source text and the depth it starts at (node ids
    // are canonical): a unit whose text repeats one seen at the same depth (a loop unrolled into thousands of
    // copies) takes that unit's program without parsing it or the symbolic run. The next bytes are compared
    // with the recent distinct unit texts; a unit ends with its if/ifelse token, so a match must be followed
    // by a delimiter, as the tokenizer would end the token there.
    struct Seen { size_t depth, out_depth; u32 pid; };
    std::unordered_map<std::string_view, std::vector<Seen>> by_text;
    struct Recent { std::string_view t; const std::vector<Seen> *seen; };  // seen: by_text[t] (nodes are stable)
    std::vector<Recent> recent;  // distinct unit texts ending in if/ifelse, most recent first (<= 8)
    auto remember = [&](std::string_view text) {
        for (const Recent &x : recent)
            if (x.t == text) return;
        recent.insert(recent.begin(), Recent{text, &by_text[text]});
        if (recent.size() > 8) recent.pop_back();
    };
    auto delim = [&](size_t k) {
        if (k >= code.n) return true;
        const u8 c = code.p[k];
        return is_white(c) || c == '{' || c == '}' || c == '%';
    };
    auto apply = [&](const Seen &sn) {
        const Program &pr = I.programs[sn.pid];
        I.seq.push_back(sn.pid);
        I.max_regs = std::max(I.max_regs, pr.nregs);
        I.max_depth = std::max<u16>(I.max_depth, std::max<u16>(pr.din, u16(sn.out_depth)));
        depth = sn.out_depth;
    };
    bool closed = false;
    while (!closed) {
        bool hit = false;
        for (size_t r = 0; r < recent.size() && !hit; r++) {
            const std::string_view t = recent[r].t;
            if (code.n - i < t.size() || std::memcmp(code.p + i, t.data(), t.size()) != 0 || !delim(i + t.size())) continue;
            for (const Seen &x : *recent[r].seen)
                if (x.depth == depth) {
                    apply(x);
                    i += t.size();
                    if (r) std::rotate(recent.begin(), recent.begin() + i64(r), recent.begin() + i64(r) + 1);
                    hit = true;
                    break;
                }
        }
        if (hit) continue;
        const size_t i0 = i, from = P.procs[0].size();
        TRYV(parse_proc(code, i, P, 0, true, &closed));
        const auto &items = P.procs[0];
        const size_t end = items.size();
        if (end == from) break;
        const bool has_if = items[end - 1].kind == Item::If || items[end - 1].kind == Item::IfElse;
        const size_t to = has_if ? end - 1 : end;
        const std::string_view text(reinterpret_cast<const char *>(code.p + i0), (has_if ? items[end - 1].end : i) - i0);
        if (has_if) {
            if (auto it = by_text.find(text); it != by_text.end()) {
                const Seen *sn = nullptr;
                for (const Seen &x : it->second)
                    if (x.depth == depth) sn = &x;
                if (sn) {
                    apply(*sn);
                    remember(text);
                    continue;
                }
            }
        }
        const size_t depth_in = depth;
        // Symbolic run on slots.
        std::vector<u32> st;
        for (size_t s = 0; s < depth; s++) st.push_back(g.slot(int(s)));
        u32 cond = 0;
        std::vector<u32> t, e;
        TRYV(C.run(0, st, from, to));
        if (has_if) {
            if (st.empty()) return fail(Err::Syntax, "type 4: stack underflow");
            cond = st.back();
            st.pop_back();
            t = st;
            e = st;
            TRYV(C.run(items[to].p1, t));
            if (items[to].kind == Item::IfElse) TRYV(C.run(items[to].p2, e));
            if (t.size() != e.size()) return fail(Err::Unsupported, "type 4: branches change depth differently");
        } else {
            t = st;
        }
        // Signature: node ids are canonical across units (hash-consed with slot leaves).
        std::string sig;
        auto put = [&](u32 v) { sig.append(reinterpret_cast<const char *>(&v), 4); };
        put(u32(depth));
        put(has_if);
        put(cond);
        put(u32(t.size()));
        for (u32 v : t) put(v);
        if (has_if) for (u32 v : e) put(v);
        auto it = prog_of.find(sig);
        u32 pid;
        if (it != prog_of.end()) {
            pid = it->second;
        } else {
            Program pr;
            pr.din = u16(depth);
            pr.has_if = has_if;
            Gen gen{g, pr, {}, {}, u16(depth), &pool, &pool_vals};
            for (size_t s = 0; s < depth; s++) gen.reg_of[g.slot(int(s))] = u16(s);
            if (has_if && !g.is_const(cond)) {
                gen.emit({cond}, pr.pre, {});
                pr.cond = gen.reg(cond);
                auto after_pre = gen.reg_of;  // else may only rely on values computed by pre
                gen.emit(t, pr.then_, {cond});
                for (u32 v : t) pr.out_then.push_back(gen.reg(v));
                gen.reg_of = std::move(after_pre);
                // then's outputs keep their registers: they are not in the free list, so else cannot clobber them
                gen.emit(e, pr.else_, {cond});
                for (u32 v : e) pr.out_else.push_back(gen.reg(v));
                pr.identity_on_false = e.size() == depth;
                for (size_t s = 0; pr.identity_on_false && s < e.size(); s++)
                    if (e[s] != g.slot(int(s))) pr.identity_on_false = false;
                if (pr.identity_on_false && t.size() == depth && depth > 0 && depth < 63) {
                    pr.brent = true;
                    for (size_t c = 0; c < depth; c++) {
                        u64 bit = u64(1) << c;
                        const Node &tn = g.nodes[t[c]];
                        bool counting = tn.op == Op::Add && g.deps[t[c]] == bit &&
                                        ((g.nodes[tn.a].op == Op::Slot && g.nodes[tn.b].op == Op::Const) ||
                                         (g.nodes[tn.b].op == Op::Slot && g.nodes[tn.a].op == Op::Const));
                        double k = 0;
                        if (counting) {
                            k = g.nodes[tn.a].op == Op::Const ? g.nodes[tn.a].k : g.nodes[tn.b].k;
                            counting = k == std::trunc(k) && std::fabs(k) < 1e6;
                        }
                        bool read = (g.deps[cond] & bit) != 0;
                        for (size_t o = 0; o < depth && !read; o++)
                            if (o != c && (g.deps[t[o]] & bit)) read = true;
                        if (read) continue;
                        if (counting) {
                            pr.counters |= bit;
                            pr.count_k.resize(depth, 0.0);
                            pr.count_k[c] = k;
                        }
                        else if (t[c] == g.slot(int(c))) pr.passive |= bit;
                    }
                }
                pr.dep_cond = g.deps[cond];
                for (size_t o = 0; o < t.size(); o++) pr.dep_out.push_back(g.deps[t[o]] | (o < e.size() ? g.deps[e[o]] : ~u64(0)));
                if (t.size() == depth)
                    for (size_t c = 0; c < depth && c < 63; c++)
                        if (t[c] == g.slot(int(c))) pr.keep |= u64(1) << c;
            } else {
                std::vector<u32> outs = has_if ? (g.nodes[cond].k != 0 ? t : e) : t;
                pr.has_if = false;
                gen.emit(outs, pr.then_, {});
                for (u32 v : outs) pr.out_then.push_back(gen.reg(v));
                for (u32 v : outs) pr.dep_out.push_back(g.deps[v]);
            }
            {
                UnitRoots ur;
                ur.din = u32(depth);
                if (has_if && !g.is_const(cond)) ur.has_if = true, ur.cond = cond, ur.t = t, ur.e = e;
                else ur.t = has_if ? (g.nodes[cond].k != 0 ? t : e) : t;
                roots.push_back(std::move(ur));
            }
            pr.nregs = gen.next;
            if (pr.nregs > 4000 || pool_vals.size() > 16000) return fail(Err::Budget, "type 4: too many registers");
            pid = u32(I.programs.size());
            I.programs.push_back(std::move(pr));
            prog_of.emplace(std::move(sig), pid);
        }
        const Program &pr = I.programs[pid];
        I.seq.push_back(pid);
        I.max_regs = std::max(I.max_regs, pr.nregs);
        I.max_depth = std::max<u16>(I.max_depth, std::max<u16>(pr.din, u16(t.size())));
        depth = t.size();
        if (depth > 1000) return fail(Err::Budget, "type 4: stack too deep");
        if (has_if) {
            by_text[text].push_back({depth_in, depth, pid});
            remember(text);
        }
        // Keep the graph from growing without bound across distinct units.
        if (g.nodes.size() > (1u << 24)) return fail(Err::Budget, "type 4: program too large");
        if (!has_if) break;
    }
    if (depth != size_t(nout)) return fail(Err::Syntax, "type 4: wrong number of outputs");
    // NaN-blind merge (see nan_merge): before run_end and everything that reads the sequence.
    std::vector<u32> seq_unmerged;
    {
        static const bool no_merge = getenv("PARROCHA_NONANMERGE") != nullptr;
        if (!no_merge) {
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<u32> seq = I.seq;
            const NanMergeStats ms = nan_merge(g, roots, seq, nin, domain);
            if (ms.remapped) seq_unmerged = std::exchange(I.seq, std::move(seq));
            if (getenv("PARROCHA_TRAZA") && ms.ran)
                fprintf(stderr, "type4 nan-merge: %zu classes, %zu programs merged, %zu units remapped (%zu analysed), %.4fs\n",
                        ms.classes, ms.merged, ms.remapped, ms.analysed,
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
    }
    roots = {};
    // Constant pool lives after the largest register file.
    // Only constants read as registers get a pool row (LANES doubles each): immediates (bimm, ModK) do not.
    std::vector<i32> pool_map(pool_vals.size(), -1);
    std::vector<double> pool_used;
    auto use = [&](u16 r) {
        if (!(r & CONST_FLAG)) return;
        i32 &m = pool_map[r & ~CONST_FLAG];
        if (m < 0) { m = i32(pool_used.size()); pool_used.push_back(pool_vals[r & ~CONST_FLAG]); }
    };
    for (const Program &pr : I.programs) {
        for (auto *sec : {&pr.pre, &pr.then_, &pr.else_})
            for (const Instr &in : *sec) {
                int ar = in.op == Op::Select ? 3 : (in.op >= Op::Add ? 2 : 1);
                if (in.op == Op::Const) continue;
                if (ar >= 1) use(in.a);
                if (ar >= 2 && !in.bimm && in.op != Op::ModK) use(in.b);
                if (ar >= 3) use(in.c);
            }
        use(pr.cond);
        for (u16 r : pr.out_then) use(r);
        for (u16 r : pr.out_else) use(r);
    }
    auto remap = [&](u16 &r) {
        if (!(r & CONST_FLAG)) return;
        i32 m = pool_map[r & ~CONST_FLAG];
        r = m >= 0 ? u16(I.max_regs + u32(m)) : 0;  // unused: never read
    };
    for (Program &pr : I.programs) {
        for (auto *sec : {&pr.pre, &pr.then_, &pr.else_})
            for (Instr &in : *sec) { remap(in.a); remap(in.b); remap(in.c); }
        remap(pr.cond);
        for (u16 &r : pr.out_then) remap(r);
        for (u16 &r : pr.out_else) remap(r);
    }
    I.consts = std::move(pool_used);
    // Peephole: adjacent instructions chained through one register (the second reads and overwrites it, so the
    // intermediate has no other reader) fuse into one lane pass. Same operations, same rounding.
    static const bool no_fuse = getenv("PARROCHA_NOFUSE") != nullptr;
    size_t fused = 0;
    if (!no_fuse)
        for (Program &pr : I.programs)
            for (auto *sec : {&pr.pre, &pr.then_, &pr.else_}) {
                std::vector<Instr> outv;
                outv.reserve(sec->size());
                for (size_t i = 0; i < sec->size(); i++) {
                    const Instr &x = (*sec)[i];
                    if (i + 1 < sec->size()) {
                        const Instr &y = (*sec)[i + 1];
                        if (x.op == Op::Mul && !x.bimm && y.op == Op::Add && y.bimm && y.a == x.dst && y.dst == x.dst) {
                            Instr f = x;
                            f.op = Op::MulAddK;
                            f.kb = y.kb;
                            outv.push_back(f);
                            i++;
                            fused++;
                            continue;
                        }
                        if (x.op == Op::Add && y.op == Op::ModK && y.a == x.dst && y.dst == x.dst) {
                            Instr f = x;
                            f.op = Op::AddModK;
                            f.k = y.k;
                            outv.push_back(f);
                            i++;
                            fused++;
                            continue;
                        }
                    }
                    outv.push_back(x);
                }
                *sec = std::move(outv);
            }
    if (getenv("PARROCHA_TRAZA") && fused) fprintf(stderr, "type4: %zu fused pairs\n", fused);
    // Integer lowering (straight single-unit programs): forward interval analysis per register; instructions
    // whose operands are integers and whose results (and intermediates) stay inside int32 (|v| < 2^24 for mod,
    // which uses a float quotient) run on the integer register file, 8 lanes per AVX2 op instead of 4. Exact:
    // the double path computes the same integers.
    static const bool no_int = getenv("PARROCHA_NOINT") != nullptr;
    if (!no_int && I.programs.size() == 1 && I.seq.size() == 1 && !I.programs[0].has_if) {
        Program &pr = I.programs[0];
        struct RS { double lo = -INFINITY, hi = INFINITY; bool integral = false; u8 loc = 1; };  // loc: 1 D, 2 I
        std::vector<RS> st(size_t(I.max_regs) + I.consts.size());
        for (size_t c = 0; c < I.consts.size(); c++) {
            double k = I.consts[c];
            st[I.max_regs + c] = {k, k, k == std::trunc(k), 1};
        }
        for (u16 k = 0; k < pr.din && k < 8; k++) st[k] = {domain[2 * k], domain[2 * k + 1], false, 1};
        const double I31 = 2147483647.0, M24 = 16777215.0;
        auto fits = [&](double lo, double hi, double lim) { return lo >= -lim && hi <= lim; };
        std::vector<Instr> outv;
        size_t nint = 0;
        auto as_int = [&](u16 r) {  // make RI[r] valid
            if (st[r].loc & 2) return;
            Instr c{Op::ICvi, r, r, 0, 0, 0};
            outv.push_back(c);
            st[r].loc |= 2;
        };
        auto as_dbl = [&](u16 r) {
            if (st[r].loc & 1) return;
            Instr c{Op::IToD, r, r, 0, 0, 0};
            outv.push_back(c);
            st[r].loc |= 1;
        };
        auto int_ok = [&](u16 r) { return st[r].integral && fits(st[r].lo, st[r].hi, I31); };
        for (const Instr &x : pr.then_) {
            int ar = x.op == Op::Select ? 3 : (x.op >= Op::Add ? 2 : 1);
            if (x.op == Op::Const) ar = 0;
            bool b_reg = ar >= 2 && !x.bimm && x.op != Op::ModK;
            RS A = ar >= 1 ? st[x.a] : RS{}, Bv = b_reg ? st[x.b] : RS{x.kb, x.kb, x.kb == std::trunc(x.kb), 1};
            RS res;  // double-semantics result range
            Op iop = Op::Slot;
            bool nonneg_mod = false;
            bool ints = ar >= 1 && int_ok(x.a) && (!(ar >= 2) || x.op == Op::ModK || (Bv.integral && fits(Bv.lo, Bv.hi, I31)));
            auto mulr = [](const RS &p, const RS &q) {
                double c[4] = {p.lo * q.lo, p.lo * q.hi, p.hi * q.lo, p.hi * q.hi};
                RS r; r.lo = std::fmin(std::fmin(c[0], c[1]), std::fmin(c[2], c[3]));
                r.hi = std::fmax(std::fmax(c[0], c[1]), std::fmax(c[2], c[3]));
                if (std::isnan(r.lo) || std::isnan(r.hi)) r.lo = -INFINITY, r.hi = INFINITY;
                r.integral = p.integral && q.integral; return r;
            };
            auto modr = [&](const RS &v, double K) {
                RS r; r.integral = true;
                r.lo = v.lo >= 0 ? 0 : -(K - 1); r.hi = v.hi <= 0 ? 0 : K - 1;
                return r;
            };
            switch (x.op) {
            case Op::Const: res = {x.k, x.k, x.k == std::trunc(x.k), 1}; break;
            case Op::Cvi:
                res = {std::trunc(A.lo), std::trunc(A.hi), true, 1};
                if (!std::isfinite(A.lo) || !std::isfinite(A.hi)) res = RS{-INFINITY, INFINITY, true, 1};
                if (fits(A.lo, A.hi, I31)) iop = Op::ICvi;
                break;
            case Op::Add: res = {A.lo + Bv.lo, A.hi + Bv.hi, A.integral && Bv.integral, 1}; if (ints) iop = Op::IAdd; break;
            case Op::Sub: res = {A.lo - Bv.hi, A.hi - Bv.lo, A.integral && Bv.integral, 1}; if (ints) iop = Op::ISub; break;
            case Op::Mul: res = mulr(A, Bv); if (ints) iop = Op::IMul; break;
            case Op::Neg: res = {-A.hi, -A.lo, A.integral, 1}; if (ints) iop = Op::INeg; break;
            case Op::MulAddK: {
                RS p = mulr(A, st[x.b]);
                ints = ints && st[x.b].integral && fits(st[x.b].lo, st[x.b].hi, I31) && fits(p.lo, p.hi, I31) && x.kb == std::trunc(x.kb);
                res = {p.lo + x.kb, p.hi + x.kb, p.integral && x.kb == std::trunc(x.kb), 1};
                if (ints) iop = Op::IMulAddK;
                break;
            }
            case Op::ModK:
                res = modr({std::trunc(A.lo), std::trunc(A.hi), true, 1}, x.k);
                if (ints && fits(A.lo, A.hi, M24)) iop = Op::IModK;
                nonneg_mod = A.lo >= 0 && x.k >= 16;
                break;
            case Op::AddModK: {
                RS v{A.lo + Bv.lo, A.hi + Bv.hi, true, 1};
                res = modr(v, x.k);
                if (ints && fits(v.lo, v.hi, M24)) iop = Op::IAddModK;
                nonneg_mod = v.lo >= 0 && x.k >= 16;
                break;
            }
            default: res = RS{}; break;
            }
            if (!std::isfinite(res.lo) || !std::isfinite(res.hi)) { res.lo = -INFINITY; res.hi = INFINITY; }
            if (iop != Op::Slot && !fits(res.lo, res.hi, I31)) iop = Op::Slot;
            if (iop != Op::Slot) {
                if (iop != Op::ICvi) { as_int(x.a); if (b_reg || x.op == Op::MulAddK) as_int(x.b); }
                else as_dbl(x.a);
                Instr y = x;
                y.op = iop;
                y.nonneg = nonneg_mod && (iop == Op::IModK || iop == Op::IAddModK);
                outv.push_back(y);
                res.loc = 2;
                nint++;
            } else {
                if (ar >= 1) as_dbl(x.a);
                if (b_reg || x.op == Op::MulAddK) as_dbl(x.b);
                if (ar >= 3) as_dbl(x.c);
                outv.push_back(x);
                res.loc = 1;
            }
            st[x.dst] = res;
        }
        for (u16 r : pr.out_then) as_dbl(r);
        // Peephole: t = a·b + kb (IMulAddK) followed by d = (c + t) mod k (IAddModK into the same register, so t is
        // dead) becomes one instruction: half the dispatch and half the instruction stream, no store/reload of t.
        static const bool nofuse3 = getenv("PARROCHA_NOFUSE3") != nullptr;
        if (nint > 0 && !nofuse3) {
            std::vector<Instr> f;
            f.reserve(outv.size());
            size_t nf = 0;
            for (size_t i = 0; i < outv.size(); i++) {
                const Instr &x = outv[i];
                if (i + 1 < outv.size() && x.op == Op::IMulAddK) {
                    const Instr &y = outv[i + 1];
                    if (y.op == Op::IAddModK && !y.bimm && y.dst == x.dst && ((y.a == x.dst) != (y.b == x.dst))) {
                        Instr z = y;
                        z.op = Op::IMulAddAddModK;
                        z.a = x.a; z.b = x.b; z.c = y.a == x.dst ? y.b : y.a;
                        z.kb = x.kb;
                        f.push_back(z);
                        i++; nf++;
                        continue;
                    }
                }
                f.push_back(x);
            }
            if (nf) {
                outv = std::move(f);
                if (getenv("PARROCHA_TRAZA")) fprintf(stderr, "type4: %zu multiply-add-mod triples fused\n", nf);
            }
        }
        // Runs of IMulAddAddModK with one small odd modulus become one IModChain (int16 Montgomery lanes).
        static const bool nochain = getenv("PARROCHA_NOMODCHAIN") != nullptr;
        // x86: the chain also takes linear steps t = a·m; t = t + k; d = (c + t) mod p (m, k constants) and leaves
        // most sums unreduced (see chain_bounds).
#if PARROCHA_AVX2
        static const bool lazy = getenv("PARROCHA_NOLAZYCHAIN") == nullptr;
#else
        constexpr bool lazy = false;
#endif
        if (nint > 0 && !nochain) {
            auto build = [](i32 p) -> std::unique_ptr<ModChain> {
                if (p < 3 || p > 16381 || !(p & 1)) return nullptr;
                auto C = std::make_unique<ModChain>();
                C->p = p;
                u16 inv = 1;
                for (int it = 0; it < 5; it++) inv = u16(u32(inv) * u32(u16(2 - u16(u32(p) * inv))));  // u32: u16·u16 promotes to int and may overflow
                if (u16(u32(p) * inv) != 1) return nullptr;
                C->qinv = i16(inv);
                int sh = 0;
                while (sh < 15 && std::llround(std::ldexp(1.0, 16 + sh + 1) / p) <= 32767) sh++;
                if (sh < 1) return nullptr;
                C->sh = sh;
                C->V = i16(std::llround(std::ldexp(1.0, 16 + sh) / p));
                C->r_mod = (i64(1) << 16) % p;
                // 2^-16 mod p by extended Euclid
                i64 a0 = C->r_mod, m0 = p, x0 = 1, x1 = 0;
                while (m0) { i64 q = a0 / m0, t = a0 - q * m0; a0 = m0; m0 = t; t = x0 - q * x1; x0 = x1; x1 = t; }
                if (a0 != 1) return nullptr;
                C->rinv = ((x0 % p) + p) % p;
                // Certify: inputs of the reduction are sums r + K + c with |r| < p, |K| <= p/2, |c| <= red_max.
                const i32 half = p / 2;
                i32 red_max = half + 1;
                for (int pass = 0; pass < 4; pass++) {
                    const i32 smax = (p - 1) + half + red_max;
                    if (smax > 32767) return nullptr;
                    i32 worst = 0;
                    for (i32 sv = -smax; sv <= smax; sv++) {
                        const i16 x = i16(sv);
                        const i16 h = i16((i32(x) * C->V) >> 16);
                        const i16 q = i16((h + (1 << (sh - 1))) >> sh);
                        const i32 r = i32(i16(x - i16(i32(q) * p)));
                        if (r != sv - q * p) return nullptr;  // wrapped
                        worst = std::max(worst, std::abs(r));
                    }
                    if (worst <= red_max) break;
                    red_max = worst;
                    if (pass == 3) return nullptr;
                }
                if (double(red_max) * red_max >= double(p) * 32768.0) return nullptr;
                return C;
            };
            std::vector<Instr> f;
            f.reserve(outv.size());
            size_t nchains = 0, nsteps = 0;
            // Instructions forming the chain step at k with modulus p: 1 (IMulAddAddModK), 3 (the linear triple, x86)
            // or 0 (none). Every dividend is proven >= 0, so the canonical residue is the instruction's result.
            auto step_len = [&](size_t k, double p) -> size_t {
                const Instr &y = outv[k];
                auto small = [](double v) { return v == std::trunc(v) && std::fabs(v) < 1e9; };
                if (y.op == Op::IMulAddAddModK) return y.nonneg && y.k == p && small(y.kb) ? 1 : 0;
                if (!lazy || y.op != Op::IMul || !y.bimm || k + 2 >= outv.size()) return 0;
                const Instr &ad = outv[k + 1], &md = outv[k + 2];
                const u16 t = y.dst;
                const bool ok = ad.op == Op::IAdd && ad.bimm && ad.a == t && ad.dst == t && md.op == Op::IAddModK &&
                                !md.bimm && md.nonneg && md.k == p && md.dst == t && (md.a == t) != (md.b == t) &&
                                small(y.kb) && small(ad.kb);
                return ok ? 3 : 0;
            };
            for (size_t i = 0; i < outv.size();) {
                const Instr &x = outv[i];
                double pk = x.op == Op::IMulAddAddModK ? x.k : (lazy && x.op == Op::IMul && i + 2 < outv.size()) ? outv[i + 2].k : 0;
                size_t j = i, nst = 0;
                if (pk == std::trunc(pk) && std::fabs(pk) < 1e6)
                    for (size_t len; j < outv.size() && (len = step_len(j, pk)) > 0; j += len) nst++;
                std::unique_ptr<ModChain> C;
                if (nst >= 16) C = build(i32(pk));
                if (C) {
                    std::vector<int> loc(65536, -1);
                    bool fits = true;
                    auto L = [&](u16 r, bool write) -> u8 {
                        if (loc[r] < 0) {
                            if (C->regs.size() >= 32) { fits = false; return 0; }
                            loc[r] = int(C->regs.size());
                            C->regs.push_back(r);
                            C->in.push_back(!write);
                            C->out.push_back(0);
                        }
                        if (write) C->out[size_t(loc[r])] = 1;
                        return u8(loc[r]);
                    };
                    const i64 p = C->p;
                    auto mont_const = [&](double v) {  // v·2^16 mod p, centred
                        i64 km = ((i64(v) % p) + p) % p * C->r_mod % p;
                        if (km > p / 2) km -= p;
                        return i16(km);
                    };
                    for (size_t k = i; k < j && fits;) {
                        const Instr &y = outv[k];
                        ModChain::Step st;
                        if (y.op == Op::IMulAddAddModK) {
                            st.a = L(y.a, false); st.b = L(y.b, false); st.c = L(y.c, false); st.d = L(y.dst, true);
                            st.K = mont_const(y.kb);
                            if (lazy && st.a == st.b) st.kind = 2;
                            k++;
                        } else {
                            const Instr &ad = outv[k + 1], &md = outv[k + 2];
                            const u16 t = y.dst, other = md.a == t ? md.b : md.a;
                            st.a = L(y.a, false); st.b = st.a; st.c = L(other, false); st.d = L(t, true);
                            st.K = mont_const(ad.kb);
                            st.kind = 1;
                            st.C = mont_const(y.kb);
                            st.CQ = i16(u16(u32(u16(st.C)) * u32(u16(C->qinv))));
                            k += 3;
                        }
                        C->steps.push_back(st);
                    }
                    static const bool nooff = getenv("PARROCHA_NOCHAINOFF") != nullptr;
                    if (fits && lazy && !nooff) chain_offsets(*C);
                    if (fits && lazy && !chain_bounds(*C)) fits = false;
                    if (fits) {
                        Instr z{};
                        z.op = Op::IModChain;
                        z.dst = x.dst; z.a = x.a; z.b = x.b; z.c = x.c;
                        z.k = pk;
                        z.chain = C.get();
                        if (C->block) pr.exec_block = std::max(pr.exec_block, C->block);
                        I.chains.push_back(std::move(C));
                        f.push_back(z);
                        nchains++;
                        nsteps += nst;
                        i = j;
                        continue;
                    }
                }
                for (size_t k = i; k < std::max(j, i + 1); k++) f.push_back(outv[k]);
                i = std::max(j, i + 1);
            }
            if (nchains) {
                outv = std::move(f);
                if (getenv("PARROCHA_TRAZA")) fprintf(stderr, "type4: %zu mod chains (%zu steps) in int16 Montgomery form\n", nchains, nsteps);
            }
        }
        if (nint > 0) {
            pr.then_ = std::move(outv);
            I.has_int = true;
        }
        if (getenv("PARROCHA_TRAZA")) fprintf(stderr, "type4: %zu instructions in int32\n", nint);
    }

    for (Program &pr : I.programs) {
        if (pr.dep_out.empty()) continue;
        u64 d = pr.has_if ? pr.dep_cond : 0;
        for (u64 x : pr.dep_out) d |= x;
        if (d && !(d & (d - 1)) && d != (u64(1) << 63)) pr.memo_slot = std::countr_zero(d);
    }
    jit_programs(I);
    plan_skip(I);
    plan_mandel(I);
    plan_trap(I);
    if (getenv("PARROCHA_DUMP4")) {
        for (size_t q = 0; q < I.programs.size(); q++) {
            const Program &pr = I.programs[q];
            fprintf(stderr, "program %zu: din %u cond r%u out_then", q, pr.din, pr.cond);
            for (u16 o : pr.out_then) fprintf(stderr, " r%u", o);
            fprintf(stderr, "\n");
            const char *names[] = {"pre", "then", "else"};
            int s = 0;
            for (auto *sec : {&pr.pre, &pr.then_, &pr.else_}) {
                for (size_t i = 0; i < sec->size() && i < 48; i++) {
                    const Instr &in = (*sec)[i];
                    fprintf(stderr, "  %s %zu: op %d dst %u a %u b %u c %u k %g bimm %d kb %g\n", names[s], i, int(in.op), in.dst,
                            in.a, in.b, in.c, in.k, in.bimm, in.kb);
                }
                s++;
            }
        }
    }
    if (getenv("PARROCHA_TRAZA")) {
        size_t hist[64] = {}, total = 0;
        for (const Program &pr : I.programs)
            for (auto *sec : {&pr.pre, &pr.then_, &pr.else_})
                for (const Instr &in : *sec) { hist[size_t(in.op) & 63]++; total++; }
        fprintf(stderr, "type4 programs: %zu instrs, max_regs %u, consts %zu; by op:", total, I.max_regs, I.consts.size());
        for (int o = 0; o < 64; o++) if (hist[o]) fprintf(stderr, " %d:%zu", o, hist[o]);
        fprintf(stderr, "\n");
        for (size_t q = 0; q < I.programs.size(); q++) {
            fprintf(stderr, "  program %zu: din %u if %d idfalse %d brent %d counters %llx out %zu\n", q, I.programs[q].din,
                    I.programs[q].has_if, I.programs[q].identity_on_false, I.programs[q].brent,
                    (unsigned long long)I.programs[q].counters, I.programs[q].out_then.size());
            if (getenv("PARROCHA_TRAZA_PROG")) {
                const Program &pq = I.programs[q];
                auto dump = [&](const char *nm, const std::vector<Instr> &v) {
                    for (const Instr &x : v)
                        fprintf(stderr, "    %s op%d d%u a%u b%u c%u k%g%s%g\n", nm, int(x.op), x.dst, x.a, x.b, x.c, x.k,
                                x.bimm ? " kb=" : " ", x.kb);
                };
                dump("pre", pq.pre); dump("then", pq.then_); dump("else", pq.else_);
                fprintf(stderr, "    cond r%u out_then", pq.cond);
                for (u16 r : pq.out_then) fprintf(stderr, " r%u", r);
                fprintf(stderr, "\n");
            }
        }
    }
    I.run_end.resize(I.seq.size());
    for (size_t k = I.seq.size(); k-- > 0;)
        I.run_end[k] = (k + 1 < I.seq.size() && I.seq[k + 1] == I.seq[k]) ? I.run_end[k + 1] : u32(k + 1);
    plan_live(I, nout);
    if (getenv("PARROCHA_TRAZA")) {
        fprintf(stderr, "  runs:");
        int shown = 0;
        for (size_t k = 0, lim = getenv("PARROCHA_TRAZA_RUNS") ? size_t(atoi(getenv("PARROCHA_TRAZA_RUNS"))) : 12; k < I.seq.size() && size_t(shown) < lim; k = I.run_end[k], shown++)
            fprintf(stderr, " [p%u x%zu]", I.seq[k], size_t(I.run_end[k] - k));
        fprintf(stderr, "\n");
    }
    if (!seq_unmerged.empty()) {
        auto u = std::make_unique<Type4::Impl>();
        u->programs = I.programs;  // kernels and chains stay owned by I
        u->seq = std::move(seq_unmerged);
        u->run_end.resize(u->seq.size());
        for (size_t k = u->seq.size(); k-- > 0;)
            u->run_end[k] = (k + 1 < u->seq.size() && u->seq[k + 1] == u->seq[k]) ? u->run_end[k + 1] : u32(k + 1);
        u->max_regs = I.max_regs;
        u->max_depth = I.max_depth;
        u->consts = I.consts;
        u->has_int = I.has_int;
        plan_live(*u, nout);
        I.unmerged = std::move(u);
    }
    return fn;
}

namespace {


// Vectorisable sin/cos of degrees, for lanes. deg(): exact fmod by 360 (|x| < 2^52) then the same radian
// conversion as the scalar path. Kernels: fdlibm __kernel_sin/__kernel_cos after a two-step Cody–Waite
// reduction by π/2 (|rad| < 2π here); results within 1 ulp of libm.
inline double deg_lane(double x) {
    double q = std::trunc(x * (1.0 / 360.0));
    double r = x - q * 360.0;
    // Bitwise masks, no short-circuit: keeps the lane loop if-converted and vectorised.
    const bool pos = x >= 0, neg = !pos;
    r = (pos & (r < 0)) ? r + 360.0 : r;
    r = (pos & (r >= 360.0)) ? r - 360.0 : r;
    r = (neg & (r > 0)) ? r - 360.0 : r;
    r = (neg & (r <= -360.0)) ? r + 360.0 : r;
    return r * (3.14159265358979323846 / 180.0);
}
template <bool want_cos>
inline double sincos_lane(double x) {
    constexpr double pio2_1 = 1.57079632673412561417e+00, pio2_2 = 6.07710050630396597660e-11,
                     pio2_2t = 2.02226624879595063154e-21, invpio2 = 6.36619772367581382433e-01;
    // Round to nearest even via 1.5·2^52 (same as nearbyint here: |x·2/π| < 2^51 after the degree reduction).
    constexpr double RND = 6755399441055744.0;
    double q = (x * invpio2 + RND) - RND;
    double t = x - q * pio2_1;
    double w = q * pio2_2;
    double t2 = t - w;
    w = q * pio2_2t - ((t - t2) - w);
    double y0 = t2 - w, y1 = (t2 - y0) - w;
    double z = y0 * y0;
    // sin kernel
    constexpr double S1 = -1.66666666666666324348e-01, S2 = 8.33333333332248946124e-03,
                     S3 = -1.98412698298579493134e-04, S4 = 2.75573137070700676789e-06,
                     S5 = -2.50507602534068634195e-08, S6 = 1.58969099521155010221e-10;
    double v = z * y0;
    double rs = S2 + z * (S3 + z * (S4 + z * (S5 + z * S6)));
    double sn = y0 - ((z * (0.5 * y1 - v * rs) - y1) - v * S1);
    // cos kernel
    constexpr double C1 = 4.16666666666666019037e-02, C2 = -1.38888888888741095749e-03,
                     C3 = 2.48015872894767294178e-05, C4 = -2.75573143513906633035e-07,
                     C5 = 2.08757232129817482790e-09, C6 = -1.13596475577881948265e-11;
    double rc = z * (C1 + z * (C2 + z * (C3 + z * (C4 + z * (C5 + z * C6)))));
    double hz = 0.5 * z, ww = 1.0 - hz;
    double cs = ww + (((1.0 - ww) - hz) + (z * rc - y0 * y1));
    double qm = q - 4.0 * std::floor(q * 0.25);  // quadrant 0..3
    if constexpr (want_cos) qm = qm + 1.0 >= 4.0 ? qm - 3.0 : qm + 1.0;
    // Quadrant select without nested branches (if-converted, so the lane loop vectorises): 0 sn, 1 cs, 2 −sn, 3 −cs.
    const bool odd = (qm == 1.0) | (qm == 3.0);
    const double sc = odd ? cs : sn;
    return qm >= 2.0 ? -sc : sc;
}

// Both sincos_lane<false>(x) and sincos_lane<true>(x) from one reduction (the same values).
inline void sincos_pair(double x, double &sn_out, double &cs_out) {
    constexpr double pio2_1 = 1.57079632673412561417e+00, pio2_2 = 6.07710050630396597660e-11,
                     pio2_2t = 2.02226624879595063154e-21, invpio2 = 6.36619772367581382433e-01;
    constexpr double RND = 6755399441055744.0;
    double q = (x * invpio2 + RND) - RND;
    double t = x - q * pio2_1;
    double w = q * pio2_2;
    double t2 = t - w;
    w = q * pio2_2t - ((t - t2) - w);
    double y0 = t2 - w, y1 = (t2 - y0) - w;
    double z = y0 * y0;
    constexpr double S1 = -1.66666666666666324348e-01, S2 = 8.33333333332248946124e-03,
                     S3 = -1.98412698298579493134e-04, S4 = 2.75573137070700676789e-06,
                     S5 = -2.50507602534068634195e-08, S6 = 1.58969099521155010221e-10;
    double v = z * y0;
    double rs = S2 + z * (S3 + z * (S4 + z * (S5 + z * S6)));
    double sn = y0 - ((z * (0.5 * y1 - v * rs) - y1) - v * S1);
    constexpr double C1 = 4.16666666666666019037e-02, C2 = -1.38888888888741095749e-03,
                     C3 = 2.48015872894767294178e-05, C4 = -2.75573143513906633035e-07,
                     C5 = 2.08757232129817482790e-09, C6 = -1.13596475577881948265e-11;
    double rc = z * (C1 + z * (C2 + z * (C3 + z * (C4 + z * (C5 + z * C6)))));
    double hz = 0.5 * z, ww = 1.0 - hz;
    double cs = ww + (((1.0 - ww) - hz) + (z * rc - y0 * y1));
    const double qm = q - 4.0 * std::floor(q * 0.25);  // sin: 0 sn, 1 cs, 2 −sn, 3 −cs; cos one quadrant on
    const double qc = qm + 1.0 >= 4.0 ? qm - 3.0 : qm + 1.0;
    auto pick = [&](double m) { const double sc = (m == 1.0) | (m == 3.0) ? cs : sn; return m >= 2.0 ? -sc : sc; };
    sn_out = pick(qm), cs_out = pick(qc);
}

#if PARROCHA_AVX2
// 4 lanes of deg_lane + sincos_lane with AVX2: the same operations in the same order (no FMA), so bit-identical
// to the scalar kernels. GCC does not if-convert the scalar version into vector code.
template <bool want_cos>
inline __m256d sincos_deg4(__m256d x) {
    const __m256d zero = _mm256_setzero_pd(), c360 = _mm256_set1_pd(360.0);
    // deg_lane
    __m256d q = _mm256_round_pd(_mm256_mul_pd(x, _mm256_set1_pd(1.0 / 360.0)), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    __m256d r = _mm256_sub_pd(x, _mm256_mul_pd(q, c360));
    __m256d pos = _mm256_cmp_pd(x, zero, _CMP_GE_OQ);
    __m256d neg = _mm256_cmp_pd(x, zero, _CMP_NGE_UQ);  // !(x >= 0), NaN included like the scalar code
    r = _mm256_blendv_pd(r, _mm256_add_pd(r, c360), _mm256_and_pd(pos, _mm256_cmp_pd(r, zero, _CMP_LT_OQ)));
    r = _mm256_blendv_pd(r, _mm256_sub_pd(r, c360), _mm256_and_pd(pos, _mm256_cmp_pd(r, c360, _CMP_GE_OQ)));
    r = _mm256_blendv_pd(r, _mm256_sub_pd(r, c360), _mm256_and_pd(neg, _mm256_cmp_pd(r, zero, _CMP_GT_OQ)));
    r = _mm256_blendv_pd(r, _mm256_add_pd(r, c360), _mm256_and_pd(neg, _mm256_cmp_pd(r, _mm256_set1_pd(-360.0), _CMP_LE_OQ)));
    x = _mm256_mul_pd(r, _mm256_set1_pd(3.14159265358979323846 / 180.0));
    // sincos_lane
    const __m256d pio2_1 = _mm256_set1_pd(1.57079632673412561417e+00), pio2_2 = _mm256_set1_pd(6.07710050630396597660e-11),
                  pio2_2t = _mm256_set1_pd(2.02226624879595063154e-21), invpio2 = _mm256_set1_pd(6.36619772367581382433e-01);
    __m256d qq = _mm256_round_pd(_mm256_mul_pd(x, invpio2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256d t = _mm256_sub_pd(x, _mm256_mul_pd(qq, pio2_1));
    __m256d w = _mm256_mul_pd(qq, pio2_2);
    __m256d t2 = _mm256_sub_pd(t, w);
    w = _mm256_sub_pd(_mm256_mul_pd(qq, pio2_2t), _mm256_sub_pd(_mm256_sub_pd(t, t2), w));
    __m256d y0 = _mm256_sub_pd(t2, w), y1 = _mm256_sub_pd(_mm256_sub_pd(t2, y0), w);
    __m256d z = _mm256_mul_pd(y0, y0);
    auto K = [](double v) { return _mm256_set1_pd(v); };
    __m256d v = _mm256_mul_pd(z, y0);
    // rs = S2 + z * (S3 + z * (S4 + z * (S5 + z * S6))), innermost first
    __m256d rs = _mm256_add_pd(K(-2.50507602534068634195e-08), _mm256_mul_pd(z, K(1.58969099521155010221e-10)));
    rs = _mm256_add_pd(K(2.75573137070700676789e-06), _mm256_mul_pd(z, rs));
    rs = _mm256_add_pd(K(-1.98412698298579493134e-04), _mm256_mul_pd(z, rs));
    rs = _mm256_add_pd(K(8.33333333332248946124e-03), _mm256_mul_pd(z, rs));
    // sn = y0 - ((z * (0.5 * y1 - v * rs) - y1) - v * S1)
    __m256d inner = _mm256_sub_pd(_mm256_mul_pd(K(0.5), y1), _mm256_mul_pd(v, rs));
    __m256d sn = _mm256_sub_pd(y0, _mm256_sub_pd(_mm256_sub_pd(_mm256_mul_pd(z, inner), y1), _mm256_mul_pd(v, K(-1.66666666666666324348e-01))));
    // rc = z * (C1 + z * (C2 + z * (C3 + z * (C4 + z * (C5 + z * C6)))))
    __m256d rc = _mm256_add_pd(K(2.08757232129817482790e-09), _mm256_mul_pd(z, K(-1.13596475577881948265e-11)));
    rc = _mm256_add_pd(K(-2.75573143513906633035e-07), _mm256_mul_pd(z, rc));
    rc = _mm256_add_pd(K(2.48015872894767294178e-05), _mm256_mul_pd(z, rc));
    rc = _mm256_add_pd(K(-1.38888888888741095749e-03), _mm256_mul_pd(z, rc));
    rc = _mm256_add_pd(K(4.16666666666666019037e-02), _mm256_mul_pd(z, rc));
    rc = _mm256_mul_pd(z, rc);
    __m256d hz = _mm256_mul_pd(K(0.5), z), ww = _mm256_sub_pd(K(1.0), hz);
    // cs = ww + (((1.0 - ww) - hz) + (z * rc - y0 * y1))
    __m256d cs = _mm256_add_pd(ww, _mm256_add_pd(_mm256_sub_pd(_mm256_sub_pd(K(1.0), ww), hz),
                                                 _mm256_sub_pd(_mm256_mul_pd(z, rc), _mm256_mul_pd(y0, y1))));
    __m256d qm = _mm256_sub_pd(qq, _mm256_mul_pd(K(4.0), _mm256_floor_pd(_mm256_mul_pd(qq, K(0.25)))));
    if constexpr (want_cos) {
        __m256d p1 = _mm256_add_pd(qm, K(1.0));
        qm = _mm256_blendv_pd(p1, _mm256_sub_pd(qm, K(3.0)), _mm256_cmp_pd(p1, K(4.0), _CMP_GE_OQ));
    }
    __m256d odd = _mm256_or_pd(_mm256_cmp_pd(qm, K(1.0), _CMP_EQ_OQ), _mm256_cmp_pd(qm, K(3.0), _CMP_EQ_OQ));
    __m256d sc = _mm256_blendv_pd(sn, cs, odd);
    return _mm256_blendv_pd(sc, _mm256_sub_pd(zero, sc), _mm256_cmp_pd(qm, K(2.0), _CMP_GE_OQ));
}

#elif PARROCHA_NEON
// 2 lanes of deg_lane + sincos_lane with NEON: the same operations in the same order as the scalar kernels and
// sincos_deg4 (no FMA: -ffp-contract=off keeps vmulq/vaddq separate), so bit-identical to both.
template <bool want_cos>
inline float64x2_t sincos_deg2(float64x2_t x) {
    auto K = [](double v) { return vdupq_n_f64(v); };
    auto sel = [](uint64x2_t m, float64x2_t a, float64x2_t b) { return vbslq_f64(m, a, b); };  // m ? a : b
    const float64x2_t zero = K(0.0), c360 = K(360.0);
    // deg_lane
    float64x2_t q = vrndq_f64(vmulq_f64(x, K(1.0 / 360.0)));
    float64x2_t r = vsubq_f64(x, vmulq_f64(q, c360));
    const uint64x2_t pos = vcgeq_f64(x, zero);
    const uint64x2_t neg = vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(pos)));  // !(x >= 0), NaN included
    r = sel(vandq_u64(pos, vcltq_f64(r, zero)), vaddq_f64(r, c360), r);
    r = sel(vandq_u64(pos, vcgeq_f64(r, c360)), vsubq_f64(r, c360), r);
    r = sel(vandq_u64(neg, vcgtq_f64(r, zero)), vsubq_f64(r, c360), r);
    r = sel(vandq_u64(neg, vcleq_f64(r, K(-360.0))), vaddq_f64(r, c360), r);
    x = vmulq_f64(r, K(3.14159265358979323846 / 180.0));
    // sincos_lane
    const float64x2_t qq = vrndnq_f64(vmulq_f64(x, K(6.36619772367581382433e-01)));
    const float64x2_t t = vsubq_f64(x, vmulq_f64(qq, K(1.57079632673412561417e+00)));
    float64x2_t w = vmulq_f64(qq, K(6.07710050630396597660e-11));
    const float64x2_t t2 = vsubq_f64(t, w);
    w = vsubq_f64(vmulq_f64(qq, K(2.02226624879595063154e-21)), vsubq_f64(vsubq_f64(t, t2), w));
    const float64x2_t y0 = vsubq_f64(t2, w), y1 = vsubq_f64(vsubq_f64(t2, y0), w);
    const float64x2_t z = vmulq_f64(y0, y0);
    const float64x2_t v = vmulq_f64(z, y0);
    float64x2_t rs = vaddq_f64(K(-2.50507602534068634195e-08), vmulq_f64(z, K(1.58969099521155010221e-10)));
    rs = vaddq_f64(K(2.75573137070700676789e-06), vmulq_f64(z, rs));
    rs = vaddq_f64(K(-1.98412698298579493134e-04), vmulq_f64(z, rs));
    rs = vaddq_f64(K(8.33333333332248946124e-03), vmulq_f64(z, rs));
    const float64x2_t inner = vsubq_f64(vmulq_f64(K(0.5), y1), vmulq_f64(v, rs));
    const float64x2_t sn = vsubq_f64(y0, vsubq_f64(vsubq_f64(vmulq_f64(z, inner), y1), vmulq_f64(v, K(-1.66666666666666324348e-01))));
    float64x2_t rc = vaddq_f64(K(2.08757232129817482790e-09), vmulq_f64(z, K(-1.13596475577881948265e-11)));
    rc = vaddq_f64(K(-2.75573143513906633035e-07), vmulq_f64(z, rc));
    rc = vaddq_f64(K(2.48015872894767294178e-05), vmulq_f64(z, rc));
    rc = vaddq_f64(K(-1.38888888888741095749e-03), vmulq_f64(z, rc));
    rc = vaddq_f64(K(4.16666666666666019037e-02), vmulq_f64(z, rc));
    rc = vmulq_f64(z, rc);
    const float64x2_t hz = vmulq_f64(K(0.5), z), ww = vsubq_f64(K(1.0), hz);
    const float64x2_t cs = vaddq_f64(ww, vaddq_f64(vsubq_f64(vsubq_f64(K(1.0), ww), hz),
                                                   vsubq_f64(vmulq_f64(z, rc), vmulq_f64(y0, y1))));
    float64x2_t qm = vsubq_f64(qq, vmulq_f64(K(4.0), vrndmq_f64(vmulq_f64(qq, K(0.25)))));
    if constexpr (want_cos) {
        const float64x2_t p1 = vaddq_f64(qm, K(1.0));
        qm = sel(vcgeq_f64(p1, K(4.0)), vsubq_f64(qm, K(3.0)), p1);
    }
    const uint64x2_t odd = vorrq_u64(vceqq_f64(qm, K(1.0)), vceqq_f64(qm, K(3.0)));
    const float64x2_t sc = sel(odd, cs, sn);
    return sel(vcgeq_f64(qm, K(2.0)), vsubq_f64(zero, sc), sc);
}
#endif

// Integer a mod B (C semantics: sign of the dividend) for |v| < 2^24: float quotient off by at most one.
inline i32 imod_lane(i32 v, i32 B, float invf) {
    i32 q = i32(float(v) * invf);
    i32 m = v - q * B;
    const bool pos = v >= 0, neg = !pos;
    m = (pos & (m < 0)) ? m + B : m;
    m = (pos & (m >= B)) ? m - B : m;
    m = (neg & (m > 0)) ? m - B : m;
    m = (neg & (m <= -B)) ? m + B : m;
    return m;
}

// imod_lane for dividends proven >= 0 (and < 2^24): one-sided quotient, one unsigned min.
inline i32 imod_lane_nn(i32 v, i32 B, float invdn) {  // as imod8_nn: invdn = (1/B)·(1 − 2^-21), B >= 16
    i32 q = i32(float(v) * invdn);
    u32 r = u32(v - q * B);
    return i32(std::min(r, r - u32(B)));
}

#if PARROCHA_AVX2
// imod_lane on 8 lanes (same result, lane by lane).
inline __m256i imod8(__m256i v, __m256i B, __m256 invf) {
    __m256i q = _mm256_cvttps_epi32(_mm256_mul_ps(_mm256_cvtepi32_ps(v), invf));
    __m256i m = _mm256_sub_epi32(v, _mm256_mullo_epi32(q, B));
    const __m256i zero = _mm256_setzero_si256(), one = _mm256_set1_epi32(1);
    __m256i neg = _mm256_cmpgt_epi32(zero, v);  // v < 0
    __m256i pos = _mm256_andnot_si256(neg, _mm256_set1_epi32(-1));
    // pos & m < 0 → m + B
    m = _mm256_add_epi32(m, _mm256_and_si256(_mm256_and_si256(pos, _mm256_cmpgt_epi32(zero, m)), B));
    // pos & m >= B → m - B
    m = _mm256_sub_epi32(m, _mm256_and_si256(_mm256_and_si256(pos, _mm256_cmpgt_epi32(m, _mm256_sub_epi32(B, one))), B));
    // neg & m > 0 → m - B
    m = _mm256_sub_epi32(m, _mm256_and_si256(_mm256_and_si256(neg, _mm256_cmpgt_epi32(m, zero)), B));
    // neg & m <= -B → m + B
    m = _mm256_add_epi32(m, _mm256_and_si256(_mm256_and_si256(neg, _mm256_cmpgt_epi32(_mm256_sub_epi32(one, B), m)), B));
    return m;
}

// imod8 for dividends proven >= 0 (and < 2^24, k >= 16), with invdn = (1/k)·(1 − 2^-21): the float quotient is then
// never too large and at most one too small, so r = v − q·k lies in [0, 2k) and one unsigned min finishes it.
inline __m256i imod8_nn(__m256i v, __m256i B, __m256 invdn) {
    __m256i q = _mm256_cvttps_epi32(_mm256_mul_ps(_mm256_cvtepi32_ps(v), invdn));
    __m256i r = _mm256_sub_epi32(v, _mm256_mullo_epi32(q, B));
    return _mm256_min_epu32(r, _mm256_sub_epi32(r, B));
}
#endif

// IModChain on lanes [off, off + n) of the integer registers, in sub-blocks of 256 lanes (16 int16 rows of 512 B
// stay in L1). Lane i of every step reads and writes only lane i: the destination may be an operand.
#if defined(__clang__)
#define PARROCHA_LANES_INDEPENDENT _Pragma("clang loop vectorize(assume_safety)")
#elif defined(__GNUC__)
#define PARROCHA_LANES_INDEPENDENT _Pragma("GCC ivdep")
#else
#define PARROCHA_LANES_INDEPENDENT
#endif
#if PARROCHA_AVX2
// x86 chain kernels: the chain's constants (p, qinv, the reduction's multiplier and rounding term).
struct ChainK {
    __m256i P, Q, V, R;
};
// A step's rows and constants, loaded before its pass (the stores to the rows could alias the Step's fields).
struct ChainS {
    const i16 *A, *B, *Cc;
    i16 *D;
    __m256i K, C, CQ;
    ChainS(const ModChain::Step &st, i16 *reg, size_t M)
        : A(reg + st.a * M), B(reg + st.b * M), Cc(reg + st.c * M), D(reg + st.d * M), K(_mm256_set1_epi16(st.K)),
          C(_mm256_set1_epi16(st.C)), CQ(_mm256_set1_epi16(st.CQ)) {}
};
// One step over the rows of M lanes (mv present, whole vectors), 16 lanes per AVX2 op. F0 = (kind·2 + red)·2 +
// addk (see ModChain::Step). Per vector: a·b (a·C, a·a) as mullo/mulhi, Montgomery's m·p high half, the sum and,
// where the step reduces, the reduction: SH > 0, Barrett with its shift count as an immediate (a count in a
// register costs an extra µop per vector); SH = 0, q = round(s·W / 2^15) by one mulhrs (see chain_bounds). One
// call per step and block: the indirect call's target is hard to predict, so blocks are large (run_chain).
template <int SH, int F0>
void chain_step(const ChainK &k, const ModChain::Step &st, i16 *reg, size_t M, int mv) {
    constexpr int F = F0 >> 1;
    constexpr bool ADDK = F0 & 1;
    const ChainS s(st, reg, M);
    for (int i = 0; i < mv; i += 16) {
        const __m256i a = _mm256_load_si256((const __m256i *)(s.A + i));
        __m256i hi, m;
        if constexpr ((F >> 1) == 1) {
            hi = _mm256_mulhi_epi16(a, s.C);
            m = _mm256_mullo_epi16(a, s.CQ);
        } else {
            const __m256i b = (F >> 1) == 2 ? a : _mm256_load_si256((const __m256i *)(s.B + i));
            hi = _mm256_mulhi_epi16(a, b);
            m = _mm256_mullo_epi16(_mm256_mullo_epi16(a, b), k.Q);
        }
        const __m256i c = _mm256_load_si256((const __m256i *)(s.Cc + i));
        __m256i sv = _mm256_add_epi16(_mm256_sub_epi16(hi, _mm256_mulhi_epi16(m, k.P)), ADDK ? _mm256_add_epi16(s.K, c) : c);
        if constexpr (F & 1) {
            const __m256i q = SH > 0 ? _mm256_srai_epi16(_mm256_add_epi16(_mm256_mulhi_epi16(sv, k.V), k.R), SH > 0 ? SH : 1)
                                     : _mm256_mulhrs_epi16(sv, k.V);
            sv = _mm256_sub_epi16(sv, _mm256_mullo_epi16(q, k.P));
        }
        _mm256_store_si256((__m256i *)(s.D + i), sv);
    }
}
template <int SH>
void chain_steps_avx2(const ModChain &C, i16 *reg, size_t M, int mv) {
    const ChainK k{_mm256_set1_epi16(i16(C.p)), _mm256_set1_epi16(C.qinv), _mm256_set1_epi16(SH > 0 ? C.V : C.W),
                   _mm256_set1_epi16(i16(SH > 0 ? 1 << (SH - 1) : 0))};
    using Fn = void (*)(const ChainK &, const ModChain::Step &, i16 *, size_t, int);
    static constexpr Fn step[12] = {chain_step<SH, 0>, chain_step<SH, 1>, chain_step<SH, 2>,  chain_step<SH, 3>,
                                    chain_step<SH, 4>, chain_step<SH, 5>, chain_step<SH, 6>,  chain_step<SH, 7>,
                                    chain_step<SH, 8>, chain_step<SH, 9>, chain_step<SH, 10>, chain_step<SH, 11>};
    for (const ModChain::Step &st : C.steps) step[(st.kind * 2 + st.red) * 2 + st.addk](k, st, reg, M, mv);
}
#endif

[[gnu::noinline]] void run_chain(const ModChain &C, i32 *RI, int off, int n) {
    constexpr int L = Type4::LANES;
    const size_t NR = C.regs.size();
#if PARROCHA_AVX2
    // Blocks as large as fit in about 24 KB of L1 (whole batches for the usual few registers): the per-step
    // overhead is paid once per block.
    constexpr size_t CAP = 32 * 1024;
    alignas(64) static thread_local i16 buf[CAP];
    const size_t nr = std::max<size_t>(NR, 1);
    const int M = int(std::clamp<size_t>((12288 / nr) & ~size_t(15), 256, std::min<size_t>(4096, (CAP / nr) & ~size_t(15))));
    auto row = [&](size_t r) { return buf + r * size_t(M); };
#else
    constexpr int M = 256;
    alignas(64) i16 reg[32][M];
    auto row = [&](size_t r) { return reg[r]; };
#endif
    const i64 p = C.p;
    [[maybe_unused]] const i16 P = i16(C.p), QI = C.qinv, V = C.V, RND = i16(1 << (C.sh - 1));
    const int sh = C.sh;
    for (int b0 = 0; b0 < n; b0 += M) {
        const int m = std::min(M, n - b0), mv = (m + 15) & ~15;  // lanes present, rounded to whole vectors
        for (size_t r = 0; r < NR; r++) {
            i16 *g = row(r);
            if (!C.in[r]) { std::fill_n(g, mv, i16(0)); continue; }
            const i32 *src = RI + size_t(C.regs[r]) * L + off + b0;
            for (int i = 0; i < m; i++) {
                i64 v = ((i64(src[i]) % p) + p) % p * C.r_mod % p;
                if (v > p / 2) v -= p;
                g[i] = i16(v);
            }
            for (int i = m; i < mv; i++) g[i] = 0;
        }
#if PARROCHA_AVX2
        if (C.hrs) chain_steps_avx2<0>(C, buf, size_t(M), mv);
        else switch (sh) {
        case 1: chain_steps_avx2<1>(C, buf, size_t(M), mv); break;
        case 2: chain_steps_avx2<2>(C, buf, size_t(M), mv); break;
        case 3: chain_steps_avx2<3>(C, buf, size_t(M), mv); break;
        case 4: chain_steps_avx2<4>(C, buf, size_t(M), mv); break;
        case 5: chain_steps_avx2<5>(C, buf, size_t(M), mv); break;
        case 6: chain_steps_avx2<6>(C, buf, size_t(M), mv); break;
        case 7: chain_steps_avx2<7>(C, buf, size_t(M), mv); break;
        case 8: chain_steps_avx2<8>(C, buf, size_t(M), mv); break;
        case 9: chain_steps_avx2<9>(C, buf, size_t(M), mv); break;
        case 10: chain_steps_avx2<10>(C, buf, size_t(M), mv); break;
        case 11: chain_steps_avx2<11>(C, buf, size_t(M), mv); break;
        case 12: chain_steps_avx2<12>(C, buf, size_t(M), mv); break;
        case 13: chain_steps_avx2<13>(C, buf, size_t(M), mv); break;
        case 14: chain_steps_avx2<14>(C, buf, size_t(M), mv); break;
        default: chain_steps_avx2<15>(C, buf, size_t(M), mv); break;
        }
#else
        for (const ModChain::Step &st : C.steps) {
            const i16 *A = reg[st.a], *B = reg[st.b], *Cc = reg[st.c];
            i16 *D = reg[st.d];
            const i16 K = st.K;
#if PARROCHA_NEON
            // The scalar loop below with 8 int16 lanes per vector, on the doubling high half sqdmulh = ⌊2xy / 2^16⌋
            // (it saturates only for −2^15 · −2^15; P and V are positive). Montgomery: ab and mp agree in their low
            // 16 bits, so ⌊2ab/2^16⌋ − ⌊2mp/2^16⌋ = 2(ab − mp)/2^16 exactly and the halving subtract shsub gives
            // hi − hm. Barrett: with h2 = ⌊2sV/2^16⌋, ⌊h2/2⌋ = h, and (h + 2^(sh−1)) >> sh = (h2 + 2^sh) >> (sh + 1),
            // the rounding shift srshr by sh + 1 (computed without overflow).
            const int16x8_t vP = vdupq_n_s16(P), vQ = vdupq_n_s16(QI), vV = vdupq_n_s16(V), vK = vdupq_n_s16(K);
            auto kern = [&]<int SH>() {
                for (int i = 0; i < mv; i += 8) {
                    const int16x8_t a = vld1q_s16(A + i), b = vld1q_s16(B + i);
                    const int16x8_t lo = vmulq_s16(a, b), hi2 = vqdmulhq_s16(a, b);
                    const int16x8_t hm2 = vqdmulhq_s16(vmulq_s16(lo, vQ), vP);
                    const int16x8_t sv = vaddq_s16(vhsubq_s16(hi2, hm2), vaddq_s16(vK, vld1q_s16(Cc + i)));
                    const int16x8_t h2 = vqdmulhq_s16(sv, vV);
                    const int16x8_t q = SH > 0 ? vrshrq_n_s16(h2, SH > 0 ? SH + 1 : 1) : vrshlq_s16(h2, vdupq_n_s16(i16(-sh - 1)));
                    vst1q_s16(D + i, vmlsq_s16(sv, q, vP));
                }
            };
            switch (sh) {
            case 1: kern.template operator()<1>(); break;
            case 2: kern.template operator()<2>(); break;
            case 3: kern.template operator()<3>(); break;
            case 4: kern.template operator()<4>(); break;
            case 5: kern.template operator()<5>(); break;
            case 6: kern.template operator()<6>(); break;
            case 7: kern.template operator()<7>(); break;
            case 8: kern.template operator()<8>(); break;
            case 9: kern.template operator()<9>(); break;
            case 10: kern.template operator()<10>(); break;
            case 11: kern.template operator()<11>(); break;
            case 12: kern.template operator()<12>(); break;
            case 13: kern.template operator()<13>(); break;
            case 14: kern.template operator()<14>(); break;
            default: kern.template operator()<-1>(); break;
            }
#else
            PARROCHA_LANES_INDEPENDENT
            for (int i = 0; i < mv; i++) {
                const i32 t = i32(A[i]) * i32(B[i]);
                const i16 lo = i16(t), hi = i16(t >> 16);
                const i16 mq = i16(i32(lo) * i32(QI));
                const i16 hm = i16((i32(mq) * i32(P)) >> 16);
                const i16 sv = i16(hi - hm + K + Cc[i]);
                const i16 h = i16((i32(sv) * i32(V)) >> 16);
                const i16 q = i16((h + RND) >> sh);
                D[i] = i16(sv - q * P);
            }
#endif
        }
#endif
        for (size_t r = 0; r < NR; r++) {
            if (!C.out[r]) continue;
            const i16 *g = row(r);
            i32 *dst = RI + size_t(C.regs[r]) * L + off + b0;
            const i64 o = C.off.empty() ? 0 : C.off[r];
            for (int i = 0; i < m; i++) dst[i] = i32((((i64(g[i]) - o) % p + p) % p) * C.rinv % p);
        }
    }
}

// One block of lanes [off, off + n): every instruction is elementwise, so blocks are independent. L is the
// register row stride (Type4::LANES, or a small group in the streaming executor).
template <int L = Type4::LANES>
void exec_blk(const std::vector<Instr> &code, double *R, int off, int n, i32 *RI) {
    for (const Instr &in : code) {
        if (in.op >= Op::IAdd) {
            i32 *d = RI + size_t(in.dst) * L + off;
            const i32 *a = RI + size_t(in.a) * L + off, *b = RI + size_t(in.b) * L + off;
            const i32 kb = i32(in.kb);
            const bool imm = in.bimm;
            switch (in.op) {
            case Op::IAdd: if (imm) for (int i = 0; i < n; i++) d[i] = a[i] + kb; else for (int i = 0; i < n; i++) d[i] = a[i] + b[i]; break;
            case Op::ISub: if (imm) for (int i = 0; i < n; i++) d[i] = a[i] - kb; else for (int i = 0; i < n; i++) d[i] = a[i] - b[i]; break;
            case Op::IMul: if (imm) for (int i = 0; i < n; i++) d[i] = a[i] * kb; else for (int i = 0; i < n; i++) d[i] = a[i] * b[i]; break;
            case Op::IMulAddK: {
                int i = 0;
#if PARROCHA_AVX2
                const __m256i K = _mm256_set1_epi32(kb);
                for (; i + 8 <= n; i += 8) {
                    __m256i va = _mm256_loadu_si256((const __m256i *)(a + i)), vb = _mm256_loadu_si256((const __m256i *)(b + i));
                    _mm256_storeu_si256((__m256i *)(d + i), _mm256_add_epi32(_mm256_mullo_epi32(va, vb), K));
                }
#endif
                for (; i < n; i++) d[i] = a[i] * b[i] + kb;
                break;
            }
            case Op::INeg: for (int i = 0; i < n; i++) d[i] = -a[i]; break;
            case Op::IModChain:
                if constexpr (L == Type4::LANES) run_chain(*in.chain, RI, off, n);
                break;
            case Op::IMulAddAddModK: {
                const i32 B = i32(in.k); const float invf = float(1.0 / in.k), invdn = float((1.0 / in.k) * (1.0 - 0x1p-21));
                const i32 *c = RI + size_t(in.c) * L + off;
                int i = 0;
#if PARROCHA_AVX2
                const __m256i VB = _mm256_set1_epi32(B), K = _mm256_set1_epi32(kb); const __m256 VI = _mm256_set1_ps(invf), VD = _mm256_set1_ps(invdn);
                if (in.nonneg)
                    for (; i + 8 <= n; i += 8) {
                        __m256i va = _mm256_loadu_si256((const __m256i *)(a + i)), vb = _mm256_loadu_si256((const __m256i *)(b + i));
                        __m256i v = _mm256_add_epi32(_mm256_loadu_si256((const __m256i *)(c + i)), _mm256_add_epi32(_mm256_mullo_epi32(va, vb), K));
                        _mm256_storeu_si256((__m256i *)(d + i), imod8_nn(v, VB, VD));
                    }
                for (; i + 8 <= n; i += 8) {
                    __m256i va = _mm256_loadu_si256((const __m256i *)(a + i)), vb = _mm256_loadu_si256((const __m256i *)(b + i));
                    __m256i v = _mm256_add_epi32(_mm256_loadu_si256((const __m256i *)(c + i)), _mm256_add_epi32(_mm256_mullo_epi32(va, vb), K));
                    _mm256_storeu_si256((__m256i *)(d + i), imod8(v, VB, VI));
                }
#endif
                if (in.nonneg) for (; i < n; i++) d[i] = imod_lane_nn(c[i] + (a[i] * b[i] + kb), B, invdn);
                for (; i < n; i++) d[i] = imod_lane(c[i] + (a[i] * b[i] + kb), B, invf);
                break;
            }
            case Op::IModK: {
                const i32 B = i32(in.k); const float invf = float(1.0 / in.k), invdn = float((1.0 / in.k) * (1.0 - 0x1p-21));
#if PARROCHA_AVX2
                const __m256i VB = _mm256_set1_epi32(B); const __m256 VI = _mm256_set1_ps(invf), VD = _mm256_set1_ps(invdn);
#endif
                int i = 0;
#if PARROCHA_AVX2
                if (in.nonneg)
                    for (; i + 8 <= n; i += 8)
                        _mm256_storeu_si256((__m256i *)(d + i), imod8_nn(_mm256_loadu_si256((const __m256i *)(a + i)), VB, VD));
                for (; i + 8 <= n; i += 8)
                    _mm256_storeu_si256((__m256i *)(d + i), imod8(_mm256_loadu_si256((const __m256i *)(a + i)), VB, VI));
#endif
                if (in.nonneg) for (; i < n; i++) d[i] = imod_lane_nn(a[i], B, invdn);
                for (; i < n; i++) d[i] = imod_lane(a[i], B, invf);
                break;
            }
            case Op::IAddModK: {
                const i32 B = i32(in.k); const float invf = float(1.0 / in.k), invdn = float((1.0 / in.k) * (1.0 - 0x1p-21));
#if PARROCHA_AVX2
                const __m256i VB = _mm256_set1_epi32(B); const __m256 VI = _mm256_set1_ps(invf), VD = _mm256_set1_ps(invdn);
#endif
                int i = 0;
                if (imm) {
#if PARROCHA_AVX2
                    const __m256i K = _mm256_set1_epi32(kb);
                    if (in.nonneg)
                        for (; i + 8 <= n; i += 8)
                            _mm256_storeu_si256((__m256i *)(d + i), imod8_nn(_mm256_add_epi32(_mm256_loadu_si256((const __m256i *)(a + i)), K), VB, VD));
                    for (; i + 8 <= n; i += 8)
                        _mm256_storeu_si256((__m256i *)(d + i), imod8(_mm256_add_epi32(_mm256_loadu_si256((const __m256i *)(a + i)), K), VB, VI));
#endif
                    if (in.nonneg) for (; i < n; i++) d[i] = imod_lane_nn(a[i] + kb, B, invdn);
                    for (; i < n; i++) d[i] = imod_lane(a[i] + kb, B, invf);
                } else {
#if PARROCHA_AVX2
                    if (in.nonneg)
                        for (; i + 8 <= n; i += 8)
                            _mm256_storeu_si256((__m256i *)(d + i), imod8_nn(_mm256_add_epi32(_mm256_loadu_si256((const __m256i *)(a + i)),
                                                                                              _mm256_loadu_si256((const __m256i *)(b + i))), VB, VI));
                    for (; i + 8 <= n; i += 8)
                        _mm256_storeu_si256((__m256i *)(d + i), imod8(_mm256_add_epi32(_mm256_loadu_si256((const __m256i *)(a + i)),
                                                                                       _mm256_loadu_si256((const __m256i *)(b + i))), VB, VI));
#endif
                    if (in.nonneg) for (; i < n; i++) d[i] = imod_lane_nn(a[i] + b[i], B, invdn);
                    for (; i < n; i++) d[i] = imod_lane(a[i] + b[i], B, invf);
                }
                break;
            }
            case Op::ICvi: {
                const double *ad = R + size_t(in.a) * L + off;
                for (int i = 0; i < n; i++) d[i] = i32(ad[i]);  // truncation; range proven
                break;
            }
            case Op::IToD: {
                double *dd = R + size_t(in.dst) * L + off;
                for (int i = 0; i < n; i++) dd[i] = double(a[i]);
                break;
            }
            default: break;
            }
            continue;
        }
        double *d = R + size_t(in.dst) * L + off;
        const double *a = R + size_t(in.a) * L + off, *b = R + size_t(in.b) * L + off, *c = R + size_t(in.c) * L + off;
        switch (in.op) {
        case Op::Const: for (int i = 0; i < n; i++) d[i] = in.k; break;
#define BIN(OP, EXPR)                                                                   \
        case OP:                                                                        \
            if (in.bimm) { const double kb = in.kb; for (int i = 0; i < n; i++) { const double bv = kb; d[i] = EXPR; } } \
            else for (int i = 0; i < n; i++) { const double bv = b[i]; d[i] = EXPR; }  \
            break;
        BIN(Op::Add, a[i] + bv)
        BIN(Op::Sub, a[i] - bv)
        BIN(Op::Mul, a[i] * bv)
        BIN(Op::Div, a[i] / bv)
        BIN(Op::Lt, a[i] < bv ? 1.0 : 0.0)
        BIN(Op::Le, a[i] <= bv ? 1.0 : 0.0)
#undef BIN
        case Op::Eq: for (int i = 0; i < n; i++) d[i] = a[i] == b[i] ? 1.0 : 0.0; break;
        case Op::Ne: for (int i = 0; i < n; i++) d[i] = a[i] != b[i] ? 1.0 : 0.0; break;
        case Op::Select: for (int i = 0; i < n; i++) d[i] = a[i] != 0 ? b[i] : c[i]; break;
        case Op::Neg: for (int i = 0; i < n; i++) d[i] = -a[i]; break;
        case Op::Abs: for (int i = 0; i < n; i++) d[i] = std::fabs(a[i]); break;
        case Op::Sqrt: for (int i = 0; i < n; i++) d[i] = std::sqrt(a[i]); break;
        case Op::Sin:
        case Op::Cos: {
            bool odd = false;
            static const bool scalar_sin = getenv("PARROCHA_SCALARSIN") != nullptr;
            int i0 = 0;
#if PARROCHA_AVX2
            if (!scalar_sin) {
                const bool cosv = in.op == Op::Cos;
                for (; i0 + 4 <= n; i0 += 4) {
                    __m256d x = _mm256_loadu_pd(a + i0);
                    _mm256_storeu_pd(d + i0, cosv ? sincos_deg4<true>(x) : sincos_deg4<false>(x));
                }
                for (int i = 0; i < i0; i++) odd |= !(std::fabs(a[i]) < 4503599627370496.0);
            }
#elif PARROCHA_NEON
            if (!scalar_sin) {
                const bool cosv = in.op == Op::Cos;
                for (; i0 + 2 <= n; i0 += 2) {
                    const float64x2_t x = vld1q_f64(a + i0);
                    vst1q_f64(d + i0, cosv ? sincos_deg2<true>(x) : sincos_deg2<false>(x));
                }
                for (int i = 0; i < i0; i++) odd |= !(std::fabs(a[i]) < 4503599627370496.0);
            }
#else
            (void)scalar_sin;
#endif
            if (in.op == Op::Cos)
                for (int i = i0; i < n; i++) {
                    odd |= !(std::fabs(a[i]) < 4503599627370496.0);
                    d[i] = sincos_lane<true>(deg_lane(a[i]));
                }
            else
                for (int i = i0; i < n; i++) {
                    odd |= !(std::fabs(a[i]) < 4503599627370496.0);
                    d[i] = sincos_lane<false>(deg_lane(a[i]));
                }
            if (odd)
                for (int i = 0; i < n; i++)
                    if (!(std::fabs(a[i]) < 4503599627370496.0)) d[i] = eval1(in.op, a[i], 0, 0);
            break;
        }
        case Op::Floor: for (int i = 0; i < n; i++) d[i] = std::floor(a[i]); break;
        case Op::Trunc: for (int i = 0; i < n; i++) d[i] = std::trunc(a[i]); break;
        case Op::Cvi: for (int i = 0; i < n; i++) d[i] = std::isfinite(a[i]) ? std::trunc(a[i]) : 0; break;
        case Op::Mod:
            for (int i = 0; i < n; i++) {
                double x = std::trunc(a[i]), y = std::trunc(b[i]);
                d[i] = y != 0 ? x - std::trunc(x / y) * y : 0;
            }
            break;
        case Op::ModK: {
            // x − trunc(x / B)·B with the quotient from a reciprocal: off by at most one, then corrected. Exact
            // while |x| < 2^52 (q·B and x − q·B are exact); larger values take the division.
            const double B = in.k, inv = 1.0 / B;
            if (!(B > 0)) {
                for (int i = 0; i < n; i++) { double x = std::trunc(a[i]); d[i] = x - std::trunc(x / B) * B; }
                break;
            }
            // Branch-free so it vectorises; lanes beyond 2^52 are redone exactly afterwards.
            int big = 0;
            for (int i = 0; i < n; i++) {
                double x = std::trunc(a[i]);
                double q = std::trunc(x * inv);
                double r = x - q * B;
                // Bitwise masks, no short-circuit: keeps the loop if-converted and vectorised.
                const bool pos = x >= 0, neg = !pos;
                r = (pos & (r < 0)) ? r + B : r;
                r = (pos & (r >= B)) ? r - B : r;
                r = (neg & (r > 0)) ? r - B : r;
                r = (neg & (r <= -B)) ? r + B : r;
                big |= int(!(std::fabs(x) < 4503599627370496.0));
                d[i] = r;
            }
            if (big)
                for (int i = 0; i < n; i++) {
                    double x = std::trunc(a[i]);
                    if (!(std::fabs(x) < 4503599627370496.0)) d[i] = x - std::trunc(x / B) * B;
                }
            break;
        }
        case Op::MulAddK: {
            const double kb = in.kb;
            for (int i = 0; i < n; i++) {
                const double p = a[i] * b[i];  // rounded product: fp-contract is off (no FMA)
                d[i] = p + kb;
            }
            break;
        }
        case Op::AddModK: {
            const double B = in.k, inv = 1.0 / B, kb = in.kb;
            const bool imm = in.bimm;
            int big = 0;
            for (int i = 0; i < n; i++) {
                double x = std::trunc(a[i] + (imm ? kb : b[i]));
                double q = std::trunc(x * inv);
                double r = x - q * B;
                // Bitwise masks, no short-circuit: keeps the loop if-converted and vectorised.
                const bool pos = x >= 0, neg = !pos;
                r = (pos & (r < 0)) ? r + B : r;
                r = (pos & (r >= B)) ? r - B : r;
                r = (neg & (r > 0)) ? r - B : r;
                r = (neg & (r <= -B)) ? r + B : r;
                big |= int(!(std::fabs(x) < 4503599627370496.0));
                d[i] = r;
            }
            if (big)
                for (int i = 0; i < n; i++) {
                    double x = std::trunc(a[i] + (imm ? kb : b[i]));
                    if (!(std::fabs(x) < 4503599627370496.0)) d[i] = x - std::trunc(x / B) * B;
                }
            break;
        }
        case Op::Idiv:
            for (int i = 0; i < n; i++) {
                double x = std::trunc(a[i]), y = std::trunc(b[i]);
                d[i] = y != 0 ? std::trunc(x / y) : 0;
            }
            break;
        default:
            for (int i = 0; i < n; i++) d[i] = eval1(in.op, a[i], b[i], c[i]);
            break;
        }
    }
}

// Strip-mined: the whole instruction list runs over blocks of lanes whose register rows stay in L1 (a full
// 4072-lane row is 32 KB; nine of them streamed through L2 per instruction).
std::atomic<u64> g_opcyc[64], g_oplanes[64];
void report_opcyc() {
    for (int i = 0; i < 64; i++)
        if (g_oplanes[i]) fprintf(stderr, "type4 op %2d: %6.2f cycles/lane over %llu lanes\n", i, double(g_opcyc[i]) / double(g_oplanes[i]), (unsigned long long)g_oplanes[i].load());
}
void exec(const std::vector<Instr> &code, double *R, int n, i32 *RI = nullptr, int block = 0) {
    static const int B0 = getenv("PARROCHA_T4BLOCK") ? std::max(8, atoi(getenv("PARROCHA_T4BLOCK"))) : 256;
    const int B = block > 0 ? block : B0;
    static const bool opcyc = [] { bool on = getenv("PARROCHA_T4OPS") != nullptr; if (on) atexit(report_opcyc); return on; }();
    if (opcyc) {  // per instruction timing (unblocked)
        for (const Instr &in : code) {
            u64 t = cycles();
            exec_blk(std::vector<Instr>{in}, R, 0, n, RI);
            g_opcyc[int(in.op) & 63] += cycles() - t;
            g_oplanes[int(in.op) & 63] += u64(n);
        }
        return;
    }
    for (int off = 0; off < n; off += B) exec_blk(code, R, off, std::min(B, n - off), RI);
}

}  // namespace

// ------------------------------------------------------------------------------- fused AArch64 kernels
//
// The streaming executor runs each unit as one loop over 32 lanes per instruction, so every operand goes
// through memory. On AArch64 a program's `pre` and `then` sections are compiled instead to one loop over pairs
// of lanes that keeps the registers in NEON registers: the same IEEE operations in the same order, no FMA (a
// product and a sum stay two roundings), so the results are bit-identical. Only the plain double operations
// below are compiled; anything else keeps the interpreter. Each kernel is run against exec_blk on test values
// (NaN, infinities, signed zeros, subnormals, ordinary numbers) before it is used, and dropped on any difference.
// PARROCHA_NOJIT=1 turns it off.
constexpr int JIT_W = 32;  // the run_stream<W> instance that calls the kernels

#if PARROCHA_A64_JIT || PARROCHA_X64_JIT
namespace {

#if PARROCHA_A64_JIT
bool jit_op(const Instr &in) {
    switch (in.op) {
    case Op::Const: case Op::Add: case Op::Sub: case Op::Mul: case Op::Div: case Op::MulAddK: case Op::Lt:
    case Op::Le: case Op::Eq: case Op::Ne: case Op::Select: case Op::Neg: case Op::Abs: case Op::Sqrt:
    case Op::Floor: case Op::Trunc:
        return true;
    default:
        return false;
    }
}

// Compiles `code` for rows of JIT_W doubles starting at x0. pre mode: stores every register written. then mode
// (out != nullptr): slot o (o < D) = cond != 0 ? reg[out[o]] : slot o. Registers >= cbase are constant rows
// (the same value in every lane), loaded once. Returns empty code when unsupported.
std::vector<u32> jit_emit(const std::vector<Instr> &code, size_t NR, u16 cbase, const u16 *out, size_t D, u16 cond,
                          bool blend = true) {
    // v31 = 1.0, v28..v30 scratch; registers are allocated from v0..v7 and v16..v27 (v8..v15 are callee-saved).
    constexpr int V1 = 31, S0 = 30, S1 = 29, S2 = 28, MAXV = 20;
    static constexpr int PHYS[MAXV] = {0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27};
    constexpr u32 ROW = JIT_W * sizeof(double);
    if (NR > 255 || code.size() > 4096) return {};
    for (const Instr &in : code)
        if (!jit_op(in)) return {};
    a64::Asm as;
    std::vector<int> vr(NR, -1);       // register → V register
    std::vector<u8> written(NR, 0);
    std::unordered_map<u64, int> imm;  // immediate bits → V register (hoisted)
    int nv = 0;
    bool fail = false;
    std::vector<std::pair<int, u64>> hoist_imm;  // V register, bits
    std::vector<std::pair<int, u16>> hoist_row;  // V register, constant row
    auto kimm = [&](double v) {
        u64 b;
        std::memcpy(&b, &v, 8);
        auto it = imm.find(b);
        if (it != imm.end()) return it->second;
        if (nv >= MAXV) { fail = true; return 0; }
        const int pv = PHYS[nv++];
        imm[b] = pv;
        hoist_imm.push_back({pv, b});
        return pv;
    };
    a64::Asm bd;  // loop body, appended to `as` after the prologue
    auto use = [&](u16 r) {  // V register holding register r, loading a live-in row on first use
        if (r >= NR) { fail = true; return 0; }
        if (vr[r] >= 0) return vr[r];
        if (nv >= MAXV) { fail = true; return 0; }
        vr[r] = PHYS[nv++];
        if (r >= cbase) hoist_row.push_back({vr[r], r});
        else bd.ldr_q(vr[r], 0, u32(r) * ROW);
        return vr[r];
    };
    auto def = [&](u16 r) {  // V register to write register r into
        if (r >= NR) { fail = true; return 0; }
        written[r] = 1;
        if (vr[r] >= 0) return vr[r];
        if (nv >= MAXV) { fail = true; return 0; }
        return vr[r] = PHYS[nv++];
    };
    for (const Instr &in : code) {
        auto opb = [&] { return in.bimm ? kimm(in.kb) : use(in.b); };
        switch (in.op) {
        case Op::Const: { const int k = kimm(in.k); bd.mov(def(in.dst), k); break; }
        case Op::Add: { const int a = use(in.a), b = opb(); bd.fadd(def(in.dst), a, b); break; }
        case Op::Sub: { const int a = use(in.a), b = opb(); bd.fsub(def(in.dst), a, b); break; }
        case Op::Mul: { const int a = use(in.a), b = opb(); bd.fmul(def(in.dst), a, b); break; }
        case Op::Div: { const int a = use(in.a), b = opb(); bd.fdiv(def(in.dst), a, b); break; }
        case Op::MulAddK: {
            const int a = use(in.a), b = use(in.b), k = kimm(in.kb);
            bd.fmul(S0, a, b);
            bd.fadd(def(in.dst), S0, k);
            break;
        }
        case Op::Lt: { const int a = use(in.a), b = opb(); bd.fcmgt(S0, b, a); bd.and_(def(in.dst), S0, V1); break; }
        case Op::Le: { const int a = use(in.a), b = opb(); bd.fcmge(S0, b, a); bd.and_(def(in.dst), S0, V1); break; }
        case Op::Eq: { const int a = use(in.a), b = use(in.b); bd.fcmeq(S0, a, b); bd.and_(def(in.dst), S0, V1); break; }
        case Op::Ne: {
            const int a = use(in.a), b = use(in.b);
            bd.fcmeq(S0, a, b);
            bd.mvn(S0, S0);
            bd.and_(def(in.dst), S0, V1);
            break;
        }
        case Op::Select: {  // a != 0 ? b : c (NaN != 0)
            const int a = use(in.a), b = use(in.b), c = use(in.c);
            bd.fcmeq0(S0, a);
            bd.mvn(S0, S0);
            bd.bsl(S0, b, c);
            bd.mov(def(in.dst), S0);
            break;
        }
        case Op::Neg: { const int a = use(in.a); bd.fneg(def(in.dst), a); break; }
        case Op::Abs: { const int a = use(in.a); bd.fabs(def(in.dst), a); break; }
        case Op::Sqrt: { const int a = use(in.a); bd.fsqrt(def(in.dst), a); break; }
        case Op::Floor: { const int a = use(in.a); bd.frintm(def(in.dst), a); break; }
        case Op::Trunc: { const int a = use(in.a); bd.frintz(def(in.dst), a); break; }
        default: return {};
        }
        if (fail) return {};
    }
    if (!out) {
        for (size_t r = 0; r < NR; r++)
            if (written[r]) bd.str_q(vr[r], 0, u32(r) * ROW);
    } else {
        // Every value is in a register before the first store (an output may be a slot stored earlier).
        std::vector<int> nw(D), old(D);
        for (size_t o = 0; o < D; o++) nw[o] = use(out[o]);
        if (fail) return {};
        for (size_t o = 0; o < D; o++)
            if (written[o]) return {};  // a then section never writes an input slot; refuse rather than guess
        if (!blend) {
            for (size_t o = 0; o < D; o++) bd.str_q(nw[o], 0, u32(o) * ROW);
            goto done;
        }
        for (size_t o = 0; o < D; o++) old[o] = use(u16(o));
        {
        const int c = use(cond);
        if (fail) return {};
        if (written[cond]) return {};   // the condition must be the one `pre` computed (single-program path)
        bd.fcmeq0(S1, c);
        bd.mvn(S1, S1);  // cond != 0
        for (size_t o = 0; o < D; o++) {
            bd.mov(S2, S1);
            bd.bsl(S2, nw[o], old[o]);
            bd.str_q(S2, 0, u32(o) * ROW);
        }
        }
    }
    done:
    // Prologue: 1.0, immediates and constant rows; then the loop over JIT_W / 2 pairs of lanes.
    const double one = 1.0;
    u64 ob;
    std::memcpy(&ob, &one, 8);
    as.mov_imm64(9, ob);
    as.dup_x(V1, 9);
    for (auto [v, b] : hoist_imm) { as.mov_imm64(9, b); as.dup_x(v, 9); }
    for (auto [v, r] : hoist_row) as.ldr_q(v, 0, u32(r) * ROW);
    as.movz(1, JIT_W / 2, 0);
    const size_t loop = as.w.size();
    as.w.insert(as.w.end(), bd.w.begin(), bd.w.end());
    as.add_imm(0, 0, 16);
    as.subs_imm(1, 1, 1);
    as.bne_to(loop);
    as.ret();
    return as.w;
}
#endif

// Test register file: every lane a different mix of awkward and ordinary values; constant rows uniform.
void jit_fill(std::vector<double> &R, size_t NR, u16 cbase, const std::vector<double> &consts, u32 seed) {
    static const double special[] = {0.0, -0.0, 1.0, -1.0, 2.0, 0.5, 4.0, 1e-310, -1e-310, 1e300, -1e300,
                                     std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
                                     std::numeric_limits<double>::quiet_NaN(), 3.75, -2.25};
    u64 x = 0x9E3779B97F4A7C15ull ^ seed;
    for (size_t r = 0; r < NR; r++)
        for (int j = 0; j < JIT_W; j++) {
            x ^= x << 13, x ^= x >> 7, x ^= x << 17;
            double v = (x & 3) == 0 ? special[(x >> 8) % 16] : (double(int64_t(x >> 11) % 2000001) - 1000000.0) / 4096.0;
            R[r * JIT_W + j] = v;
        }
    for (size_t c = 0; c < consts.size() && cbase + c < NR; c++) std::fill_n(R.data() + (cbase + c) * JIT_W, JIT_W, consts[c]);
}

bool same_bits(const double *a, const double *b, size_t n) { return std::memcmp(a, b, n * sizeof(double)) == 0; }

#if PARROCHA_X64_JIT
// What a loop kernel computes (x64_emit_loop), with exec_blk: the check's reference.
u64 loop_ref(const Program &pr, double *R, LoopCtl &c) {
    constexpr int W = JIT_W;
    const size_t D = pr.din;
    auto bits = [](double v) { u64 x; std::memcpy(&x, &v, 8); return x; };
    for (u64 p = 0;;) {
        exec_blk<W>(pr.pre, R, 0, 4, nullptr);
        u64 any = 0;
        for (int j = 0; j < 4; j++) {
            c.fz[j] = R[size_t(pr.cond) * W + size_t(j)] == 0 ? ~u64(0) : 0;
            any |= c.fz[j] & c.live[j];
        }
        if (any) { c.reason = 1; return p; }
        exec_blk<W>(pr.then_, R, 0, 4, nullptr);
        any = 0;
        for (int j = 0; j < 4; j++) {
            bool e1 = true, et = true;
            for (size_t o = 0; o < D; o++) {
                if (pr.out_then[o] == o) continue;
                if (pr.counters >> o & 1) continue;
                const u64 nb = bits(R[size_t(pr.out_then[o]) * W + size_t(j)]);
                e1 = e1 && nb == bits(R[o * W + size_t(j)]);
                et = et && nb == bits(c.tort[o][j]);
            }
            c.eq1[j] = e1 ? ~u64(0) : 0;
            c.eqt[j] = et ? ~u64(0) : 0;
            any |= (c.eq1[j] | c.eqt[j]) & c.seek[j];
        }
        if (any)
            for (size_t o = 0; o < D; o++)
                for (int j = 0; j < 4; j++) c.prev[o][j] = R[o * W + size_t(j)];
        double nv[16][4];
        for (size_t o = 0; o < D; o++)
            for (int j = 0; j < 4; j++) nv[o][j] = R[size_t(pr.out_then[o]) * W + size_t(j)];
        for (size_t o = 0; o < D; o++)
            for (int j = 0; j < 4; j++) R[o * W + size_t(j)] = nv[o][j];
        p++;
        if (any) { c.reason = 2; return p; }
        const u64 P = c.P + p;
        for (int j = 0; j < 4; j++) {
            if (!c.seek[j] || c.nsave[j] != P) continue;
            for (size_t o = 0; o < D; o++)
                if (pr.out_then[o] != o) c.tort[o][j] = R[o * W + size_t(j)];
            c.b0[j] = P;
            if (c.pw[j] < std::max<u64>(32, (P - c.s0[j]) / 16)) c.pw[j] *= 2;
            c.nsave[j] = P + c.pw[j];
        }
        if (p == c.maxp) { c.reason = 0; return p; }
    }
}

// A loop kernel against loop_ref on awkward values: some runs to maxp (no live or seeking lane), some stopped
// by a condition or an equality (tortoises copied from the state or from the first period's result).
bool loop_check(const Program &pr, u64 (*fn)(double *, void *), size_t NR, u16 cbase, const std::vector<double> &consts,
                std::vector<double> &R1, std::vector<double> &R2) {
    constexpr int W = JIT_W;
    const size_t D = pr.din;
    for (u32 seed = 1; seed <= 24; seed++) {
        jit_fill(R1, NR, cbase, consts, seed);
        alignas(32) LoopCtl a{}, b{};
        a.maxp = 1 + seed % 5;
        for (int j = 0; j < 4; j++) {
            a.live[j] = (seed % 3 == 0 || (seed >> j & 1)) ? 0 : ~u64(0);
            a.seek[j] = (seed % 4 == 0 || (seed >> (j + 1) & 1)) ? ~u64(0) : 0;
        }
        a.P = 1000 + seed;
        for (int j = 0; j < 4; j++) {  // saves due within the first periods in some lanes
            a.s0[j] = a.P - 40 * u64(j) * seed;
            a.b0[j] = a.P - 3;
            a.pw[j] = u64(4) << j;
            a.nsave[j] = a.P + 1 + u64(j + seed) % 3;
        }
        for (size_t o = 0; o < D; o++)
            for (int j = 0; j < 4; j++) a.tort[o][j] = R1[o * W + size_t(j)];
        if (seed % 6 == 5) {  // tortoises at the first period's result (an equality after one period)
            R2 = R1;
            exec_blk<W>(pr.pre, R2.data(), 0, 4, nullptr);
            exec_blk<W>(pr.then_, R2.data(), 0, 4, nullptr);
            for (size_t o = 0; o < D; o++)
                for (int j = 0; j < 4; j++) a.tort[o][j] = R2[size_t(pr.out_then[o]) * W + size_t(j)];
        }
        b = a;
        R2 = R1;
        const u64 pa = loop_ref(pr, R1.data(), a), pb = fn(R2.data(), &b);
        if (pa != pb || a.reason != b.reason) return false;
        for (size_t o = 0; o < D; o++)
            if (!same_bits(R1.data() + o * W, R2.data() + o * W, 4)) return false;
        if (a.reason == 1 && std::memcmp(a.fz, b.fz, sizeof a.fz) != 0) return false;
        if (a.reason == 2 && (std::memcmp(a.eq1, b.eq1, sizeof a.eq1) != 0 || std::memcmp(a.eqt, b.eqt, sizeof a.eqt) != 0 ||
                              std::memcmp(a.prev, b.prev, sizeof(double) * 4 * D) != 0))
            return false;
        if (std::memcmp(a.b0, b.b0, sizeof a.b0) != 0 || std::memcmp(a.pw, b.pw, sizeof a.pw) != 0 ||
            std::memcmp(a.nsave, b.nsave, sizeof a.nsave) != 0 || std::memcmp(a.tort, b.tort, sizeof(double) * 4 * D) != 0)
            return false;
    }
    return true;
}
#endif

}  // namespace
#endif

#if PARROCHA_AVX2
// Program::skip_G / skip_E: skip_approx_all's error formulas run once on magnitude bounds instead of per lane.
// Per op an upper bound M on the magnitude of the value (approximate and exact alike) and E on the error, from
// inputs of magnitude <= G and error 0: the same terms as skip_approx_all with |value| replaced by M (+, -: the
// errors added, plus the rounding term U·(M + E); ·: Ma·Eb + Mb·Ea + Ea·Eb; sin and cos: magnitude 1 + 2e-4,
// error 2e-4 + E·pi/180, only while M < 2^40). The largest G (2^30 down to 1) whose comparison error is within
// twice that for G = 1 is kept; none when even that is not finite.
void skip_static(Program &pr) {
    const size_t n = pr.skip.size();
    std::vector<u16> in;
    for (const Program::SkipOp &o : pr.skip) {
        if (o.op == Op::Const) continue;
        const bool unary = o.op == Op::Neg || o.op == Op::Abs || o.op == Op::Sin || o.op == Op::Cos;
        for (i32 a : {o.a, (o.bimm || unary) ? 0 : o.b})
            if (a < 0 && std::find(in.begin(), in.end(), u16(-1 - a)) == in.end()) in.push_back(u16(-1 - a));
    }
    const double U = 0x1p-51, TINY = 1e-300;
    auto bound = [&](double G) -> double {  // the comparison's error bound for inputs within G; -1 if none
        std::vector<double> M(n), E(n);
        auto mag = [&](i32 a) { return a >= 0 ? M[size_t(a)] : G; };
        auto err = [&](i32 a) { return a >= 0 ? E[size_t(a)] : 0.0; };
        auto rnd = [&](double e, double m) { return (e + U * (m + e)) * (1 + 1e-12) + TINY; };
        for (size_t i = 0; i < n; i++) {
            const Program::SkipOp &o = pr.skip[i];
            const double ma = mag(o.a), ea = err(o.a);
            const double mb = o.bimm ? std::fabs(o.kb) : mag(o.b), eb = o.bimm ? 0.0 : err(o.b);
            double m = 0, e = 0;
            switch (o.op) {
            case Op::Const: m = std::fabs(o.kb); e = 0; break;
            case Op::Add: case Op::Sub: m = (ma + ea + mb + eb) * (1 + 1e-12); e = rnd(ea + eb, m); break;
            case Op::Mul: case Op::MulAddK: {
                const double mp = (ma + ea) * (mb + eb) * (1 + 1e-12);
                const double pe = ((ma + ea) * eb + (mb + eb) * ea + ea * eb) * (1 + 1e-12);
                if (o.op == Op::Mul) { m = mp; e = rnd(pe, m); }
                else { m = (mp + std::fabs(o.kb)) * (1 + 1e-12); e = rnd(rnd(pe, mp), m); }
                break;
            }
            case Op::Neg: case Op::Abs: m = ma; e = ea; break;
            case Op::Sin: case Op::Cos:
                if (!(ma + ea < 0x1p40)) return -1;
                m = 1 + 2e-4;
                e = (2e-4 + ea * 0.017453292519943295 * (1 + 1e-12)) * (1 + 1e-12);
                break;
            case Op::Lt: case Op::Le:
                if (i32(i) != pr.skip_cond) { m = 1; e = 0; break; }
                {
                    const double need = (ea + eb) * (1 + 1e-9) * (1 + 1e-9) + TINY;
                    return std::isfinite(need) ? need : -1;
                }
            default: return -1;
            }
            if (!std::isfinite(m) || !std::isfinite(e)) return -1;
            M[i] = m, E[i] = e;
        }
        return -1;
    };
    const double e1 = bound(1.0);
    if (e1 < 0) return;
    for (double G = 0x1p30; G >= 1.0; G *= 0x1p-2) {
        const double e = bound(G);
        if (e >= 0 && e <= 2 * e1) {
            pr.skip_in = std::move(in);
            pr.skip_G = G;
            pr.skip_E = e;
            return;
        }
    }
}
#endif

// Program::mandel. pre and then evaluated over polynomials of degree <= 2 in the stack slots, every coefficient
// computed exactly (else no match: a spelling whose real polynomial is z² + c, never one that only rounds to it);
// then the outputs and the condition compared with the quadratic step; then a bound on the instructions'
// roundings, from magnitudes, for |zx|, |zy| <= ZB and |cx|, |cy| <= CB.
namespace {
struct MPoly {
    bool ok = false;
    double c0 = 0, l[16] = {}, q[16][16] = {};  // q[i][j], i <= j: the coefficient of slot i · slot j
    int deg = 0;
};
inline bool ex_add(double a, double b, double &r) {
    r = a + b;
    const double bb = r - a;
    return (a - (r - bb)) + (b - bb) == 0 && std::isfinite(r);
}
inline bool ex_mul(double a, double b, double &r) {
    r = a * b;
    return std::fma(a, b, -r) == 0 && std::isfinite(r);
}
bool mp_add(const MPoly &a, const MPoly &b, double sb, MPoly &z, int D) {
    z = MPoly{};
    bool ok = a.ok && b.ok && ex_add(a.c0, sb * b.c0, z.c0);
    for (int i = 0; i < D && ok; i++) {
        ok &= ex_add(a.l[i], sb * b.l[i], z.l[i]);
        for (int j = i; j < D && ok; j++) ok &= ex_add(a.q[i][j], sb * b.q[i][j], z.q[i][j]);
    }
    z.deg = std::max(a.deg, b.deg);
    z.ok = ok;
    return ok;
}
bool mp_mul(const MPoly &a, const MPoly &b, MPoly &z, int D) {
    z = MPoly{};
    if (!a.ok || !b.ok || a.deg + b.deg > 2) return false;
    bool ok = ex_mul(a.c0, b.c0, z.c0);
    auto acc = [&](double &t, double u, double v) {
        double p, s;
        ok &= ex_mul(u, v, p) && ex_add(t, p, s);
        t = s;
    };
    for (int i = 0; i < D && ok; i++) {
        acc(z.l[i], a.c0, b.l[i]);
        acc(z.l[i], b.c0, a.l[i]);
        for (int j = i; j < D && ok; j++) {
            acc(z.q[i][j], a.c0, b.q[i][j]);
            acc(z.q[i][j], b.c0, a.q[i][j]);
        }
        for (int j = 0; j < D && ok; j++) acc(z.q[std::min(i, j)][std::max(i, j)], a.l[i], b.l[j]);
    }
    z.deg = a.deg + b.deg;
    z.ok = ok;
    return ok;
}
}  // namespace

void plan_trap(Type4::Impl &I) {
    static const bool off = getenv("PARROCHA_NOMANDEL") != nullptr;
    // Per register what `pre` left in it: a slot, a constant, slot·k, sin(slot·k), a product of two such sines,
    // a comparison k < (<=) that product; anything else unknown.
    enum Kind : u8 { Unknown, Slot, Konst, Lin, Sine, Prod, Cmp };
    struct T { Kind kind = Unknown; u8 s = 0, s2 = 0; double k = 0, k2 = 0, u = 0; };
    for (Program &pr : I.programs) {
        pr.trap = TrapTest{};
        if (off || !pr.has_if || pr.din > 16) continue;
        std::vector<T> t(size_t(I.max_regs) + I.consts.size());
        for (int g = 0; g < pr.din; g++) t[size_t(g)] = T{Slot, u8(g)};
        for (size_t k = 0; k < I.consts.size(); k++) t[I.max_regs + k] = T{Konst, 0, 0, I.consts[k]};
        for (const Instr &in : pr.pre) {
            const T kb{Konst, 0, 0, in.kb}, &a = t[in.a], &b = in.bimm ? kb : t[in.b];
            T z;
            switch (in.op) {
            case Op::Const: z = T{Konst, 0, 0, in.k}; break;
            case Op::Mul:
                if (a.kind == Slot && b.kind == Konst) z = T{Lin, a.s, 0, b.k};
                else if (a.kind == Konst && b.kind == Slot) z = T{Lin, b.s, 0, a.k};
                else if (a.kind == Sine && b.kind == Sine) z = T{Prod, a.s, b.s, a.k, b.k};
                break;
            case Op::Sin:
                if (a.kind == Lin) z = T{Sine, a.s, 0, a.k};
                break;
            case Op::Lt: case Op::Le:  // a < b (<=)
                if (a.kind == Konst && b.kind == Prod) z = b, z.kind = Cmp, z.u = a.k;
                break;
            default: break;
            }
            t[in.dst] = z;
        }
        const T &c = t[pr.cond];
        if (c.kind == Cmp && std::isfinite(c.k) && std::isfinite(c.k2) && std::isfinite(c.u))
            pr.trap = TrapTest{true, c.s, c.s2, c.k, c.k2, c.u};
    }
}

// teseo's classify (trap_cycle.rs), its "never fires" answer, with its slack (1e-6 degrees on the angles, 1e-9
// on the sine bounds): true when the trap test is false for every state whose slots sx, sy are within r of ps,
// pt. Not proven for rounded arithmetic, though the slack is far above the roundings of the angles and sines.
bool trap_never(const TrapTest &tt, double ps, double pt, double r) {
    struct Range { double lo, hi; int sign; };  // |sin| within [lo, hi]; its sign, 0 if it may change
    auto range = [](double angle, double spread) -> Range {
        constexpr double D2R = 3.14159265358979323846 / 180.0;
        if (!(std::fabs(angle) < 1e15)) return {0, 1, 0};
        const double turns = std::nearbyint(angle / 180.0), red = angle - 180.0 * turns;
        const int flip = std::fmod(turns, 2.0) == 0 ? 1 : -1;
        spread += 1e-6;
        const double lo = red - spread, hi = red + spread;
        if (!(spread < 90) || hi > 180 || lo < -180) return {0, 1, 0};
        auto fold = [](double d) { return std::min(d, 180.0 - d); };
        auto sin_upper = [](double y) { const double y2 = y * y; return y * (1 - y2 * (1.0 / 6 - y2 * (1.0 / 120))); };
        auto sin_lower = [](double y) { const double y2 = y * y; return y * (1 - y2 * (1.0 / 6)); };
        const double nr = std::min(std::fabs(lo), std::fabs(hi)), fr = std::max(std::fabs(lo), std::fabs(hi));
        const double top = (lo <= 90 && hi >= 90) || (lo <= -90 && hi >= -90) ? 1.0 : sin_upper(std::max(fold(nr), fold(fr)) * D2R);
        if (lo <= 0 && hi >= 0) return {0, top, 0};
        return {sin_lower(std::min(fold(nr), fold(fr)) * D2R), top, flip * (hi < 0 ? -1 : 1)};
    };
    const Range x = range(ps * tt.fx, r * std::fabs(tt.fx)), y = range(pt * tt.fy, r * std::fabs(tt.fy));
    return (x.sign * y.sign == -1 && tt.u >= 0) || x.hi * y.hi < tt.u - 1e-9;
}

void plan_mandel(Type4::Impl &I) {
    static const bool off = getenv("PARROCHA_NOMANDEL") != nullptr;
    for (Program &pr : I.programs) {
        pr.mandel = MandelStep{};
        const int D = pr.din;
        if (off || !pr.has_if || !pr.identity_on_false || D < 4 || D > 16 || pr.out_then.size() != size_t(D) ||
            pr.pre.size() + pr.then_.size() > 64)
            continue;
        const size_t NR = size_t(I.max_regs) + I.consts.size();
        std::vector<MPoly> P(NR);
        std::vector<u8> cmp_le(NR, 2);  // a comparison's result: 0 Lt, 1 Le, 2 none
        std::vector<u16> cmp_a(NR, 0);
        std::vector<MPoly> cmp_pa(NR), cmp_pb(NR);
        for (int s = 0; s < D; s++) P[size_t(s)].ok = true, P[size_t(s)].l[s] = 1, P[size_t(s)].deg = 1;
        for (size_t k = 0; k < I.consts.size(); k++) P[I.max_regs + k].ok = true, P[I.max_regs + k].c0 = I.consts[k];
        bool fine = true;
        auto run = [&](const std::vector<Instr> &code) {
            for (const Instr &in : code) {
                if (in.op >= Op::IAdd) { fine = false; return; }
                MPoly kb;
                kb.ok = true, kb.c0 = in.kb;
                const MPoly &a = P[in.a], &b = in.bimm ? kb : P[in.b];
                MPoly z;
                cmp_le[in.dst] = 2;
                switch (in.op) {
                case Op::Const: z.ok = true, z.c0 = in.k; break;
                case Op::Add: mp_add(a, b, 1, z, D); break;
                case Op::Sub: mp_add(a, b, -1, z, D); break;
                case Op::Mul: mp_mul(a, b, z, D); break;
                case Op::Neg: { MPoly zero; zero.ok = true; mp_add(zero, a, -1, z, D); break; }
                case Op::MulAddK: {
                    MPoly p;
                    kb.c0 = in.kb;
                    if (mp_mul(a, P[in.b], p, D)) mp_add(p, kb, 1, z, D);
                    break;
                }
                case Op::Lt: case Op::Le:
                    cmp_le[in.dst] = in.op == Op::Le;
                    cmp_a[in.dst] = in.a;
                    cmp_pa[in.dst] = a, cmp_pb[in.dst] = b;
                    break;
                default: break;  // not a polynomial: z.ok stays false
                }
                P[in.dst] = z;
            }
        };
        run(pr.pre);
        if (!fine || cmp_le[pr.cond] == 2) continue;
        const MPoly pa = cmp_pa[pr.cond], pb = cmp_pb[pr.cond];
        const bool le = cmp_le[pr.cond] == 1;
        const u16 sreg = cmp_a[pr.cond];
        run(pr.then_);
        if (!fine) continue;
        auto out = [&](int o) -> const MPoly & { return P[pr.out_then[size_t(o)]]; };
        // q, l, c0 equal to the given terms and zero elsewhere.
        auto is = [&](const MPoly &p, std::initializer_list<std::tuple<int, int, double>> qs, std::initializer_list<std::pair<int, double>> ls, double c0) {
            if (!p.ok || p.c0 != c0) return false;
            for (int i = 0; i < D; i++) {
                double want = 0;
                for (auto [s, v] : ls) if (s == i) want = v;
                if (p.l[i] != want) return false;
                for (int j = i; j < D; j++) {
                    double wq = 0;
                    for (auto [s, t, v] : qs) if (std::min(s, t) == i && std::max(s, t) == j) wq += v;
                    if (p.q[i][j] != wq) return false;
                }
            }
            return true;
        };
        auto lin_slot = [&](const MPoly &p, int not1, int not2) {  // the single slot with linear coefficient 1
            int r = -1;
            for (int i = 0; i < D; i++)
                if (p.l[i] != 0) {
                    if (p.l[i] != 1 || r >= 0 || i == not1 || i == not2) return -1;
                    r = i;
                }
            return r;
        };
        MandelStep m;
        for (int X = 0; X < D && !m.ok; X++)
            for (int Y = 0; Y < D && !m.ok; Y++) {
                if (X == Y || !out(X).ok || !out(Y).ok) continue;
                const int cx = lin_slot(out(X), X, Y), cy = lin_slot(out(Y), X, Y);
                if (cx < 0 || cy < 0 || cx == cy) continue;
                if (!is(out(X), {{X, X, 1}, {Y, Y, -1}}, {{cx, 1}}, 0) || !is(out(Y), {{X, Y, 2}}, {{cy, 1}}, 0)) continue;
                if (!is(pa, {{X, X, 1}, {Y, Y, 1}}, {}, 0) || !pb.ok || pb.deg != 0 || !(pb.c0 > 0)) continue;
                bool rest = true;
                for (int o = 0; o < D && rest; o++) {
                    if (o == X || o == Y) continue;
                    const bool cnt = (pr.counters >> o & 1) && o < int(pr.count_k.size());
                    rest = is(out(o), {}, {{o, 1}}, cnt ? pr.count_k[size_t(o)] : 0.0);
                }
                if (!rest) continue;
                m.ok = true, m.le = le, m.x = u8(X), m.y = u8(Y), m.cx = u8(cx), m.cy = u8(cy), m.K = pb.c0;
            }
        if (!m.ok) continue;
        // Roundings: per register a bound M on the exact value and E on the computed value's distance from it.
        std::vector<double> Mg(NR, INFINITY), Eg(NR, INFINITY);
        for (int s = 0; s < D; s++) Mg[size_t(s)] = INFINITY, Eg[size_t(s)] = 0;
        Mg[m.x] = Mg[m.y] = MandelStep::ZB, Mg[m.cx] = Mg[m.cy] = MandelStep::CB;
        for (size_t k = 0; k < I.consts.size(); k++) Mg[I.max_regs + k] = std::fabs(I.consts[k]), Eg[I.max_regs + k] = 0;
        constexpr double u = 0x1p-53;
        double ecmp = INFINITY;
        auto mag = [&](const std::vector<Instr> &code) {
            for (const Instr &in : code) {
                const double ma = Mg[in.a], ea = Eg[in.a];
                const double mb = in.bimm ? std::fabs(in.kb) : Mg[in.b], eb = in.bimm ? 0 : Eg[in.b];
                double M = INFINITY, E = INFINITY;
                switch (in.op) {
                case Op::Const: M = std::fabs(in.k), E = 0; break;
                case Op::Add: case Op::Sub: M = ma + mb, E = ea + eb + u * (ma + ea + mb + eb); break;
                case Op::Mul: M = ma * mb, E = ma * eb + mb * ea + ea * eb + u * (ma + ea) * (mb + eb); break;
                case Op::Neg: M = ma, E = ea; break;
                case Op::MulAddK: {
                    const double m2 = Mg[in.b], e2 = Eg[in.b], pm = ma * m2, pe = ma * e2 + m2 * ea + ea * e2 + u * (ma + ea) * (m2 + e2);
                    M = pm + std::fabs(in.kb), E = pe + u * (pm + pe + std::fabs(in.kb));
                    break;
                }
                case Op::Lt: case Op::Le:
                    if (in.dst == pr.cond) ecmp = ea + eb;
                    break;
                default: break;
                }
                Mg[in.dst] = M, Eg[in.dst] = E;
            }
        };
        mag(pr.pre);
        mag(pr.then_);
        (void)sreg;
        const double ex = Eg[pr.out_then[m.x]], ey = Eg[pr.out_then[m.y]];
        if (!(ex < 1e-6 && ey < 1e-6 && ecmp < 1e-6)) continue;
        m.eta = std::hypot(ex, ey) * (1 + 1e-12);
        m.eta_cond = ecmp * (1 + 1e-12);
        pr.mandel = m;
    }
}

// Impl::live, backwards from the outputs (the final stack's slots): a unit reads its condition's slots and, for
// each output slot read later, the slots that output reads. Not computed for very long sequences (memory).
void plan_live(Type4::Impl &I, int nout) {
    static const bool off = getenv("PARROCHA_NOMANDEL") != nullptr;
    I.live.clear();
    const size_t N = I.seq.size();
    if (off || N > (size_t(1) << 20)) return;
    I.live.resize(N + 1);
    I.live[N] = nout >= 64 ? ~u64(0) : (u64(1) << nout) - 1;
    for (size_t p = N; p-- > 0;) {
        const Program &pr = I.programs[I.seq[p]];
        const u64 out = I.live[p + 1];
        u64 in = pr.dep_cond;
        if (pr.dep_out.size() != pr.out_then.size()) in = ~u64(0);
        else
            for (size_t o = 0; o < pr.dep_out.size(); o++)
                if (out >> std::min<size_t>(o, 63) & 1) in |= pr.dep_out[o];
        I.live[p] = in;
    }
}

void plan_skip(Type4::Impl &I) {
#if !PARROCHA_AVX2
    (void)I;  // the bounds and the exact evaluation are written for AVX2 only
    return;
#else
    static const bool off = getenv("PARROCHA_NOSKIP") != nullptr;
    if (off || I.has_int) return;
    const u16 cbase = I.max_regs;
    // The registers an instruction reads (r[0..n)).
    auto reads = [](const Instr &in, u16 *r) {
        int n = 0;
        switch (in.op) {
        case Op::Slot: case Op::Const: break;
        case Op::Select: r[n++] = in.a; r[n++] = in.b; r[n++] = in.c; break;
        case Op::MulAddK: r[n++] = in.a; r[n++] = in.b; break;
        default:
            r[n++] = in.a;
            if (in.op >= Op::Add && in.op <= Op::Shift && !in.bimm) r[n++] = in.b;
            if (in.op == Op::AddModK && !in.bimm) r[n++] = in.b;
            break;
        }
        return n;
    };
    // Every program reads a temporary only after writing it itself (in pre, or pre then a branch), so a
    // register a skipped `pre` leaves stale is read by no other program; its own branches are checked below.
    for (const Program &pr : I.programs) {
        std::vector<u8> wp(cbase, 0);
        auto ok_sec = [&](const std::vector<Instr> &code, std::vector<u8> &w) {
            for (const Instr &in : code) {
                u16 r[3];
                for (int k = 0, n = reads(in, r); k < n; k++)
                    if (r[k] >= pr.din && r[k] < cbase && !w[r[k]]) return false;
                if (in.dst < cbase) w[in.dst] = 1;
            }
            return true;
        };
        if (!ok_sec(pr.pre, wp)) return;
        for (int br = 0; br < 2; br++) {
            std::vector<u8> w = wp;
            if (!ok_sec(br ? pr.else_ : pr.then_, w)) return;
            for (u16 o : br ? pr.out_else : pr.out_then)
                if (o >= pr.din && o < cbase && !w[o]) return;
        }
    }
    int nplan = 0;
    for (Program &pr : I.programs) {
        if (!pr.has_if || !pr.identity_on_false || pr.out_then.size() != pr.din || pr.pre.empty() || pr.pre.size() > 64) continue;
        bool trig = false, ok = true;
        std::vector<i32> def(cbase, -1);
        std::vector<Program::SkipOp> ops;
        i32 cond_op = -1;
        auto opnd = [&](u16 r) { return r < cbase && def[r] >= 0 ? def[r] : -1 - i32(r); };
        for (size_t i = 0; i < pr.pre.size() && ok; i++) {
            const Instr &in = pr.pre[i];
            switch (in.op) {
            case Op::Const: case Op::Add: case Op::Sub: case Op::Mul: case Op::MulAddK: case Op::Neg: case Op::Abs:
            case Op::Lt: case Op::Le: break;
            case Op::Sin: case Op::Cos: trig = true; break;
            default: ok = false; continue;
            }
            u16 r[3];
            for (int k = 0, n = reads(in, r); k < n; k++)
                if (r[k] < cbase && def[r[k]] >= 0 && (pr.pre[size_t(def[r[k]])].op == Op::Lt || pr.pre[size_t(def[r[k]])].op == Op::Le))
                    ok = false;  // a comparison feeding arithmetic: not bounded here
            Program::SkipOp o{in.op, in.bimm, in.op == Op::Const ? 0 : opnd(in.a),
                              (in.bimm || in.op == Op::Const || in.op == Op::Neg || in.op == Op::Abs || in.op == Op::Sin || in.op == Op::Cos) ? 0 : opnd(in.b),
                              in.op == Op::Const ? in.k : in.kb};
            ops.push_back(o);
            if (in.dst >= cbase || in.dst < pr.din) { ok = false; break; }  // a skipped pre must not owe a write
            def[in.dst] = i32(i);
            if (in.dst == pr.cond) cond_op = (in.op == Op::Lt || in.op == Op::Le) ? i32(i) : -1;
        }
        if (!ok || !trig || cond_op < 0) continue;
        // Nothing `pre` wrote but the condition is read by then (before then writes it) or the outputs.
        std::vector<u8> w(cbase, 0);
        bool dead = true;
        for (const Instr &in : pr.then_) {
            u16 r[3];
            for (int k = 0, n = reads(in, r); k < n; k++)
                if (r[k] >= pr.din && r[k] < cbase && def[r[k]] >= 0 && r[k] != pr.cond && !w[r[k]]) dead = false;
            if (in.dst < cbase) w[in.dst] = 1;
        }
        for (u16 o : pr.out_then)
            if (o >= pr.din && o < cbase && def[o] >= 0 && !w[o]) dead = false;
        for (u16 o : pr.out_else)
            if (o >= pr.din && o < cbase && def[o] >= 0) dead = false;
        if (!dead) continue;
        pr.skip = std::move(ops);
        pr.skip_cond = cond_op;
        skip_static(pr);
        nplan++;
    }
    if (getenv("PARROCHA_TRAZA")) fprintf(stderr, "type4 skip: %d programs\n", nplan);
#endif
}

void jit_programs(Type4::Impl &I) {
#if PARROCHA_A64_JIT || PARROCHA_X64_JIT
    static const bool off = getenv("PARROCHA_NOJIT") != nullptr;
    static const bool traza = getenv("PARROCHA_TRAZA") != nullptr;
    if (off || I.has_int) return;
    const size_t NR = size_t(I.max_regs) + I.consts.size();
    std::vector<double> R1(NR * JIT_W), R2(NR * JIT_W);
    int npre = 0, nthen = 0, nbad = 0;
    for (Program &pr : I.programs) {
        if (!pr.has_if || !pr.identity_on_false || pr.out_then.size() != pr.din) continue;
        for (int sec = 0; sec < 3; sec++) {  // pre, then (blended), then (every lane)
            const std::vector<Instr> &code = sec == 0 ? pr.pre : pr.then_;
            if (sec == 0 && code.empty()) continue;
#if PARROCHA_A64_JIT
            std::vector<u32> w = jit_emit(code, NR, I.max_regs, sec == 0 ? nullptr : pr.out_then.data(), pr.din, pr.cond, sec != 2);
            if (w.empty()) continue;
            auto mem = std::make_unique<a64::ExecMem>(w);
#else
            std::vector<u8> w = x64_emit(code, NR, I.max_regs, sec == 0 ? nullptr : pr.out_then.data(), pr.din, pr.cond, sec != 2);
            if (w.empty()) continue;
            auto mem = std::make_unique<X64Mem>(w);
#endif
            if (!mem->ok()) continue;
            auto fn = reinterpret_cast<void (*)(double *, int)>(const_cast<void *>(mem->entry()));
            bool ok = true;
            for (u32 seed = 1; seed <= 4 && ok; seed++) {
                jit_fill(R1, NR, I.max_regs, I.consts, seed);
                R2 = R1;
                if (sec == 0) {
                    exec_blk<JIT_W>(code, R1.data(), 0, JIT_W, nullptr);
                    fn(R2.data(), JIT_W / 4);
                    ok = same_bits(R1.data(), R2.data(), NR * JIT_W);
                } else {
                    std::vector<double> c(R1.begin() + size_t(pr.cond) * JIT_W, R1.begin() + size_t(pr.cond + 1) * JIT_W);
                    exec_blk<JIT_W>(code, R1.data(), 0, JIT_W, nullptr);
                    std::vector<double> st(pr.din * JIT_W);
                    for (size_t o = 0; o < pr.din; o++)
                        for (int j = 0; j < JIT_W; j++)
                            st[o * JIT_W + j] = c[j] != 0 || sec == 2 ? R1[size_t(pr.out_then[o]) * JIT_W + j] : R1[o * JIT_W + j];
                    fn(R2.data(), JIT_W / 4);
                    ok = same_bits(st.data(), R2.data(), pr.din * JIT_W);
                }
            }
            if (!ok) { nbad++; continue; }
            (sec == 0 ? pr.jpre : sec == 1 ? pr.jthen : pr.jthen_all) = fn;
            (sec == 0 ? npre : nthen)++;
#if PARROCHA_A64_JIT
            I.jit.push_back(std::move(mem));
#else
            I.jit64.push_back(std::move(mem));
#endif
        }
    }
#if PARROCHA_X64_JIT
    static const bool no_loop = getenv("PARROCHA_NOJLOOP") != nullptr;
    int nloop = 0;
    for (Program &pr : I.programs) {
        if (no_loop || !pr.brent || !pr.has_if || !pr.identity_on_false || pr.out_then.size() != pr.din || pr.pre.empty()) continue;
        std::vector<u8> w = x64_emit_loop(pr.pre, pr.then_, NR, I.max_regs, pr.out_then.data(), pr.din, pr.cond, pr.counters);
        if (w.empty()) continue;
        auto mem = std::make_unique<X64Mem>(w);
        if (!mem->ok()) continue;
        auto fn = reinterpret_cast<u64 (*)(double *, void *)>(const_cast<void *>(mem->entry()));
        if (!loop_check(pr, fn, NR, I.max_regs, I.consts, R1, R2)) { nbad++; continue; }
        pr.jloop = fn;
        nloop++;
        I.jit64.push_back(std::move(mem));
    }
    if (traza) fprintf(stderr, "type4 jit: %d loop kernels\n", nloop);
#endif
    if (traza) fprintf(stderr, "type4 jit: %d pre, %d then kernels; %d rejected by the check\n", npre, nthen, nbad);
#else
    (void)I;
#endif
}

// Streaming execution of a run of `count` units of one Brent-eligible program (q = 1) whose else branch is the
// identity. A group of W slots holds lanes in an L1-resident register file; each lane iterates on its own and
// leaves the group when its condition turns false (its state is then final: every later unit is the identity),
// when the run ends, or when it has run the remainder after a detected cycle; the next lane takes its slot.
// Per lane this is the batch path's arithmetic and the same Brent (tortoise at the run start, power-of-two
// restarts, bit-for-bit comparison of the non-counter slots, counters advanced by whole cycles): same result.
// Lanes [0, n) of `cur` (stride Type4::LANES) are read and overwritten with the state after the run.
struct StreamOut { u64 lane_units = 0, cycles = 0, boxed = 0, box_tries = 0, margin = 0; };


#if PARROCHA_AVX2
// sin (or cos) of x degrees on 4 lanes within 1.8e-4 of the true function for |x| < 2^40 (the caller bounds no
// other lane). r = x - 360·round(x/360) is exact there (a multiple of 360 below 2^41 taken from a double within
// 181 of it, so a multiple of x's ulp no larger than x), and so is the fold into [-91, 90] (Sterbenz; 90 - |r|
// for |r| < 45 rounds by 7e-15 degrees); the Taylor polynomial to t^7 is within |t|^9/9! < 1.77e-4 of
// sin t for |t| <= 91 degrees, its own roundings near 1e-15 (fused or not).
template <bool want_cos>
inline __m256d sincos_deg4_approx(__m256d x) {
    const __m256d sgn = _mm256_set1_pd(-0.0);
    const __m256d q = _mm256_round_pd(_mm256_mul_pd(x, _mm256_set1_pd(1.0 / 360.0)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256d r = _mm256_sub_pd(x, _mm256_mul_pd(q, _mm256_set1_pd(360.0)));
    const __m256d a = _mm256_andnot_pd(sgn, r);
    __m256d th;
    if constexpr (want_cos) {
        th = _mm256_sub_pd(_mm256_set1_pd(90.0), a);  // cos r = sin(90 - |r|)
    } else {  // sin r = sin(sign(r)·(180 - |r|)) for |r| > 90
        const __m256d f = _mm256_or_pd(_mm256_sub_pd(_mm256_set1_pd(180.0), a), _mm256_and_pd(sgn, r));
        th = _mm256_blendv_pd(r, f, _mm256_cmp_pd(a, _mm256_set1_pd(90.0), _CMP_GT_OQ));
    }
    const __m256d t = _mm256_mul_pd(th, _mm256_set1_pd(0.017453292519943295)), z = _mm256_mul_pd(t, t);
#ifdef __FMA__
    __m256d p = _mm256_fmadd_pd(z, _mm256_set1_pd(-1.0 / 5040.0), _mm256_set1_pd(1.0 / 120.0));
    p = _mm256_fmadd_pd(z, p, _mm256_set1_pd(-1.0 / 6.0));
    return _mm256_fmadd_pd(_mm256_mul_pd(t, z), p, t);
#else
    __m256d p = _mm256_add_pd(_mm256_set1_pd(1.0 / 120.0), _mm256_mul_pd(z, _mm256_set1_pd(-1.0 / 5040.0)));
    p = _mm256_add_pd(_mm256_set1_pd(-1.0 / 6.0), _mm256_mul_pd(z, p));
    return _mm256_add_pd(t, _mm256_mul_pd(_mm256_mul_pd(t, z), p));
#endif
}

// A cheap evaluation of a skip-planned `pre` on all W lanes of R that settles most conditions without the
// exact sine: per op a value and a bound on its distance to what exec_blk computes (the operation's
// own spread from its operands' errors, plus its roundings: 2^-51 of the value, a generous two; sin/cos from sincos_deg4_approx, 1.8e-4 from the true function and the exact kernel 1e-14
// from it, plus pi/180 per degree of input error; no bound for |x| >= 2^40 or NaN). Bit j set where the
// comparison is certain (its operands further apart than both errors); the conditions go to R's cond row,
// where uncertain lanes are for skip_exact to overwrite; truth: bit j set where lane j's comparison came out
// true here. Op by op over the first NG groups of 4 lanes.
// STATIC: no error is tracked per lane; the comparison is certain where its operands are further apart than
// Program::skip_E, plan_skip's bound on their errors for inputs (the registers read) of magnitude at most
// skip_G, and every input is. Only the values are computed: about half the work. v, e: scratch of 64 rows of W.
template <int W, bool STATIC = false>
u64 skip_approx_all(const Program &pr, double *R, u64 &truth, int NG, double (*v)[W], double (*e)[W]) {
    const size_t n = pr.skip.size();
    const __m256d zero = _mm256_setzero_pd(), sgn = _mm256_set1_pd(-0.0), one = _mm256_set1_pd(1.0), U = _mm256_set1_pd(0x1p-51),
                  TINY = _mm256_set1_pd(1e-300), INF = _mm256_set1_pd(std::numeric_limits<double>::infinity());
    auto ab = [&](__m256d x) { return _mm256_andnot_pd(sgn, x); };
    auto rnd = [&](__m256d er, __m256d mag) { return _mm256_add_pd(_mm256_add_pd(er, _mm256_mul_pd(U, _mm256_add_pd(mag, er))), TINY); };
    auto ld = [&](i32 a, int g) { return a >= 0 ? _mm256_load_pd(v[a] + 4 * g) : _mm256_loadu_pd(R + size_t(-1 - a) * W + 4 * g); };
    auto le = [&](i32 a, int g) { return a >= 0 ? _mm256_load_pd(e[a] + 4 * g) : zero; };
    for (size_t i = 0; i < n; i++) {
        const Program::SkipOp &o = pr.skip[i];
        const __m256d kb = _mm256_set1_pd(o.kb);
        switch (o.op) {
        case Op::Const:
            for (int g = 0; g < NG; g++) { _mm256_store_pd(v[i] + 4 * g, kb); if constexpr (!STATIC) _mm256_store_pd(e[i] + 4 * g, zero); }
            break;
        case Op::Add: case Op::Sub:
            for (int g = 0; g < NG; g++) {
                const __m256d a = ld(o.a, g), b = o.bimm ? kb : ld(o.b, g);
                const __m256d r = o.op == Op::Add ? _mm256_add_pd(a, b) : _mm256_sub_pd(a, b);
                _mm256_store_pd(v[i] + 4 * g, r);
                if constexpr (!STATIC) _mm256_store_pd(e[i] + 4 * g, rnd(o.bimm ? le(o.a, g) : _mm256_add_pd(le(o.a, g), le(o.b, g)), ab(r)));
            }
            break;
        case Op::Mul: case Op::MulAddK:
            if constexpr (STATIC) {
                for (int g = 0; g < NG; g++) {
                    const __m256d a = ld(o.a, g), b = o.bimm ? kb : ld(o.b, g), p = _mm256_mul_pd(a, b);
                    _mm256_store_pd(v[i] + 4 * g, o.op == Op::Mul ? p : _mm256_add_pd(p, kb));
                }
                break;
            }
            for (int g = 0; g < NG; g++) {
                const __m256d a = ld(o.a, g), ea = le(o.a, g);
                __m256d r, er;
                if (o.op == Op::Mul && o.bimm) {
                    r = _mm256_mul_pd(a, kb);
                    er = rnd(_mm256_mul_pd(_mm256_set1_pd(std::fabs(o.kb)), ea), ab(r));
                } else {
                    const __m256d b = ld(o.b, g), eb = le(o.b, g);
                    const __m256d pe = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(ab(a), eb), _mm256_mul_pd(ab(b), ea)), _mm256_mul_pd(ea, eb));
                    const __m256d p = _mm256_mul_pd(a, b);
                    if (o.op == Op::Mul) {
                        r = p;
                        er = rnd(pe, ab(r));
                    } else {
                        r = _mm256_add_pd(p, kb);
                        er = rnd(rnd(pe, ab(p)), ab(r));
                    }
                }
                _mm256_store_pd(v[i] + 4 * g, r);
                _mm256_store_pd(e[i] + 4 * g, er);
            }
            break;
        case Op::Neg: case Op::Abs:
            for (int g = 0; g < NG; g++) {
                const __m256d a = ld(o.a, g);
                _mm256_store_pd(v[i] + 4 * g, o.op == Op::Neg ? _mm256_xor_pd(a, sgn) : ab(a));
                if constexpr (!STATIC) _mm256_store_pd(e[i] + 4 * g, le(o.a, g));
            }
            break;
        case Op::Sin: case Op::Cos: {
            const __m256d deg = _mm256_set1_pd(0.017453292519943295 * (1 + 1e-12)), err = _mm256_set1_pd(2e-4), lim = _mm256_set1_pd(0x1p40);
            for (int g = 0; g < NG; g++) {
                const __m256d x = ld(o.a, g), ok = _mm256_cmp_pd(ab(x), lim, _CMP_LT_OQ);  // NaN: not ok
                const __m256d r = o.op == Op::Cos ? sincos_deg4_approx<true>(x) : sincos_deg4_approx<false>(x);
                _mm256_store_pd(v[i] + 4 * g, _mm256_and_pd(r, ok));
                if constexpr (!STATIC) _mm256_store_pd(e[i] + 4 * g, _mm256_blendv_pd(INF, _mm256_add_pd(_mm256_mul_pd(le(o.a, g), deg), err), ok));
            }
            break;
        }
        case Op::Lt: case Op::Le: {
            const bool lt = o.op == Op::Lt;
            if (i32(i) != pr.skip_cond) {  // dead (plan_skip): never read
                for (int g = 0; g < NG; g++) { _mm256_store_pd(v[i] + 4 * g, zero); if constexpr (!STATIC) _mm256_store_pd(e[i] + 4 * g, zero); }
                break;
            }
            const __m256d shrink = _mm256_set1_pd(1 - 0x1p-50), grow = _mm256_set1_pd(1 + 1e-9);
            double *cr = R + size_t(pr.cond) * W;
            u64 cert = 0, tr = 0;
            for (int g = 0; g < NG; g++) {
                const __m256d a = ld(o.a, g), b = o.bimm ? kb : ld(o.b, g);
                const __m256d t = lt ? _mm256_cmp_pd(a, b, _CMP_LT_OQ) : _mm256_cmp_pd(a, b, _CMP_LE_OQ);
                _mm256_storeu_pd(cr + 4 * g, _mm256_and_pd(t, one));
                tr |= u64(unsigned(_mm256_movemask_pd(t))) << (4 * g);
                const __m256d m = _mm256_mul_pd(ab(_mm256_sub_pd(a, b)), shrink);
                if constexpr (STATIC) {
                    // Certain where the operands are further apart than skip_E and every input is within skip_G.
                    const __m256d G = _mm256_set1_pd(pr.skip_G);
                    __m256d c = _mm256_cmp_pd(m, _mm256_set1_pd(pr.skip_E), _CMP_GT_OQ);
                    for (u16 r : pr.skip_in) c = _mm256_and_pd(c, _mm256_cmp_pd(ab(_mm256_loadu_pd(R + size_t(r) * W + 4 * g)), G, _CMP_LE_OQ));
                    cert |= u64(unsigned(_mm256_movemask_pd(c))) << (4 * g);
                    continue;
                }
                const __m256d need = _mm256_add_pd(_mm256_mul_pd(_mm256_add_pd(le(o.a, g), o.bimm ? zero : le(o.b, g)), grow), TINY);
                cert |= u64(unsigned(_mm256_movemask_pd(_mm256_cmp_pd(m, need, _CMP_GT_OQ)))) << (4 * g);
            }
            truth = tr;
            return cert;
        }
        default: truth = 0; return 0;
        }
    }
    truth = 0;
    return 0;
}

// The exact evaluation of a skip-planned `pre` on nc chunks of 4 lanes (ix, 4 per chunk), as exec_blk computes
// it, op by op over the chunks: the condition into R.
template <int W>
void skip_exact(const Program &pr, double *R, const int *ix, int nc, double (*v)[W]) {
    const size_t n = pr.skip.size();
    const __m256d sgn = _mm256_set1_pd(-0.0), one = _mm256_set1_pd(1.0);
    auto ld = [&](i32 a, int c) {
        if (a >= 0) return _mm256_load_pd(v[a] + 4 * c);
        const double *row = R + size_t(-1 - a) * W;
        const int *x = ix + 4 * c;
        return _mm256_set_pd(row[x[3]], row[x[2]], row[x[1]], row[x[0]]);
    };
    for (size_t i = 0; i < n; i++) {
        const Program::SkipOp &o = pr.skip[i];
        const __m256d kb = _mm256_set1_pd(o.kb);
        for (int c = 0; c < nc; c++) {
            __m256d r;
            switch (o.op) {
            case Op::Const: r = kb; break;
            case Op::Add: r = _mm256_add_pd(ld(o.a, c), o.bimm ? kb : ld(o.b, c)); break;
            case Op::Sub: r = _mm256_sub_pd(ld(o.a, c), o.bimm ? kb : ld(o.b, c)); break;
            case Op::Mul: r = _mm256_mul_pd(ld(o.a, c), o.bimm ? kb : ld(o.b, c)); break;
            case Op::MulAddK: r = _mm256_add_pd(_mm256_mul_pd(ld(o.a, c), ld(o.b, c)), kb); break;
            case Op::Neg: r = _mm256_xor_pd(ld(o.a, c), sgn); break;
            case Op::Abs: r = _mm256_andnot_pd(sgn, ld(o.a, c)); break;
            case Op::Lt: r = _mm256_and_pd(_mm256_cmp_pd(ld(o.a, c), o.bimm ? kb : ld(o.b, c), _CMP_LT_OQ), one); break;
            case Op::Le: r = _mm256_and_pd(_mm256_cmp_pd(ld(o.a, c), o.bimm ? kb : ld(o.b, c), _CMP_LE_OQ), one); break;
            case Op::Sin: case Op::Cos: {
                const __m256d x = ld(o.a, c);
                r = o.op == Op::Cos ? sincos_deg4<true>(x) : sincos_deg4<false>(x);
                const int bad = _mm256_movemask_pd(_mm256_cmp_pd(_mm256_andnot_pd(sgn, x), _mm256_set1_pd(4503599627370496.0), _CMP_NLT_UQ));
                if (bad) {  // exec_blk's fallback for these lanes
                    alignas(32) double xs[4], rs[4];
                    _mm256_store_pd(xs, x);
                    _mm256_store_pd(rs, r);
                    for (int l = 0; l < 4; l++) if (bad >> l & 1) rs[l] = eval1(o.op, xs[l], 0, 0);
                    r = _mm256_load_pd(rs);
                }
                break;
            }
            default: r = _mm256_setzero_pd(); break;  // not planned
            }
            _mm256_store_pd(v[i] + 4 * c, r);
        }
    }
    for (int l = 0; l < 4 * nc; l++) R[size_t(pr.cond) * W + size_t(ix[l])] = v[pr.skip_cond][l];
}
#endif

// Bit j (j < W) set where a[j] == b[j] as 64-bit patterns, or where c[j] == 0.0 (both zeros; not NaN).
template <int W>
inline u64 mask_eq64(const u64 *a, const u64 *b) {
    u64 m = 0;
#if PARROCHA_AVX2
    if constexpr (W % 4 == 0) {
        for (int i = 0; i < W; i += 4) {
            const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i)),
                          y = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i));
            m |= u64(unsigned(_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(x, y))))) << i;
        }
        return m;
    }
#endif
    for (int j = 0; j < W; j++) m |= u64(a[j] == b[j]) << j;
    return m;
}
// Bit j set where v[j] <= x (unsigned).
template <int W>
inline u64 mask_le_u64(const u64 *v, u64 x) {
#if PARROCHA_AVX2
    if constexpr (W % 4 == 0) {
        const __m256i sb = _mm256_set1_epi64x(i64(0x8000000000000000ull));  // unsigned order as signed
        const __m256i xs = _mm256_set1_epi64x(i64(x ^ 0x8000000000000000ull));
        u64 m = 0;
        for (int i = 0; i < W; i += 4) {
            const __m256i a = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(v + i)), sb);
            m |= u64(unsigned(_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(a, xs))))) << i;
        }
        return ~m & (W == 64 ? ~u64(0) : (u64(1) << W) - 1);
    }
#endif
    u64 m = 0;
    for (int j = 0; j < W; j++) m |= u64(v[j] <= x) << j;
    return m;
}
template <int W>
inline u64 mask_zero(const double *c) {
    u64 m = 0;
#if PARROCHA_AVX2
    if constexpr (W % 4 == 0) {
        const __m256d z = _mm256_setzero_pd();
        for (int i = 0; i < W; i += 4)
            m |= u64(unsigned(_mm256_movemask_pd(_mm256_cmp_pd(_mm256_loadu_pd(c + i), z, _CMP_EQ_OQ)))) << i;
        return m;
    }
#endif
    for (int j = 0; j < W; j++) m |= u64(c[j] == 0) << j;
    return m;
}
// Whether every counter slot of lanes [0, n) of `cur` starts as an integer small enough that adding up to
// 10^6 per unit for `units` units stays exact (run_stream's fast mode, run_stream_loop).
bool counters_exact(u64 counters, size_t D, size_t units, const double *cur, int n) {
    const double lim = 0x1p52 - double(units) * 1e6;
    for (size_t k = 0; k < D; k++) {
        if (!(counters >> k & 1)) continue;
        const double *v = cur + k * Type4::LANES;
        for (int i = 0; i < n; i++)
            if (!(std::fabs(v[i]) < lim) || v[i] != std::trunc(v[i])) return false;
    }
    return true;
}

// ---- Closing a lane early: escape-time iterations of z² + c ----------------------------------------------------
// A run whose one changing pair of slots (zx, zy) is the quadratic step z ← z² + c of the escape-time fractals
// (Program::mandel: recognised from the polynomials `then` computes, whatever the spelling), taken while
// zx² + zy² < K, with a counter adding a constant per step and c in two slots no unit changes, and whose z is not
// read after the run (Impl::live, through the tail: see BoxTail), needs only the counter from each lane. A lane
// whose c lies inside the main cardioid or the period-2 disc of the Mandelbrot set is attracted to a fixed point
// or a 2-cycle; once its z is near it, two discs D_a, D_b around the cycle's points (one disc for a fixed point)
// can be shown to map into each other under the step as exec_blk computes it:
//   |fl step(z) − ẑ_b| <= |z − ẑ_a|·|z + ẑ_a| + |ẑ_a² + c − ẑ_b| + η <= r_a·(2|ẑ_a| + r_a) + res_ab + η <= r_b,
// with η a bound on the step's roundings (Program::mandel_eta, from its instructions) and res_ab the cycle
// estimate's residual. On both discs the escape test then holds (the largest |z|² plus its rounding below K),
// and every other program of the period and of the tail is shown false (box_affine on the discs' bounding boxes:
// the trap tests of orbit-trap renderings), so every remaining period takes the step and the counter gains
// exactly remaining·k (integers: counters_exact). Nothing is approximated: the bounds hold for the computed
// orbit, roundings included. Lanes on or near the boundary (c = 1/4, −3/4, ...: the multiplier near 1) fail the
// inequalities and run as before; so do lanes whose z is not yet near the cycle, which try again later. A try is
// a few dozen operations (a few hundred with trap tests), tried when the lane should be close enough.

// First try after this many periods of a lane (most lanes that escape have by then; runs with nothing but the
// step also try as the lane loads, box_load); later tries when the lane should have come close enough
// (box_certify's retry), or each time its age doubles.
constexpr u64 BOX_AGE0 = 8;

// An affine form: c + Σ a[i]·ε_i + e·η, ε_i the box's coordinates and η anything, all in [-1, 1]. It encloses
// every value exec_blk can compute for the register from a state in the box.
template <int NS>
struct BoxAff {
    double c, e;
    double a[NS];
};

struct BoxPlan {
    std::vector<const Program *> prs;  // one period
    const Program *step = nullptr;     // the z² + c program among prs (Program::mandel)
    const double *consts = nullptr;
    size_t nconsts = 0;
    u16 max_regs = 0;
    size_t D = 0;
    u64 counters = 0;      // the run's counters
    std::vector<i64> inc;  // per slot: a counter's increment per period (the step's)
    // Programs that must be false on the discs: the period's others (the first nrun) and the tail's (BoxTail::q).
    std::vector<const Program *> falseq;
    size_t nrun = 0;
    // margin: the level-of-detail shortcut applies (box_margin): no program besides the step, an escape bound K
    // of at least 4 and PARROCHA_NOMANDELMARGIN unset.
    bool margin = false;
    bool teseo_trap = false;  // trap tests (Program::trap) decided by trap_never, not box_affine
    std::vector<double> A;  // scratch registers (BoxAff<2>)
    // Lanes closed by an earlier run's certificate that holds over this whole run (the run lies within that run's
    // tail, with the same step): their state is still in its discs, so they close as they load.
    u32 pid = 0, end = 0, dead = 0;
    u32 *until = nullptr, *upid = nullptr;  // Scratch::mandel_until, mandel_pid
    // Closes lane li (its counters gain add) if an earlier certificate covers this run; marks it after a new one.
    bool covered(int li) const { return until[li] >= end && upid[li] == pid + 1; }
    void mark(int li) { until[li] = dead, upid[li] = pid + 1; }
};

// The operations box_affine models.
inline bool box_op_ok(Op op) {
    switch (op) {
    case Op::Const: case Op::Add: case Op::Sub: case Op::Mul: case Op::MulAddK: case Op::Neg: case Op::Abs:
    case Op::Sin: case Op::Cos: case Op::Lt: case Op::Le: case Op::Eq: case Op::Ne: case Op::Select:
        return true;
    default:
        return false;
    }
}
inline bool box_prog_ok(const Program &pr, size_t D) {
    if (pr.din != D || !pr.has_if || !pr.identity_on_false || pr.out_then.size() != D || pr.dep_out.size() != D) return false;
    for (const auto *code : {&pr.pre, &pr.then_})
        for (const Instr &in : *code)
            if (!box_op_ok(in.op)) return false;
    return true;
}

BoxTail box_tail(const Type4::Impl &I, size_t end, u64 changing, u64 counters, i64 own, size_t D) {
    BoxTail t;
    u64 fixed = (u64(1) << D) - 1;  // slots constant over the tail: not changing, not counters
    fixed &= ~changing & ~counters;
    for (size_t p = end;; p++) {
        if (!(I.live[p] & changing)) { t.dead = p; break; }
        if (p >= I.seq.size()) return t;
        const u32 pid = I.seq[p];
        if (i64(pid) == own || std::find(t.q.begin(), t.q.end(), pid) != t.q.end()) continue;
        const Program &pr = I.programs[pid];
        if (t.q.size() >= 4 || !box_prog_ok(pr, D) || (pr.dep_cond & ~(changing | fixed))) return t;
        t.q.push_back(pid);
    }
    t.ok = true;
    return t;
}

// A plan for the run of programs `prs` (one period) ending at position `end`, or false where the certificate
// does not apply. The caller has checked counters_exact for the run.
bool box_plan(const Type4::Impl &I, const std::vector<const Program *> &prs, u64 counters, size_t end, BoxPlan &bp) {
    static const bool no_trap = getenv("PARROCHA_NOMANDELTRAP") != nullptr;
    if (I.live.size() <= end) return false;
    const size_t D = prs[0]->din;
    if (D > 16) return false;
    u64 keep = (u64(1) << D) - 1;
    const Program *step = nullptr;
    for (const Program *pr : prs) {
        if (!box_prog_ok(*pr, D)) return false;
        keep &= pr->keep;
        if (pr->mandel.ok) {
            if (step) return false;
            step = pr;
        }
    }
    if (!step) return false;
    const MandelStep &ms = step->mandel;
    const u64 changing = ((u64(1) << D) - 1) & ~counters & ~keep;
    const u64 fixed = ((u64(1) << D) - 1) & ~counters & ~changing;
    if (changing != ((u64(1) << ms.x) | (u64(1) << ms.y)) || !(fixed >> ms.cx & 1) || !(fixed >> ms.cy & 1)) return false;
    bp.falseq.clear();
    for (const Program *pr : prs)
        if (pr != step) {
            if (pr->dep_cond & ~(changing | fixed)) return false;
            bp.falseq.push_back(pr);
        }
    bp.nrun = bp.falseq.size();
    const i64 own = i64(step - I.programs.data());
    BoxTail tail;
    {
        std::lock_guard<std::mutex> lk(I.box_mu);
        const auto key = std::make_pair(end, own);
        auto it = I.box_tails.find(key);
        if (it == I.box_tails.end()) it = I.box_tails.emplace(key, box_tail(I, end, changing, counters, own, D)).first;
        tail = it->second;
    }
    if (!tail.ok) return false;
    for (u32 pid : tail.q)
        if (std::find(bp.falseq.begin(), bp.falseq.end(), &I.programs[pid]) == bp.falseq.end()) bp.falseq.push_back(&I.programs[pid]);
    if (no_trap && !bp.falseq.empty()) return false;
    static const bool no_margin = getenv("PARROCHA_NOMANDELMARGIN") != nullptr;
    bp.margin = !no_margin && bp.falseq.empty() && ms.K >= 4;
    bp.teseo_trap = !no_margin;
    bp.pid = u32(own);
    bp.end = u32(end);
    bp.dead = u32(tail.dead);
    bp.prs = prs;
    bp.step = step;
    bp.consts = I.consts.data();
    bp.nconsts = I.consts.size();
    bp.max_regs = I.max_regs;
    bp.D = D;
    bp.counters = counters;
    bp.inc.assign(D, 0);
    for (size_t o = 0; o < D; o++)
        if ((counters >> o & 1) && (step->counters >> o & 1)) bp.inc[o] = i64(step->count_k[o]);
    const size_t NR = size_t(I.max_regs) + I.consts.size();
    bp.A.assign(NR * sizeof(BoxAff<2>) / sizeof(double), 0.0);
    return true;
}

// One unit of `pr` on the affine registers A (slots in 0..din-1): false where a condition is not the same on
// the whole box, an operation is not modelled or a value may not be finite. taken: the then branch was taken.
// pre_only: stop after the condition.
//
// Each result's e grows by U·M + TINY, M a bound on the magnitudes of the terms the operation adds: this covers
// exec_blk's own rounding of the result (2^-53 of it), this evaluation's roundings of c and each a[i] (2^-53 of
// their terms) and of e (sums of terms below M), with room to spare (U = 2^-49), and underflow (TINY, large
// enough that no product of two error terms is subnormal).
template <int NS>
bool box_affine(const Program &pr, BoxAff<NS> *__restrict A, bool &taken, bool pre_only = false, double *gap = nullptr) {
    using F = BoxAff<NS>;
    constexpr double U = 0x1p-49, TINY = 1e-150, BIG = 1e150;
    // π/180: K for the coefficients (as deg_lane), KH an upper bound of the true value for the error terms.
    constexpr double K = 3.14159265358979323846 / 180.0, KH = 0.0174532925199433;
    // sincos_lane(deg_lane(x)) is within ES of sin (cos) of x degrees for |x| < 2^40: see skip_approx_all.
    constexpr double ES = 1e-14;
    auto rad = [](const F &x) {
        double s = x.e;
        for (int i = 0; i < NS; i++) s += std::fabs(x.a[i]);
        return s * (1 + 0x1p-48);  // the sum's own roundings
    };
    auto set_pt = [](F &z, double v) { z.c = v, z.e = 0; for (int i = 0; i < NS; i++) z.a[i] = 0; };
    auto is_pt = [](const F &x) {
        bool p = x.e == 0;
        for (int i = 0; i < NS; i++) p &= x.a[i] == 0;
        return p;
    };
    // x + sy·y (sy = ±1) into z; false if it may not be finite.
    auto add = [&](const F &x, const F &y, double sy, F &z) {
        const double M = std::fabs(x.c) + rad(x) + std::fabs(y.c) + rad(y);
        const double c = x.c + sy * y.c, e = x.e + y.e + (U * M + TINY);
        for (int i = 0; i < NS; i++) z.a[i] = x.a[i] + sy * y.a[i];
        z.c = c, z.e = e;
        return M < BIG;
    };
    auto mul = [&](const F &x, const F &y, F &z) {
        const double rx = rad(x), ry = rad(y), M = (std::fabs(x.c) + rx) * (std::fabs(y.c) + ry);
        const double xc = x.c, yc = y.c, e = std::fabs(xc) * y.e + std::fabs(yc) * x.e + rx * ry + (U * M + TINY);
        double a[NS];
        for (int i = 0; i < NS; i++) a[i] = xc * y.a[i] + yc * x.a[i];
        z.c = xc * yc, z.e = e;
        for (int i = 0; i < NS; i++) z.a[i] = a[i];
        return M < BIG;
    };
    // The sign of y - x on the whole box: 1 (> 0), -1 (< 0), 0 (undecided or not finite). g: its distance from 0
    // at the centre and its spread, for the condition's comparison (gap).
    auto sign_diff = [&](const F &x, const F &y, double *g = nullptr) {
        F d;
        if (!add(y, x, -1.0, d)) return 0;
        const double r = rad(d);
        if (g) g[0] = std::fabs(d.c), g[1] = r;
        return d.c > r ? 1 : d.c < -r ? -1 : 0;
    };
    auto run = [&](const std::vector<Instr> &code) {
        for (const Instr &in : code) {
            const F &a = A[in.a];
            F kb, z;
            if (in.bimm) set_pt(kb, in.kb);
            const F &b = in.bimm ? kb : A[in.b];
            switch (in.op) {
            case Op::Const: set_pt(z, in.k); break;
            case Op::Add: if (!add(a, b, 1.0, z)) return false; break;
            case Op::Sub: if (!add(a, b, -1.0, z)) return false; break;
            case Op::Mul: if (!mul(a, b, z)) return false; break;
            case Op::MulAddK: {  // the rounded product, then the sum (fp-contract is off)
                F p;
                set_pt(kb, in.kb);
                if (!mul(a, A[in.b], p) || !add(p, kb, 1.0, z)) return false;
                break;
            }
            case Op::Neg: case Op::Abs: {
                double s = -1;
                if (in.op == Op::Abs) {
                    const double r = rad(a);
                    if (a.c > r) s = 1;
                    else if (!(a.c < -r)) return false;  // may change sign on the box
                }
                z.c = s * a.c, z.e = a.e;
                for (int i = 0; i < NS; i++) z.a[i] = s * a.a[i];
                break;
            }
            case Op::Sin: case Op::Cos: {
                // exec_blk's f(x) = S + C'·K·(x − c) + error, with S, C' its own sin and cos (or cos and −sin)
                // at c: the true functions' Taylor remainder (K·r)²/2 and ES for each of the three evaluations.
                const double r = rad(a);
                if (!(std::fabs(a.c) + r < 0x1p40)) return false;
                double sn, cs;
                sincos_pair(deg_lane(a.c), sn, cs);
                const double v = in.op == Op::Sin ? sn : cs, dv = (in.op == Op::Sin ? cs : -sn) * K;
                z.c = v;
                for (int i = 0; i < NS; i++) z.a[i] = dv * a.a[i];
                z.e = std::fabs(dv) * (KH / K) * a.e + 2 * ES + ES * KH * r + 0.5 * (KH * r) * (KH * r) + (U * (1 + KH * r) + TINY);
                break;
            }
            case Op::Lt: case Op::Le: {
                const int sg = sign_diff(a, b, in.dst == pr.cond ? gap : nullptr);  // b − a: Lt and Le alike, as neither may be 0 on the box
                if (!sg) return false;
                set_pt(z, sg > 0 ? 1.0 : 0.0);
                break;
            }
            case Op::Eq: case Op::Ne:
                if (!sign_diff(a, A[in.b])) return false;  // equal somewhere, or undecided
                set_pt(z, in.op == Op::Ne ? 1.0 : 0.0);
                break;
            case Op::Select:
                if (!is_pt(a)) return false;
                z = a.c != 0 ? A[in.b] : A[in.c];
                break;
            default: return false;
            }
            A[in.dst] = z;
        }
        return true;
    };
    if (!run(pr.pre)) return false;
    const F &c = A[pr.cond];
    if (!is_pt(c)) return false;
    taken = c.c != 0;
    if (taken && !pre_only) {
        if (!run(pr.then_)) return false;
        F t[16];
        for (size_t o = 0; o < pr.din; o++) t[o] = A[pr.out_then[o]];
        std::copy(t, t + pr.din, A);
    }
    return true;
}

// Attracting cycles of any period (the components of the interior beyond the main cardioid and the period-2
// disc, and lanes there that box_certify's fixed point and 2-cycle do not cover), in a run with nothing but the
// step (no other test on the discs). The lane's orbit is followed from z for a period p (its first return within
// 1e-2), Newton on f^p(w) − w gives the cycle's points w_0..w_{p−1} (estimates only: what follows measures their
// residuals), and discs D(w_k, r_k) are proven to map into each other with the roundings: for z in D(w_k, r_k),
// |z² + c − w_{k+1}| <= (2|w_k| + r_k)·r_k + |w_k² + c − w_{k+1}|, plus the step's rounding η, must be <= r_{k+1},
// around the cycle back to r_0; and the escape test holds on every disc. A lane whose z lies in one of them then
// stays in them for every later period and never escapes: its count is the run's, as iterating gives, bit for bit.
// The lane's own orbit decides nothing beyond being in a disc. PARROCHA_NOMANDELCYCLE=1 turns it off.
constexpr u64 CYCLE_AGE0 = 256;  // first try (periods since the lane's load): most lanes that escape have by then
bool box_cycle(const BoxPlan &bp, const double *x, u64 rem, u64 done, i64 *add, u64 &retry) {
    using C = std::complex<double>;
    constexpr int PMAX = 64;
    constexpr double SL = 1 + 1e-12;
    auto mod = [](C v) {
        const double ax = std::fabs(v.real()), ay = std::fabs(v.imag()), m = std::max(ax, ay);
        return m < 1e-140 ? 1.5 * m : std::sqrt(ax * ax + ay * ay);
    };
    if (done < CYCLE_AGE0) { retry = CYCLE_AGE0 - done; return false; }
    auto later = [&]() { retry = std::max<u64>(CYCLE_AGE0, done); return false; };  // when its age has doubled
    const MandelStep &ms = bp.step->mandel;
    const C c(x[ms.cx], x[ms.cy]), z(x[ms.x], x[ms.y]);
    if (!(std::isfinite(z.real()) && std::isfinite(z.imag()))) { retry = rem; return false; }
    // Period: the first return of z's orbit within 1e-2 (each coordinate).
    int p = 0;
    {
        double wr = z.real(), wi = z.imag();
        for (int k = 1; k <= PMAX; k++) {
            const double r2 = wr * wr, i2 = wi * wi;
            if (r2 + i2 > 4) { retry = rem; return false; }  // about to escape: no cycle to find
            wi = 2 * wr * wi + c.imag();
            wr = r2 - i2 + c.real();
            if (std::fabs(wr - z.real()) <= 1e-2 && std::fabs(wi - z.imag()) <= 1e-2) { p = k; break; }
        }
    }
    if (!p) return later();
    // Newton on f^p(w) − w from z (plain doubles: std::complex's product calls __muldc3).
    double wr = z.real(), wi = z.imag();
    bool conv = false;
    for (int it = 0; it < 12 && !conv; it++) {
        double vr = wr, vi = wi, dr = 1, di = 0;
        for (int k = 0; k < p; k++) {
            const double ndr = 2 * (dr * vr - di * vi);
            di = 2 * (dr * vi + di * vr);
            dr = ndr;
            const double nvr = vr * vr - vi * vi + c.real();
            vi = 2 * vr * vi + c.imag();
            vr = nvr;
        }
        const double gr = vr - wr, gi = vi - wi, er = dr - 1, ei = di, den = er * er + ei * ei;
        if (!(den > 1e-30) || !std::isfinite(gr * gr + gi * gi)) return later();
        const double sr = (gr * er + gi * ei) / den, si = (gi * er - gr * ei) / den;
        wr -= sr, wi -= si;
        conv = sr * sr + si * si < 1e-30 * std::max(1.0, wr * wr + wi * wi);
    }
    const C w(wr, wi);
    if (!conv || !(mod(w) <= MandelStep::ZB)) return later();
    // The cycle's points, from the one nearest z (the lane's phase), and its multiplier.
    std::array<C, PMAX> wc;
    wc[0] = w;
    for (int k = 1; k < p; k++) {
        const double ar = wc[size_t(k - 1)].real(), ai = wc[size_t(k - 1)].imag();
        wc[size_t(k)] = C(ar * ar - ai * ai + c.real(), 2 * ar * ai + c.imag());
    }
    int k0 = 0;
    double dz = INFINITY;
    for (int k = 0; k < p; k++) {
        const double dk = mod(z - wc[size_t(k)]);
        if (dk < dz) dz = dk, k0 = k;
    }
    std::rotate(wc.begin(), wc.begin() + k0, wc.begin() + p);
    double lam_abs = 1;
    for (int k = 0; k < p; k++) lam_abs *= 2 * mod(wc[size_t(k)]) * SL;
    if (!(lam_abs < 1)) { retry = rem; return false; }  // repelling (or neutral): the lane is not in this component
    const double eta = ms.eta;
    auto escape_ok = [&](double h) { return ms.le ? h * h * SL + ms.eta_cond <= ms.K : h * h * SL + ms.eta_cond < ms.K; };
    // r_p from r_0 around the cycle; false when some disc fails the escape test or leaves |z| <= ZB.
    double resv[PMAX], mw[PMAX];
    for (int k = 0; k < p; k++) {
        const C a = wc[size_t(k)], b = wc[size_t((k + 1) % p)];
        const C v(a.real() * a.real() - a.imag() * a.imag() + c.real() - b.real(), 2 * a.real() * a.imag() + c.imag() - b.imag());
        mw[k] = mod(a) * SL;
        resv[k] = mod(v) * SL + 1e-15 * (mod(a) * mod(a) + mod(c) + mod(b) + 1e-300);
    }
    auto around = [&](double r0) -> double {
        double r = r0;
        for (int k = 0; k < p; k++) {
            const double h = mw[k] + r;
            if (!(h <= MandelStep::ZB) || !escape_ok(h)) return double(INFINITY);
            r = ((2 * mw[k] + r) * r + resv[k] + eta) * SL * SL;
        }
        return r;
    };
    // The roundings' floor: r_0 at least about the bias carried once around, over the contraction left.
    const double bias = around(0);
    if (!std::isfinite(bias)) { retry = rem; return false; }
    const double rlo = 2 * bias / (1 - lam_abs);
    const double r0 = std::max(dz * SL + 1e-300, rlo);
    if (around(r0) <= r0) {
        for (size_t o = 0; o < bp.D; o++) add[o] = (bp.counters >> o & 1) ? i64(rem) * bp.inc[o] : 0;
        return true;
    }
    // z is not close enough yet (or no disc works): wait until it should be, about (1 − |λ|)/8 per p steps of
    // contraction by |λ|, if some disc works at all.
    double rhi = std::max(rlo, (1 - lam_abs) / 8);
    for (int t = 0; t < 6 && !(around(rhi) <= rhi); t++) rhi /= 4;
    if (!(rhi >= rlo) || !(around(rhi) <= rhi)) { retry = rem; return false; }
    const double steps = dz > rhi && lam_abs > 0 ? double(p) * std::log(rhi / dz) / std::log(lam_abs) : double(p);
    retry = u64(std::clamp(steps + double(p), double(p), double(std::max<u64>(rem, 1))));
    return false;
}

// Tries to close a lane with state x (slots 0..D-1) and rem periods of its run left: true when the disc
// certificate holds (see above), with add[o] (each counter slot o) the exact sum of the increments of those
// periods, and x's z possibly moved (into the disc the tail's tests are decided on: the caller stores it). Otherwise retry: periods to wait before trying again (0: the default; rem: never, c is outside the
// regions the certificate covers).
bool box_certify(BoxPlan &bp, double *x, u64 rem, i64 *add, u64 &retry, u64 done = 0) {
    using C = std::complex<double>;
    // |v|, rounded up by at most a few ulps (SL covers them); no hypot (slow), and squares that underflow
    // replaced by the larger component times 1.5 (> √2).
    auto mod = [](C v) {
        const double ax = std::fabs(v.real()), ay = std::fabs(v.imag()), m = std::max(ax, ay);
        return m < 1e-140 ? 1.5 * m : std::sqrt(ax * ax + ay * ay);
    };
    const MandelStep &ms = bp.step->mandel;
    retry = 0;
    // Program pq false on every state with z within r of ctr (each coordinate; the other slots as in x). g: its
    // condition's gap and spread at the failure, when known (the radius that would do, about r·g[0]/g[1]/2).
    auto prog_false = [&](const Program *pq, std::complex<double> ctr, double r, double *g) {
        const TrapTest &tt = pq->trap;
        const auto on_z = [&](u8 sl) { return sl == ms.x || sl == ms.y; };
        if (bp.teseo_trap && tt.ok && on_z(tt.sx) && on_z(tt.sy)) {
            const auto at = [&](u8 sl) { return sl == ms.x ? ctr.real() : ctr.imag(); };
            if (trap_never(tt, at(tt.sx), at(tt.sy), r)) return true;
            if (g) g[0] = 1, g[1] = 4;  // as teseo, a smaller disc: an eighth
            return false;
        }
        using F = BoxAff<2>;
        F *A = reinterpret_cast<F *>(bp.A.data());
        constexpr double NaN = std::numeric_limits<double>::quiet_NaN();
        for (size_t q = 0; q < bp.D; q++) A[q] = F{x[q], 0.0, {0.0, 0.0}};
        A[ms.x] = F{ctr.real(), 0.0, {r, 0.0}};
        A[ms.y] = F{ctr.imag(), 0.0, {0.0, r}};
        for (size_t q = bp.D; q < bp.max_regs; q++) A[q].c = NaN;  // temporaries: written before read
        for (size_t k = 0; k < bp.nconsts; k++) A[bp.max_regs + k] = F{bp.consts[k], 0.0, {0.0, 0.0}};
        bool tk;
        return box_affine<2>(*pq, A, tk, true, g) && !tk;
    };
    const double cx = x[ms.cx], cy = x[ms.cy];
    if (!(std::fabs(cx) <= MandelStep::CB && std::fabs(cy) <= MandelStep::CB)) { retry = rem; return false; }
    // Outside the box around the cardioid ([-0.75, 0.375] x [-0.65, 0.65]) and the disc: never.
    static const bool no_cycle = getenv("PARROCHA_NOMANDELCYCLE") != nullptr;
    const bool cyc = !no_cycle && bp.nrun == 0 && bp.falseq.empty();
    if (!((cx >= -0.76 && cx <= 0.38 && std::fabs(cy) <= 0.66) || (cx + 1) * (cx + 1) + cy * cy < 0.0626)) {
        if (cyc && done < CYCLE_AGE0) { retry = CYCLE_AGE0 - done; return false; }  // box_cycle's first try
        if (cyc) return box_cycle(bp, x, rem, done, add, retry);
        retry = rem;
        return false;
    }
    const C c(cx, cy), z(x[ms.x], x[ms.y]);
    // Rounding slack on the few operations below (|.|, the residuals): relative, generously.
    constexpr double SL = 1 + 1e-12;
    // The principal square root (as teseo's attracting_fixed_point; libm's csqrt is several times slower). Only
    // the cycle's estimate: its residuals below are measured, not assumed.
    auto csqrt = [&](C v) {
        const double m = mod(v), rx = std::sqrt(std::max(0.0, 0.5 * (m + v.real())));
        return C(rx, std::copysign(std::sqrt(std::max(0.0, 0.5 * (m - v.real()))), v.imag()));
    };
    C za, zb;
    if (mod(4.0 * (c + 1.0)) < 1) {  // period-2 disc: the 2-cycle's points
        const C w = csqrt(-3.0 - 4.0 * c);
        za = (-1.0 + w) / 2.0, zb = (-1.0 - w) / 2.0;
        if (mod(z - zb) < mod(z - za)) std::swap(za, zb);
    } else {
        za = zb = (1.0 - csqrt(1.0 - 4.0 * c)) / 2.0;  // main cardioid: the fixed point (|2ẑ| < 1 inside)
        if (!(mod(2.0 * za) < 1)) {
            if (cyc) return box_cycle(bp, x, rem, done, add, retry);
            retry = rem;
            return false;
        }
    }
    auto res = [&](C p, C q) {  // |p² + c − q|, rounded up
        const C v = p * p + c - q;
        return mod(v) * SL + 1e-15 * (mod(p) * mod(p) + mod(c) + mod(q) + 1e-300);
    };
    const double ma = mod(za) * SL, mb = mod(zb) * SL, rab = res(za, zb), rba = res(zb, za), eta = ms.eta;
    const double da = mod(z - za) * SL + 1e-300;
    // The smallest discs that hold z and the roundings (the smaller, the more trap tests are decided): the
    // fixed point's r solves r(2|ẑ| + r) + res + η <= r near its small root; a 2-cycle's the same through both.
    const double lam = mod(4.0 * za * zb);
    auto escape_ok = [&](double h) { return ms.le ? h * h * SL + ms.eta_cond <= ms.K : h * h * SL + ms.eta_cond < ms.K; };
    // A fixed point and nothing but the step in the period (the tail's tests run only after the run): z need not
    // be in the small disc yet (teseo's will_enter / reaches_disk, trap_cycle.rs, with this step's own roundings).
    // In D(ẑ, R), R >= |z − ẑ|, one step maps e = |z − ẑ| to at most a·e + b (a = 2|ẑ| + R, b = res + η): if
    // a·R + b <= R the disc is invariant, and no step of the run leaves it or escapes if the escape test holds on
    // it; after rem steps e <= a^rem·R + b/(1 − a) =: lim. A disc of radius rt >= lim that is invariant, passes
    // the escape test and shows the tail's programs false then holds the lane's state at the run's end, as the
    // certificate below needs. Tried at load: lanes deep in the cardioid close without a single step.
    if (za == zb && bp.nrun == 0) {
        const double b = rab + eta, R = da, a = (2 * ma + R) * SL;
        if (a < 1 && (a * R + b) * SL <= R && ma + R <= MandelStep::ZB && escape_ok(ma + R)) {
            bool fine = bp.falseq.empty();  // D(ẑ, R) itself will do
            if (!fine) {
                const double lim = (std::pow(a, double(rem)) * R + b / (1 - a)) * SL * SL;
                // The smallest disc that is invariant (decides the most), no smaller than lim.
                const double rinv = 4 * b / std::max(1e-300, 1 - 2 * ma);
                double rt = std::max(lim, rinv);
                if (!((rt * (2 * ma + rt) + b) * SL <= rt) || !escape_ok(ma + rt)) rt = 0;
                if (rt > 0) {
                    fine = true;
                    for (const Program *pq : bp.falseq)
                        if (!prog_false(pq, za, rt * SL, nullptr)) { fine = false; break; }
                    // Undecided (or true) that close to the fixed point: a smaller z will not help either.
                    if (!fine && rt == rinv) { retry = rem; return false; }
                }
            }
            if (fine) {
                for (size_t o = 0; o < bp.D; o++) add[o] = (bp.counters >> o & 1) ? i64(rem) * bp.inc[o] : 0;
                // The state left must take the tail's branches as the final state does: ẑ, in the small disc
                // (as teseo leaves the cycle's point), not z, which may lie outside it.
                if (!bp.falseq.empty()) x[ms.x] = za.real(), x[ms.y] = za.imag();
                return true;
            }
        }
    }
    double ra = std::max(da, 4 * (std::max(rab, rba) + eta) * (1 + 2 * std::max(ma, mb)) / std::max(1e-300, 1 - lam));
    double rb = 0;
    bool ok = false;
    for (int t = 0; t < 3 && !ok; t++, ra *= 16) {
        rb = (ra * (2 * ma + ra) + rab + eta) * SL;
        ok = (rb * (2 * mb + rb) + rba + eta) * SL <= ra;
    }
    // z contracts towards the cycle by about lam per two periods (a 2-cycle) or per period (|2ẑ| = lam): wait
    // until it should be within the largest disc that can work, about (1 − lam)/4.
    const double rate = za == zb ? lam : std::sqrt(lam);
    auto wait = [&](double from, double to) {
        const double n = from > to && rate > 0 ? std::log(to / from) / std::log(rate) : 1;
        return u64(std::clamp(n + 1, 1.0, double(rem)));
    };
    if (!ok) { retry = wait(da, (1 - lam) / 4); return false; }
    ra /= 16;
    const double rmin = ra > da ? ra : 0;  // the disc was no larger than the roundings need: z cannot help
    // The escape test on both discs, and the discs within the bound the step's η assumes.
    const double ha = ma + ra, hb = mb + rb;
    if (!(ha <= MandelStep::ZB && hb <= MandelStep::ZB)) { return false; }
    if (!escape_ok(ha) || !escape_ok(hb)) { return false; }
    // Every other program false on both discs (their bounding boxes; slots other than z as the lane has them).
    if (!bp.falseq.empty()) {
        double need = INFINITY;  // the radius the failing test would need, about (its gap over its spread)
        auto all_false = [&](C ctr, double r) {
            for (const Program *pq : bp.falseq) {
                double g[2] = {0, 0};
                if (!prog_false(pq, ctr, r * SL, g)) {
                    need = g[1] > 0 && g[0] > 0 ? r * g[0] / g[1] / 2 : 0;
                    return false;
                }
            }
            return true;
        };
        for (int s = 0; s < (za == zb ? 1 : 2); s++) {
            if (all_false(s ? zb : za, s ? rb : ra)) continue;
            // A smaller disc may do once z is closer (about `need`), unless the roundings' disc is already too
            // large or the test is not false even at the cycle's points.
            const double nd = need;
            retry = rmin > 0 || !(nd > 0) || !all_false(za, 0) || !all_false(zb, 0) ? rem : wait(da, std::min(nd, da / 2));
            return false;
        }
    }
    for (size_t o = 0; o < bp.D; o++) add[o] = (bp.counters >> o & 1) ? i64(rem) * bp.inc[o] : 0;
    return true;
}

// The level-of-detail shortcut (PARROCHA_NOMANDELMARGIN=1 turns it off), as teseo (fcff923,
// src/function/batch/eval.rs, in_main_components and run_mandelbrot): a lane on the critical orbit (z = 0 or
// z = c, the run's start of an escape-time rendering) whose c is inside the main cardioid or the period-2 disc by
// teseo's margin (2e-12 on its inequalities) is taken never to escape, and gains the whole run's count without a
// step. True for the orbit of z² + c in exact arithmetic (it converges to the attracting cycle); not proven for
// the rounded iteration, which near the boundary (multiplier within ~1e-6 of 1) may wander for longer than the
// run and, in principle, escape. Only where nothing but the step is tested (BoxPlan::margin).
inline bool box_margin(const BoxPlan &bp, const double *x) {
    const MandelStep &ms = bp.step->mandel;
    const double cr = x[ms.cx], ci = x[ms.cy], zr = x[ms.x], zi = x[ms.y];
    if (!((zr == cr && zi == ci) || (zr == 0 && zi == 0))) return false;
    const double xq = cr - 0.25, y2 = ci * ci, q = xq * xq + y2;
    const bool cardioid = q * (q + xq) + 2.0e-12 < 0.25 * y2;
    const double x1 = cr + 1.0;
    const bool disk = x1 * x1 + y2 + 2.0e-12 < 0.0625;
    return cardioid || disk;
}

// Before lane li (its state in cur) loads into a run of `count` periods: true when it closes at once, with add[o]
// what its counter slots gain: an earlier certificate covers the run (BoxPlan::covered), or (nothing but the step
// in the period) the margin shortcut or the certificate holds from its state as it is. Else first: the periods
// before its first try.
bool box_load(BoxPlan &bp, double *cur, int li, u64 count, i64 *add, u64 &first, StreamOut &so) {
    constexpr int L = Type4::LANES;
    first = BOX_AGE0;
    auto all = [&]() {
        for (size_t o = 0; o < bp.D; o++) add[o] = (bp.counters >> o & 1) ? i64(count) * bp.inc[o] : 0;
    };
    if (bp.covered(li)) { all(); return true; }
    if (bp.nrun) return false;
    double x[16];
    for (size_t k = 0; k < bp.D; k++) x[k] = cur[k * L + size_t(li)];
    if (bp.margin && box_margin(bp, x)) {
        all();
        so.margin++;
        bp.mark(li);
        return true;
    }
    // On the critical orbit with c clearly outside the main cardioid and the period-2 disc (1e-9 beyond their
    // boundaries), box_certify fails as surely (a repelling fixed point, no 2-cycle disc) and only schedules
    // box_cycle's first try: done here without its square roots.
    {
        const MandelStep &ms = bp.step->mandel;
        const double cr = x[ms.cx], ci = x[ms.cy], zr = x[ms.x], zi = x[ms.y];
        static const bool no_cycle = getenv("PARROCHA_NOMANDELCYCLE") != nullptr;
        if (!no_cycle && bp.nrun == 0 && bp.falseq.empty() && ((zr == cr && zi == ci) || (zr == 0 && zi == 0)) &&
            std::fabs(cr) <= MandelStep::CB && std::fabs(ci) <= MandelStep::CB) {
            const double xq = cr - 0.25, y2 = ci * ci, q = xq * xq + y2, x1 = cr + 1.0;
            if (q * (q + xq) > 0.25 * y2 + 1e-9 && x1 * x1 + y2 > 0.0625 + 1e-9) {
                first = CYCLE_AGE0;
                return false;
            }
        }
    }
    so.box_tries++;
    u64 retry;
    if (box_certify(bp, x, count, add, retry)) {
        const MandelStep &ms = bp.step->mandel;
        cur[ms.x * L + size_t(li)] = x[ms.x], cur[ms.y * L + size_t(li)] = x[ms.y];
        bp.mark(li);
        return true;
    }
    first = retry ? retry : BOX_AGE0;
    return false;
}

template <int W>
StreamOut run_stream(const std::vector<const Program *> &prs, const std::vector<double> &consts, u16 max_regs,
                     size_t count, u64 counters, double *cur, int n, bool fast = false, BoxPlan *bp = nullptr) {
    constexpr int L = Type4::LANES;
    const size_t D = prs[0]->din, NR = size_t(max_regs) + consts.size();
    std::vector<double> Rv(NR * W, 0.0), tort(D * W), st(D * W), delta(D * W, 0.0);
    // fast (the caller proved every counter exact, see counters_exact): the cycle found and the period it is seen
    // at do not change the state left, so the tortoise moves less often (pw starts at 8 and doubles up to 64 or a
    // 16th of the lane's age): fewer looks per period, a cycle seen a little later.
    double *R = Rv.data();
    for (size_t c = 0; c < consts.size(); c++) std::fill_n(R + (max_regs + c) * W, W, consts[c]);
    static_assert(W <= 64);
    int lane[W];
    std::fill_n(lane, W, -1);
    // Per slot, with P the periods run so far: done = P - s0 (periods run on the lane), lam = P - b0 (Brent's
    // steps since the tortoise was saved). evt: the first P at which the slot needs a look without a state match
    // (done reaches count, lam reaches pw; 0 once its cycle is known: every period). Between events a period
    // costs a few vector compares (empty slots as a scalar).
    u64 s0[W], b0[W], pw[W], rem[W], evt[W], att[W];
    std::fill_n(evt, W, ~u64(0));
    // att: the period of the slot's next try at the z² + c certificate (bp; not once its cycle is known).
    double mult[W];
    u8 det[W];
    u64 P = 0, known = 0;  // known: slots whose cycle is known (det)
    u64 empty = W == 64 ? ~u64(0) : (u64(1) << W) - 1;  // slots without a lane
    size_t k0 = D;  // first register of the state proper (not a counter)
    for (size_t k = 0; k < D; k++)
        if (!(counters >> k & 1)) { k0 = k; break; }
    size_t kf = k0;
    StreamOut so;
    int next = 0, live = 0;
    u64 first = BOX_AGE0;  // the next lane's first try at the certificate (box_load), periods after its load
    int ng = W / 4;  // groups of 4 slots run: every lane sits in the first 4·ng slots
    auto set_evt = [&](int j) { evt[j] = det[j] ? 0 : std::min({s0[j] + count, b0[j] + pw[j], att[j]}); };
    auto load = [&](int j) {  // next < n
        const int li = next++;
        lane[j] = li;
        for (size_t k = 0; k < D; k++) R[k * W + size_t(j)] = tort[k * W + size_t(j)] = cur[k * L + size_t(li)];
        s0[j] = P, b0[j] = P, pw[j] = fast ? 8 : 1, det[j] = 0, rem[j] = 0, mult[j] = 0;
        att[j] = bp ? P + first : ~u64(0);
        set_evt(j);
        live++;
        empty &= ~(u64(1) << j);
    };
    // Lanes that close as they load (box_load): final at once, their counters advanced.
    auto skip_covered = [&]() {
        if (!bp) return;
        i64 add[16];
        while (next < n && box_load(*bp, cur, next, count, add, first, so)) {
            for (size_t k = 0; k < D; k++)
                if (counters >> k & 1) cur[k * L + size_t(next)] += double(add[k]);
            next++;
            so.boxed++;
        }
    };
    auto retire = [&](int j) {  // the state in registers 0..D-1 is final
        const int li = lane[j];
        for (size_t k = 0; k < D; k++) {
            double v = R[k * W + size_t(j)];
            if (det[j] && (counters >> k & 1)) v += mult[j] * delta[k * W + size_t(j)];
            cur[k * L + size_t(li)] = v;
        }
        live--;
        lane[j] = -1;
        empty |= u64(1) << j;
        known &= ~(u64(1) << j);
        evt[j] = ~u64(0);  // empty slots never have timed events
    };
    // Registers 0..D-1 (the incoming stack) are never written by `pre` or `then` (code generation does not free
    // or reuse input slots): each unit blends its outputs back into them. A slot is refilled at a period boundary.
    static_assert(W % 8 == 0);
    // A program planned for skipping (Program::skip) settles its condition with skip_approx_all, and exactly
    // only on the lanes that leaves uncertain.
    // Returns the slots whose condition is not 0 (NaN included).
    constexpr u64 FULL = W == 64 ? ~u64(0) : (u64(1) << W) - 1;
#if PARROCHA_AVX2
    // Scratch of the skip evaluators (heap: 48 KB on the stack would be probed page by page at every call).
    struct SkipScratch { alignas(32) double v[64][W], e[64][W]; };
    auto svp = std::make_unique<SkipScratch>();
    SkipScratch &sv = *svp;
    static const bool no_static = getenv("PARROCHA_NOSTATICERR") != nullptr;
#endif
    auto run_pre = [&](const Program *pr) -> u64 {
        const double *c = R + size_t(pr->cond) * W;
#if PARROCHA_AVX2
        if (!pr->skip.empty()) {
            u64 truth;
            u64 todo = ~(pr->skip_E >= 0 && !no_static ? skip_approx_all<W, true>(*pr, R, truth, ng, sv.v, sv.e)
                                                       : skip_approx_all<W>(*pr, R, truth, ng, sv.v, sv.e)) & ~empty & FULL;
            if (todo) {  // uncertain lanes packed 4 at a time (the last chunk repeats a lane: the same values twice)
                int ix[W], nl = 0;
                for (u64 t = todo; t; t &= t - 1) ix[nl++] = std::countr_zero(t);
                while (nl % 4) { ix[nl] = ix[nl - 1]; nl++; }
                skip_exact<W>(*pr, R, ix, nl / 4, sv.v);
                truth &= ~todo;
                for (; todo; todo &= todo - 1) {
                    const int j = std::countr_zero(todo);
                    truth |= u64(c[j] != 0) << j;
                }
            }
            return truth;
        }
#endif
        if (W == JIT_W && pr->jpre) pr->jpre(R, ng);
        else exec_blk<W>(pr->pre, R, 0, 4 * ng, nullptr);
        return ~mask_zero<W>(c) & FULL;
    };
    // Once no lane is left to load, the lanes still running move to the lowest slots as others retire, and
    // the kernels run only the groups that hold them (a few long lanes would otherwise drag every group along).
    auto move = [&](int h, int j) {  // slot h (occupied) to slot j (empty)
        for (size_t k = 0; k < D; k++) {
            R[k * W + size_t(j)] = R[k * W + size_t(h)];
            tort[k * W + size_t(j)] = tort[k * W + size_t(h)];
            delta[k * W + size_t(j)] = delta[k * W + size_t(h)];
        }
        s0[j] = s0[h], b0[j] = b0[h], pw[j] = pw[h], rem[j] = rem[h], evt[j] = evt[h], mult[j] = mult[h], det[j] = det[h];
        att[j] = att[h];
        lane[j] = lane[h], lane[h] = -1;
        evt[h] = ~u64(0);
        if (known >> h & 1) known = (known & ~(u64(1) << h)) | u64(1) << j;
        empty = (empty | u64(1) << h) & ~(u64(1) << j);
    };
    for (;;) {
        for (skip_covered(); empty && next < n; skip_covered()) load(std::countr_zero(empty));
        if (live == 0) break;
        if (next >= n && (live + 3) / 4 < ng) {
            const int keep = 4 * ((live + 3) / 4);
            int h = 4 * ng - 1;
            for (int j = 0; j < keep; j++) {
                if (!(empty >> j & 1)) continue;
                while (h >= keep && (empty >> h & 1)) h--;
                if (h < keep) break;  // every lane already below keep
                move(h--, j);
            }
            ng = keep / 4;
        }
        u64 took = FULL;  // bit j: some unit of the period took its then branch in slot j (else its state is unchanged)
        bool all_took = true;
        if (prs.size() == 1) {
            // One program: a false condition means a final state now (retired before `then`); every slot left is
            // true, or empty with garbage that is never read, so the outputs need no blend.
            const Program *pr = prs[0];
            const u64 zm = ~run_pre(pr) & FULL;
            for (u64 m = zm & ~empty; m; m &= m - 1) retire(std::countr_zero(m));
            if (live == 0) continue;
            if (W == JIT_W && pr->jthen_all) {
                pr->jthen_all(R, ng);  // slots of retired lanes (cond 0) are overwritten: they are never read again
            } else if (W == JIT_W && pr->jthen) {
                pr->jthen(R, ng);  // slots of retired lanes (cond 0) keep their state: they are never read again
            } else {
                exec_blk<W>(pr->then_, R, 0, 4 * ng, nullptr);
                for (size_t o = 0; o < D; o++) std::memcpy(st.data() + o * W, R + size_t(pr->out_then[o]) * W, sizeof(double) * W);
                std::memcpy(R, st.data(), sizeof(double) * D * W);
            }
        } else {
            took = 0;
            for (size_t k = 0; k < prs.size(); k++) {
                const Program *pr = prs[k];
                const u64 tm = run_pre(pr);  // c != 0 (NaN included)
                const double *c = R + size_t(pr->cond) * W;
                took |= tm;
                const int nt = std::popcount(tm);
                if (!nt) continue;  // identity in every slot
                if (W == JIT_W && pr->jthen) { pr->jthen(R, ng); continue; }
                exec_blk<W>(pr->then_, R, 0, 4 * ng, nullptr);
                for (size_t o = 0; o < D; o++) {
                    const double *t = R + size_t(pr->out_then[o]) * W, *e = R + o * W;
                    double *d = st.data() + o * W;
                    if (nt == W) std::memcpy(d, t, sizeof(double) * W);
                    else for (int j = 0; j < W; j++) d[j] = c[j] != 0 ? t[j] : e[j];
                }
                std::memcpy(R, st.data(), sizeof(double) * D * W);
            }
            all_took = took == FULL;
        }
        // Period boundary. Slots to look at: a match of the first state register with the tortoise (a full match
        // needs it), a timed event, or (several programs) no unit taking its then branch (a fixed point: every
        // later period is the identity). Empty slots compute garbage that is never read.
        P++;
        so.lane_units += u64(live) * prs.size();

        u64 cand = 0;
        const u64 seeking = ~empty & ~known;  // slots whose state is compared with the tortoise
        if (k0 < D && seeking) {
            auto row_eq = [&](size_t k) {
                return mask_eq64<W>(reinterpret_cast<const u64 *>(R + k * W), reinterpret_cast<const u64 *>(tort.data() + k * W));
            };
            // The row that last ruled out every slot usually does again (rows that never change, such as a
            // pixel's coordinates, always match); otherwise the other rows until none is left.
            u64 eqm = row_eq(kf) & seeking;
            for (size_t k = 0; k < D && eqm; k++) {
                if (k == kf || (counters >> k & 1)) continue;
                eqm &= row_eq(k);
                if (!eqm) kf = k;
            }
            cand = eqm;
        } else if (k0 >= D) {
            cand = seeking;
        }
        cand |= mask_le_u64<W>(evt, P);
        if (!all_took) cand |= ~took & FULL;
        cand &= ~empty;
        if (!cand) continue;
        for (u64 m = cand; m; m &= m - 1) {
            const int j = std::countr_zero(m);
            if (!all_took && !(took >> j & 1)) { retire(j); continue; }
            const u64 done = P - s0[j], lam = P - b0[j];
            if (done >= count) { retire(j); continue; }
            if (det[j]) {
                if (--rem[j] == 0) retire(j);
                continue;
            }
            if (att[j] <= P) {
                double x[16];
                i64 add[16];
                for (size_t k = 0; k < D; k++) x[k] = R[k * W + size_t(j)];
                so.box_tries++;
                u64 retry;
                if (box_certify(*bp, x, count - done, add, retry, done)) {
                    for (size_t k = 0; k < D; k++)
                        R[k * W + size_t(j)] = counters >> k & 1 ? R[k * W + size_t(j)] + double(add[k]) : x[k];
                    so.boxed++;
                    bp->mark(lane[j]);
                    retire(j);
                    continue;
                }
                att[j] = P + (retry ? retry : std::max<u64>(BOX_AGE0, done));
                set_evt(j);
            }
            bool eq = true;
            for (size_t k = 0; k < D && eq; k++) {
                if (counters >> k & 1) continue;
                u64 a, b;
                std::memcpy(&a, &R[k * W + size_t(j)], 8);
                std::memcpy(&b, &tort[k * W + size_t(j)], 8);
                eq = a == b;
            }
            if (eq) {
                const u64 Rp = count - done, r = Rp % lam, mq = Rp / lam;
                for (size_t k = 0; k < D; k++)
                    if (counters >> k & 1) delta[k * W + size_t(j)] = R[k * W + size_t(j)] - tort[k * W + size_t(j)];
                det[j] = 1;
                known |= u64(1) << j;
                mult[j] = double(mq);
                rem[j] = r;
                set_evt(j);
                so.cycles++;
                if (r == 0) retire(j);
            } else if (lam == pw[j]) {
                for (size_t k = 0; k < D; k++) tort[k * W + size_t(j)] = R[k * W + size_t(j)];
                // The tortoise moves every pw periods: a cycle is seen at most pw + lam periods after it starts, so pw
                // stops doubling at 32 and grows only with the lane's age (a 32nd of it), still reaching any lam
                // (every period is compared anyway; a save is a copy of the state).
                if (pw[j] < (fast ? std::max<u64>(64, (P - s0[j]) / 16) : std::max<u64>(32, (P - s0[j]) / 32))) pw[j] *= 2;
                b0[j] = P;
                set_evt(j);
            }
        }
    }
    return so;
}

#if PARROCHA_X64_JIT
// A one-program run (run_stream's prs.size() == 1) with the program's loop kernel (Program::jloop): 4 slots whose
// state stays in vector registers for as many periods as no slot needs a look, instead of 32 slots stored and
// reloaded and checked around every period. The kernel moves Brent's tortoise itself; a slot needs a look only when
// its condition turns 0 (retired: its state is final), when its state repeats (a cycle: the state one period back,
// or the tortoise, bit for bit), or when its run ends or its known cycle's remainder has run.
// The cycles found differ from run_stream's (a fixed point is seen the period it is reached; the tortoise starts
// moving every 8 periods), and so does the period at which a lane leaves; the state left is the same: the state
// after `count` periods, the non-counter slots read off the cycle, each counter advanced by whole cycles. That
// last sum is exact, whatever the cycle and wherever it was seen, when every counter starts as an integer below
// 2^52 - count·10^6 (a counter adds an integer constant below 10^6 per period, read by nothing else): the caller
// checks this (counters_exact) and otherwise runs run_stream.
StreamOut run_stream_loop(const Program &pr, const std::vector<double> &consts, u16 max_regs, size_t count, double *cur, int n,
                          BoxPlan *bp = nullptr) {
    constexpr int L = Type4::LANES, W = JIT_W;
    const size_t D = pr.din, NR = size_t(max_regs) + consts.size();
    const u64 counters = pr.counters;
    std::vector<double> Rv(NR * W, 0.0);
    double *R = Rv.data();
    for (size_t c = 0; c < consts.size(); c++) std::fill_n(R + (max_regs + c) * W, W, consts[c]);
    alignas(32) LoopCtl ctl{};
    // Per slot: lane, evt (the period it leaves at: its run's end, or once its cycle is known (det) the end of the
    // remainder), mult (whole cycles skipped) and delta (a counter's change over one cycle). Brent's s0, b0, pw,
    // nsave and the tortoise live in ctl, where the kernel updates them.
    int lane[4] = {-1, -1, -1, -1};
    u64 evt[4] = {}, att[4] = {};  // att: as in run_stream
    u8 det[4] = {};
    double mult[4] = {}, delta[16][4] = {};
    StreamOut so;
    u64 P = 0;
    int next = 0, live = 0;
    auto retire = [&](int j) {
        const int li = lane[j];
        for (size_t k = 0; k < D; k++) {
            double v = R[k * W + size_t(j)];
            if (det[j] && (counters >> k & 1)) v += mult[j] * delta[k][j];
            cur[k * L + size_t(li)] = v;
        }
        lane[j] = -1;
        ctl.live[j] = ctl.seek[j] = 0;
        live--;
    };
    // box_load's two common verdicts for the whole batch at once (vectorised, the same operations as box_margin
    // and box_load's test): 1 closed by the margin, 2 open with box_cycle's first try at CYCLE_AGE0; 0: ask
    // box_load (covered lanes, and the rest).
    static thread_local std::vector<u8> qv;
    static const bool no_quick = getenv("PARROCHA_NOQUICKLOAD") != nullptr;
    const bool quick = bp && !no_quick && bp->nrun == 0;
    if (quick) {
        static const bool no_cycle = getenv("PARROCHA_NOMANDELCYCLE") != nullptr;
        qv.resize(size_t(n));
        const MandelStep &ms = bp->step->mandel;
        const double *CR = cur + size_t(ms.cx) * L, *CI = cur + size_t(ms.cy) * L, *ZR = cur + size_t(ms.x) * L,
                     *ZI = cur + size_t(ms.y) * L;
        const u32 *un = bp->until, *up = bp->upid;
        const u32 end = bp->end, pid1 = bp->pid + 1;
        const u8 marg = bp->margin, pre = !no_cycle && bp->falseq.empty();
        u8 *__restrict q8 = qv.data();
        for (int i = 0; i < n; i++) {
            const double cr = CR[i], ci = CI[i], zr = ZR[i], zi = ZI[i];
            const u8 crit = u8((zr == cr) & (zi == ci)) | u8((zr == 0) & (zi == 0));
            const double xq = cr - 0.25, y2 = ci * ci, q = xq * xq + y2, x1 = cr + 1.0, card = q * (q + xq), disk = x1 * x1 + y2;
            const u8 in_m = u8(card + 2.0e-12 < 0.25 * y2) | u8(disk + 2.0e-12 < 0.0625);
            const u8 far = u8(card > 0.25 * y2 + 1e-9) & u8(disk > 0.0625 + 1e-9) & u8(std::fabs(cr) <= MandelStep::CB) &
                           u8(std::fabs(ci) <= MandelStep::CB);
            const u8 cov = u8(un[i] >= end) & u8(up[i] == pid1);
            const u8 m1 = marg & crit & in_m, m2 = pre & crit & far;
            q8[i] = cov ? 0 : m1 ? 1 : m2 ? 2 : 0;
        }
    }
    // Lanes reach the slots through a queue, in batch order. Without the prepass a lane enters as it is; with it
    // (as teseo's Prepass, lanes.rs) lanes go 32 at a time through their first PK periods first, every lane in
    // the fused pre/then kernels over a 32-lane register file (the kernels run_stream<32> uses: the same
    // operations, so the same bits), lanes whose condition is 0 keeping their state: most lanes of an
    // escape-time rendering are final within a few periods and never cost a slot's exit, retire and load. The
    // others enter with PK periods done. PARROCHA_NOPREPASS=1 turns it off.
    static const bool no_pre = getenv("PARROCHA_NOPREPASS") != nullptr;
    constexpr u64 PK = 8;
    const bool pre = !no_pre && pr.jpre && pr.jthen && count > PK + 1 && size_t(pr.cond) >= D;
    std::vector<double> PRv(pre ? NR * W : 0, 0.0);
    double *PRr = PRv.data();
    for (size_t c = 0; pre && c < consts.size(); c++) std::fill_n(PRr + (max_regs + c) * W, W, consts[c]);
    struct QL { int li; u32 first; };
    QL qu[W];
    int qh = 0, qn = 0;
    const u64 done0 = pre ? PK : 0;
    auto refill = [&]() {  // the next lanes that stay open into qu; false when there are none
        qh = qn = 0;
        while (next < n && qn == 0) {
            int m = 0;
            int lis[W];
            u32 fst[W];
            while (next < n && m < W) {
                const int li = next++;
                u64 first = BOX_AGE0;
                i64 add[16];
                if (quick && qv[size_t(li)] == 1) {  // box_load's margin verdict
                    for (size_t k = 0; k < D; k++)
                        if (counters >> k & 1) cur[k * L + size_t(li)] += double(i64(count) * bp->inc[k]);
                    so.margin++;
                    bp->mark(li);
                    so.boxed++;
                    continue;
                }
                if (quick && qv[size_t(li)] == 2) first = CYCLE_AGE0;
                else if (bp && box_load(*bp, cur, li, count, add, first, so)) {  // as run_stream's skip_covered
                    for (size_t k = 0; k < D; k++)
                        if (counters >> k & 1) cur[k * L + size_t(li)] += double(add[k]);
                    so.boxed++;
                    continue;
                }
                lis[m] = li, fst[m] = u32(std::min<u64>(first, 0xFFFFFFFFu));
                m++;
                if (!pre) break;  // one at a time, as it was
            }
            if (!m) break;
            if (!pre) { qu[qn++] = {lis[0], fst[0]}; break; }
            const int ng = (m + 3) / 4;
            for (size_t k = 0; k < D; k++) {
                double *row = PRr + k * W;
                for (int j = 0; j < m; j++) row[j] = cur[k * L + size_t(lis[j])];
                for (int j = m; j < 4 * ng; j++) row[j] = row[0];  // padding: a copy of a real lane
            }
            u64 alive = m == W ? ~u64(0) : (u64(1) << m) - 1;
            for (u64 st = 0; st < PK && alive; st++) {
                pr.jpre(PRr, ng);
                alive &= ~mask_zero<W>(PRr + size_t(pr.cond) * W);
                if (alive) pr.jthen(PRr, ng);
            }
            so.lane_units += u64(m) * PK;
            for (int j = 0; j < m; j++) {
                for (size_t k = 0; k < D; k++) cur[k * L + size_t(lis[j])] = PRr[k * W + size_t(j)];
                if (alive >> j & 1) qu[qn++] = {lis[j], fst[j]};
            }
        }
        return qn > 0;
    };
    for (;;) {
        for (int j = 0; j < 4; j++) {
            if (lane[j] >= 0) continue;
            if (qh == qn && !refill()) break;
            const QL ql = qu[qh++];
            const int li = ql.li;
            const u64 first = ql.first;
            lane[j] = li;
            for (size_t k = 0; k < D; k++) R[k * W + size_t(j)] = ctl.tort[k][j] = cur[k * L + size_t(li)];
            // s0: the lane's start on the period clock, done0 periods ago (modulo 2^64; only differences are
            // read); b0: the tortoise's time, now.
            ctl.s0[j] = P - done0, ctl.b0[j] = P, ctl.pw[j] = 8, ctl.nsave[j] = P + 8;
            evt[j] = P + count - done0, det[j] = 0, mult[j] = 0;
            att[j] = bp ? P + (std::max<u64>(first, done0 + 1) - done0) : ~u64(0);
            ctl.live[j] = ctl.seek[j] = ~u64(0);
            live++;
        }
        if (live == 0) break;
        u64 until = ~u64(0);
        for (int j = 0; j < 4; j++)
            if (lane[j] >= 0) until = std::min(until, det[j] ? evt[j] : std::min(evt[j], att[j]));
        ctl.maxp = until - P;  // >= 1: lanes are retired at their evt
        ctl.P = P;
        const u64 k = pr.jloop(R, &ctl);
        P += k;
        so.lane_units += u64(live) * k;
        if (ctl.reason == 1) {  // a condition 0 before this period's `then`: final
            for (int j = 0; j < 4; j++)
                if (lane[j] >= 0 && ctl.fz[j]) retire(j);
            continue;  // P < until
        }
        if (ctl.reason == 2) {
            for (int j = 0; j < 4; j++) {
                if (lane[j] < 0 || !ctl.seek[j] || !(ctl.eq1[j] | ctl.eqt[j])) continue;
                const u64 done = P - ctl.s0[j];
                if (done >= count) { retire(j); continue; }
                // The tortoise when it matches (as run_stream), else the state one period back.
                const bool t = ctl.eqt[j] != 0;
                const u64 lam = t ? P - ctl.b0[j] : 1, Rp = count - done, r = Rp % lam;
                for (size_t q = 0; q < D; q++)
                    if (counters >> q & 1) delta[q][j] = R[q * W + size_t(j)] - (t ? ctl.tort[q][j] : ctl.prev[q][j]);
                det[j] = 1;
                mult[j] = double(Rp / lam);
                evt[j] = P + r;
                ctl.seek[j] = 0;
                so.cycles++;
                if (r == 0) retire(j);
            }
            // The kernel stopped before its tortoise moves for this period: the other lanes due move here.
            for (int j = 0; j < 4; j++) {
                if (lane[j] < 0 || !ctl.seek[j] || ctl.nsave[j] != P) continue;
                for (size_t o = 0; o < D; o++)
                    if (pr.out_then[o] != o) ctl.tort[o][j] = R[o * W + size_t(j)];
                ctl.b0[j] = P;
                if (ctl.pw[j] < std::max<u64>(32, (P - ctl.s0[j]) / 16)) ctl.pw[j] *= 2;
                ctl.nsave[j] = P + ctl.pw[j];
            }
        }
        for (int j = 0; j < 4; j++)
            if (lane[j] >= 0 && evt[j] <= P) retire(j);  // the run's end, or a known cycle's remainder run
        for (int j = 0; j < 4; j++) {
            if (lane[j] < 0 || det[j] || att[j] > P) continue;
            double x[16];
            i64 add[16];
            for (size_t q = 0; q < D; q++) x[q] = R[q * W + size_t(j)];
            const u64 done = P - ctl.s0[j];
            so.box_tries++;
            u64 retry;
            if (box_certify(*bp, x, count - done, add, retry, done)) {
                for (size_t q = 0; q < D; q++)
                    R[q * W + size_t(j)] = counters >> q & 1 ? R[q * W + size_t(j)] + double(add[q]) : x[q];
                so.boxed++;
                bp->mark(lane[j]);
                retire(j);
            } else {
                att[j] = P + (retry ? retry : std::max<u64>(BOX_AGE0, done));
            }
        }
    }
    return so;
}

#endif

static std::atomic<u64> g_lanes{0}, g_cycles{0}, g_units{0}, g_batches{0}, g_lane_units{0}, g_box_tries{0};
static std::atomic<u64> g_lam_hist[5], g_det_pos{0}, g_det_r{0};
static std::atomic<u64> g_li_pre{0}, g_li_then{0}, g_li_else{0}, g_li_straight{0}, g_gathers{0};
static void report_stats() {
    fprintf(stderr, "type4 lane-instrs: pre %llu, then %llu, else %llu, straight %llu; gathers %llu\n", (unsigned long long)g_li_pre.load(),
            (unsigned long long)g_li_then.load(), (unsigned long long)g_li_else.load(), (unsigned long long)g_li_straight.load(), (unsigned long long)g_gathers.load());
    fprintf(stderr, "type4 eval: %llu batches, %llu lanes, %llu cycles found, %llu units executed (%.0f per batch)\n",
            (unsigned long long)g_batches.load(), (unsigned long long)g_lanes.load(), (unsigned long long)g_cycles.load(),
            (unsigned long long)g_units.load(), double(g_units.load()) / double(std::max<u64>(1, g_batches.load())));
    fprintf(stderr, "type4 eval: %llu lane-units (%.0f per lane); z² + c certificate: %llu lanes closed in %llu tries, %llu by the margin\n",
            (unsigned long long)g_lane_units.load(), double(g_lane_units.load()) / double(std::max<u64>(1, g_lanes.load())),
            (unsigned long long)g_boxed.load(), (unsigned long long)g_box_tries.load(), (unsigned long long)g_margin.load());
}

void Type4::eval(const double *in, double *out, int n_total, Scratch &s) const {
    // `n` is the number of active lanes: frozen lanes are compacted to the end of the batch (see compact()), and
    // `perm` maps batch positions back to input lanes.
    int n = n_total;
    static bool reg = [] { if (getenv("PARROCHA_TRAZA")) atexit(report_stats); return true; }();
    (void)reg;
    static const bool stats_on = getenv("PARROCHA_TRAZA") != nullptr;
    u64 units_exec = 0, lane_units = 0;
    s.cycles_found = 0;
    const Impl *ip = impl.get();
    if (ip->unmerged)  // a NaN input: the merged sequence is only proven for numbers
        for (int k = 0; k < nin && ip == impl.get(); k++)
            for (int i = 0; i < n; i++)
                if (std::isnan(in[size_t(k) * LANES + i])) { ip = ip->unmerged.get(); break; }
    const Impl &I = *ip;
    constexpr int L = LANES;
    double *cur = s.stack[0].data(), *nxt = s.stack[1].data();
    for (int k = 0; k < nin; k++) {
        double lo = domain[2 * k], hi = domain[2 * k + 1];
        for (int i = 0; i < n; i++) cur[size_t(k) * L + i] = std::clamp(in[size_t(k) * L + i], lo, hi);
    }
    double *R = s.regs.data();
    // State versioning: the stack only changes when some lane takes a branch (or a straight unit runs). A
    // program whose condition was false in every lane at the current version would be false again, and is
    // identity on false: skip it in O(1). Exact, since a unit is a pure function of the stack.
    u64 version = 1;
    s.false_at.assign(I.programs.size(), 0);
    s.tort.resize(size_t(I.max_depth + 1) * L);
    s.power.assign(L, 1);
    s.lam.assign(L, 0);
    s.left.assign(L, -1);  // absolute position at which a lane freezes (-1: no cycle yet)
    s.mult.assign(L, 0);
    s.frozen.assign(L, 0);
    s.perm.resize(L);
    for (int i = 0; i < L; i++) s.perm[size_t(i)] = u32(i);
    s.mandel_until.assign(L, 0);
    s.mandel_pid.assign(L, 0);
    const size_t SD = size_t(I.max_depth) + 1;  // stack slots to move when compacting
    static const bool no_brent = getenv("PARROCHA_NOBRENT") != nullptr;
    // Super-run: a stretch where the program sequence is periodic with period q (q ≤ 4), all programs Brent-
    // eligible with the same depth. States are compared at period boundaries.
    size_t run_start = 0, run_end = 0, q = 1;
    bool brent = false;
    u64 counters = 0;
    bool any_frozen = false;
    size_t pos = 0;
    auto start_run = [&](size_t p) {
        run_start = p;
        brent = false;
        if (any_frozen) std::fill(s.frozen.begin(), s.frozen.end(), 0);
        any_frozen = false;
        n = n_total;  // compacted lanes rejoin: their values sit in both stack buffers
        size_t N = I.seq.size();
        size_t best_q = 0;
        for (size_t qq = 1; qq <= 4 && !best_q; qq++) {
            if (p + qq + 64 > N) break;
            bool ok = true;
            for (size_t k = 0; k < 64 && ok; k++) ok = I.seq[p + k] == I.seq[p + k + qq];
            if (ok) best_q = qq;
        }
        if (no_brent || !best_q) { run_end = I.run_end[p]; return; }
        size_t e = p + best_q;
        while (e < N && I.seq[e] == I.seq[e - best_q]) e++;
        e = p + (e - p) / best_q * best_q;  // whole periods only
        u64 cnt = ~u64(0), any_cnt = 0;
        u16 din = I.programs[I.seq[p]].din;
        bool ok = true;
        for (size_t k = 0; k < best_q; k++) {
            const Program &pk = I.programs[I.seq[p + k]];
            if (!pk.brent || pk.din != din) ok = false;
            cnt &= pk.counters | pk.passive;
            any_cnt |= pk.counters;
        }
        q = best_q;
        run_end = e;
        if (!ok || e - p < 64 * q) return;
        brent = true;
        counters = cnt & any_cnt;
        std::memcpy(s.tort.data(), cur, sizeof(double) * size_t(din) * L);
        std::fill(s.power.begin(), s.power.end(), 1);
        std::fill(s.lam.begin(), s.lam.end(), 0);
        std::fill(s.left.begin(), s.left.end(), -1);
    };
    // Earliest pending freeze position: freeze_due() is O(1) until then.
    i64 next_freeze = std::numeric_limits<i64>::max();
    auto freeze_due = [&]() {  // lanes whose freeze position has been reached (skipped units were no-ops)
        if (i64(pos) < next_freeze) return;
        next_freeze = std::numeric_limits<i64>::max();
        for (int i = 0; i < n; i++) {
            if (s.frozen[size_t(i)] || s.left[size_t(i)] < 0) continue;
            if (size_t(s.left[size_t(i)]) > pos) { next_freeze = std::min(next_freeze, s.left[size_t(i)]); continue; }
            const size_t D = I.programs[I.seq[run_start]].din;
            for (size_t k = 0; k < D; k++)
                if (counters >> k & 1) cur[k * L + size_t(i)] += s.mult[size_t(i)] * s.tort[k * L + size_t(i)];
            s.frozen[size_t(i)] = 1;
            any_frozen = true;
        }
    };
    // Moves frozen lanes behind the active ones; their (final) stack is mirrored into both buffers.
    auto compact = [&]() {
        int nf = 0;
        for (int i = 0; i < n; i++) nf += s.frozen[size_t(i)];
        if (nf < 16 || nf * 4 < n) return;
        // Only the first n entries move (the rest are already frozen and stay put); scratch buffers are reused.
        static thread_local std::vector<int> order;
        static thread_local std::vector<u64> tmpv;
        order.clear();
        for (int i = 0; i < n; i++) if (!s.frozen[size_t(i)]) order.push_back(i);
        int na = int(order.size());
        for (int i = 0; i < n; i++) if (s.frozen[size_t(i)]) order.push_back(i);
        double tmp[Type4::LANES];
        auto perm_d = [&](double *a) {
            for (int i = 0; i < n; i++) tmp[i] = a[order[size_t(i)]];
            std::memcpy(a, tmp, sizeof(double) * size_t(n));
        };
        for (size_t k = 0; k < SD; k++) {
            perm_d(cur + k * L);
            perm_d(s.tort.data() + k * L);
            std::memcpy(nxt + k * L + na, cur + k * L + na, sizeof(double) * size_t(n - na));
        }
        auto perm_v = [&](auto &v) {
            using T = typename std::decay_t<decltype(v)>::value_type;
            static_assert(sizeof(T) <= sizeof(u64));
            if (tmpv.size() < size_t(n)) tmpv.resize(size_t(L));
            T *c = reinterpret_cast<T *>(tmpv.data());
            std::memcpy(c, v.data(), sizeof(T) * size_t(n));
            for (int i = 0; i < n; i++) v[size_t(i)] = c[size_t(order[size_t(i)])];
        };
        perm_v(s.power);
        perm_v(s.lam);
        perm_v(s.left);
        perm_v(s.mult);
        perm_v(s.frozen);
        perm_v(s.perm);
        perm_v(s.mandel_until);
        perm_v(s.mandel_pid);
        n = na;
    };
    while (pos < I.seq.size()) {
        if (pos >= run_end) {
            if (brent) freeze_due();  // pending freezes: their state held over the skipped no-op units
            start_run(pos);
            static const bool no_stream = getenv("PARROCHA_NOSTREAM") != nullptr;
            static const bool no_fast = getenv("PARROCHA_NOFASTBRENT") != nullptr;
            if (brent && !no_stream && size_t(I.max_regs) + I.consts.size() <= 256 && run_end - pos >= 64 * q) {
                std::vector<const Program *> prs;
                for (size_t k = 0; k < q; k++) {
                    const Program &pk = I.programs[I.seq[pos + k]];
                    if (!pk.has_if || !pk.identity_on_false || !pk.brent || pk.out_then.size() != pk.din || pk.din > 16) {
                        prs.clear();
                        break;
                    }
                    prs.push_back(&pk);
                }
                if (!prs.empty()) {
                    StreamOut so;
                    // The z² + c certificate (box_plan) needs exact counters, as the fast modes do.
                    static const bool no_box = getenv("PARROCHA_NOMANDEL") != nullptr;
                    const bool exact = counters_exact(counters, prs[0]->din, (run_end - pos) / q * prs.size(), cur, n);
                    BoxPlan bplan;
                    BoxPlan *bp = !no_box && exact && box_plan(I, prs, counters, run_end, bplan) ? &bplan : nullptr;
                    if (bp) bp->until = s.mandel_until.data(), bp->upid = s.mandel_pid.data();
#if PARROCHA_X64_JIT
                    if (prs.size() == 1 && prs[0]->jloop && counters == prs[0]->counters && exact)
                        so = run_stream_loop(*prs[0], I.consts, I.max_regs, run_end - pos, cur, n, bp);
                    else
#endif
                    so = run_stream<32>(prs, I.consts, I.max_regs, (run_end - pos) / q, counters, cur, n, !no_fast && exact, bp);
                    g_boxed += so.boxed;
                    g_margin += so.margin;
                    g_box_tries += so.box_tries;
                    s.cycles_found += so.cycles;
                    lane_units += so.lane_units;
                    units_exec += run_end - pos;
                    brent = false;
                    pos = run_end;
                    version++;
                    continue;
                }
            }
        } else if (brent) {
            freeze_due();
        }
        u32 pid = I.seq[pos];
        const Program &pr = I.programs[pid];
        if (pr.has_if && pr.identity_on_false && s.false_at[pid] == version) {
            pos = (brent && q > 1) ? pos + 1 : I.run_end[pos];
            continue;
        }
        // A program reading one slot: its outputs by that slot's value, each value evaluated once per thread.
        // The missing values run the program below on gathered lanes (each lane computes what it would in
        // place: the operations are per lane), so the outputs are the same bits.
        static const bool no_memo = getenv("PARROCHA_NOMEMO") != nullptr;
        if (pr.memo_slot >= 0 && !no_memo && !brent && !any_frozen && n >= 256 && !I.has_int) {
            constexpr size_t CAP = 1 << 16;
            const double *key = cur + size_t(pr.memo_slot) * L;
            double vmax = -1;
            u8 good = 1;
            int i0 = 0;
#if PARROCHA_AVX2
            {
                const __m256d zero = _mm256_setzero_pd(), capv = _mm256_set1_pd(double(CAP));
                __m256d mx = _mm256_set1_pd(-1.0);
                int bad = 0;
                for (; i0 + 4 <= n; i0 += 4) {
                    const __m256d v = _mm256_loadu_pd(key + i0);
                    const __m256d ok = _mm256_and_pd(_mm256_and_pd(_mm256_cmp_pd(v, zero, _CMP_GE_OQ), _mm256_cmp_pd(v, capv, _CMP_LT_OQ)),
                                                     _mm256_cmp_pd(_mm256_round_pd(v, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC), v, _CMP_EQ_OQ));
                    bad |= (_mm256_movemask_pd(ok) ^ 15) | _mm256_movemask_pd(v);  // a failed test, or a sign bit (−0)
                    mx = _mm256_max_pd(mx, v);
                }
                alignas(32) double m4[4];
                _mm256_store_pd(m4, mx);
                vmax = std::max(std::max(m4[0], m4[1]), std::max(m4[2], m4[3]));
                good = bad == 0;
            }
#endif
            for (int i = i0; i < n; i++) {
                const double v = key[i];
                u64 b;
                std::memcpy(&b, &v, 8);
                good &= u8(v >= 0) & u8(v < double(CAP)) & u8(v == std::trunc(v)) & u8((b >> 63) == 0);
                vmax = std::max(vmax, v);
            }
            if (good) {
                const size_t no = pr.out_then.size();
                if (s.memo_key != &pr) {
                    s.memo_key = &pr;
                    s.memo_cap = 0;
                    s.memo_have.clear();
                }
                if (size_t(vmax) >= s.memo_cap) {  // grow: room up to vmax (doubling), re-laid out
                    const size_t cap = std::min(CAP, std::max<size_t>(size_t(vmax) + 1, 2 * s.memo_cap));
                    std::vector<double> nv(no * cap);
                    for (size_t o = 0; o < no; o++)
                        std::memcpy(nv.data() + o * cap, s.memo_val.data() + o * s.memo_cap, sizeof(double) * s.memo_cap);
                    s.memo_val = std::move(nv);
                    s.memo_have.resize(cap, 0);
                    s.memo_cap = cap;
                }
                const size_t cap = s.memo_cap;
                u8 *have = s.memo_have.data();
                u32 *ix = s.idx.data();
                if (s.memo_ix.size() < size_t(L)) s.memo_ix.resize(size_t(L));
                u32 *kx = s.memo_ix.data();
                for (int i = 0; i < n; i++) kx[i] = u32(i32(key[i]));
                int m = 0;
                for (int i = 0; i < n; i++) {
                    const size_t v = kx[i];
                    if (have[v]) continue;
                    have[v] = 2;  // pending: the first lane with this value computes it
                    ix[m++] = u32(i);
                }
                if (m) {
                    double *R2 = s.regs2.data();
                    for (size_t k = 0; k < size_t(pr.din); k++)
                        for (int j = 0; j < m; j++) R2[k * L + size_t(j)] = cur[k * L + ix[j]];
                    const bool cnd = pr.has_if;
                    if (cnd) exec(pr.pre, R2, m);
                    const double *c = cnd ? R2 + size_t(pr.cond) * L : nullptr;
                    int ntrue = 0;
                    for (int j = 0; cnd && j < m; j++) ntrue += c[j] != 0;
                    if (!cnd || ntrue) exec(pr.then_, R2, m, nullptr, cnd ? 0 : pr.exec_block);
                    if (cnd && ntrue < m) exec(pr.else_, R2, m);
                    for (size_t o = 0; o < no; o++) {
                        const double *t = R2 + size_t(pr.out_then[o]) * L;
                        const double *e = cnd ? R2 + size_t(pr.out_else[o]) * L : t;
                        double *tab = s.memo_val.data() + o * cap;
                        for (int j = 0; j < m; j++) tab[kx[ix[j]]] = cnd && c[j] == 0 ? e[j] : t[j];
                    }
                    for (int j = 0; j < m; j++) have[kx[ix[j]]] = 1;
                }
                for (size_t o = 0; o < no; o++) {
                    const double *__restrict tab = s.memo_val.data() + o * cap;
                    double *__restrict d = nxt + o * L;
                    int i = 0;
#if PARROCHA_AVX2
                    for (; i + 4 <= n; i += 4)
                        _mm256_storeu_pd(d + i, _mm256_i32gather_pd(tab, _mm_loadu_si128(reinterpret_cast<const __m128i *>(kx + i)), 8));
#endif
                    for (; i < n; i++) d[i] = tab[kx[i]];
                }
                std::swap(cur, nxt);
                version++;
                pos++;
                units_exec++;
                lane_units += u64(n);
                continue;
            }
        }
        // Only the active lanes: after compaction n can be far below L.
        if (n == L) std::memcpy(R, cur, sizeof(double) * size_t(pr.din) * L);
        else
            for (size_t k = 0; k < size_t(pr.din); k++) std::memcpy(R + k * L, cur + k * L, sizeof(double) * size_t(n));
        if (!pr.has_if) {
            if (stats_on) g_li_straight += u64(n) * pr.then_.size();
            exec(pr.then_, R, n, s.iregs.empty() ? nullptr : s.iregs.data(), pr.exec_block);
            for (size_t o = 0; o < pr.out_then.size(); o++)
                std::memcpy(nxt + o * L, R + size_t(pr.out_then[o]) * L, sizeof(double) * size_t(n));
            std::swap(cur, nxt);
            version++;
            pos++;
            continue;
        }
        exec(pr.pre, R, n);
        if (stats_on) g_li_pre += u64(n) * pr.pre.size();
        double *c = R + size_t(pr.cond) * L;
        if (any_frozen)
            for (int i = 0; i < n; i++) if (s.frozen[size_t(i)]) c[i] = 0;
        int ntrue = 0;
        for (int i = 0; i < n; i++) ntrue += c[i] != 0;
        if (ntrue == 0 && pr.identity_on_false) {
            if (!any_frozen) s.false_at[pid] = version;  // forced-false (frozen) lanes do not hold beyond this run
            // Skip the run of identical units; inside a periodic super-run, skip only this unit (the next program
            // differs, or the same reasoning applies to it via false_at).
            pos = (brent && q > 1) ? pos + 1 : I.run_end[pos];
            continue;
        }
        static const bool no_gather = getenv("PARROCHA_NOGATHER") != nullptr;
        if (ntrue && !no_gather && ntrue * 8 <= n) {
            // Sparse branch: run `then` on the true lanes only (gathered into their own register file; every
            // lane computes the same values as before), `else` on all lanes, then scatter.
            u32 *ix = s.idx.data();
            int k = 0;
            for (int i = 0; i < n; i++) if (c[i] != 0) ix[k++] = u32(i);
            double *R2 = s.regs2.data();
            for (size_t r = 0; r < I.max_regs; r++) {
                const double *src = R + r * L;
                double *dst = R2 + r * L;
                for (int j = 0; j < k; j++) dst[j] = src[ix[j]];
            }
            exec(pr.then_, R2, k);
            exec(pr.else_, R, n);
            if (stats_on) { g_li_then += u64(k) * pr.then_.size(); g_li_else += u64(n) * pr.else_.size(); g_gathers++; }
            for (size_t o = 0; o < pr.out_then.size(); o++) {
                const double *t = R2 + size_t(pr.out_then[o]) * L, *e = R + size_t(pr.out_else[o]) * L;
                double *d = nxt + o * L;
                std::memcpy(d, e, sizeof(double) * size_t(n));
                for (int j = 0; j < k; j++) d[ix[j]] = t[j];
            }
        } else {
            if (ntrue) exec(pr.then_, R, n);
            if (ntrue < n) exec(pr.else_, R, n);
            if (stats_on) { g_li_then += ntrue ? u64(n) * pr.then_.size() : 0; g_li_else += ntrue < n ? u64(n) * pr.else_.size() : 0; }
            for (size_t o = 0; o < pr.out_then.size(); o++) {
                const double *t = R + size_t(pr.out_then[o]) * L, *e = R + size_t(pr.out_else[o]) * L;
                double *d = nxt + o * L;
                // Both sides are valid arrays: load both and blend (a conditional load becomes vmaskmovpd).
                for (int i = 0; i < n; i++) { const double tv = t[i], evl = e[i]; d[i] = c[i] != 0 ? tv : evl; }
            }
        }
        std::swap(cur, nxt);
        version++;
        pos++;
        units_exec++;
        lane_units += u64(n);
        if (!brent || pos >= run_end || (pos - run_start) % q != 0) continue;
        // Brent per lane on the non-counter slots, sampled at period boundaries, bit for bit.
        // Vector passes: eq flags over the non-counter slots and lam++ for every lane (lam of inactive lanes is
        // never read again); then only lanes that matched or reached their power of two get scalar work.
        const size_t D = pr.din;
        static const bool scalar_brent = getenv("PARROCHA_SCALARBRENT") != nullptr;
        if (s.need.size() < L + 8) s.need.assign(L + 8, 0);
        u8 *need = s.need.data();
        u32 *lamv = s.lam.data(), *pwv = s.power.data();
        if (!scalar_brent) {
            // Restrict-qualified locals: through a plain u8* every store may alias the bounds and the inputs, and
            // the loops stay scalar.
            const int nl = n;
            u8 *__restrict nd = need;
            for (int i = 0; i < nl; i++) nd[i] = 1;
            for (size_t k = 0; k < D; k++) {
                if (counters >> k & 1) continue;
                const u64 *__restrict cv = reinterpret_cast<const u64 *>(cur + k * L);
                const u64 *__restrict tv = reinterpret_cast<const u64 *>(s.tort.data() + k * L);
                for (int i = 0; i < nl; i++) nd[i] &= u8(cv[i] == tv[i]);
            }
            const u8 *__restrict fz = s.frozen.data();
            const i64 *__restrict lf = s.left.data();
            u32 *__restrict lv = lamv;
            const u32 *__restrict pv = pwv;
            for (int i = 0; i < nl; i++) {
                u32 l1 = lv[i] + 1;
                lv[i] = l1;
                u8 act = u8(fz[i] == 0) & u8(lf[i] < 0);
                nd[i] = u8((nd[i] | u8(u8(l1 == pv[i]) << 1)) & u8(-act));
            }
            for (int i = nl; i < nl + 8; i++) nd[i] = 0;
        }
        for (int i = 0; i < n; i++) {
            bool eq;
            if (!scalar_brent) {
                if ((i & 7) == 0) {  // skip 8 lanes with nothing to do at once
                    u64 w;
                    std::memcpy(&w, need + i, 8);
                    if (!w) { i += 7; continue; }
                }
                if (!need[i]) continue;
                eq = need[i] & 1;
            } else {
                if (s.frozen[size_t(i)] || s.left[size_t(i)] >= 0) continue;
                eq = true;
                for (size_t k = 0; k < D && eq; k++) {
                    if (counters >> k & 1) continue;
                    u64 a, b;
                    std::memcpy(&a, &cur[k * L + size_t(i)], 8);
                    std::memcpy(&b, &s.tort[k * L + size_t(i)], 8);
                    eq = a == b;
                }
                lamv[i]++;
            }
            u32 &lam = lamv[i], &pw = pwv[i];
            if (eq) {
                // Period lam (in periods of q units). With Rp periods left, after r = Rp mod lam more periods the
                // state equals the run's final state; counters gain m·delta (delta: change over one cycle).
                u64 Rp = (run_end - pos) / q;
                u64 r = Rp % lam, m = Rp / lam;
                for (size_t k = 0; k < D; k++)
                    if (counters >> k & 1) s.tort[k * L + size_t(i)] = cur[k * L + size_t(i)] - s.tort[k * L + size_t(i)];
                s.mult[size_t(i)] = double(m);
                s.cycles_found++;
                if (stats_on) {
                    g_lam_hist[lam == 1 ? 0 : lam == 2 ? 1 : lam <= 4 ? 2 : lam <= 16 ? 3 : 4]++;
                    g_det_pos += pos - run_start;
                    g_det_r += r * q;
                }
                s.left[size_t(i)] = i64(pos + r * q);
                next_freeze = std::min(next_freeze, s.left[size_t(i)]);
            } else if (lam == pw) {
                for (size_t k = 0; k < D; k++) s.tort[k * L + size_t(i)] = cur[k * L + size_t(i)];
                pw *= 2;
                lam = 0;
            }
        }
        freeze_due();
        compact();
    }
    if (stats_on) {
        static bool reg = [] { atexit([] { fprintf(stderr, "type4 brent: lam 1:%llu 2:%llu 3-4:%llu 5-16:%llu >16:%llu; mean detect pos %.1f units, mean extra %.1f units\n",
            (unsigned long long)g_lam_hist[0], (unsigned long long)g_lam_hist[1], (unsigned long long)g_lam_hist[2], (unsigned long long)g_lam_hist[3], (unsigned long long)g_lam_hist[4],
            double(g_det_pos) / double(std::max<u64>(1, g_lam_hist[0] + g_lam_hist[1] + g_lam_hist[2] + g_lam_hist[3] + g_lam_hist[4])),
            double(g_det_r) / double(std::max<u64>(1, g_lam_hist[0] + g_lam_hist[1] + g_lam_hist[2] + g_lam_hist[3] + g_lam_hist[4]))); }); return true; }();
        (void)reg;
    }
    g_batches++;
    g_lanes += u64(n_total);
    g_cycles += s.cycles_found;
    g_units += units_exec;
    g_lane_units += lane_units;
    for (int k = 0; k < nout; k++) {
        double lo = range[2 * k], hi = range[2 * k + 1];
        for (int i = 0; i < n_total; i++) {
            double v = cur[size_t(k) * L + i];
            out[size_t(k) * L + s.perm[size_t(i)]] = std::isfinite(v) ? std::clamp(v, lo, hi) : lo;
        }
    }
}

}  // namespace parrocha
