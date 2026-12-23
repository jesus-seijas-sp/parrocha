#include "pscalc.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace parrocha {

namespace {

constexpr size_t kMaxIns = 1 << 20;   // instructions in all procedures
constexpr size_t kMaxStack = 100;     // operand stack (the limit of §7.10.5)
constexpr int kMaxDepth = 64;         // nesting of procedures

bool ps_white(u8 c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == 0; }
bool ps_delim(u8 c) { return ps_white(c) || c == '{' || c == '}' || c == '%' || c == '(' || c == ')' || c == '[' || c == ']' || c == '/' || c == '<' || c == '>'; }

// A number token, as PostScript reads it (integers, reals, signs, exponents). Radix numbers are not allowed in
// type 4 functions.
bool ps_number(std::string_view t, double *v) {
    if (t.empty() || t.size() > 64) return false;
    char buf[65];
    std::memcpy(buf, t.data(), t.size());
    buf[t.size()] = 0;
    bool digit = false;
    for (char c : t) {
        if (c >= '0' && c <= '9') digit = true;
        else if (c != '+' && c != '-' && c != '.' && c != 'e' && c != 'E') return false;
    }
    if (!digit) return false;
    char *end = nullptr;
    const double d = std::strtod(buf, &end);
    if (end != buf + t.size() || !std::isfinite(d)) return false;
    *v = d;
    return true;
}

}  // namespace

bool PsCalc::parse(Bytes code) {
    procs_.clear();
    size_t i = 0, total = 0;
    while (i < code.n && (ps_white(code.p[i]) || code.p[i] == '%')) {
        if (code.p[i] == '%') { while (i < code.n && code.p[i] != '\n' && code.p[i] != '\r') i++; }
        else i++;
    }
    if (i >= code.n || code.p[i] != '{') return false;
    i++;
    procs_.emplace_back();
    std::vector<u32> open{0};  // procedures being read
    static constexpr struct { const char *name; Op op; } kOps[] = {
        {"abs", Abs}, {"add", Add}, {"atan", Atan}, {"ceiling", Ceiling}, {"cos", Cos}, {"cvi", Cvi}, {"cvr", Cvr},
        {"div", Div}, {"exp", Exp}, {"floor", Floor}, {"idiv", Idiv}, {"ln", Ln}, {"log", Log}, {"mod", Mod},
        {"mul", Mul}, {"neg", Neg}, {"round", Round}, {"sin", Sin}, {"sqrt", Sqrt}, {"sub", Sub},
        {"truncate", Truncate}, {"and", And}, {"or", Or}, {"not", Not}, {"xor", Xor}, {"bitshift", Bitshift},
        {"eq", Eq}, {"ne", Ne}, {"gt", Gt}, {"ge", Ge}, {"lt", Lt}, {"le", Le}, {"copy", Copy}, {"dup", Dup},
        {"exch", Exch}, {"index", Index}, {"pop", Pop}, {"roll", Roll},
    };
    while (!open.empty()) {
        while (i < code.n && (ps_white(code.p[i]) || code.p[i] == '%')) {
            if (code.p[i] == '%') { while (i < code.n && code.p[i] != '\n' && code.p[i] != '\r') i++; }
            else i++;
        }
        if (i >= code.n) return false;
        auto &cur = procs_[open.back()];
        if (++total > kMaxIns) return false;
        const u8 c = code.p[i];
        if (c == '{') {
            if (open.size() >= size_t(kMaxDepth)) return false;
            const u32 idx = u32(procs_.size());
            procs_[open.back()].push_back({ProcRef, 0, idx, 0});
            procs_.emplace_back();
            open.push_back(idx);
            i++;
            continue;
        }
        if (c == '}') {
            for (const Ins &x : procs_[open.back()])
                if (x.op == ProcRef) return false;  // a procedure that is not the operand of if / ifelse
            open.pop_back();
            i++;
            continue;
        }
        size_t j = i;
        while (j < code.n && !ps_delim(code.p[j])) j++;
        if (j == i) return false;
        const std::string_view t(reinterpret_cast<const char *>(code.p + i), j - i);
        i = j;
        double v;
        if (ps_number(t, &v)) { cur.push_back({Num, v}); continue; }
        if (t == "true" || t == "false") { cur.push_back({Bool, t == "true" ? 1.0 : 0.0}); continue; }
        if (t == "if") {
            if (cur.empty() || cur.back().op != ProcRef) return false;
            cur.back().op = If;
            continue;
        }
        if (t == "ifelse") {
            if (cur.size() < 2 || cur[cur.size() - 1].op != ProcRef || cur[cur.size() - 2].op != ProcRef) return false;
            const u32 b = cur.back().a;
            cur.pop_back();
            cur.back().op = IfElse;
            cur.back().b = b;
            continue;
        }
        bool known = false;
        for (const auto &o : kOps)
            if (t == o.name) { cur.push_back({o.op}); known = true; break; }
        if (!known) return false;
    }
    return true;
}

bool PsCalc::run(u32 p, std::vector<Val> &st, int depth) const {
    if (depth > kMaxDepth) return false;
    auto num = [&](Val v, double *d) { if (v.b) return false; *d = v.d; return true; };
    auto isint = [](double d) { return d == std::floor(d) && std::fabs(d) < 2147483648.0; };
    for (const Ins &x : procs_[p]) {
        const size_t n = st.size();
        switch (x.op) {
        case Num:
        case Bool:
            if (n >= kMaxStack) return false;
            st.push_back({x.v, x.op == Bool});
            break;
        case If: {
            if (n < 1 || !st.back().b) return false;
            const bool c = st.back().d != 0;
            st.pop_back();
            if (c && !run(x.a, st, depth + 1)) return false;
            break;
        }
        case IfElse: {
            if (n < 1 || !st.back().b) return false;
            const bool c = st.back().d != 0;
            st.pop_back();
            if (!run(c ? x.a : x.b, st, depth + 1)) return false;
            break;
        }
        case Abs: case Ceiling: case Cos: case Cvi: case Cvr: case Floor: case Ln: case Log: case Neg:
        case Round: case Sin: case Sqrt: case Truncate: {
            double a;
            if (n < 1 || !num(st.back(), &a)) return false;
            double r = a;
            switch (x.op) {
            case Abs: r = std::fabs(a); break;
            case Ceiling: r = std::ceil(a); break;
            case Cos: r = std::cos(a * (M_PI / 180)); break;
            case Cvi: r = std::trunc(a); if (!(std::fabs(r) < 2147483648.0)) return false; break;
            case Cvr: break;
            case Floor: r = std::floor(a); break;
            case Ln: if (!(a > 0)) return false; r = std::log(a); break;
            case Log: if (!(a > 0)) return false; r = std::log10(a); break;
            case Neg: r = -a; break;
            case Round: r = std::floor(a + 0.5); break;
            case Sin: r = std::sin(a * (M_PI / 180)); break;
            case Sqrt: if (a < 0) return false; r = std::sqrt(a); break;
            case Truncate: r = std::trunc(a); break;
            default: break;
            }
            st.back() = {r, false};
            break;
        }
        case Add: case Sub: case Mul: case Div: case Idiv: case Mod: case Atan: case Exp: case Bitshift: {
            double a, b;
            if (n < 2 || !num(st[n - 2], &a) || !num(st[n - 1], &b)) return false;
            double r = 0;
            switch (x.op) {
            case Add: r = a + b; break;
            case Sub: r = a - b; break;
            case Mul: r = a * b; break;
            case Div: if (b == 0) return false; r = a / b; break;
            case Idiv: if (!isint(a) || !isint(b) || b == 0) return false; r = std::trunc(a / b); break;
            case Mod: if (!isint(a) || !isint(b) || b == 0) return false; r = std::fmod(a, b); break;
            case Atan: {
                if (a == 0 && b == 0) return false;
                r = std::atan2(a, b) * (180 / M_PI);
                if (r < 0) r += 360;
                break;
            }
            case Exp: r = std::pow(a, b); break;
            case Bitshift: {
                if (!isint(a) || !isint(b)) return false;
                const i64 v = i64(a), s = i64(b);
                const u32 u = u32(i32(v));
                r = s >= 32 || s <= -32 ? 0 : s >= 0 ? double(i32(u << s)) : double(i32(u >> -s));
                break;
            }
            default: break;
            }
            if (!std::isfinite(r)) return false;
            st.pop_back();
            st.back() = {r, false};
            break;
        }
        case And: case Or: case Xor: {
            if (n < 2 || st[n - 2].b != st[n - 1].b) return false;
            const Val a = st[n - 2], b = st[n - 1];
            double r;
            if (a.b) {
                const bool p0 = a.d != 0, p1 = b.d != 0;
                r = x.op == And ? (p0 && p1) : x.op == Or ? (p0 || p1) : (p0 != p1);
            } else {
                if (!isint(a.d) || !isint(b.d)) return false;
                const i32 p0 = i32(a.d), p1 = i32(b.d);
                r = x.op == And ? (p0 & p1) : x.op == Or ? (p0 | p1) : (p0 ^ p1);
            }
            st.pop_back();
            st.back() = {r, a.b};
            break;
        }
        case Not: {
            if (n < 1) return false;
            Val &a = st.back();
            if (a.b) a.d = a.d != 0 ? 0 : 1;
            else if (isint(a.d)) a.d = double(~i32(a.d));
            else return false;
            break;
        }
        case Eq: case Ne: case Gt: case Ge: case Lt: case Le: {
            if (n < 2) return false;
            const Val a = st[n - 2], b = st[n - 1];
            if ((x.op != Eq && x.op != Ne) && (a.b || b.b)) return false;
            bool r = false;
            switch (x.op) {
            case Eq: r = a.d == b.d && a.b == b.b; break;
            case Ne: r = !(a.d == b.d && a.b == b.b); break;
            case Gt: r = a.d > b.d; break;
            case Ge: r = a.d >= b.d; break;
            case Lt: r = a.d < b.d; break;
            case Le: r = a.d <= b.d; break;
            default: break;
            }
            st.pop_back();
            st.back() = {r ? 1.0 : 0.0, true};
            break;
        }
        case Dup:
            if (n < 1 || n >= kMaxStack) return false;
            st.push_back(st.back());
            break;
        case Exch:
            if (n < 2) return false;
            std::swap(st[n - 1], st[n - 2]);
            break;
        case Pop:
            if (n < 1) return false;
            st.pop_back();
            break;
        case Copy: {
            double c;
            if (n < 1 || !num(st.back(), &c) || !isint(c) || c < 0) return false;
            st.pop_back();
            const size_t k = size_t(c);
            if (k > st.size() || st.size() + k > kMaxStack) return false;
            const size_t base = st.size() - k;
            for (size_t q = 0; q < k; q++) st.push_back(st[base + q]);
            break;
        }
        case Index: {
            double c;
            if (n < 1 || !num(st.back(), &c) || !isint(c) || c < 0) return false;
            st.pop_back();
            const size_t k = size_t(c);
            if (k >= st.size()) return false;
            st.push_back(st[st.size() - 1 - k]);
            break;
        }
        case Roll: {
            double cn, cj;
            if (n < 2 || !num(st[n - 2], &cn) || !num(st[n - 1], &cj) || !isint(cn) || !isint(cj) || cn < 0) return false;
            st.pop_back();
            st.pop_back();
            const i64 k = i64(cn);
            if (k > i64(st.size())) return false;
            if (k > 0) {
                i64 j = i64(cj) % k;
                if (j < 0) j += k;
                std::rotate(st.end() - k, st.end() - j, st.end());
            }
            break;
        }
        case ProcRef:
            return false;
        }
    }
    return true;
}

bool PsCalc::eval(const double *in, int nin, double *out, int nout) const {
    if (procs_.empty() || nin < 0 || nout < 0 || size_t(nin) > kMaxStack) return false;
    std::vector<Val> st;
    st.reserve(kMaxStack);
    for (int i = 0; i < nin; i++) st.push_back({in[i], false});
    if (!run(0, st, 0) || st.size() < size_t(nout)) return false;
    for (int k = 0; k < nout; k++) out[k] = st[st.size() - size_t(nout) + size_t(k)].d;
    return true;
}

}  // namespace parrocha
