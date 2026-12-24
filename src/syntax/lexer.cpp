#include "lexer.hpp"

#include <cmath>

namespace parrocha {

void Lexer::skip_ws() {
    while (pos_ < b_.n) {
        u8 c = b_.p[pos_];
        if (is_white(c)) {
            pos_++;
        } else if (c == '%') {
            while (pos_ < b_.n && b_.p[pos_] != '\n' && b_.p[pos_] != '\r') pos_++;
        } else {
            break;
        }
    }
}

bool parse_number(Bytes s, bool *is_int, i64 *iv, double *rv) {
    size_t i = 0, n = s.n;
    if (n == 0) return false;
    bool neg = false;
    if (s.p[0] == '+' || s.p[0] == '-') {
        neg = s.p[0] == '-';
        i = 1;
    }
    u64 ip = 0;
    bool overflow = false;
    size_t int_digits = 0;
    double dint = 0;
    while (i < n && s.p[i] >= '0' && s.p[i] <= '9') {
        u64 d = u64(s.p[i] - '0');
        if (!overflow && (ip > (UINT64_MAX - d) / 10)) overflow = true;
        if (!overflow) ip = ip * 10 + d;
        dint = dint * 10 + double(d);
        i++;
        int_digits++;
    }
    if (i == n) {
        if (int_digits == 0) return false;
        if (!overflow && ip <= u64(INT64_MAX)) {
            *is_int = true;
            *iv = neg ? -i64(ip) : i64(ip);
        } else {
            *is_int = false;
            *rv = neg ? -dint : dint;
        }
        return true;
    }
    if (s.p[i] != '.') return false;
    i++;
    size_t frac_digits = 0;
    // Exact decimal: accumulate up to 19 significant digits as integer, then one division.
    u64 mant = overflow ? 0 : ip;
    int scale = 0;
    bool use_mant = !overflow && ip < 1000000000000000000ULL;
    while (i < n && s.p[i] >= '0' && s.p[i] <= '9') {
        u64 d = u64(s.p[i] - '0');
        if (use_mant && mant <= (UINT64_MAX - d) / 10 && scale < 19) {
            mant = mant * 10 + d;
            scale++;
        } else {
            use_mant = false;
        }
        i++;
        frac_digits++;
    }
    if (i != n) return false;
    if (int_digits == 0 && frac_digits == 0) return false;
    double v;
    if (use_mant) {
        static const double p10[] = {1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9,
                                     1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19};
        // mant < 2^53 makes this correctly rounded (one exact int->double, one IEEE division).
        if (mant < (u64(1) << 53)) v = double(mant) / p10[scale];
        else v = std::strtod(std::string(s.sv()).c_str(), nullptr), neg = false;
    } else {
        v = std::strtod(std::string(s.sv()).c_str(), nullptr);
        neg = false;  // strtod already applied the sign
    }
    *is_int = false;
    *rv = neg ? -v : v;
    return true;
}

Token Lexer::number() {
    // Fast path, one pass: [-+]? digits [. digits] up to 18 significant digits, then a non-regular byte.
    // Same exact rule as parse_number (integer mantissa, one division by a power of ten).
    {
        static const double p10[] = {1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9,
                                     1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18};
        const u8 *p = b_.p + pos_, *e = b_.p + b_.n;
        const u8 *q = p;
        bool neg = false;
        if (q < e && (*q == '-' || *q == '+')) { neg = *q == '-'; q++; }
        u64 mant = 0;
        int nd = 0, scale = 0;
        while (q < e && u8(*q - '0') < 10 && nd < 18) { mant = mant * 10 + u64(*q - '0'); q++; nd++; }
        bool dot = false;
        if (q < e && *q == '.') {
            dot = true;
            q++;
            while (q < e && u8(*q - '0') < 10 && nd < 18) { mant = mant * 10 + u64(*q - '0'); q++; nd++; scale++; }
        }
        if (nd > 0 && (q == e || !is_regular(*q))) {
            Token t;
            t.text = b_.sub(pos_, size_t(q - p));
            pos_ += size_t(q - p);
            if (!dot) {
                t.t = Tok::Int;
                t.i = neg ? -i64(mant) : i64(mant);
            } else {
                t.t = Tok::Real;
                double v = double(mant) / p10[scale];  // mant < 10^18 < 2^60: exact only below 2^53
                if (mant >= (u64(1) << 53)) {
                    bool is_int;
                    parse_number(t.text, &is_int, &t.i, &t.r);
                    return t;
                }
                t.r = neg ? -v : v;
            }
            return t;
        }
    }
    size_t start = pos_;
    while (pos_ < b_.n && is_regular(b_.p[pos_])) pos_++;
    Token t;
    t.text = b_.sub(start, pos_ - start);
    bool is_int;
    if (parse_number(t.text, &is_int, &t.i, &t.r)) {
        t.t = is_int ? Tok::Int : Tok::Real;
    } else {
        t.t = Tok::Keyword;  // e.g. "+" alone: not a number, treat as unknown keyword
    }
    return t;
}

Token Lexer::next() {
    skip_ws();
    Token t;
    if (pos_ >= b_.n) return t;
    u8 c = b_.p[pos_];
    switch (c) {
    case '[': pos_++; t.t = Tok::ArrayOpen; return t;
    case ']': pos_++; t.t = Tok::ArrayClose; return t;
    case '{': pos_++; t.t = Tok::BraceOpen; return t;
    case '}': pos_++; t.t = Tok::BraceClose; return t;
    case '/': {
        size_t start = ++pos_;
        while (pos_ < b_.n && is_regular(b_.p[pos_])) pos_++;
        t.t = Tok::Name;
        t.text = b_.sub(start, pos_ - start);
        return t;
    }
    case '<':
        if (pos_ + 1 < b_.n && b_.p[pos_ + 1] == '<') {
            pos_ += 2;
            t.t = Tok::DictOpen;
            return t;
        } else {
            size_t start = ++pos_;
            while (pos_ < b_.n && b_.p[pos_] != '>') pos_++;
            t.t = Tok::HexString;
            t.text = b_.sub(start, pos_ - start);
            if (pos_ < b_.n) pos_++;
            return t;
        }
    case '>':
        if (pos_ + 1 < b_.n && b_.p[pos_ + 1] == '>') {
            pos_ += 2;
            t.t = Tok::DictClose;
            return t;
        }
        pos_++;
        t.t = Tok::Bad;
        return t;
    case '(': {
        size_t start = ++pos_;
        u64 depth = 1;
        while (pos_ < b_.n) {
            u8 d = b_.p[pos_];
            if (d == '\\') {
                pos_ += 2;
                continue;
            }
            if (d == '(') depth++;
            else if (d == ')' && --depth == 0) break;
            pos_++;
        }
        size_t end = pos_ < b_.n ? pos_ : b_.n;
        t.t = Tok::String;
        t.text = b_.sub(start, end - start);
        if (pos_ < b_.n) pos_++;
        return t;
    }
    case ')':
        pos_++;
        t.t = Tok::Bad;
        return t;
    default: break;
    }
    if ((c >= '0' && c <= '9') || c == '+' || c == '-' || c == '.') return number();
    size_t start = pos_;
    while (pos_ < b_.n && is_regular(b_.p[pos_])) pos_++;
    if (pos_ == start) {  // stray delimiter
        pos_++;
        t.t = Tok::Bad;
        return t;
    }
    t.t = Tok::Keyword;
    t.text = b_.sub(start, pos_ - start);
    return t;
}

static int hexval(u8 c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

std::string decode_name(Bytes raw) {
    std::string s;
    s.reserve(raw.n);
    for (size_t i = 0; i < raw.n; i++) {
        if (raw.p[i] == '#' && i + 2 < raw.n) {
            int h = hexval(raw.p[i + 1]);
            int l = hexval(raw.p[i + 2]);
            if (h >= 0 && l >= 0) {
                s.push_back(char(h * 16 + l));
                i += 2;
                continue;
            }
        }
        s.push_back(char(raw.p[i]));
    }
    return s;
}

std::string decode_hex_string(Bytes body) {
    std::string s;
    int hi = -1;
    for (size_t i = 0; i < body.n; i++) {
        int v = hexval(body.p[i]);
        if (v < 0) continue;
        if (hi < 0) hi = v;
        else {
            s.push_back(char(hi * 16 + v));
            hi = -1;
        }
    }
    if (hi >= 0) s.push_back(char(hi * 16));
    return s;
}

std::string decode_literal_string(Bytes b) {
    // Most strings have no escape and no CR: their bytes as they are, in one copy.
    if (b.n == 0) return {};
    if (!std::memchr(b.p, '\\', b.n) && !std::memchr(b.p, '\r', b.n)) return std::string(reinterpret_cast<const char *>(b.p), b.n);
    std::string s;
    s.reserve(b.n);
    for (size_t i = 0; i < b.n; i++) {
        u8 c = b.p[i];
        if (c == '\r') {  // EOL normalisation
            s.push_back('\n');
            if (i + 1 < b.n && b.p[i + 1] == '\n') i++;
            continue;
        }
        if (c != '\\' || i + 1 >= b.n) {
            s.push_back(char(c));
            continue;
        }
        u8 e = b.p[++i];
        switch (e) {
        case 'n': s.push_back('\n'); break;
        case 'r': s.push_back('\r'); break;
        case 't': s.push_back('\t'); break;
        case 'b': s.push_back('\b'); break;
        case 'f': s.push_back('\f'); break;
        case '\r':
            if (i + 1 < b.n && b.p[i + 1] == '\n') i++;
            break;
        case '\n': break;
        default:
            if (e >= '0' && e <= '7') {
                int v = e - '0';
                for (int k = 0; k < 2 && i + 1 < b.n && b.p[i + 1] >= '0' && b.p[i + 1] <= '7'; k++)
                    v = v * 8 + (b.p[++i] - '0');
                s.push_back(char(v & 0xff));
            } else {
                s.push_back(char(e));
            }
        }
    }
    return s;
}

u32 Parser::intern_name(Bytes raw) {
    // Fast path: no '#' escapes, intern the raw bytes without building a std::string.
    if (!std::memchr(raw.p, '#', raw.n)) return st_.intern(raw.sv());
    return st_.intern(decode_name(raw));
}

Result<Obj> Parser::object() {
    Token t = lx_.next();
    return value(t, 0);
}

Result<bool> Parser::header(i64 *num, i64 *gen) {
    Token a = lx_.next(), b = lx_.next(), c = lx_.next();
    if (a.t != Tok::Int || b.t != Tok::Int || c.t != Tok::Keyword || c.text.sv() != "obj")
        return fail(Err::Syntax, "expected 'N G obj'");
    *num = a.i;
    *gen = b.i;
    return true;
}

Result<Obj> Parser::value(const Token &t, u32 depth) {
    if (depth > max_depth_) return fail(Err::Budget, "object nesting too deep");
    switch (t.t) {
    case Tok::Int: {
        // Lookahead for "N G R".
        size_t save = lx_.pos();
        Token g = lx_.next();
        if (g.t == Tok::Int && t.i >= 0 && g.i >= 0 && g.i <= 65535) {
            Token r = lx_.next();
            if (r.t == Tok::Keyword && r.text.n == 1 && r.text.p[0] == 'R') return Obj::ref(t.i, u32(g.i));
        }
        lx_.seek(save);
        return Obj::integer(t.i);
    }
    case Tok::Real: return Obj::real(t.r);
    case Tok::Name: return Obj::name(intern_name(t.text));
    case Tok::String: return st_.add_string(decode_literal_string(t.text));
    case Tok::HexString: return st_.add_string(decode_hex_string(t.text));
    case Tok::Keyword: {
        auto k = t.text.sv();
        if (k == "true") return Obj::boolean(true);
        if (k == "false") return Obj::boolean(false);
        if (k == "null") return Obj::null();
        return fail(Err::Syntax, "unexpected keyword in object");
    }
    case Tok::ArrayOpen: {
        auto &stack = st_.scratch_items;
        size_t base = stack.size();
        for (;;) {
            Token n = lx_.next();
            if (n.t == Tok::ArrayClose) break;
            if (n.t == Tok::End) { stack.resize(base); return fail(Err::Syntax, "unterminated array"); }
            auto v = value(n, depth + 1);
            if (!v) { stack.resize(base); return v; }
            stack.push_back(*v);
        }
        Obj a = st_.add_array(std::span<const Obj>(stack.data() + base, stack.size() - base));
        stack.resize(base);
        return a;
    }
    case Tok::DictOpen: {
        auto &stack = st_.scratch_entries;
        size_t base = stack.size();
        for (;;) {
            Token k = lx_.next();
            if (k.t == Tok::DictClose) break;
            if (k.t == Tok::End) { stack.resize(base); return fail(Err::Syntax, "unterminated dictionary"); }
            if (k.t != Tok::Name) { stack.resize(base); return fail(Err::Syntax, "dictionary key is not a name"); }
            u32 key = intern_name(k.text);
            Token v = lx_.next();
            if (v.t == Tok::DictClose) {  // odd count: tolerate, value null
                stack.push_back({key, Obj::null()});
                break;
            }
            auto val = value(v, depth + 1);
            if (!val) { stack.resize(base); return val; }
            stack.push_back({key, *val});
        }
        Obj d = st_.add_dict(stack.data() + base, stack.size() - base);
        stack.resize(base);
        return d;
    }
    default: return fail(Err::Syntax, "unexpected token");
    }
}

}  // namespace parrocha
