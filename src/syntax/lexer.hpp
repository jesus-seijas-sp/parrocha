// Zero-copy PDF lexer and object parser over a byte span.
#pragma once
#include "object.hpp"

namespace parrocha {

enum class Tok : u8 {
    End, Int, Real, Name, String, HexString, ArrayOpen, ArrayClose, DictOpen, DictClose,
    BraceOpen, BraceClose, Keyword, Bad,
    // Only from TokenPipe: a keyword with the run of numbers just before it (i = count | first << 8, into the
    // pipe's number array; text = the keyword). Same as those Int/Real tokens followed by the keyword.
    OpNums,
    // Only from TokenPipe with fuse_paths: a run of path construction operators (see tokpipe.hpp).
    PathOps,
    // Only from TokenPipe with fuse_paths: the header of a text block (see tokpipe.hpp). Its tokens follow it.
    TextBlock
};

struct Token {
    Tok t = Tok::End;
    i64 i = 0;
    double r = 0;
    Bytes text;  // raw bytes: name without '/', keyword, string body (escapes not yet decoded)
};

class Lexer {
public:
    Lexer(Bytes b, size_t pos = 0) : b_(b), pos_(pos) {}
    Token next();
    size_t pos() const { return pos_; }
    void seek(size_t p) { pos_ = p < b_.n ? p : b_.n; }
    // Shrinks (or grows) the end of the input: for content that arrives while it is being lexed.
    void set_end(size_t n) { b_.n = n; if (pos_ > n) pos_ = n; }
    Bytes bytes() const { return b_; }
    void skip_ws();
    // The common number form at the current position, [-+]? digits [. digits] with up to 18 digits and then a
    // byte that is not regular: true with its value (an integer when there is no dot) and the position moved
    // past it; false (nothing moved) for anything else, which next() then lexes. Exactly next()'s value.
    bool number_fast(double *v, i64 *iv, bool *is_int) {
        static constexpr double p10[] = {1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9,
                                         1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18};
        const u8 *p = b_.p + pos_, *e = b_.p + b_.n, *q = p;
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
        if (nd == 0 || (q < e && is_regular(*q))) return false;
        if (!dot) {
            *is_int = true;
            *iv = neg ? -i64(mant) : i64(mant);
        } else {
            if (mant >= (u64(1) << 53)) return false;  // not exact as one division: next() takes the long way
            *is_int = false;
            const double x = double(mant) / p10[scale];
            *v = neg ? -x : x;
        }
        pos_ += size_t(q - p);
        return true;
    }

private:
    Token number();
    Bytes b_;
    size_t pos_;
};

// Parse PDF number text exactly per ISO 32000 7.3.3: [+-]? (digits [. digits*] | . digits).
// Returns false if `s` is not a number. Integers that do not fit in i64 become reals.
bool parse_number(Bytes s, bool *is_int, i64 *iv, double *rv);

std::string decode_literal_string(Bytes body);
std::string decode_hex_string(Bytes body);
std::string decode_name(Bytes raw);  // #xx escapes

// Parses one object; `R` references and nested arrays/dicts are handled. Streams are NOT recognised here
// (the xref layer does that, since it needs /Length resolution). Depth is bounded.
class Parser {
public:
    Parser(Store &st, Lexer &lx, u32 max_depth = 256) : st_(st), lx_(lx), max_depth_(max_depth) {}
    Result<Obj> object();
    // Parses `N G obj`; returns N and G. On mismatch returns an error.
    Result<bool> header(i64 *num, i64 *gen);

private:
    Result<Obj> value(const Token &first, u32 depth);
    u32 intern_name(Bytes raw);
    Store &st_;
    Lexer &lx_;
    u32 max_depth_;
};

}  // namespace parrocha
