#include "type1.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

namespace parrocha {
namespace {

const char *kAscii[95] = {
    "space", "exclam", "quotedbl", "numbersign", "dollar", "percent", "ampersand", "quoteright", "parenleft",
    "parenright", "asterisk", "plus", "comma", "hyphen", "period", "slash", "zero", "one", "two", "three", "four",
    "five", "six", "seven", "eight", "nine", "colon", "semicolon", "less", "equal", "greater", "question", "at", "A",
    "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X",
    "Y", "Z", "bracketleft", "backslash", "bracketright", "asciicircum", "underscore", "quoteleft", "a", "b", "c", "d",
    "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z",
    "braceleft", "bar", "braceright", "asciitilde"};

const char *kLatin1[96] = {
    "space", "exclamdown", "cent", "sterling", "currency", "yen", "brokenbar", "section", "dieresis", "copyright",
    "ordfeminine", "guillemotleft", "logicalnot", "hyphen", "registered", "macron", "degree", "plusminus",
    "twosuperior", "threesuperior", "acute", "mu", "paragraph", "periodcentered", "cedilla", "onesuperior",
    "ordmasculine", "guillemotright", "onequarter", "onehalf", "threequarters", "questiondown", "Agrave", "Aacute",
    "Acircumflex", "Atilde", "Adieresis", "Aring", "AE", "Ccedilla", "Egrave", "Eacute", "Ecircumflex", "Edieresis",
    "Igrave", "Iacute", "Icircumflex", "Idieresis", "Eth", "Ntilde", "Ograve", "Oacute", "Ocircumflex", "Otilde",
    "Odieresis", "multiply", "Oslash", "Ugrave", "Uacute", "Ucircumflex", "Udieresis", "Yacute", "Thorn",
    "germandbls", "agrave", "aacute", "acircumflex", "atilde", "adieresis", "aring", "ae", "ccedilla", "egrave",
    "eacute", "ecircumflex", "edieresis", "igrave", "iacute", "icircumflex", "idieresis", "eth", "ntilde", "ograve",
    "oacute", "ocircumflex", "otilde", "odieresis", "divide", "oslash", "ugrave", "uacute", "ucircumflex",
    "udieresis", "yacute", "thorn", "ydieresis"};

struct HighName {
    int code;
    const char *name;
};
const HighName kWinHigh[] = {{128, "Euro"},         {130, "quotesinglbase"}, {131, "florin"},     {132, "quotedblbase"},
                             {133, "ellipsis"},     {134, "dagger"},         {135, "daggerdbl"},  {136, "circumflex"},
                             {137, "perthousand"},  {138, "Scaron"},         {139, "guilsinglleft"}, {140, "OE"},
                             {142, "Zcaron"},       {145, "quoteleft"},      {146, "quoteright"}, {147, "quotedblleft"},
                             {148, "quotedblright"}, {149, "bullet"},        {150, "endash"},     {151, "emdash"},
                             {152, "tilde"},        {153, "trademark"},      {154, "scaron"},     {155, "guilsinglright"},
                             {156, "oe"},           {158, "zcaron"},         {159, "Ydieresis"}};
const HighName kStdHigh[] = {
    {161, "exclamdown"},    {162, "cent"},          {163, "sterling"},      {164, "fraction"},      {165, "yen"},
    {166, "florin"},        {167, "section"},       {168, "currency"},      {169, "quotesingle"},   {170, "quotedblleft"},
    {171, "guillemotleft"}, {172, "guilsinglleft"}, {173, "guilsinglright"}, {174, "fi"},          {175, "fl"},
    {177, "endash"},        {178, "dagger"},        {179, "daggerdbl"},     {180, "periodcentered"}, {182, "paragraph"},
    {183, "bullet"},        {184, "quotesinglbase"}, {185, "quotedblbase"}, {186, "quotedblright"}, {187, "guillemotright"},
    {188, "ellipsis"},      {189, "perthousand"},   {191, "questiondown"},  {193, "grave"},         {194, "acute"},
    {195, "circumflex"},    {196, "tilde"},         {197, "macron"},        {198, "breve"},         {199, "dotaccent"},
    {200, "dieresis"},      {202, "ring"},          {203, "cedilla"},       {205, "hungarumlaut"},  {206, "ogonek"},
    {207, "caron"},         {208, "emdash"},        {225, "AE"},            {227, "ordfeminine"},   {232, "Lslash"},
    {233, "Oslash"},        {234, "OE"},            {235, "ordmasculine"},  {241, "ae"},            {245, "dotlessi"},
    {248, "lslash"},        {249, "oslash"},        {250, "oe"},            {251, "germandbls"}};

std::vector<u8> eexec(const u8 *p, size_t n, u16 r) {
    std::vector<u8> out(n);
    for (size_t i = 0; i < n; i++) {
        u8 c = p[i];
        out[i] = u8(c ^ (r >> 8));
        r = u16((c + r) * 52845u + 22719u);
    }
    return out;
}

bool is_hex(u8 c) { return std::isxdigit(c) != 0; }

}  // namespace

// PDF's MacRomanEncoding (ISO 32000-1 Annex D): Mac OS Roman with 0xCA as space, 0xDB as currency, 0xF0 unset.
static const char *const kMacRoman[256] = {
    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, "space",
    "exclam", "quotedbl", "numbersign", "dollar", "percent", "ampersand", "quotesingle", "parenleft",
    "parenright", "asterisk", "plus", "comma", "hyphen", "period", "slash", "zero", "one", "two", "three",
    "four", "five", "six", "seven", "eight", "nine", "colon", "semicolon", "less", "equal", "greater",
    "question", "at", "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q",
    "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "bracketleft", "backslash", "bracketright", "asciicircum",
    "underscore", "grave", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p",
    "q", "r", "s", "t", "u", "v", "w", "x", "y", "z", "braceleft", "bar", "braceright", "asciitilde", nullptr,
    "Adieresis", "Aring", "Ccedilla", "Eacute", "Ntilde", "Odieresis", "Udieresis", "aacute", "agrave",
    "acircumflex", "adieresis", "atilde", "aring", "ccedilla", "eacute", "egrave", "ecircumflex", "edieresis",
    "iacute", "igrave", "icircumflex", "idieresis", "ntilde", "oacute", "ograve", "ocircumflex", "odieresis",
    "otilde", "uacute", "ugrave", "ucircumflex", "udieresis", "dagger", "degree", "cent", "sterling",
    "section", "bullet", "paragraph", "germandbls", "registered", "copyright", "trademark", "acute",
    "dieresis", "notequal", "AE", "Oslash", "infinity", "plusminus", "lessequal", "greaterequal", "yen", "mu",
    "partialdiff", "summation", "product", "pi", "integral", "ordfeminine", "ordmasculine", "uni03A9", "ae",
    "oslash", "questiondown", "exclamdown", "logicalnot", "radical", "florin", "approxequal", "Delta",
    "guillemotleft", "guillemotright", "ellipsis", "space", "Agrave", "Atilde", "Otilde", "OE", "oe",
    "endash", "emdash", "quotedblleft", "quotedblright", "quoteleft", "quoteright", "divide", "lozenge",
    "ydieresis", "Ydieresis", "fraction", "currency", "guilsinglleft", "guilsinglright", "fi", "fl",
    "daggerdbl", "periodcentered", "quotesinglbase", "quotedblbase", "perthousand", "Acircumflex",
    "Ecircumflex", "Aacute", "Edieresis", "Egrave", "Iacute", "Icircumflex", "Idieresis", "Igrave", "Oacute",
    "Ocircumflex", nullptr, "Ograve", "Uacute", "Ucircumflex", "Ugrave", "dotlessi", "circumflex", "tilde",
    "macron", "breve", "dotaccent", "ring", "cedilla", "hungarumlaut", "ogonek", "caron",
};
const char *mac_roman_name(int code) { return code >= 0 && code < 256 ? kMacRoman[code] : nullptr; }

const char *win_ansi_name(int code) {
    if (code == 39) return "quotesingle";
    if (code == 96) return "grave";
    if (code >= 32 && code <= 126) return kAscii[code - 32];
    if (code >= 160 && code <= 255) return kLatin1[code - 160];
    for (const auto &h : kWinHigh) if (h.code == code) return h.name;
    return nullptr;
}

const char *standard_name(int code) {
    if (code >= 32 && code <= 126) return kAscii[code - 32];
    for (const auto &h : kStdHigh) if (h.code == code) return h.name;
    return nullptr;
}

std::vector<std::string> Type1Font::glyph_names() const {
    std::vector<std::string> v;
    v.reserve(charstrings_.size());
    for (const auto &kv : charstrings_) v.push_back(kv.first);
    return v;
}

std::string standard14_file(std::string_view b) {
    auto plus = b.find('+');  // subset prefix
    if (plus != std::string_view::npos && plus == 6) b = b.substr(7);
    auto has = [&](const char *s) { return b.find(s) != std::string_view::npos; };
    bool bold = has("Bold"), ital = has("Italic") || has("Oblique");
    if (has("Helvetica") || has("Arial")) {
        if (bold && ital) return "NimbusSans-BoldItalic";
        if (bold) return "NimbusSans-Bold";
        if (ital) return "NimbusSans-Italic";
        return "NimbusSans-Regular";
    }
    if (has("Times")) {
        if (bold && ital) return "NimbusRoman-BoldItalic";
        if (bold) return "NimbusRoman-Bold";
        if (ital) return "NimbusRoman-Italic";
        return "NimbusRoman-Regular";
    }
    if (has("Courier")) {
        if (bold && ital) return "NimbusMonoPS-BoldItalic";
        if (bold) return "NimbusMonoPS-Bold";
        if (ital) return "NimbusMonoPS-Italic";
        return "NimbusMonoPS-Regular";
    }
    if (has("Symbol")) return "StandardSymbolsPS";
    if (has("Dingbats")) return "D050000L";
    return "";
}

std::unordered_map<std::string, double> load_afm(const std::string &path) {
    std::unordered_map<std::string, double> w;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("C ", 0) != 0) continue;
        auto wx = line.find("WX "), nn = line.find(" N ");
        if (wx == std::string::npos || nn == std::string::npos) continue;
        double v = atof(line.c_str() + wx + 3);
        size_t s = nn + 3, e = line.find(' ', s);
        w[line.substr(s, e == std::string::npos ? std::string::npos : e - s)] = v;
    }
    return w;
}

Result<std::unique_ptr<Type1Font>> Type1Font::load(Bytes file) {
    std::string clear;
    std::vector<u8> enc;
    if (file.n > 6 && file.p[0] == 0x80) {  // PFB segments
        size_t i = 0;
        while (i + 6 <= file.n && file.p[i] == 0x80) {
            int type = file.p[i + 1];
            if (type == 3) break;
            u32 len = u32(file.p[i + 2]) | u32(file.p[i + 3]) << 8 | u32(file.p[i + 4]) << 16 | u32(file.p[i + 5]) << 24;
            i += 6;
            if (len > file.n - i) len = u32(file.n - i);
            if (type == 1) {
                if (enc.empty()) clear.append(reinterpret_cast<const char *>(file.p + i), len);
            } else if (type == 2) {
                enc.insert(enc.end(), file.p + i, file.p + i + len);
            }
            i += len;
        }
    } else {
        std::string_view all(reinterpret_cast<const char *>(file.p), file.n);
        size_t e = all.find("eexec");
        if (e == std::string_view::npos) return fail(Err::Syntax, "type1: no eexec");
        clear = std::string(all.substr(0, e));
        size_t p = e + 5;
        while (p < file.n && is_white(file.p[p])) p++;
        bool hex = p + 4 <= file.n && is_hex(file.p[p]) && is_hex(file.p[p + 1]) && is_hex(file.p[p + 2]) && is_hex(file.p[p + 3]);
        if (hex) {
            int hi = -1;
            for (size_t k = p; k < file.n; k++) {
                u8 c = file.p[k];
                if (is_white(c)) continue;
                if (!is_hex(c)) break;
                int v = std::isdigit(c) ? c - '0' : (std::tolower(c) - 'a' + 10);
                if (hi < 0) hi = v;
                else { enc.push_back(u8(hi << 4 | v)); hi = -1; }
            }
        } else {
            enc.assign(file.p + p, file.p + file.n);
        }
    }
    if (enc.size() < 4) return fail(Err::Syntax, "type1: empty private part");
    auto f = std::make_unique<Type1Font>();
    // Cleartext: FontMatrix, Encoding.
    if (auto fm = clear.find("/FontMatrix"); fm != std::string::npos) {
        auto lb = clear.find('[', fm);
        if (lb != std::string::npos) {
            std::istringstream is(clear.substr(lb + 1, 200));
            for (double &m : f->matrix) is >> m;
        }
    }
    if (auto en = clear.find("/Encoding"); en != std::string::npos && clear.compare(en + 10, 16, "StandardEncoding") != 0) {
        f->standard_encoding_ = false;
        size_t p = en;
        for (;;) {
            p = clear.find("dup ", p);
            if (p == std::string::npos) break;
            p += 4;
            char *endp = nullptr;
            long code = strtol(clear.c_str() + p, &endp, 10);
            size_t q = size_t(endp - clear.c_str());
            while (q < clear.size() && clear[q] == ' ') q++;
            if (q < clear.size() && clear[q] == '/' && code >= 0 && code < 256) {
                size_t s = q + 1, e = s;
                while (e < clear.size() && !is_white(u8(clear[e])) && !is_delim(u8(clear[e]))) e++;
                f->encoding_[code] = clear.substr(s, e - s);
            }
            if (clear.compare(q, 3, "def") == 0) break;
        }
    }
    std::vector<u8> priv = eexec(enc.data(), enc.size(), 55665);
    std::string_view pv(reinterpret_cast<const char *>(priv.data()) + 4, priv.size() - 4);
    if (auto li = pv.find("/lenIV"); li != std::string_view::npos) f->len_iv_ = atoi(std::string(pv.substr(li + 6, 8)).c_str());
    // Reads "<len> RD <binary>" at p (after the length token); returns the binary and moves p past it.
    auto read_bin = [&](size_t &p, long len, std::vector<u8> &out) -> bool {
        while (p < pv.size() && pv[p] == ' ') p++;
        size_t tok = p;
        while (p < pv.size() && pv[p] != ' ') p++;
        if (p - tok > 3) return false;  // RD or -|
        p++;                            // exactly one space
        if (len < 0 || p + size_t(len) > pv.size()) return false;
        std::vector<u8> cs = eexec(reinterpret_cast<const u8 *>(pv.data() + p), size_t(len), 4330);
        if (f->len_iv_ >= 0 && cs.size() >= size_t(f->len_iv_)) out.assign(cs.begin() + f->len_iv_, cs.end());
        else out = cs;
        p += size_t(len);
        return true;
    };
    if (auto sb = pv.find("/Subrs"); sb != std::string_view::npos) {
        size_t p = sb + 6;
        long count = atol(std::string(pv.substr(p, 12)).c_str());
        if (count > 0 && count < 65536) f->subrs_.resize(size_t(count));
        // The first array's entries: a font may define /Subrs again (one per printer resolution, chosen by
        // PostScript code), and readers take the first (PARROCHA_NOFIRSTSUBRS=1: the last one read wins).
        static const bool last_wins = getenv("PARROCHA_NOFIRSTSUBRS") != nullptr;
        long nread = 0;
        for (;;) {
            if (!last_wins && count > 0 && nread >= count) break;
            size_t d = pv.find("dup ", p);
            size_t cs = pv.find("/CharStrings", p);
            if (d == std::string_view::npos || (cs != std::string_view::npos && cs < d)) break;
            p = d + 4;
            char *endp = nullptr;
            std::string tmp(pv.substr(p, 32));
            long idx = strtol(tmp.c_str(), &endp, 10);
            p += size_t(endp - tmp.c_str());
            tmp = std::string(pv.substr(p, 32));
            long len = strtol(tmp.c_str(), &endp, 10);
            p += size_t(endp - tmp.c_str());
            std::vector<u8> bin;
            if (!read_bin(p, len, bin)) break;
            if (idx >= 0 && size_t(idx) < f->subrs_.size()) f->subrs_[size_t(idx)] = std::move(bin);
            nread++;
        }
    }
    size_t cs = pv.find("/CharStrings");
    if (cs == std::string_view::npos) return fail(Err::Syntax, "type1: no CharStrings");
    size_t p = pv.find("begin", cs);
    if (p == std::string_view::npos) return fail(Err::Syntax, "type1: bad CharStrings");
    p += 5;
    for (;;) {
        size_t sl = pv.find('/', p);
        if (sl == std::string_view::npos) break;
        size_t e = sl + 1;
        while (e < pv.size() && !is_white(u8(pv[e])) && !is_delim(u8(pv[e]))) e++;
        std::string name(pv.substr(sl + 1, e - sl - 1));
        p = e;
        char *endp = nullptr;
        std::string tmp(pv.substr(p, 32));
        long len = strtol(tmp.c_str(), &endp, 10);
        if (endp == tmp.c_str()) break;  // end of CharStrings
        p += size_t(endp - tmp.c_str());
        std::vector<u8> bin;
        if (!read_bin(p, len, bin)) break;
        if (!f->charstrings_.count(name)) f->order_.push_back(name);
        f->charstrings_[name] = std::move(bin);
    }
    if (f->charstrings_.empty()) return fail(Err::Syntax, "type1: no glyphs");
    return f;
}

std::string Type1Font::builtin_name(int code) const {
    if (code < 0 || code > 255) return "";
    if (!standard_encoding_ && !encoding_[code].empty()) return encoding_[code];
    const char *n = standard_name(code);
    return n ? n : "";
}

struct T1State {
    double x = 0, y = 0;
    double st[48];
    int sp = 0;
    std::vector<double> ps;  // PostScript stack for othersubr results
    bool flex = false;
    std::vector<double> flexpts;
    bool open = false;
    bool done = false;
};

bool Type1Font::run(const std::vector<u8> &cs, GlyphPath &out, int depth, T1State &s) {
    if (depth > 10) return false;
    auto push = [&](double v) { if (s.sp < 48) s.st[s.sp++] = v; };
    auto move = [&](double x, double y) {
        if (s.open) out.verbs.push_back(3);
        out.verbs.push_back(0);
        out.pts.push_back(float(x));
        out.pts.push_back(float(y));
        s.open = true;
    };
    auto line = [&](double x, double y) {
        out.verbs.push_back(1);
        out.pts.push_back(float(x));
        out.pts.push_back(float(y));
    };
    auto curve = [&](double x1, double y1, double x2, double y2, double x3, double y3) {
        out.verbs.push_back(2);
        for (double v : {x1, y1, x2, y2, x3, y3}) out.pts.push_back(float(v));
    };
    for (size_t i = 0; i < cs.size() && !s.done;) {
        int v = cs[i++];
        if (v >= 32) {
            if (v <= 246) push(v - 139);
            else if (v <= 250) { if (i >= cs.size()) return false; push((v - 247) * 256 + cs[i++] + 108); }
            else if (v <= 254) { if (i >= cs.size()) return false; push(-(v - 251) * 256 - cs[i++] - 108); }
            else {
                if (i + 4 > cs.size()) return false;
                i32 n = i32(u32(cs[i]) << 24 | u32(cs[i + 1]) << 16 | u32(cs[i + 2]) << 8 | u32(cs[i + 3]));
                i += 4;
                push(n);
            }
            continue;
        }
        double *a = s.st;
        switch (v) {
        case 1: case 3: s.sp = 0; break;  // hints
        case 4:  // vmoveto
            if (s.sp >= 1) s.y += a[s.sp - 1];
            if (s.flex) { s.flexpts.push_back(s.x); s.flexpts.push_back(s.y); } else move(s.x, s.y);
            s.sp = 0;
            break;
        case 5: if (s.sp >= 2) { s.x += a[0]; s.y += a[1]; line(s.x, s.y); } s.sp = 0; break;
        case 6: if (s.sp >= 1) { s.x += a[0]; line(s.x, s.y); } s.sp = 0; break;
        case 7: if (s.sp >= 1) { s.y += a[0]; line(s.x, s.y); } s.sp = 0; break;
        case 8:
            if (s.sp >= 6) {
                double x1 = s.x + a[0], y1 = s.y + a[1], x2 = x1 + a[2], y2 = y1 + a[3];
                s.x = x2 + a[4]; s.y = y2 + a[5];
                curve(x1, y1, x2, y2, s.x, s.y);
            }
            s.sp = 0;
            break;
        case 9: if (s.open) { out.verbs.push_back(3); s.open = false; } s.sp = 0; break;
        case 10: {  // callsubr
            if (s.sp < 1) return false;
            int n = int(a[--s.sp]);
            if (n < 0 || size_t(n) >= subrs_.size()) return false;
            if (!run(subrs_[size_t(n)], out, depth + 1, s)) return false;
            break;
        }
        case 11: return true;  // return
        case 13:  // hsbw
            if (s.sp >= 2) { s.x = a[0]; s.y = 0; out.width = a[1]; }
            s.sp = 0;
            break;
        case 14: if (s.open) { out.verbs.push_back(3); s.open = false; } s.done = true; return true;
        case 21:
            if (s.sp >= 2) { s.x += a[s.sp - 2]; s.y += a[s.sp - 1]; }
            if (s.flex) { s.flexpts.push_back(s.x); s.flexpts.push_back(s.y); } else move(s.x, s.y);
            s.sp = 0;
            break;
        case 22:
            if (s.sp >= 1) s.x += a[s.sp - 1];
            if (s.flex) { s.flexpts.push_back(s.x); s.flexpts.push_back(s.y); } else move(s.x, s.y);
            s.sp = 0;
            break;
        case 30:  // vhcurveto
            if (s.sp >= 4) {
                double x1 = s.x, y1 = s.y + a[0], x2 = x1 + a[1], y2 = y1 + a[2];
                s.x = x2 + a[3]; s.y = y2;
                curve(x1, y1, x2, y2, s.x, s.y);
            }
            s.sp = 0;
            break;
        case 31:  // hvcurveto
            if (s.sp >= 4) {
                double x1 = s.x + a[0], y1 = s.y, x2 = x1 + a[1], y2 = y1 + a[2];
                s.x = x2; s.y = y2 + a[3];
                curve(x1, y1, x2, y2, s.x, s.y);
            }
            s.sp = 0;
            break;
        case 12: {
            if (i >= cs.size()) return false;
            int e = cs[i++];
            switch (e) {
            case 0: case 1: case 2: s.sp = 0; break;  // dotsection, vstem3, hstem3
            case 6: {  // seac: asb adx ady bchar achar; the base, then the accent moved by (adx - asb, ady)
                if (s.sp >= 5 && depth == 0) {
                    const double asb = a[0], adx = a[1], ady = a[2];
                    const char *bn = standard_name(int(a[3])), *an = standard_name(int(a[4]));
                    auto bi = bn ? charstrings_.find(bn) : charstrings_.end();
                    auto ai = an ? charstrings_.find(an) : charstrings_.end();
                    if (s.open) { out.verbs.push_back(3); s.open = false; }
                    if (bi != charstrings_.end() && ai != charstrings_.end()) {
                        const double w = out.width;
                        GlyphPath base, acc;
                        T1State sb, sa;
                        if (run(bi->second, base, 1, sb)) out.append(base, 0, 0);
                        if (run(ai->second, acc, 1, sa)) out.append(acc, adx - asb, ady);
                        out.width = w;
                    }
                    s.done = true;
                    return true;
                }
                s.sp = 0;
                break;
            }
            case 7:  // sbw
                if (s.sp >= 4) { s.x = a[0]; s.y = a[1]; out.width = a[2]; }
                s.sp = 0;
                break;
            case 12: if (s.sp >= 2) { a[s.sp - 2] = a[s.sp - 2] / a[s.sp - 1]; s.sp--; } break;
            case 16: {  // callothersubr
                if (s.sp < 2) return false;
                int other = int(a[--s.sp]);
                int n = int(a[--s.sp]);
                if (n < 0 || n > s.sp) return false;
                double args[48];
                for (int k = 0; k < n; k++) args[k] = a[s.sp - n + k];
                s.sp -= n;
                if (other == 1) {
                    s.flex = true;
                    s.flexpts.clear();
                } else if (other == 0 && n >= 3) {
                    s.flex = false;
                    auto &f = s.flexpts;
                    if (f.size() >= 14) {
                        curve(f[2], f[3], f[4], f[5], f[6], f[7]);
                        curve(f[8], f[9], f[10], f[11], f[12], f[13]);
                    }
                    s.ps.push_back(args[2]);
                    s.ps.push_back(args[1]);
                } else if (other == 2) {
                    // flex point recorded by the preceding rmoveto
                } else {
                    for (int k = n - 1; k >= 0; k--) s.ps.push_back(args[k]);
                }
                break;
            }
            case 17:  // pop
                if (!s.ps.empty()) { push(s.ps.back()); s.ps.pop_back(); }
                break;
            case 33:  // setcurrentpoint
                if (s.sp >= 2) { s.x = a[0]; s.y = a[1]; }
                s.sp = 0;
                break;
            default: s.sp = 0; break;
            }
            break;
        }
        default: s.sp = 0; break;
        }
    }
    return true;
}

const GlyphPath *Type1Font::glyph(const std::string &name) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = cache_.find(name);
    if (it != cache_.end()) return it->second.get();
    auto cs = charstrings_.find(name);
    std::unique_ptr<GlyphPath> gp;
    if (cs != charstrings_.end()) {
        gp = std::make_unique<GlyphPath>();
        T1State st;
        if (!run(cs->second, *gp, 0, st)) gp->verbs.clear(), gp->pts.clear();
    }
    const GlyphPath *r = gp.get();
    cache_[name] = std::move(gp);
    return r;
}

}  // namespace parrocha
