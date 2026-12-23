// Type 1 fonts (PFA/PFB): eexec decryption, charstring interpreter → glyph outlines in font units (1/1000 em).
// Used for embedded /FontFile and for the standard 14 fonts, substituted by the URW base-35 clones when present.
#pragma once
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

#include "../base/base.hpp"

namespace parrocha {

struct GlyphPath {
    // Verbs: 0 move (1 pt), 1 line (1 pt), 2 cubic (3 pts), 3 close.
    std::vector<u8> verbs;
    std::vector<float> pts;  // x, y pairs in glyph space
    double width = 0;        // advance from hsbw/sbw
    // Appends another outline moved by (dx, dy): the components of a seac composite.
    void append(const GlyphPath &o, double dx, double dy) {
        verbs.insert(verbs.end(), o.verbs.begin(), o.verbs.end());
        for (size_t i = 0; i + 1 < o.pts.size(); i += 2) {
            pts.push_back(float(o.pts[i] + dx));
            pts.push_back(float(o.pts[i + 1] + dy));
        }
    }
};

class Type1Font {
public:
    static Result<std::unique_ptr<Type1Font>> load(Bytes file);
    // Outline of a glyph by name; nullptr when missing. Cached; thread-safe, pointers stay valid.
    const GlyphPath *glyph(const std::string &name);
    std::string builtin_name(int code) const;  // from the font's /Encoding (StandardEncoding when "standard")
    std::vector<std::string> glyph_names() const;  // every glyph the font defines
    // The name of the n-th glyph in CharStrings order (glyph index, as for a CID font's CID); empty past the end.
    std::string name_at(u32 n) const { return n < order_.size() ? order_[n] : std::string(); }
    double matrix[6] = {0.001, 0, 0, 0.001, 0, 0};

private:
    std::vector<std::vector<u8>> subrs_;
    std::unordered_map<std::string, std::vector<u8>> charstrings_;
    std::vector<std::string> order_;  // CharStrings names as they appear
    std::unordered_map<std::string, std::unique_ptr<GlyphPath>> cache_;
    std::mutex mu_;  // glyph() may be called from several threads (a font can be shared by every page)
    std::string encoding_[256];
    bool standard_encoding_ = true;
    int len_iv_ = 4;
    bool run(const std::vector<u8> &cs, GlyphPath &out, int depth, struct T1State &st);
};

// Standard 14 → URW base-35 file stem (e.g. Helvetica-Bold → NimbusSans-Bold); empty when unknown.
std::string standard14_file(std::string_view base_font);
// Glyph names of the simple-font base encodings.
const char *win_ansi_name(int code);
const char *mac_roman_name(int code);
const char *standard_name(int code);
// AFM metrics: glyph name → width (1/1000 em).
std::unordered_map<std::string, double> load_afm(const std::string &path);

}  // namespace parrocha
