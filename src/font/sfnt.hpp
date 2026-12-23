// Embedded TrueType (FontFile2, sfnt glyf outlines) and CFF (FontFile3 /Type1C, /CIDFontType0C, or an OpenType
// 'CFF ' table) fonts → GlyphPath outlines in glyph space (matrix maps them to text space, like Type1Font).
#pragma once
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "type1.hpp"

namespace parrocha {

class TrueTypeFont {
public:
    static Result<std::unique_ptr<TrueTypeFont>> load(Bytes file);
    const GlyphPath *glyph(u32 gid);  // nullptr when missing or empty. Cached.
    // cmap lookup in subtable (platform, encoding); 0 when absent.
    u32 cmap(u16 platform, u16 encoding, u32 code) const;
    bool has_cmap(u16 platform, u16 encoding) const;
    double advance(u32 gid) const;  // in glyph units
    u32 num_glyphs() const { return num_glyphs_; }
    double matrix[6] = {0.001, 0, 0, 0.001, 0, 0};  // 1 / unitsPerEm

private:
    std::vector<u8> data_;
    u32 glyf_ = 0, glyf_n_ = 0, loca_ = 0, loca_n_ = 0, hmtx_ = 0, hmtx_n_ = 0;
    u32 num_glyphs_ = 0, num_hmetrics_ = 0;
    int loca_long_ = 0;
    struct Sub { u16 platform, encoding; u32 off; };
    std::vector<Sub> subs_;
    std::unordered_map<u32, std::unique_ptr<GlyphPath>> cache_;
    bool glyph_range(u32 gid, u32 *off, u32 *len) const;
    bool outline(u32 gid, GlyphPath &out, int depth, const double m[6]);
};

class CffFont {
public:
    static Result<std::unique_ptr<CffFont>> load(Bytes file);  // bare CFF or OpenType with a 'CFF ' table
    const GlyphPath *glyph(u32 gid);
    const GlyphPath *glyph_named(const std::string &name);
    u32 gid_of_cid(u32 cid) const;   // CID-keyed: charset maps CID → GID; otherwise identity
    std::string builtin_name(int code) const;  // from the font's encoding
    bool cid_keyed() const { return cid_; }
    double matrix[6] = {0.001, 0, 0, 0.001, 0, 0};

private:
    std::vector<u8> data_;
    struct Index { std::vector<u32> off; u32 base = 0; size_t count() const { return off.empty() ? 0 : off.size() - 1; } };
    Index charstrings_, gsubrs_;
    struct Priv { Index subrs; double default_w = 0, nominal_w = 0; };
    std::vector<Priv> privs_;      // one, or one per FD
    std::vector<u8> fd_select_;    // gid → FD (CID-keyed)
    std::vector<u16> charset_;     // gid → SID (or CID)
    std::unordered_map<std::string, u32> by_name_;
    std::string strings_custom_;   // unused placeholder for layout
    std::vector<std::string> custom_;
    std::string enc_[256];
    bool cid_ = false;
    std::unordered_map<u32, std::unique_ptr<GlyphPath>> cache_;
    std::string sid_name(u32 sid) const;
    bool run(u32 gid, GlyphPath &out, int seac_depth = 0);
};

}  // namespace parrocha
