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
    // cmap_only: also an sfnt without glyf/loca (an OpenType CFF), for its cmap; it has no outlines.
    static Result<std::unique_ptr<TrueTypeFont>> load(Bytes file, bool cmap_only = false);
    const GlyphPath *glyph(u32 gid);  // nullptr when missing or empty. Cached.
    // cmap lookup in subtable (platform, encoding); 0 when absent.
    u32 cmap(u16 platform, u16 encoding, u32 code) const;
    bool has_cmap(u16 platform, u16 encoding) const;
    // A Unicode subtable: (3,1), else (3,10), else any of platform 0 (Unicode). Lookup gives 0 when absent.
    bool has_unicode_cmap() const;
    // Glyph id by name from the 'post' table (format 1, or 2 with its own names); 0 when absent.
    u32 gid_by_name(const std::string &name);
    // True when subtable (platform, encoding) maps `code` to glyph 0 on purpose (a format 4 delta or a format 12
    // group that lands on 0), as opposed to leaving it unmapped. Some subset fonts keep a real glyph there.
    bool cmap_maps_to_zero(u16 platform, u16 encoding, u32 code) const;
    u32 unicode_cmap(u32 code) const;
    double advance(u32 gid) const;  // in glyph units
    u32 num_glyphs() const { return num_glyphs_; }
    // The cmap header claims more subtable records than its table holds: the table is unusable (FreeType rejects
    // such a font, and MuPDF then substitutes a standard font).
    bool cmap_broken() const { return cmap_broken_; }
    double matrix[6] = {0.001, 0, 0, 0.001, 0, 0};  // 1 / unitsPerEm

private:
    std::vector<u8> data_;
    u32 post_ = 0, post_n_ = 0;
    bool post_read_ = false, cmap_broken_ = false;
    std::unordered_map<std::string, u32> post_names_;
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
    struct Priv {
        Index subrs;
        double default_w = 0, nominal_w = 0;
        bool has_fm = false;
        double fm[6] = {0.001, 0, 0, 0.001, 0, 0};   // the Font DICT's own /FontMatrix (CID-keyed)
        double rel[6] = {1, 0, 0, 1, 0, 0};          // this FD's glyph space → `matrix`'s (identity for most)
    };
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
