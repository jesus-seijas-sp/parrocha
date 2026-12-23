// PDF objects: a 16-byte tagged value whose composite payloads live in a per-document Store.
// Indices instead of pointers (stable under growth, Rattle-friendly).
#pragma once
#include <unordered_map>

#include "../base/base.hpp"

namespace parrocha {

enum class Kind : u8 { Null, Bool, Int, Real, Name, String, Array, Dict, Ref, Stream };

struct Obj {
    Kind kind = Kind::Null;
    u32 a = 0;  // Name: id; String/Array/Dict: count; Ref: generation
    union {
        i64 i = 0;  // Int, Bool, Ref (object number)
        double r;   // Real
        u64 u;      // String/Array/Dict/Stream: start index in the store
    };

    static Obj null() { return {}; }
    static Obj boolean(bool b) { Obj o; o.kind = Kind::Bool; o.i = b; return o; }
    static Obj integer(i64 v) { Obj o; o.kind = Kind::Int; o.i = v; return o; }
    static Obj real(double v) { Obj o; o.kind = Kind::Real; o.r = v; return o; }
    static Obj name(u32 id) { Obj o; o.kind = Kind::Name; o.a = id; return o; }
    static Obj ref(i64 num, u32 gen) { Obj o; o.kind = Kind::Ref; o.i = num; o.a = gen; return o; }

    bool is(Kind k) const { return kind == k; }
    bool is_num() const { return kind == Kind::Int || kind == Kind::Real; }
    double num() const { return kind == Kind::Int ? double(i) : kind == Kind::Real ? r : 0.0; }
};
static_assert(sizeof(Obj) == 16);

struct DictEntry {
    u32 key;  // name id
    Obj val;
};

struct StreamInfo {
    Obj dict;        // Kind::Dict
    u64 offset = 0;  // data start in the file
    u64 length = 0;  // data length in the file
};

// Well-known names get fixed ids, so the hot paths compare integers.
enum N : u32 {
#define PARROCHA_NAMES(X)                                                                                         \
    X(Type) X(Pages) X(Page) X(Kids) X(Count) X(Parent) X(MediaBox) X(CropBox) X(Rotate) X(Resources)        \
    X(UserUnit) X(Root) X(Size) X(Prev) X(XRefStm) X(Index) X(W) X(Filter) X(DecodeParms) X(Length)          \
    X(FlateDecode) X(Fl) X(Predictor) X(Colors) X(BitsPerComponent) X(Columns) X(N_) X(First) X(Extends)    \
    X(ObjStm) X(XRef) X(Contents) X(Encrypt) X(Catalog) X(DP)                                             \
    X(ASCIIHexDecode) X(AHx) X(ASCII85Decode) X(A85) X(RunLengthDecode) X(RL) X(LZWDecode) X(LZW)            \
    X(EarlyChange) X(CCITTFaxDecode) X(CCF) X(DCTDecode) X(DCT) X(K) X(Rows) X(BlackIs1)                     \
    X(EncodedByteAlign) X(EndOfBlock) X(EndOfLine) X(ColorTransform) X(JPXDecode) X(JBIG2Decode) X(JBIG2Globals)
#define PARROCHA_ENUM(n) n_##n,
    PARROCHA_NAMES(PARROCHA_ENUM)
#undef PARROCHA_ENUM
    n_count_
};

class Store {
public:
    Store();

    u32 intern(std::string_view s);
    std::string_view name_str(u32 id) const { return names_[id]; }

    Obj add_string(std::string_view s);
    std::string_view str(const Obj &o) const {
        return {reinterpret_cast<const char *>(bytes_.data() + o.u), o.a};
    }

    // Arrays and dicts are appended whole (items gathered by the parser first).
    Obj add_array(std::span<const Obj> items);
    Obj add_dict(std::vector<DictEntry> &entries);  // sorts entries by key
    Obj add_dict(DictEntry *begin, size_t n);       // sorts in place
    Obj add_stream(const Obj &dict, u64 off, u64 len);

    std::span<const Obj> array(const Obj &o) const { return {arrays_.data() + o.u, o.a}; }
    std::span<const DictEntry> dict(const Obj &o) const { return {dicts_.data() + o.u, o.a}; }
    const StreamInfo &stream(const Obj &o) const { return streams_[o.u]; }

    // Direct lookup (no reference resolution). Works on Dict and Stream.
    Obj get(const Obj &dict_or_stream, u32 key) const;

private:
    std::vector<std::string> names_;
    struct SvHash {
        using is_transparent = void;
        size_t operator()(std::string_view v) const { return std::hash<std::string_view>{}(v); }
    };
    std::unordered_map<std::string, u32, SvHash, std::equal_to<>> name_ids_;
    std::vector<u8> bytes_;
    std::vector<Obj> arrays_;
    std::vector<DictEntry> dicts_;
    std::vector<StreamInfo> streams_;

public:
    // Scratch stacks for the parser: nested arrays/dicts push onto these instead of allocating.
    std::vector<Obj> scratch_items;
    std::vector<DictEntry> scratch_entries;
};

}  // namespace parrocha
