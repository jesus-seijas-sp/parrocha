// Document: xref (table, stream, hybrid, /Prev chains, repair scan), lazy objects, object streams,
// page lookup without recursion.
#pragma once
#include <atomic>
#include <cstdlib>
#include <deque>
#include <algorithm>
#include <functional>
#include <memory>
#include <mutex>

#include "../filter/inflate.hpp"
#include "../syntax/lexer.hpp"
#include "crypt.hpp"

namespace parrocha {

struct FilterSpec {
    u32 name = 0;  // filter name id (n_FlateDecode, ...)
    int predictor = 1, colors = 1, bpc = 8, columns = 1, early = 1;
    // CCITTFaxDecode / DCTDecode parameters.
    int k = 0, ccols = 1728, rows = 0, color_transform = -1;
    bool black_is_1 = false, byte_align = false, eob = true, eol = false;
    // JBIG2Decode: the decoded /JBIG2Globals stream, if any (shared, read-only).
    std::shared_ptr<const std::vector<u8>> jbig2_globals;
};

// Decodes `raw` through the filter chain. Pure: safe to call from any thread.
Result<std::vector<u8>> decode_filters(Bytes raw, const std::vector<FilterSpec> &specs, u64 max_out, bool partial = false,
                                      std::vector<u8> *reuse = nullptr);  // reuse: see inflate()

struct XEntry {  // 8 bytes: one per object (4 M objects in the infinito)
    u64 type : 2 = 0;   // 0 free/unknown, 1 in file at `off`, 2 in object stream `off` at index `idx`
    u64 idx : 24 = 0;   // larger indexes are stored as the max: a lying index falls back to a search by number
    u64 off : 38 = 0;   // byte offset (files up to 256 GB) or object stream number
    XEntry() = default;
    XEntry(u8 t, u16 /*gen: never read*/, u32 i, u64 o) {
        if (o >> 38) t = 0, o = 0;
        type = t; idx = std::min<u32>(i, (1u << 24) - 1); off = o;
    }
};

struct PageInfo {
    Obj page;            // the /Page dictionary
    double box[4] = {0, 0, 612, 792};  // MediaBox (or CropBox ∩ MediaBox), in default user space
    int rotate = 0;      // 0, 90, 180, 270
    double user_unit = 1;
    Obj resources;       // inherited /Resources (may be null)
    // Size in points after UserUnit and rotation.
    double width_pt() const { return (rotate % 180 ? box[3] - box[1] : box[2] - box[0]) * user_unit; }
    double height_pt() const { return (rotate % 180 ? box[2] - box[0] : box[3] - box[1]) * user_unit; }
};

struct NodeInfo {
    Obj obj;                 // reference (or direct dict)
    bool has_kids = false, typed_page = false, typed_pages = false, invalid = false;
    i64 count = -1;
    u8 has_attr = 0;         // bit 0 MediaBox, 1 CropBox, 2 Rotate, 3 Resources
    std::vector<Obj> kids;
    void reset() {  // keeps the kids buffer's capacity
        obj = Obj::null();
        has_kids = typed_page = typed_pages = invalid = false;
        count = -1;
        has_attr = 0;
        kids.clear();
    }
};

// Test hooks (tests/tests.cpp) for the tree index's byte scanners: the page-tree dict scanner with or without
// its masked token boundaries (-1: not handled, else 1 with *ni filled), and the object prefilter's bits
// (1 "/Type", 2 "/Kids" or '#', 4 '%', '(' or an inheritable attribute's first four letters).
int test_fast_peek(Bytes src, size_t pos, NodeInfo *ni, bool masks);
unsigned test_classify_obj(const u8 *b, size_t len, size_t avail);

struct TreeRec {
    enum : u8 { Known = 1, HasKids = 2, TypedPage = 4, WideKids = 8 /* kids in the pool's Obj list */ };
    u8 flags = 0;
    u8 attrs = 0;
    u8 pool = 0;        // which kid pool (index worker) holds the kids
    u32 nkids = 0;
    i32 count = -1;     // clamped to INT32_MAX (a page tree that large cannot be held anyway)
    u32 kids_off = 0;   // within its pool
};  // 16 bytes: one per object, so 4 M objects cost 64 MB

class Document {
public:
    static Result<std::unique_ptr<Document>> open(const char *path, const Budget &budget = {});

    Store &store() { return st_; }
    Bytes file() const { return file_.bytes(); }

    // Resolve indirect references (bounded chain).
    Result<Obj> resolve(const Obj &o);
    void read_box(const Obj &arr, double box[4]);  // a page box, references resolved
    Result<Obj> load(i64 num);
    // Dictionary lookup that resolves the dict and the value.
    Result<Obj> get(const Obj &dict, u32 key);

    // Decoded stream data (all filters we support). `max_out` caps the decoded size.
    // partial: a stream longer than max_out returns its first max_out bytes instead of failing.
    Result<std::vector<u8>> stream_data(const Obj &stream, u64 max_out = 0, bool partial = false);
    Result<std::vector<FilterSpec>> filter_specs(const Obj &stream);
    // The bytes a trailing JPXDecode filter would read: the stream through its other filters (Err::Missing when the
    // chain does not end with JPXDecode). Images decode those themselves, for the colour space and opacity.
    Result<std::vector<u8>> jpx_source(const Obj &stream, u64 max_out);
    // The decoded-size cap stream_data applies by default.
    u64 max_stream_bytes() const { return budget_.max_bytes; }
    // stream_data for streams that are run repeatedly (form XObjects drawn on every page): decoded once per
    // document and kept while they fit a byte budget. Null on a decoding error.
    std::shared_ptr<const std::vector<u8>> stream_data_shared(const Obj &stream);

    const Obj &root() const { return root_; }
    i64 page_count() const { return page_count_; }
    Result<PageInfo> page(i64 index);  // 0-based

    // Statistics for the adapter / debugging.
    bool repaired() const { return repaired_; }
    // Encrypted (Standard handler): stream bytes in the file are not the filter input, so raw fast paths step aside.
    bool encrypted() const { return crypt_.stm != Crypt::None || crypt_.str != Crypt::None; }
    size_t xref_size() const { return xref_.size(); }

private:
    Document() = default;
    Result<std::vector<u8>> stream_data_with(const Obj &so, const std::vector<FilterSpec> &specs, u64 max_out, bool partial);
    Result<bool> read_xref_chain();
    Result<u64> read_xref_section(u64 off, Obj *trailer);  // returns 0 or /XRefStm handled inside
    Result<bool> read_xref_stream(u64 off, Obj *trailer);
    Result<bool> repair();
    Result<Obj> parse_indirect_at(u64 off, i64 expect_num);
    // Every "N G obj" header in the file, in file order (what repair() rebuilds the table from).
    std::vector<std::pair<i64, u64>> scan_obj_headers() const;
    // The last header of object `num` in the file, for an entry whose offset holds another object: built on
    // first need, once (PARROCHA_NOOBJRESCAN=1: such an object fails as before).
    u64 rescan_offset(i64 num);
    std::once_flag rescan_once_;
    std::unordered_map<i64, u64> rescan_;
    Result<Obj> load_from_objstm(u64 stm_num, u32 idx, i64 num);
    void set_entry(i64 num, const XEntry &e);
    Result<bool> init_pages();
    Result<Bytes> object_bytes(i64 num, size_t *pos);
    bool peek_node(i64 num, NodeInfo *ni);
    Result<bool> node_info(const Obj &ref, NodeInfo *ni);
    Result<bool> build_tree_index();
    // Second, lazy phase of the index: page-tree dicts stored as plain in-file objects (not in object streams).
    // Run when the walk keeps meeting unindexed nodes; most deep trees live entirely in object streams.
    void scan_infile_tree();
    bool tree_infile_done_ = false;
    u64 slow_since_index_ = 0;
    unsigned tree_workers_ = 1;
    // Chain-shaped page trees (each node: one page, then the next node). A node's depth there is
    // page_count − /Count, so index records place themselves at their depth without a traversal, with what the
    // check and the jump need (kids, attributes): chain_validate() then checks every link in parallel reading
    // only these slots, and page() jumps straight to the target depth.
    struct ChainSlot {  // 16 bytes
        u32 node = 0;   // object number + 1, claimed with a compare-exchange
        u32 page = 0;   // first kid: object number + 1 when a generation-0 reference, else 0
        u32 next = 0;   // second kid, likewise
        u8 nkids = 0;   // saturated at 255
        u8 attrs = 0;   // inheritable attributes the node defines
        u8 bad = 0;     // a second node claimed this depth
        u8 pad = 0;
    };
    LazyTable<ChainSlot> chain_;
    i64 chain_n_ = 0;        // slots allocated (page_count_ when the index was built); 0: none
    int chain_state_ = 0;    // 0 not validated, 1 valid, -1 not a chain
    i64 chain_end_ = 0;      // depth of the last node (all its kids are pages)
    bool chain_slot_for(i64 num, const NodeInfo &ni, size_t *depth, ChainSlot *s) const;  // false: not placed
    void chain_claim(size_t depth, const ChainSlot &s);
    void chain_place(i64 num, const NodeInfo &ni);
    bool chain_validate();
    LazyTable<TreeRec> tree_;
    // 1 for objects indexed as leaves of the walk (pages). Leaves that define no inherited attribute have no
    // record in tree_ (the index finds most pages without parsing them): tree_rec() answers for both.
    LazyTable<u8> tree_leaf_;
    const TreeRec *tree_rec(i64 num) const {
        static constexpr TreeRec kLeaf{TreeRec::Known};
        if (num < 0 || u64(num) >= tree_.size()) return nullptr;
        const TreeRec &t = tree_[size_t(num)];
        if (t.flags & TreeRec::Known) return &t;
        return tree_leaf_[size_t(num)] ? &kLeaf : nullptr;
    }
    const bool getenv_noslowwalk_ = getenv("PARROCHA_NOFASTWALK") != nullptr;
    // Kids of the indexed nodes, one pool per index worker. Generation-0 references (nearly all) are stored as
    // 4-byte object numbers in a table reserved up front (virtual: growing a vector of 16-byte objects copied
    // and refaulted ~60 MB in the infinito); a node with any other kid keeps its Obj list (TreeRec::WideKids).
    struct KidPool {
        LazyTable<u32> narrow;
        size_t narrow_n = 0;
        std::vector<Obj> wide;
    };
    std::vector<std::unique_ptr<KidPool>> tree_kid_pools_;
    void tree_pools(unsigned n);  // at least n pools
    bool store_kids(unsigned w, const std::vector<Obj> &kids, TreeRec *t);  // false: no room (no record)
    Obj tree_kid(const TreeRec &t, u32 i) const {
        const KidPool &kp = *tree_kid_pools_[t.pool];
        return t.flags & TreeRec::WideKids ? kp.wide[t.kids_off + i] : Obj::ref(i64(kp.narrow[t.kids_off + i]), 0);
    }
    bool tree_index_ready_ = false;
    u64 slow_nodes_ = 0;
    // With `visit`, each decoded stream is handed to visit(worker, stream number, stream) on its worker and then
    // dropped (not cached): the tree index reads them once, and keeping 4 M objects' bytes costs ~1 GB.
    struct ObjStm;
    Result<bool> decode_all_objstms(const std::function<void(unsigned, u64, const ObjStm &)> *visit = nullptr, unsigned *nworkers = nullptr);
    // The streams `nums` in parallel; without `visit`, only those with a plain header, and they are cached.
    Result<bool> decode_objstms(const std::vector<u64> &nums, const std::function<void(unsigned, u64, const ObjStm &)> *visit,
                                unsigned *nworkers = nullptr);
    // Decodes in parallel (and caches) the object streams holding these objects, when two or more are not cached
    // yet: the loads that follow then parse from memory instead of inflating stream after stream on one thread.
    void prefetch(const std::vector<i64> &nums);
    // Before the page is drawn: its contents and resources, a few reference levels deep (bounded), prefetched.
    void prefetch_page(const Obj &page, const Obj &resources);

    Result<bool> setup_crypt();
    Obj decrypt_strings(const Obj &o, i64 num, u32 gen, int depth);
    Crypt crypt_;
    i64 crypt_num_ = -1;  // the /Encrypt dictionary's object: never decrypted
    std::mutex owner_mu_;
    std::unordered_map<u64, std::pair<i64, u32>> stream_owner_;  // stream data offset -> (num, gen)

    MappedFile file_;
    Store st_;
    Budget budget_;
    LazyTable<XEntry> xref_;
    LazyTable<Obj> cache_;
    LazyTable<u8> state_;  // 0 not loaded, 1 loading (cycle guard), 2 loaded
    struct ObjStm {
        std::vector<u8> data;
        std::vector<std::pair<i64, u64>> offsets;  // (num, offset from /First)
        u64 first = 0;
        bool ok = false;
    };
    std::unordered_map<u64, std::unique_ptr<ObjStm>> objstms_;
    bool bulk_decoded_ = false;
    std::mutex shared_mu_;
    std::unordered_map<u64, std::shared_ptr<const std::vector<u8>>> shared_streams_;  // by data offset
    size_t shared_bytes_ = 0;
    Obj trailer_;
    Obj root_, pages_root_;
    i64 page_count_ = 0;
    bool repaired_ = false;
};

}  // namespace parrocha
