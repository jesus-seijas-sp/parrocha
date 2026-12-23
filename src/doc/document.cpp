#include "document.hpp"
#include "../filter/ccitt.hpp"
#include "../filter/dct.hpp"
#include "../filter/jpx.hpp"
#include "../filter/jbig2.hpp"
#include "../base/pool.hpp"

#include <bit>
#include <cstring>
#include <ctime>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include <algorithm>
#include <chrono>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <unordered_set>

namespace parrocha {

static bool getenv_noreuse() { static const bool v = getenv("PARROCHA_NOREUSE") != nullptr; return v; }

static bool kw(const Token &t, std::string_view s) { return t.t == Tok::Keyword && t.text.sv() == s; }

// Runs f(0) .. f(n - 1) in parallel and waits. On the persistent pool when it is free: a deep page has half a
// dozen such phases, and starting and joining 16-20 threads took 1-2 ms each (chain_validate's 0.2 ms of work
// took 2 ms). Workers own their index w (one f(w) at a time); a pool thread may run two of them in turn.
// PARROCHA_NODOCPOOL=1: a thread per worker, as before.
static void run_workers(unsigned n, const std::function<void(unsigned)> &f) {
    static const bool nopool = getenv("PARROCHA_NODOCPOOL") != nullptr;
    if (!nopool && n > 1 && Pool::get().idle()) {
        Pool::get().parallel_for(int(n), [&](int i) { f(unsigned(i)); });
        return;
    }
    std::vector<std::thread> ts;
    for (unsigned i = 0; i < n; i++) ts.emplace_back(f, i);
    for (auto &t : ts) t.join();
}

static constexpr u32 word4(const char (&s)[5]) {  // the first 4 bytes of s as a little-endian load reads them
    return u32(u8(s[0])) | u32(u8(s[1])) << 8 | u32(u8(s[2])) << 16 | u32(u8(s[3])) << 24;
}
static inline u32 load4(const u8 *p) { u32 w; memcpy(&w, p, 4); return w; }
static inline u64 load8(const u8 *p) { u64 w; memcpy(&w, p, 8); return w; }
// Value of n (1..8) ASCII digits at p; reads p[0, 8).
static inline u64 swar_digits(const u8 *p, size_t n) {
    u64 w = (load8(p) & 0x0F0F0F0F0F0F0F0Full) << (8 * (8 - n));  // the digits in the high bytes, zeros before
    w = (w * 10 + (w >> 8)) & 0x00FF00FF00FF00FFull;
    w = (w * 100 + (w >> 16)) & 0x0000FFFF0000FFFFull;
    return (w * 10000 + (w >> 32)) & 0xFFFFFFFFull;
}
// Length of the run of ASCII digits at p, if under 8 (8: eight or more); reads p[0, 8). A byte is a digit when
// its high nibble is 3 and its low nibble + 6 does not carry; a carry out of a non-digit byte only reaches the
// bytes after it, which do not count.
static inline size_t swar_digit_run(const u8 *p) {
    const u64 x = load8(p) ^ 0x3030303030303030ull;
    const u64 nondigit = (x | (x + 0x0606060606060606ull)) & 0xF0F0F0F0F0F0F0F0ull;
    return nondigit ? size_t(std::countr_zero(nondigit)) >> 3 : 8;
}

// ------------------------------------------------------------------------------------------ open

Result<std::unique_ptr<Document>> Document::open(const char *path, const Budget &budget) {
    std::unique_ptr<Document> d(new Document());
    d->xref_.set_huge(true);  // dense, and read at random by object number
    d->budget_ = budget;
    TRYV(d->file_.open(path));
    auto chain = d->read_xref_chain();
    bool need_repair = !chain;
    if (!need_repair) {
        auto root = d->get(d->trailer_, n_Root);
        need_repair = !root || !root->is(Kind::Dict);
    }
    if (need_repair) TRYV(d->repair());
    auto ok = d->setup_crypt();
    const bool crypt_ok = bool(ok);
    // An /Encrypt dictionary that does not parse in an already repaired file: read the document as unencrypted
    // (MuPDF, PDFium and PDFKit open it too, and draw what is not encrypted).
    if (!crypt_ok && d->repaired_) {
        d->crypt_ = {};
        ok = true;
    }
    if (ok) ok = d->init_pages();
    if (!ok && !d->repaired_) {
        // An xref that reads but points at the wrong places (offsets off, objects missing from their object
        // streams): rebuild it from the objects in the file, as for an unreadable one. A key already derived
        // stays (encrypted object streams are read while repairing).
        if (!crypt_ok) d->crypt_ = {};
        TRYV(d->repair());
        if (!crypt_ok && !d->setup_crypt()) d->crypt_ = {};  // still unreadable after the repair: as above
        TRYV(d->init_pages());
    } else if (!ok) {
        return std::unexpected(ok.error());
    }
    return d;
}

void Document::set_entry(i64 num, const XEntry &e) {
    if (num < 0 || u64(num) >= budget_.max_objects) return;
    if (u64(num) >= xref_.size()) {
        xref_.resize(size_t(num) + 1);
        cache_.resize(xref_.size());
        state_.resize(xref_.size());
    }
    if (xref_[size_t(num)].type == 0) xref_[size_t(num)] = e;  // newest section wins: never overwrite
}

Result<bool> Document::read_xref_chain() {
    Bytes f = file();
    // startxref within the last 2 KB.
    size_t tail = f.n > 2048 ? f.n - 2048 : 0;
    auto sv = f.sv();
    size_t at = sv.rfind("startxref");
    if (at == std::string_view::npos || at < tail) return fail(Err::Syntax, "no startxref");
    Lexer lx(f, at + 9);
    Token t = lx.next();
    if (t.t != Tok::Int || t.i <= 0 || u64(t.i) >= f.n) return fail(Err::Syntax, "bad startxref");
    u64 off = u64(t.i);
    std::unordered_set<u64> seen;
    bool first = true;
    while (off) {
        if (!seen.insert(off).second || seen.size() > 4096) break;  // /Prev loop or absurd chain
        Obj trailer;
        TRY(prev, read_xref_section(off, &trailer));
        Obj size = st_.get(trailer, n_Size);
        if (size.is(Kind::Int) && size.i > 0 && u64(size.i) <= budget_.max_objects && size_t(size.i) > xref_.size()) {
            xref_.reserve(size_t(size.i));
            cache_.reserve(size_t(size.i));
            state_.reserve(size_t(size.i));
        }
        if (first) {
            trailer_ = trailer;
            first = false;
        }
        off = prev;
    }
    if (first) return fail(Err::Syntax, "no xref section");
    return true;
}

// Reads the section at `off` (table or stream). Returns the /Prev offset (0 if none).
Result<u64> Document::read_xref_section(u64 off, Obj *trailer) {
    Bytes f = file();
    Lexer lx(f, size_t(off));
    size_t save = lx.pos();
    Token t = lx.next();
    if (kw(t, "xref")) {
        for (;;) {
            size_t p = lx.pos();
            Token a = lx.next();
            if (kw(a, "trailer")) break;
            Token b = lx.next();
            if (a.t != Tok::Int || b.t != Tok::Int || a.i < 0 || b.i < 0) return fail(Err::Syntax, "bad xref subsection");
            u64 end;
            if (!add_ok(u64(a.i), u64(b.i), &end) || end > budget_.max_objects)
                return fail(Err::Range, "xref subsection too large");
            (void)p;
            // A subsection numbered from 1 whose first entry is object 0's (offset 0, generation 65535, free): the
            // writer's numbers are one off, and the section starts at 0, as MuPDF reads it
            // (PARROCHA_NOXREFSHIFT=1: as written).
            static const bool no_shift = getenv("PARROCHA_NOXREFSHIFT") != nullptr;
            i64 first = a.i;
            for (i64 k = 0; k < b.i; k++) {
                Token o = lx.next(), g = lx.next(), ty = lx.next();
                if (o.t != Tok::Int || g.t != Tok::Int || ty.t != Tok::Keyword) return fail(Err::Syntax, "bad xref entry");
                if (k == 0 && a.i == 1 && !no_shift && o.i == 0 && g.i == 65535 && ty.text.sv() == "f") first = 0;
                if (ty.text.sv() == "n" && o.i > 0 && u64(o.i) < f.n)
                    set_entry(first + k, XEntry{1, u16(g.i), 0, u64(o.i)});
                else if (u64(first + k) < xref_.size() || first + k < i64(budget_.max_objects))
                    set_entry(first + k, XEntry{0, 0, 0, 0});  // free: occupies the slot so older sections can't revive it
            }
        }
        Parser ps(st_, lx);
        TRY(tr, ps.object());
        if (!tr.is(Kind::Dict)) return fail(Err::Syntax, "trailer is not a dictionary");
        *trailer = tr;
        // Hybrid file: /XRefStm entries fill what the table left (they are part of the same revision).
        Obj xs = st_.get(tr, n_XRefStm);
        if (xs.is(Kind::Int) && xs.i > 0 && u64(xs.i) < f.n && u64(xs.i) != off) {
            Obj dummy;
            (void)read_xref_stream(u64(xs.i), &dummy);
        }
        Obj prev = st_.get(tr, n_Prev);
        return prev.is(Kind::Int) && prev.i > 0 && u64(prev.i) < f.n ? u64(prev.i) : 0;
    }
    lx.seek(save);
    TRYV(read_xref_stream(off, trailer));
    Obj prev = st_.get(*trailer, n_Prev);
    return prev.is(Kind::Int) && prev.i > 0 && u64(prev.i) < f.n ? u64(prev.i) : 0;
}

Result<bool> Document::read_xref_stream(u64 off, Obj *trailer) {
    TRY(so, parse_indirect_at(off, -1));
    if (!so.is(Kind::Stream)) return fail(Err::Syntax, "xref stream expected");
    *trailer = st_.stream(so).dict;
    Obj w = st_.get(so, n_W);
    if (!w.is(Kind::Array) || w.a != 3) return fail(Err::Syntax, "bad /W");
    int ws[3];
    for (int i = 0; i < 3; i++) {
        Obj x = st_.array(w)[size_t(i)];
        if (!x.is(Kind::Int) || x.i < 0 || x.i > 8) return fail(Err::Range, "bad /W entry");
        ws[i] = int(x.i);
    }
    int rec = ws[0] + ws[1] + ws[2];
    if (rec == 0) return fail(Err::Range, "empty /W");
    std::vector<std::pair<i64, i64>> sections;
    Obj idx = st_.get(so, n_Index);
    if (idx.is(Kind::Array)) {
        auto a = st_.array(idx);
        for (size_t i = 0; i + 1 < a.size(); i += 2) {
            if (!a[i].is(Kind::Int) || !a[i + 1].is(Kind::Int) || a[i].i < 0 || a[i + 1].i < 0)
                return fail(Err::Syntax, "bad /Index");
            u64 end;
            if (!add_ok(u64(a[i].i), u64(a[i + 1].i), &end) || end > budget_.max_objects)
                return fail(Err::Range, "/Index out of range");
            sections.push_back({a[i].i, a[i + 1].i});
        }
    } else {
        Obj sz = st_.get(so, n_Size);
        if (!sz.is(Kind::Int) || sz.i < 0 || u64(sz.i) > budget_.max_objects) return fail(Err::Range, "bad /Size");
        sections.push_back({0, sz.i});
    }
    const bool tr = getenv("PARROCHA_TRAZA") != nullptr;
    auto clk = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double t0 = clk();
    std::vector<u8> data;
    // The parallel path's buffer: mapped lazily (huge pages), so its pages are faulted in by the inflate threads
    // as they write, not zeroed first on this thread (that took 15 ms of the infinito's 50 ms open).
    LazyTable<u8> pdata;
    size_t pn = 0;
    bool par = false;
    {
        // Big Flate xref streams (the infinito's is 17 MB → 36 MB): inflate in parallel into a buffer of the
        // size the sections imply; anything unexpected falls back to the sequential decoder.
        u64 want_n = 0;
        for (auto [start, count] : sections) want_n += u64(count) * u64(rec);
        auto sp = filter_specs(so);
        const StreamInfo &si = st_.stream(so);
        if (sp && sp->size() == 1 && (*sp)[0].name == n_FlateDecode && (*sp)[0].predictor <= 1 && si.length > (u64(4) << 20) &&
            si.offset < file().n && want_n > 0 && want_n <= (u64(1) << 32) && !getenv("PARROCHA_NOPXREF")) {
            pdata.set_huge(true);
            if (pdata.resize(size_t(want_n))) pn = size_t(want_n);
            std::atomic<bool> over{false};
            std::atomic<u64> got{0};
            Bytes raw = file().sub(size_t(si.offset), size_t(std::min<u64>(si.length, file().n - si.offset)));
            unsigned nt = std::max(1u, std::min(32u, cpu_count()));
            std::function<void(u64, const u8 *, size_t)> deliver = [&](u64 pos, const u8 *q, size_t n) {
                if (pos + n > pn) { over = true; return; }
                std::memcpy(&pdata[0] + pos, q, n);
                got += n;
            };
            par = pn && inflate_parallel(raw, nt, deliver) && !over && got.load() == want_n;
        }
    }
    if (!par) {
        TRY(dd, stream_data(so, u64(1) << 32));
        data = std::move(dd);
    }
    double t1 = clk();
    const u8 *d = par ? &pdata[0] : data.data();
    const size_t dsize = par ? pn : data.size();
    // Size the tables once (growing them entry by entry remaps the lazy tables over and over).
    {
        u64 avail = dsize / size_t(rec), used = 0, hi = 0;
        for (auto [start, count] : sections) {
            u64 c = std::min<u64>(u64(count), avail > used ? avail - used : 0);
            used += c;
            if (c) hi = std::max<u64>(hi, u64(start) + c);
        }
        hi = std::min<u64>(hi, budget_.max_objects);
        if (hi > xref_.size()) {
            xref_.resize(size_t(hi));
            cache_.resize(size_t(hi));
            state_.resize(size_t(hi));
        }
    }
    // One section covering many entries: fill in parallel (distinct slots; the older-section check only reads).
    if (sections.size() == 1 && dsize / size_t(rec) >= (size_t(1) << 20)) {
        const u64 start = u64(sections[0].first);
        const u64 n = std::min<u64>(u64(sections[0].second), dsize / size_t(rec));
        const u64 fn = file().n;
        unsigned nt = std::max(1u, std::min(16u, cpu_count()));
        run_workers(nt, [&](unsigned t) {
            u64 a = n * t / nt, b = n * (t + 1) / nt;
            for (u64 k = a; k < b; k++) {
                const u8 *q = d + k * u64(rec);
                auto fld = [&](int width, u64 dflt) {
                    if (width == 0) return dflt;
                    u64 v = 0;
                    for (int i = 0; i < width; i++) v = (v << 8) | *q++;
                    return v;
                };
                u64 ty = fld(ws[0], 1), f2 = fld(ws[1], 0), f3 = fld(ws[2], 0);
                u64 num = start + k;
                if (num >= xref_.size()) break;
                XEntry &e = xref_[size_t(num)];
                if (e.type != 0) continue;
                if (ty == 1 && f2 < fn) e = XEntry{1, u16(f3), 0, f2};
                else if (ty == 2) e = XEntry{2, 0, u32(f3), f2};
            }
        });
        if (tr) fprintf(stderr, "xref stream: %zu bytes decoded in %.3fs%s, %llu entries in %.3fs (parallel)\n", dsize, t1 - t0, par ? " (parallel)" : "",
                        (unsigned long long)n, clk() - t1);
        return true;
    }
    size_t p = 0;
    auto field = [&](int width, u64 dflt) {
        if (width == 0) return dflt;
        u64 v = 0;
        for (int i = 0; i < width; i++) v = (v << 8) | d[p++];
        return v;
    };
    const u64 fn = file().n;
    for (auto [start, count] : sections) {
        for (i64 k = 0; k < count; k++) {
            if (p + size_t(rec) > dsize) goto done;  // short stream: keep what we have
            u64 ty = field(ws[0], 1), f2 = field(ws[1], 0), f3 = field(ws[2], 0);
            u64 num = u64(start + k);
            if (num >= xref_.size()) continue;
            XEntry &e = xref_[size_t(num)];
            if (e.type != 0) continue;  // newest section wins
            if (ty == 1 && f2 < fn) e = XEntry{1, u16(f3), 0, f2};
            else if (ty == 2) e = XEntry{2, 0, u32(f3), f2};
        }
    }
done:
    if (tr) fprintf(stderr, "xref stream: %zu bytes decoded in %.3fs, %zu entries in %.3fs\n", dsize, t1 - t0, dsize / size_t(rec), clk() - t1);
    return true;
}

// ------------------------------------------------------------------------------------------ repair

// Every "N G obj" header in the file, in file order: later ones override earlier ones (incremental updates).
std::vector<std::pair<i64, u64>> Document::scan_obj_headers() const {
    Bytes f = file();
    auto sv = f.sv();
    std::vector<std::pair<i64, u64>> found;
    for (size_t at = sv.find("obj"); at != std::string_view::npos; at = sv.find("obj", at + 3)) {
        if (at + 3 < f.n && is_regular(f.p[at + 3])) continue;  // "objX"
        // Walk back: ws, gen digits, ws, num digits.
        size_t i = at;
        auto back_ws = [&] { size_t k = i; while (k > 0 && is_white(f.p[k - 1])) k--; bool ok = k < i; i = k; return ok; };
        auto back_digits = [&](u64 *v) {
            size_t k = i;
            while (k > 0 && f.p[k - 1] >= '0' && f.p[k - 1] <= '9' && i - k < 12) k--;
            if (k == i) return false;
            u64 x = 0;
            for (size_t j = k; j < i; j++) x = x * 10 + (f.p[j] - '0');
            *v = x;
            i = k;
            return true;
        };
        u64 gen, num;
        if (!back_ws() || !back_digits(&gen) || !back_ws() || !back_digits(&num)) continue;
        if (i > 0 && is_regular(f.p[i - 1])) continue;
        found.push_back({i64(num), u64(i)});
    }
    return found;
}

u64 Document::rescan_offset(i64 num) {
    std::call_once(rescan_once_, [&] {
        for (auto [n, off] : scan_obj_headers()) rescan_[n] = off;  // later headers win (incremental updates)
    });
    auto it = rescan_.find(num);
    return it == rescan_.end() ? ~u64(0) : it->second;
}

Result<bool> Document::repair() {
    repaired_ = true;
    xref_.clear();
    cache_.clear();
    state_.clear();
    const std::vector<std::pair<i64, u64>> found = scan_obj_headers();
    for (auto it = found.rbegin(); it != found.rend(); ++it) set_entry(it->first, XEntry{1, 0, 0, it->second});
    Bytes f = file();
    auto sv = f.sv();
    // Objects inside object streams.
    for (size_t n = 0; n < xref_.size(); n++) {
        if (xref_[n].type != 1) continue;
        auto o = load(i64(n));
        if (!o || !o->is(Kind::Stream)) continue;
        Obj ty = st_.get(*o, n_Type);
        if (!ty.is(Kind::Name) || ty.a != n_ObjStm) continue;
        auto data = stream_data(*o, u64(1) << 31);
        if (!data) continue;
        Obj nn = st_.get(*o, n_N_);
        if (!nn.is(Kind::Int) || nn.i <= 0) continue;
        Lexer lx(Bytes{data->data(), data->size()});
        for (i64 k = 0; k < nn.i; k++) {
            Token a = lx.next(), b = lx.next();
            if (a.t != Tok::Int || b.t != Tok::Int) break;
            set_entry(a.i, XEntry{2, 0, u32(k), u64(n)});
        }
    }
    // Trailer: the last "trailer" dictionary with /Root, else the catalog object.
    trailer_ = Obj::null();
    for (size_t at = sv.rfind("trailer"); at != std::string_view::npos && at > 0; at = sv.rfind("trailer", at - 1)) {
        Lexer lx(f, at + 7);
        Parser ps(st_, lx);
        auto tr = ps.object();
        if (tr && tr->is(Kind::Dict) && st_.get(*tr, n_Root).is(Kind::Ref)) {
            trailer_ = *tr;
            break;
        }
    }
    if (!trailer_.is(Kind::Dict)) {
        for (size_t n = 0; n < xref_.size(); n++) {
            if (xref_[n].type == 0) continue;
            auto o = load(i64(n));
            if (!o || !o->is(Kind::Dict)) continue;
            Obj ty = st_.get(*o, n_Type);
            if (ty.is(Kind::Name) && ty.a == n_Catalog) {
                std::vector<DictEntry> e{{n_Root, Obj::ref(i64(n), 0)}};
                trailer_ = st_.add_dict(e);
                break;
            }
        }
    }
    if (!trailer_.is(Kind::Dict)) return fail(Err::Missing, "no catalog found while repairing");
    return true;
}

// ------------------------------------------------------------------------------------------ objects

Result<Obj> Document::parse_indirect_at(u64 off, i64 expect_num) {
    Bytes f = file();
    if (off >= f.n) return fail(Err::Range, "object offset past end of file");
    Lexer lx(f, size_t(off));
    Parser ps(st_, lx, budget_.max_depth);
    i64 num, gen;
    TRYV(ps.header(&num, &gen));
    if (expect_num >= 0 && num != expect_num) return fail(Err::Syntax, "object number mismatch");
    TRY(o0, ps.object());
    Obj o = o0;
    const bool dec = crypt_.str != Crypt::None && num != crypt_num_;
    size_t after = lx.pos();
    Token t = lx.next();
    if (!kw(t, "stream") || !o.is(Kind::Dict)) return dec ? decrypt_strings(o, num, u32(gen), 0) : o;
    if (dec) {
        Obj ty = st_.get(o, n_Type);
        if (!(ty.is(Kind::Name) && ty.a == n_XRef)) o = decrypt_strings(o, num, u32(gen), 0);
    }
    size_t p = lx.pos();
    if (p < f.n && f.p[p] == '\r') p++;
    if (p < f.n && f.p[p] == '\n') p++;
    (void)after;
    // /Length (possibly indirect), validated against "endstream".
    u64 len = 0;
    bool len_ok = false;
    Obj lo = st_.get(o, n_Length);
    if (lo.is(Kind::Ref)) {
        // A /Length is an integer object: resolving it never needs to read another stream. Nested here (a
        // /Length pointing at a stream whose /Length points at the next...), the depth is bounded instead of
        // taking one stack level per link; past it the length is found from "endstream".
        static thread_local int len_depth = 0;
        if (lo.i != num && len_depth < 4) {
            len_depth++;
            auto r = resolve(lo);
            len_depth--;
            if (r) lo = *r;
        }
    }
    if (lo.is(Kind::Int) && lo.i >= 0 && u64(lo.i) <= f.n - p) {
        len = u64(lo.i);
        Lexer chk(f, size_t(p + len));
        len_ok = kw(chk.next(), "endstream");
    }
    if (!len_ok) {
        auto sv = f.sv();
        size_t e = sv.find("endstream", p);
        if (e == std::string_view::npos) e = f.n;
        size_t end = e;
        if (end > p && f.p[end - 1] == '\n') end--;
        if (end > p && f.p[end - 1] == '\r') end--;
        len = end - p;
    }
    if (crypt_.stm != Crypt::None && num != crypt_num_) {
        std::lock_guard<std::mutex> lk(owner_mu_);
        stream_owner_[p] = {num, u32(gen)};
    }
    return st_.add_stream(o, p, len);
}

// Strings of an indirect object decrypted with its key (a new object; the stream data is done in stream_data).
Obj Document::decrypt_strings(const Obj &o, i64 num, u32 gen, int depth) {
    if (depth > 64) return o;
    switch (o.kind) {
    case Kind::String: {
        auto sv = st_.str(o);
        auto d = crypt_.decrypt(num, gen, crypt_.str, reinterpret_cast<const u8 *>(sv.data()), sv.size());
        return st_.add_string(std::string_view(reinterpret_cast<const char *>(d.data()), d.size()));
    }
    case Kind::Array: {
        std::vector<Obj> items(st_.array(o).begin(), st_.array(o).end());
        for (Obj &e : items) e = decrypt_strings(e, num, gen, depth + 1);
        return st_.add_array(items);
    }
    case Kind::Dict: {
        std::vector<DictEntry> es(st_.dict(o).begin(), st_.dict(o).end());
        for (DictEntry &e : es) e.val = decrypt_strings(e.val, num, gen, depth + 1);
        return st_.add_dict(es);
    }
    default:
        return o;
    }
}

// The Standard security handler with the empty user password (RC4, V 1/2/4, AESV2, and AES-256 with V 5, R 5 or
// 6). Anything else is left alone: the document then reads as if unencrypted.
Result<bool> Document::setup_crypt() {
    Obj er = st_.get(trailer_, n_Encrypt);
    if (er.is(Kind::Null)) return true;
    TRY(e, resolve(er));
    if (!e.is(Kind::Dict)) return true;
    if (er.is(Kind::Ref)) crypt_num_ = er.i;
    auto name = [&](const Obj &d, const char *k) -> std::string {
        auto v = get(d, st_.intern(k));
        return v && v->is(Kind::Name) ? std::string(st_.name_str(v->a)) : std::string();
    };
    auto integer = [&](const Obj &d, const char *k, i64 dflt) -> i64 {
        auto v = get(d, st_.intern(k));
        return v && v->is(Kind::Int) ? v->i : dflt;
    };
    if (name(e, "Filter") != "Standard") return true;
    const i64 V = integer(e, "V", 0), R = integer(e, "R", 2);
    i64 len_bits = integer(e, "Length", 40);
    Crypt::Method stm = Crypt::RC4, str = Crypt::RC4;
    if (V == 4 || V == 5) {
        auto cf = get(e, st_.intern("CF"));
        auto method = [&](const std::string &f) -> Crypt::Method {
            if (f.empty() || f == "Identity") return Crypt::None;
            if (!cf || !cf->is(Kind::Dict)) return Crypt::None;
            auto d = get(*cf, st_.intern(f));
            if (!d || !d->is(Kind::Dict)) return Crypt::None;
            const std::string m = name(*d, "CFM");
            if (auto l = get(*d, st_.intern("Length")); l && l->is(Kind::Int)) len_bits = l->i <= 32 ? l->i * 8 : l->i;
            return m == "AESV3" ? Crypt::AESV3 : m == "AESV2" ? Crypt::AESV2 : m == "V2" ? Crypt::RC4 : Crypt::None;
        };
        stm = method(name(e, "StmF"));
        str = method(name(e, "StrF"));
        if (stm == Crypt::AESV2 || str == Crypt::AESV2) len_bits = 128;
    } else if (V != 1 && V != 2) {
        return true;  // others: not handled
    }
    if (V == 5) {
        auto str_of = [&](const char *k) -> std::string {
            auto v = get(e, st_.intern(k));
            return v && v->is(Kind::String) ? std::string(st_.str(*v)) : std::string();
        };
        auto key = standard_key_aes256(int(R), str_of("O"), str_of("U"), str_of("OE"), str_of("UE"));
        if (key.size() != 32) return true;
        auto em5 = get(e, st_.intern("EncryptMetadata"));
        crypt_.encrypt_metadata = !(em5 && em5->is(Kind::Bool) && !em5->i);
        crypt_.key = std::move(key);
        crypt_.stm = stm == Crypt::AESV3 || stm == Crypt::None ? stm : Crypt::AESV3;
        crypt_.str = str == Crypt::AESV3 || str == Crypt::None ? str : Crypt::AESV3;
        for (size_t i = 0; i < state_.size(); i++)
            if (state_[i] == 2 && i64(i) != crypt_num_) state_[i] = 0;
        objstms_.clear();
        return true;
    }
    auto o = get(e, st_.intern("O"));
    auto p = get(e, st_.intern("P"));
    if (!o || !o->is(Kind::String) || !p || !p->is(Kind::Int)) return true;
    std::string id0;
    if (auto id = get(trailer_, st_.intern("ID")); id && id->is(Kind::Array) && id->a >= 1) {
        auto f = resolve(st_.array(*id)[0]);
        if (f && f->is(Kind::String)) id0 = std::string(st_.str(*f));
    }
    auto em = get(e, st_.intern("EncryptMetadata"));
    crypt_.encrypt_metadata = !(em && em->is(Kind::Bool) && !em->i);
    const size_t len = V == 1 ? 5 : size_t(std::clamp<i64>(len_bits / 8, 5, 16));
    crypt_.key = standard_key(int(R), len, st_.str(*o), i32(p->i), id0, crypt_.encrypt_metadata);
    crypt_.stm = stm;
    crypt_.str = str;
    // Objects read so far (the trailer's, the /Encrypt dictionary's) were parsed undecrypted: read them again.
    for (size_t i = 0; i < state_.size(); i++)
        if (state_[i] == 2 && i64(i) != crypt_num_) state_[i] = 0;
    objstms_.clear();
    return true;
}

Result<Obj> Document::resolve(const Obj &o) {
    Obj cur = o;
    for (int hop = 0; cur.is(Kind::Ref); hop++) {
        if (hop > 32) return fail(Err::Budget, "reference chain too long");
        TRY(next, load(cur.i));
        cur = next;
    }
    return cur;
}

Result<Obj> Document::get(const Obj &dict, u32 key) {
    TRY(d, resolve(dict));
    return resolve(st_.get(d, key));
}

Result<Obj> Document::load(i64 num) {
    if (num < 0 || u64(num) >= xref_.size()) return Obj::null();
    size_t n = size_t(num);
    if (state_[n] == 2) return cache_[n];
    if (state_[n] == 1) return Obj::null();  // reference cycle: treat as null
    state_[n] = 1;
    const XEntry e = xref_[n];
    Result<Obj> r = Obj::null();
    if (e.type == 1) {
        r = parse_indirect_at(e.off, num);
        // The offset holds another object (an update's table with stale offsets): the object's own header.
        static const bool no_rescan = getenv("PARROCHA_NOOBJRESCAN") != nullptr;
        if (!r && !no_rescan) {
            const u64 off = rescan_offset(num);
            if (off != ~u64(0) && off != e.off) r = parse_indirect_at(off, num);
        }
    } else if (e.type == 2) r = load_from_objstm(e.off, e.idx, num);
    if (!r) {
        state_[n] = 0;
        return r;
    }
    cache_[n] = *r;
    state_[n] = 2;
    return *r;
}

Result<Obj> Document::load_from_objstm(u64 stm, u32 idx, i64 num) {
    auto it = objstms_.find(stm);
    if (it == objstms_.end()) {
        const double t_dec0 = now();
        auto os = std::make_unique<ObjStm>();
        auto so = load(i64(stm));
        if (so && so->is(Kind::Stream)) {
            Obj n = st_.get(*so, n_N_), first = st_.get(*so, n_First);
            auto data = stream_data(*so, u64(1) << 31);
            {
                const StreamInfo &si = st_.stream(*so);
                file_.release(si.offset, si.length, true);  // the decoded copy is what we keep
            }
            if (data && n.is(Kind::Int) && first.is(Kind::Int) && n.i > 0 && first.i >= 0 && n.i < (1 << 24)) {
                os->data = std::move(*data);
                os->first = u64(first.i);
                Lexer lx(Bytes{os->data.data(), os->data.size()});
                for (i64 k = 0; k < n.i; k++) {
                    Token a = lx.next(), b = lx.next();
                    if (a.t != Tok::Int || b.t != Tok::Int || b.i < 0) break;
                    os->offsets.push_back({a.i, u64(b.i)});
                }
                os->ok = true;
            }
        }
        if (getenv("PARROCHA_TRAZA")) fprintf(stderr, "objstm %llu decoded on demand (object %lld) in %.3f ms\n", (unsigned long long)stm, (long long)num, (now() - t_dec0) * 1e3);
        it = objstms_.emplace(stm, std::move(os)).first;
    }
    ObjStm &os = *it->second;
    if (!os.ok) return fail(Err::Missing, "object stream unavailable");
    size_t k = idx;
    if (k >= os.offsets.size() || os.offsets[k].first != num) {  // index lies: search by number
        k = os.offsets.size();
        for (size_t j = 0; j < os.offsets.size(); j++)
            if (os.offsets[j].first == num) { k = j; break; }
        if (k == os.offsets.size()) return fail(Err::Missing, "object not in its object stream");
    }
    u64 at;
    if (!add_ok(os.first, os.offsets[k].second, &at) || at >= os.data.size())
        return fail(Err::Range, "object stream offset out of range");
    Lexer lx(Bytes{os.data.data(), os.data.size()}, size_t(at));
    Parser ps(st_, lx, budget_.max_depth);
    return ps.object();
}

static u64 tcpu() { timespec ts; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts); return u64(ts.tv_sec) * 1000000000u + u64(ts.tv_nsec); }

// Header of an object stream ("num gen obj << ... >> stream EOL"), read from bytes at its xref offset without the
// object store, so it can run on any thread. Only the plain shape is accepted: direct non-negative integers for
// /N, /First and /Length, /Filter /FlateDecode (or [/FlateDecode]) without /DecodeParms, an optional /Type name
// and /Extends reference, each key once, no comments or '#' escapes. Anything else returns false and the stream
// goes through load() and filter_specs() as before. *data_rel is where the stream data starts within `h`.
static bool fast_objstm_header(Bytes h, u64 num, size_t *data_rel, i64 *N, i64 *first, i64 *len) {
    const u8 *p = h.p, *e = h.p + h.n;
    auto cls = [](u8 c) { return kCharClass.t[c]; };  // 0 regular, 1 white, 2 delimiter
    auto skip_ws = [&] { while (p < e && cls(*p) == 1) p++; };
    // Plain integer (digits only), followed by whitespace or a delimiter within the buffer.
    auto integer = [&](i64 *v) -> bool {
        const u8 *d0 = p;
        i64 x = 0;
        while (p < e && *p >= '0' && *p <= '9' && p - d0 < 18) x = x * 10 + (*p++ - '0');
        if (p == d0 || p >= e || cls(*p) == 0) { p = d0; return false; }
        *v = x;
        return true;
    };
    // An integer that is a whole value: the next token starts a key or closes the dict (so not "n g R").
    auto value_int = [&](i64 *v) -> bool {
        if (!integer(v)) return false;
        const u8 *q = p;
        skip_ws();
        bool ok = p < e && (*p == '/' || *p == '>');
        p = q;
        return ok;
    };
    auto word = [&](std::string_view w) -> bool {
        if (size_t(e - p) <= w.size() || memcmp(p, w.data(), w.size()) != 0 || cls(p[w.size()]) == 0) return false;
        p += w.size();
        return true;
    };
    auto name = [&](std::string_view *out) -> bool {  // at '/'
        const u8 *s0 = ++p;
        while (p < e && cls(*p) == 0) {
            if (*p == '#') return false;
            p++;
        }
        if (p >= e) return false;
        *out = std::string_view(reinterpret_cast<const char *>(s0), size_t(p - s0));
        return true;
    };
    i64 a, g;
    skip_ws();
    if (!integer(&a) || u64(a) != num) return false;
    skip_ws();
    if (!integer(&g)) return false;
    skip_ws();
    if (!word("obj")) return false;
    skip_ws();
    if (e - p < 2 || p[0] != '<' || p[1] != '<') return false;
    p += 2;
    unsigned seen = 0;
    for (;;) {
        skip_ws();
        if (p >= e) return false;
        if (*p == '>') {
            if (p + 1 < e && p[1] == '>') { p += 2; break; }
            return false;
        }
        if (*p != '/') return false;
        std::string_view k, v;
        if (!name(&k)) return false;
        skip_ws();
        if (p >= e) return false;
        unsigned bit;
        if (k == "Type") {
            bit = 1;
            if (*p != '/' || !name(&v)) return false;
        } else if (k == "N") {
            bit = 2;
            if (!value_int(N)) return false;
        } else if (k == "First") {
            bit = 4;
            if (!value_int(first)) return false;
        } else if (k == "Length") {
            bit = 8;
            if (!value_int(len)) return false;
        } else if (k == "Filter") {
            bit = 16;
            bool arr = *p == '[';
            if (arr) { p++; skip_ws(); if (p >= e) return false; }
            if (*p != '/' || !name(&v) || (v != "FlateDecode" && v != "Fl")) return false;
            if (arr) { skip_ws(); if (p >= e || *p != ']') return false; p++; }
        } else if (k == "Extends") {
            bit = 32;
            i64 x, y;
            if (!integer(&x)) return false;
            skip_ws();
            if (!integer(&y)) return false;
            skip_ws();
            if (!word("R")) return false;
        } else {
            return false;
        }
        if (seen & bit) return false;
        seen |= bit;
    }
    if ((seen & 30) != 30) return false;
    skip_ws();
    if (!word("stream") || e - p < 2) return false;
    if (*p == '\r') p++;  // as parse_indirect_at
    if (*p == '\n') p++;
    *data_rel = size_t(p - h.p);
    return true;
}

Result<bool> Document::decode_all_objstms(const std::function<void(unsigned, u64, const ObjStm &)> *visit, unsigned *nworkers) {
    if (nworkers) *nworkers = 1;
    if (bulk_decoded_) return true;
    if (encrypted()) return true;  // object streams are read one by one through stream_data
    bulk_decoded_ = true;
    const bool trz = getenv("PARROCHA_TRAZA") != nullptr;
    auto clk = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double tq0 = clk();
    std::vector<u64> nums;
    {
        // Object streams referenced by the xref, found with a byte map over stream numbers (in parallel: the
        // infinito has 4 M entries; hash lookups per entry cost more than everything else here). The map is
        // lazily zeroed (a 4 MB memset was a millisecond on this thread), and each number is listed by the thread
        // that sets its byte, so the map is never read back whole; the lists are merged in order.
        const size_t N = xref_.size();
        LazyTable<u8> is_stm;
        if (!is_stm.resize(N)) return fail(Err::Budget, "object stream map");
        unsigned nt0 = std::max(1u, std::min(16u, cpu_count()));
        std::vector<std::vector<u64>> found(nt0);
        run_workers(nt0, [&](unsigned t) {
            for (size_t i = N * t / nt0, e = N * (t + 1) / nt0; i < e; i++) {
                const XEntry &x = xref_[i];
                // Read first: a store to a line every thread keeps writing bounces it between their caches
                // (that took 10 ms here). The exchange picks the one thread that lists the number.
                if (x.type == 2 && x.off < N && !std::atomic_ref<u8>(is_stm[size_t(x.off)]).load(std::memory_order_relaxed) &&
                    !std::atomic_ref<u8>(is_stm[size_t(x.off)]).exchange(1, std::memory_order_relaxed))
                    found[t].push_back(x.off);
            }
        });
        for (auto &f : found)
            for (u64 j : f)
                if (!objstms_.count(j)) nums.push_back(j);
        std::sort(nums.begin(), nums.end());
    }
    if (trz) fprintf(stderr, "objstms: %zu found in %.3fs\n", nums.size(), clk() - tq0);
    if (nums.size() < 8) return true;
    return decode_objstms(nums, visit, nworkers);
}

Result<bool> Document::decode_objstms(const std::vector<u64> &nums, const std::function<void(unsigned, u64, const ObjStm &)> *visit,
                                      unsigned *nworkers) {
    const bool trz = getenv("PARROCHA_TRAZA") != nullptr;
    auto clk = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double tq0 = clk();
    unsigned nt = std::max(1u, std::min<unsigned>({32u, cpu_count(), unsigned(std::min<size_t>(nums.size(), 1u << 20))}));
    if (nworkers) *nworkers = nt;
    std::vector<std::unique_ptr<ObjStm>> built(nums.size());
    std::atomic<u64> c_inf{0}, c_off{0}, c_vis{0}, b_out{0};
    // Inflates one stream (compressed bytes `src_in`), parses its offset table and visits it, on worker w.
    auto finish = [&](unsigned w, size_t ix, Bytes src_in, const std::vector<FilterSpec> &specs, i64 hn, i64 hfirst,
                      std::vector<u8> &tl_out) {
        u64 q0 = trz ? tcpu() : 0;
        auto r = decode_filters(src_in, specs, u64(1) << 31, false, visit && !getenv_noreuse() ? &tl_out : nullptr);
        u64 q1 = trz ? tcpu() : 0;
        if (trz) { c_inf += q1 - q0; if (r) b_out += r->size(); }
        if (!r) return;
        auto os = std::make_unique<ObjStm>();
        os->data = std::move(*r);
        os->first = u64(hfirst);
        os->offsets.reserve(size_t(hn));
        // Pairs of plain integers separated by whitespace: scanned directly; anything else (comments, signs,
        // reals) continues with the lexer from where the scan stopped, so the result is the lexer's.
        {
            const u8 *p = os->data.data(), *e = p + os->data.size();
            auto ws = [](u8 c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t' || c == '\f' || c == 0; };
            auto plain = [&](i64 *v) -> bool {
                while (p < e && ws(*p)) p++;
                // Under 8 digits followed by whitespace (nearly every entry): no loop per digit.
                if (e - p >= 9) {
                    const size_t n = swar_digit_run(p);
                    if (n && n < 8 && ws(p[n])) {
                        *v = i64(swar_digits(p, n));
                        p += n;
                        return true;
                    }
                }
                const u8 *d0 = p;
                i64 x = 0;
                while (p < e && *p >= '0' && *p <= '9' && p - d0 < 18) x = x * 10 + (*p++ - '0');
                if (p == d0 || (p < e && !ws(*p))) { p = d0; return false; }
                *v = x;
                return true;
            };
            i64 q = 0;
            while (q < hn) {
                const u8 *pair0 = p;
                i64 a, b;
                if (!plain(&a) || !plain(&b)) { p = pair0; break; }
                os->offsets.push_back({a, u64(b)});
                q++;
            }
            if (q < hn) {
                Lexer lx(Bytes{os->data.data(), os->data.size()}, size_t(p - os->data.data()));
                for (; q < hn; q++) {
                    Token ta = lx.next(), tb = lx.next();
                    if (ta.t != Tok::Int || tb.t != Tok::Int || tb.i < 0) break;
                    os->offsets.push_back({ta.i, u64(tb.i)});
                }
            }
        }
        os->ok = true;
        u64 q2 = trz ? tcpu() : 0;
        if (trz) c_off += q2 - q1;
        if (visit) (*visit)(w, nums[ix], *os);
        if (trz) c_vis += tcpu() - q2;
        if (visit && os->data.capacity() <= (size_t(16) << 20)) tl_out = std::move(os->data);  // keep for the next stream
        else built[ix] = std::move(os);
    };
    // Each worker's input and (visit mode) output buffers, kept from stream to stream, freed with this call.
    struct alignas(64) Bufs { std::vector<u8> out, in; };
    std::vector<Bufs> bufs(nt);
    // Visit mode reads the compressed bytes with pread: faulting the mapping in and dropping it again per stream
    // (madvise) costs a TLB shootdown on every thread of the process each time.
    static const bool use_pread = getenv("PARROCHA_OBJSTM_MAP") == nullptr;
    // First pass: each worker also reads its streams' headers (fast_objstm_header) with pread, so nothing runs
    // serially before the inflates (2,219 headers parsed one by one took 27 ms in the infinito). The streams it
    // declines go through the general pass below (visit mode; a prefetch leaves them to load()).
    std::vector<size_t> rest;
    static const bool nofasthdr = getenv("PARROCHA_NOFASTOBJSTM") != nullptr;
    if (!visit && (!use_pread || nofasthdr)) return true;
    if (use_pread && !nofasthdr) {
        static const std::vector<FilterSpec> flate = [] { FilterSpec f; f.name = n_FlateDecode; return std::vector<FilterSpec>{f}; }();
        std::vector<std::vector<size_t>> declined(nt);
        std::atomic<size_t> next{0};
        auto work = [&](unsigned w) {
            std::vector<u8> &tl_out = bufs[w].out, &tl_in = bufs[w].in;
            for (size_t k; (k = next.fetch_add(1)) < nums.size();) {
                const u64 num = nums[k];
                const XEntry x = xref_[size_t(num)];
                u8 hb[1024];
                size_t data_rel;
                i64 hn = -1, hfirst = -1, len = -1;
                bool ok = x.type == 1;
                size_t got = ok ? file_.read_at(x.off, hb, sizeof hb) : 0;
                ok = ok && fast_objstm_header(Bytes{hb, got}, num, &data_rel, &hn, &hfirst, &len) &&
                     hn > 0 && hn < (1 << 24) && hfirst >= 0 && u64(len) < file().n;
                if (ok) {
                    // The data, then "endstream" right after /Length bytes (whitespace between): what
                    // parse_indirect_at checks before trusting /Length.
                    const u64 at = x.off + data_rel;
                    constexpr size_t M = 64;
                    tl_in.resize(size_t(len) + M);
                    size_t n = file_.read_at(at, tl_in.data(), tl_in.size());
                    ok = n == tl_in.size();
                    if (ok) {
                        const u8 *p = tl_in.data() + len, *e = tl_in.data() + n;
                        while (p < e && kCharClass.t[*p] == 1) p++;
                        ok = e - p > 9 && memcmp(p, "endstream", 9) == 0 && kCharClass.t[p[9]] != 0;
                    }
                }
                if (!ok) { declined[w].push_back(k); continue; }
                finish(w, k, Bytes{tl_in.data(), size_t(len)}, flate, hn, hfirst, tl_out);
            }
        };
        run_workers(nt, work);
        for (auto &v : declined) rest.insert(rest.end(), v.begin(), v.end());
        std::sort(rest.begin(), rest.end());
        if (trz) fprintf(stderr, "objstms: fast pass done at %.3fs, %zu streams left for the general pass\n", clk() - tq0, rest.size());
    } else {
        rest.resize(nums.size());
        for (size_t k = 0; k < nums.size(); k++) rest[k] = k;
    }
    if (!rest.empty() && visit) {
        // Parse the stream headers sequentially (they need the object store), inflate in parallel.
        struct Job { size_t ix; Obj so; std::vector<FilterSpec> specs; i64 hn = -1, hfirst = -1; };
        std::vector<Job> jobs;
        jobs.reserve(rest.size());
        for (size_t k : rest) {
            auto so = load(i64(nums[k]));
            if (!so || !so->is(Kind::Stream)) continue;
            auto sp = filter_specs(*so);
            if (!sp) continue;
            Obj n = st_.get(*so, n_N_), first = st_.get(*so, n_First);
            if (!(n.is(Kind::Int) && first.is(Kind::Int) && n.i > 0 && first.i >= 0 && n.i < (1 << 24))) continue;
            jobs.push_back({k, *so, std::move(*sp), n.i, first.i});
        }
        if (trz) fprintf(stderr, "objstms: headers parsed at %.3fs\n", clk() - tq0);
        // Reading the stream headers faulted in pages (and their neighbours) all over the file: drop them.
        if (visit) file_.release(0, file().n);
        std::atomic<size_t> next{0};
        Bytes f = file();
        auto work = [&](unsigned w) {
            std::vector<u8> &tl_out = bufs[w].out;  // visit mode: each stream is dropped after its visit
            std::vector<u8> &tl_in = bufs[w].in;
            for (size_t k; (k = next.fetch_add(1)) < jobs.size();) {
                Job &jb = jobs[k];
                const StreamInfo &si = st_.stream(jb.so);
                Bytes src_in = f.sub(size_t(si.offset), size_t(si.length));
                bool pread_ok = false;
                if (visit && use_pread && src_in.n == size_t(si.length)) {
                    tl_in.resize(src_in.n);
                    pread_ok = file_.read_at(u64(si.offset), tl_in.data(), tl_in.size()) == tl_in.size();
                    if (pread_ok) src_in = Bytes{tl_in.data(), tl_in.size()};
                }
                finish(w, jb.ix, src_in, jb.specs, jb.hn, jb.hfirst, tl_out);
                if (visit && !pread_ok) file_.release(si.offset, si.length, true);
            }
        };
        run_workers(nt, work);
    }
    if (trz) fprintf(stderr, "objstms: decoded+visited at %.3fs (CPU seconds over all threads: inflate %.3f, offsets %.3f, visit %.3f; %.1f MB out)\n",
                     clk() - tq0, c_inf / 1e9, c_off / 1e9, c_vis / 1e9, b_out / 1e6);
    objstms_.reserve(objstms_.size() + nums.size());
    for (size_t k = 0; k < nums.size(); k++)
        if (built[k]) objstms_.emplace(nums[k], std::move(built[k]));
    return true;
}

// ------------------------------------------------------------------------------------------ streams

Result<std::vector<FilterSpec>> Document::filter_specs(const Obj &so) {
    if (!so.is(Kind::Stream) && !so.is(Kind::Dict)) return fail(Err::Syntax, "not a stream");
    TRY(filt, get(so, n_Filter));
    TRY(parms, get(so, n_DecodeParms));
    std::vector<Obj> filters, params;
    if (filt.is(Kind::Name)) {
        filters.push_back(filt);
        params.push_back(parms);
    } else if (filt.is(Kind::Array)) {
        auto fa = st_.array(filt);
        filters.assign(fa.begin(), fa.end());
        params.assign(filters.size(), Obj::null());
        if (parms.is(Kind::Array)) {
            auto pa = st_.array(parms);
            for (size_t i = 0; i < pa.size() && i < params.size(); i++) params[i] = pa[i];
        }
    }
    if (filters.size() > 16) return fail(Err::Budget, "too many filters");
    std::vector<FilterSpec> specs;
    for (size_t i = 0; i < filters.size(); i++) {
        TRY(fo, resolve(filters[i]));
        TRY(po, resolve(params[i]));
        if (!fo.is(Kind::Name)) return fail(Err::Syntax, "filter is not a name");
        FilterSpec f;
        f.name = fo.a == n_Fl ? u32(n_FlateDecode) : fo.a == n_AHx ? u32(n_ASCIIHexDecode) : fo.a == n_A85 ? u32(n_ASCII85Decode)
               : fo.a == n_RL ? u32(n_RunLengthDecode) : fo.a == n_LZW ? u32(n_LZWDecode)
               : fo.a == n_CCF ? u32(n_CCITTFaxDecode) : fo.a == n_DCT ? u32(n_DCTDecode) : fo.a;
        if (po.is(Kind::Dict)) {
            auto ival = [&](u32 k, int d) { Obj v = st_.get(po, k); return v.is(Kind::Int) ? int(v.i) : d; };
            f.predictor = ival(n_Predictor, 1);
            f.colors = ival(n_Colors, 1);
            f.bpc = ival(n_BitsPerComponent, 8);
            f.columns = ival(n_Columns, 1);
            f.early = ival(n_EarlyChange, 1);
            auto bval = [&](u32 k, bool d) { Obj v = st_.get(po, k); return v.is(Kind::Bool) ? v.i != 0 : d; };
            f.k = ival(n_K, 0);
            f.ccols = ival(n_Columns, 1728);
            f.rows = ival(n_Rows, 0);
            f.black_is_1 = bval(n_BlackIs1, false);
            f.byte_align = bval(n_EncodedByteAlign, false);
            f.eob = bval(n_EndOfBlock, true);
            f.eol = bval(n_EndOfLine, false);
            f.color_transform = ival(n_ColorTransform, -1);
            if (f.name == n_JBIG2Decode) {
                // The globals stream is decoded here (decode_filters has no document). A globals stream that is
                // itself JBIG2 coded would recurse: only one level is followed.
                thread_local int depth = 0;
                Obj gv = st_.get(po, n_JBIG2Globals);
                if (depth == 0 && !gv.is(Kind::Null)) {
                    depth++;
                    auto g = resolve(gv);
                    if (g && g->is(Kind::Stream))
                        if (auto gd = stream_data(*g, u64(64) << 20))
                            f.jbig2_globals = std::make_shared<const std::vector<u8>>(std::move(*gd));
                    depth--;
                }
            }
        }
        specs.push_back(f);
    }
    return specs;
}

// Simple filters (ISO 32000 §7.4.2–7.4.5). Each stops at its end-of-data marker; output capped at max_out.
static Result<bool> ascii_hex(Bytes in, std::vector<u8> &o, u64 max_out) {
    int hi = -1;
    for (size_t i = 0; i < in.n; i++) {
        u8 c = in[i];
        if (c == '>') break;
        int v = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
        if (v < 0) continue;  // white space (and junk) ignored
        if (hi < 0) hi = v;
        else { o.push_back(u8(hi << 4 | v)); hi = -1; if (o.size() > max_out) return fail(Err::Budget, "AHx budget"); }
    }
    if (hi >= 0) o.push_back(u8(hi << 4));
    return true;
}

static Result<bool> ascii85(Bytes in, std::vector<u8> &o, u64 max_out) {
    u32 acc = 0;
    int n = 0;
    for (size_t i = 0; i < in.n; i++) {
        u8 c = in[i];
        if (c == '~') break;
        if (c == 'z' && n == 0) { o.insert(o.end(), 4, u8(0)); continue; }
        if (c < '!' || c > 'u') continue;
        acc = acc * 85 + u32(c - '!');
        if (++n == 5) {
            for (int k = 3; k >= 0; k--) o.push_back(u8(acc >> (8 * k)));
            acc = 0;
            n = 0;
        }
        if (o.size() > max_out) return fail(Err::Budget, "A85 budget");
    }
    if (n > 1) {
        for (int k = n; k < 5; k++) acc = acc * 85 + 84;
        for (int k = 0; k < n - 1; k++) o.push_back(u8(acc >> (8 * (3 - k))));
    }
    return true;
}

static Result<bool> run_length(Bytes in, std::vector<u8> &o, u64 max_out) {
    size_t i = 0;
    while (i < in.n) {
        int len = in[i++];
        if (len == 128) break;
        if (len < 128) {
            size_t k = std::min(size_t(len) + 1, in.n - i);
            o.insert(o.end(), in.p + i, in.p + i + k);
            i += k;
        } else if (i < in.n) {
            o.insert(o.end(), size_t(257 - len), in[i++]);
        }
        if (o.size() > max_out) return fail(Err::Budget, "RL budget");
    }
    return true;
}

static Result<bool> lzw(Bytes in, std::vector<u8> &o, u64 max_out, int early) {
    std::vector<u16> prefix(4096);
    std::vector<u8> suffix(4096), first(4096);
    std::vector<u16> len(4096);
    for (int i = 0; i < 256; i++) { suffix[size_t(i)] = u8(i); first[size_t(i)] = u8(i); len[size_t(i)] = 1; prefix[size_t(i)] = 0xFFFF; }
    int next = 258, width = 9, prev = -1;
    u64 bitbuf = 0;
    int nbits = 0;
    size_t pos = 0;
    auto emit = [&](int code) {
        size_t L = len[size_t(code)], at = o.size();
        o.resize(at + L);
        for (int c = code; c != 0xFFFF && L > 0; c = prefix[size_t(c)]) o[at + --L] = suffix[size_t(c)];
    };
    for (;;) {
        while (nbits < width && pos < in.n) { bitbuf = bitbuf << 8 | in[pos++]; nbits += 8; }
        if (nbits < width) break;
        int code = int((bitbuf >> (nbits - width)) & ((1u << width) - 1));
        nbits -= width;
        if (code == 256) { next = 258; width = 9; prev = -1; continue; }
        if (code == 257) break;
        if (prev < 0) {
            if (code > 255) return fail(Err::Corrupt, "LZW: bad first code");
            emit(code);
            prev = code;
            continue;
        }
        if (code > next || code > 4095) return fail(Err::Corrupt, "LZW: bad code");
        if (next < 4096) {
            int fc = code < next ? first[size_t(code)] : first[size_t(prev)];
            prefix[size_t(next)] = u16(prev);
            suffix[size_t(next)] = u8(fc);
            first[size_t(next)] = first[size_t(prev)];
            len[size_t(next)] = u16(len[size_t(prev)] + 1);
            next++;
        }
        emit(code);
        prev = code;
        if (next + early >= (1 << width) && width < 12) width++;
        if (o.size() > max_out) return fail(Err::Budget, "LZW budget");
    }
    return true;
}

// Pure: touches no document state, so it can run on any thread.
Result<std::vector<u8>> decode_filters(Bytes raw, const std::vector<FilterSpec> &specs, u64 max_out, bool partial,
                                      std::vector<u8> *reuse) {
    std::vector<u8> buf;
    Bytes cur = raw;
    bool owned = false;
    for (const FilterSpec &f : specs) {
        if (f.name == n_FlateDecode) {
            auto r = inflate(cur, max_out, 0, nullptr, owned ? nullptr : reuse);
            if (r.capped && !partial) return fail(Err::Budget, "decoded stream exceeds the budget");
            if (!r.complete && r.out.empty()) return fail(Err::Corrupt, "broken Flate data");
            buf = std::move(r.out);
            if (f.predictor > 1) TRYV(unpredict(buf, f.predictor, f.colors, f.bpc, f.columns));
        } else if (f.name == n_ASCIIHexDecode || f.name == n_ASCII85Decode || f.name == n_RunLengthDecode ||
                   f.name == n_LZWDecode) {
            std::vector<u8> o;
            Result<bool> r = f.name == n_ASCIIHexDecode ? ascii_hex(cur, o, max_out)
                           : f.name == n_ASCII85Decode  ? ascii85(cur, o, max_out)
                           : f.name == n_RunLengthDecode ? run_length(cur, o, max_out)
                                                         : lzw(cur, o, max_out, f.early);
            if (!r) return std::unexpected(r.error());
            buf = std::move(o);
            if (f.name == n_LZWDecode && f.predictor > 1) TRYV(unpredict(buf, f.predictor, f.colors, f.bpc, f.columns));
        } else if (f.name == n_CCITTFaxDecode) {
            CcittParams cp;
            cp.k = f.k;
            cp.columns = f.ccols;
            cp.rows = f.rows;
            cp.black_is_1 = f.black_is_1;
            cp.encoded_byte_align = f.byte_align;
            cp.end_of_block = f.eob;
            cp.end_of_line = f.eol;
            TRY(o, ccitt_decode(cur, cp, max_out));
            buf = std::move(o);
        } else if (f.name == n_DCTDecode) {
            TRY(o, dct_decode(cur, max_out, nullptr, nullptr, nullptr, f.color_transform));
            buf = std::move(o);
        } else if (f.name == n_JPXDecode) {
            TRY(o, jpx_decode(cur, max_out));
            buf = std::move(o);
        } else if (f.name == n_JBIG2Decode) {
            const Bytes g = f.jbig2_globals ? Bytes{f.jbig2_globals->data(), f.jbig2_globals->size()} : Bytes{};
            TRY(o, jbig2_decode(cur, g, max_out));
            buf = std::move(o);
        } else {
            return fail(Err::Unsupported, "stream filter not supported yet");
        }
        cur = Bytes{buf.data(), buf.size()};
        owned = true;
    }
    if (!owned) buf.assign(raw.p, raw.p + raw.n);
    return buf;
}

Result<std::vector<u8>> Document::stream_data(const Obj &so, u64 max_out, bool partial) {
    TRY(specs, filter_specs(so));
    return stream_data_with(so, specs, max_out, partial);
}

Result<std::vector<u8>> Document::jpx_source(const Obj &so, u64 max_out) {
    TRY(specs, filter_specs(so));
    if (specs.empty() || specs.back().name != n_JPXDecode) return fail(Err::Missing, "not a JPXDecode stream");
    specs.pop_back();
    return stream_data_with(so, specs, max_out, false);
}

Result<std::vector<u8>> Document::stream_data_with(const Obj &so, const std::vector<FilterSpec> &specs, u64 max_out, bool partial) {
    if (max_out == 0) max_out = budget_.max_bytes;
    const StreamInfo &si = st_.stream(so);
    Bytes raw = file().sub(size_t(si.offset), size_t(si.length));
    if (crypt_.stm != Crypt::None) {
        std::pair<i64, u32> owner{-1, 0};
        {
            std::lock_guard<std::mutex> lk(owner_mu_);
            if (auto it = stream_owner_.find(si.offset); it != stream_owner_.end()) owner = it->second;
        }
        Obj ty = st_.get(so, n_Type);
        const bool meta = ty.is(Kind::Name) && st_.name_str(ty.a) == "Metadata" && !crypt_.encrypt_metadata;
        if (owner.first >= 0 && !(ty.is(Kind::Name) && ty.a == n_XRef) && !meta) {
            auto d = crypt_.decrypt(owner.first, owner.second, crypt_.stm, raw.p, raw.n);
            return decode_filters(Bytes{d.data(), d.size()}, specs, max_out, partial);
        }
    }
    return decode_filters(raw, specs, max_out, partial);
}

std::shared_ptr<const std::vector<u8>> Document::stream_data_shared(const Obj &so) {
    static const bool off = getenv("PARROCHA_NOFORMCACHE") != nullptr;
    const u64 key = st_.stream(so).offset;
    if (!off) {
        std::lock_guard<std::mutex> lk(shared_mu_);
        if (auto it = shared_streams_.find(key); it != shared_streams_.end()) return it->second;
    }
    auto r = stream_data(so);
    if (!r) return nullptr;
    auto p = std::make_shared<const std::vector<u8>>(std::move(*r));
    constexpr size_t ONE = size_t(4) << 20, ALL = size_t(64) << 20;
    if (!off && p->size() <= ONE) {
        std::lock_guard<std::mutex> lk(shared_mu_);
        if (shared_bytes_ + p->size() <= ALL && shared_streams_.emplace(key, p).second) shared_bytes_ += p->size();
    }
    return p;
}

// ------------------------------------------------------------------------------------------ pages

Result<bool> Document::init_pages() {
    TRY(root, get(trailer_, n_Root));
    if (!root.is(Kind::Dict)) return fail(Err::Missing, "no document catalog");
    root_ = root;
    TRY(pages, get(root, n_Pages));
    if (!pages.is(Kind::Dict)) return fail(Err::Missing, "no page tree");
    pages_root_ = st_.get(root, n_Pages);
    // A catalog whose /Pages names a page instead of the tree: the page's /Parent, when that is a tree node.
    if (Obj ty = st_.get(pages, n_Type); ty.is(Kind::Name) && ty.a == n_Page && !st_.get(pages, n_Kids).is(Kind::Array)) {
        const Obj pref = st_.get(pages, n_Parent);
        TRY(par, resolve(pref));
        if (pref.is(Kind::Ref) && par.is(Kind::Dict) && st_.get(par, n_Kids).is(Kind::Array)) {
            pages = par;
            pages_root_ = pref;
        }
    }
    TRY(cnt, get(pages, n_Count));
    page_count_ = cnt.is(Kind::Int) && cnt.i >= 0 && u64(cnt.i) <= budget_.max_tree_nodes ? cnt.i : 0;
    return true;
}

// A page box: four numbers, each possibly an indirect reference. Left unchanged when malformed or empty (zero
// width or height), as the mature readers do (an empty MediaBox falls back to the default Letter size).
void Document::read_box(const Obj &arr, double box[4]) {
    if (!arr.is(Kind::Array) || arr.a != 4) return;
    auto s = st_.array(arr);
    const Obj a4[4] = {s[0], s[1], s[2], s[3]};  // resolving below may move the store's arrays
    double v[4];
    for (int i = 0; i < 4; i++) {
        Obj x = a4[i];
        if (x.is(Kind::Ref)) {
            auto r = resolve(x);
            if (!r) return;
            x = *r;
        }
        if (!x.is_num()) return;
        v[i] = x.num();
        if (!std::isfinite(v[i])) return;
    }
    double x0 = v[0], y0 = v[1], x1 = v[2], y1 = v[3];
    if (x0 == x1 || y0 == y1) return;
    box[0] = std::min(x0, x1);
    box[1] = std::min(y0, y1);
    box[2] = std::max(x0, x1);
    box[3] = std::max(y0, y1);
}

// Where an object's bytes live (file or decoded object stream), positioned at its value.
Result<Bytes> Document::object_bytes(i64 num, size_t *pos) {
    if (num < 0 || u64(num) >= xref_.size()) return fail(Err::Range, "object number out of range");
    const XEntry &e = xref_[size_t(num)];
    if (e.type == 1) {
        Lexer lx(file(), size_t(e.off));
        Token a = lx.next(), b = lx.next(), c = lx.next();
        if (a.t != Tok::Int || a.i != num || b.t != Tok::Int || !kw(c, "obj")) return fail(Err::Syntax, "bad object header");
        *pos = lx.pos();
        return file();
    }
    if (e.type == 2) {
        auto it = objstms_.find(e.off);
        if (it == objstms_.end()) {
            TRYV(load_from_objstm(e.off, e.idx, num));  // decodes and registers the stream
            it = objstms_.find(e.off);
            if (it == objstms_.end()) return fail(Err::Missing, "object stream unavailable");
        }
        ObjStm &os = *it->second;
        size_t k = e.idx;
        if (k >= os.offsets.size() || os.offsets[k].first != num) return fail(Err::Missing, "object stream index mismatch");
        u64 at;
        if (!add_ok(os.first, os.offsets[k].second, &at) || at >= os.data.size()) return fail(Err::Range, "bad offset");
        *pos = size_t(at);
        return Bytes{os.data.data(), os.data.size()};
    }
    return fail(Err::Missing, "free object");
}

// Skips one value (refs included) without building objects. Depth-bounded.
static bool skip_value(Lexer &lx, const Token &t) {
    if (t.t == Tok::ArrayOpen || t.t == Tok::DictOpen) {
        u32 depth = 1;
        while (depth) {
            Token n = lx.next();
            if (n.t == Tok::End) return false;
            if (n.t == Tok::ArrayOpen || n.t == Tok::DictOpen) { if (++depth > 256) return false; }
            else if (n.t == Tok::ArrayClose || n.t == Tok::DictClose) depth--;
        }
        return true;
    }
    if (t.t == Tok::Int) {
        size_t save = lx.pos();
        Token g = lx.next(), r = lx.next();
        if (!(g.t == Tok::Int && r.t == Tok::Keyword && r.text.n == 1 && r.text.p[0] == 'R')) lx.seek(save);
        return true;
    }
    return t.t != Tok::End && t.t != Tok::Bad && t.t != Tok::ArrayClose && t.t != Tok::DictClose;
}

// Reads what the page walk needs from a page-tree dict at `pos` without building objects. Pure (thread-safe).
// Returns false when the dict is unusual (indirect /Kids or /Count, odd syntax); callers then fully parse.
// Byte scanner for the common shape of page-tree dicts: plain names, integers, references, reals, true/false/
// null, nested << >> and [ ]. Returns 1 with *ni filled exactly as the lexer path would, or -1 (anything else:
// strings, '#' escapes, comments, odd tokens) to let the lexer path decide.
// Byte classes for the scanners below: bit 0 whitespace (as the lexer's, NUL included), bit 1 delimiter.
struct PeekClass {
    u8 c[256] = {};
    constexpr PeekClass() {
        for (u8 w : {u8(' '), u8('\n'), u8('\r'), u8('\t'), u8('\f'), u8(0)}) c[w] |= 1;
        for (u8 d : {u8('('), u8(')'), u8('<'), u8('>'), u8('['), u8(']'), u8('{'), u8('}'), u8('/'), u8('%')}) c[d] |= 2;
    }
};
static constexpr PeekClass kPeek{};

// Name characters end at whitespace, a delimiter or '#' (bit 2: the scanners bail on escapes).
struct NameStop {
    u8 c[256] = {};
    constexpr NameStop() {
        for (int i = 0; i < 256; i++) c[i] = kPeek.c[i];
        c[u8('#')] |= 4;
    }
};
static constexpr NameStop kNameStop{};



// Token boundaries of a 128-byte window as bit masks, so fast_peek's scans (whitespace runs, names, digit runs)
// are a count of trailing zeros instead of a loop per byte whose exit mispredicts at every token: a page-tree
// node is ~25 tokens in random order and spacing. Outside the window (or without AVX2) the scans run bytewise.
// Bit i is byte base[i]: nws, not whitespace; stop, whitespace, delimiter or '#' (kNameStop); ndig, not a digit.
struct PeekMasks {
    static constexpr size_t W = 128;
    const u8 *base = nullptr;
    size_t n = 0;  // 0: no window
    u64 nws[2], stop[2], ndig[2];
    void init(const u8 *p, const u8 *e) {
#if defined(__AVX2__)
        if (e - p < ptrdiff_t(W + 8)) return;  // +8: swar_digits may read past a run near the end
        // Nibble tables: a byte is whitespace or a delimiter when lo[low nibble] & hi[high nibble] != 0. Bits:
        // 1 whitespace 0x00 0x09 0x0A 0x0C 0x0D; 2 space; 4 # % ( ) /; 8 < >; 16 [ ] { }. Bytes >= 0x80 index
        // hi with 8..15: 0.
        const __m256i lo_t = _mm256_setr_epi8(1 | 2, 0, 0, 4, 0, 4, 0, 0, 4, 1 | 4, 1, 16, 1 | 8, 1 | 16, 8, 4,
                                              1 | 2, 0, 0, 4, 0, 4, 0, 0, 4, 1 | 4, 1, 16, 1 | 8, 1 | 16, 8, 4);
        const __m256i hi_t = _mm256_setr_epi8(1, 0, 2 | 4, 8, 0, 16, 0, 16, 0, 0, 0, 0, 0, 0, 0, 0,
                                              1, 0, 2 | 4, 8, 0, 16, 0, 16, 0, 0, 0, 0, 0, 0, 0, 0);
        const __m256i m4 = _mm256_set1_epi8(0x0F), wsb = _mm256_set1_epi8(1 | 2), z = _mm256_setzero_si256();
        const __m256i c0 = _mm256_set1_epi8('0'), c9 = _mm256_set1_epi8(9);
        for (int b = 0; b < 4; b++) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p + 32 * b));
            const __m256i cls = _mm256_and_si256(_mm256_shuffle_epi8(lo_t, _mm256_and_si256(v, m4)),
                                                 _mm256_shuffle_epi8(hi_t, _mm256_and_si256(_mm256_srli_epi16(v, 4), m4)));
            const u64 s = u32(~_mm256_movemask_epi8(_mm256_cmpeq_epi8(cls, z)));
            const u64 w = u32(_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_and_si256(cls, wsb), z)));
            const __m256i d = _mm256_sub_epi8(v, c0);
            const u64 g = u32(~_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_min_epu8(d, c9), d)));
            const int sh = 32 * (b & 1);
            if (sh == 0) stop[b >> 1] = s, nws[b >> 1] = w, ndig[b >> 1] = g;
            else stop[b >> 1] |= s << 32, nws[b >> 1] |= w << 32, ndig[b >> 1] |= g << 32;
        }
        base = p;
        n = W;
#else
        (void)p; (void)e;
#endif
    }
    // First position >= p (in the window) whose bit is set in m; nullptr when there is none in the window.
    const u8 *next(const u64 *m, const u8 *p) const {
        size_t i = size_t(p - base);
        if (i < 64) {
            if (u64 x = m[0] >> i) return p + std::countr_zero(x);
            i = 64;
        }
        if (i < W) {
            if (u64 x = m[1] >> (i - 64)) return base + i + std::countr_zero(x);
        }
        return nullptr;
    }
    bool in(const u8 *p) const { return n && size_t(p - base) < n; }
};

static int fast_peek(Bytes src, size_t pos, NodeInfo *ni, bool masks = true) {
    const u8 *p = src.p + pos, *e = src.p + src.n;
    static const bool nomask = getenv("PARROCHA_NOPEEKMASK") != nullptr;
    PeekMasks mk;
    if (masks && !nomask) mk.init(p, e);
    // Each scan: the window's answer when it has one, else bytewise from where the window ends.
    auto run = [&](const u8 *q, const u64 *m, auto &&more) -> const u8 * {
        if (mk.in(q)) {
            if (const u8 *r = mk.next(m, q)) return r;
            q = mk.base + mk.n;
        }
        while (q < e && more(*q)) q++;
        return q;
    };
    auto ws = [](u8 c) { return (kPeek.c[c] & 1) != 0; };
    auto skip_ws = [&] { p = run(p, mk.nws, ws); };
    // A name after '/': regular characters up to whitespace or a delimiter. '#' → bail.
    auto name = [&](std::string_view *out) -> bool {
        const u8 *s0 = ++p;
        p = run(p, mk.stop, [](u8 c) { return !kNameStop.c[c]; });
        if (p < e && *p == '#') return false;
        *out = std::string_view(reinterpret_cast<const char *>(s0), size_t(p - s0));
        return true;
    };
    // Plain integer: optional '-', 1..18 digits, then whitespace or a delimiter. Anything else → false.
    auto integer = [&](i64 *v) -> bool {
        const u8 *q = p;
        bool neg = q < e && *q == '-';
        if (neg) q++;
        const u8 *d0 = q;
        q = run(q, mk.ndig, [](u8 c) { return c >= '0' && c <= '9'; });
        const size_t nd = size_t(q - d0);
        if (q == d0 || nd > 18 || (q < e && !kPeek.c[*q])) return false;
        i64 x;
        if (e - d0 >= 8 && nd <= 16)
            x = nd <= 8 ? i64(swar_digits(d0, nd)) : i64(swar_digits(d0, nd - 8)) * 100000000 + i64(swar_digits(d0 + nd - 8, 8));
        else { x = 0; for (const u8 *t = d0; t < q; t++) x = x * 10 + (*t - '0'); }
        *v = neg ? -x : x;
        p = q;
        return true;
    };
    // Number token (integer or real) for skipping: [+-]? digits [. digits] | [+-]? . digits.
    auto number = [&]() -> bool {
        const u8 *q = p;
        if (q < e && (*q == '-' || *q == '+')) q++;
        bool dig = false;
        while (q < e && *q >= '0' && *q <= '9') { q++; dig = true; }
        if (q < e && *q == '.') { q++; while (q < e && *q >= '0' && *q <= '9') { q++; dig = true; } }
        if (!dig || (q < e && !kPeek.c[*q])) return false;
        p = q;
        return true;
    };
    auto word = [&](std::string_view w) -> bool {
        if (size_t(e - p) < w.size() || memcmp(p, w.data(), w.size()) != 0) return false;
        const u8 *q = p + w.size();
        if (q < e && !kPeek.c[*q]) return false;
        p = q;
        return true;
    };
    // Skips one value (nested containers by depth); only the token kinds above.
    auto skip = [&]() -> bool {
        int depth = 0;
        do {
            skip_ws();
            if (p >= e) return false;
            u8 c = *p;
            if (c == '/') { std::string_view n; if (!name(&n)) return false; }
            else if (c == '<' && p + 1 < e && p[1] == '<') { p += 2; depth++; }
            else if (c == '>' && p + 1 < e && p[1] == '>') { if (!depth) return false; p += 2; depth--; }
            else if (c == '[') { p++; depth++; }
            else if (c == ']') { if (!depth) return false; p++; depth--; }
            else if ((c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.') {
                i64 v;
                const u8 *t0 = p;
                if (integer(&v)) {
                    if (depth == 0) {  // as the lexer: "n g R" after an integer is one value
                        const u8 *q = p;
                        skip_ws();
                        i64 g;
                        if (p < e && *p >= '0' && *p <= '9' && integer(&g)) {
                            skip_ws();
                            if (!word("R")) p = q;
                        } else {
                            p = q;
                        }
                    }
                } else {
                    if (!number()) return false;
                    if (!memchr(t0, '.', size_t(p - t0))) return false;  // integer-like but not plain: lexer decides
                }
            }
            else if (!word("R") && !word("true") && !word("false") && !word("null")) return false;
        } while (depth > 0);
        return true;
    };
    skip_ws();
    if (e - p < 2 || p[0] != '<' || p[1] != '<') return -1;
    p += 2;
    ni->reset();
    for (;;) {
        skip_ws();
        if (p >= e) return -1;
        if (*p == '>') {
            if (p + 1 < e && p[1] == '>') return 1;
            return -1;
        }
        if (*p != '/') return -1;
        std::string_view key;
        if (!name(&key)) return -1;
        skip_ws();
        if (p >= e) return -1;
        // Keys told apart by length first (one well-predicted branch instead of a chain of compares).
        enum { kOther, kType, kCount, kKids, kMedia, kCrop, kRotate, kRes } kk = kOther;
        const u8 *kp = reinterpret_cast<const u8 *>(key.data());
        switch (key.size()) {
        case 4: kk = load4(kp) == word4("Type") ? kType : load4(kp) == word4("Kids") ? kKids : kOther; break;
        case 5: if (key == "Count") kk = kCount; break;
        case 6: if (key == "Rotate") kk = kRotate; break;
        case 7: if (key == "CropBox") kk = kCrop; break;
        case 8: if (load8(kp) == load8(reinterpret_cast<const u8 *>("MediaBox"))) kk = kMedia; break;
        case 9: if (key == "Resources") kk = kRes; break;
        default: break;
        }
        if (kk == kType) {
            std::string_view v;
            if (*p != '/' || !name(&v)) return -1;
            ni->typed_page = v.size() == 4 && load4(reinterpret_cast<const u8 *>(v.data())) == word4("Page");
            ni->typed_pages = v == "Pages";
        } else if (kk == kCount) {
            if (!integer(&ni->count)) return -1;
        } else if (kk == kKids) {
            if (*p != '[') return -1;
            p++;
            ni->has_kids = true;
            ni->kids.clear();
            for (;;) {
                skip_ws();
                if (p < e && *p == ']') { p++; break; }
                i64 a, g;
                if (!integer(&a)) return -1;
                skip_ws();
                if (!integer(&g)) return -1;
                skip_ws();
                if (!word("R") || g < 0 || g > i64(UINT32_MAX)) return -1;
                ni->kids.push_back(Obj::ref(a, u32(g)));
                if (ni->kids.size() > (1u << 20)) return -1;
            }
        } else {
            if (kk == kMedia) ni->has_attr |= 1;
            else if (kk == kCrop) ni->has_attr |= 2;
            else if (kk == kRotate) ni->has_attr |= 4;
            else if (kk == kRes) ni->has_attr |= 8;
            if (!skip()) return -1;
        }
    }
}

// The tree index's prefilter for one object's bytes b[0, len) (b[len, avail) may be read too, never trusted).
// Bits: Typed, a "/Type" name start; Full, a "/Kids" name start or a '#' anywhere (names may be escaped); NotPlain,
// a '%' or '(' anywhere or a name starting "/Medi", "/Crop", "/Rota" or "/Reso" (the inheritable attributes'
// first four letters: wider than the names themselves, so only ever more objects are parsed). A name counts
// when its four letters lie within the object. Branch-free per name: a typical object has four or five, and
// which ones follow which is random.
enum : unsigned { kClsTyped = 1, kClsFull = 2, kClsNotPlain = 4 };
static unsigned classify_obj(const u8 *b, size_t len, size_t avail) {
    unsigned typed = 0, full = 0, np = 0;
    auto at_name = [&](const u8 *n) {  // n: the four bytes after a '/'
        const u32 w = load4(n);
        typed |= w == word4("Type");
        full |= w == word4("Kids");
        np |= (w == word4("Medi")) | (w == word4("Crop")) | (w == word4("Rota")) | (w == word4("Reso"));
    };
    size_t k = 0;
#if defined(__AVX2__)
    const __m256i vs = _mm256_set1_epi8('/'), vh = _mm256_set1_epi8('#'), vp = _mm256_set1_epi8('%'), vo = _mm256_set1_epi8('(');
    // 32 bytes a block while the block and the 4 bytes after it are readable; lanes past the object are masked.
    for (; k < len && k + 36 <= avail; k += 32) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + k));
        u32 ms = u32(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vs)));
        const u32 mh = u32(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vh)));
        const u32 mp = u32(_mm256_movemask_epi8(_mm256_or_si256(_mm256_cmpeq_epi8(v, vp), _mm256_cmpeq_epi8(v, vo))));
        const size_t r = len - k;  // object bytes from this block on
        const u32 valid = r >= 32 ? ~u32(0) : (u32(1) << r) - 1;
        const u32 named = r >= 36 ? ~u32(0) : r >= 5 ? (u32(1) << (r - 4)) - 1 : 0;  // '/' at j with j + 5 <= r
        full |= (mh & valid) != 0;
        np |= (mp & valid) != 0;
        for (ms &= named; ms; ms &= ms - 1) at_name(b + k + size_t(std::countr_zero(ms)) + 1);
    }
#endif
    for (; k < len; k++) {
        const u8 c = b[k];
        full |= c == '#';
        np |= (c == '%') | (c == '(');
        if (c == '/' && k + 5 <= len) at_name(b + k + 1);
    }
    return (typed ? unsigned(kClsTyped) : 0u) | (full ? unsigned(kClsFull) : 0u) | (np ? unsigned(kClsNotPlain) : 0u);
}

int test_fast_peek(Bytes src, size_t pos, NodeInfo *ni, bool masks) { return fast_peek(src, pos, ni, masks); }
unsigned test_classify_obj(const u8 *b, size_t len, size_t avail) { return classify_obj(b, len, avail); }

static bool peek_dict(Bytes src, size_t pos, NodeInfo *ni) {
    static const bool noscan = getenv("PARROCHA_NOFASTPEEK") != nullptr;
    if (!noscan) {
        int r = fast_peek(src, pos, ni);
        if (r >= 0) return r;
    }
    Lexer lx(src, pos);
    if (lx.next().t != Tok::DictOpen) return false;
    ni->reset();
    for (;;) {
        Token k = lx.next();
        if (k.t == Tok::DictClose) break;
        if (k.t != Tok::Name) return false;
        auto key = k.text.sv();
        Token v = lx.next();
        if (key == "Type") {
            if (v.t != Tok::Name) return false;
            ni->typed_page = v.text.sv() == "Page";
            ni->typed_pages = v.text.sv() == "Pages";
        } else if (key == "Count") {
            if (v.t != Tok::Int) return false;
            ni->count = v.i;
        } else if (key == "Kids") {
            if (v.t != Tok::ArrayOpen) return false;
            ni->has_kids = true;
            ni->kids.clear();
            for (;;) {
                Token a = lx.next();
                if (a.t == Tok::ArrayClose) break;
                Token g = lx.next(), r = lx.next();
                if (a.t != Tok::Int || g.t != Tok::Int || !(r.t == Tok::Keyword && r.text.sv() == "R")) return false;
                ni->kids.push_back(Obj::ref(a.i, u32(g.i)));
                if (ni->kids.size() > (1u << 20)) return false;
            }
            continue;
        } else {
            if (key == "MediaBox") ni->has_attr |= 1;
            else if (key == "CropBox") ni->has_attr |= 2;
            else if (key == "Rotate") ni->has_attr |= 4;
            else if (key == "Resources") ni->has_attr |= 8;
            if (!skip_value(lx, v)) return false;
        }
    }
    return true;
}

bool Document::peek_node(i64 num, NodeInfo *ni) {
    if (num < 0 || u64(num) >= state_.size()) return false;
    if (tree_index_ready_) {
        const TreeRec *tp = tree_rec(num);
        if (!tp) return false;
        const TreeRec &t = *tp;
        ni->reset();
        ni->has_kids = t.flags & TreeRec::HasKids;
        ni->typed_page = t.flags & TreeRec::TypedPage;
        ni->count = t.count;
        ni->has_attr = t.attrs;
        ni->kids.resize(t.nkids);
        for (u32 i = 0; i < t.nkids; i++) ni->kids[i] = tree_kid(t, i);
        return true;
    }
    if (state_[size_t(num)] == 2) return false;  // cached: the full path is cheap
    size_t pos;
    auto src = object_bytes(num, &pos);
    if (!src) return false;
    return peek_dict(*src, pos, ni);
}

// Builds a compact record for every page-tree dict in the file, in parallel over object streams.
// Exact: it only reads what a full parse would read; anything unusual is left to the full path.
static void rss_note(const char *what) {
    if (!getenv("PARROCHA_TRAZA")) return;
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return;
    char line[256];
    long anon = 0, file = 0;
    while (fgets(line, sizeof line, f)) {
        if (!strncmp(line, "RssAnon:", 8)) anon = atol(line + 8);
        if (!strncmp(line, "RssFile:", 8)) file = atol(line + 8);
    }
    fclose(f);
    fprintf(stderr, "rss %-28s anon %5ld MB  file %5ld MB\n", what, anon / 1024, file / 1024);
}

Result<bool> Document::build_tree_index() {
    if (tree_index_ready_) return true;
    double t_dec = now();
    tree_.set_huge(true);  // dense here: built only for large trees, read at random
    tree_.assign_zero(xref_.size());
    tree_leaf_.set_huge(true);
    tree_leaf_.assign_zero(xref_.size());
    static const bool nochain = getenv("PARROCHA_NOCHAIN") != nullptr;
    if (!nochain && page_count_ >= 4096 && page_count_ <= i64(xref_.size())) {
        chain_.set_huge(true);
        if (chain_.resize(size_t(page_count_))) chain_n_ = page_count_;  // lazily zeroed
    }
    // Work units: one per already-cached object stream, plus one per 64K in-file objects. Streams not yet
    // cached are indexed as they decode, and dropped.
    struct Unit { u64 stm; size_t lo, hi; };
    std::vector<Unit> units;
    for (auto &[num, os] : objstms_) if (os->ok) units.push_back({num, 0, 0});
    // In-file objects (one unit per 4096 xref entries) are scanned later, only if the walk needs them.
    static const bool eager_infile = getenv("PARROCHA_EAGERINFILE") != nullptr;
    if (eager_infile) {
        tree_infile_done_ = true;
        for (size_t lo = 0; lo < xref_.size(); lo += 4096) units.push_back({UINT64_MAX, lo, std::min(xref_.size(), lo + 4096)});
    }
    unsigned nt = std::max(1u, std::min(32u, cpu_count()));  // also decode_all_objstms' worker count
    tree_pools(nt);  // one kid pool per worker, each its own allocation (their sizes are written on every insert)
    std::atomic<size_t> next{0};
    constexpr unsigned PK = 8;
    struct alignas(64) Pending {  // per worker: chain slots to claim
        size_t depth[PK];
        ChainSlot slot[PK];
        unsigned n = 0;
    };
    std::vector<Pending> pend(nt);
    auto chain_flush = [&](unsigned w) {
        Pending &pd = pend[w];
        for (unsigned i = 0; i < pd.n; i++) chain_claim(pd.depth[i], pd.slot[i]);
        pd.n = 0;
    };
    auto record = [&](unsigned w, i64 num, Bytes src, size_t pos, NodeInfo &ni) -> bool {  // false: dict not peekable
        if (!peek_dict(src, pos, &ni)) return false;
        if (!ni.has_kids && !ni.typed_page && !ni.typed_pages) return true;  // not page-tree material
        TreeRec t;
        t.flags = TreeRec::Known | (ni.has_kids ? TreeRec::HasKids : 0) | (ni.typed_page ? TreeRec::TypedPage : 0);
        t.count = i32(std::clamp<i64>(ni.count, -1, INT32_MAX));  // negative: no count, as in the walk
        t.attrs = ni.has_attr;
        if (!store_kids(w, ni.kids, &t)) return true;
        tree_[size_t(num)] = t;  // object numbers are distinct across workers
        if (!ni.has_kids || ni.typed_page) tree_leaf_[size_t(num)] = 1;
        // The slot's line is fetched now and claimed a few nodes later (chain_flush): the compare-exchange
        // would otherwise wait for a cache miss at every node.
        Pending &pd = pend[w];
        if (chain_slot_for(num, ni, &pd.depth[pd.n], &pd.slot[pd.n])) {
            __builtin_prefetch(&chain_[pd.depth[pd.n]], 1);
            if (++pd.n == PK) chain_flush(w);
        }
        return true;
    };
    static const bool nofilter = getenv("PARROCHA_NOPEEKFILTER") != nullptr;
    static const bool nolite = getenv("PARROCHA_NOLITELEAF") != nullptr;
    auto index_stream = [&](unsigned w, u64 stm, const ObjStm &os, NodeInfo &ni) {
        Bytes src{os.data.data(), os.data.size()};
        static const bool nopf = getenv("PARROCHA_NOPREFETCH") != nullptr;
        // First the objects' bytes alone (in order through the stream), keeping the page-tree candidates; then
        // their xref and tree entries, which are scattered (fetched ahead): most objects never touch them.
        thread_local std::vector<std::pair<u32, bool>> cand;  // (offset table index, lite leaf)
        cand.clear();
        for (size_t i = 0; i < os.offsets.size(); i++) {
            auto [num, off] = os.offsets[i];
            if (num < 0 || u64(num) >= xref_.size()) continue;
            u64 at;
            if (!add_ok(os.first, off, &at) || at >= src.n) continue;
            // The object ends where the next one starts (or, if offsets are not ascending, at the stream's end: a
            // wider range only filters less).
            u64 end = src.n, nx;
            bool bounded = i + 1 == os.offsets.size();  // the range is exactly the object's
            if (i + 1 < os.offsets.size() && os.offsets[i + 1].second > off && add_ok(os.first, os.offsets[i + 1].second, &nx)) {
                end = std::min<u64>(nx, src.n);
                bounded = nx <= src.n;
            }
            bool lite = false;
            if (!nofilter) {
                // Exact prefilter: page-tree material needs a /Kids or /Type key, spelled out unless it uses '#'
                // escapes. One pass over the whole object (classify_obj), the same test as memmem("/Kids") ||
                // memmem("/Type") || memchr('#') without three calls per small object.
                //
                // It also finds leaves that need no parse: a dict ("<<" ... ">>", in an object stream so not a
                // stream) with /Type but no "/Kids" bytes is a leaf for the walk (no /Kids key), and with none of
                // the inherited attributes' names, no strings, comments or '#' escapes either, its record is known
                // without reading it: a leaf defining nothing. Most pages of a large file look like that, and
                // parsing them was most of the index's cost. (A malformed dict of that shape is taken as a page;
                // a parse would reject it.)
                const u8 *b = src.p + at;
                const size_t len = size_t(end - at);
                const unsigned cls = classify_obj(b, len, size_t(src.n - at));
                const bool full = cls & kClsFull, typed = cls & kClsTyped, plain = !nolite && !(cls & kClsNotPlain);
                if (!full && !typed) continue;
                if (!full && plain && bounded) {
                    // "<<" first and ">>" last, whitespace aside.
                    size_t s0 = 0, s1 = len;
                    while (s0 < len && is_white(u8(b[s0]))) s0++;
                    while (s1 > s0 && is_white(u8(b[s1 - 1]))) s1--;
                    lite = s1 - s0 >= 4 && b[s0] == '<' && b[s0 + 1] == '<' && b[s1 - 1] == '>' && b[s1 - 2] == '>';
                }
            }
            cand.push_back({u32(i), lite});
        }
        auto fetch = [&](size_t c) {
            i64 n = os.offsets[cand[c].first].first;  // in range: checked above
            __builtin_prefetch(&xref_[size_t(n)]);
            if (cand[c].second) __builtin_prefetch(&tree_leaf_[size_t(n)], 1);
            else __builtin_prefetch(&tree_[size_t(n)], 1);
        };
        constexpr size_t PF = 16;
        if (!nopf)
            for (size_t c = 0; c < std::min(PF, cand.size()); c++) fetch(c);
        for (size_t c = 0; c < cand.size(); c++) {
            if (!nopf && c + PF < cand.size()) fetch(c + PF);
            auto [num, off] = os.offsets[cand[c].first];
            const XEntry &e = xref_[size_t(num)];
            if (e.type != 2 || e.off != stm) continue;  // superseded by a newer revision
            if (cand[c].second) {
                tree_leaf_[size_t(num)] = 1;
                continue;
            }
            record(w, num, src, size_t(os.first + off), ni);  // offset checked above
        }
        chain_flush(w);
    };
    {
        std::function<void(unsigned, u64, const ObjStm &)> visit = [&](unsigned w, u64 stm, const ObjStm &os) {
            NodeInfo ni;
            index_stream(w, stm, os, ni);
        };
        TRYV(decode_all_objstms(&visit));
    }
    if (getenv("PARROCHA_TRAZA")) fprintf(stderr, "decode_all_objstms+index %.3fs\n", now() - t_dec);
    rss_note("after objstm decode+index");
    auto work = [&](unsigned w) {
        NodeInfo ni;
        for (size_t k; (k = next.fetch_add(1)) < units.size();) {
            const Unit &u = units[k];
            if (u.stm != UINT64_MAX) {
                index_stream(w, u.stm, *objstms_.at(u.stm), ni);
            } else {
                // Headers are read with pread into a small buffer: touching the mapping at a million scattered
                // offsets would map (read-ahead, fault-around) most of the file into the process. A dict that does
                // not fit is simply not indexed (peek_dict needs its closing >>); the walk parses it in full.
                u8 hb[4096];
                static const bool maphdr = getenv("PARROCHA_MAPHDR") != nullptr;
                for (size_t num = u.lo; num < u.hi; num++) {
                    const XEntry &e = xref_[num];
                    if (e.type != 1) continue;
                    // Most headers are ~100 bytes: read 256, and 4 KB only if the dict did not fit.
                    Bytes hbytes;
                    if (maphdr) hbytes = Bytes{file().p + e.off, size_t(file().n - e.off)};
                    else hbytes = Bytes{hb, file_.read_at(e.off, hb, 256)};
                    bool small = !maphdr && hbytes.n == 256;
                    retry:
                    Lexer lx(hbytes, 0);
                    Token a = lx.next(), b = lx.next(), c = lx.next();
                    if (a.t != Tok::Int || a.i != i64(num) || b.t != Tok::Int || !kw(c, "obj")) {
                        if (small) { small = false; hbytes = Bytes{hb, file_.read_at(e.off, hb, sizeof hb)}; goto retry; }
                        continue;
                    }
                    if (!record(w, i64(num), hbytes, lx.pos(), ni) && small) {
                        small = false;
                        hbytes = Bytes{hb, file_.read_at(e.off, hb, sizeof hb)};
                        goto retry;
                    }
                }
                chain_flush(w);
            }
        }
    };
    const double t_scan = now();
    run_workers(nt, work);
    if (getenv("PARROCHA_TRAZA")) {
        fprintf(stderr, "tree index: %zu cached streams indexed in %.3fs\n", units.size(), now() - t_scan);
        size_t n1 = 0, recs = 0;
        for (size_t i = 0; i < xref_.size(); i++) { if (xref_[i].type == 1) { n1++; if (tree_rec(i64(i))) recs++; } }
        fprintf(stderr, "tree index: in-file scan %.3fs over %zu in-file objects, %zu of them tree records\n", now() - t_scan, n1, recs);
    }
    tree_workers_ = nt;
    rss_note("end of index build");
    file_.release(0, file().n);
    rss_note("after release");  // the scan touched most of the file; what is needed later refaults
    tree_index_ready_ = true;
    return true;
}

void Document::tree_pools(unsigned n) {
    while (tree_kid_pools_.size() < n) {
        auto kp = std::make_unique<KidPool>();
        // Reserved, not touched: 2 M entries (8 MB, so on huge pages) or the worker's share of two kids per
        // object, whichever is more. Growing past it copies (rare).
        kp->narrow.set_huge(true);
        (void)kp->narrow.resize(std::max<size_t>(size_t(2) << 20, xref_.size() * 2 / std::max(1u, n)));
        tree_kid_pools_.push_back(std::move(kp));
    }
}

bool Document::store_kids(unsigned w, const std::vector<Obj> &kids, TreeRec *t) {
    KidPool &kp = *tree_kid_pools_[w];
    t->pool = u8(w);
    t->nkids = u32(kids.size());
    bool narrow = true;
    for (const Obj &k : kids) narrow = narrow && k.is(Kind::Ref) && k.a == 0 && k.i >= 0 && k.i < i64(UINT32_MAX);
    if (narrow) {
        const size_t n = kp.narrow_n;
        if (n + kids.size() > UINT32_MAX) return false;
        if (n + kids.size() > kp.narrow.size() && !kp.narrow.resize(std::max(kp.narrow.size() * 2, n + kids.size()))) return false;
        for (size_t i = 0; i < kids.size(); i++) kp.narrow[n + i] = u32(kids[i].i);
        t->kids_off = u32(n);
        kp.narrow_n = n + kids.size();
    } else {
        if (kp.wide.size() + kids.size() > UINT32_MAX) return false;
        t->flags |= TreeRec::WideKids;
        t->kids_off = u32(kp.wide.size());
        kp.wide.insert(kp.wide.end(), kids.begin(), kids.end());
    }
    return true;
}

bool Document::chain_slot_for(i64 num, const NodeInfo &ni, size_t *depth, ChainSlot *s) const {
    if (!chain_n_ || !ni.has_kids || ni.typed_page || ni.count < 1 || ni.count > chain_n_ || u64(num) >= UINT32_MAX) return false;
    auto kid = [&](size_t i) -> u32 {
        if (i >= ni.kids.size()) return 0;
        const Obj &k = ni.kids[i];
        return k.is(Kind::Ref) && k.a == 0 && k.i >= 0 && u64(k.i) < tree_.size() && u64(k.i) < UINT32_MAX ? u32(k.i + 1) : 0;
    };
    *depth = size_t(chain_n_ - ni.count);
    s->node = u32(num + 1);
    s->page = kid(0);
    s->next = kid(1);
    s->nkids = u8(std::min<size_t>(ni.kids.size(), 255));
    s->attrs = ni.has_attr;
    return true;
}

void Document::chain_claim(size_t depth, const ChainSlot &v) {
    ChainSlot &s = chain_[depth];
    u32 z = 0;
    if (!std::atomic_ref<u32>(s.node).compare_exchange_strong(z, v.node, std::memory_order_relaxed)) {
        std::atomic_ref<u8>(s.bad).store(1, std::memory_order_relaxed);  // two nodes, one depth: no link
        return;
    }
    s.page = v.page;
    s.next = v.next;
    s.nkids = v.nkids;
    s.attrs = v.attrs;
}

void Document::chain_place(i64 num, const NodeInfo &ni) {
    size_t d;
    ChainSlot v;
    if (chain_slot_for(num, ni, &d, &v)) chain_claim(d, v);
}

bool Document::chain_validate() {
    if (chain_state_) return chain_state_ > 0;
    chain_state_ = -1;
    if (!chain_n_ || !tree_index_ready_) return false;
    const double t0 = now();
    const i64 N = chain_n_;
    auto is_leaf = [](const TreeRec *t) { return t && !((t->flags & TreeRec::HasKids) && !(t->flags & TreeRec::TypedPage)); };
    if (!pages_root_.is(Kind::Ref) || i64(chain_[0].node) - 1 != pages_root_.i || chain_[0].bad) return false;
    // Level d is a link when its node has exactly two kids: a page, then the node of level d + 1.
    // Each worker reports the first level of its range that is not a link.
    unsigned nt = std::max(1u, std::min(32u, cpu_count()));
    std::vector<i64> first_bad(nt, N);
    auto work = [&](unsigned w) {
        for (i64 d = N * w / nt, e = N * (w + 1) / nt; d < e; d++) {
            const ChainSlot &S = chain_[size_t(d)];
            const bool link = S.node && !S.bad && S.nkids == 2 && d + 1 < N && S.page && tree_leaf_[S.page - 1] && S.next &&
                              S.next == chain_[size_t(d + 1)].node;
            if (!link) { first_bad[w] = d; break; }
        }
    };
    run_workers(nt, work);
    i64 D = *std::min_element(first_bad.begin(), first_bad.end());
    if (D < 1 || D >= N) return false;
    // The last node: a page-tree node whose kids are all pages.
    const ChainSlot &S = chain_[size_t(D)];
    if (!S.node || S.bad) return false;
    const TreeRec *R = tree_rec(i64(S.node) - 1);
    if (!R || !(R->flags & TreeRec::HasKids) || (R->flags & TreeRec::TypedPage)) return false;
    for (u32 i = 0; i < R->nkids; i++) {
        const Obj k = tree_kid(*R, i);
        if (!k.is(Kind::Ref) || !is_leaf(tree_rec(k.i))) return false;
    }
    chain_end_ = D;
    chain_state_ = 1;
    if (getenv("PARROCHA_TRAZA")) fprintf(stderr, "chain index: %lld levels validated in %.3fs\n", (long long)D, now() - t0);
    return true;
}

void Document::scan_infile_tree() {
    if (tree_infile_done_ || !tree_index_ready_) return;
    tree_infile_done_ = true;
    if (chain_state_ == -1) chain_state_ = 0;  // new records: validate again
    const double t0 = now();
    const unsigned nt = std::max(1u, tree_workers_);
    tree_pools(nt);
    std::atomic<size_t> next{0};
    const size_t N = xref_.size();
    auto work = [&](unsigned w) {
        NodeInfo ni;
        u8 hb[4096];
        for (size_t lo; (lo = next.fetch_add(4096)) < N;) {
            for (size_t num = lo; num < std::min(N, lo + 4096); num++) {
                const XEntry &e = xref_[num];
                if (e.type != 1 || (tree_[num].flags & TreeRec::Known)) continue;
                // Read the header with pread (256 bytes, then 4 KB if the dict did not fit), as the first phase.
                Bytes hbytes{hb, file_.read_at(e.off, hb, 256)};
                bool small = hbytes.n == 256;
                for (;;) {
                    Lexer lx(hbytes, 0);
                    Token a = lx.next(), b = lx.next(), c = lx.next();
                    bool ok = a.t == Tok::Int && a.i == i64(num) && b.t == Tok::Int && kw(c, "obj") && peek_dict(hbytes, lx.pos(), &ni);
                    if (!ok && small) { small = false; hbytes = Bytes{hb, file_.read_at(e.off, hb, sizeof hb)}; continue; }
                    TreeRec t;
                    if (ok && (ni.has_kids || ni.typed_page || ni.typed_pages)) {
                        t.flags = TreeRec::Known | (ni.has_kids ? TreeRec::HasKids : 0) | (ni.typed_page ? TreeRec::TypedPage : 0);
                        t.count = i32(std::clamp<i64>(ni.count, -1, INT32_MAX));  // negative: no count, as in the walk
                        t.attrs = ni.has_attr;
                        ok = store_kids(w, ni.kids, &t);
                    } else {
                        ok = false;
                    }
                    if (ok) {
                        tree_[num] = t;
                        if (!ni.has_kids || ni.typed_page) tree_leaf_[num] = 1;
                        chain_place(i64(num), ni);
                    }
                    break;
                }
            }
        }
    };
    run_workers(nt, work);
    file_.release(0, file().n);
    if (getenv("PARROCHA_TRAZA")) fprintf(stderr, "tree index: lazy in-file scan %.3fs\n", now() - t0);
}

Result<bool> Document::node_info(const Obj &ref, NodeInfo *ni) {
    if (ref.is(Kind::Ref) && peek_node(ref.i, ni)) {
        ni->obj = ref;
        return true;
    }
    // Many unindexed nodes after the object-stream index: the tree lives (partly) in plain objects; index those.
    if (tree_index_ready_ && !tree_infile_done_ && ++slow_since_index_ == 256) {
        scan_infile_tree();
        if (ref.is(Kind::Ref) && peek_node(ref.i, ni)) {
            ni->obj = ref;
            return true;
        }
    }
    slow_nodes_++;
    TRY(d, resolve(ref));
    ni->reset();
    ni->obj = ref.is(Kind::Ref) ? ref : d;
    if (!d.is(Kind::Dict)) { ni->invalid = true; return true; }
    Obj ty = st_.get(d, n_Type);
    ni->typed_page = ty.is(Kind::Name) && ty.a == n_Page;
    TRY(kids, get(d, n_Kids));
    if (kids.is(Kind::Array)) {
        ni->has_kids = true;
        for (const Obj &k : st_.array(kids)) ni->kids.push_back(k);
    }
    TRY(c, get(d, n_Count));
    ni->count = c.is(Kind::Int) ? c.i : -1;
    const u32 keys[4] = {n_MediaBox, n_CropBox, n_Rotate, n_Resources};
    for (int i = 0; i < 4; i++)
        if (!st_.get(d, keys[i]).is(Kind::Null)) ni->has_attr |= u8(1 << i);
    return true;
}

void Document::prefetch(const std::vector<i64> &nums) {
    static const bool off = getenv("PARROCHA_NOPREFETCHOBJ") != nullptr;
    if (off || encrypted()) return;
    std::vector<u64> stms;
    for (i64 n : nums) {
        if (n < 0 || u64(n) >= xref_.size() || state_[size_t(n)] == 2) continue;
        const XEntry &e = xref_[size_t(n)];
        if (e.type != 2 || objstms_.count(e.off) || std::find(stms.begin(), stms.end(), u64(e.off)) != stms.end()) continue;
        stms.push_back(e.off);
        if (stms.size() == 64) break;
    }
    if (stms.size() < 2) return;  // one stream: its load decodes it as fast, and only if it is needed
    const double t0 = now();
    (void)decode_objstms(stms, nullptr);
    if (getenv("PARROCHA_TRAZA")) fprintf(stderr, "prefetch: %zu object streams in %.3fs\n", stms.size(), now() - t0);
}

void Document::prefetch_page(const Obj &page, const Obj &resources) {
    // Only where objects live in object streams (one was read by now if so): elsewhere loads are cheap.
    static const bool off = getenv("PARROCHA_NOPREFETCHOBJ") != nullptr;
    if (off || objstms_.empty() || encrypted()) return;
    // The references reachable from /Contents and the resources (in dicts and arrays three levels into each
    // object, never /Parent; at most 256 objects): the renderer walks this graph one object at a time (fonts,
    // descriptors, forms and their resources, graphics states, soft masks, shadings, functions), and an object
    // in an uncached stream costs a whole stream's inflate. Here, objects that load cheaply (in the file, or in
    // a cached stream) are loaded and followed at once; the others wait, and each wave of them has its streams
    // decoded together (prefetch) before they are loaded and followed in turn.
    constexpr int kWaves = 6;
    constexpr size_t kMaxObjects = 256;
    std::unordered_set<i64> seen;
    std::vector<i64> todo, waiting;
    auto scan = [&](auto &&self, const Obj &o, int depth) -> void {
        if (o.is(Kind::Ref)) {
            if (seen.size() < kMaxObjects && seen.insert(o.i).second) todo.push_back(o.i);
            return;
        }
        if (depth >= 3) return;
        if (o.is(Kind::Dict) || o.is(Kind::Stream)) {
            const Obj d = o.is(Kind::Stream) ? st_.stream(o).dict : o;
            for (const DictEntry &e : st_.dict(d))
                if (e.key != n_Parent) self(self, e.val, depth + 1);
        } else if (o.is(Kind::Array)) {
            for (const Obj &x : st_.array(o)) self(self, x, depth + 1);
        }
    };
    auto cheap = [&](i64 n) {
        if (n < 0 || u64(n) >= xref_.size() || state_[size_t(n)] == 2) return true;
        const XEntry &e = xref_[size_t(n)];
        return e.type != 2 || objstms_.count(e.off) != 0;
    };
    scan(scan, page.is(Kind::Dict) ? st_.get(page, n_Contents) : Obj::null(), 0);
    scan(scan, resources, 0);
    for (int wave = 0; wave < kWaves; wave++) {
        while (!todo.empty()) {
            const i64 n = todo.back();
            todo.pop_back();
            if (!cheap(n)) { waiting.push_back(n); continue; }
            if (auto v = load(n)) scan(scan, *v, 0);
        }
        if (waiting.empty()) break;
        prefetch(waiting);
        // Loaded now: from memory, or (a lone stream) decoded as the renderer would have.
        for (i64 n : waiting)
            if (auto v = load(n)) scan(scan, *v, 0);
        waiting.clear();
    }
}

Result<PageInfo> Document::page(i64 index) {
    if (index < 0 || index >= page_count_) return fail(Err::Range, "page index out of range");
    double t_start = now();
    // Deepest node that defines each inheritable attribute (MediaBox, CropBox, Rotate, Resources).
    Obj owner[4];
    auto absorb = [&](const NodeInfo &ni) {
        for (int i = 0; i < 4; i++)
            if (ni.has_attr & (1 << i)) owner[i] = ni.obj;
    };
    NodeInfo cur;
    TRYV(node_info(pages_root_, &cur));
    absorb(cur);
    i64 left = index;
    u64 visited = 0;
    std::vector<bool> on_path(xref_.size());
    auto mark = [&](const Obj &r) {  // false if already on the path (cycle)
        if (!r.is(Kind::Ref) || r.i < 0 || u64(r.i) >= on_path.size()) return true;
        if (on_path[size_t(r.i)]) return false;
        on_path[size_t(r.i)] = true;
        return true;
    };
    mark(pages_root_);
    Obj found;
    NodeInfo kid;
    std::vector<Obj> kv;
    bool index_tried = false;
    int slim_levels = 0;  // consecutive descents that kept >= 15/16 of the parent's /Count
    int peel_levels = 0;  // consecutive descents that left at most 16 of the parent's pages behind (but some)
    for (;;) {
        // Chain-shaped tree: jump from the current level to the target's (see chain_validate). Same result as
        // descending level by level: each skipped level holds one page and the next node.
        if (tree_index_ready_ && chain_n_ && cur.obj.is(Kind::Ref) && left > 0 && chain_validate()) {
            const TreeRec *C = tree_rec(cur.obj.i);
            i64 d = C && C->count >= 1 ? chain_n_ - C->count : -1;
            if (d >= 0 && d < chain_end_ && i64(chain_[size_t(d)].node) - 1 == cur.obj.i) {
                i64 to = std::min(chain_end_, d + left);
                if (visited + u64(2 * (to - d)) <= budget_.max_tree_nodes) {
                    // Deepest definition of each inheritable attribute on the skipped levels (d, to].
                    auto ref_at = [&](i64 e) -> Obj {  // the reference to level e's node, from its parent's /Kids
                        return Obj::ref(i64(chain_[size_t(e - 1)].next) - 1, 0);
                    };
                    unsigned need = 15;
                    for (i64 e = to; e > d && need; e--) {
                        u8 a = chain_[size_t(e)].attrs & u8(need);
                        if (!a) continue;
                        Obj node = ref_at(e);
                        for (int i = 0; i < 4; i++)
                            if (a & (1 << i)) owner[i] = node;
                        need &= ~unsigned(a);
                    }
                    left -= to - d;
                    visited += u64(2 * (to - d));
                    Obj next = ref_at(to);
                    mark(next);
                    TRYV(node_info(next, &cur));
                    if (getenv("PARROCHA_TRAZA")) fprintf(stderr, "chain jump: levels %lld -> %lld\n", (long long)d, (long long)to);
                }
            }
        }
        // Indexed fast path: descend on the compact records without materialising each node's kids. Any kid
        // without a record (unusual dict, not indexed) sends this node back to the general loop below, with
        // `left` as it was at the node's start.
        if (tree_index_ready_ && cur.obj.is(Kind::Ref) && !getenv_noslowwalk_) {
            auto rec_of = [&](const Obj &r) -> const TreeRec * { return r.is(Kind::Ref) ? tree_rec(r.i) : nullptr; };
            const TreeRec *R = rec_of(cur.obj);
            Obj node = cur.obj;
            bool bail = false;
            while (R && found.is(Kind::Null) && !bail) {
                if (!(R->flags & TreeRec::HasKids)) return fail(Err::Syntax, "page tree node without /Kids");
                const i64 left0 = left;
                const u64 visited0 = visited;
                const TreeRec *next = nullptr;
                Obj next_ref;
                for (u32 ki = 0; ki < R->nkids; ki++) {
                    const Obj kid_ref = tree_kid(*R, ki);
                    const Obj *kp = &kid_ref;
                    if (++visited > budget_.max_tree_nodes) return fail(Err::Budget, "page tree too large");
                    const TreeRec *K = rec_of(*kp);
                    if (!K) { bail = true; break; }
                    bool is_node = (K->flags & TreeRec::HasKids) && !(K->flags & TreeRec::TypedPage);
                    if (!is_node) {
                        if (left == 0) {
                            for (int i = 0; i < 4; i++)
                                if (K->attrs & (1 << i)) owner[i] = *kp;
                            found = *kp;
                            break;
                        }
                        left--;
                        continue;
                    }
                    i64 cnt = K->count >= 0 ? K->count : 0;
                    if (left < cnt) {
                        if (!mark(*kp)) return fail(Err::Syntax, "cycle in page tree");
                        for (int i = 0; i < 4; i++)
                            if (K->attrs & (1 << i)) owner[i] = *kp;
                        next = K;
                        next_ref = *kp;
                        break;
                    }
                    left -= cnt;
                }
                if (bail) { left = left0; visited = visited0; break; }
                if (!found.is(Kind::Null)) break;
                if (!next) return fail(Err::Missing, "page not found (inconsistent /Count)");
                R = next;
                node = next_ref;
            }
            if (!found.is(Kind::Null)) break;
            // Hand the current node to the general loop.
            TRYV(node_info(node, &cur));
        }
        if (!cur.has_kids) return fail(Err::Syntax, "page tree node without /Kids");
        kv.swap(cur.kids);
        bool descended = false;
        for (const Obj &kref : kv) {
            if (++visited > budget_.max_tree_nodes) return fail(Err::Budget, "page tree too large");
            // Deep tree: index every page-tree dict in parallel, once. Triggered by node count, early when the
            // walk has had to decode many object streams one by one (the expensive part), or as soon as the tree
            // looks like a long chain: several levels in a row that each keep almost all of their parent's pages
            // while the target is still thousands of pages away (balanced trees divide the count instead).
            if (!tree_index_ready_ && !index_tried &&
                (visited == 4096 || (visited > 64 && objstms_.size() >= 16) || (slim_levels >= 4 && left >= 4096) ||
                 (peel_levels >= 2 && left >= 4096))) {
                index_tried = true;
                double t0 = now();
                if (getenv("PARROCHA_TRAZA")) fprintf(stderr, "index triggered %.3fs after page() start (visited %llu)\n", t0 - t_start, (unsigned long long)visited);
                (void)build_tree_index();
                if (getenv("PARROCHA_TRAZA"))
                    fprintf(stderr, "build_tree_index %.3fs (%zu streams)\n", now() - t0, objstms_.size());
            }
            TRYV(node_info(kref, &kid));
            if (kid.invalid) continue;
            bool is_node = kid.has_kids && !kid.typed_page;
            if (!is_node) {
                if (left == 0) {
                    absorb(kid);
                    found = kid.obj;
                    break;
                }
                left--;
                continue;
            }
            i64 cnt = kid.count >= 0 ? kid.count : 0;
            if (left < cnt) {
                slim_levels = cur.count > 0 && cnt * 16 >= cur.count * 15 ? slim_levels + 1 : 0;
                // A chain that peels off a few pages per level needs thousands of levels to reach `left`: index
                // now rather than decode an object stream or two per level until the slim test fires.
                peel_levels = cnt < cur.count && cur.count - cnt <= 16 ? peel_levels + 1 : 0;
                if (!mark(kref)) return fail(Err::Syntax, "cycle in page tree");
                absorb(kid);
                std::swap(cur, kid);
                descended = true;
                break;
            }
            left -= cnt;
        }
        if (!found.is(Kind::Null)) break;
        if (!descended) return fail(Err::Missing, "page not found (inconsistent /Count)");
    }
    rss_note("after page walk");
    if (getenv("PARROCHA_TRAZA")) fprintf(stderr, "page walk visited %llu nodes (%llu slow), %.3fs since page() start\n", (unsigned long long)visited, (unsigned long long)slow_nodes_, now() - t_start);
    struct Inh { Obj media, crop, rotate, resources; } inh;
    {
        // The page and the attribute owners usually sit in different object streams (the index dropped them).
        std::vector<i64> want;
        if (found.is(Kind::Ref)) want.push_back(found.i);
        const u32 akeys[4] = {n_MediaBox, n_CropBox, n_Rotate, n_Resources};
        for (int i = 0; i < 4; i++) {
            if (!owner[i].is(Kind::Ref)) continue;
            want.push_back(owner[i].i);
            // An owner already loaded (the root, often): its value's object too, the resources for one.
            const i64 n = owner[i].i;
            if (n >= 0 && u64(n) < state_.size() && state_[size_t(n)] == 2) {
                const Obj v = st_.get(cache_[size_t(n)], akeys[i]);
                if (v.is(Kind::Ref)) want.push_back(v.i);
            }
        }
        prefetch(want);
    }
    TRY(fd, resolve(found));
    if (!fd.is(Kind::Dict)) return fail(Err::Syntax, "page is not a dictionary");
    const u32 keys[4] = {n_MediaBox, n_CropBox, n_Rotate, n_Resources};
    Obj *slots[4] = {&inh.media, &inh.crop, &inh.rotate, &inh.resources};
    for (int i = 0; i < 4; i++) {
        if (owner[i].is(Kind::Null)) continue;
        if (i == 3) {  // keep /Resources unresolved-friendly: the dict value as written
            TRY(od, resolve(owner[i]));
            *slots[i] = st_.get(od, keys[i]);
        } else {
            TRY(v, get(owner[i], keys[i]));
            *slots[i] = v;
        }
    }
    found = fd;
    PageInfo pi;
    pi.page = found;
    read_box(inh.media, pi.box);
    if (inh.crop.is(Kind::Array)) {
        double c[4] = {pi.box[0], pi.box[1], pi.box[2], pi.box[3]};
        read_box(inh.crop, c);
        double b[4] = {std::max(c[0], pi.box[0]), std::max(c[1], pi.box[1]), std::min(c[2], pi.box[2]),
                       std::min(c[3], pi.box[3])};
        if (b[2] > b[0] && b[3] > b[1]) std::copy(b, b + 4, pi.box);
    }
    if (inh.rotate.is_num()) {
        i64 r = i64(inh.rotate.num());
        pi.rotate = int(((r % 360) + 360) % 360 / 90 * 90);
    }
    TRY(uu, get(found, n_UserUnit));
    if (uu.is_num() && uu.num() > 0 && uu.num() < 1e6) pi.user_unit = uu.num();
    pi.resources = inh.resources;
    prefetch_page(found, pi.resources);
    if (getenv("PARROCHA_TRAZA")) fprintf(stderr, "page() total %.3fs\n", now() - t_start);
    return pi;
}

}  // namespace parrocha
