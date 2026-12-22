#pragma once
#include <functional>

#include "../base/base.hpp"

namespace parrocha {

struct InflateResult {
    std::vector<u8> out;
    bool complete = false;  // reached the final block's end
    bool capped = false;    // stopped because out reached max_out
};

// zlib (RFC 1950) or raw deflate (RFC 1951; detected when the zlib header is invalid).
// Never reads past `in`, never writes more than `max_out` bytes. Broken data yields what was decoded so far
// plus complete=false; callers decide whether partial output is acceptable.
// sink: streaming mode. Output is handed to the sink in chunks as it is produced and not kept (only the 32 KiB
// window stays), so arbitrarily large streams decode in bounded memory; res.out is then empty.
// reuse: a buffer whose memory becomes res.out (it is left empty), so repeated decodes on one thread do not
// allocate, fault in and give back fresh memory each time.
InflateResult inflate(Bytes in, u64 max_out, u64 size_hint = 0,
                      const std::function<void(const u8 *, size_t)> *sink = nullptr, std::vector<u8> *reuse = nullptr);

// Parallel inflate of one large stream without flush points: zones start at probed block boundaries, decode
// with window markers, then resolve against their predecessor's window (published in order).
// deliver(pos, data, n) is called concurrently with disjoint ranges; want(pos, n) may skip ranges.
// Returns false if the stream could not be split or a zone failed: some ranges may already have been
// delivered, so callers re-deliver everything sequentially.
bool inflate_parallel(Bytes in, unsigned nthreads, const std::function<void(u64, const u8 *, size_t)> &deliver,
                      const std::function<bool(u64, u64)> &want = nullptr, bool release_input = false,
                      const std::function<void()> *pace = nullptr, size_t zone_max = 0,
                      const std::function<void(u64, const u16 *, size_t, const u8 *)> *deliver16 = nullptr);
// zone_max: compressed bytes per zone at most (default 4 MiB); smaller zones park less decoded output.
// pace: called by a worker before it starts decoding a new zone; may block (backpressure from a slow consumer).
// release_input: `in` is a read-only file mapping; each zone's input pages are dropped from the process once
// decoded (MADV_DONTNEED), so a multi-GB stream does not stay resident. Never pass it for heap memory.
// deliver16(pos, src, n, win): optional; ranges still in marker form are handed over as they are instead of
// being converted to bytes first: byte k is src[k] if src[k] < 256, else win[src[k] - 256]. For consumers that
// read only a few of the bytes (image sampling), so the rest are never converted. want() is not consulted
// for them. PARROCHA_NORAWDELIVER=1 converts everything (deliver only).

// PNG (10..15) and TIFF (2) predictors, in place on `data` (rows of `columns` samples).
Result<bool> unpredict(std::vector<u8> &data, int predictor, int colors, int bpc, int columns);

}  // namespace parrocha
