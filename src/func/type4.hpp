// PostScript calculator functions (FunctionType 4), compiled for batched evaluation.
//
// Compilation: the program is cut into units, one per top-level `if`/`ifelse` (plus a tail). Each unit is
// executed symbolically on a stack of expression nodes, so stack operators cost nothing. Nodes are
// hash-consed with canonical operand order for commutative operators across the whole function, which makes
// units that compute the same thing (even when written differently: `exch mul` vs `mul`, `3 1 roll` vs
// `3 -2 roll`) share one compiled program.
//
// Evaluation: up to LANES inputs at once; each instruction is a loop over lanes (auto-vectorised). For an if
// unit whose condition is false in every lane and that is the identity on false, the whole run of identical
// units that follows is skipped: they would see the same stack and do the same nothing. Exact.
#pragma once
#include <memory>

#include "../base/base.hpp"

namespace parrocha {

class Type4 {
public:
    static constexpr int LANES = 4072;  // not a power of two: register rows must not alias in L1 (4K aliasing)
    struct Scratch {  // per-thread evaluation buffers
        std::vector<double> regs;
        std::vector<i32> iregs;     // integer register file (instructions proven exact in int32)
        std::vector<double> stack[2];
        std::vector<u64> false_at;  // per program: state version at which its condition was false everywhere
        // Brent cycle detection, per lane
        std::vector<double> tort;   // saved state (din × LANES)
        std::vector<u32> power, lam;
        std::vector<i64> left;      // units still to run after a detected cycle (-1: none)
        std::vector<double> mult;   // whole cycles skipped
        std::vector<u8> frozen;
        std::vector<u8> need;       // per lane: Brent has work this unit (scratch)
        std::vector<u32> perm;      // batch position → input lane
        std::vector<double> regs2;  // register file for the gathered true lanes of a sparse branch (consts preloaded)
        std::vector<u32> idx;       // their batch positions
        // Per lane, once the z² + c certificate closed it (see box_certify): the unit position up to which its
        // state stays in the certificate's discs, and the step program (0: none).
        std::vector<u32> mandel_until, mandel_pid;
        // Results of a program that reads one stack slot (Program::memo_slot), by that slot's value when it is a
        // small non-negative integer: memo_val[o · memo_cap + v] is output o, valid where memo_have[v] == 1.
        const void *memo_key = nullptr;  // the program the table belongs to
        size_t memo_cap = 0;
        std::vector<double> memo_val;
        std::vector<u8> memo_have;
        std::vector<u32> memo_ix;  // per lane: its value (the table index)
        u64 cycles_found = 0;
    };

    int nin = 0, nout = 0;
    double domain[2 * 8] = {}, range[2 * 16] = {};

    // in: nin arrays of `lanes` values (slot-major, stride LANES); out: nout arrays likewise.
    void eval(const double *in, double *out, int lanes, Scratch &s) const;
    std::unique_ptr<Scratch> make_scratch() const;

    struct Impl;
    std::unique_ptr<Impl> impl;
    Type4();
    ~Type4();
    size_t units() const;
    size_t programs() const;
    size_t programs_used() const;  // distinct programs in the unit sequence (after the NaN-blind merge)
    static u64 lanes_closed();     // lanes the z² + c certificate has closed so far (all instances; for tests)
    static u64 lanes_margin();     // of those, closed by the margin shortcut (level of detail; for tests)
    // Lanes per eval() worth filling: branchy programs gain from wide batches (lanes freeze and compact);
    // straight-line code is cache-bound and prefers batches that stay in L1/L2.
    int batch_hint() const;
    // Rough cost of one evaluation in instructions (the longest program): sizes the thread split.
    size_t cost_hint() const;
};

// domain: 2·nin values (needed for the integer lowering's range analysis); null means unbounded.
Result<std::unique_ptr<Type4>> compile_type4(Bytes code, int nin, int nout, const double *domain = nullptr);

}  // namespace parrocha
