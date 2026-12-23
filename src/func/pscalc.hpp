// PostScript calculator functions (ISO 32000-1 §7.10.5), interpreted one point at a time with a dynamic stack.
// The fallback for type 4 programs that the compiler in type4.hpp rejects (for instance branches that leave a
// different number of values, which is valid: the outputs are the values left on top of the stack).
#pragma once
#include "../base/base.hpp"
#include <vector>

namespace parrocha {

class PsCalc {
public:
    // Parses `{ ... }`. False on a syntax error, an unknown operator or a program over the size limit.
    bool parse(Bytes code);
    // Runs the program on `nin` inputs and leaves the top `nout` values (bools as 0/1) in `out`.
    // False on a stack underflow or overflow, a type error, or fewer than `nout` values left.
    bool eval(const double *in, int nin, double *out, int nout) const;

private:
    enum Op : u8 {
        Num, Bool, If, IfElse,
        Abs, Add, Atan, Ceiling, Cos, Cvi, Cvr, Div, Exp, Floor, Idiv, Ln, Log, Mod, Mul, Neg, Round, Sin, Sqrt, Sub,
        Truncate, And, Or, Not, Xor, Bitshift, Eq, Ne, Gt, Ge, Lt, Le, Copy, Dup, Exch, Index, Pop, Roll,
        ProcRef,  // parsing only: a procedure waiting for its if / ifelse
    };
    struct Ins {
        Op op;
        double v = 0;    // Num, Bool
        u32 a = 0, b = 0;  // If: proc a; IfElse: procs a (true) and b (false)
    };
    struct Val {
        double d;
        bool b;  // a boolean
    };
    std::vector<std::vector<Ins>> procs_;  // procs_[0]: the program
    bool run(u32 p, std::vector<Val> &st, int depth) const;
};

}  // namespace parrocha
