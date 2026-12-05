"""LLVM IR (.ll) parser, sound Braun-et-al. SSA promoter (mem2reg), and Clang C frontend.

Handles:
  - LLVM 18–21 textual IR (including `samesign`, `nneg`, `nuw`/`nusw` GEPs, multi-line `switch`)
  - Sound RPO + phi-inserting SSA promotion (Braun et al., CC 2013) preserving loop back-edges,
    single-arm conditionals, uninitialized scalar reads (`UndefVal`), and local pointer aliases
  - Pure diamond ternary-to-`select` lifting (excluding potentially-UB speculative ops)
  - Exact two's-complement ICmp constant-boundary & negated-`select` canonicalization
  - Struct-field and multi-index fixed-buffer GEP tracking
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

from .domains import bitmask, signed_max, to_signed, to_unsigned
from .ir import Op


@dataclass(frozen=True)
class ConstInt:
    width: int
    value: int

    def __str__(self) -> str:
        return f"i{self.width} {self.value}"


@dataclass(frozen=True)
class SSARef:
    name: str
    width: int

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class UndefVal:
    """LLVM `undef` or `poison` value (never treated as constant 0)."""

    width: int
    is_poison: bool = False

    def __str__(self) -> str:
        return "poison" if self.is_poison else "undef"


IRValue = ConstInt | SSARef | UndefVal


@dataclass
class IRInst:
    result: str | None
    kind: str  # op | cast_width | alloca | gep | load | store | phi | call | br | switch | ret | other
    width: int = 0
    op: Op | None = None
    args: tuple[IRValue, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)
    line_no: int = 0
    col_no: int = 0
    raw: str = ""


@dataclass
class IRBlock:
    label: str
    insts: list[IRInst] = field(default_factory=list)
    preds: list[str] = field(default_factory=list)
    succs: list[str] = field(default_factory=list)


@dataclass
class IRFunction:
    name: str
    params: list[tuple[str, int]]  # (ssa_name, bitwidth; 0 if ptr/non-int)
    blocks: list[IRBlock]
    source_file: str = "<memory>"
    var_names: dict[str, str] = field(default_factory=dict)

    def all_insts(self) -> list[IRInst]:
        out: list[IRInst] = []
        for bb in self.blocks:
            out.extend(bb.insts)
        return out

    def def_map(self) -> dict[str, IRInst]:
        return {inst.result: inst for bb in self.blocks for inst in bb.insts if inst.result}

    def format_value(self, val: IRValue) -> str:
        """Return source-level C/IR variable name or literal for diagnostics."""
        if isinstance(val, ConstInt):
            return str(val.value)
        if isinstance(val, UndefVal):
            return str(val)
        if val.name in self.var_names:
            return self.var_names[val.name]
        raw_ident = val.name[1:] if val.name.startswith("%") else val.name
        if raw_ident and not raw_ident.isdigit() and not raw_ident.startswith("m2r.phi."):
            return raw_ident
        return val.name


@dataclass
class IRModule:
    functions: list[IRFunction]
    source_file: str = "<memory>"
    struct_array_fields: dict[tuple[str, int], int] = field(default_factory=dict)


_INT_TY_RE = re.compile(r"^i(\d+)$")
_DEFINE_RE = re.compile(r"define\s+.*?@([\w.\-$]+)\s*\(([^)]*)\)")
_LABEL_RE = re.compile(r"^([\w.\-$]+):")
_STRUCT_DEF_RE = re.compile(r"^(%[\w.\-$]+)\s*=\s*type\s*\{(.+)\}$")
_DI_LOC_RE = re.compile(r"^!(\d+)\s*=\s*!DILocation\(line:\s*(\d+)(?:,\s*column:\s*(\d+))?")
_DI_VAR_RE = re.compile(r'^!(\d+)\s*=\s*!DILocalVariable\(name:\s*"([^"]+)"')
_DBG_INTRINSIC_RE = re.compile(
    r"(?:@llvm\.dbg\.(?:declare|value|assign)\s*\(\s*metadata\s+\S+\s+(%[\w.\-$]+)\s*,\s*metadata\s+!(\d+)"
    r"|#dbg_(?:declare|value|assign)\s*\(\s*\S+\s+(%[\w.\-$]+)\s*,\s*!(\d+))"
)
_DBG_ATTACH_RE = re.compile(r"!\bdbg\s+!(\d+)")

_PURE_SPECULATE_KINDS: frozenset[str] = frozenset({"op", "cast_width"})


def _parse_int_width(ty: str) -> int:
    m = _INT_TY_RE.match(ty.strip())
    return int(m.group(1)) if m else 0


def _split_top_level_commas(text: str) -> list[str]:
    """Split `text` by commas only at nesting depth 0 of (), [], <>, {}."""
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    openers = "([<{"
    closers = ")]>}"
    for ch in text:
        if ch in openers:
            depth += 1
            cur.append(ch)
        elif ch in closers:
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def _strip_metadata_and_comments(line: str) -> str:
    if ";" in line:
        line = line.split(";", 1)[0]
    line = re.sub(r",\s*![\w.]+\s+![\w.{}\"]+", "", line)
    return line.strip()


def _parse_operand(tok: str, width: int) -> IRValue:
    tok = tok.strip()
    eff_w = width if width > 0 else 64
    if tok.startswith("%"):
        return SSARef(tok, width)
    if tok == "true":
        return ConstInt(1, 1)
    if tok == "false":
        return ConstInt(1, 0)
    if tok == "undef":
        return UndefVal(eff_w, is_poison=False)
    if tok == "poison":
        return UndefVal(eff_w, is_poison=True)
    if tok in ("null", "zeroinitializer"):
        return ConstInt(eff_w, 0)
    try:
        return ConstInt(eff_w, int(tok, 0))
    except ValueError:
        return SSARef(tok, width)


def _binop_to_op(mnemonic: str, flags: set[str]) -> Op | None:
    nsw = "nsw" in flags
    nuw = "nuw" in flags
    exact = "exact" in flags
    disjoint = "disjoint" in flags

    if mnemonic == "add":
        if nsw and nuw:
            return Op.ADD_NSW_NUW
        if nsw:
            return Op.ADD_NSW
        if nuw:
            return Op.ADD_NUW
        return Op.ADD
    if mnemonic == "sub":
        if nsw and nuw:
            return Op.SUB_NSW_NUW
        if nsw:
            return Op.SUB_NSW
        if nuw:
            return Op.SUB_NUW
        return Op.SUB
    if mnemonic == "mul":
        if nsw and nuw:
            return Op.MUL_NSW_NUW
        if nsw:
            return Op.MUL_NSW
        if nuw:
            return Op.MUL_NUW
        return Op.MUL
    if mnemonic == "udiv":
        return Op.UDIV_EXACT if exact else Op.UDIV
    if mnemonic == "sdiv":
        return Op.SDIV_EXACT if exact else Op.SDIV
    if mnemonic == "urem":
        return Op.UREM
    if mnemonic == "srem":
        return Op.SREM
    if mnemonic == "and":
        return Op.AND
    if mnemonic == "or":
        return Op.OR_DISJOINT if disjoint else Op.OR
    if mnemonic == "xor":
        return Op.XOR
    if mnemonic == "shl":
        if nsw and nuw:
            return Op.SHL_NSW_NUW
        if nsw:
            return Op.SHL_NSW
        if nuw:
            return Op.SHL_NUW
        return Op.SHL
    if mnemonic == "lshr":
        return Op.LSHR_EXACT if exact else Op.LSHR
    if mnemonic == "ashr":
        return Op.ASHR_EXACT if exact else Op.ASHR
    return None


_ICMP_MAP: dict[str, Op] = {
    "eq": Op.ICMP_EQ,
    "ne": Op.ICMP_NE,
    "ult": Op.ICMP_ULT,
    "ule": Op.ICMP_ULE,
    "ugt": Op.ICMP_UGT,
    "uge": Op.ICMP_UGE,
    "slt": Op.ICMP_SLT,
    "sle": Op.ICMP_SLE,
    "sgt": Op.ICMP_SGT,
    "sge": Op.ICMP_SGE,
}


def _parse_gep_indices(raw_indices: str) -> list[IRValue]:
    indices: list[IRValue] = []
    for part in _split_top_level_commas(raw_indices):
        pm = re.match(r"^(?:inrange\s+)?(i\d+)\s+(.+)$", part.strip())
        if pm:
            iw = _parse_int_width(pm.group(1))
            indices.append(_parse_operand(pm.group(2), iw))
    return indices


def _parse_inst(
    line: str,
    line_no: int,
    struct_arrays: dict[tuple[str, int], int],
) -> IRInst | None:
    clean = _strip_metadata_and_comments(line)
    if not clean or clean in ("{", "}"):
        return None

    result: str | None = None
    rhs = clean
    if clean.startswith("%") and "=" in clean:
        lhs, rhs = clean.split("=", 1)
        result = lhs.strip()
        rhs = rhs.strip()

    # 1. alloca (arrays, scalars, pointers, or structs)
    if rhs.startswith("alloca "):
        m_arr = re.match(r"alloca\s+\[(\d+)\s+x\s+([^\]]+)\]", rhs)
        if m_arr:
            count = int(m_arr.group(1))
            elem_w = _parse_int_width(m_arr.group(2))
            return IRInst(
                result=result,
                kind="alloca",
                width=0,
                extra={"is_array": True, "array_len": count, "elem_width": elem_w},
                line_no=line_no,
                raw=clean,
            )
        m_scalar = re.match(r"alloca\s+(i\d+|ptr)\b", rhs)
        if m_scalar:
            w = _parse_int_width(m_scalar.group(1))
            return IRInst(
                result=result,
                kind="alloca",
                width=0,
                extra={"is_array": False, "is_promotable": True, "scalar_width": w},
                line_no=line_no,
                raw=clean,
            )
        m_struct = re.match(r"alloca\s+(%[\w.\-$]+)", rhs)
        if m_struct:
            return IRInst(
                result=result,
                kind="alloca",
                width=0,
                extra={"is_array": False, "is_promotable": False, "struct_type": m_struct.group(1)},
                line_no=line_no,
                raw=clean,
            )
        return IRInst(
            result=result,
            kind="alloca",
            extra={"is_array": False, "is_promotable": False},
            line_no=line_no,
            raw=clean,
        )

    # 2. store
    if rhs.startswith("store "):
        m = re.match(
            r"store\s+(volatile\s+)?(i\d+|ptr)\s+([^,]+),\s*ptr\s+([^,]+)(?:,\s*align\s+(\d+))?",
            rhs,
        )
        if m:
            is_vol = bool(m.group(1))
            w = _parse_int_width(m.group(2))
            val = _parse_operand(m.group(3), w)
            ptr = SSARef(m.group(4).strip(), 0)
            align = int(m.group(5)) if m.group(5) else 1
            return IRInst(
                result=None,
                kind="store",
                width=w,
                args=(val, ptr),
                extra={"align": align, "volatile": is_vol},
                line_no=line_no,
                raw=clean,
            )

    # 3. load
    if rhs.startswith("load "):
        m = re.match(
            r"load\s+(volatile\s+)?(i\d+|ptr),\s*ptr\s+([^,]+)(?:,\s*align\s+(\d+))?",
            rhs,
        )
        if m:
            is_vol = bool(m.group(1))
            w = _parse_int_width(m.group(2))
            ptr = SSARef(m.group(3).strip(), 0)
            align = int(m.group(4)) if m.group(4) else 1
            return IRInst(
                result=result,
                kind="load",
                width=w,
                args=(ptr,),
                extra={"align": align, "volatile": is_vol},
                line_no=line_no,
                raw=clean,
            )

    # 4. getelementptr (array, struct field array, or pointer offset)
    if rhs.startswith("getelementptr "):
        m_gep = re.match(
            r"^getelementptr\s+(?:(?:inbounds|nuw|nusw)\s+)*(.+)$",
            rhs,
        )
        if m_gep:
            parts = _split_top_level_commas(m_gep.group(1))
            if len(parts) >= 3 and parts[1].startswith("ptr "):
                base_ty = parts[0].strip()
                base_ref = SSARef(parts[1][4:].strip(), 0)
                indices = _parse_gep_indices(", ".join(parts[2:]))

                m_arr_ty = re.match(r"^\[(\d+)\s+x\s+([^\]]+)\]$", base_ty)
                if m_arr_ty and indices:
                    arr_len = int(m_arr_ty.group(1))
                    outer_indices = tuple(indices[:-1])
                    idx_val = indices[-1]
                    return IRInst(
                        result=result,
                        kind="gep",
                        width=0,
                        args=(base_ref, idx_val, *outer_indices),
                        extra={
                            "array_len": arr_len,
                            "outer_indices": outer_indices,
                            "indices": tuple(indices),
                        },
                        line_no=line_no,
                        raw=clean,
                    )

                # Struct field array GEP: getelementptr %struct.S, ptr %p, i32 0, i32 FIELD, i64 %idx
                if (
                    base_ty.startswith("%")
                    and len(indices) >= 3
                    and isinstance(indices[1], ConstInt)
                ):
                    f_idx = indices[1].value
                    s_arr_len = struct_arrays.get((base_ty, f_idx))
                    if s_arr_len is not None:
                        outer_indices = (indices[0], *indices[2:-1])
                        idx_val = indices[-1]
                        return IRInst(
                            result=result,
                            kind="gep",
                            width=0,
                            args=(base_ref, idx_val, *outer_indices),
                            extra={
                                "array_len": s_arr_len,
                                "outer_indices": outer_indices,
                                "indices": tuple(indices),
                            },
                            line_no=line_no,
                            raw=clean,
                        )

                if indices:
                    idx_val = indices[-1]
                    outer_indices = tuple(indices[:-1])
                    return IRInst(
                        result=result,
                        kind="gep",
                        width=0,
                        args=(base_ref, idx_val, *outer_indices),
                        extra={
                            "array_len": None,
                            "outer_indices": outer_indices,
                            "indices": tuple(indices),
                        },
                        line_no=line_no,
                        raw=clean,
                    )

    # 5. binary arithmetic / bitwise / shift
    m_bin = re.match(
        r"^(add|sub|mul|udiv|sdiv|urem|srem|and|or|xor|shl|lshr|ashr)\s+((?:(?:nsw|nuw|exact|disjoint)\s+)*)(i\d+)\s+([^,]+),\s*(.+)$",
        rhs,
    )
    if m_bin:
        mnem = m_bin.group(1)
        flags = set(m_bin.group(2).split())
        w = _parse_int_width(m_bin.group(3))
        op = _binop_to_op(mnem, flags)
        if op is not None and w > 0:
            lhs_v = _parse_operand(m_bin.group(4), w)
            rhs_v = _parse_operand(m_bin.group(5), w)
            return IRInst(
                result=result,
                kind="op",
                width=w,
                op=op,
                args=(lhs_v, rhs_v),
                line_no=line_no,
                raw=clean,
            )

    # 6. icmp (including LLVM 20+ `samesign`)
    m_icmp = re.match(
        r"^icmp\s+(?:samesign\s+)?(eq|ne|ult|ule|ugt|uge|slt|sle|sgt|sge)\s+(i\d+)\s+([^,]+),\s*(.+)$",
        rhs,
    )
    if m_icmp:
        pred = m_icmp.group(1)
        w = _parse_int_width(m_icmp.group(2))
        lhs_v = _parse_operand(m_icmp.group(3), w)
        rhs_v = _parse_operand(m_icmp.group(4), w)
        return IRInst(
            result=result,
            kind="op",
            width=1,
            op=_ICMP_MAP[pred],
            args=(lhs_v, rhs_v),
            extra={"cmp_width": w},
            line_no=line_no,
            raw=clean,
        )

    # 7. select
    m_sel = re.match(
        r"^select\s+(?:fast\s+)?i1\s+([^,]+),\s*(i\d+)\s+([^,]+),\s*(i\d+)\s+(.+)$", rhs
    )
    if m_sel:
        c = _parse_operand(m_sel.group(1), 1)
        w = _parse_int_width(m_sel.group(2))
        t = _parse_operand(m_sel.group(3), w)
        f = _parse_operand(m_sel.group(5), w)
        return IRInst(
            result=result,
            kind="op",
            width=w,
            op=Op.SELECT,
            args=(c, t, f),
            line_no=line_no,
            raw=clean,
        )

    # 8. zext / sext / trunc / freeze
    m_freeze = re.match(r"^freeze\s+(i\d+)\s+(.+)$", rhs)
    if m_freeze:
        fw = _parse_int_width(m_freeze.group(1))
        fval = _parse_operand(m_freeze.group(2), fw)
        return IRInst(
            result=result,
            kind="cast_width",
            width=fw,
            args=(fval,),
            extra={"cast_op": "freeze", "src_width": fw, "dst_width": fw},
            line_no=line_no,
            raw=clean,
        )

    m_cast = re.match(
        r"^(zext|sext|trunc)\s+(?:(?:nneg|nuw|nsw)\s+)*(i\d+)\s+(.+?)\s+to\s+(i\d+)$", rhs
    )
    if m_cast:
        cname = m_cast.group(1)
        src_w = _parse_int_width(m_cast.group(2))
        val = _parse_operand(m_cast.group(3), src_w)
        dst_w = _parse_int_width(m_cast.group(4))
        if cname == "zext" and src_w == 1:
            return IRInst(
                result=result,
                kind="op",
                width=dst_w,
                op=Op.ZEXT,
                args=(val,),
                line_no=line_no,
                raw=clean,
            )
        if cname == "sext" and src_w == 1:
            return IRInst(
                result=result,
                kind="op",
                width=dst_w,
                op=Op.SEXT,
                args=(val,),
                line_no=line_no,
                raw=clean,
            )
        if cname == "trunc" and dst_w == 1:
            return IRInst(
                result=result,
                kind="op",
                width=1,
                op=Op.TRUNC,
                args=(val,),
                line_no=line_no,
                raw=clean,
            )
        return IRInst(
            result=result,
            kind="cast_width",
            width=dst_w,
            args=(val,),
            extra={"cast_op": cname, "src_width": src_w, "dst_width": dst_w},
            line_no=line_no,
            raw=clean,
        )

    # 9. phi
    if rhs.startswith("phi "):
        m_phi = re.match(r"^phi\s+(i\d+|ptr)\s+(.+)$", rhs)
        if m_phi:
            w = _parse_int_width(m_phi.group(1))
            incoming: list[tuple[IRValue, str]] = []
            for pm in re.finditer(r"\[\s*([^,\]]+),\s*%([^\s\]]+)\s*\]", m_phi.group(2)):
                incoming.append((_parse_operand(pm.group(1), w), pm.group(2).strip()))
            return IRInst(
                result=result,
                kind="phi",
                width=w,
                args=tuple(v for v, _ in incoming),
                extra={"incoming": incoming},
                line_no=line_no,
                raw=clean,
            )

    # 10. br
    if rhs.startswith("br "):
        m_cbr = re.match(r"^br\s+i1\s+([^,]+),\s*label\s+%([^,]+),\s*label\s+%(.+)$", rhs)
        if m_cbr:
            cond = _parse_operand(m_cbr.group(1), 1)
            return IRInst(
                result=None,
                kind="br",
                args=(cond,),
                extra={
                    "conditional": True,
                    "true_bb": m_cbr.group(2).strip(),
                    "false_bb": m_cbr.group(3).strip(),
                },
                line_no=line_no,
                raw=clean,
            )
        m_ubr = re.match(r"^br\s+label\s+%(.+)$", rhs)
        if m_ubr:
            return IRInst(
                result=None,
                kind="br",
                extra={"conditional": False, "target_bb": m_ubr.group(1).strip()},
                line_no=line_no,
                raw=clean,
            )

    # 11. switch
    if rhs.startswith("switch "):
        m_sw = re.match(
            r"^switch\s+(i\d+)\s+([^,]+),\s*label\s+%([^\s\[]+)\s*\[(.*)\]$", rhs
        )
        if m_sw:
            sw_w = _parse_int_width(m_sw.group(1))
            sw_val = _parse_operand(m_sw.group(2), sw_w)
            def_bb = m_sw.group(3).strip()
            cases: list[tuple[ConstInt, str]] = []
            for cm in re.finditer(r"i\d+\s+(-?\d+),\s*label\s+%([\w.\-$]+)", m_sw.group(4)):
                cases.append((ConstInt(sw_w, int(cm.group(1), 0)), cm.group(2).strip()))
            return IRInst(
                result=None,
                kind="switch",
                width=sw_w,
                args=(sw_val,),
                extra={"default_bb": def_bb, "cases": cases},
                line_no=line_no,
                raw=clean,
            )

    # 12. call (including LLVM intrinsics & safety hooks)
    m_call = re.match(
        r"^(?:(?:tail|musttail|notail)\s+)?call\s+(?:(?:noundef|signext|zeroext)\s+)*(\S+)\s+@([\w.\-$]+)\s*\((.*)\)",
        rhs,
    )
    if m_call:
        ret_w = _parse_int_width(m_call.group(1))
        callee = m_call.group(2)
        raw_args = m_call.group(3).strip()
        call_args: list[IRValue] = []
        if raw_args:
            ignore_attrs = {
                "noundef",
                "signext",
                "zeroext",
                "immarg",
                "nocapture",
                "readonly",
                "nonnull",
                "noalias",
                "writeonly",
            }
            for part in _split_top_level_commas(raw_args):
                tokens = [t for t in part.split() if t not in ignore_attrs]
                if len(tokens) >= 2:
                    aw = _parse_int_width(tokens[0])
                    call_args.append(_parse_operand(tokens[-1], aw))

        intrinsic_map = {
            "llvm.umin.": Op.UMIN,
            "llvm.umax.": Op.UMAX,
            "llvm.smin.": Op.SMIN,
            "llvm.smax.": Op.SMAX,
        }
        if callee.startswith("llvm.abs.") and ret_w > 0 and len(call_args) >= 1:
            is_poison_min = (
                len(call_args) >= 2
                and isinstance(call_args[1], ConstInt)
                and call_args[1].value == 1
            )
            return IRInst(
                result=result,
                kind="op",
                width=ret_w,
                op=Op.ABS_NSW if is_poison_min else Op.ABS,
                args=(call_args[0],),
                line_no=line_no,
                raw=clean,
            )
        for prefix, iop in intrinsic_map.items():
            if callee.startswith(prefix) and ret_w > 0 and len(call_args) >= 2:
                return IRInst(
                    result=result,
                    kind="op",
                    width=ret_w,
                    op=iop,
                    args=(call_args[0], call_args[1]),
                    line_no=line_no,
                    raw=clean,
                )
        return IRInst(
            result=result,
            kind="call",
            width=ret_w,
            args=tuple(call_args),
            extra={"callee": callee},
            line_no=line_no,
            raw=clean,
        )

    # 13. ret
    if rhs.startswith("ret "):
        return IRInst(result=None, kind="ret", line_no=line_no, raw=clean)

    return IRInst(result=result, kind="other", line_no=line_no, raw=clean)


def _rebuild_cfg(fn: IRFunction) -> None:
    label_to_bb = {bb.label: bb for bb in fn.blocks}
    for bb in fn.blocks:
        bb.preds = []
        bb.succs = []
    for bb in fn.blocks:
        if not bb.insts:
            continue
        term = bb.insts[-1]
        targets: list[str] = []
        if term.kind == "br":
            if term.extra.get("conditional"):
                targets.extend([term.extra["true_bb"], term.extra["false_bb"]])
            else:
                targets.append(term.extra["target_bb"])
        elif term.kind == "switch":
            targets.append(term.extra["default_bb"])
            for _, c_lbl in term.extra.get("cases", []):
                targets.append(c_lbl)

        for tgt in targets:
            if tgt in label_to_bb and tgt not in bb.succs:
                bb.succs.append(tgt)
                label_to_bb[tgt].preds.append(bb.label)


def _compute_rpo(fn: IRFunction) -> list[IRBlock]:
    """Return reachable basic blocks from entry in Reverse Post-Order."""
    if not fn.blocks:
        return []
    bb_map = {bb.label: bb for bb in fn.blocks}
    visited: set[str] = set()
    post_order: list[IRBlock] = []

    def dfs(lbl: str) -> None:
        if lbl in visited or lbl not in bb_map:
            return
        visited.add(lbl)
        bb = bb_map[lbl]
        for s in bb.succs:
            dfs(s)
        post_order.append(bb)

    dfs(fn.blocks[0].label)
    post_order.reverse()
    return post_order


def _substitute_inst(inst: IRInst, subst: dict[str, IRValue]) -> None:
    def rep(v: IRValue) -> IRValue:
        seen: set[str] = set()
        while isinstance(v, SSARef) and v.name in subst and v.name not in seen:
            seen.add(v.name)
            v = subst[v.name]
        return v

    inst.args = tuple(rep(a) for a in inst.args)
    if inst.kind == "phi" and "incoming" in inst.extra:
        inst.extra["incoming"] = [(rep(v), lbl) for v, lbl in inst.extra["incoming"]]
        inst.args = tuple(v for v, _ in inst.extra["incoming"])
    if inst.kind == "gep" and "outer_indices" in inst.extra:
        inst.extra["outer_indices"] = tuple(rep(v) for v in inst.extra["outer_indices"])


def _is_safe_to_speculate(ins: IRInst) -> bool:
    """True iff `ins` has no side effects and cannot introduce UB if speculated."""
    if ins.kind not in _PURE_SPECULATE_KINDS:
        return False
    if ins.op in (Op.UDIV, Op.UREM):
        return (
            len(ins.args) == 2
            and isinstance(ins.args[1], ConstInt)
            and ins.args[1].value != 0
        )
    if ins.op in (Op.UDIV_EXACT, Op.SDIV, Op.SDIV_EXACT, Op.SREM):
        return False
    if ins.op in (Op.SHL, Op.LSHR, Op.ASHR):
        return (
            len(ins.args) == 2
            and isinstance(ins.args[1], ConstInt)
            and 0 <= ins.args[1].value < ins.width
        )
    return ins.op not in (
        Op.SHL_NSW,
        Op.SHL_NUW,
        Op.SHL_NSW_NUW,
        Op.LSHR_EXACT,
        Op.ASHR_EXACT,
    )


def _canonicalize_ir_icmps_and_selects(fn: IRFunction) -> None:
    """Exact two's-complement normalization of constant ICmps and single-use negated selects.

    1. `icmp ule %x, C` (C < UINT_MAX) -> `icmp ult %x, C + 1` (and signed `sle`/`ugt`/`sgt`).
    2. `select(icmp_ne(a, b), t, f)` -> `select(icmp_eq(a, b), f, t)` (and `uge`->`ult`, `sge`->`slt`)
       when the condition SSA value has a single use.
    """
    use_counts: dict[str, int] = {}
    for bb in fn.blocks:
        for inst in bb.insts:
            for a in inst.args:
                if isinstance(a, SSARef):
                    use_counts[a.name] = use_counts.get(a.name, 0) + 1

    def_map = fn.def_map()

    for bb in fn.blocks:
        for inst in bb.insts:
            if inst.kind == "op" and len(inst.args) == 2 and "cmp_width" in inst.extra:
                cw = int(inst.extra["cmp_width"])
                if cw <= 0:
                    continue
                lhs, rhs = inst.args
                if isinstance(rhs, ConstInt):
                    u_c = to_unsigned(rhs.value, cw)
                    s_c = to_signed(rhs.value, cw)
                    m = bitmask(cw)
                    smax = signed_max(cw)
                    if inst.op is Op.ICMP_ULE and u_c < m:
                        inst.op = Op.ICMP_ULT
                        inst.args = (lhs, ConstInt(cw, u_c + 1))
                    elif inst.op is Op.ICMP_UGT and u_c < m:
                        inst.op = Op.ICMP_UGE
                        inst.args = (lhs, ConstInt(cw, u_c + 1))
                    elif inst.op is Op.ICMP_SLE and s_c < smax:
                        inst.op = Op.ICMP_SLT
                        inst.args = (lhs, ConstInt(cw, s_c + 1))
                    elif inst.op is Op.ICMP_SGT and s_c < smax:
                        inst.op = Op.ICMP_SGE
                        inst.args = (lhs, ConstInt(cw, s_c + 1))

    neg_cmp_map: dict[Op, Op] = {
        Op.ICMP_NE: Op.ICMP_EQ,
        Op.ICMP_UGE: Op.ICMP_ULT,
        Op.ICMP_UGT: Op.ICMP_ULE,
        Op.ICMP_SGE: Op.ICMP_SLT,
        Op.ICMP_SGT: Op.ICMP_SLE,
    }
    for bb in fn.blocks:
        for inst in bb.insts:
            if inst.kind == "op" and inst.op is Op.SELECT and len(inst.args) == 3:
                cond_v, t_v, f_v = inst.args
                if isinstance(cond_v, SSARef) and use_counts.get(cond_v.name, 0) == 1:
                    c_inst = def_map.get(cond_v.name)
                    if c_inst is not None and c_inst.kind == "op" and c_inst.op in neg_cmp_map:
                        c_inst.op = neg_cmp_map[c_inst.op]
                        inst.args = (cond_v, f_v, t_v)


def promote_ssa_and_selects(fn: IRFunction) -> None:
    """Sound Braun-et-al. (CC 2013) RPO SSA promotion (mem2reg) + pure diamond select lifting.

    Properly inserts `phi` nodes at loop headers and multi-predecessor control-flow
    merges, preserves loop back-edge mutations (eliminating the loop false-negative bug),
    maps uninitialized scalar loads to `UndefVal`, and removes trivial `phi`s to fixpoint.
    """
    _rebuild_cfg(fn)
    rpo = _compute_rpo(fn)
    reachable_labels = {bb.label for bb in rpo}
    if reachable_labels:
        fn.blocks = list(rpo)
        for bb in fn.blocks:
            for inst in bb.insts:
                if inst.kind == "phi" and "incoming" in inst.extra:
                    inst.extra["incoming"] = [
                        (v, lbl) for v, lbl in inst.extra["incoming"] if lbl in reachable_labels
                    ]
                    inst.args = tuple(v for v, _ in inst.extra["incoming"])
        _rebuild_cfg(fn)

    # 1. Identify non-escaping, non-volatile promotable scalar/pointer allocas
    alloca_widths: dict[str, int] = {}
    for bb in fn.blocks:
        for inst in bb.insts:
            if (
                inst.kind == "alloca"
                and inst.extra.get("is_promotable")
                and inst.result is not None
            ):
                alloca_widths[inst.result] = int(inst.extra.get("scalar_width", 0))

    for bb in fn.blocks:
        for inst in bb.insts:
            if inst.kind == "store":
                # Value being stored escapes; volatile store disqualifies target ptr
                if isinstance(inst.args[0], SSARef) and inst.args[0].name in alloca_widths:
                    alloca_widths.pop(inst.args[0].name, None)
                if (
                    inst.extra.get("volatile")
                    and isinstance(inst.args[1], SSARef)
                    and inst.args[1].name in alloca_widths
                ):
                    alloca_widths.pop(inst.args[1].name, None)
            elif inst.kind == "load":
                if (
                    inst.extra.get("volatile")
                    and isinstance(inst.args[0], SSARef)
                    and inst.args[0].name in alloca_widths
                ):
                    alloca_widths.pop(inst.args[0].name, None)
            elif inst.kind == "call" and inst.extra.get("callee", "").startswith(
                ("llvm.lifetime.", "llvm.dbg.")
            ):
                continue
            else:
                for a in inst.args:
                    if isinstance(a, SSARef) and a.name in alloca_widths:
                        alloca_widths.pop(a.name, None)

    if alloca_widths:
        # 2. Pre-place provisional phi nodes at every block with >= 2 predecessors
        phi_counter = 0
        provisional_phis: dict[tuple[str, str], IRInst] = {}
        for bb in fn.blocks:
            if len(bb.preds) >= 2:
                for a_name, a_w in alloca_widths.items():
                    phi_res = f"%m2r.phi.{phi_counter}"
                    phi_counter += 1
                    if a_name in fn.var_names:
                        fn.var_names[phi_res] = fn.var_names[a_name]
                    p_inst = IRInst(
                        result=phi_res,
                        kind="phi",
                        width=a_w,
                        args=(),
                        extra={"incoming": []},
                        line_no=bb.insts[0].line_no if bb.insts else 0,
                        col_no=bb.insts[0].col_no if bb.insts else 0,
                        raw=f"{phi_res} = phi i{a_w}",
                    )
                    provisional_phis[(bb.label, a_name)] = p_inst

        # 3. Walk blocks in RPO, tracking end-of-block definitions for ALL predecessors
        block_out: dict[str, dict[str, IRValue]] = {}
        subst: dict[str, IRValue] = {}

        for bb in fn.blocks:
            env: dict[str, IRValue] = {}
            if len(bb.preds) == 0:
                for a_name, a_w in alloca_widths.items():
                    env[a_name] = (
                        UndefVal(a_w, is_poison=False)
                        if a_w > 0
                        else UndefVal(64, is_poison=False)
                    )
            elif len(bb.preds) == 1 and bb.preds[0] in block_out:
                env = dict(block_out[bb.preds[0]])
            else:
                for a_name, a_w in alloca_widths.items():
                    p_inst = provisional_phis[(bb.label, a_name)]
                    assert p_inst.result is not None
                    env[a_name] = SSARef(p_inst.result, a_w)

            new_insts: list[IRInst] = []
            for inst in bb.insts:
                _substitute_inst(inst, subst)
                if (
                    inst.kind == "store"
                    and isinstance(inst.args[1], SSARef)
                    and inst.args[1].name in alloca_widths
                ):
                    ptr_name = inst.args[1].name
                    stored_val = inst.args[0]
                    if isinstance(stored_val, SSARef) and ptr_name in fn.var_names:
                        fn.var_names.setdefault(stored_val.name, fn.var_names[ptr_name])
                    env[ptr_name] = stored_val
                    continue
                if (
                    inst.kind == "load"
                    and isinstance(inst.args[0], SSARef)
                    and inst.args[0].name in alloca_widths
                ):
                    ptr_name = inst.args[0].name
                    if inst.result is not None:
                        cur_val = env[ptr_name]
                        subst[inst.result] = cur_val
                        if ptr_name in fn.var_names and isinstance(cur_val, SSARef):
                            fn.var_names.setdefault(cur_val.name, fn.var_names[ptr_name])
                    continue
                if inst.kind == "alloca" and inst.result in alloca_widths:
                    continue
                if (
                    inst.kind == "call"
                    and inst.extra.get("callee", "").startswith("llvm.lifetime.")
                    and any(
                        isinstance(a, SSARef) and a.name in alloca_widths for a in inst.args
                    )
                ):
                    continue
                new_insts.append(inst)

            bb.insts = new_insts
            block_out[bb.label] = env

        # 4. Wire incoming operands of provisional phis across ALL predecessors (including loop back-edges!)
        for bb in fn.blocks:
            if len(bb.preds) >= 2:
                placed_for_bb: list[IRInst] = []
                for a_name, a_w in alloca_widths.items():
                    p_inst = provisional_phis[(bb.label, a_name)]
                    inc: list[tuple[IRValue, str]] = []
                    for pred_lbl in bb.preds:
                        pred_val = block_out.get(pred_lbl, {}).get(
                            a_name, UndefVal(a_w if a_w > 0 else 64, is_poison=False)
                        )
                        inc.append((pred_val, pred_lbl))
                    p_inst.extra["incoming"] = inc
                    p_inst.args = tuple(v for v, _ in inc)
                    placed_for_bb.append(p_inst)
                bb.insts = placed_for_bb + bb.insts

        # 5. Iteratively eliminate trivial phis (Braun et al., CC 2013, Algorithm 2)
        trivial_changed = True
        while trivial_changed:
            trivial_changed = False
            for bb in fn.blocks:
                kept_insts: list[IRInst] = []
                for inst in bb.insts:
                    _substitute_inst(inst, subst)
                    if inst.kind == "phi" and inst.result is not None:
                        self_ref = SSARef(inst.result, inst.width)
                        unique_non_self: list[IRValue] = []
                        for v, _ in inst.extra.get("incoming", []):
                            if v == self_ref:
                                continue
                            if v not in unique_non_self:
                                unique_non_self.append(v)
                        if len(unique_non_self) == 1:
                            subst[inst.result] = unique_non_self[0]
                            if (
                                inst.result in fn.var_names
                                and isinstance(unique_non_self[0], SSARef)
                            ):
                                fn.var_names.setdefault(
                                    unique_non_self[0].name, fn.var_names[inst.result]
                                )
                            trivial_changed = True
                            continue
                    kept_insts.append(inst)
                bb.insts = kept_insts

        # Prune unused synthetic m2r phis so blocks stay minimal
        used_ssa: set[str] = set()
        for bb in fn.blocks:
            for inst in bb.insts:
                for a in inst.args:
                    if isinstance(a, SSARef):
                        used_ssa.add(a.name)
        for bb in fn.blocks:
            bb.insts = [
                inst
                for inst in bb.insts
                if not (
                    inst.kind == "phi"
                    and inst.result is not None
                    and inst.result.startswith("%m2r.phi.")
                    and inst.result not in used_ssa
                )
            ]

    # 6. Lift pure diamond ternary CFGs into `select`
    changed = True
    while changed:
        changed = False
        _rebuild_cfg(fn)
        bb_map = {bb.label: bb for bb in fn.blocks}

        for head in list(fn.blocks):
            if (
                not head.insts
                or head.insts[-1].kind != "br"
                or not head.insts[-1].extra.get("conditional")
            ):
                continue
            cond = head.insts[-1].args[0]
            t_lbl = head.insts[-1].extra["true_bb"]
            f_lbl = head.insts[-1].extra["false_bb"]
            t_bb = bb_map.get(t_lbl)
            f_bb = bb_map.get(f_lbl)
            if t_bb is None or f_bb is None or t_lbl == f_lbl:
                continue
            if t_bb.preds != [head.label] or f_bb.preds != [head.label]:
                continue
            if len(t_bb.succs) != 1 or len(f_bb.succs) != 1 or t_bb.succs[0] != f_bb.succs[0]:
                continue
            join_lbl = t_bb.succs[0]
            join_bb = bb_map.get(join_lbl)
            if join_bb is None or set(join_bb.preds) != {t_lbl, f_lbl}:
                continue

            t_body = t_bb.insts[:-1]
            f_body = f_bb.insts[:-1]
            if any(not _is_safe_to_speculate(ins) for ins in t_body + f_body):
                continue

            phis: list[IRInst] = []
            rest_join: list[IRInst] = []
            for inst in join_bb.insts:
                if inst.kind == "phi" and not rest_join:
                    phis.append(inst)
                else:
                    rest_join.append(inst)
            if not phis or any(p.width <= 0 for p in phis):
                continue

            selects: list[IRInst] = []
            br_line = head.insts[-1].line_no
            br_col = head.insts[-1].col_no
            for p in phis:
                inc_by_lbl: dict[str, IRValue] = {lbl: val for val, lbl in p.extra["incoming"]}
                if t_lbl not in inc_by_lbl or f_lbl not in inc_by_lbl:
                    selects = []
                    break
                sel_line = p.line_no if p.line_no > 0 else br_line
                sel_col = p.col_no if p.col_no > 0 else br_col
                selects.append(
                    IRInst(
                        result=p.result,
                        kind="op",
                        width=p.width,
                        op=Op.SELECT,
                        args=(cond, inc_by_lbl[t_lbl], inc_by_lbl[f_lbl]),
                        line_no=sel_line,
                        col_no=sel_col,
                        raw=(
                            f"{p.result} = select i1 {cond}, "
                            f"i{p.width} {inc_by_lbl[t_lbl]}, i{p.width} {inc_by_lbl[f_lbl]}"
                        ),
                    )
                )
            if not selects:
                continue

            head.insts = head.insts[:-1] + t_body + f_body + selects + rest_join
            for bb in fn.blocks:
                for inst in bb.insts:
                    if inst.kind == "phi" and "incoming" in inst.extra:
                        inst.extra["incoming"] = [
                            (v, head.label if lbl == join_lbl else lbl)
                            for v, lbl in inst.extra["incoming"]
                        ]
                        inst.args = tuple(v for v, _ in inst.extra["incoming"])
            fn.blocks = [bb for bb in fn.blocks if bb.label not in (t_lbl, f_lbl, join_lbl)]
            changed = True
            break

    # Propagate variable names across integer width casts (`zext`/`sext`/`trunc`)
    for bb in fn.blocks:
        for inst in bb.insts:
            if (
                inst.kind == "cast_width"
                and inst.result is not None
                and inst.args
                and isinstance(inst.args[0], SSARef)
                and inst.args[0].name in fn.var_names
            ):
                fn.var_names.setdefault(inst.result, fn.var_names[inst.args[0].name])

    _canonicalize_ir_icmps_and_selects(fn)
    _rebuild_cfg(fn)


def _join_multiline_body(
    lines: list[str],
    start_idx: int,
    di_locs: dict[str, tuple[int, int]],
    di_vars: dict[str, str],
    fn_var_names: dict[str, str],
) -> tuple[list[tuple[int, int, str]], int]:
    """Read function body lines up to closing `}`, joining multi-line instructions
    while harvesting `!dbg` source locations and `DILocalVariable` names.
    """
    out: list[tuple[int, int, str]] = []
    i = start_idx
    n = len(lines)
    while i < n:
        raw = lines[i]
        dm = _DBG_INTRINSIC_RE.search(raw)
        if dm:
            reg = dm.group(1) or dm.group(3)
            vid = dm.group(2) or dm.group(4)
            if reg and vid and vid in di_vars:
                fn_var_names[reg] = di_vars[vid]
            i += 1
            continue

        clean = _strip_metadata_and_comments(raw)
        if clean == "}":
            return out, i
        if not clean or clean.startswith("#dbg_"):
            i += 1
            continue

        line_no = i + 1
        col_no = 0
        loc_m = _DBG_ATTACH_RE.search(raw)
        if loc_m and loc_m.group(1) in di_locs:
            dl_line, dl_col = di_locs[loc_m.group(1)]
            if dl_line > 0:
                line_no, col_no = dl_line, dl_col

        acc = [clean]
        balance = (
            clean.count("[")
            - clean.count("]")
            + clean.count("(")
            - clean.count(")")
        )
        while balance > 0 and (i + 1) < n:
            i += 1
            nxt_raw = lines[i]
            if loc_m is None:
                loc_m = _DBG_ATTACH_RE.search(nxt_raw)
                if loc_m and loc_m.group(1) in di_locs:
                    dl_line, dl_col = di_locs[loc_m.group(1)]
                    if dl_line > 0:
                        line_no, col_no = dl_line, dl_col
            nxt = _strip_metadata_and_comments(nxt_raw)
            if nxt:
                acc.append(nxt)
                balance += (
                    nxt.count("[")
                    - nxt.count("]")
                    + nxt.count("(")
                    - nxt.count(")")
                )
        out.append((line_no, col_no, " ".join(acc)))
        i += 1
    return out, i


def parse_llvm_ir(text: str, source_file: str = "<memory>", promote: bool = True) -> IRModule:
    """Parse textual LLVM IR into an IRModule with optional DWARF `!dbg` source locations."""
    functions: list[IRFunction] = []
    struct_arrays: dict[tuple[str, int], int] = {}
    di_locs: dict[str, tuple[int, int]] = {}
    di_vars: dict[str, str] = {}
    lines = text.splitlines()

    # First pass: collect struct fixed-array fields and `!DILocation` / `!DILocalVariable` nodes
    for raw_line in lines:
        stripped = raw_line.strip()
        if stripped.startswith("!"):
            lm = _DI_LOC_RE.match(stripped)
            if lm:
                di_locs[lm.group(1)] = (
                    int(lm.group(2)),
                    int(lm.group(3)) if lm.group(3) else 0,
                )
                continue
            vm = _DI_VAR_RE.match(stripped)
            if vm:
                di_vars[vm.group(1)] = vm.group(2)
                continue

        clean = _strip_metadata_and_comments(raw_line)
        sm = _STRUCT_DEF_RE.match(clean)
        if sm:
            sname = sm.group(1)
            fields = _split_top_level_commas(sm.group(2))
            for f_idx, f_ty in enumerate(fields):
                am = re.match(r"^\[(\d+)\s+x\s+([^\]]+)\]$", f_ty.strip())
                if am:
                    struct_arrays[(sname, f_idx)] = int(am.group(1))

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("define "):
            m = _DEFINE_RE.search(line)
            if not m:
                i += 1
                continue
            fn_name = m.group(1)
            raw_params = m.group(2).strip()
            params: list[tuple[str, int]] = []
            if raw_params:
                ignore_param_attrs = {
                    "noundef",
                    "signext",
                    "zeroext",
                    "nocapture",
                    "readonly",
                    "nonnull",
                    "noalias",
                    "writeonly",
                }
                for idx, part in enumerate(_split_top_level_commas(raw_params)):
                    tokens = [t for t in part.strip().split() if t not in ignore_param_attrs]
                    if not tokens:
                        continue
                    pw = _parse_int_width(tokens[0])
                    pname = tokens[-1] if tokens[-1].startswith("%") else f"%{idx}"
                    params.append((pname, pw))

            blocks: list[IRBlock] = []
            entry_label = "entry"
            cur_bb = IRBlock(label=entry_label)
            blocks.append(cur_bb)
            fn_var_names: dict[str, str] = {}

            body_lines, end_idx = _join_multiline_body(
                lines, i + 1, di_locs, di_vars, fn_var_names
            )
            i = end_idx

            for lno, cno, joined_stmt in body_lines:
                lm = _LABEL_RE.match(joined_stmt)
                if lm and not joined_stmt.startswith(";"):
                    lbl = lm.group(1)
                    if cur_bb.label == entry_label and not cur_bb.insts:
                        cur_bb.label = lbl
                    else:
                        cur_bb = IRBlock(label=lbl)
                        blocks.append(cur_bb)
                else:
                    inst = _parse_inst(joined_stmt, lno, struct_arrays)
                    if inst is not None:
                        if (
                            inst.kind == "call"
                            and inst.extra.get("callee", "").startswith("llvm.dbg.")
                        ):
                            continue
                        inst.col_no = cno
                        cur_bb.insts.append(inst)

            fn = IRFunction(
                name=fn_name,
                params=params,
                blocks=blocks,
                source_file=source_file,
                var_names=fn_var_names,
            )
            if promote:
                promote_ssa_and_selects(fn)
            else:
                _rebuild_cfg(fn)
            functions.append(fn)
        i += 1

    return IRModule(functions=functions, source_file=source_file, struct_array_fields=struct_arrays)


def compile_c_to_ir(
    c_path: str | Path,
    opt_level: str = "unopt",
    wrapv: bool = True,
) -> IRModule:
    """Compile a C source file to LLVM IR via clang (with `-g` line/variable debug info).

    Uses `-fwrapv` by default so signed C arithmetic models real two's-complement
    hardware execution rather than silently assuming `nsw` UB never occurs.
    """
    clang = shutil.which("clang")
    if clang is None:
        raise RuntimeError("clang not found in PATH; install clang or pass .ll LLVM IR files")
    c_path = Path(c_path)
    extra_flags = ["-g", "-fwrapv"] if wrapv else ["-g"]
    if opt_level == "unopt":
        cmd = [
            clang,
            "-S",
            "-emit-llvm",
            *extra_flags,
            "-O1",
            "-Xclang",
            "-disable-llvm-passes",
            "-o",
            "-",
            str(c_path),
        ]
    else:
        cmd = [clang, "-S", "-emit-llvm", *extra_flags, f"-{opt_level}", "-o", "-", str(c_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"clang failed on {c_path}:\n{proc.stderr}")
    return parse_llvm_ir(proc.stdout, source_file=str(c_path), promote=(opt_level == "unopt"))


def load_ir_file(path: str | Path) -> IRModule:
    """Load either a .c file (via clang) or a .ll LLVM IR file."""
    p = Path(path)
    if p.suffix in (".c", ".i"):
        return compile_c_to_ir(p)
    return parse_llvm_ir(p.read_text(encoding="utf-8"), source_file=str(p))
