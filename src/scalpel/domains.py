"""Abstract domains for lightweight integer static analysis.

Implements the three lattice domains from SimplyTheBest (POPL 2027, Section 3.1):
  - KnownBits (equivalent to Linux eBPF verifier tnum)
  - UConstRange (non-wrapping unsigned integer interval lattice)
  - SConstRange (non-wrapping signed integer interval lattice)

Plus an exact-bounds ReducedProduct combining all three domains for discharging
static analysis safety obligations (div-by-zero, shift-UB, buffer-OOB,
alignment, integer overflow, and assertions).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import math
from typing import Any


class DomainKind(StrEnum):
    KNOWN_BITS = "kb"
    UCONST_RANGE = "ucr"
    SCONST_RANGE = "scr"

    @property
    def display_name(self) -> str:
        return {
            DomainKind.KNOWN_BITS: "KnownBits",
            DomainKind.UCONST_RANGE: "UConstRange",
            DomainKind.SCONST_RANGE: "SConstRange",
        }[self]


def bitmask(width: int) -> int:
    if width <= 0:
        raise ValueError(f"bitwidth must be positive, got {width}")
    return (1 << width) - 1


def to_unsigned(val: int, width: int) -> int:
    return val & bitmask(width)


def to_signed(val: int, width: int) -> int:
    u = val & bitmask(width)
    sign_bit = 1 << (width - 1)
    return u - (1 << width) if (u & sign_bit) else u


def signed_min(width: int) -> int:
    return -(1 << (width - 1))


def signed_max(width: int) -> int:
    return (1 << (width - 1)) - 1


def _min_kb_ge(width: int, zeros: int, ones: int, bound: int) -> int | None:
    """Smallest unsigned w-bit integer x >= bound in γ(KnownBits(w, zeros, ones)).

    Runs in O(width) bit operations (Warren, Hacker's Delight §4-3).
    Assumes (zeros & ones) == 0 and 0 <= bound <= 2^width - 1.
    """
    m = bitmask(width)
    if bound <= 0:
        return ones & m
    if bound > m:
        return None

    prefix = 0
    last_free_zero = -1

    for i in range(width - 1, -1, -1):
        b = (bound >> i) & 1
        is_z = (zeros >> i) & 1
        is_o = (ones >> i) & 1
        low_mask = (1 << i) - 1

        if is_o:
            if b == 0:
                return prefix | (1 << i) | (ones & low_mask)
            prefix |= 1 << i
        elif is_z:
            if b == 1:
                if last_free_zero < 0:
                    return None
                j = last_free_zero
                high_mask = m ^ ((1 << (j + 1)) - 1)
                j_low_mask = (1 << j) - 1
                return (prefix & high_mask) | (1 << j) | (ones & j_low_mask)
        else:
            if b == 0:
                last_free_zero = i
            else:
                prefix |= 1 << i

    return prefix


def _max_kb_le(width: int, zeros: int, ones: int, bound: int) -> int | None:
    """Largest unsigned w-bit integer x <= bound in γ(KnownBits(w, zeros, ones)).

    Exact bitwise De Morgan dual of `_min_kb_ge`.
    """
    m = bitmask(width)
    if bound < 0:
        return None
    if bound >= m:
        return (~zeros) & m
    dual = _min_kb_ge(width, ones, zeros, (~bound) & m)
    return ((~dual) & m) if dual is not None else None


@dataclass(frozen=True)
class KnownBits:
    """Tristate bitvector domain: each bit is known 0, known 1, or unknown (?).

    When (zeros & ones) != 0, the element represents bottom (empty concrete set).
    Canonical bottom has zeros == ones == bitmask(width).
    """

    width: int
    zeros: int
    ones: int

    def __post_init__(self) -> None:
        m = bitmask(self.width)
        z = self.zeros & m
        o = self.ones & m
        if z & o:
            object.__setattr__(self, "zeros", m)
            object.__setattr__(self, "ones", m)
        else:
            object.__setattr__(self, "zeros", z)
            object.__setattr__(self, "ones", o)

    @classmethod
    def top(cls, width: int) -> KnownBits:
        return cls(width, 0, 0)

    @classmethod
    def bottom(cls, width: int) -> KnownBits:
        m = bitmask(width)
        return cls(width, m, m)

    @classmethod
    def constant(cls, width: int, value: int) -> KnownBits:
        m = bitmask(width)
        u = value & m
        return cls(width, (~u) & m, u)

    @classmethod
    def from_str(cls, s: str) -> KnownBits:
        """Parse MSB-first tristate string like '??00', '0110', or '⊥8'."""
        s = s.strip().replace("_", "")
        if s.startswith(("⊥", "bot:")):
            w = int(s[1:] if s.startswith("⊥") else s[4:])
            return cls.bottom(w)
        width = len(s)
        zeros = 0
        ones = 0
        for ch in s:
            zeros <<= 1
            ones <<= 1
            if ch == "0":
                zeros |= 1
            elif ch == "1":
                ones |= 1
            elif ch in ("?", "x", "X"):
                pass
            else:
                raise ValueError(f"Invalid KnownBits char {ch!r} in {s!r}")
        return cls(width, zeros, ones)

    @classmethod
    def from_concrete_set(cls, width: int, values: list[int] | set[int]) -> KnownBits:
        if not values:
            return cls.bottom(width)
        m = bitmask(width)
        all_ones = m
        all_zeros = m
        for v in values:
            u = v & m
            all_ones &= u
            all_zeros &= (~u) & m
        return cls(width, all_zeros, all_ones)

    @property
    def is_bottom(self) -> bool:
        return (self.zeros & self.ones) != 0

    @property
    def is_top(self) -> bool:
        return self.zeros == 0 and self.ones == 0

    @property
    def is_constant(self) -> bool:
        return (not self.is_bottom) and ((self.zeros | self.ones) == bitmask(self.width))

    @property
    def constant_value(self) -> int | None:
        return self.ones if self.is_constant else None

    @property
    def is_zero(self) -> bool:
        return (not self.is_bottom) and self.zeros == bitmask(self.width)

    @property
    def is_non_zero(self) -> bool:
        return self.is_bottom or (self.ones != 0)

    @property
    def is_non_negative(self) -> bool:
        if self.is_bottom:
            return True
        return bool((self.zeros >> (self.width - 1)) & 1)

    @property
    def is_negative(self) -> bool:
        if self.is_bottom:
            return True
        return bool((self.ones >> (self.width - 1)) & 1)

    def count_trailing_zeros(self) -> int:
        if self.is_bottom:
            return self.width
        count = 0
        z = self.zeros
        while count < self.width and (z & 1):
            count += 1
            z >>= 1
        return count

    def count_trailing_ones(self) -> int:
        if self.is_bottom:
            return self.width
        count = 0
        o = self.ones
        while count < self.width and (o & 1):
            count += 1
            o >>= 1
        return count

    def count_leading_zeros(self) -> int:
        if self.is_bottom:
            return self.width
        count = 0
        for i in range(self.width - 1, -1, -1):
            if (self.zeros >> i) & 1:
                count += 1
            else:
                break
        return count

    def leq(self, other: KnownBits) -> bool:
        """Return True iff self ⊑ other (γ(self) ⊆ γ(other))."""
        if self.width != other.width:
            raise ValueError(f"Width mismatch: {self.width} vs {other.width}")
        if self.is_bottom:
            return True
        if other.is_bottom:
            return False
        return (other.zeros & ~self.zeros) == 0 and (other.ones & ~self.ones) == 0

    def meet(self, other: KnownBits) -> KnownBits:
        if self.width != other.width:
            raise ValueError(f"Width mismatch: {self.width} vs {other.width}")
        return KnownBits(self.width, self.zeros | other.zeros, self.ones | other.ones)

    def join(self, other: KnownBits) -> KnownBits:
        if self.width != other.width:
            raise ValueError(f"Width mismatch: {self.width} vs {other.width}")
        if self.is_bottom:
            return other
        if other.is_bottom:
            return self
        return KnownBits(self.width, self.zeros & other.zeros, self.ones & other.ones)

    def contains(self, concrete_unsigned: int) -> bool:
        if self.is_bottom:
            return False
        u = concrete_unsigned & bitmask(self.width)
        return (u & self.zeros) == 0 and (u & self.ones) == self.ones

    def concretize(self) -> list[int]:
        """Enumerate concrete values (only for small bitwidths)."""
        if self.is_bottom:
            return []
        m = bitmask(self.width)
        unknown = m & ~(self.zeros | self.ones)
        unknown_bits = [i for i in range(self.width) if (unknown >> i) & 1]
        if len(unknown_bits) > 16:
            raise ValueError(f"Too many unknown bits ({len(unknown_bits)}) to concretize")
        out: list[int] = []
        base = self.ones
        for mask_idx in range(1 << len(unknown_bits)):
            val = base
            for bit_pos, b in enumerate(unknown_bits):
                if (mask_idx >> bit_pos) & 1:
                    val |= 1 << b
            out.append(val)
        return out

    def precision_bits(self) -> float:
        if self.is_bottom:
            return float(self.width)
        return float((self.zeros | self.ones).bit_count())

    def to_str(self) -> str:
        if self.is_bottom:
            return f"⊥{self.width}"
        chars = []
        for i in range(self.width - 1, -1, -1):
            if (self.zeros >> i) & 1:
                chars.append("0")
            elif (self.ones >> i) & 1:
                chars.append("1")
            else:
                chars.append("?")
        return "".join(chars)

    def __str__(self) -> str:
        if self.width <= 16 or self.is_bottom:
            return self.to_str()
        return f"KB{self.width}(z=0x{self.zeros:x},o=0x{self.ones:x})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": DomainKind.KNOWN_BITS.value,
            "width": self.width,
            "zeros": self.zeros,
            "ones": self.ones,
            "is_bottom": self.is_bottom,
            "str": self.to_str() if self.width <= 64 else None,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> KnownBits:
        if d.get("is_bottom", False):
            return cls.bottom(int(d["width"]))
        return cls(int(d["width"]), int(d["zeros"]), int(d["ones"]))


@dataclass(frozen=True)
class UConstRange:
    """Non-wrapping unsigned integer interval [lo, hi] over [0, 2^width - 1]."""

    width: int
    lo: int
    hi: int
    is_bottom: bool = False

    def __post_init__(self) -> None:
        m = bitmask(self.width)
        if self.is_bottom or self.lo > self.hi:
            object.__setattr__(self, "lo", 1)
            object.__setattr__(self, "hi", 0)
            object.__setattr__(self, "is_bottom", True)
        else:
            lo = max(0, min(m, self.lo))
            hi = max(0, min(m, self.hi))
            if lo > hi:
                object.__setattr__(self, "lo", 1)
                object.__setattr__(self, "hi", 0)
                object.__setattr__(self, "is_bottom", True)
            else:
                object.__setattr__(self, "lo", lo)
                object.__setattr__(self, "hi", hi)
                object.__setattr__(self, "is_bottom", False)

    @classmethod
    def top(cls, width: int) -> UConstRange:
        return cls(width, 0, bitmask(width), False)

    @classmethod
    def bottom(cls, width: int) -> UConstRange:
        return cls(width, 1, 0, True)

    @classmethod
    def constant(cls, width: int, value: int) -> UConstRange:
        u = to_unsigned(value, width)
        return cls(width, u, u, False)

    @classmethod
    def from_concrete_set(cls, width: int, values: list[int] | set[int]) -> UConstRange:
        if not values:
            return cls.bottom(width)
        m = bitmask(width)
        us = [v & m for v in values]
        return cls(width, min(us), max(us), False)

    @property
    def is_top(self) -> bool:
        return (not self.is_bottom) and self.lo == 0 and self.hi == bitmask(self.width)

    @property
    def is_constant(self) -> bool:
        return (not self.is_bottom) and self.lo == self.hi

    @property
    def constant_value(self) -> int | None:
        return self.lo if self.is_constant else None

    @property
    def is_non_zero(self) -> bool:
        return self.is_bottom or self.lo > 0

    def leq(self, other: UConstRange) -> bool:
        if self.width != other.width:
            raise ValueError(f"Width mismatch: {self.width} vs {other.width}")
        if self.is_bottom:
            return True
        if other.is_bottom:
            return False
        return other.lo <= self.lo and self.hi <= other.hi

    def meet(self, other: UConstRange) -> UConstRange:
        if self.width != other.width:
            raise ValueError(f"Width mismatch: {self.width} vs {other.width}")
        if self.is_bottom or other.is_bottom:
            return UConstRange.bottom(self.width)
        lo = max(self.lo, other.lo)
        hi = min(self.hi, other.hi)
        if lo > hi:
            return UConstRange.bottom(self.width)
        return UConstRange(self.width, lo, hi, False)

    def join(self, other: UConstRange) -> UConstRange:
        if self.width != other.width:
            raise ValueError(f"Width mismatch: {self.width} vs {other.width}")
        if self.is_bottom:
            return other
        if other.is_bottom:
            return self
        return UConstRange(self.width, min(self.lo, other.lo), max(self.hi, other.hi), False)

    def contains(self, concrete_unsigned: int) -> bool:
        if self.is_bottom:
            return False
        u = to_unsigned(concrete_unsigned, self.width)
        return self.lo <= u <= self.hi

    def concretize(self) -> list[int]:
        if self.is_bottom:
            return []
        if (self.hi - self.lo) > 65536:
            raise ValueError("Range too large to concretize")
        return list(range(self.lo, self.hi + 1))

    def precision_bits(self) -> float:
        """Fractional bits of precision: width - log2(|γ(r)|) (Section 6.3)."""
        if self.is_bottom:
            return float(self.width)
        size = self.hi - self.lo + 1
        return float(self.width) - math.log2(size)

    def __str__(self) -> str:
        if self.is_bottom:
            return f"u⊥{self.width}"
        return f"u{self.width}[{self.lo}, {self.hi}]"

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": DomainKind.UCONST_RANGE.value,
            "width": self.width,
            "lo": self.lo,
            "hi": self.hi,
            "is_bottom": self.is_bottom,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> UConstRange:
        return cls(int(d["width"]), int(d["lo"]), int(d["hi"]), bool(d.get("is_bottom", False)))


@dataclass(frozen=True)
class SConstRange:
    """Non-wrapping signed integer interval [lo, hi] over [-2^(w-1), 2^(w-1)-1]."""

    width: int
    lo: int
    hi: int
    is_bottom: bool = False

    def __post_init__(self) -> None:
        smin = signed_min(self.width)
        smax = signed_max(self.width)
        if self.is_bottom or self.lo > self.hi:
            object.__setattr__(self, "lo", 1)
            object.__setattr__(self, "hi", 0)
            object.__setattr__(self, "is_bottom", True)
        else:
            lo = max(smin, min(smax, self.lo))
            hi = max(smin, min(smax, self.hi))
            if lo > hi:
                object.__setattr__(self, "lo", 1)
                object.__setattr__(self, "hi", 0)
                object.__setattr__(self, "is_bottom", True)
            else:
                object.__setattr__(self, "lo", lo)
                object.__setattr__(self, "hi", hi)
                object.__setattr__(self, "is_bottom", False)

    @classmethod
    def top(cls, width: int) -> SConstRange:
        return cls(width, signed_min(width), signed_max(width), False)

    @classmethod
    def bottom(cls, width: int) -> SConstRange:
        return cls(width, 1, 0, True)

    @classmethod
    def constant(cls, width: int, value: int) -> SConstRange:
        s = to_signed(value, width)
        return cls(width, s, s, False)

    @classmethod
    def from_concrete_set(cls, width: int, values: list[int] | set[int]) -> SConstRange:
        if not values:
            return cls.bottom(width)
        ss = [to_signed(v, width) for v in values]
        return cls(width, min(ss), max(ss), False)

    @property
    def is_top(self) -> bool:
        return (
            (not self.is_bottom)
            and self.lo == signed_min(self.width)
            and self.hi == signed_max(self.width)
        )

    @property
    def is_constant(self) -> bool:
        return (not self.is_bottom) and self.lo == self.hi

    @property
    def constant_value(self) -> int | None:
        return to_unsigned(self.lo, self.width) if self.is_constant else None

    @property
    def is_non_zero(self) -> bool:
        return self.is_bottom or self.lo > 0 or self.hi < 0

    def leq(self, other: SConstRange) -> bool:
        if self.width != other.width:
            raise ValueError(f"Width mismatch: {self.width} vs {other.width}")
        if self.is_bottom:
            return True
        if other.is_bottom:
            return False
        return other.lo <= self.lo and self.hi <= other.hi

    def meet(self, other: SConstRange) -> SConstRange:
        if self.width != other.width:
            raise ValueError(f"Width mismatch: {self.width} vs {other.width}")
        if self.is_bottom or other.is_bottom:
            return SConstRange.bottom(self.width)
        lo = max(self.lo, other.lo)
        hi = min(self.hi, other.hi)
        if lo > hi:
            return SConstRange.bottom(self.width)
        return SConstRange(self.width, lo, hi, False)

    def join(self, other: SConstRange) -> SConstRange:
        if self.width != other.width:
            raise ValueError(f"Width mismatch: {self.width} vs {other.width}")
        if self.is_bottom:
            return other
        if other.is_bottom:
            return self
        return SConstRange(self.width, min(self.lo, other.lo), max(self.hi, other.hi), False)

    def contains(self, concrete_unsigned: int) -> bool:
        if self.is_bottom:
            return False
        s = to_signed(concrete_unsigned, self.width)
        return self.lo <= s <= self.hi

    def concretize(self) -> list[int]:
        if self.is_bottom:
            return []
        if (self.hi - self.lo) > 65536:
            raise ValueError("Range too large to concretize")
        return [to_unsigned(s, self.width) for s in range(self.lo, self.hi + 1)]

    def precision_bits(self) -> float:
        if self.is_bottom:
            return float(self.width)
        size = self.hi - self.lo + 1
        return float(self.width) - math.log2(size)

    def __str__(self) -> str:
        if self.is_bottom:
            return f"s⊥{self.width}"
        return f"s{self.width}[{self.lo}, {self.hi}]"

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": DomainKind.SCONST_RANGE.value,
            "width": self.width,
            "lo": self.lo,
            "hi": self.hi,
            "is_bottom": self.is_bottom,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SConstRange:
        return cls(int(d["width"]), int(d["lo"]), int(d["hi"]), bool(d.get("is_bottom", False)))


DomainVal = KnownBits | UConstRange | SConstRange


def domain_leq(a: DomainVal, b: DomainVal) -> bool:
    """Type-safe lattice order check `a ⊑ b` across matching DomainVal instances."""
    if isinstance(a, KnownBits) and isinstance(b, KnownBits):
        return a.leq(b)
    if isinstance(a, UConstRange) and isinstance(b, UConstRange):
        return a.leq(b)
    if isinstance(a, SConstRange) and isinstance(b, SConstRange):
        return a.leq(b)
    raise TypeError(f"Domain mismatch in domain_leq: {type(a).__name__} vs {type(b).__name__}")


def domain_meet(a: DomainVal, b: DomainVal) -> DomainVal:
    """Type-safe lattice meet `a ⊓ b` across matching DomainVal instances."""
    if isinstance(a, KnownBits) and isinstance(b, KnownBits):
        return a.meet(b)
    if isinstance(a, UConstRange) and isinstance(b, UConstRange):
        return a.meet(b)
    if isinstance(a, SConstRange) and isinstance(b, SConstRange):
        return a.meet(b)
    raise TypeError(f"Domain mismatch in domain_meet: {type(a).__name__} vs {type(b).__name__}")


def domain_join(a: DomainVal, b: DomainVal) -> DomainVal:
    """Type-safe lattice join `a ⊔ b` across matching DomainVal instances."""
    if isinstance(a, KnownBits) and isinstance(b, KnownBits):
        return a.join(b)
    if isinstance(a, UConstRange) and isinstance(b, UConstRange):
        return a.join(b)
    if isinstance(a, SConstRange) and isinstance(b, SConstRange):
        return a.join(b)
    raise TypeError(f"Domain mismatch in domain_join: {type(a).__name__} vs {type(b).__name__}")


def domain_top(kind: DomainKind, width: int) -> DomainVal:
    if kind is DomainKind.KNOWN_BITS:
        return KnownBits.top(width)
    if kind is DomainKind.UCONST_RANGE:
        return UConstRange.top(width)
    return SConstRange.top(width)


def domain_bottom(kind: DomainKind, width: int) -> DomainVal:
    if kind is DomainKind.KNOWN_BITS:
        return KnownBits.bottom(width)
    if kind is DomainKind.UCONST_RANGE:
        return UConstRange.bottom(width)
    return SConstRange.bottom(width)


def domain_constant(kind: DomainKind, width: int, value: int) -> DomainVal:
    if kind is DomainKind.KNOWN_BITS:
        return KnownBits.constant(width, value)
    if kind is DomainKind.UCONST_RANGE:
        return UConstRange.constant(width, value)
    return SConstRange.constant(width, value)


def domain_from_dict(d: dict[str, Any]) -> DomainVal:
    kind = DomainKind(d["domain"])
    if kind is DomainKind.KNOWN_BITS:
        return KnownBits.from_dict(d)
    if kind is DomainKind.UCONST_RANGE:
        return UConstRange.from_dict(d)
    return SConstRange.from_dict(d)


def _kb_from_unsigned_interval(width: int, lo: int, hi: int) -> KnownBits:
    """Common high-bit prefix shared by every integer in [lo, hi]."""
    m = bitmask(width)
    diff = (lo ^ hi) & m
    if diff == 0:
        return KnownBits.constant(width, lo)
    k = diff.bit_length()
    common_mask = m ^ ((1 << k) - 1)
    ones = lo & common_mask
    zeros = (~lo) & common_mask
    return KnownBits(width, zeros, ones)


def _signed_range_to_unsigned_segments(width: int, scr: SConstRange) -> list[tuple[int, int]]:
    """Decompose SConstRange into 0, 1, or 2 disjoint unsigned intervals in [0, 2^w - 1]."""
    if scr.is_bottom:
        return []
    m = bitmask(width)
    if scr.lo >= 0:
        return [(scr.lo, scr.hi)]
    if scr.hi < 0:
        return [(to_unsigned(scr.lo, width), to_unsigned(scr.hi, width))]
    # Straddles 0: [0, scr.hi] ∪ [scr.lo + 2^w, 2^w - 1]
    return [(0, scr.hi), (to_unsigned(scr.lo, width), m)]


@dataclass(frozen=True)
class ReducedProduct:
    """Exact-bounds reduced product of KnownBits x UConstRange x SConstRange.

    Computes exact emptiness (`is_bottom`), exact unsigned bounds (`ucr`), and
    exact signed bounds (`scr`) over `γ(kb) ∩ γ(ucr) ∩ γ(scr)` in O(width) time
    by intersecting half-space interval segments and applying Hacker's Delight
    bit-constrained min/max tightening.
    """

    kb: KnownBits
    ucr: UConstRange
    scr: SConstRange

    @property
    def width(self) -> int:
        return self.kb.width

    @property
    def is_bottom(self) -> bool:
        return self.kb.is_bottom or self.ucr.is_bottom or self.scr.is_bottom

    @classmethod
    def top(cls, width: int) -> ReducedProduct:
        return cls(KnownBits.top(width), UConstRange.top(width), SConstRange.top(width))

    @classmethod
    def bottom(cls, width: int) -> ReducedProduct:
        return cls(KnownBits.bottom(width), UConstRange.bottom(width), SConstRange.bottom(width))

    @classmethod
    def constant(cls, width: int, value: int) -> ReducedProduct:
        return cls(
            KnownBits.constant(width, value),
            UConstRange.constant(width, value),
            SConstRange.constant(width, value),
        )

    def get(self, kind: DomainKind) -> DomainVal:
        if kind is DomainKind.KNOWN_BITS:
            return self.kb
        if kind is DomainKind.UCONST_RANGE:
            return self.ucr
        return self.scr

    def reduce(self) -> ReducedProduct:
        """Mutual Granger reduction across KnownBits, UConstRange, and SConstRange to fixpoint."""
        kb, ucr, scr = self.kb, self.ucr, self.scr
        w = kb.width
        if kb.is_bottom or ucr.is_bottom or scr.is_bottom:
            return ReducedProduct.bottom(w)

        sign_bit = 1 << (w - 1)

        # Iterate until fixpoint (exact bounds converge in 1-2 iterations; bounded by w + 2).
        for _ in range(w + 2):
            if kb.is_bottom or ucr.is_bottom or scr.is_bottom:
                return ReducedProduct.bottom(w)
            prev = (kb, ucr, scr)

            # 1. Decompose γ(ucr) ∩ γ(scr) into sign-homogeneous unsigned segments
            #    (at most 2 segments, neither straddling `sign_bit`, so unsigned & signed orders agree).
            raw_segs: list[tuple[int, int]] = []
            for s_ulo, s_uhi in _signed_range_to_unsigned_segments(w, scr):
                lo = max(ucr.lo, s_ulo)
                hi = min(ucr.hi, s_uhi)
                if lo > hi:
                    continue
                if lo < sign_bit <= hi:
                    raw_segs.append((lo, sign_bit - 1))
                    raw_segs.append((sign_bit, hi))
                else:
                    raw_segs.append((lo, hi))

            # 2. Tighten each segment to exact KnownBits-valid endpoints
            tight_segs: list[tuple[int, int]] = []
            for seg_lo, seg_hi in raw_segs:
                t_lo = _min_kb_ge(w, kb.zeros, kb.ones, seg_lo)
                if t_lo is None or t_lo > seg_hi:
                    continue
                t_hi = _max_kb_le(w, kb.zeros, kb.ones, seg_hi)
                if t_hi is None or t_lo > t_hi:
                    continue
                tight_segs.append((t_lo, t_hi))

            if not tight_segs:
                return ReducedProduct.bottom(w)

            # 3. Project tightened segments back onto UConstRange, SConstRange, and KnownBits
            new_u_lo = min(lo for lo, _ in tight_segs)
            new_u_hi = max(hi for _, hi in tight_segs)
            ucr = ucr.meet(UConstRange(w, new_u_lo, new_u_hi))

            new_s_lo = min(to_signed(lo, w) for lo, _ in tight_segs)
            new_s_hi = max(to_signed(hi, w) for _, hi in tight_segs)
            scr = scr.meet(SConstRange(w, new_s_lo, new_s_hi))

            seg_kb = KnownBits.bottom(w)
            for t_lo, t_hi in tight_segs:
                seg_kb = seg_kb.join(_kb_from_unsigned_interval(w, t_lo, t_hi))
            kb = kb.meet(seg_kb)

            if kb.is_bottom or ucr.is_bottom or scr.is_bottom:
                return ReducedProduct.bottom(w)
            if (kb, ucr, scr) == prev:
                break

        return ReducedProduct(kb, ucr, scr)

    def meet(self, other: ReducedProduct) -> ReducedProduct:
        return ReducedProduct(
            self.kb.meet(other.kb),
            self.ucr.meet(other.ucr),
            self.scr.meet(other.scr),
        ).reduce()

    def join(self, other: ReducedProduct) -> ReducedProduct:
        return ReducedProduct(
            self.kb.join(other.kb),
            self.ucr.join(other.ucr),
            self.scr.join(other.scr),
        ).reduce()

    def contains(self, concrete_unsigned: int) -> bool:
        return (
            self.kb.contains(concrete_unsigned)
            and self.ucr.contains(concrete_unsigned)
            and self.scr.contains(concrete_unsigned)
        )

    @property
    def is_non_zero(self) -> bool:
        return self.kb.is_non_zero or self.ucr.is_non_zero or self.scr.is_non_zero

    def is_aligned_to(self, alignment: int) -> bool:
        """True iff every concrete value is a multiple of power-of-two alignment."""
        if alignment <= 1:
            return True
        if (alignment & (alignment - 1)) != 0:
            raise ValueError(f"Alignment must be a power of 2, got {alignment}")
        if self.is_bottom:
            return True
        required_tz = alignment.bit_length() - 1
        return self.kb.count_trailing_zeros() >= required_tz
