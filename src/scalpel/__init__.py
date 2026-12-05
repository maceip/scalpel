"""Scalpel: Profile-Guided Abstract Transformer Synthesis for Static Analysis.

Implements the SimplyTheBest methodology from:
  Dominic Kennedy, Xuanyu Peng, Yuyou Fan, John Regehr, Loris D'Antoni,
  and Ben Greenman. "A Fistful of Abstract Values: Crafting the Transformers
  Compilers Actually Need." POPL 2027.

Adapted specifically for static analysis safety verification and false-positive
elimination across KnownBits (tnum), UConstRange, and SConstRange domains.
"""

from .domains import DomainKind, KnownBits, ReducedProduct, SConstRange, UConstRange

__all__ = [
    "DomainKind",
    "KnownBits",
    "ReducedProduct",
    "SConstRange",
    "UConstRange",
]
__version__ = "0.1.0"
