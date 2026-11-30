"""NecroGraft: complex FFN grafts on the upper blocks of a frozen backbone."""

from .activation import NecroComplexActivation, complex_activation, real_activation
from .attach import (GatedGraftBlock, assert_parity, graft_summary,
                     graft_upper_layers, logit_parity, set_lambda)
from .attention import (ComplexGQA, GatedAttentionGraft, born_attention,
                        graft_attention_upper_layers)
from .checkpoint import graft_state, load_graft, save_graft
from .ffn import ComplexFFN, ComplexLinear, RealFFN, to_real

__all__ = [
    "NecroComplexActivation", "complex_activation", "real_activation",
    "GatedGraftBlock", "assert_parity", "graft_summary",
    "graft_upper_layers", "logit_parity", "set_lambda",
    "ComplexFFN", "ComplexLinear", "RealFFN", "to_real",
    "graft_state", "load_graft", "save_graft",
    "ComplexGQA", "GatedAttentionGraft", "born_attention",
    "graft_attention_upper_layers",
]
