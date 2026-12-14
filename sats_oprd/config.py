"""SATS knobs, read from verl's actor config (``sats_*`` keys) or batch meta_info."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields

from sats_oprd.loss import HEAD_ALIGNS, SATS_LOSS_TYPES
from sats_oprd.regions import QUERY_POSITIONS, REGION_MODES

LAYER_SPECS = ("quartiles", "last", "all")
TEACHER_REGION_MODES = ("waad",)
COEF_MODES = ("fixed", "match")


@dataclass(frozen=True)
class SatsConfig:
    coef: float = 1.0
    coef_mode: str = "fixed"
    layers: str = "quartiles"
    regions: str = "step"
    positions: str = "last_k"
    last_k: int = 2000
    window: int = 64
    min_region_tokens: int = 1
    key_bin: int = 1
    loss: str = "mse"
    chunk: int = 256
    head_groups: int = 0
    head_align: str = "index"
    amad_temperature: float = 1.0
    waad_heads: str = ""
    waad_head_share: float = 0.3
    waad_window: int = 10
    sample_queries: int = 100
    sample_seed: int = 0
    seekr_heads: str = ""
    seekr_domain: str = ""
    value_relation: bool = False
    target_dtype: str = "float32"

    def __post_init__(self):
        if self.regions not in REGION_MODES + TEACHER_REGION_MODES:
            raise ValueError(f"sats_regions must be one of {REGION_MODES + TEACHER_REGION_MODES}, got {self.regions!r}")
        if self.coef_mode not in COEF_MODES:
            raise ValueError(f"sats_coef_mode must be one of {COEF_MODES}, got {self.coef_mode!r}")
        if self.regions == "waad" and not self.waad_heads:
            raise ValueError("sats_regions=waad needs sats_waad_heads, a head ranking such as data/latent_mopd/waad/head_ranking.json")
        if self.positions not in QUERY_POSITIONS:
            raise ValueError(f"sats_positions must be one of {QUERY_POSITIONS}, got {self.positions!r}")
        if self.loss not in SATS_LOSS_TYPES:
            raise ValueError(f"sats_loss must be one of {SATS_LOSS_TYPES}, got {self.loss!r}")
        if self.key_bin < 1 or self.last_k < 1 or self.window < 1 or self.chunk < 1:
            raise ValueError("sats_key_bin, sats_last_k, sats_window and sats_chunk must be positive")
        if self.head_groups < 0:
            raise ValueError("sats_head_groups must be 0 (keep every head) or a positive number of head groups")
        if self.head_align not in HEAD_ALIGNS:
            raise ValueError(f"sats_head_align must be one of {HEAD_ALIGNS}, got {self.head_align!r}")
        if self.amad_temperature <= 0:
            raise ValueError("sats_amad_temperature must be positive")
        if self.head_align == "amad" and self.head_groups:
            raise ValueError("sats_head_align=amad aligns individual heads; set sats_head_groups=0")
        if self.sample_queries < 1:
            raise ValueError("sats_sample_queries must be positive")
        if self.loss == "seekr" and not (
            self.regions == "sampled" and self.seekr_heads and self.key_bin == 1 and self.head_groups == 0 and self.head_align == "index"
        ):
            raise ValueError("sats_loss=seekr needs sats_regions=sampled, sats_seekr_heads, sats_key_bin=1, sats_head_groups=0 and sats_head_align=index")
        if self.value_relation and (self.loss == "seekr" or self.head_align != "index"):
            raise ValueError("sats_value_relation pools every KV head's value relation; it needs sats_loss mse or kl and sats_head_align=index")
        if self.target_dtype not in ("float32", "bfloat16"):
            raise ValueError(f"sats_target_dtype must be float32 or bfloat16, got {self.target_dtype!r}")

    @classmethod
    def from_mapping(cls, mapping, prefix: str = "sats_") -> "SatsConfig":
        values = {}
        for f in fields(cls):
            value = mapping.get(prefix + f.name, None)
            if value is not None:
                values[f.name] = _as_bool(value) if isinstance(f.default, bool) else type(f.default)(value)
        return cls(**values)

    def to_meta(self, prefix: str = "sats_") -> dict:
        return {prefix + k: v for k, v in asdict(self).items()}


def _as_bool(value) -> bool:
    """A boolean knob from a bool or its string form."""
    if isinstance(value, str):
        if value.strip().lower() not in ("true", "false", "1", "0"):
            raise ValueError(f"expected a boolean, got {value!r}")
        return value.strip().lower() in ("true", "1")
    return bool(value)


def resolve_layers(spec: str, num_layers: int) -> list[int]:
    """Layer indices for a spec: ``quartiles[:n]``, ``last``, ``all`` or a comma list."""
    spec = str(spec).strip()
    if spec == "last":
        return [num_layers - 1]
    if spec == "all":
        return list(range(num_layers))
    if spec.startswith("quartiles"):
        ends = sorted({round((i + 1) * num_layers / 4) - 1 for i in range(4)})
        if ":" in spec:
            ends = ends[-int(spec.split(":", 1)[1]):]
        return ends
    layers = sorted({int(x) for x in spec.split(",") if x.strip()})
    if not layers or layers[0] < 0 or layers[-1] >= num_layers:
        raise ValueError(f"sats_layers {spec!r} out of range for {num_layers} layers")
    return layers
