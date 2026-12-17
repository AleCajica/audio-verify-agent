# src/audio_verify/tools/registry.py

from .alignment import align_signals
#from .level import match_level
#from .metrics import compute_metrics
#from .spectral import spectral_diff

# Catalogue for the LLM
TOOLS = [
    {
        "name": "align_signals",
        "description": "Aligns two audio signals via cross-correlation. Returns the offset, peak confidence, and trimmed signals from overlapping. NO juzga si el offset es aceptable.",
        "parameters": {
            "type": "object",
            "properties": {
                "ref_path": {"type": "string", "description": "Path to reference audio"},
                "out_path": {"type": "string", "description": "Path to output audio"},
                "sample_rate": {"type": "integer"},
                "max_offset_ms": {"type": "number", "default": 50.0}
            },
            "required": ["ref_path", "out_path", "sample_rate"]
        }
    },
]

# Mapa nombre → función real
TOOL_MAP = {
    "align_signals": align_signals,
    #"match_level": match_level,
    #"compute_metrics": compute_metrics,
    #"spectral_diff": spectral_diff,
}