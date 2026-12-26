from mbridge.core import register_model

from miles_plugins.models.muse_glimmer.checkpoint import load_hf_checkpoint


@register_model(["muse_glimmer", "muse_glimmer_text"])
class MuseGlimmerBridge:
    """Offline HF initialization; Miles constructs and trains this model in raw mode."""

    def __init__(self, hf_config, make_vocab_size_divisible_by=None):
        self.hf_config = hf_config

    def load_weights(self, models, weights_path, memory_efficient=False):
        """Read local HF text slices directly into Megatron parameters, skipping vision towers."""
        load_hf_checkpoint(models, weights_path)
