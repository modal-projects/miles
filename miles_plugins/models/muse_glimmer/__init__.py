"""Muse Glimmer plugins for Miles' raw Megatron backend."""


def muse_glimmer_model_provider(pre_process=True, post_process=True, vp_stage=None, *, args):
    # Importing this package's other modules must not import the model code or Transformer Engine.
    from miles_plugins.models.muse_glimmer.provider import muse_glimmer_model_provider as provider

    return provider(pre_process=pre_process, post_process=post_process, vp_stage=vp_stage, args=args)
