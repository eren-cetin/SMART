"""Samplers that roll a trained model out over a clip, one module per architecture and protocol.

``ar`` (memory-conditioned DiT, chunk by chunk from the memory's draft), ``causal`` (full-history causal
DiT), ``bidir`` (whole-clip joint denoise) and ``millivid`` (Minecraft DiT, DDIM chunks); ``reverse``,
``causal_reverse`` and ``recall`` are the reverse-leg variants the retrieval evals score. The modules stay
separate so that importing one sampler does not pull in another architecture's stack.
"""
