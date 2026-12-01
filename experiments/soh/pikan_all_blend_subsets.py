"""Command interface for soh.liu.pikan_all_blend_subsets."""

if __package__:
    from ._entrypoint import forward
else:
    from _entrypoint import forward

forward(__name__, "soh.liu.pikan_all_blend_subsets")
