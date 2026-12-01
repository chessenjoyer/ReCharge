"""Command interface for soh.liu.pikan_author_honest_blends."""

if __package__:
    from ._entrypoint import forward
else:
    from _entrypoint import forward

forward(__name__, "soh.liu.pikan_author_honest_blends")
