"""Command interface for soh.release.replay."""

if __package__:
    from ._entrypoint import forward
else:
    from _entrypoint import forward

forward(__name__, "soh.release.replay")
