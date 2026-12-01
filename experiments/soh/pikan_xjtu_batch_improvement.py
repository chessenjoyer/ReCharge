"""Command interface for soh.liu.pikan_xjtu_batch_improvement."""

if __package__:
    from ._entrypoint import forward
else:
    from _entrypoint import forward

forward(__name__, "soh.liu.pikan_xjtu_batch_improvement")
