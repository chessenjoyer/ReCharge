"""Command interface for soh.xjtu.xjtu_pikan_matched_upgrade."""

if __package__:
    from ._entrypoint import forward
else:
    from _entrypoint import forward

forward(__name__, "soh.xjtu.xjtu_pikan_matched_upgrade")
