"""Command interface for soh.yohannes.xjtu_ncm_regimes."""

if __package__:
    from ._entrypoint import forward
else:
    from _entrypoint import forward

forward(__name__, "soh.yohannes.xjtu_ncm_regimes")
