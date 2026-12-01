"""Command interface for soh.xjtu.xjtu_rw_physics_hybrid."""

if __package__:
    from ._entrypoint import forward
else:
    from _entrypoint import forward

forward(__name__, "soh.xjtu.xjtu_rw_physics_hybrid")
