"""Command interface for soh.liu.pikan_final_benchmark_report."""

if __package__:
    from ._entrypoint import forward
else:
    from _entrypoint import forward

forward(__name__, "soh.liu.pikan_final_benchmark_report")
