"""Per-clip noise seed shared by the generation drivers (task_pilot/overnight.py, task_loop/generate.py)."""
import zlib


def clip_seed(base, source_id):
    """Same noise for every row that shares a base seed, independent of batch order or resumption."""
    return (base * 1000003 + zlib.crc32(source_id.encode())) % (2 ** 31)
