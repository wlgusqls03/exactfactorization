"""Small, non-invasive wall/CPU timers for experimental run receipts."""
from contextlib import contextmanager
import json
from pathlib import Path
import time


@contextmanager
def timed_section(totals, name):
    wall, cpu = time.perf_counter(), time.process_time()
    try:
        yield
    finally:
        totals[name+'_seconds'] = totals.get(name+'_seconds', 0.)+time.perf_counter()-wall
        totals[name+'_cpu_seconds'] = totals.get(name+'_cpu_seconds', 0.)+time.process_time()-cpu


def render_receipt(out, timings, files, *, frames, movie_requested):
    """Only writes derived-media metadata; propagation receipts stay untouched."""
    out = Path(out)
    receipt = dict(no_propagation=True, timing=timings,
        cpu_scope='Python process only; ffmpeg subprocess CPU excluded',
        frames=frames, movie_requested=movie_requested,
        outputs=[dict(name=p.name, bytes=p.stat().st_size) for p in files if p.exists()])
    (out/'render_cost.json').write_text(json.dumps(receipt, indent=2)+'\n')
    return receipt
