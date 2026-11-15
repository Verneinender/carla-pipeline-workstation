# -*- coding: utf-8 -*-
from typing import Dict, Optional, List
import numpy as np

def choose_mon_frame(cache_dicts: List[Dict[int, np.ndarray]], last_fmon: Optional[int], fid_now: int) -> Optional[int]:
    if not cache_dicts: return last_fmon
    keysets = []
    for d in cache_dicts:
        if not d: return last_fmon
        keysets.append(set(d.keys()))
    common = set.intersection(*keysets) if keysets else set()
    if not common: return last_fmon
    cands = [k for k in common if k <= fid_now]
    if not cands: return last_fmon
    fmon = max(cands)
    return fmon
