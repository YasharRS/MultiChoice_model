"""Compare every eligible lookup loss before any accelerated search is run."""
import time
import numpy as np
from run_unit_selection import HERE,OUT,data,seeds,write,pin
import unit_optimizer as opt
from cached_lookup import CachedCandidateLookup


def main():
    first,meta,ref,human,cache,old,eligible,cells,weighted=data('4class')
    initial=seeds(first,cache,old,eligible)[1][1]
    state=opt.make_state(opt.unit_events(first,initial),cells)
    accelerated=CachedCandidateLookup(first,eligible,cells,opt.candidate_losses)
    results=[]
    for c,ids in enumerate(eligible):
        lookup=opt.change_lookup(state,cells,c,1)
        t=time.perf_counter();before=opt.candidate_losses(first,ids,lookup,state,cells);old_seconds=time.perf_counter()-t
        t=time.perf_counter();after=accelerated(first,ids,lookup,state,cells);new_seconds=time.perf_counter()-t
        np.testing.assert_array_equal(before,after)
        results.append(dict(option=c,candidates=len(ids),bitwise_equal=True,original_seconds=old_seconds,cached_seconds=new_seconds))
    write(OUT/'lookup_acceleration_QA.json',dict(status='passed',all_candidates_checked=sum(map(len,eligible)),
        cached_bytes=accelerated.bytes,bitwise_equal_all_losses=True,algorithm_changed=False,
        immutable_first_bins_only=True,cases=results,code=pin(HERE/'cached_lookup.py'),verifier=pin(__file__)))
    print(dict(status='passed',cases=results,cached_bytes=accelerated.bytes))


if __name__=='__main__':main()
