"""Token-level replay audit. Run beside the private original SWE input.

No raw token ids are exported. This is diagnostic only. A later contiguous
match is not an attention cache hit when an earlier position changed.
"""
import json
from difflib import SequenceMatcher

def audit():
    from driver import cases
    for window in ('window','origin','next5'):
        for session,side,seq in cases(None,window):
            for k,(((t,prev,answer,_),prev_info),((t2,ids,_,_),info)) in enumerate(zip(seq,seq[1:]),1):
                prefix=info['context']
                assert t2==t+1 and prefix==info['input']-info['append']
                assert (prev+answer)[:prefix]==ids[:prefix]
                assert prefix==min(len(prev)+len(answer),len(ids)) or (prev+answer)[prefix]!=ids[prefix]
                # Compare only within the changed region. This avoids matching
                # earlier mentions of the same text in the retained history.
                s=ids[prefix:]
                match=SequenceMatcher(a=answer,b=s,autojunk=False).find_longest_match()
                yield dict(window=window,lane=info['lane'],turn=k,previous=prev_info['original'],
                    current=info['original'],pre_n=len(prev),prior_output=len(answer),
                    common=prefix,from_prior_end=len(prev)-prefix,append=len(s),
                    answer_start=match.a,suffix_start=match.b,contiguous=match.size)


if __name__=='__main__':
    print(json.dumps(list(audit()),separators=(',',':')))
