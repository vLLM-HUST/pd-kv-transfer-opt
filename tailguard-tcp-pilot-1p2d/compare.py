"""Independent first-token top-k comparisons without target substitution on D."""
import asyncio
import os
import time
import json
from replay import history, ROOT, MODEL, aiohttp


async def compare():
    key=(ROOT/"api.key").read_text().strip()
    async with aiohttp.ClientSession(headers={"Authorization":"Bearer "+key}) as client:
        for t,ids,out,_ in history(dict(session="check-31",warmup=3,stop_exclusive=5)):
            for mode in ("full","tcp"):
                salt=os.urandom(32).hex()
                base=dict(model=MODEL,prompt=ids,temperature=0,ignore_eos=True,
                          return_token_ids=True,teacher_forcing_request_id=f"check-{mode}-top-{t}",
                          teacher_forcing_token_ids=out[:1],max_tokens=1,min_tokens=1,
                          cache_salt=salt)
                if mode=="tcp":
                    async with client.post("http://"+os.environ["PILOT_P_HOST"]+":44871/v1/completions",
                            json=dict(base,kv_transfer_params=dict(do_remote_decode=True,do_remote_prefill=False))) as resp:
                        resp.raise_for_status()
                        base["kv_transfer_params"]=(await resp.json())["kv_transfer_params"]
                base.pop("teacher_forcing_token_ids")
                base.pop("teacher_forcing_request_id")
                async with client.post("http://127.0.0.1:45871/v1/completions",
                        json=dict(base,logprobs=5,return_tokens_as_token_ids=True)) as resp:
                    resp.raise_for_status()
                    c=(await resp.json())["choices"][0]
                    print(json.dumps(dict(turn=t,mode=mode,top=c["logprobs"]["top_logprobs"][0])),flush=True)


if __name__=="__main__":
    asyncio.run(compare())
