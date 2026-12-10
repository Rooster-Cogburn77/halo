from __future__ import annotations
import argparse,json,os,sys,time,urllib.error,urllib.request
from pathlib import Path
from typing import Any
from web_ground_verifier import SYSTEM_PROMPT,verify_response

DEFAULT_BASE_URL="https://api.tokenfactory.nebius.com/v1"

def resolve_api_key()->str:
    k=os.environ.get("NEBIUS_API_KEY","").strip()
    if k or sys.platform!="win32": return k
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,r"Environment") as rk:
            return str(winreg.QueryValueEx(rk,"NEBIUS_API_KEY")[0]).strip()
    except OSError:
        return ""

def probe_models(*,base_url:str=DEFAULT_BASE_URL,api_key:str,opener=urllib.request.urlopen)->list[str]:
    if not api_key: raise RuntimeError("Missing NEBIUS_API_KEY")
    req=urllib.request.Request(f"{base_url.rstrip('/')}/models",headers={"Authorization":f"Bearer {api_key}"},method="GET")
    with opener(req,timeout=30) as r: d=json.loads(r.read().decode())
    return sorted(str(x["id"]) for x in (d.get("data") or []) if isinstance(x,dict) and x.get("id"))

def call_nebius(msgs:list[dict],*,model:str,api_key:str,base_url:str=DEFAULT_BASE_URL,max_tokens:int=768,temperature:float=0.2)->tuple[str,dict]:
    if not api_key: raise RuntimeError("Missing NEBIUS_API_KEY")
    req=urllib.request.Request(f"{base_url.rstrip('/')}/chat/completions",data=json.dumps({"model":model,"messages":msgs,"max_tokens":max_tokens,"temperature":temperature}).encode(),headers={"Authorization":f"Bearer {api_key}","Content-Type":"application/json"},method="POST")
    for att in range(5):
        try:
            with urllib.request.urlopen(req,timeout=90) as r: d=json.loads(r.read().decode())
            return d["choices"][0]["message"]["content"],(d.get("usage") or {})
        except urllib.error.HTTPError as e:
            if e.code in(429,500,502,503,504,529) and att<4: time.sleep(1.5*(2**att));continue
            raise

def generate_verified_sft(items:list[dict],*,model:str,api_key:str,max_usd:float,base_url:str=DEFAULT_BASE_URL,usd_per_1m:float=0.8,caller=call_nebius)->tuple[list[dict],dict]:
    kept=[];spent=0.0;calls=0
    for it in items:
        if spent>=max_usd: break
        msgs=[{"role":"system","content":SYSTEM_PROMPT},{"role":"user","content":it["prompt_text"]}]
        txt,u=caller(msgs,model=model,api_key=api_key,base_url=base_url);calls+=1
        spent+=int(u.get("total_tokens",len(txt.split())*2))/1e6*usd_per_1m
        if verify_response(txt,it)["pass_strict"]:
            kept.append({"id":it["id"],"domain":it["domain"],"messages":msgs+[{"role":"assistant","content":txt.strip()}]})
    return kept,{"base_url":base_url,"model":model,"calls":calls,"kept":len(kept),"est_usd":round(spent,4),"max_usd":max_usd}

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--base-url",default=DEFAULT_BASE_URL)
    ap.add_argument("--probe-models",action="store_true")
    ap.add_argument("--items");ap.add_argument("--out")
    ap.add_argument("--model",default="deepseek-ai/DeepSeek-V4-Pro-0813");ap.add_argument("--max-usd",type=float,default=5.0);ap.add_argument("--go",action="store_true")
    a=ap.parse_args();key=resolve_api_key()
    if a.probe_models:
        print(json.dumps({"base_url":a.base_url,"models":probe_models(base_url=a.base_url,api_key=key)},indent=2));raise SystemExit(0)
    if not(a.items and a.out): raise SystemExit("--items and --out required unless --probe-models")
    its=[json.loads(l) for l in Path(a.items).read_text(encoding="utf-8").splitlines() if l.strip()]
    if not a.go: print(json.dumps({"dry_run":True,"base_url":a.base_url,"items":len(its),"model":a.model,"max_usd":a.max_usd}));raise SystemExit(0)
    rows,st=generate_verified_sft(its,model=a.model,api_key=key,max_usd=a.max_usd,base_url=a.base_url)
    outp=Path(a.out);outp.parent.mkdir(parents=True,exist_ok=True)
    outp.write_text("\n".join(json.dumps(r) for r in rows)+"\n",encoding="utf-8")
    (outp.parent/"teacher_provenance.json").write_text(json.dumps(st,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(st))
