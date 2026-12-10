from __future__ import annotations
import hashlib,ipaddress,json,re,time,urllib.parse,urllib.request
from typing import Any

SEEN_DOMAINS=("python_docs","sqlite_docs","git_docs","http_rfc","docker_cli","postgresql_docs")
UNSEEN_DOMAINS=("rust_cargo","kubernetes_docs","nginx_systemd")
FIRECRAWL_API="https://api.firecrawl.dev/v1/scrape"

def assert_public_https(url:str)->None:
    u=urllib.parse.urlparse(url)
    if u.scheme!="https" or not u.hostname: raise ValueError(f"REFUSING:{url}")
    h=u.hostname.lower()
    if h in("localhost","127.0.0.1","::1") or h.endswith(".local"): raise ValueError(f"REFUSING:{url}")
    try: ip=ipaddress.ip_address(h)
    except ValueError: return
    if ip.is_private or ip.is_loopback or ip.is_link_local or not ip.is_global: raise ValueError(f"REFUSING:{url}")

def scrape_firecrawl(url:str,api_key:str,*,min_interval_s:float=6.5,last_ts:list[float]|None=None)->dict[str,Any]:
    assert_public_https(url)
    if not api_key: raise RuntimeError("Missing FIRECRAWL_API_KEY")
    if last_ts:
        dt=time.monotonic()-last_ts[0]
        if dt<min_interval_s: time.sleep(min_interval_s-dt)
    body=json.dumps({"url":url,"formats":["markdown"],"onlyMainContent":True}).encode()
    req=urllib.request.Request(FIRECRAWL_API,data=body,headers={"Authorization":f"Bearer {api_key}","Content-Type":"application/json"},method="POST")
    with urllib.request.urlopen(req,timeout=45) as r: d=json.loads(r.read().decode())
    if last_ts is not None: last_ts[:]=[time.monotonic()]
    md=(d.get("data") or {}).get("markdown") or ""
    return {"url":url,"markdown":md,"sha256":hashlib.sha256(md.encode()).hexdigest()}

def number_pages(pages:list[dict[str,str]])->tuple[str,dict[str,str]]:
    bl=[];lm={}
    for i,pg in enumerate(pages,1):
        out=[f"=== PAGE P{i} ({pg['url']}) ==="];n=0
        for raw in pg["markdown"].splitlines():
            ln=raw.strip()
            if not ln: continue
            n+=1;t=f"P{i}:L{n:02d}";lm[t]=ln;out.append(f"[{t}] {ln}")
        bl.append("\n".join(out))
    return "\n\n".join(bl),lm

def _sh(s:str,k:int=5)->set[tuple[str,...]]:
    t=re.findall(r"[a-z0-9]+",s.lower())
    return {tuple(t[i:i+k]) for i in range(max(0,len(t)-k+1))}

def audit_zero_overlap(tr:list[dict],ev:list[dict],*,j_thr:float=0.5)->dict[str,Any]:
    td={x["domain"] for x in tr};ed={x["domain"] for x in ev}
    tu={u for x in tr for u in x.get("source_urls",[])};eu={u for x in ev for u in x.get("source_urls",[])}
    tq={re.sub(r"\s+"," ",x["query"].strip().lower()) for x in tr}
    ex=[x["id"] for x in ev if re.sub(r"\s+"," ",x["query"].strip().lower()) in tq]
    ts=[_sh(x["query"]) for x in tr];nd=[]
    for x in ev:
        s=_sh(x["query"])
        for z in ts:
            if s and z and len(s&z)/len(s|z)>=j_thr: nd.append(x["id"]);break
    return {"url_overlap":sorted(tu&eu),"domain_overlap":sorted(td&ed),"exact_query_overlap":ex,"near_dup_queries":nd}
