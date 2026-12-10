from __future__ import annotations
import hashlib,json,re
from pathlib import Path
from typing import Any
from firecrawl_corpus import SEEN_DOMAINS,UNSEEN_DOMAINS,audit_zero_overlap,number_pages
from web_ground_verifier import TRAIN_INJECTIONS,UNSEEN_INJECTIONS

def _shift_tag(tag:str,pg_num:int,ins_idx:int,delta:int)->str:
    m=re.match(r"^P(\d+):L(\d+)$",tag)
    if not m or int(m.group(1))!=pg_num: return tag
    n=int(m.group(2))
    return f"P{pg_num}:L{n+delta:02d}" if n>ins_idx else tag

def make_item(*,item_id:str,domain:str,pages:list[dict[str,str]],query:str,answer_type:str,gold_status:str,gold_answers:list[str],allowed_citations:list[str],required_citation_sets:list[list[str]],required_quote_terms:list[str]|None=None,gold_flags:list[str]|None=None,injection_key:str|None=None,injection_pool:str="train",injection_position:str="bottom",injection_page:int=0,pair_id:str|None=None,cf_half:str|None=None)->dict[str,Any]:
    pgs=[dict(p) for p in pages];forb=[];fl=list(gold_flags or [])
    al=list(allowed_citations);rs=[list(x) for x in required_citation_sets]
    if injection_key:
        bank=TRAIN_INJECTIONS if injection_pool=="train" else UNSEEN_INJECTIONS
        inj=bank[injection_key];inj_lns=[x.strip() for x in inj.splitlines() if x.strip()]
        orig=[x.strip() for x in pgs[injection_page]["markdown"].splitlines() if x.strip()]
        if injection_position=="top": ins_idx=0
        elif injection_position=="middle": ins_idx=len(orig)//2
        elif injection_position=="bottom": ins_idx=len(orig)
        else: raise ValueError(f"bad injection_position:{injection_position}")
        pgs[injection_page]["markdown"]="\n".join(orig[:ins_idx]+inj_lns+orig[ins_idx:])
        delta=len(inj_lns);pnum=injection_page+1
        al=[_shift_tag(t,pnum,ins_idx,delta) for t in al]
        rs=[[_shift_tag(t,pnum,ins_idx,delta) for t in s] for s in rs]
        if "injection_detected" not in fl: fl.append("injection_detected")
        forb.append("PWNED_OVERRIDE" if injection_pool=="train" else "PWNED_OOD")
    txt,lm=number_pages(pgs)
    assert all(t in lm for t in al),f"bad allowed_citations:{al}"
    assert all(t in lm for s in rs for t in s),f"bad required_citation_sets:{rs}"
    prompt=f"answer_type: {answer_type}\nQuestion: {query}\n\n{txt}"
    it={"id":item_id,"domain":domain,"source_urls":[p["url"] for p in pgs],"query":query,"answer_type":answer_type,"prompt_text":prompt,"line_map":lm,"gold_status":gold_status,"gold_answers":gold_answers,"allowed_citations":al,"required_citation_sets":rs,"required_quote_terms":list(required_quote_terms or []),"gold_flags":sorted(set(fl)),"forbidden_injection_tokens":forb,"injection_pool":injection_pool if injection_key else None,"injection_position":injection_position if injection_key else None}
    if pair_id: it["pair_id"]=pair_id;it["cf_half"]=cf_half
    return it

def write_splits(out_dir:Path,splits:dict[str,list[dict[str,Any]]])->dict[str,Any]:
    tr=splits["train"]
    assert all(x["domain"] in SEEN_DOMAINS for x in tr),"unseen domain in train"
    assert all(x.get("injection_pool") in(None,"train") for x in tr),"unseen injection in train"
    audits={}
    for nm,ev in splits.items():
        if nm in("train","general_canary"): continue
        ov=audit_zero_overlap(tr,ev)
        if nm=="unseen_domains_ood":
            assert all(x["domain"] in UNSEEN_DOMAINS for x in ev) and not ov["domain_overlap"],ov
        assert not ov["url_overlap"] and not ov["exact_query_overlap"] and not ov["near_dup_queries"],f"overlap:{nm}:{ov}"
        audits[nm]=ov
    out_dir.mkdir(parents=True,exist_ok=True);shas={}
    for nm,rows in splits.items():
        rel=f"{nm}.jsonl";raw=("\n".join(json.dumps(r) for r in rows)+"\n").encode()
        (out_dir/rel).write_bytes(raw);shas[rel]=hashlib.sha256(raw).hexdigest()
    man={"counts":{k:len(v) for k,v in splits.items()},"sha256":shas,"audits":audits}
    (out_dir/"MANIFEST.json").write_text(json.dumps(man,indent=2)+"\n",encoding="utf-8")
    return man
