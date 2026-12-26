"""Validate primary bibliographic metadata. Queries contain public DOI identifiers only."""
from scripts.u1_review.literature import OUT,ROOT,HOST,url,get,clean,write,key,hashlib,datetime,timezone
import time,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
STORE=OUT/'doi_checks'
def ids():
    return {k:v.lower() for k,v in (a.split() for a in (HERE/'dois.txt').read_text('utf8').splitlines() if a)}
def parse(i):
    return dict(doi=i['DOI'].lower(),title=clean(i.get('title',[''])[0]),kind=i['type'],
            date=i.get('published',{}).get('date-parts',[[]])[0],
            online=i.get('published-online',{}).get('date-parts',[[]])[0],
            volume=i.get("volume"),issue=i.get('issue'),page=i.get('page'),number=i.get('article-number'),
            authors=[[z.get('given',''),z.get('family','') or z.get('name','')] for z in i.get('author',[])],
            journal=clean((i.get('container-title') or [''])[0]))
def query(code,pairs):
    where=STORE/(code+'.json')
    if where.is_file():return
    if len(pairs)>1:
        uri=HOST['cr']+'?'+url.urlencode({'filter':','.join('doi:'+v for v in pairs.values()),'rows':len(pairs)})
    else:uri=HOST['cr']+'/'+next(iter(pairs.values()))
    raw=get(uri)
    v=json.loads(raw)['message']
    works=[parse(i) for i in (v["items"] if 'items' in v else [v])]
    assert all(i['doi'] in pairs.values() for i in works)
    out=dict(url=uri,time=datetime.now(timezone.utc).isoformat(),raw_sha256=hashlib.sha256(raw).hexdigest(),works=works)
    write(where,json.dumps(out,ensure_ascii=False,indent=1).encode('utf8'))
    print(code,len(works),'/',len(pairs),flush=True)
def lookup():
    found={}
    for p in sorted(STORE.glob('*.json')):
        for x in json.loads(p.read_bytes())["works"]:found[x['doi']]=x
    return {k:found[v] for k,v in ids().items() if v in found}
def main():
    m=ids()
    if sys.argv[1]=='list':
        r=lookup()
        for k,x in r.items():print(k,x['date'][:1],x['title'][:70])
        print('not indexed',sorted(set(m)-set(r)))
        return
    if sys.argv[1]=='groups':
        q=[(f'part_{i:02d}',dict(list(m.items())[i:i+10])) for i in range(0,len(m),10)]
    else:q=[(k,{k:m[k]}) for k in sys.argv[2:]]
    for code,part in q:
        if all(k in lookup() for k in part):continue
        time.sleep(3.0)
        try:query(code,part)
        except Exception as e:print(code,repr(e),flush=True)
if __name__=='__main__':main()
