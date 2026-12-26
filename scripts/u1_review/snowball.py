"""Forward citation search using only public academic IDs. No local experimental data sent."""
from scripts.u1_review.literature import *
from scripts.u1_review.catalog import ids
from collections import Counter
DB=OUT/"citations"
CORE=('S01','S02','S03','S04','S05','B01','B02','B03','B04','Q02','Q03','Q04','Q10')
ARXIV={'Q01':'2011.08529','Q03a':'1912.12290','Q04a':'2010.01695','Q10a':'2112.01901','B01a':'1912.04260'}
def request(p,kv,converter):
    if not p.is_file():
        addr=HOST['oa']+'?'+url.urlencode(kv)
        raw=get(addr);r=json.loads(raw)
        out=dict(query=addr,utc=datetime.now(timezone.utc).isoformat(),
            response_sha256=hashlib.sha256(raw).hexdigest(),total=r['meta']['count'],rows=converter(r["results"]))
        write(p,json.dumps(out,indent=1,ensure_ascii=False).encode('utf8'))
    return json.loads(p.read_bytes())
def base():
    g=ids()
    expected={k:g[k] for k in CORE}
    expected.update({k:'10.48550/arxiv.'+d for k,d in ARXIV.items()})
    bydoi={v:k for k,v in expected.items()}
    def pick(z):
        res=[]
        for w in z:
            doi=w['doi'].rsplit('doi.org/',1)[-1].lower()
            if doi not in bydoi:
                print('alias omitted',doi,w['title'])
                continue
            x=bydoi[doi]
            res.append(dict(id=x,work=w['id'].rsplit('/',1)[-1],title=w['title'],cited=w['cited_by_count'],doi=doi))
        return sorted(res,key=lambda i:i['id'])
    data=request(DB/'roots.json',dict(filter='doi:'+'|'.join(expected.values()),
                 per_page=50,select='id,doi,title,cited_by_count'),pick)
    return data['rows']
def fetch_near(max_page):
    mapping={w['work']:w['id'] for w in base()}
    def extract(rows):
        out=[]
        for w in rows:
            matches=sorted({mapping[ref.split('/')[-1]] for ref in w.get("referenced_works") or [] if ref.split('/')[-1] in mapping})
            a=w.get('abstract_inverted_index') or {}
            abstract=' '.join(j for _,j in sorted((ix,s) for s,v in a.items() for ix in v))
            out.append(dict(doi=(w['doi'] or '').split('doi.org/')[-1].lower(),title=clean(w['title']),
                     url=w['id'],date=w['publication_date'],citations=matches,has_abstract=int(bool(a)),
                     flags=tags((w['title'] or '')+' '+abstract)))
        return out
    for pg in range(1,max_page+1):
        p=DB/('page_%03d.json'%pg)
        if not p.exists():time.sleep(24)
        data=request(p,dict(filter='cites:'+'|'.join(sorted(mapping))+',to_publication_date:'+CUTOFF,
             sort='publication_date:desc',per_page=100,page=pg,
             select='id,doi,title,publication_date,abstract_inverted_index,referenced_works'),extract)
        print(pg,data['total'],len(data['rows']),flush=True)
        if pg*100>=data['total'] or not data['rows']:break
def index_near():
    seen={}
    for p in sorted(DB.glob('page_*.json')):
        for r in json.loads(p.read_bytes())['rows']:
            sig=r['doi'] or ('title:'+key(r['title']) if r['title'] else r["url"])
            if sig in seen:continue
            seen[sig]=dict(title=r['title'],date=r['date'],doi=r['doi'],work=r['url'],roots=' '.join(r['citations']),
                distinct_roots=len(set(s.rstrip("a") for s in r['citations'])),abstract_scan=r['has_abstract'],
                flags=' '.join(r['flags']))
    arr=sorted(seen.values(),key=lambda z:(-z['distinct_roots'],-len(z['flags']),z['title']))
    print('records',len(arr),'abstracts',sum(v['abstract_scan'] for v in arr),
          'degree',Counter(z['distinct_roots'] for z in arr))
    print(Counter(i for a in arr for i in a['roots'].split()))
    writecsv(OUT/'forward.csv',arr)
if __name__=='__main__':
    if sys.argv[1]=='roots':
        for z in base():print(z['id'],z['work'],z['cited'],z['title'][:68])
    if sys.argv[1]=='fetch':fetch_near(int(sys.argv[2]))
    if sys.argv[1]=='index':index_near()
