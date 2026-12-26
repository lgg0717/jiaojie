"""Public metadata search only. No local model, annotation or project file is transmitted.
Run from this project with .venv\python.exe -B -m scripts.u1_review.literature fetch
and then "index". Page files contain metadata and match flags only, never abstracts.
"""
from pathlib import Path
from datetime import datetime,timezone
import sys,json,re,hashlib,io,urllib.request as http,urllib.parse as url,csv,time,html,unicodedata
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"reports/u1_review"
CACHE=OUT/"pages"
CUTOFF="2026-12-24"
Q={
 "ss01":'"GC10-DET"',
 "ss02":'"NEU-DET"',
 "ss03":'"steel" "surface defect detection" (slender | elongated | directional | "aspect ratio" | "strip convolution" | scratch)',
 "ss04":'"steel" "defect detection" ("post-processing" | "post processing" | rescoring | calibration | refinement | "non-maximum suppression")',
 "ss05":'"defect detection" ("elongated defects" | "slender defects" | "slender targets" | "strip-shaped defects" | "high aspect ratio")',
 "ss06":'"object detection" ("bounding box refinement" | "bounding box adjustment" | "bounding box correction" | "box refinement")',
 "ss07":'"object detection" ("post-hoc" | "post-processing" | "after NMS" | "post NMS") (confidence | rescoring | refinement | calibration)',
 "ss08":'"object detection" ("gradient boosting" | "gradient boosted" | XGBoost | "random forest") ("bounding box" | "confidence score" | uncertainty | localization)',
 "ss09":'"object detection" ("slender objects" | "elongated objects" | "high aspect ratio objects" | "slender object detection")',
 "ss10":'"bounding box" ("intensity profile" | "gray profile" | "gradient profile" | "grayscale profile" | "edge profile" | "line profiles" | "gray-level profile")',
 "ss11":'"object detection" ("aspect ratio" | "aspect-ratio") (rescoring | rescore | "score calibration" | "confidence calibration" | "confidence scores" | reranking | "post-processing")',
 "ss12":'"object detection" ("IoU thresholds" | "localization quality" | "localization confidence") (calibration | ranking | "confidence score" | "quality estimation")',
 "ss13":'"object detection" (boundary | "box sides" | "side aware") (uncertainty | distribution) (localization | refinement) "bounding box"',
 "ss14":'"steel strip" "surface defect" (lightweight | "edge detection" | "localization accuracy")',
 "ss15":'"surface defect" ("gray level profile" | "grayscale profile" | "intensity profiles" | "edge profiles" | caliper | "gradient profiles")',
 "ss16":'"object detection" ("postprocessor" | "post-processing" | "post processing") ("confidence refinement" | "bounding box regression" | "confidence adjustment" | "confidence re-calibration" | "rescoring")',
 "ss17":'"object detection" ("out-of-fold" | "cross-fitting" | "cross fitting") (confidence | quality | calibration | classification | localization)',
 "ss18":'"steel" "defect detection" ("horizontal and vertical" | "edge information" | "shape aware" | "boundary aware" | orthogonal | "long strip")',
 "ep01":'TITLE_ABS:"GC10-DET" OR TITLE_ABS:"NEU-DET"',
 "ep02":'(TITLE_ABS:"steel surface" OR TITLE_ABS:"strip steel") AND TITLE_ABS:defect* AND (TITLE_ABS:elongated OR TITLE_ABS:slender OR TITLE_ABS:"aspect ratio" OR TITLE_ABS:boundar* OR TITLE_ABS:lightweight)',
 "ep03":'TITLE_ABS:"object detection" AND (TITLE_ABS:"box refinement" OR TITLE_ABS:"localization confidence" OR TITLE_ABS:"confidence calibration" OR TITLE_ABS:"post-NMS")',
 "cr01":"elongated slender steel strip surface defect detection",
 "cr02":"steel surface defect detection lightweight YOLO11",
 "cr03":"bounding box refinement object detection post processing confidence",
 "cr04":"object detection calibration gradient boosting uncertainty localization",
 "cr05":"带钢表面缺陷检测 细长 轻量化",
 "cr06":"钢材表面缺陷检测 长宽比 划痕 边缘",
 "cr07":"object detection score refinement rescoring geometric feature",
 "oa01":'"GC10-DET" AND "elongated"',
 "oa02":'"steel surface defect" AND "aspect ratio"',
 "oa03":'"bounding box refinement" AND "object detection"',
 "oa04":'"slender object detection"',
 "oa05":'"object detection" AND ("box sides" OR "boundary localization") AND ("uncertainty" OR "distribution") AND "bounding box"',
 "oa06":'"steel surface" AND "defect detection" AND ("rescoring" OR "re-scoring" OR "post-processing") AND "confidence"',
 "oa07":'"steel strip" AND "defect detection" AND ("intensity profile" OR "gray projection" OR "grey projection" OR "gray profile" OR "gradient profile")',
 "oa08":'"NEU-DET" AND "GC10-DET" AND ("aspect ratio" OR "elongated" OR "slender") AND ("refinement" OR "calibration" OR "post-processing")',
 "oa09":'"object detection" AND ("after NMS" OR "post-NMS") AND ("box refinement" OR "rescoring" OR "calibration")',
 "oa10":'"object detection" AND "IoU thresholds" AND ("confidence calibration" OR "rescoring")',
 "oa11":'"bounding boxes" AND ("gradient profiles" OR "intensity profiles" OR "edge profiles") AND ("box refinement" OR "boundary refinement" OR "object detection")',
 "oa12":'"bounding box" AND ("gradient boosting" OR "boosted decision trees") AND ("meta regression" OR "confidence calibration" OR "localization quality" OR "rescoring")',
 "oa13":'"strip steel" AND ("slender defects" OR "elongated defects" OR "high aspect ratio") AND "detection"',
 "oa14":'"object detection" AND "aspect ratio" AND ("re-score" OR "post-hoc calibration" OR "confidence refinement") AND ("box" OR "bounding box")',
 "oa15":'"steel surface" AND ("slender" OR "strip-shaped" OR "elongated") AND ("edge detection" OR "boundary enhancement" OR "quality-aware")',
 "oa16":'"steel surface" AND "welding line" AND ("aspect ratio" OR "exclude" OR "coil") AND "GC10-DET"',
 "oa17":'"object detection" AND ("out-of-fold" OR "cross-fitting") AND ("re-ranking" OR "confidence calibration" OR "post-processing") AND "box"',
 "cr08":"steel defect detection confidence calibration refinement post-processing structural prior",
 "cr09":"object detection boundary uncertainty localization confidence box refinement",
 "cr10":"steel surface defect detection welding line GC10-DET steel strip defect",
 "cr11":"surface defect detection elongated aspect ratio directional boundary refinement",
 "cr12":"细长缺陷 钢带 划痕 后处理 边缘 置信度 框 校正",
 "cr13":"物体检测 边界框精修 重排序 目标检测 置信度校准",
 "cr14":"shape aware object detection confidence rescoring histogram binning",
 "cr15":"steel strip gray projection surface defect inspection line profile",
}
HOST={'ss':'https://api.semanticscholar.org/graph/v1/paper/search/bulk','ep':'https://www.ebi.ac.uk/europepmc/webservices/rest/search','cr':'https://api.crossref.org/works','oa':'https://api.openalex.org/works'}
TAGS={
'steel':r'\bsteel\b|hot.rolled|cold.rolled|steelwork|带钢|钢板|钢材|钢铁|热轧|冷轧',
'defect':r'defect|flaw|scratch|surface anomaly|划痕|缺陷',
'neu':r'\bneu[ -]?(det|cls|seg|dataset)\b|northeastern university',
'gc':r'\bgc[ _-]?10\b|gc10det',
'elongated':r'slender|elongated|line.shaped|strip.shaped|long.{0,5}thin|aspect.ratio|long.{0,6}narrow|细长|狭长|长宽比|宽高比|条状',
'direction':r'direction.aware|anisotrop|strip convolution|directional|axial|orthogonal|long axis|short axis|方向|长轴|短轴',
'post':r'post.{0,2}(process|hoc|nms|detect)|after (nms|non.max)|re.?scor|re.?rank|后处理|重打分|重排序',
'nms':r'non.?max|\bnms\b|非极大值',
'box':r'bound(ing|ary) (box|regress|align|refin)|box (adjust|refin|regress|correct|calibrat|align|optimiz|tuning)|locali[sz]ation refin|边界框|检测框|候选框',
'geometry':r'aspect.ratio|box geometry|shape.aware|geometric prior|shape prior|aspect.prior|box shape|形状先验|长宽比|宽高比',
'quality':r'locali[sz]ation (quality|confidence|uncertainty)|confidence (scores?|calibrat|adjust|estimat|predict)|iou (estimat|predict|aware|thresholds)|re.?scor|score calibration|uncertainty estimation|置信度|定位质量',
'profile':r'(pixel|inten[st]ity|grey|gray|grayscale|greyscale|intensity|gradient|edge|luminance|scan|directional|line|density|projection|cross.section|axial|boundary|[x-y])[- ](level |value |scale )?profiles?\b|grey[- ]?(scale|level) projection|caliper|灰度剖面|灰度投影|灰度轮廓|卡尺',
'edge':r'boundar(y|ies)|edge.aware|edge.guid|edge feature|edge information|edge detection|contour|边界|轮廓|边缘',
'gbt':r'gradient.boost|boosted tree|random forest|xgboost|catboost|lightgbm|gbdt|随机森林|梯度提升',
'fold':r'out.of.fold|cross.fit|stacked generalization|折外|交叉拟合',
'cost':r'miss(ed)?[- ]detection cost|odds|cost.sensitive|false negative cost|asymmetric cost|漏检代价',
'protocol':r'bootstrap|multiple seeds|independent runs|confidence interval|production line|industrial deployment|多次独立|置信区间|生产线',
}
def tags(text):return [key for key,pat in TAGS.items() if re.search(pat,text,re.I)]
def clean(t):
    return re.sub(r'\s+',' ',re.sub('<[^>]+>',' ',html.unescape(t or ''))).strip()
def make(t,a,y,doi,venue,key,u):
    t=clean(t);a=clean(a)
    doi=(doi or "").removeprefix("https://doi.org/").strip().lower()
    return dict(title=t,year=str(y or "")[:4],doi=doi,venue=clean(venue),identifier=key,
                link="https://doi.org/"+doi if doi else u,has_abstract=bool(a),
                tags=tags(t+" "+a))
def params(id,cursor):
    db=id[:2];q=Q[id]
    if db=="ss":
        kv=dict(query=q,fields="title,abstract,externalIds,year,venue,publicationDate",year="-2026")
        if cursor:kv["token"]=cursor
    if db=="ep":
        kv=dict(query=f'({q}) AND FIRST_PDATE:[1900-01-01 TO {CUTOFF}]',format="json",resultType="core",pageSize=250,cursorMark=cursor or "*")
    if db=="cr":
        kv={"query.title":q,"select":"DOI,title,container-title,published,type","rows":125,"filter":"until-pub-date:"+CUTOFF}
    if db=="oa":
        kv={"search":q,"filter":"to_publication_date:"+CUTOFF,"per_page":100,"select":"id,doi,title,publication_year,primary_location"}
    return HOST[db]+"?"+url.urlencode(kv)
def read(id,data):
    db=id[:2];out=[];token=None
    if db=='ss':
        total=data["total"];token=data.get("token")
        for z in data["data"]:
            if (z.get("publicationDate") or "")>CUTOFF:continue
            k=z["paperId"]
            out.append(make(z["title"],z.get("abstract"),z.get("year"),(z.get("externalIds") or {}).get("DOI"),z.get("venue"),k,"https://www.semanticscholar.org/paper/"+k))
    if db=='ep':
        total=data["hitCount"];token=data.get("nextCursorMark")
        for z in data["resultList"]["result"]:
            k=z['source']+"/"+z['id']
            out.append(make(z.get('title'),z.get("abstractText"),z.get("pubYear"),z.get("doi"),z.get('fullJournalName') or z.get('journalInfo',{}).get('journal',{}).get('title'),k,"https://europepmc.org/article/"+k))
    if db=='cr':
        total=data['message']['total-results']
        for z in data['message']['items']:
            d=z['DOI']
            out.append(make((z.get("title") or [""])[0],"",z.get('published',{}).get('date-parts',[['']])[0][0],d,(z.get('container-title') or [""])[0],d,""))
    if db=='oa':
        total=data['meta']['count']
        for z in data['results']:
            out.append(make(z['title'],"",z.get('publication_year'),z.get('doi'),((z.get('primary_location') or {}).get('source') or {}).get('display_name'),z['id'],z['id']))
    return int(total),out,token
def get(path):
    req=http.Request(path,headers={'User-Agent':'LiteratureMetadataReview/1.0 (academic bibliographic survey)','Accept':'application/json'})
    with http.urlopen(req,timeout=75) as response:return response.read()
def write(p,data):
    p.parent.mkdir(exist_ok=True,parents=True)
    if p.exists():assert data==p.read_bytes(),p
    else:
        with p.open("xb") as f:f.write(data)
def writecsv(p,items):
    buf=io.StringIO(newline="")
    f=csv.DictWriter(buf,fieldnames=list(items[0]));f.writeheader();f.writerows(items)
    write(p,buf.getvalue().encode("utf-8-sig"))
def fetch(id):
    totaln=0;pos=None
    for j in range(4):
        path=CACHE/(id+"_%d.json"%j)
        if path.exists():
            record=json.loads(path.read_text("utf8"))
            assert record['query']==Q[id]
        else:
            time.sleep(16 if id.startswith('ss') else 2)
            link=params(id,pos)
            raw=get(link)
            total,items,cursor=read(id,json.loads(raw))
            record=dict(id=id,query=Q[id],endpoint=HOST[id[:2]],url=link,time_utc=datetime.now(timezone.utc).isoformat(),
                        advertised_total=total,rows=len(items),sha256=hashlib.sha256(raw).hexdigest(),next=cursor,items=items)
            write(path,json.dumps(record,ensure_ascii=False,indent=1).encode())
        totaln+=record['rows']
        pos=record['next']
        print(id,j,record['rows'],record['advertised_total'],flush=True)
        if not pos or not record['rows'] or totaln>=record['advertised_total'] and id.startswith("ep"):break

def key(title):
    return re.sub(r'[^\w]','',unicodedata.normalize('NFKC',title).casefold())
def index():
    logs=[];entries=[];by_title={}
    for id,q in Q.items():
        name=id[:2]
        pages=[json.loads(p.read_text("utf8")) for p in sorted(CACHE.glob(id+"_*.json"))]
        records=[r for p in pages for r in p["items"]]
        logs.append(dict(query_id=id,source=name,query=q,total_hint=pages[0]['advertised_total'] if pages else '',
            pages=len(pages),retrieved=len(records),with_abstract=sum(z['has_abstract'] for z in records),
            api=params(id,None)))
        for v in records:
            if not v["title"]:continue
            k=key(v["title"])
            if v["doi"]:by_title.setdefault(k,set()).add(v["doi"])
            entries.append((id,k,v))
    unique={}
    for id,k,v in entries:
        a=by_title.get(k,set())
        doc=v['doi'] or (next(iter(a)) if len(a)==1 else 'title:'+k)
        if doc not in unique:
            unique[doc]=dict(title=v["title"],year=v["year"],doi="" if doc.startswith("title:") else doc,
                    venue=v["venue"],abstract_scanned=0,tags=set(),queries=set(),
                    url=v["link"] if doc.startswith("title:") else "https://doi.org/"+doc)
        z=unique[doc];z["tags"].update(v["tags"]);z["queries"].add(id)
        if v["has_abstract"]:z["abstract_scanned"]=1
        if not z["venue"] and v["venue"]:z["venue"]=v["venue"]
        if not z["year"] and v["year"]:z["year"]=v["year"]
    for z in unique.values():
        g=z["tags"]
        steel=('neu' in g or 'gc' in g or {'defect','steel'}<=g)
        hits=sum(w for f,w in dict(post=3,nms=1,box=2,geometry=2,quality=3,profile=5,edge=1,gbt=3,fold=2,elongated=2,cost=2,direction=1).items() if f in g)
        z.update(steel_hint=int(steel),ranking=hits+4*steel,tags=' '.join(sorted(g)),queries=' '.join(sorted(z["queries"])))
    result=sorted(unique.values(),key=lambda v:(-v['ranking'],v['title']))
    writecsv(OUT/"metadata.csv",result)
    writecsv(OUT/"api_log.csv",logs)
    print('Rows',sum(z['retrieved'] for z in logs),'Unique',len(result),'abstracts',sum(z['abstract_scanned'] for z in result),'steel hints',sum(z['steel_hint'] for z in result))
if __name__=='__main__':
    if sys.argv[1]=='fetch':
        for k in sys.argv[2:] or Q:
            try:fetch(k)
            except Exception as e:print(k,"ERROR",repr(e),flush=True)
    elif sys.argv[1]=='index':index()
