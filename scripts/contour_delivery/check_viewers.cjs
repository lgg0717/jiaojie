/* Local DOM unit harness for controls, classifications, and gallery data. No browser or network. */
const { strict: assert } = require("node:assert")
const fs=require("node:fs"), path=require("node:path"),vm=require("node:vm"),crypto=require("node:crypto")
const root=path.resolve(__dirname,"../..")
const read=fn=>fs.readFileSync(path.resolve(root,fn),"utf8")
const sha=b=>crypto.createHash("sha256").update(b).digest("hex")
class Node{
 constructor(tag){
  this.tagName=tag.toUpperCase();this.value="";this.textContent="";this.children=[]
  this.dataset={};this.style={};this.classList={toggle:()=>{}};this.attr={};this.elements=new Map()
 }
 setAttribute(k,v){this.attr[k]=String(v)}
 append(...v){this.children.push(...v)}
 appendChild(x){this.append(x);return x}
 add(x){this.append(x)}
 replaceChildren(...v){this.children=v}
 get lastChild(){return this.children.at(-1)}
 querySelector(k){if(!this.elements.has(k))this.elements.set(k,new Node(k));return this.elements.get(k)}
 querySelectorAll(k){return [this.querySelector(k+"A"),this.querySelector(k+"B")]}
}
function environment(text,initial,id){
 const nodes={},listeners={}
 for(const m of text.matchAll(/<(\w+) [^>]*?\bid="(\w+)"/g))nodes[m[2]]=new Node(m[1])
 const get=k=>{assert(nodes[k],k);return nodes[k]}
 function reset(){
  for(const [k,v] of Object.entries(initial)){
   if(typeof v==="boolean")get(k).checked=v;else get(k).value=v
  }
 }
 reset()
 const document={getElementById:get,createElement:t=>new Node(t),createElementNS:(_,t)=>new Node(t),
   querySelector:s=>{assert.equal(s,"form");return {reset}},
   addEventListener:(k,fn)=>{listeners[k]=fn}}
 const code=text.match(/<script>\s*([\s\S]*?)<\/script>/)[1]
 const raw=text.match(/<script [^>]*type="application\/json"[^>]*>(.*?)<\/script>/s)[1]
 get(id).textContent=raw
 vm.runInNewContext(code,{document,Option:class{constructor(label,value){this.label=label;this.value=value}}},{timeout:5000})
 return [get,JSON.parse(raw),listeners]
}
function gallery(ds){
 const meta=JSON.parse(read("reports/contour_delivery/"+ds+"_gallery.json"))
 const content=read(meta.output)
 assert.equal(sha(content),meta.sha256)
 const [get,d,events]=environment(content,{base:"1",cls:"all",iou:"1",cut:"0.25",zoom:true,show:true},"dataset")
 assert.equal(d.cases.length,meta.targets);assert.equal(d.photo.length,meta.images)
 assert.equal(d.cases.length,ds==="neu"?64:66)
 assert.equal(get("grid").children.length,3)
 for(const img of d.photo)assert.equal(sha(Buffer.from(img.jpg,"base64")),meta.pictures[img.name])
 let checked=0
 const controls=get("stats").children
 for(let b=0;b<2;b++)for(let j=0;j<4;j++)for(const cut of [.001,.10,.25,.50]){
  get("base").value=String(b);get("iou").value=String(j);get("cut").value=String(cut)
  const groups=["all","minor",...new Set(d.cases.map(f=>f.cls))]
  for(const group of groups){
   get("cls").value=group
   get("cls").onchange()
   const counts={all:0,gain:0,lost:0,both:0,neither:0}
   for(const row of d.cases){
    if(group==="minor"?row.cls===d.dominant:group!=="all"&&group!==row.cls)continue
    counts.all++
    const hit=i=>row.pred[i].some(p=>p[6][j]&&p[4]>=Math.fround(cut))
    counts[hit(b)?(hit(2)?"both":"lost"):(hit(2)?"gain":"neither")]++
   }
   if(cut===.25&&group==="all"){
    const m=meta.metrics[String([.5,.75,.9,.95][j])].changes[b?"off":"base"]
    for(const k of Object.keys(m))assert.equal(counts[k],m[k])
   }
   for(const button of controls){
    const n=counts[button.dataset.status]
    assert.equal(+button.lastChild.textContent,n)
    button.onclick()
    assert.equal(get("jump").children.length,n)
    assert.equal(get("none").hidden,n>0)
    assert.equal(get("next").disabled,n<2)
    checked++
   }
  }
 }
 get("reset").onclick()
 const n=d.cases.length
 for(let i=0;i<n;i++){
  const f=d.cases[i],im=d.photo[f.image]
  assert(get("file").textContent.startsWith(im.name))
  for(const show of [true,false])for(const zoom of [true,false]){
   get("zoom").checked=zoom;get("show").checked=show;get("zoom").onchange()
   for(const card of get("grid").children){
    const svg=card.querySelector("svg")
    const [x,y,w,h]=svg.attr.viewBox.split(" ").map(Number)
    assert(x>=0&&y>=0&&w>0&&h>0&&x+w<=im.width+.001&&y+h<=im.height+.001)
    assert.equal(svg.children[0].attr.href,"data:image/jpeg;base64,"+im.jpg)
    assert.equal(svg.children.filter(n=>n.attr["stroke-dasharray"]).length,show?2:0)
   }
  }
  get("next").onclick()
 }
 assert.equal(get("pos").textContent,"1 / "+n)
 events.keydown({key:"ArrowLeft",target:{tagName:"MAIN"}})
 assert.equal(get("pos").textContent,n+" / "+n)
 get("jump").value="1";get("jump").onchange()
 assert.equal(get("pos").textContent,"2 / "+n)
 console.log(ds,"gallery",n,"cases",checked,"filter/status combinations")
}
function demo(folder){
 const [get,d]=environment(read("runs/contour_demo/"+folder+"/index.html"),{show:true},"data")
 const records=JSON.parse(read("runs/contour_demo/"+folder+"/detections.json"))
 assert.deepEqual(d.meta,records.meta)
 for(const [i,photo] of d.photos.entries()){
  const {jpeg,...others}=photo
  assert.equal(sha(Buffer.from(jpeg,"base64")),photo.sha256)
  assert.deepEqual(others,records.photos[i])
 }
 for(const t of [.001,.1,.25,.75,1])for(const on of [true,false]){
  get("th").value=String(t);get("show").checked=on;get("th").oninput()
  let total=0
  for(const [i,card] of get("grid").children.entries()){
   const n=d.photos[i].rows.filter(x=>x[4]>=t).length
   assert.equal(card.querySelector("ol").children.length,n)
   assert.equal(card.querySelector("svg").children.length,on?n:0)
   total+=n
  }
  assert(get("total").textContent.includes("· "+total+" 个"))
 }
 get("reset").onclick()
 assert.equal(+get("th").value,d.meta.display)
 console.log(folder,d.photos.length,"images, sliders and SVG visibility OK")
}
for(const ds of ["neu","gc10"])gallery(ds)
for(const p of ["neu_20261223_062059_189191","gc10_20261223_065356_467912"])demo(p)
