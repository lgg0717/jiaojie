/* Exercise all combinations in the offline report against the embedded results and local links. */
const { readFileSync, existsSync } = require("node:fs")
const { resolve, dirname } = require("node:path")
const { strict: assert } = require("node:assert")
const vm = require("node:vm")
const preview = process.argv[2] === "preview"
const file = resolve(__dirname, "../../reports/contour_delivery", preview ? "preview.html" : "index.html")
const source = readFileSync(file,"utf8")
const data = source.match(/<script id="data" type="application\/json">(.+?)<\/script>/s)[1]
const documents = new Map([...source.matchAll(/\bid="([a-zA-Z]+)"/g)].map(m=>[m[1],{
  value:"",innerHTML:"",textContent:"",querySelectorAll:()=>[],
}]))
const document = {getElementById(k){
  assert(documents.has(k),k)
  return documents.get(k)
}}
const byId=document.getElementById
byId("data").textContent=data
byId("mark").value="5"
byId("sort").value="c"
byId("testset").value="core"
byId("device").value="cuda"
const sourceCode=source.match(/<script>\s*('use strict';.*?)<\/script>/s)[1]
vm.runInNewContext(sourceCode,{document,console},{filename:file,timeout:5000})
function click(id,key){byId(id).onclick({target:{dataset:{key}}})}
function select(id,key){byId(id).value=key;byId(id).onchange()}
function links(){
  for (const m of byId("files").innerHTML.matchAll(/href="([^"]+)"/g)){
    assert(existsSync(resolve(dirname(file),m[1])),m[1])
  }
  assert(existsSync(resolve(dirname(file),byId("gallery").href)))
}
const payload=JSON.parse(data)
let count=0
for(const ds of Object.keys(payload)){
 click("db",ds)
 for(const role of ["best","last"]){
  click("checkpoint",role)
  for(const metric of ["slender","all"]){
   click("group",metric)
   const q=payload[ds].roles[role].metrics[metric]
   assert(byId("cards").innerHTML.includes(q.measured.toFixed(2)))
   assert(byId("exclude").innerHTML.includes(q.noMain[1].toFixed(2)))
   for(const opt of ["c","d","n","s"]){
    select("sort",opt)
    for(const [name] of q.classes)assert(byId("classes").innerHTML.includes(name))
   }
   for(let i=0;i<10;i++){
    byId("mark").value=i
    byId("mark").oninput()
    assert(byId("readout").innerHTML.includes(q.traces.main[i].toFixed(2)))
   }
   select("testset","core");select("testset","every")
   assert.equal((byId("controls").innerHTML.match(/class="track"/g)||[]).length,Object.keys(q.tests).length+1)
   if(!preview){
    for(const z of ["50","75"]){
     click("match",z)
     assert(byId("points").innerHTML.includes(q.operating[z].main_estimated[1].toFixed(2)))
    }
    for(const dev of ["cpu","cuda","cuda_graph"]){
     select("device",dev)
     assert(byId("latency").innerHTML.includes(payload[ds].latency[dev].fast[0].toFixed(2)))
    }
    assert(byId("factor").innerHTML.includes(q.measured.toFixed(2)))
   }
   for(const [k,node] of documents){
    if(k==="data")continue
    assert(!/NaN|undefined|null|Infinity/.test(node.innerHTML+" "+node.textContent),k)
   }
   links()
   count++
  }
 }
}
if(!preview)assert.equal(count,8)
console.log("Report checks passed across",count,"dataset/checkpoint/metric combinations")
