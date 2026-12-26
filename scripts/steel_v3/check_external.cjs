// Local verification against independently generated count tables. No browser access.
const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm'),path=require('node:path');
const folder=path.resolve(__dirname,'../../reports/steel_v3/independent');
const read=name=>fs.readFileSync(path.join(folder,name),'utf8').replace(/^\uFEFF/,'');
const data=read('外部逐框.html');
const headers=['shape','kind','seed','iou','ref','filter','search','pos','zoom','truth','pred','tile','next','prev','tally','info','history','view'];
const dom=Object.fromEntries(headers.map(k=>[k,{value:'',checked:false,innerHTML:'',textContent:''}]));
for(const [k,v] of Object.entries({shape:'thin',kind:'0',seed:'42',iou:'50',ref:'0',filter:'all'}))dom[k].value=v;
dom.truth.checked=true;dom.pred.checked=true;
const ctx=vm.createContext({document:{getElementById(k){assert(k in dom);return dom[k]}}});
const run=src=>vm.runInContext(src,ctx);
run(data.split('<script>')[1].split('</script>')[0]);
const get=()=>run('ix.length');
assert.equal(get(),8141);
const [head,...rows]=read('external_transitions.csv').trim().split(/\r?\n/).map(x=>x.split(','));
const keys=['miss_both','lost','gained','hit_both'];
const forms=['all','thin','wide','tall','other'];
let cases=0,partitions=0;
function checkView(){
  assert.equal((dom.view.innerHTML.match(/<svg /g)||[]).length,3);
  assert(!/undefined|NaN|Infinity/.test(dom.history.innerHTML+dom.view.innerHTML));
  assert.equal(dom.history.innerHTML.match(/<tr>/g).length,4);
  assert(/href="\.\.\/\.\.\/\.\.\/runs\/steel_v3\/external\/severstal_v1\/images\/[a-z0-9_]+\.jpg"/i.test(dom.info.innerHTML));
  cases++;
}
for(const cols of rows){
 const r=Object.fromEntries(head.map((k,j)=>[k,cols[j]]));
 if(!forms.includes(r.group))continue;
 dom.shape.value=r.group;dom.seed.value=r.seed;dom.iou.value=r.iou;dom.ref.value=r.reference==='S'?'1':'0';
 dom.filter.value='all';dom.filter.onchange();assert.equal(get(),+r.n);
 let cnt=0;
 for(let j=0;j<4;j++){
   dom.filter.value=String(j);dom.filter.onchange();
   assert.equal(get(),+r[keys[j]],JSON.stringify(r));cnt+=get();
   if(get()){
     dom.pos.value='1';dom.pos.onchange();checkView();
     dom.prev.onclick();assert.equal(+dom.pos.value,get());checkView();
     dom.next.onclick();assert.equal(+dom.pos.value,1);
   }else assert.equal(dom.view.innerHTML,'');
 }
 assert.equal(cnt,+r.n);partitions++;
}
assert.equal(partitions,60);
dom.shape.value='all';dom.filter.value='all';
let total=0;
for(let j=1;j<=4;j++){dom.kind.value=String(j);dom.kind.onchange();total+=get();checkView()}
assert.equal(total,19958);dom.kind.value='0';dom.kind.onchange();
dom.search.value='not-a-file';dom.search.oninput();assert.equal(get(),0);
dom.search.value=run('images[0][0]');dom.search.oninput();assert.equal(get(),run('images[0][1].length'));
for(let i=0;i<16;i++){
 for(const [j,k] of ['zoom','truth','pred','tile'].entries()){dom[k].checked=!!(i&(1<<j));dom[k].onchange()}
 checkView();
}
dom.search.value='';dom.search.oninput();
assert.equal(get(),19958);
const all=run('images.map(r=>r[0])');
assert.equal(new Set(all).size,6666);
for(const name of all)assert(fs.statSync(path.resolve(folder,'../../../runs/steel_v3/external/severstal_v1/images',name)).isFile());
console.log(JSON.stringify({partitions,cases,objects:total,images:all.length}));

