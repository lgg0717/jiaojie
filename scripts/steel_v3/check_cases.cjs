// Offline tests using a small DOM fixture. Does not access any browser session.
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const html=fs.readFileSync("reports/steel_v3/independent/细长逐框.html","utf8");
const code=html.split("<script>")[1].split("</script>")[0];
const state={};
for(const [key,value] of Object.entries({ds:"gc10",grp:"rest",seed:"42",iou:"50",ref:"R0",filter:"all",jump:"",zoom:false,counts:"",prev:"",next:"",info:"",cards:"",marks:""})){
 state[key]={value,options:[{},{},{},{}],innerHTML:"",textContent:"",checked:false};
}
Object.defineProperties(state.jump,{
 innerHTML:{set(s){this.opts=[...s.matchAll(/<option value="([^"]+)"/g)].map(x=>x[1]);this.selectedIndex=this.opts.length?0:-1;}},
 value:{set(v){this.selectedIndex=(this.opts||[]).indexOf(v)},get(){return (this.opts||[])[this.selectedIndex]||""}}
});
const ctx=vm.createContext({document:{getElementById(k){assert(k in state);return state[k]}}});
vm.runInContext(code,ctx);
assert.equal(state.jump.opts.length,23);
let n=0;
for(const ds of ['gc10','neu'])for(const grp of ['all','main','rest','new'])for(const seed of ['42','43','44'])for(const iou of ['50','75'])for(const ref of ['R0','S']){
 const size=(ds==='neu'?{main:34,all:64,rest:30,new:30}:{main:43,all:66,rest:23,new:2})[grp];
 let count=0;
 for(const filter of ['all','win','loss','no','yes']){
  for(const [key,value] of Object.entries({ds,grp,seed,iou,ref,filter}))state[key].value=value;
  state.filter.onchange();
  if(filter==='all')assert.equal(state.jump.opts.length,size);
  else count+=state.jump.opts.length;
  for(let i=0;i<state.jump.opts.length;i++){
   state.jump.selectedIndex=i;
   state.zoom.checked=!!(i%2);state.jump.onchange();
   assert(!/undefined|Infinity|NaN/.test(state.cards.innerHTML));
   assert.equal(state.cards.innerHTML.split('<svg').length-1,3);
   assert.equal(state.marks.innerHTML.split('<tr>').length-1,4);
   n++;
  }
  if(state.jump.opts.length>1){state.prev.onclick();state.next.onclick();assert.equal(state.jump.selectedIndex,state.jump.opts.length-1)}
 }
 assert.equal(count,size);
}
console.log(n,"views OK");
