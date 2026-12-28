'use strict';
const $=s=>document.querySelector(s), el=(t,s='')=>{let e=document.createElement(t);e.textContent=s;return e};
const pane=$('.grid'), form=$('#filter'), fields={year:'年份',venue:'场所',basis:'纳入依据',type:'分类',商品:'商品',rel:'相关性',他人报价:'他人报价',更新信念:'更新信念',给出策略:'策略',pdf:'精读状态'}, filters={};
for(const [k,l] of Object.entries(fields)){
 const s=el('select');s.setAttribute('aria-label',l);s.add(new Option(l,''));
 for(const v of [...new Set(rows.map(x=>x[k]??'待核'))].sort())s.add(new Option(l+' · '+v,v));
 $('#choices').append(s);filters[k]=s
}
years.forEach(y=>$('#jump').add(new Option(y,y)));
const values=()=>Object.fromEntries(Object.entries(filters).map(([k,s])=>[k,s.value]));
const state=()=>({scope,q:$('#search').value,select:values(),x:pane.scrollLeft,y:pane.scrollTop,win:scrollY});
function remember(){if(!location.hash||location.hash==='#timeline')history.replaceState(state(),'',location.href)}
let scope='主表';
for(const value of ['主表','补读','历史补充','全部']){
 const n=rows.filter(x=>value==='全部'||x.scope===value).length;
 const btn=el('button', (value==='补读'?'结构补读':value)+' '+n);
 btn.type='button';btn.dataset.group=value;
 btn.onclick=()=>{scope=value;form.reset()};
 $('#groups').append(btn)
}
$('#more').onclick=()=>$('#more').setAttribute('aria-expanded',String(form.classList.toggle('expanded')));
function draw(){
 for(const btn of $('#groups').children) btn.setAttribute('aria-pressed',String(scope===btn.dataset.group));

 const v=values(),q=$('#search').value.trim().toLowerCase().split(/\s+/);
 const pool=rows.filter(x=>scope==='全部'||x.scope===scope);
 const a=pool.filter(x=>q.every(w=>x.search.toLowerCase().includes(w))&&Object.keys(v).every(k=>!v[k]||String(x[k]??'待核')===v[k]));
 $('#result').textContent=(scope==='补读'?'结构补读':scope)+' '+a.length+' / '+pool.length+' 篇';
 const cols=years.map(y=>a.filter(x=>x.year===y)),g=$('#grid');g.replaceChildren();
 let tr=g.createTHead().insertRow();tr.append(el('th','序'));
 cols.forEach((c,i)=>{
 const th=el('th');th.id='y'+years[i];th.scope='col';
 th.append(el('b',years[i]),el('span',c.length+' 篇'));
 const count=t=>c.filter(x=>x.type===t).length;
 th.append(el('small',c.length?'理论 '+count('理论型')+'　应用 '+count('应用型')+'　待核 '+count('待核'):pool.some(x=>x.year===years[i])?'无匹配':'未收录'));
 tr.append(th)
 });
 const body=g.createTBody();
 for(let i=0;i<Math.max(1,...cols.map(c=>c.length));i++){
  tr=body.insertRow();let h=el('th',i+1);h.scope='row';tr.append(h);
  cols.forEach(c=>{
   const x=c[i],td=tr.insertCell();if(!x)return;
   const a=el('a');a.href='#'+x.id;a.title=x.title;a.setAttribute('aria-label',x.title);a.dataset.rel=x.rel;
   a.append(el('strong',x.short),el('small',(scope==='全部'?x.scope+' · ':'')+x.venue+' · '+(x.type==='待核'?'分类待核':x.type)+' · '+(x.rel==='待核'?'相关性待核':x.rel)));
   td.append(a)
  })
 }
}
function jump(y){if(y)pane.scrollLeft=$('#y'+y).offsetLeft-48}
$('#jump').onchange=e=>{jump(e.target.value);remember()};
form.oninput=()=>{
 draw();pane.scrollTop=0;
 const first=$('#grid a');
 jump(filters.year.value||(first?first.getAttribute('href').split('-')[1]:years[0]));
 remember()
};
form.onsubmit=e=>e.preventDefault();
form.onreset=()=>setTimeout(()=>{draw();pane.scrollTo(0,0);$('#jump').value='';remember()},0);
for(const m of document.querySelectorAll('.tex')){try{katex.render(m.textContent,m,{displayMode:m.classList.contains('block'),throwOnError:true,trust:false})}catch{m.classList.add('error')}}
function navigate(){
 const dest=document.getElementById(location.hash.slice(1));
 if(dest&&dest.id!=='timeline'){
  for(let d=dest.parentElement;d;d=d.parentElement)if(d.tagName==='DETAILS')d.open=true;
  dest.scrollIntoView({block:'start'});if(dest.matches('article'))dest.focus({preventScroll:true})
 }else{
  let stored=history.state||{};
  try{if(!stored.select&&location.hash==='#timeline')stored=JSON.parse(sessionStorage.getItem('auctionLibraryView')||'{}')}catch{}
  if(stored.select){scope=stored.scope||'主表';$('#search').value=stored.q;for(let [k,s] of Object.entries(filters))s.value=stored.select[k]||'';draw();pane.scrollTo(stored.x,stored.y);scrollTo(0,stored.win||0)}
 }
}
document.addEventListener('click',async e=>{
 const a=e.target.closest('a[href^="#"]');
 if(a){if(a.closest('header,.grid')){remember();try{sessionStorage.setItem('auctionLibraryView',JSON.stringify(state()))}catch{}}
 if(a.hash===location.hash){e.preventDefault();navigate()}}
 if(e.target.matches('.copy')){
 const b=e.target,u=location.href.split('#')[0]+'#'+b.dataset.id;
 try{await navigator.clipboard.writeText(u);b.textContent='已复制';setTimeout(()=>b.textContent='复制链接',1400)}catch{prompt('复制论文链接',u)}
 }
});
pane.addEventListener('keydown',e=>{if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();pane.scrollBy(e.key==='ArrowLeft'?-236:236,0)}});
history.scrollRestoration='manual';draw();window.addEventListener('hashchange',navigate);window.addEventListener('popstate',()=>requestAnimationFrame(navigate));window.addEventListener('load',()=>document.fonts.ready.then(navigate));
