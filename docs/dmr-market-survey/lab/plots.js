import {fee} from './settlement.js'
export const esc=s=>String(s??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
export const fmt=(x,n=4)=>x==null?'—':typeof x==='number'?(Math.abs(x)<.5*10**-n?'0':String(+x.toFixed(n)).replace('-','−')):esc(x)
const finite=Number.isFinite
export const colors=['#354eb5','#078275','#a06413']
function path(rows,X,Y){
 let gap=true,out='',points=''
 for(const [i,[x,y]] of rows.entries()){
   if(!finite(y)){gap=true;continue}
   out+=(gap?'M':'L')+X(x).toFixed(2)+' '+Y(y).toFixed(2)
   if(gap&&!finite(rows[i+1]?.[1]))points+=`<circle cx="${X(x)}" cy="${Y(y)}" r="3.6"/>`
   gap=false
 }
 return {out,points}
}
function bounds(list){
 let lo=Math.min(...list),hi=Math.max(...list)
 if(!list.length)return [0,1]
 if(hi-lo<1e-8){let pad=Math.max(1,.1*Math.abs(lo));return [lo-pad,hi+pad]}
 return [lo,hi]
}
export function spark(rows){
 const set=rows.map(r=>[r.q,r.value]), [lo,hi]=bounds(set.map(a=>a[1]).filter(finite))
 const {out}=path(set,x=>2+54*(x-rows[0].q)/(rows.at(-1).q-rows[0].q),y=>23-19*(y-lo)/(hi-lo))
 return `<svg viewBox="0 0 58 27" width="54" height="25" aria-hidden="true"><path d="${out}" stroke="currentColor" stroke-width="1.9" fill="none"/></svg>`
}
const tick=x=>fmt(x,Math.abs(x)>=100?1:Math.abs(x)>=1?2:4)
const svgText=(x,y,t,a='middle',cl='')=>`<text x="${x}" y="${y}" text-anchor="${a}" class="${cl}">${t}</text>`
function chart(width,title,key,curves,markers,grid,interactive=true){
 const W=Math.max(263,width),H=key==='fee'||key==='aux'?144:182
 const values=curves.flatMap(c=>c.data.map(d=>d[1]).filter(finite))
 let [low,high]=bounds(values)
 const l=grid.gutter??48,r=W-17,t=24,b=H-26
 const X=x=>l+(r-l)*(x-grid.lo)/(grid.hi-grid.lo)
 const Y=y=>b-(b-t)*(y-low)/(high-low)
 let s='',labelEnd=-1
 for(let j=0;j<=2;j++){
   let y=low+(high-low)*j/2
   s+=`<path d="M${l} ${Y(y)}H${r}" stroke="#dfe4ee"/>`+svgText(l-8,Y(y)+4,tick(y),'end')
 }
 if(low<0&&high>0)s+=`<path stroke="#a4afc6" d="M${l} ${Y(0)}H${r}"/>`
 const steps=Math.max(2,Math.min(7,Math.floor((r-l)/Math.max(63,tick(grid.hi).length*8+12))))
 for(let i=0;i<=steps;i++){
  const x=grid.lo+(grid.hi-grid.lo)*i/steps
  s+=svgText(X(x),H-6,tick(x),i===steps?'end':i?'middle':'start')
 }
 for(let [x,name] of markers.slice().sort((a,b)=>a[0]-b[0])){
   if(x<grid.lo||x>grid.hi||!finite(x))continue
   const word=esc(name)+' '+tick(x),tw=word.length*10
   const start=Math.max(0,Math.min(W-tw,X(x)-tw/2))
   s+=`<path stroke="#aab5c9" stroke-dasharray="3 3" d="M${X(x)} 18V${b+3}"/>`
   if(start>=labelEnd){s+=svgText(start,12,word,'start','key');labelEnd=start+tw+2}
 }
 for(const c of curves){
  if(c.analytic){
    s+=c.data.map(([x,y])=>finite(y)?`<circle cx="${X(x)}" cy="${Y(y)}" r="1.8" fill="white" stroke="${c.color}" stroke-width="1.1"/>`:'').join('')
    continue
  }
  const {out,points}=path(c.data,X,Y)
  s+=`<g fill="${c.color}"><path stroke="${c.color}" stroke-width="${c.fixed?1.9:2.35}" ${c.fixed?'stroke-dasharray="5 4" opacity=".78"':''} fill="none" d="${out}"/>${points}</g>`
  if(key==='value')for(const i of c.ups){
    const [x,y]=c.data[i],[xx,yy]=c.data[i+1]
    s+=`<path d="M${X(x)} ${Y(y)}L${X(xx)} ${Y(yy)}" stroke="#c34136" stroke-width="3.4" ${c.fixed?'stroke-dasharray="3 2"':''}/><circle cx="${X(xx)}" cy="${Y(yy)}" r="2" fill="#c34136"/>`
  }
  for(const [x,y,open] of c.ends||[])s+=`<circle stroke="${c.color}" fill="${open?'white':c.color}" cx="${X(x)}" cy="${Y(y)}" r="3.3" stroke-width="1.6"/>`
 }
 if(!values.length)s+=svgText((l+r)/2,(t+b)/2,key==='value'?'没有相邻可行手数':'当前网格无可行点','middle','blank')
 return {
 html:`<figure class="plot" data-key="${key}"><figcaption><b>${esc(title)}</b><output></output></figcaption><svg role="img" aria-label="${esc(title)}" width="100%" height="${H}" viewBox="0 0 ${W} ${H}">${s}<g class="cross"></g></svg></figure>`,
 bind(el,select){
 const svg=el.querySelector('svg')
 if(interactive){
  svg.classList.add('selectable')
  function point(e){
    const area=svg.getBoundingClientRect()
    const frac=((e.clientX-area.left)*W/area.width-l)/(r-l)
    select(grid.lo+Math.min(1,Math.max(0,frac))*(grid.hi-grid.lo),e.type==='pointerdown')
  }
  svg.onpointermove=e=>{if(e.pointerType==='mouse'&&!e.buttons)point(e)}
  svg.onpointerdown=point
 }
 return (i,q)=>{
   if(!interactive)return
   const xx=X(q)
   let lines=`<path stroke="#59647a" stroke-width="1" d="M${xx} ${t-5}V${b+4}"/>`,text=[]
   for(let c of curves){
    if(c.analytic)continue
    const y=c.data[i]?.[1]
    if(!finite(y))continue
    lines+=`<circle cx="${xx}" cy="${Y(y)}" r="3.8" stroke="${c.color}" stroke-width="1.7" fill="${c.fixed?'white':c.color}"/>`
    text.push(`<span style="color:${c.color}">${c.fixed?'虚':'实'} ${fmt(y,3)}</span>`)
   }
   svg.querySelector('.cross').innerHTML=lines
   el.querySelector('output').innerHTML='q '+fmt(q)+'　'+text.join(' · ')
 }
 }}
}
// Piecewise linear schedules in x. Split at each jump and show both endpoint conventions.
function feeChart(width,items,p){
 const factor=items[0].model.physicalStep||1
 const grid={lo:-70,hi:70},t=items[0].id==='C1'?0:p.tau??0, both=p.side==='both'
 const marks=[[0,'平衡'],...(t?[[t,'缺额线'],...(both?[[-t,'余量线']]:[])]:[])]
 const curves=items.filter(c=>!c.fixed&&!c.frozen).map(c=>{
  const full=c.id==='C3',options={...p,tau:t}
  const f=x=>fee(x,100-x,100,options,full)*factor
  const data=[],ends=[]
  for(let x=-70;x<=70;x++){
    if(full&&(x===t||both&&x===-t)){
      const lo=f(x-1e-8),hi=f(x+1e-8)
      if(Math.abs(hi-lo)>1e-5){
       data.push([x,lo],[x,null],[x,hi])
       ends.push([x,lo,Math.abs(f(x)-lo)>1e-5],[x,hi,Math.abs(f(x)-hi)>1e-5]);continue
      }
    }
    data.push([x,f(x)])
  }
  return {...c,data,ends}
 })
 return chart(width,'附加费 F(x)  ·  '+items[0].grid.money+'　横轴为缺口 x，D = 100'+(factor===1?'':' 手'),'fee',curves,marks,grid,false)
}
export function draw(el,items,p,select,analytic=false){
 const first=items[0],model=first.model,W=el.clientWidth
 const ticks=items.flatMap(c=>c.rows.flatMap(r=>[r.cost,r.value,r.aux])).filter(finite).map(n=>tick(n).length)
 const grid={...first.grid,gutter:Math.max(43,Math.max(0,...ticks)*6.9+10)}
 const markers=model.markers?.(p)??[]
 const charts=[],special=['C1','C2','C3'].includes(first.id)
 const drawOne=(title,k,lines=items)=>{
   const data=lines.map(c=>({...c,data:c.rows.map(r=>[r.q,r[k]])}))
   if(k==='value'&&analytic)for(const c of lines.filter(v=>!v.fixed&&!v.frozen))data.push({analytic:true,color:c.color,data:c.rows.map(r=>[r.q,r.v])})
   charts.push(chart(W,title,k,data,markers,grid))
 }
 if(special)charts.push(feeChart(W,items,p))
 drawOne('最优净成本 C(q)  ·  '+grid.money,'cost')
 drawOne('每单位边际 vδ(q)  ·  '+grid.money+'/'+grid.unit,'value')
 const aux=typeof model.aux==='function'?model.aux(p):model.aux
 if(!special&&aux){
   const lines=items.filter(c=>c.rows.some(r=>finite(r.aux))&&(typeof c.model.aux==='function'?c.model.aux(c.params):c.model.aux)===aux)
   if(lines.length)drawOne(aux,'aux',lines)
 }
 el.innerHTML=charts.map(c=>c.html).join('')
 const listeners=charts.map((c,i)=>c.bind(el.children[i],select))
 return (i,q)=>listeners.forEach(fn=>fn(i,q))
}
