import {models,all,getGroup,list,matching,directory,science,search,label,presets,census} from './catalog.js'
import {controls,defaults,series,domain} from './core.js'
import {draw,esc,fmt,colors} from './plots.js'
import {withUnits} from './settlement.js'
const $=s=>document.querySelector(s),work=$('#work')
const pairs=[['C2','C3'],['D1','D2'],['C6','PEGDAY']]
const captions={C2:'超额计费与全额计费对照',D1:'先看需求，还是先补买？',C6:'法国 PEG · 月结与日结对照'}
const ink={C2:'超额',C3:'全额',D1:'观察后',D2:'观察前',C6:'月结',PEGDAY:'日结'}
let ids=[],market,model,p,items=[],frozen,grid,q,move,idx=0,mode,chosen
let solo=false,locked=false,analytic=false
const current=id=>withUnits(id,market?.num)||models[id]
const read=(v,params=p)=>typeof v==='function'?v(params):v
const text=(field,m=model)=>esc(read(m[field]))
const same=(a,b)=>['lo','hi','unit','money','step'].every(k=>a[k]===b[k])
function formula(el){
 if(!window.katex)return
 const walk=document.createTreeWalker(el,NodeFilter.SHOW_TEXT)
 const nodes=[]
 while(walk.nextNode())if(walk.currentNode.data.includes('$')&&!walk.currentNode.parentElement.closest('.katex'))nodes.push(walk.currentNode)
 for(const n of nodes){
 const wrap=document.createElement('span')
 wrap.innerHTML=esc(n.data).replace(/\$\$([\s\S]*?)\$\$|\$([^\n$]+?)\$/g,(_,d,i)=>{
   const tex=(d||i).replaceAll('&lt;','<').replaceAll('&gt;','>').replaceAll('&amp;','&').replaceAll('&quot;','"')
   return katex.renderToString(tex,{displayMode:!!d,throwOnError:false,strict:'ignore',trust:false})
 })
 n.replaceWith(wrap)
 }
}
function valid(ctrl,x){
 if(ctrl.options)return ctrl.options.find(o=>String(o[0])===String(x))?.[0]??ctrl.value
 const n=Number(x)
 if(!Number.isFinite(n)||n<ctrl.min||n>ctrl.max)return ctrl.value
 const h=ctrl.step||1
 return +Math.min(ctrl.max,ctrl.min+h*Math.round((n-ctrl.min)/h)).toFixed(9)
}
function address(){
 const url=new URLSearchParams({model:ids.join('-')})
 if(market)url.set('market',market.num)
 for(const c of controls(model))url.set(c.key,p[c.key])
 url.set('q',q)
 if(chosen)url.set('focus',chosen)
 if(solo)url.set('view','mean')
 if(analytic)url.set('v','1')
 if(frozen)url.set('pin',JSON.stringify([frozen.id,...controls(frozen.model).map(c=>frozen.params[c.key])]))
 return '?'+url
}
function sync(){history.replaceState(null,'',address())}
function route(){
 const url=new URLSearchParams(location.search)
 market=list.find(c=>c.num===url.get('market'))
 const raw=url.get('model')||Object.keys(market?.models||{})[0]||'C2-C3'
 const pair=pairs.find(t=>t.join('-')===raw)
 ids=pair||((all.includes(raw)||raw==='PEGDAY')?[raw]:pairs[0])
 items=[];frozen=null;move=null
 if(url.has('find')){
  ids=[];$('#catalog').innerHTML=directory(ids);work.innerHTML=search(url)
  document.title='按市场查找 · 后续机制与边际价值'
  return
 }
 mode=ids[0];model=current(mode);solo=url.get('view')==='mean';locked=false;analytic=url.get('v')==='1'
 p={...defaults(model),...presets[market?.num]?.[mode]}
 for(const c of controls(model))if(url.has(c.key))p[c.key]=valid(c,url.get(c.key))
 q=url.has('q')&&Number.isFinite(+url.get('q'))?Number(url.get('q')):read(model.initial)
 chosen=url.get('focus')||(mode==='C2'&&pair?'C3.fixed':null)
 const comparable=pairs.find(t=>t.includes(mode))
 if(url.has('pin'))try{
  const [id,...values]=JSON.parse(url.get('pin'))
  if(ids.includes(id)||comparable?.includes(id)){
    const ref=models[id],pp=defaults(ref)
    controls(ref).forEach((c,i)=>pp[c.key]=valid(c,values[i]))
    frozen={...make(id,pp,false,2),frozen:true}
  }
 }catch{}
 const title=pair?captions[mode]:model.title
 document.title=title+' · 后续机制与边际价值'
 $('#catalog').innerHTML=directory(mode==='PEGDAY'?['C6']:ids)
 const cat=getGroup(mode==='PEGDAY'?'C6':mode)
 const linked=matching(mode==='PEGDAY'?['C6']:ids)
 const switches=comparable?`<div class="switches">${[comparable,...comparable.map(i=>[i])].map(t=>`<a data-go href="?model=${t.join('-')}${market?'&market='+market.num:''}" class="${ids.join()===t.join()?'on':''}">${t.length===2?'叠加对照':ink[t[0]]}</a>`).join('')}</div>`:''
 work.innerHTML=`${market?`<a data-go class="back" href="?find=1">← 按市场查找</a>${science(market,ids)}`:''}
 <div class="between"><div class="eyebrow">${cat.k}　${cat.name}　/　${ids.join(' · ')}</div><button id="share">复制链接 ↗</button></div>
 <h1>${esc(title)}</h1>
 <div id="explain"></div>
 <div class="between"><h2>调整参数</h2>${switches}<button id="reset">恢复默认</button></div>
 <div id="settings"></div><div id="hook"></div>
 <div class="between toolbar"><div id="legend"></div><div><button id="solo"></button><button id="pin"></button><button id="csv">导出 CSV ↓</button></div></div>
 <label id="vopt" class="note"><input type="checkbox" id="deriv"> 空心点叠加期望成本的连续边际 v(q)，折点与跳点单列</label><div id="plot"></div><div class="note">横轴为关市净仓 q。悬停读数，点选锁定，<button id="unlock">恢复悬停</button>。</div>
 <div class="position"><label for="q">持仓 q</label><input id="q" type="range"><input id="number" type="number" aria-label="输入持仓"><span id="unit"></span></div>
 <div id="amount"></div><div id="bill"></div>
 <section class="findings"><h2>曲线为什么这样变化</h2><div id="shape"></div></section>
 <section class="sources"><h2>对应案例与原文依据</h2><p>${linked.length?'以下结论沿用原文。参数变化只影响上面的算例。':'此项为教学示例。'} <a data-go href="?find=1">查看全部市场 →</a></p>
 ${linked.map(c=>science(c,ids)).join('')}<p>${census}</p></section>`
 formula(work)
 $('#reset').onclick=()=>go('?model='+ids.join('-')+(market?'&market='+market.num:''),false)
 $('#share').onclick=async e=>{
  try{sync();await navigator.clipboard.writeText(location.href);e.target.textContent='链接已复制'}catch{e.target.textContent='可复制地址栏链接'}
 }
 $('#pin').onclick=()=>{
   const row=items.find(c=>c.id===chosen?.split('.')[0]&&!c.fixed)||items[0]
   frozen=frozen?null:{...row,color:colors[2],frozen:true}
   refresh(false)
 }
 $('#solo').onclick=()=>{solo=!solo;refresh(false)}
 $('#deriv').onchange=e=>{analytic=e.target.checked;repaint()}
 $('#unlock').onclick=()=>{locked=false}
 $('#csv').onclick=download
 $('#q').oninput=e=>{locked=true;select(+e.target.value,true)}
 $('#number').onchange=e=>{locked=true;select(+e.target.value,true)}
 settings();refresh()
}
function settings(){
 const fields=controls(model).map(c=>`<label data-key="${c.key}"><span>${esc(c.label)} <output>${c.options?'':fmt(p[c.key])+' '+esc(c.unit)}</output></span>
 ${c.options?`<select name="${c.key}">${c.options.map(([v,s])=>`<option value="${v}" ${p[c.key]==v?'selected':''}>${esc(s)}</option>`).join('')}</select>`:`<input type="range" name="${c.key}" min="${c.min}" max="${c.max}" step="${c.step||1}" value="${p[c.key]}">`}</label>`)
 const advanced=ids.includes('C3')||mode==='C2'
 $('#settings').innerHTML=advanced?fields.slice(0,4).join('')+'<details><summary>更多设置 · 方向、触发条件、基数与价格</summary><div>'+fields.slice(4).join('')+'</div></details>':fields.join('')
 $('#settings').oninput=e=>{
   const c=controls(model).find(x=>x.key===e.target.name)
   if(!c)return
   p={...p,[c.key]:valid(c,e.target.value)}
   if(!same(grid,domain(model,p)))q=read(model.initial)
   refresh()
 }
}
const common=String.raw`原文净仓 $h$ 记为 $q$，$x=D-q$ 为尚未调整的缺口，$x_+=\max(x,0)$。风险中性，给定关市信息与历史状态，价格外生。策略只使用当时可见信息。
$$C(q)=\inf_{\pi\in\mathcal A(q)}\mathbb E[L(q,\pi,\xi)\mid\mathcal F_T],\quad \Phi(x)=b x_+-s(-x)_+.$$
$$m_\delta=C(q)-C(q+\delta),\quad v_\delta=m_\delta/\delta,\quad v(q)=-C'(q).$$
收入计负，滚撮购入款已在交易目标中计入。每个仓位独立重算最优策略。边际节省不直接给出挂单价。三点可行时，$\Delta_\delta^2 C=m_\delta(q)-m_\delta(q+\delta)\ge0$ 等价于弱递减。
教学基准取 $D_0=100,\delta=1,p=50,b=80,s=20$。三角分布与等权两点均以 100 为中心，半宽为零退化为常量。案例可另定计量单位和中心。`
function explain(){
 const compare=ids.length===2
 const intro=compare&&mode==='D1'?'同一补买额度，先看到需求能降低期望成本。但在某个仓位，先看需求与先做决策哪一种更值得多买一手，要看两笔相邻成本。':text('intuition')
 const use=compare&&mode!=='C2'?ids:[mode]
 const before=$('#derivation')?.open
 $('#explain').innerHTML=`<p class="intent">${intro}</p><p class="boundary">买方视角 · ${['AU','C6','SD','THE','PEGDAY','D4'].includes(mode)?'规则算例':'假设仿真'}　${model.physicalStep?text('scenarios'):'调整参数后，下一手将重新优化。价格、数量为示例值。'}</p>
 ${use.map(id=>`<ol class="time">${read(models[id].timeline).map((s,i)=>`<li><b>${compare&&use.length>1&&i===0?ink[id]:'0'+(i+1)}</b> ${esc(s)}</li>`).join('')}</ol>`).join('')}
 <details id="derivation" ${before?'open':''}><summary>信息集、优化问题与求解方法</summary>
 ${use.map(id=>`<h3>${esc(models[id].title)}</h3><div class="known">${read(models[id].info).map((s,i)=>`<p><b>${['已知','随机','可控'][i]}</b> ${esc(s)}</p>`).join('')}</div><div class="math">${text('math',models[id])}</div><p><strong>求解</strong>　${text('algorithm',models[id])}</p>`).join('')}
 <h3>统一记号与计算口径</h3><div class="math">${esc(common)}</div></details>`
 formula($('#explain'))
 $('#shape').innerHTML=`${ids.map(id=>`<div><h3>${id}　${esc(label(id))}</h3><p><strong>理论判断</strong>　${text('theory',models[id])}</p><p>${text('shape',models[id])} ${text('random',models[id])}</p><p class="boundary"><b>适用范围</b>　${text('limits',models[id])}</p></div>`).join('')}
 <p class="note">数值检验只看连续三个可行网格点。二阶差分低于 −(10⁻⁷ + 10⁻¹⁰ × 三点最大绝对成本) 才标红。无采样噪声，曲线以网格直线连接，不跨越不可行点。教学参数与规则算例均未使用历史成交序列。</p>`
 formula($('#shape'))
}
function make(id,params,fixed,color){
 const m=current(id)
 return {...series(m,params,fixed),model:m,params,id,color:colors[color],tag:id+'.'+(fixed?'fixed':'expected')}
}
function refresh(compute=true){
 if(compute){
  locked=false
  for(const c of controls(model)){
   let el=$('[data-key="'+c.key+'"]')
   el.hidden=(mode==='PEGDAY'&&['A','netShare','historyPrice'].includes(c.key))||!!(c.show&&!c.show(p))||(mode==='C2'&&ids.length===1&&['basis','edge'].includes(c.key))
   if(!c.options)el.querySelector('output').innerHTML=fmt(p[c.key])+' '+esc(c.unit)
  }
  explain()
 }
 items=ids.flatMap((id,i)=>[false,true].map(fixed=>make(id,p,fixed,id==='C3'||id==='D2'||id==='PEGDAY'?1:i)))
 grid=items[0].grid
 if(frozen&&same(frozen.grid,grid))items.push(frozen)
 else frozen=null
 if(!items.some(c=>c.tag===chosen))chosen=items.find(c=>c.fixed)?.tag
 $('#vopt').hidden=!items.some(c=>!c.fixed&&!c.frozen&&c.rows.some(r=>r.v!=null))
 $('#deriv').checked=analytic
 $('#solo').textContent=solo?'显示固定线':'只看期望线'
 const hook=$('#hook')
 hook.innerHTML=''
 if(mode==='C2'&&ids.length===2){
   const hit=p.D-p.tau-(p.edge==='gt'?1:0)
   const full=items.find(c=>c.id==='C3'&&c.fixed),ex=items.find(c=>c.id==='C2'&&c.fixed)
   const i=full.rows.findIndex(r=>r.q===hit),a=full.rows[i],b=full.rows[i+1]
   hook.innerHTML=`<div class="hook"><b>固定需求 100　·　${hit} → ${hit+1}</b>　超额制节省 <strong>${fmt(ex.rows[i].m)}</strong> 元，全额制节省 <strong>${fmt(a.m)}</strong> 元。其中附加费从 ${fmt(a.parts.附加费)} 变为 ${fmt(b.parts.附加费)} 元。<button data-jump="${i}" data-focus="C3.fixed">看这一手 ↓</button></div>`
 }
 $('#pin').textContent=frozen?'移除冻结':'冻结实线'
 $('#legend').innerHTML=`${items.filter(c=>!c.fixed).map(c=>`<span style="color:${c.color}"><i></i>${c.frozen?'冻结 ':''}${ink[c.id]||c.id}</span>`).join('')}<small>实线 期望　${solo?'':'┄ 虚线 固定　'}<b>↗ 局部上升</b></small>`
 for(const el of [$('#q'),$('#number')])Object.assign(el,{min:grid.lo,max:grid.hi,step:grid.step})
 $('#unit').textContent=grid.unit
 repaint()
}
function repaint(){
 if(!items.length)return
 move=draw($('#plot'),solo?items.filter(c=>!c.fixed):items,p,(x,click)=>{
   if(click)locked=true
   if(!locked||click)select(x,click)
 },analytic)
 select(q,true)
}
function select(x,save){
 const i=Math.max(0,Math.min(items[0].rows.length-1,Math.round((x-grid.lo)/grid.step)))
 const changed=idx!==i
 idx=i;q=items[0].rows[i].q
 $('#q').value=$('#number').value=q
 if(changed||save){
  move(i,q)
  $('#amount').innerHTML=`<div class="between"><h2>多买一手能省多少？</h2><span>δ = ${fmt(grid.step)} ${grid.unit} · 金额为${grid.money}</span></div>
  <div class="tablebox"><table><thead><tr><th>点选查账</th><th>C(q)</th><th>一手 mδ</th><th>单位 vδ</th><th>Δ²C</th><th>连续 v</th></tr></thead><tbody>
  ${items.map(c=>{
   const a=c.rows[i],next=c.rows[i+1]
   const diff=a.jump?'跳点':a.limits?.length?a.limits.map(v=>fmt(v)).join(' / '):fmt(a.v)
   return `<tr data-line="${c.tag}" class="${chosen===c.tag&&!c.frozen?'chosen':''}"><th style="color:${c.color}">${c.frozen?'冻结':`<button data-row="${c.tag}">${ink[c.id]||c.id} · ${c.fixed?'固定':'期望'}</button>`}</th><td>${a.feasible?fmt(a.cost):'不可行'}</td><td>${fmt(a.m)}</td><td>${fmt(a.value)}</td><td class="${a.rise?'red':''}">${fmt(a.second)}</td><td>${diff}</td></tr>`
  }).join('')}</tbody></table></div><div class="note">连续边际在折点列出左 / 右极限。— 表示无对应读数。${text('scenarios')||'固定线将需求半宽设为零，期望线使用所选分布。'}</div>
  <div class="resultsDMR">${items.filter(c=>!c.frozen).map(c=>`<span class="${c.ups.length?'red':''}">${ink[c.id]||c.id} · ${c.fixed?'固定':'期望'}　${c.checks?c.ups.length?`${c.ups.length} 处上升 <button data-jump="${c.ups[0]}">首处 q=${fmt(c.rows[c.ups[0]].q)} ↗</button>`:`${c.checks} 组三点均弱递减`:'没有可比三点'}</span>`).join('')}</div>`
  bill()
 }
 if(save)sync()
}
function bill(){
 const c=items.find(c=>c.tag===chosen),a=c.rows[idx],b=c.rows[idx+1]
 const lines=(field,title)=>Object.keys({...a[field],...b?.[field]}).map(k=>`<tr><th>${esc(k)}</th><td>${fmt(a[field]?.[k],6)}</td><td>${fmt(b?.[field]?.[k],6)}</td></tr>`).join('')
 $('#bill').innerHTML=`<h3>${ink[c.id]||c.id} · ${c.fixed?'固定':'期望'}　两手账单与动作</h3>${!a.feasible?'<p>当前仓位不可行。无法据此计算边际，请选择图中的可行点。</p>':`<table><thead><tr><th>成本分项</th><th>q = ${fmt(q)}</th><th>${b?'q + δ = '+fmt(b.q):'超出网格'}</th></tr></thead>
 <tbody>${lines('parts')}<tr class="sum"><th>净成本</th><td>${fmt(a.cost,6)}</td><td>${fmt(b?.cost,6)}</td></tr>${lines('actions')}</tbody></table><p class="calc">${b?.feasible?`一手节省　${fmt(a.cost,6)} − (${fmt(b.cost,6)}) = <b>${fmt(a.m,6)} ${grid.money}</b>`:'相邻一手不可比较，不推算缺失边际。'}</p>`}`
}
function download(){
 const head=['模型','情景','单位','币种','步长','q','可行','成本','一手价值','每单位价值','连续边际','左极限','右极限','二阶差分','上升','辅助图','分项','动作','参数']
 const csv=[head]
 for(const c of items)for(const r of c.rows)csv.push([c.id,c.frozen?'冻结':c.fixed?'固定':'期望',grid.unit,grid.money,grid.step,r.q,r.feasible,r.cost,r.m,r.value,r.v,r.limits?.[0],r.limits?.[1],r.second,r.rise??'',r.aux,JSON.stringify(r.parts),JSON.stringify(r.actions),JSON.stringify({...c.params,...c.fixed?{a:0,fixed:true}:{fixed:false}})])
 const content=csv.map(row=>row.map(x=>'"'+String(x??'').replaceAll('"','""')+'"').join(',')).join('\r\n')
 const a=document.createElement('a')
 a.href=URL.createObjectURL(new Blob(['\uFEFF',content],{type:'text/csv;charset=utf-8'}))
 a.download='DMR-'+ids.join('-')+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
function go(url,carry=true){
 const u=new URL(url,location.href),next=u.searchParams.get('model')?.split('-')[0]
 if(carry&&items.length&&!u.searchParams.has('market')&&all.concat('PEGDAY').includes(next)){
 const match=pairs.some(a=>a.includes(mode)&&a.includes(next))
 for(const c of controls(models[next])){
   const old=controls(model).find(v=>v.key===c.key)
   if(old&&(match||old.label===c.label&&old.unit===c.unit&&old.max===c.max))u.searchParams.set(c.key,p[c.key])
 }
 if(match){if(analytic)u.searchParams.set('v','1');if(solo)u.searchParams.set('view','mean');u.searchParams.set('q',q);if(frozen)u.searchParams.set('pin',new URLSearchParams(location.search).get('pin'))}
 }
 history.pushState(null,'',u);route();scrollTo(0,0)
}
document.addEventListener('click',e=>{
 const a=e.target.closest('a[data-go]')
 if(a&&!e.ctrlKey&&!e.metaKey&&!e.shiftKey&&!e.altKey){e.preventDefault();go(a.href);return}
 const row=e.target.closest('[data-row]')
 if(row){chosen=row.dataset.row;select(q,true)}
 const jump=e.target.closest('[data-jump]')
 if(jump){
   locked=true
   if(jump.dataset.focus)chosen=jump.dataset.focus
   select(items[0].rows[Number(jump.dataset.jump)].q,true)
   $('#amount').scrollIntoView({block:'start'})
 }
})
work.addEventListener('change',e=>{
 const key=e.target.dataset.filter
 if(key){const url=new URL(location.href);url.searchParams.set(key,e.target.value);go(url)}
})
work.addEventListener('pointerup',e=>{if(e.target.closest('.selectable'))sync()})
window.addEventListener('popstate',route)
window.addEventListener('resize',()=>{const fold=$('.fold');if(fold)fold.open=matchMedia('(min-width:921px)').matches;repaint()})
if(document.readyState==='complete'||window.katex)route()
else window.addEventListener('load',route,{once:true})
