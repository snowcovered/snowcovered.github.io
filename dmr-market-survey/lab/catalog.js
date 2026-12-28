import {cases} from './data.js'
import {profiles} from './markets.js'
import {models as ab} from './settlement.js'
import {models as prices} from './repricing.js'
import {models as transactions} from './trade.js'
import {models as assets} from './physical.js'
import {defaults,series} from './core.js'
import {esc,spark} from './plots.js'
export const models={...ab,...prices,...transactions,...assets}
const groups=[
 ['A','单价结算','A1 A2','A1'],
 ['B','非对称结算','B1 B2 B3','B1'],
 ['C','偏差考核与重定价','C2 C3 C1 C4 C5 C6 AU THE SD','C3'],
 ['D','后续交易与再调仓','D1 D2 D3 D4','D2'],
 ['E','实物履约与内部优化','E1 E2 E3 E4','E1']]
export const categories=groups.map(([k,name,ids,sample])=>({k,name,ids:ids.split(' '),sample}))
export const all=categories.flatMap(g=>g.ids)
export const getGroup=id=>categories.find(g=>g.ids.includes(id))
export const short={C2:'只收超出部分',C3:'触发后全部计费',C5:'比例门槛与累计回收',C6:'历史权重重算',AU:'澳洲配对交收',THE:'德国气日与逐时费',SD:'山东月度回收',D1:'需求揭晓后补买',D2:'需求揭晓前补买',D3:'部分信号与订单簿',D4:'拍卖与未成交风险',E4:'配库、批次与质量'}
export const label=id=>short[id]||models[id].title
export const list=cases.map(c=>({...c,...profiles[c.num]}))
const physical=list.filter(c=>c.status!=='reference')
const count=s=>physical.filter(c=>c.status===s).length
export const census=`${physical.length} 个实物案例中，${count('holds')} 个满足弱单调，${count('counter')} 个有反例，${count('pending')} 个待核实。山东差价结算单列。`
export const matching=ids=>list.filter(c=>ids.some(id=>id in c.models))
export const presets={'01':{A2:{otc:'free',p:45}},'02':{A2:{otc:'none',loss:5}},'03':{C1:{b:50,s:50,side:'both',rate:1.15}},'04':{B1:{pricing:'fr',sig:70,rho:.6}},'05':{E1:{modeE1:'de'}},'08':{C4:{variant:'return'},E1:{modeE1:'sapp'}},'09':{D2:{otc:'nbp'},D1:{otc:'nbp'}},'15':{E4:{modeE4:'allocation'}},'18':{D3:{book:'coffee'}}}
const minis={}
export function directory(ids,params){
 return `<a data-go href="?find=1" class="finder ${ids.length?'':'on'}"><svg width="18" height="18" viewBox="0 0 20 20" stroke="currentColor" fill="none" stroke-width="1.7"><circle cx="8" cy="8" r="6"/><path d="m13 13 5 5"/></svg>按市场查找 <span>${list.length}</span></a>
 <details class="fold" ${matchMedia('(min-width:921px)').matches?'open':''}><summary>五类机制目录 <span>展开 / 收起</span></summary>
 <div class="sidecap">机制目录 <span>关联案例数</span></div>
 ${categories.map(({k,name,ids:keys,sample})=>{
 const m=models[sample]
 minis[k]??=spark(series(m,defaults(m)).rows)
 const active=keys.includes(ids[0])
 const link=(arr,title)=>`<a data-go class="${arr.length===ids.length&&arr.every(i=>ids.includes(i))?'on':''}" href="?model=${arr.join('-')}"><i>${arr.join('/')}</i><span>${title}</span><em>${matching(arr).length||'例'}</em></a>`
 return `<details class="group" ${active?'open':''}><summary><b>${k}</b>${name}<small>${matching(keys).length}</small></summary>
 <a data-go class="mini" href="?model=${sample}">${minis[k]}${sample} · 默认单位边际</a>
 ${k==='C'?link(['C2','C3'],'超额与全额对照'):k==='D'?link(['D1','D2'],'补买时点对照'):''}
 ${keys.map(id=>link([id],label(id))).join('')}</details>`
 }).join('')}<details class="overview"><summary>比较五类曲线</summary>${categories.map(g=>`<a data-go href="?model=${g.sample}">${minis[g.k]}${g.sample} · ${label(g.sample)}</a>`).join('')}</details><p class="sidecap">各类按案例去重 · “例”为教学对照</p></details>`
}
export function science(c,ids=[]){
 const src=`<a href="${c.url}#objective">买方目标</a><a href="${c.url}#uncertainty">信息时间线</a><a href="${c.url}#dmr">原文判断</a><a href="${esc(c.source)}" target="_blank" rel="noopener">Markdown ↗</a>`
 return `<div class="evidence">
 <div class="between"><h3><a href="?market=${c.num}" data-go>${c.num}　${esc(c.region)} · ${esc(c.market)}</a></h3><span class="tag ${c.status}">${c.status==='reference'?'差价对照 · ':''}${esc(c.buy)}</span></div>
 <p><strong>适用买方</strong>　${esc(c.buyer)} · ${esc(c.lot)}</p><p><strong>关市以后</strong>　${esc(c.flow)}</p>
 <div class="expression">${esc(c.formula)}</div><p><strong>研究范围</strong>　${esc(c.scope)}</p>
 <div class="related">${Object.entries(c.models).map(([id,reason])=>`<a data-go href="?market=${c.num}&model=${id}" class="${ids.includes(id)?'on':''}"><b>${id}　${label(id)} ↗</b> ${esc(reason)}</a>`).join('')}</div>
 <div class="links">${src}</div>
 <details><summary>规则与证据　·　${esc(c.version)}</summary>
 <p>${esc(c.note)}</p><ol>${c.links.map(([t,u])=>`<li><a href="${esc(u)}" target="_blank" rel="noopener noreferrer">${esc(t)} ↗</a></li>`).join('')}</ol></details></div>`
}
export function search(url){
 const values={kind:[...new Set(list.map(c=>c.kind))],region:[...new Set(list.map(c=>c.region))],mechanism:[...categories.map(c=>c.k),...all],status:['holds','counter','pending','reference']}
 const names={kind:'商品',region:'地区',mechanism:'机制',status:'买方 DMR'},grade={holds:'满足弱单调',pending:'待核实',counter:'有反例',reference:'差价对照'}
 const rows=list.filter(c=>Object.keys(values).every(k=>{
  const v=url.get(k)
  return !values[k].includes(v)||(k==='mechanism'?(v.length===1?categories.find(g=>g.k===v).ids.some(i=>i in c.models):v in c.models):c[k]===v)
 }))
 return `<div class="eyebrow">买方视角　/　市场索引</div><h1>按市场查找</h1><p>${census}</p>
 <div class="choices">${Object.entries(values).map(([k,items])=>`<label>${names[k]}<select data-filter="${k}"><option value="">全部</option>${items.map(v=>`<option value="${esc(v)}" ${url.get(k)===v?'selected':''}>${k==='mechanism'?v+' '+(v.length===1?categories.find(g=>g.k===v).name:label(v)):grade[v]||esc(v)}</option>`).join('')}</select></label>`).join('')}</div>
 <div class="between"><b>${rows.length} 个案例</b><a data-go href="?find=1">清除筛选</a></div>
 <div class="results">${rows.map(c=>`<a data-go href="?market=${c.num}"><span>${c.num}</span><div><b>${esc(c.region)} · ${esc(c.market)}</b><small>${esc(c.kind)}　${esc(c.buyer)}　·　${Object.keys(c.models).join(' / ')}</small></div><span class="tag ${c.status}">${grade[c.status]}</span></a>`).join('')}</div>`
}
