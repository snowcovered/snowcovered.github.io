'use strict'
const $ = id => document.getElementById(id)
const scope = '/dmr-market-survey/'
const saved = 'dmr-catalog-v1'
if ($('list')) {
  const width = $('width'), term=$('search'), result=$('result')
  const buttons = [...document.querySelectorAll('.tabs button')]
  const items = [...document.querySelectorAll('.entry')]
  let group='all'
  function plot(){
    const w = Number(width.value), a=201-8.4*w, b=201+8.4*w
    $('dot-a').setAttribute('cx',a)
    $('dot-b').setAttribute('cx',b)
    $('curve').setAttribute('d','M33 23H'+a+'L'+b+' 99H369')
    $('range-text').value=w?(50-w)+' – '+(50+w):'固定 50'
    width.setAttribute('aria-valuetext',$('range-text').value)
    $('plot-desc').textContent = w ? '需求均匀分布于 '+(50-w)+' 到 '+(50+w)+'，单位边际价值在此区间从 80 线性降到 40。':'需求固定为 50，单位边际价值在持仓 50 处从 80 跳到 40。'
  }
  width.addEventListener('input',plot)
  plot()
  function filter(sync){
    const words=term.value.toLowerCase().trim().split(/\s+/).filter(Boolean)
    let n=0
    for(const item of items){
      const d=item.dataset
      item.hidden=!( (group==='all'||group===d.group) && (result.value==='all'||result.value===d.result) && words.every(w=>d.search.toLowerCase().includes(w)))
      if(!item.hidden) n++
    }
    buttons.forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.group===group)))
    $('none').hidden=!!n
    $('count').textContent=n+' 篇'
    const qs=new URLSearchParams()
    if(group!=='all')qs.set('group',group)
    if(result.value!=='all')qs.set('result',result.value)
    if(term.value.trim())qs.set('q',term.value.trim())
    const query=qs.toString()?'?'+qs:''
    if(sync&&location.protocol!=='file:')history.replaceState(null,'',location.pathname+query+location.hash)
    try {sessionStorage.setItem(saved,query)} catch {}
  }
  function restore(){
    const params=new URLSearchParams(location.search)
    group=buttons.find(b=>b.dataset.group===params.get('group'))?.dataset.group || 'all'
    term.value=params.get('q')||''
    result.value=params.get('result')||'all'
    if(!result.value)result.value='all'
    filter(false)
  }
  function preset(grade){
    group='all'; term.value='';result.value=grade;filter(true)
  }
  for(const b of buttons)b.addEventListener('click',()=>{group=b.dataset.group;filter(true)})
  for(const a of document.querySelectorAll('[data-preset]'))a.addEventListener('click',e=>{
    if(e.metaKey||e.ctrlKey||e.altKey||e.shiftKey)return
    e.preventDefault()
    preset(a.dataset.preset)
    location.hash='markets'
    $('markets').scrollIntoView()
  })
  $('reset').addEventListener('click',()=>preset('all'))
  term.addEventListener('input',()=>filter(true))
  result.addEventListener('change',()=>filter(true))
  window.addEventListener('popstate',restore)
  restore()
} else {
  const back=document.querySelector('[data-back]')
  try {
    const qs=sessionStorage.getItem(saved)
    if(qs&&qs.startsWith('?')&&document.referrer.startsWith(location.origin+scope))back.href='./'+qs+'#markets'
  } catch {}
  $('print')?.addEventListener('click',()=>window.print())
  for(const node of document.querySelectorAll('.tex')){
    if(!window.katex) break
    const expr=node.textContent
    try{window.katex.render(expr,node,{displayMode:node.classList.contains('display'),throwOnError:true,strict:'ignore',trust:false})}
    catch {node.textContent=expr;node.classList.add('math-fallback')}
  }
  function adjustEquations(){
    for (const wrap of document.querySelectorAll('.equation')){
      const eq=wrap.querySelector('.display')
      eq.style.fontSize=''
      const formula=eq.querySelector('.katex-display > .katex')
      if(!formula)continue
      const ratio=eq.clientWidth/formula.scrollWidth
      const printing=matchMedia('print').matches
      if(ratio<1)eq.style.fontSize=Math.max(printing?1:13,parseFloat(getComputedStyle(eq).fontSize)*ratio*.99)+'px'
      wrap.classList.toggle('overflow',wrap.scrollWidth>wrap.clientWidth+2)
    }
  }
  const resize=new ResizeObserver(adjustEquations)
  resize.observe(document.querySelector('.paper'))
  document.fonts.ready.then(adjustEquations)
  window.addEventListener('beforeprint',adjustEquations)
  window.addEventListener('afterprint',adjustEquations)
  const toc=[...document.querySelectorAll('.sticky nav a')]
  function section(){
    const current=toc.filter(a=>$(a.hash.slice(1)).getBoundingClientRect().top<150).pop()||toc[0]
    toc.forEach(a=>{if(a===current)a.setAttribute('aria-current','location');else a.removeAttribute('aria-current')})
  }
  document.addEventListener('scroll',section,{passive:true})
  section()
}
