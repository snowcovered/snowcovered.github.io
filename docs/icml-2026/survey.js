'use strict';
const one=s=>document.querySelector(s),all=s=>Array.from(document.querySelectorAll(s))
const progress=one('#progress')
const chapterLinks=all('.sticky nav a').map(a=>[a,document.getElementById(a.hash.slice(1))])
let active,scheduled=false
function scrollUpdate(){
 scheduled=false
 const limit=document.documentElement.scrollHeight-innerHeight
 progress.style.width=(limit>0?Math.min(100,100*scrollY/limit):0)+'%'
 if(!chapterLinks.length)return
 const current=chapterLinks.filter(([,h])=>h.getBoundingClientRect().top<=140).at(-1)?.[0]||chapterLinks[0][0]
 if(current===active)return
 active?.removeAttribute('aria-current')
 active=current;active.setAttribute('aria-current','location')
 const pane=one('aside'),a=active.getBoundingClientRect(),b=pane.getBoundingClientRect()
 if(a.bottom>b.bottom||a.top<b.top)pane.scrollTop+=a.top-b.top-b.height/2
}
function schedule(){if(!scheduled){scheduled=true;requestAnimationFrame(scrollUpdate)}}
addEventListener('scroll',schedule,{passive:true})
addEventListener('resize',schedule)
addEventListener('load',schedule)
document.fonts.ready.then(schedule)
all('.mobile a').forEach(a=>a.addEventListener('click',()=>{one('.mobile').open=false}))
const slider=one('#q')
if(slider){
 const paint=()=>{
 const q=+slider.value, gain=(3*q-75)/10
 one('#prob').textContent=q+'%'
 one('#gain').textContent=(gain>0?'+':'')+gain.toFixed(1)
 one('#pick').textContent=gain>0?'挂单更优':gain<0?'放弃更优':'两种选择收益相同'
 all('[data-q]').forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.q===q)))
 }
 slider.addEventListener('input',paint)
 all('[data-q]').forEach(b=>b.addEventListener('click',()=>{slider.value=b.dataset.q;paint()}))
 paint()
}
const term=one('#term')
if(term){
 const buttons=all('[data-type]'), entries=all('.entry').map(el=>({el,kinds:el.dataset.kind.split(' '),str:el.textContent.toLowerCase()}))
 let type='all'
 function apply(write=false){
  const text=term.value.trim().toLowerCase().split(/\s+/)
  let num=0
  for(const {el,kinds,str} of entries){
   const show=(type==='all'||kinds.includes(type))&&text.every(t=>str.includes(t))
   el.hidden=!show
   if(show)num++
  }
  buttons.forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.type===type)))
  one('#empty').hidden=num!==0
  one('#count').textContent=num+' 篇'+(num!==entries.length?' / 共 212 篇':'')
  if(write){
   const u=new URL(location.href);u.hash=''
   if(type==='all')u.searchParams.delete('type');else u.searchParams.set('type',type)
   if(term.value.trim())u.searchParams.set('q',term.value.trim());else u.searchParams.delete('q')
   history.replaceState(null,'',u)
  }
  schedule()
 }
 function restore(){
  const params=new URLSearchParams(location.search),key=params.get('type')
  type=buttons.some(b=>b.dataset.type===key)?key:'all'
  term.value=params.get('q')||''
  apply()
  const el=document.getElementById(location.hash.slice(1))
  if(el&&el.classList.contains('entry')&&!el.hidden){el.open=true;requestAnimationFrame(()=>el.scrollIntoView({block:'start'}))}
 }
 buttons.forEach(b=>b.addEventListener('click',()=>{type=b.dataset.type;apply(true)}))
 term.addEventListener('input',()=>apply(true))
 one('#clear').addEventListener('click',()=>{term.value='';type='all';apply(true);term.focus()})
 for(const {el} of entries)el.addEventListener('toggle',schedule)
 addEventListener('hashchange',restore)
 restore()
}
schedule()
