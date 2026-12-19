import {fields,path,frames,ou,simulate,moments,cloud} from './score-math.js';
import {cover,frame,field} from './score-plots.js';

const $=id=>document.getElementById(id);
const all=s=>[...document.querySelectorAll(s)];
const write=(id,s)=>$(id).textContent=s;
const fmt=(x,n=3)=>Math.abs(x)<.5*10**(-n)?(0).toFixed(n):x.toFixed(n);
const vec=v=>'('+v.map(x=>fmt(x)).join(', ')+')';
const size=x=>x>0&&x<.001?x.toExponential(2):fmt(x);
const clamp=(v,min,max)=>Math.min(max,Math.max(min,v));

renderMathInElement(document.querySelector('main'),{
  delimiters:[{left:'\\[',right:'\\]',display:true},{left:'\\(',right:'\\)',display:false}],
  throwOnError:true,errorCallback:(message,error)=>{throw error}
});
const book=document.querySelector('.bookmarks'),toggle=document.querySelector('.book-toggle');
function bookmarks(open){
  book.classList.toggle('is-open',open);toggle.setAttribute('aria-expanded',open);
}
toggle.onclick=()=>bookmarks(!book.classList.contains('is-open'));
document.addEventListener('click',e=>{if(!book.contains(e.target)||e.target.closest('.bookmarks a'))bookmarks(false)});
document.addEventListener('keydown',e=>{
  if(e.key==='Escape'&&book.classList.contains('is-open')){bookmarks(false);toggle.focus()}
});
const groups=[all('.toc a'),all('.score-mark>a')];
function mark(){
  for(const group of groups){
    const active=group.filter(a=>$(a.hash.slice(1)).getBoundingClientRect().top<125).at(-1);
    for(const a of group)if(a===active)a.setAttribute('aria-current','location');else a.removeAttribute('aria-current');
  }
}
window.addEventListener('scroll',mark,{passive:true});
function fit(){
  for(const el of all('.katex-display')){
    if(!el.clientWidth)continue;
    el.style.fontSize='';
    const w=el.querySelector('.katex-html').getBoundingClientRect().width;
    if(w>el.clientWidth-8)el.style.fontSize=Math.max(12,parseFloat(getComputedStyle(el).fontSize)*(el.clientWidth-8)/w)+'px';
  }
}
window.addEventListener('resize',fit);
document.addEventListener('toggle',fit,true);
fit();mark();
document.fonts.ready.then(()=>{
  fit();
  if(location.hash)$(location.hash.slice(1))?.scrollIntoView();
  mark();
});

function switchPair(first,second,action){
  for(const id of [first,second])$(id).onclick=()=>{
    $(first).setAttribute('aria-pressed',id===first);
    $(second).setAttribute('aria-pressed',id===second);
    action(id===second);
  };
}

let x=2.85,y=1.25,relative=true;
function probe(){
  const t=+$('at').value,{p,s,D,u}=fields(t,x,y),length=Math.hypot(...s);
  const scale=field($('field'),t,x,y,relative);
  write('atValue',fmt(t,2));write('xy',vec([x,y]));
  write('prob',size(p));write('normP',size(p*length));write('normS',size(length));
  write('scale','右上角金线表示长度 '+scale+'。'+(relative?'注意图像角落，尾部的相对变化仍然很大。':'尾部的绝对梯度很小，箭头可能短于一个像素。'));
  write('den',vec(D));write('scoreValue',vec(s));write('velocity',vec(u));
  $('readback').innerHTML='<a class="inline-link" href="#probe">↑ 返回探针</a>　t = '+fmt(t,2)+'　x = '+vec([x,y])+'　'+(t===1?'终点用解析边缘场直接计算。':'三项读数取自同一个探针。');
}
switchPair('absolute','relative',state=>{relative=state;probe()});
$('at').oninput=probe;
function locate(a,b){x=clamp(a,-3.8,3.8);y=clamp(b,-2.3,2.3);probe()}
$('tail').onclick=()=>locate(2.85,1.25);
$('ridge').onclick=()=>{const {m,V}=path(+$('at').value);locate(m+Math.sqrt(V),0)};
$('axis').onclick=()=>locate(0,.75);
const cv=$('field');
function pointer(e){
  const r=cv.getBoundingClientRect();
  locate(8*(e.clientX-r.left)/r.width-4,2.5-5*(e.clientY-r.top)/r.height);
}
cv.onpointerdown=e=>{cv.setPointerCapture(e.pointerId);pointer(e)};
cv.onpointermove=e=>{if(cv.hasPointerCapture(e.pointerId))pointer(e)};
cv.onkeydown=e=>{
  const d={ArrowRight:[1,0],ArrowLeft:[-1,0],ArrowUp:[0,1],ArrowDown:[0,-1]}[e.key];
  if(d){e.preventDefault();locate(x+d[0]*.1,y+d[1]*.1)}
};
probe();

function player(id,duration,start,draw){
  const parent=$(id);
  parent.innerHTML='<div class="actions"><button class="primary">播放</button><button>重置</button></div>'+
    '<label class="timeline"><input type="range" min="0" max="'+frames+'" step="1" aria-label="模拟时间"><span class="time"></span></label>';
  const [play,reset]=parent.querySelectorAll('button'),slider=parent.querySelector('input');
  const display=parent.querySelector('.time');
  let k=start,token=null;
  function pause(){cancelAnimationFrame(token);token=null;play.textContent='播放'}
  function set(i){
    k=i;slider.value=i;display.textContent='t = '+fmt(k/frames*duration,3);
    draw(k);
  }
  function busy(on){for(const e of [play,reset,slider])e.disabled=on}
  play.onclick=()=>{
    if(token!==null)return pause();
    if(k===frames)set(0);
    play.textContent='暂停';
    const offset=performance.now()-k*75;
    function tick(time){
      const i=clamp(Math.floor((time-offset)/75),0,frames);
      if(i!==k)set(i);
      if(k===frames)pause();else token=requestAnimationFrame(tick);
    }
    token=requestAnimationFrame(tick);
  };
  slider.oninput=()=>{pause();set(+slider.value)};
  reset.onclick=()=>{pause();set(0)};
  set(start);
  return {pause,busy,set,refresh:()=>set(k)};
}

let paths,density=false,worker,timer;
const trio=player('trio',1,frames,k=>{
  if(!paths)return;
  const target=Math.sqrt(path(k/frames).V);
  const values=paths.map((a,j)=>{
    frame($(['ode','noisy','corrected'][j]),a,k,j,density);
    const v=Math.sqrt(moments(cloud(a,k)).yy);
    write('m'+j,'纵向均方根 '+fmt(v));
    return v;
  });
  write('target','理论均方根 '+fmt(target));
  write('viewKey',density?'亮度表示经验密度':'金线跟踪同一编号的粒子');
  write('compare',!k?'同一起点，三组初始样本逐个相同。':+$('sigma').value===0?'扩散与修正同时为零，三组轨迹重合。':
    '相对理论值的绝对偏差　'+values.map((v,j)=>['ODE ','直接加噪 ','修正后 '][j]+size(Math.abs(v-target))).join('　·　'));
});
switchPair('paths','density',v=>{density=v;trio.refresh()});
let showCover=true;
function update(){
  const sigma=+$('sigma').value;
  write('strength',fmt(sigma,2));
  trio.pause();trio.busy(true);
  clearTimeout(timer);worker?.terminate();
  paths=null;
  write('compare','正在用同一批初始样本重新计算…');
  function ready(data){
    paths=data;
    if(showCover){cover($('cover'),data);showCover=false}
    worker?.terminate();worker=null;
    trio.busy(false);trio.refresh();
  }
  timer=setTimeout(()=>{
    try{
      worker=new Worker(new URL('./score-worker.js',import.meta.url),{type:'module'});
      worker.onmessage=e=>ready(e.data);
      worker.onerror=e=>{e.preventDefault();ready(simulate(sigma))};
      worker.postMessage(sigma);
    }catch{ready(simulate(sigma))}
  },75);
}
$('sigma').oninput=update;update();
let far=false,walk=ou();
const langevin=player('langevin',5,0,k=>{
  const t=5*k/frames,pts=cloud(walk,k),{x,y,xx,yy}=moments(pts);
  frame($('walker'),walk,k,0,false,true);
  frame($('population'),walk,k,0,true,true);
  write('single','当前位置 '+vec([pts[0],pts[1]]));
  write('group','均值 '+vec([x,y])+'　平均坐标方差 '+fmt((xx+yy-x*x-y*y)/2));
  write('ouRead',far?'初始位置集中在 (3.5, 0) 附近。当前理论横向均值 '+fmt(3.5*Math.exp(-t))+'，坐标方差 '+fmt(1-(1-.15**2)*Math.exp(-2*t))+'。':'从标准高斯出发，理论均值始终是 (0, 0)，每个坐标的方差始终是 1。');
});
switchPair('stationary','far',v=>{langevin.pause();far=v;walk=ou(far);langevin.set(0)});
function journal(save=false){
  try{
    const key='de-playground-journal-v1',entries=JSON.parse(localStorage.getItem(key)||'{}')||{};
    if(save){
      entries.score={...entries.score,note:$('note').value,explored:$('explored').checked};
      localStorage.setItem(key,JSON.stringify(entries));
    }else{
      $('note').value=entries.score?.note||'';$('explored').checked=!!entries.score?.explored;
    }
    write('storage','与实验室的学习手记同步，保存在此浏览器。');
  }catch{write('storage','浏览器存储不可用，记录仅保留在当前页面。')}
}
journal();$('note').oninput=$('explored').onchange=()=>journal(true);
