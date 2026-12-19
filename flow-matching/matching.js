import {risks,descent} from './learning-math.js';
import {checkpoints} from './figure7-weights.js';
import {evaluateNet} from './figure7-run.js';
import {regions,profile,ranks32,balance,observe,figureSamples,positions,localState,steps,binCount,binWidth,binOf,masses,targetMasses,binError,pairedSamples} from './matching-math.js';
const $=id=>document.getElementById(id),all=s=>[...document.querySelectorAll(s)];
const clamp=(x,lo,hi)=>Math.max(lo,Math.min(hi,x));
const fmt=(x,d=3)=>Math.abs(x)<.5*10**(-d)?(0).toFixed(d):x.toFixed(d);
const mint='#78f0cd',gold='#ffc775',blue='#88baff',orange='#ffab72',ink='#0b1324',pale='#c5d4eb',white='#f5f9ff';
const write=(id,value)=>{$(id).textContent=value};
renderMathInElement(document.querySelector('main'),{
  delimiters:[{left:'\\[',right:'\\]',display:true},{left:'\\(',right:'\\)',display:false}],
  throwOnError:true,errorCallback:(message,error)=>{throw error}
});
const links=all('.toc a'),marks=all('.fm-mark a[href^="#"]');
function markSection(){
  const atEnd=innerHeight+scrollY>=document.documentElement.scrollHeight-2;
  const track=(anchors)=>{
    const current=atEnd?anchors.at(-1):anchors.filter(a=>$(a.hash.slice(1)).getBoundingClientRect().top<125).at(-1);
    for(const a of anchors){
      if(a===current)a.setAttribute('aria-current','location');
      else a.removeAttribute('aria-current');
    }
  };
  track(links);track(marks);
}
const book=document.querySelector('.bookmarks'),toggle=document.querySelector('.book-toggle');
function bookmarks(open){
  book.classList.toggle('is-open',open);toggle.setAttribute('aria-expanded',String(open));
}
toggle.onclick=()=>bookmarks(!book.classList.contains('is-open'));
document.addEventListener('click',e=>{if(!book.contains(e.target)||e.target.closest('.bookmarks a'))bookmarks(false)});
document.addEventListener('keydown',e=>{
  if(e.key==='Escape'&&book.classList.contains('is-open')){bookmarks(false);toggle.focus()}
});
window.addEventListener('scroll',markSection,{passive:true});
function integer(id){
  const el=$(id);
  const x=Number.isFinite(el.valueAsNumber)?Math.round(el.valueAsNumber):Number(el.defaultValue);
  el.value=clamp(x,+el.min,+el.max);
  return +el.value;
}
function seedInput(prefix,replace){
  const input=$(prefix+'-seed');
  input.onchange=()=>replace(integer(input.id));
  input.onkeydown=e=>{if(e.key==='Enter')input.blur()};
  $(prefix+'-fresh').onclick=()=>{
    input.value=(integer(input.id)+1)>>>0;replace(+input.value);
  };
}

// The playback cursor is an integer grid index. No random draw is made by this clock.
function timeline(id,name,draw,label=(k,n)=>'t = '+fmt(k/steps,3)){
  const bar=$(id+'-clock');
  bar.innerHTML='<label class="timeline"><output class="time"></output><input type="range" min="0" max="1" step="1" aria-label="'+name+'"></label>'+
    '<div class="actions"><button class="primary">播放</button><button>倒放</button><button>重置</button>'+
    '<select aria-label="'+name+'播放速度">'+[.25,.5,1,2,4].map(s=>'<option value="'+s+'" '+(s===1?'selected':'')+'>'+s+'×</option>').join('')+'</select></div>';
  const slider=bar.querySelector('input'),time=bar.querySelector('output'),speed=bar.querySelector('select');
  const [play,reverse,reset]=bar.querySelectorAll('button');
  let max=1,k=0,dir=0,raf,last,progress=0;
  function stop(){
    cancelAnimationFrame(raf);dir=0;play.textContent='播放';reverse.textContent='倒放';
  }
  function show(i){
    k=clamp(Math.round(i),0,max);
    slider.value=k;
    time.value=label(k,max);slider.setAttribute('aria-valuetext',time.value);
    draw(k);
  }
  function seek(i){stop();show(i)}
  function tick(now){
    progress+=dir*clamp(now-last,0,150)*Number(speed.value)/(8500/max);
    last=now;
    const next=dir===1?Math.floor(progress):Math.ceil(progress);
    if(next!==k)show(next);
    if(dir>0?k===max:k===0)stop();else raf=requestAnimationFrame(tick);
  }
  function run(direction){
    if(dir===direction){stop();return}
    stop();
    if(direction>0&&k===max)show(0);
    if(direction<0&&k===0)show(max);
    dir=direction;progress=k;last=performance.now();
    (dir>0?play:reverse).textContent='暂停';
    raf=requestAnimationFrame(tick);
  }
  play.onclick=()=>run(1);reverse.onclick=()=>run(-1);reset.onclick=()=>seek(0);
  slider.oninput=()=>seek(+slider.value);
  document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()});
  window.addEventListener('pagehide',stop);
  return {get index(){return k},get fraction(){return k/max},stop,seek,
    set(n,fraction=k/max){slider.max=max=n;seek(fraction*n)},refresh:()=>show(k)};
}

function frame(canvas){
  const {width:w,height:h}=canvas.getBoundingClientRect();
  if(w<50||h<40)return null;
  const ratio=Math.min(2.5,devicePixelRatio||1);
  const width=Math.round(w*ratio),height=Math.round(h*ratio);
  if(canvas.width!==width||canvas.height!==height){canvas.width=width;canvas.height=height}
  const c=canvas.getContext('2d');
  c.setTransform(width/w,0,0,height/h,0,0);c.clearRect(0,0,w,h);
  c.lineJoin='round';c.lineCap='round';
  return {c,w,h};
}
function pixel(e){
  const r=e.currentTarget.getBoundingClientRect();
  return [e.clientX-r.left,e.clientY-r.top];
}
function line(c,pts,color,width=1,dash=[]){
  c.beginPath();pts.forEach(([x,y],i)=>i?c.lineTo(x,y):c.moveTo(x,y));
  c.setLineDash(dash);c.strokeStyle=color;c.lineWidth=width;c.stroke();c.setLineDash([]);
}
function dot(c,p,r,fill,border,width=1.5){
  c.beginPath();c.arc(p[0],p[1],r,0,2*Math.PI);
  if(fill){c.fillStyle=fill;c.fill()}
  if(border){c.lineWidth=width;c.strokeStyle=border;c.stroke()}
}
function textAt(c,s,x,y,color=pale,align='left',size=12){
  c.fillStyle=color;c.font='500 '+size+'px system-ui, sans-serif';
  c.textAlign=align;c.textBaseline='middle';c.fillText(s,x,y);
}
function arrow(c,a,b,color,width=2.5,dash=[]){
  const length=Math.hypot(b[0]-a[0],b[1]-a[1]);
  if(length<.1)return;
  const angle=Math.atan2(b[1]-a[1],b[0]-a[0]);
  const head=t=>b.map((z,i)=>z-Math.min(11,length*.32)*[Math.cos,Math.sin][i](angle+t));
  line(c,[a,b],color,width,dash);
  line(c,[head(.45),b,head(-.45)],color,width);
}

// Figure 5 · one joint sample reused by every time slice
let cloud=figureSamples(integer('path-seed')),star=[1.95,1.4],heat=true;
const times=[0,.25,.5,.75,1],films=[];
const colors=[[32,20,61],[66,64,138],[33,141,144],[98,204,134],[255,228,107]];
const palette=Array.from({length:257},(_,i)=>{
  const a=i/64,k=Math.min(3,Math.floor(a));
  return 'rgb('+colors[k].map((v,j)=>Math.round(v+(colors[k+1][j]-v)*(a-k))).join(',')+')';
});
function redStar(c,x,y,r){
  c.beginPath();
  for(let i=0;i<10;i++){
    const a=Math.PI*(i/5-.5),s=i%2 ? .45*r:r;
    c.lineTo(x+s*Math.cos(a),y+s*Math.sin(a));
  }
  c.closePath();c.fillStyle='#ff4351';c.fill();c.strokeStyle='#ffe6ce';c.lineWidth=1.1;c.stroke();
}
function tile(canvas,t,z){
  const f=frame(canvas);if(!f)return;
  const {c,w,h}=f;
  const X=a=>w*(.5+a/8),Y=b=>h*(.5-b/8);
  c.fillStyle=heat?palette[0]:ink;c.fillRect(0,0,w,h);
  if(t===1&&z){
    dot(c,[X(z[0]),Y(z[1])],w*.06,'#ffe26b33');
  }else{
    const points=positions(cloud,t,z);
    if(heat){
      // Cells align with the eight squares in the target; count before colouring.
      const n=50,bins=new Uint16Array(n*n);
      let peak=0;
      for(let j=0;j<points.length;j+=2){
        const i=Math.floor((.5+points[j]/8)*n),k=Math.floor((.5-points[j+1]/8)*n);
        if(i>=0&&i<n&&k>=0&&k<n)peak=Math.max(peak,++bins[k*n+i]);
      }
      for(let j=0;j<bins.length;j++)if(bins[j]){
        c.fillStyle=palette[Math.round(256*Math.sqrt(bins[j]/peak))];
        const x=j%n,y=Math.floor(j/n);
        c.fillRect(x*w/n,y*h/n,w/n+.32,h/n+.32);
      }
    }else{
      const width=Math.max(.8,w*.0053);
      c.fillStyle='#88f5d678';
      for(let i=0;i<points.length;i+=2)c.fillRect(X(points[i])-width/2,Y(points[i+1])-width/2,width,width);
    }
  }
  if(z)redStar(c,X(z[0]),Y(z[1]),clamp(w*.055,4,14));
}
function movie(k){
  const t=k/steps;
  tile($('cond'),t,star);tile($('marg'),t,null);
  all('#figure5 .frame-time').forEach(el=>el.textContent='t = '+fmt(t,3));
  films.forEach(o=>o.btn.setAttribute('aria-pressed',String(t===o.t)));
  const pair=p=>'('+p.map(a=>fmt(a,3)).join(', ')+')';
  write('star-pos','★  z = '+pair(star));
  write('center-pos','条件均值 '+pair(star.map(x=>t*x)));
  write('std','标准差 '+fmt(1-t,3));
}
const pathClock=timeline('path','概率路径时间',movie);
for(const name of ['cond','marg'])for(const t of times){
  const btn=document.createElement('button'),canvas=document.createElement('canvas');
  btn.setAttribute('aria-label',(name==='cond'?'条件':'边缘')+'截面 t = '+t);
  btn.append(canvas,'t='+fmt(t,2));$(name+'-film').append(btn);
  btn.onclick=()=>pathClock.seek(Math.round(t*steps));
  films.push({btn,canvas,t,conditional:name==='cond'});
}
function stills(onlyStar=false){
  for(const {canvas,t,conditional} of films)if(!onlyStar||conditional)tile(canvas,t,conditional?star:null);
}
function pictureMode(next){
  heat=next;$('heat').setAttribute('aria-pressed',String(heat));$('dots').setAttribute('aria-pressed',String(!heat));
  $('color-scale').hidden=!heat;stills();pathClock.refresh();
}
$('dots').onclick=()=>pictureMode(false);$('heat').onclick=()=>pictureMode(true);
seedInput('path',seed=>{
  pathClock.stop();cloud=figureSamples(seed);
  const target=figureSamples(seed^0x9e3779b9,1);
  star=[target[2],target[3]].map(v=>Math.round(v*100)/100);stills();pathClock.refresh();
});
function moveTarget(x,y){
  star=[x,y].map(v=>clamp(Math.round(v*100)/100,-3.5,3.5));
  stills(true);pathClock.refresh();
}
$('star-reset').onclick=()=>moveTarget(1.95,1.4);
function dragOn(canvas,change){
  const update=e=>{
    const r=canvas.getBoundingClientRect();
    change(e.clientX-r.left,e.clientY-r.top,r.width,r.height);
  };
  canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);update(e)};
  canvas.onpointermove=e=>{if(canvas.hasPointerCapture(e.pointerId))update(e)};
}
dragOn($('cond'),(x,y,w,h)=>moveTarget(8*x/w-4,4-8*y/h));
$('cond').onkeydown=e=>{
  const d={ArrowLeft:[-.1,0],ArrowRight:[.1,0],ArrowUp:[0,.1],ArrowDown:[0,-.1]}[e.key];
  if(d){e.preventDefault();moveTarget(star[0]+d[0],star[1]+d[1])}
};
pathClock.set(steps,.5);

// Posterior explorer. Densities are only used for display, never as a denominator.
let model={left:-3,right:3,p:.5},probe=.75,plotArea;
const localClock=timeline('loc','后验实验时间',drawLocal);
const sign=(x,n=3)=>(x>0&&x>=.5*10**(-n)?'+':'')+fmt(x,n);
const percent=x=>fmt(100*x,1)+'%';
function logFormat(log){
  if(log>=Math.log(.0001))return fmt(Math.exp(log),5);
  const exponent=Math.floor(log/Math.LN10),m=Math.exp(log-exponent*Math.LN10);
  return (m>=9.995?'1.00e'+(exponent+1):m.toFixed(2)+'e'+exponent);
}
function ticks(c,L,R,T,B,peak,label,ticksX,title='位置 x'){
  for(let j=0;j<=3;j++){
    const y=B-(B-T)*j/3;
    line(c,[[L,y],[R,y]],'#263750');
    textAt(c,fmt(peak*j/3,peak>2?1:2),L-7,y,pale,'right',11);
  }
  for(const [x,value] of ticksX){
    line(c,[[x,T],[x,B]],'#1e2d46');
    textAt(c,String(value),x,B+15,pale,'center',11);
  }
  textAt(c,label,L,14);textAt(c,title,R,14,pale,'right');
}
function densityPlot(t,state){
  const f=frame($('pdf-plot'));if(!f)return;
  const {c,w,h}=f,L=44,R=w-19,T=31,B=h-31;
  plotArea={L,R};
  const X=x=>L+(x+6)*(R-L)/12;
  // Add samples within each narrow peak, even for sigma = .01.
  const xs=Array.from({length:601},(_,i)=>-6+i/50);
  for(const z of [model.left,model.right])for(let j=-80;j<=80;j++){
    const x=t*z+(1-t)*j/16;if(x>-6&&x<6)xs.push(x);
  }
  xs.sort((a,b)=>a-b);
  const rows=xs.map(x=>[X(x),localState(x,t,model)]);
  const peak=1.14*Math.max(...rows.map(row=>row[1].total));
  const Y=p=>B-p/peak*(B-T);
  ticks(c,L,R,T,B,peak,'概率密度',[-6,-4,-2,0,2,4,6].map(x=>[X(x),x]));
  for(const [key,col] of [['a',blue],['b',orange],['total',mint]]){
    const pts=rows.map(([x,d])=>[x,Y(d[key])]);
    if(key!=='total'){
      c.beginPath();c.moveTo(L,B);pts.forEach(([x,y])=>c.lineTo(x,y));c.lineTo(R,B);
      c.closePath();c.fillStyle=col+'26';c.fill();
    }
    line(c,pts,col,key==='total'?2.1:2,key==='total'?[]:[5,4]);
  }
  const x=X(probe);
  line(c,[[x,T-4],[x,B]],white,1.4);
  line(c,[[x-4,T-6],[x,T-1],[x+4,T-6]],white,2);
  for(const [y,col] of [[state.a,blue],[state.b,orange],[state.total,mint]])dot(c,[x,Y(y)],4,col,ink);
  textAt(c,'x = '+fmt(probe),clamp(x,L+82,R-78),14,white,'center',12);
}
function speeds(state){
  const f=frame($('speed-plot'));if(!f)return;
  const {c,w,h}=f,left=w>420?106:66,right=w-(w>420?100:76),middle=(left+right)/2;
  const max=Math.max(Math.abs(state.uL),Math.abs(state.uR)),unit=(right-left)/2/max;
  line(c,[[middle,8],[middle,h-8]],'#637492',1,[3,4]);
  const rows=[['左群',state.uL,blue],['右群',state.uR,orange],['边缘',state.u,mint]];
  rows.forEach(([name,v,col],i)=>{
    const y=h*(i+.5)/3;
    textAt(c,name,left-13,y,col,'right',14);
    line(c,[[left,y],[right,y]],'#283a55');
    arrow(c,[middle,y],[middle+v*unit,y],col,3);
    dot(c,[middle,y],4,col,ink);
    textAt(c,sign(v),w-11,y,col,'right',w>420?14:12);
  });
}
function drawLocal(k){
  const t=k/steps,s=localState(probe,t,model);
  densityPlot(t,s);speeds(s);
  write('x-val',fmt(probe));write('share-l','左群占比 '+percent(s.l));write('share-r','右群占比 '+percent(s.r));
  document.querySelector('.split-bar div').style.width=(s.l*100)+'%';
  write('pl',logFormat(s.la));write('pr',logFormat(s.lb));
  write('wl',fmt(model.p,2));write('wr',fmt(1-model.p,2));
  write('al',logFormat(s.la+Math.log(model.p)));write('ar',logFormat(s.lb+Math.log1p(-model.p)));
  write('ql',logFormat(s.logL));write('qr',logFormat(s.logR));
  write('ul',sign(s.uL));write('ur',sign(s.uR));
  const factor=(q,v)=>fmt(q)+' × ('+sign(v)+')';
  write('term-l',factor(s.l,s.uL));write('term-r',factor(s.r,s.uR));write('local-u',sign(s.u));
  write('speed-note','三支箭头均从探针位置出发，共用随参数调整的速度刻度。向右为正，向左为负。');
  const conclusion=k===0?'此刻两群的条件分布完全一样，观察位置不会改变先验。':
    Math.abs(s.u)<1e-8?'此处两群的加权速度恰好抵消，边缘速度为零。':
    (Math.abs(s.l-s.r)<1e-8?'两群在这里的贡献相等。':(s.l>s.r?'左':'右')+'群在这里贡献的密度更多。')+
    '合并后，粒子向'+(s.u>0?'右':'左')+'运动。';
  write('diagnosis',conclusion+'  如果只按先验平均，此处速度为 '+sign(model.p*s.uL+(1-model.p)*s.uR)+'。');
}
function setProbe(x){
  $('probe').value=x;probe=+$('probe').value;localClock.refresh();
}
$('probe').oninput=e=>setProbe(+e.target.value);
$('origin').onclick=()=>setProbe(0);
$('left-center').onclick=()=>setProbe(localClock.index/steps*model.left);
$('right-center').onclick=()=>setProbe(localClock.index/steps*model.right);
dragOn($('pdf-plot'),x=>{if(plotArea)setProbe((x-plotArea.L)*12/(plotArea.R-plotArea.L)-6)});
$('pdf-plot').onkeydown=e=>{
  if(['ArrowLeft','ArrowRight'].includes(e.key)){
    e.preventDefault();setProbe(probe+(e.key==='ArrowLeft'?-.05:.05));
  }
};
localClock.set(198,76/198);
// Pairing experiment · both panels render the identical array of starting points.
const pairClock=timeline('pair','轨迹对比时间',drawPair);
let samples,selected=0,delayed,applied;
function otherParticle(){
  for(let j=1;j<=samples.initial.length;j++){
    const idx=(selected+j)%samples.initial.length;
    if(samples.targets[idx]!==samples.marginal[steps][idx]){
      selected=idx;break;
    }
  }
  $('trace').value=selected+1;
}
function trajectories(canvas,data,k,col){
  const f=frame(canvas);if(!f)return;
  const {c,w,h}=f,L=35,R=w-17,T=26,B=h-26;
  const X=i=>L+(R-L)*i/steps,Y=v=>B-(B-T)*(v+5)/10;
  textAt(c,'位置',L,12);textAt(c,'时间 t',R,12,pale,'right');
  for(let j=-4;j<=4;j+=2){
    line(c,[[L,Y(j)],[R,Y(j)]],j?'#1e2d46':'#3a4c64');
    textAt(c,String(j),L-7,Y(j),pale,'right',11);
  }
  for(const t of [0,.25,.5,.75,1]){
    line(c,[[X(steps*t),T],[X(steps*t),B]],'#1e2d46');
    textAt(c,''+t,X(steps*t),B+13,pale,'center',11);
  }
  for(const z of [applied.left,applied.right])dot(c,[R,Y(z)],4.2,'#ff6879',ink);
  for(let n=0;n<42;n++){
    const i=(selected+n*23+1)%samples.initial.length;
    c.beginPath();
    for(let j=0;j<=k;j++){
      const x=X(j),y=Y(data[j][i]);if(j===0)c.moveTo(x,y);else c.lineTo(x,y);
    }
    c.strokeStyle=col+'6b';c.lineWidth=1;c.stroke();dot(c,[X(k),Y(data[k][i])],1.7,col);
  }
  line(c,[[X(k),T],[X(k),B]],white+'99',1);
  const trajectory=data.map((v,i)=>[X(i),Y(v[selected])]);
  line(c,trajectory,gold+'80',1.3,[3,5]);line(c,trajectory.slice(0,k+1),gold,2.4);
  dot(c,trajectory[k],5,gold,ink);
}
function bars(canvas,bins,expected,cap,col,x){
  const f=frame(canvas);if(!f)return;
  const {c,w,h}=f,L=39,R=w-17,T=29,B=h-28,cell=(R-L)/binCount;
  const X=j=>L+(j+.5)*cell,Y=p=>B-p/cap*(B-T);
  ticks(c,L,R,T,B,cap,'每格概率',[-6,-3,0,3,6].map(v=>[X(binOf(v)),v]));
  const path=[];
  bins.forEach((v,j)=>{
    const x0=L+cell*j;
    c.fillStyle=col+'be';c.fillRect(x0+.35,Y(v),cell-.7,B-Y(v));
    path.push([x0,Y(expected[j])],[x0+cell,Y(expected[j])]);
  });
  line(c,path,white,1.4);
  dot(c,[X(binOf(x)),B],4.3,gold,ink);
}
function drawPair(k){
  if(!samples)return;
  const t=k/steps,A=samples.conditional[k],B=samples.marginal[k];
  const a=masses(A),b=masses(B),expected=targetMasses(t,applied);
  const cap=1.09*Math.max(...a,...b,...expected);
  trajectories($('c-lines'),samples.conditional,k,blue);
  trajectories($('m-lines'),samples.marginal,k,mint);
  bars($('c-bars'),a,expected,cap,blue,A[selected]);
  bars($('m-bars'),b,expected,cap,mint,B[selected]);
  write('point-c','x = '+fmt(A[selected]));write('point-m','x = '+fmt(B[selected]));
  write('err-c',percent(binError(a,expected)));write('err-m',percent(binError(b,expected)));
  const l=samples.targets[selected],r=samples.marginal[steps][selected];
  write('trace-note','粒子 #'+(selected+1)+' 从 '+fmt(samples.initial[selected])+' 出发。对应的条件轨迹终点为 '+fmt(l,1)+'，边缘轨迹终点为 '+fmt(r,1)+'。'+
    (l===r?'这次终点相同，途中位置仍可能不同。':'同一个起点分别去了两个不同的目标。')+' 金色虚线表示后续轨迹。');
  const j=Math.min(k,steps-1);
  write('accuracy',(k===steps?'终点按极限计算。在 t = 0.995 时，':'当前时刻，')+'边缘 ODE 最大分位数残差为 '+samples.residuals[j].toExponential(2)+'。白线来自理论分布，柱高差异保留了有限样本波动。');
}
function rebuildPair(initial=false){
  clearTimeout(delayed);
  const keep=pairClock.index;
  applied={...model};
  samples=pairedSamples(integer('pair-seed'),applied);
  if(initial){selected=-1;otherParticle()}
  write('params-link','目标 '+fmt(applied.left,1)+' / '+fmt(applied.right,1)+'　左群先验 '+percent(applied.p)+' · 调整 ↑');
  pairClock.set(steps,initial ? .75:keep/steps);
  $('pairing').removeAttribute('aria-busy');
}
$('trace').onchange=()=>{selected=integer('trace')-1;pairClock.refresh()};
$('trace').onkeydown=e=>{if(e.key==='Enter')e.currentTarget.blur()};
$('another').onclick=()=>{otherParticle();pairClock.refresh()};
seedInput('pair',()=>rebuildPair());
function params(){
  model={left:+$('left').value,right:+$('right').value,p:+$('prior').value/100};
  write('left-val',fmt(model.left,1));write('right-val',fmt(model.right,1));write('prior-val',percent(model.p));
  localClock.refresh();
}
for(const name of ['left','right','prior']){
  $(name).oninput=()=>{
    params();pairClock.stop();clearTimeout(delayed);
    $('pairing').setAttribute('aria-busy','true');
    delayed=setTimeout(()=>rebuildPair(),125);
  };
}
$('symmetric').onclick=()=>{
  $('left').value=-3;$('right').value=3;$('prior').value=50;
  params();setProbe(0);rebuildPair();
};
params();rebuildPair(true);

// A time-position portrait of actual conditional paths for the chapter header.
const portrait=pairedSamples(184,{left:-3,right:3,p:.5},130).conditional;
function cover(){
  const f=frame($('cover'));if(!f)return;
  const {c,w,h}=f,X=t=>w*(.08+.84*t),Y=x=>h*(.5-.125*x);
  for(const t of [0,.25,.5,.75,1]){
    const x=X(t);
    line(c,[[x,h*.08],[x,h*.92]],'#a9cef02b',1,[2,6]);
  }
  for(let i=0;i<portrait[0].length;i++){
    const col=portrait[steps][i]<0?blue:mint;
    line(c,[[X(0),Y(portrait[0][i])],[X(1),Y(portrait[steps][i])]],col+'2b',.94);
    for(const t of [0,.25,.5,.75])dot(c,[X(t),Y(portrait[t*steps][i])],t===.5?2.25:1.6,col+'9b');
  }
  const id=8;
  line(c,[[X(0),Y(portrait[0][id])],[X(1),Y(portrait[steps][id])]],gold,2);
  for(const t of [0,.25,.5,.75])dot(c,[X(t),Y(portrait[t*steps][id])],3.7,gold,ink);
  dot(c,[X(1),Y(3)],7,mint,ink);dot(c,[X(1),Y(-3)],7,blue,ink);
}

// §3.2. Both experiments draw from analytic solutions on fixed axes.
// Only the vertical jitter of a particle is decorative. Its x coordinate is exact.
const ranksByWidth=new Map([0,2].map(r=>[r,ranks32(r,324)]));
function chart32(canvas,extent,upper){
  const f=frame(canvas);
  if(!f)return;
  const {c,w,h}=f,l=w<500?31:42,r=w-16,b=h-109;
  const X=x=>l+(r-l)*(1+x/extent)/2,Y=y=>b-(b-22)*y/upper;
  const xtick=w<480?2:1;
  for(let x=-Math.floor(extent/xtick)*xtick;x<=extent;x+=xtick){
    line(c,[[X(x),19],[X(x),b]],x===0?'#496082':'#20304a',1,[3,4]);
    textAt(c,String(x),X(x),b+12,pale,'center',11);
  }
  for(const y of upper>1?[0,.25,.5,.75,1]:[0,.1,.2,.3,.4]){
    line(c,[[l,Y(y)],[r,Y(y)]],y===0?'#617596':'#293853');
    textAt(c,String(y),l-6,Y(y),pale,'right',11);
  }
  textAt(c,'x',w-5,b,pale,'right',11);textAt(c,'p',l-8,10,pale,'right',12);
  return {...f,l,r,b,X,Y,extent};
}
function coord32(px,w,extent){
  const l=w<500?31:42;
  return Math.round(((px-l)/(w-16-l)*2-1)*extent*20)/20;
}
function curve32(g,p,color,dashed=false,shade=null){
  const {c,X,Y,b,extent}=g;
  const points=(a,d,n)=>Array.from({length:n+1},(_,j)=>{
    const x=a+(d-a)*j/n;return [X(x),Y(p(x))];
  });
  const path=points(-extent,extent,560);
  if(shade){
    const [a,d]=shade;
    c.beginPath();c.moveTo(X(a),b);
    for(const [x,y] of points(a,d,360))c.lineTo(x,y);
    c.lineTo(X(d),b);c.closePath();c.fillStyle=color+'29';c.fill();
  }
  line(c,path,color,dashed?1.8:2.6,dashed?[5,5]:[]);
}
function lane32(g,initial,map,vel,grid,arrowScale=.21){
  const {c,l,r,b,h,X,extent,w}=g,mid=b+51;
  c.save();c.beginPath();c.rect(l,b+24,r-l,h-b-24);c.clip();
  c.fillStyle='#0a1121';c.fillRect(l,mid-22,r-l,44);
  if(grid){
    // For the supported c,k, every visible tick starts in [-24,24].
    for(let i=-48;i<=48;i++){
      const x=X(map(i/2));
      line(c,[[x,mid-22],[x,mid+22]],i%2?'#60759975':'#7e97b6b0',i%2?1:1.4);
    }
  }
  initial.forEach((q,i)=>{
    const x=X(map(q)),y=mid+(((i*0.61803398875)%1)-.5)*34;
    if(x>=l&&x<=r)dot(c,[x,y],w<500?1.55:2.05,'#98ddf1b0');
  });
  const count=w<500?9:17;
  for(let i=0;i<count;i++){
    const x=extent*((2*i+1)/count-1),v=vel(x),tail=[X(x),h-18];
    dot(c,tail,1.65,blue);arrow(c,tail,[X(x+v*arrowScale),h-18],blue,1.8);
  }
  c.restore();
  textAt(c,'u',l-9,h-18,blue,'right',12);
}
function guide32(g,x,p,col,tag,align){
  const {X,Y,c,b}=g,px=X(x);
  line(c,[[px,18],[px,b+73]],col,1.6,[5,3]);
  dot(c,[px,Y(p(x))],5,col,ink);
  dot(c,[px,18],5,col,ink);
  textAt(c,tag,px+(align==='left'?7:-7),13,col,align,13);
}
function select32(id,n){
  all('#'+id+' button').forEach((button,i)=>button.setAttribute('aria-pressed',String(i===n)));
}
const readNum=id=>+$(id).value;
const amount32=x=>x!==0&&Math.abs(x)<.0001?x.toExponential(1):fmt(x,4);
let regMode=0,orientation=1;
function drawRegion(index){
  const a=readNum('edge-a'),b=readNum('edge-b'),preset=regions[regMode];
  const speed=preset.speed*orientation,r=preset.r;
  const {mu,ja,jb,mass,rate}=balance(index/steps,{center:preset.center*orientation,r,speed},a,b);
  const p=x=>profile(x-mu,r);
  write('edge-a-val',fmt(a,2));write('edge-b-val',fmt(b,2));
  write('region-speed','u = '+sign(speed,1)+'   ·   '+(speed>0?'向右流动':'向左流动'));
  write('region-m',amount32(mass));write('flux-a',amount32(ja));write('flux-b',amount32(jb));
  const steady=Math.abs(rate)<1e-14;
  write('region-rate',steady?'0.0000':(rate>0?'+':'')+amount32(rate));
  write('region-note',(speed>0?'左端流入，右端流出。':'右端流入，左端流出。向左的通量取负值。')+
    (steady?'两端通量相等，此刻区间内质量不变。':rate>0?'流入更多，阴影面积正在增加。':'流出更多，阴影面积正在减少。'));
  const g=chart32($('region-plot'),5.6,.45);
  if(!g)return;
  curve32(g,p,mint,false,[a,b]);
  lane32(g,ranksByWidth.get(r),x=>x+mu,()=>speed,false);
  const {c,X}=g;
  c.fillStyle='#78f0cd16';c.fillRect(X(a),g.b+29,X(b)-X(a),44);
  guide32(g,a,p,blue,'a','right');guide32(g,b,p,orange,'b','left');
}
const regionClock=timeline('region','质量守恒时间',drawRegion);
function boundary32(left,x){
  if(left)$('edge-a').value=Math.min(x,readNum('edge-b')-.25);
  else $('edge-b').value=Math.max(x,readNum('edge-a')+.25);
  select32('region-modes',readNum('edge-a')===-1&&readNum('edge-b')===1?regMode:-1);
  regionClock.refresh();
}
all('#region-modes button').forEach((btn,i)=>btn.onclick=()=>{
  regMode=i;orientation=1;
  $('edge-a').value=-1;$('edge-b').value=1;
  select32('region-modes',i);regionClock.set(steps,.4);
});
$('mirror32').onclick=()=>{
  const a=readNum('edge-a');orientation*=-1;
  $('edge-a').value=-readNum('edge-b');$('edge-b').value=-a;
  regionClock.refresh();
};
for(const id of ['edge-a','edge-b'])$(id).oninput=()=>boundary32(id==='edge-a',readNum(id));
const regionCanvas=$('region-plot');
let draggingLeft;
regionCanvas.onpointerdown=e=>{
  const x=coord32(pixel(e)[0],regionCanvas.getBoundingClientRect().width,5.6);
  draggingLeft=x<(readNum('edge-a')+readNum('edge-b'))/2;
  regionCanvas.setPointerCapture(e.pointerId);boundary32(draggingLeft,x);
};
regionCanvas.onpointermove=e=>{
  if(regionCanvas.hasPointerCapture(e.pointerId))
    boundary32(draggingLeft,coord32(pixel(e)[0],regionCanvas.getBoundingClientRect().width,5.6));
};
select32('region-modes',0);regionClock.set(steps,.4);

// Present and history share the same c, k, x* and starting label.
// Recompute the paths only on parameter changes, never as a function of FPS.
let histories32,key32;
function history32(index,c0,k,x,x0){
  const f=frame($('history32'));
  if(!f)return;
  const {w,h,c}=f,X=i=>22+(w-35)*i/steps,Y=y=>h-20-y*(h-32);
  const key=[c0,k,x,x0].join(',');
  if(key!==key32){
    histories32=Array.from({length:steps+1},(_,i)=>observe(i/steps,c0,k,x,x0));key32=key;
  }
  for(const p of [0,.5,1]){
    line(c,[[22,Y(p)],[w-13,Y(p)]],'#394863');
    textAt(c,String(p),17,Y(p),pale,'right',11);
    textAt(c,String(p),X(p*steps),h-7,pale,'center',11);
  }
  textAt(c,'t',w-1,h-7,pale,'right',11);
  line(c,[[X(index),6],[X(index),h-20]],'#c8d2e3',1,[3,3]);
  for(const [name,col] of [['fixed',blue],['traced',gold]]){
    const path=histories32.map((s,i)=>[X(i),Y(s[name])]);
    line(c,path.slice(index),col+'99',1.6,[4,4]);
    line(c,path.slice(0,index+1),col,name==='fixed'?3:2);
    dot(c,path[index],name==='fixed'?5.5:3.5,col,ink,1);
  }
}
const presets32=[[1.5,0],[0,-.8],[0,.8],[1.4,-.65]];
const sliders32=['drift','dilation','fixed','tracer'];
function drawAffine(index){
  const [d,k,x,x0]=sliders32.map(readNum);
  const s=observe(index/steps,d,k,x,x0);
  for(const id of sliders32)write(id+'-val',fmt(readNum(id),2));
  write('affine-law','μ = '+fmt(s.mu,2)+'   ·   σ = '+fmt(s.scale,2));
  write('probe32','● 固定 x* = '+fmt(x,2));write('particle32','● 随行 Xₜ = '+fmt(s.at,2));
  write('mesh32','格距 '+fmt(.5*s.scale));
  write('fixed-p',amount32(s.fixed));write('tracer-p',amount32(s.traced));
  const max=Math.max(.001,Math.abs(s.transport),Math.abs(s.deform),Math.abs(s.total));
  for(const [id,v] of [['term-t',s.transport],['term-k',s.deform],['term-s',s.total]]){
    write(id,(v>0?'+':'')+amount32(v));
    const bar=$(id).previousElementSibling.firstElementChild;
    bar.style.left=(50+48*Math.min(0,v)/max)+'%';bar.style.width=(48*Math.abs(v)/max)+'%';
  }
  const note=k===0?(d===0?'速度为零，两处读数都不变。':'平移时格距不变。蓝线看见密度曲线经过，金点的密度始终等于出发时的值。'):
    (k>0?'格距变大，金点密度下降。':'格距变小，金点密度上升。')+
      (s.transport*s.deform<0?'固定位置的输运与形变贡献在相互抵消。':
       s.transport===0?'固定位置的输运项为零。':'固定位置的输运和形变作用同向。');
  write('affine-insight',note+' 历史图中实线记到当前时刻，虚线给出后续变化。');
  history32(index,d,k,x,x0);
  const g=chart32($('affine-plot'),7,1.04);
  if(!g)return;
  const {c,X,Y,b}=g;
  curve32(g,s.density,mint,false,[-7,7]);curve32(g,z=>profile(z),pale,true);
  const maxSpeed=Math.abs(d)+g.extent*Math.abs(k);
  lane32(g,ranksByWidth.get(0),s.map,z=>d+k*z,true,maxSpeed>0?Math.min(.42,.60/maxSpeed):0);
  guide32(g,x,s.density,blue,'x*','left');
  const px=X(s.at),py=Y(s.traced);
  line(c,[[px,py],[px,b+51]],gold,1.6,[2,4]);
  dot(c,[px,b+51],5.5,gold,ink);
  dot(c,[px,py],Math.abs(px-X(x))<7?3.3:5,gold,ink,1);
}
const affineClock=timeline('affine','仿射流时间',drawAffine);
function refreshAffine(){
  select32('affine-modes',presets32.findIndex(([d,k])=>d===readNum('drift')&&k===readNum('dilation')));
  affineClock.refresh();
}
all('#affine-modes button').forEach((btn,i)=>btn.onclick=()=>{
  $('drift').value=presets32[i][0];$('dilation').value=presets32[i][1];
  select32('affine-modes',i);
  affineClock.set(steps,.6);
});
for(const id of sliders32)$(id).oninput=refreshAffine;
dragOn($('affine-plot'),(px,py,w)=>{$('fixed').value=coord32(px,w,7);refreshAffine()});
select32('affine-modes',3);affineClock.set(steps,.6);


// §3.3 · Both regression experiments use the same two-point conditional law.
const values33=()=>[readNum('a33'),readNum('b33'),readNum('p33')/100];
const square33=z=>'(v '+(z<0?'+':'−')+' '+fmt(Math.abs(z),1)+')²';
function axes33(id,min,max,low,high,xt,yt,title,xlabel){
  const f=frame($(id));if(!f)return;
  const {c,w,h}=f,l=37,r=w-19,top=27,b=h-34;
  const X=x=>l+(r-l)*(x-min)/(max-min),Y=y=>b-(b-top)*(y-low)/(high-low);
  for(const x of xt){
    line(c,[[X(x),top],[X(x),b]],'#24344f');
    textAt(c,String(x),X(x),b+16,pale,'center',12);
  }
  for(const y of yt){
    line(c,[[l,Y(y)],[r,Y(y)]],y===0?'#667c99':'#2a3c59');
    textAt(c,String(y),l-7,Y(y),pale,'right',12);
  }
  textAt(c,title,l,13,pale);textAt(c,xlabel,r,13,pale,'right');
  return {c,X,Y,l,r,top,b,w};
}
function drawMSE(){
  const [a,b,p]=values33(),v=readNum('v33'),s=risks(a,b,p,v);
  const {m,K,fm,cfm,g}=s;
  write('a33-val',fmt(a,1));write('b33-val',fmt(b,1));write('p33-val',percent0(p)+' / '+percent0(1-p));
  write('v33-val',fmt(v));write('formula-a','A · '+square33(a));write('formula-b','B · '+square33(b));
  for(const [id,value] of Object.entries({mu33:m,var33:K,cfm33:cfm,fm33:fm,grad33:g}))write(id,fmt(value,4));
  write('gap33',fmt(K,4));write('bestval33',fmt(m));
  write('coincide33',K<1e-10?'两条总体曲线重合':'');
  const interval=Math.ceil(((5+Math.abs(m))**2+K)/5),hi=interval*5;
  const plot=axes33('loss33',-5,5,-hi*.06,hi*1.04,[-5,-4,-3,-2,-1,0,1,2,3,4,5],Array.from({length:6},(_,i)=>i*interval),'平方损失','预测 v');
  if(!plot)return;
  const {c,X,Y,l,r,top,b:bottom,w}=plot;
  c.save();c.beginPath();c.rect(l,top,r-l,bottom-top);c.clip();
  const curve=(u,k,col,width,dash=[])=>line(c,Array.from({length:361},(_,j)=>{
    const x=-5+10*j/360;return [X(x),Y((x-u)**2+k)];
  }),col,width,dash);
  curve(a,0,blue+'b7',1.65,[6,4]);curve(b,0,orange+'bf',1.65,[6,4]);
  line(c,[[X(m),top],[X(m),Y(0)]],mint+'ac',1.4,[3,5]);
  curve(m,K,gold,3.2);curve(m,0,mint,2.6,K===0?[7,7]:[]);
  line(c,[[X(v),top],[X(v),bottom]],white+'b0',1.4);
  if($('tangents').checked){
    for(const [loss,col] of [[cfm,gold],[fm,mint]]){
      line(c,[[X(v-2.5),Y(loss-2.5*g)],[X(v+2.5),Y(loss+2.5*g)]],col,1.8,[9,3]);
    }
  }
  c.restore();
  const midX=clamp(X(m),l+22,r-22);
  textAt(c,'m = '+fmt(m,2),midX,top+9,mint,'center',12);
  for(const [y,col] of [[0,mint],[K,gold]])dot(c,[X(m),Y(y)],4,ink,col);
  for(const [y,col] of [[fm,mint],[cfm,gold]])dot(c,[X(v),Y(y)],5,col,ink);
  if(Y(fm)-Y(cfm)>16){
    const d=X(v)>r-70?-1:1,q=X(v)+d*12;
    line(c,[[q-4*d,Y(cfm)],[q,Y(cfm)],[q,Y(fm)],[q-4*d,Y(fm)]],white,1.3);
    textAt(c,'K',q+6*d,Y(fm+K/2),white,d===1?'left':'right',13);
  }
}
const percent0=p=>Math.round(100*p)+'%';
dragOn($('loss33'),(x,y,w)=>{$('v33').value=(x-37)/(w-56)*10-5;drawMSE()});
$('best33').onclick=()=>{$('v33').value=risks(...values33(),0).m;drawMSE()};
$('v33').oninput=$('tangents').onchange=drawMSE;
let sim33;
const sgdLabels=['单样本','小批量','均值 GD'],sgdColors=[orange,blue,mint];
function drawSGD(k){
  const {path,m,K}=sim33,s=path[k],B=readNum('batch33');
  const [a,b,p]=values33();
  write('sgd-info','A = '+fmt(a,1)+' ('+percent0(p)+')　B = '+fmt(b,1)+' ('+percent0(1-p)+')　均值 '+fmt(m));
  write('sgd-stage','第 '+k+' / 80 步');
  $('sgd-next').disabled=k===80;$('sgd-back').disabled=!k;
  $('steps33').innerHTML=sgdLabels.map((name,i)=>'<tr><td style="color:'+sgdColors[i]+'">'+name+
    '</td><td>'+(k?fmt(s.labels[i]):'—')+'</td><td>'+(k?sign(s.g[i]):'—')+'</td><td>'+fmt(s.v[i])+'</td></tr>').join('');
  const info=k===0?'三种方法从同一点出发。按「下一步」抽取第一批标签。':
    '在单样本更新前的位置，期望梯度为 '+sign(s.expected)+'，抽样梯度为 '+sign(s.g[0])+
      (Math.abs(s.expected)<1e-10?'，期望更新已近零。':s.expected*s.g[0]<0?'，这一步走向了相反方向。':'。');
  write('sgd-comment',info+' 单样本与批均值的理论梯度方差分别为 '+fmt(4*K)+' 和 '+fmt(4*K/B)+'。');
  const plot=axes33('traces33',0,80,-5.25,5.25,[0,10,20,30,40,50,60,70,80],[-4,-2,0,2,4],'预测 v','迭代步数');
  if(!plot)return;
  const {c,X,Y,l,r,top,b:bottom}=plot;
  line(c,[[l,Y(m)],[r,Y(m)]],mint+'aa',1.5,[5,5]);
  line(c,[[X(k),top],[X(k),bottom]],white+'72',1);
  for(let i=0;i<3;i++){
    const xy=path.slice(0,k+1).map((entry,j)=>[X(j),Y(entry.v[i])]);
    line(c,xy,sgdColors[i],i===0?1.65:2.5,i===1&&B===1?[3,4]:[]);
    dot(c,xy.at(-1),6-i*1.25,sgdColors[i],ink,1);
  }
}
const sgdClock=timeline('sgd','梯度下降步数',drawSGD,(k,n)=>'k = '+k);
function buildSGD(k=0){
  const args=['start33','lr33','batch33'].map(readNum);
  args.forEach((v,i)=>write(['start33-val','lr33-val','batch33-val'][i],fmt(v,[1,2,0][i])));
  sim33=descent(...values33(),...args,integer('sgd-seed'));
  sgdClock.set(80,k/80);
}
function resetLaw(){
  $('a33').value=3;$('b33').value=-2;$('p33').value=80;$('v33').value=.6;$('tangents').checked=true;
  drawMSE();
}
$('reset-labels').onclick=()=>{resetLaw();buildSGD()};
$('sgd-default').onclick=()=>{
  resetLaw();$('start33').value=1;$('lr33').value=.14;$('batch33').value=16;$('sgd-seed').value=1234;buildSGD();
};
for(const id of ['a33','b33','p33'])$(id).oninput=()=>{drawMSE();buildSGD(sgdClock.index)};
for(const id of ['start33','lr33','batch33'])$(id).oninput=()=>buildSGD(sgdClock.index);
seedInput('sgd',()=>buildSGD(sgdClock.index));
$('sgd-back').onclick=()=>sgdClock.seek(sgdClock.index-1);
$('sgd-next').onclick=()=>sgdClock.seek(sgdClock.index+1);
buildSGD(36);

// Figure 7. Only the top row sees the paired targets. Send just noise to the solver.
const data7=figureSamples(7357,2048),initial7=positions(data7,0),frames7=[];
let job7=0,worker7,result7,heat7=true;
const time7=(k,n)=>'t = '+fmt(k/n,3);
const clock7=timeline('net','生成路径时间',draw7,time7);
function density7(canvas,points){
  const f=frame(canvas);if(!f)return;
  const {c,w,h}=f;
  c.fillStyle=heat7?palette[0]:ink;c.fillRect(0,0,w,h);
  const size=40,counts=new Uint16Array(size*size),radius=Math.max(1,w*.007);
  c.fillStyle='#78f0cda6';
  for(let j=0;j<points.length;j+=2){
    const x=.5+points[j]/8,y=.5-points[j+1]/8;
    if(x<0||x>=1||y<0||y>=1)continue;
    if(heat7)counts[Math.floor(y*size)*size+Math.floor(x*size)]++;
    else c.fillRect(x*w-radius/2,y*h-radius/2,radius,radius);
  }
  if(heat7)counts.forEach((v,i)=>{
    if(!v)return;
    c.fillStyle=palette[Math.round(256*Math.sqrt(Math.min(1,v/12)))];
    c.fillRect(i%size*w/size,Math.floor(i/size)*h/size,w/size+.4,h/size+.4);
  });
}
function draw7(k){
  if(!result7)return;
  const n=result7.frames.length-1;
  density7($('real7'),positions(data7,k/n));density7($('learn7'),result7.frames[k]);
  all('.stamp7').forEach(span=>span.textContent=time7(k,n));
  for(const f of frames7)f.btn.setAttribute('aria-pressed',String(k===n*f.t));
}
function stills7(){
  if(!result7)return;
  const n=result7.frames.length-1;
  for(const f of frames7)density7(f.canvas,f.real?positions(data7,f.t):result7.frames[n*f.t]);
}
for(const id of ['real7','learn7'])for(const t of times){
  const btn=document.createElement('button'),canvas=document.createElement('canvas'),real=id==='real7';
  btn.setAttribute('aria-label',(real?'真实路径':'学习路径')+'截面 t = '+t);
  btn.append(canvas,'t='+fmt(t,2));$(id+'-film').append(btn);
  btn.onclick=()=>clock7.seek(t*readNum('count7'));frames7.push({btn,canvas,t,real});
}
function mode7(on){
  heat7=on;select32('mode7',on?0:1);stills7();clock7.refresh();
}
all('#mode7 button').forEach((b,i)=>b.onclick=()=>mode7(i===0));
function run7(t=clock7.fraction){
  const job=++job7,cp=checkpoints[readNum('checkpoint7')],n=readNum('count7'),method=$('method7').value;
  const request={params:cp.params,step:cp.step,initial:initial7,n,method};
  clock7.stop();worker7?.terminate();
  $('panels7').setAttribute('aria-busy','true');$('panels7').inert=true;$('net-clock').inert=true;
  write('status7','正在用选定的权重求解 ODE…');
  function ready(res){
    if(job!==job7)return;
    result7=res;worker7?.terminate();worker7=null;
    $('panels7').setAttribute('aria-busy','false');$('panels7').inert=false;$('net-clock').inert=false;
    write('status7',(cp.step?cp.step.toLocaleString('en-US')+' 次训练更新':'初始化权重')+' · '+
      (method==='heun'?'Heun':'Euler')+' '+n+' 步 · 每条轨迹计算 '+n*(method==='heun'?2:1)+' 次速度');
    write('risk7',fmt(cp.loss,4));write('hit7',fmt(res.fraction*100,2)+'%');
    write('tv7',fmt(res.tv,4));write('delta7',fmt(res.delta,5));
    clock7.set(n,t);stills7();
  }
  function fallback(){
    if(job===job7)setTimeout(()=>{if(job===job7)ready(evaluateNet(request))},0);
  }
  if(location.protocol==='file:'||document.getElementById('offline-note')||!window.Worker){fallback();return}
  try{
    worker7=new Worker('./figure7-worker.js',{type:'module'});
    worker7.onmessage=e=>ready(e.data);
    worker7.onerror=e=>{e.preventDefault();fallback()};
    worker7.postMessage(request);
  }catch{fallback()}
}
for(const id of ['checkpoint7','count7','method7'])$(id).onchange=()=>run7();
$('default7').onclick=()=>{
  $('checkpoint7').value=4;$('count7').value=24;$('method7').value='heun';mode7(true);run7(.75);
};
run7(.75);

function redraw(){
  cover();stills();pathClock.refresh();localClock.refresh();pairClock.refresh();
  regionClock.refresh();affineClock.refresh();drawMSE();sgdClock.refresh();stills7();clock7.refresh();markSection();
}
const observer=new ResizeObserver(redraw);
all('canvas').forEach(canvas=>observer.observe(canvas));
window.addEventListener('resize',redraw);
window.addEventListener('load',redraw);
redraw();
function journal(save=false){
  try{
    const key='de-playground-journal-v1',entries=JSON.parse(localStorage.getItem(key)||'{}')||{};
    if(save){
      entries.matching={...entries.matching,note:$('note').value,explored:$('explored').checked};
      localStorage.setItem(key,JSON.stringify(entries));
    }else{
      $('note').value=entries.matching?.note||'';$('explored').checked=!!entries.matching?.explored;
    }
    write('storage','与实验室的学习手记同步，保存在此浏览器。');
  }catch{write('storage','浏览器存储不可用，记录仅保留在当前页面。')}
}
journal();$('note').oninput=$('explored').onchange=()=>journal(true);
