import {bridge,noiseScale,sectionStats,histogram,startPoint,drifts,oneStep,severalSteps} from './diffusion-math.js';

const $=id=>document.getElementById(id),all=s=>[...document.querySelectorAll(s)];
const clamp=(x,lo,hi)=>Math.max(lo,Math.min(hi,x));
const fmt=(x,d=3)=>Math.abs(x)<.5*10**(-d)?(0).toFixed(d):x.toFixed(d);
const number=x=>x!==0&&Math.abs(x)<.001?x.toExponential(2):fmt(x,Math.abs(x)>=10?2:4);
const vec=p=>'('+p.map(v=>fmt(v)).join(', ')+')';
const mint='#78f0cd',gold='#ffc775',blue='#8dbbff',coral='#ff948a',ink='#0b1324',pale='#c5d4eb';
const write=(id,value)=>{$(id).textContent=value};
const math=(id,tex)=>katex.render(tex,$(id),{throwOnError:true});
renderMathInElement(document.querySelector('main'),{
  delimiters:[{left:'\\[',right:'\\]',display:true},{left:'\\(',right:'\\)',display:false}],
  throwOnError:true,errorCallback:(message,error)=>{throw error}
});
const headings=all('main>section'),links=all('.toc a');
function markSection(){
  const current=innerHeight+scrollY>=document.documentElement.scrollHeight-2?headings.at(-1):
    headings.filter(s=>s.getBoundingClientRect().top<135).at(-1)||headings[0];
  links.forEach(a=>{
    if(a.hash==='#'+current.id)a.setAttribute('aria-current','location');
    else a.removeAttribute('aria-current');
  });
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
function timeline(id,name,draw,isStage=false){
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
    time.value=isStage?'第 '+(k+1)+' / 7 步':'t = '+fmt(k/max,4);
    draw(k);
  }
  function seek(i){stop();show(i)}
  function tick(now){
    progress+=dir*clamp(now-last,0,150)*Number(speed.value)/(isStage?1050:8500/max);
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
const coverPaths=Array.from({length:41},(_,i)=>bridge(168,i,128));
function cover(){
  const f=frame($('cover'));if(!f)return;
  const {c,w,h}=f;
  const xy=(x,j)=>[w*(.095+.84*j/128),h*(.5-.172*x)];
  coverPaths.forEach((path,i)=>{
    line(c,Array.from(path,xy),i%3?'#68dec966':'#9dbdff80',.93);
  });
  const m=81,p=xy(0,m)[0];
  line(c,[[p,h*.07],[p,h*.93]],'#ffcb80aa',1.2,[4,5]);
  for(const a of coverPaths)dot(c,xy(a[m],m),2,'#ffca78aa');
  const selected=coverPaths[12];line(c,Array.from(selected,xy),gold,1.9);
  dot(c,xy(0,0),5,mint,ink,2);dot(c,xy(selected[m],m),5,gold,ink,2);
}

function graphAxes(f,x0,x1,y0,y1,xTitle,yTitle){
  const {w,h,c}=f,L=w<360?46:52,R=w-16,T=32,B=h-37;
  const x=v=>L+(v-x0)/(x1-x0)*(R-L),y=v=>B-(v-y0)/(y1-y0)*(B-T);
  const tick=(v,span)=>String(Number(v.toFixed(span>=10?1:span>=1?2:span>=.05?3:4)));
  for(let j=0;j<=4;j++){
    const a=x0+(x1-x0)*j/4,b=y0+(y1-y0)*j/4,X=x(a),Y=y(b);
    line(c,[[L,Y],[R,Y]],b===0?'#445979':'#24344e');
    line(c,[[X,T],[X,B]],'#1f2e45');
    textAt(c,tick(b,y1-y0),L-7,Y,pale,'right');
    textAt(c,tick(a,x1-x0),X,B+16,pale,j===4?'right':j===0?'left':'center');
  }
  textAt(c,yTitle,L,14);textAt(c,xTitle,R,14,pale,'right');
  return {x,y,L,R,T,B};
}
function clipRect(c,a){
  c.save();c.beginPath();c.rect(a.L,a.T,a.R-a.L,a.B-a.T);c.clip();
}
const bmCanvas=$('bm-lines'),histCanvas=$('bm-hist');
let bmSeed=+$('bm-seed').value,paths=[],n=128,alpha=.5,scale=1,chosen=0,shown=[],view,drag=null;
let extent=3.6;
const bmClock=timeline('bm','布朗运动时间',drawBrownian);
function drawPaths(k){
  const f=frame(bmCanvas);if(!f)return;
  const {c}=f;
  const zoom=$('bm-zoom').checked,width=zoom?Math.max(4,n/8):n;
  const from=zoom?(drag?drag.from:clamp(k-width/2,0,n-width)):0,to=from+width;
  const main=paths[chosen];
  let lo=0,hi=0;
  if(zoom){
    lo=Infinity;hi=-Infinity;
    for(let j=from;j<=to;j++){const v=scale*main[j];lo=Math.min(lo,v);hi=Math.max(hi,v)}
    const margin=Math.max((hi-lo)*.3,scale*.04);
    lo-=margin;hi+=margin;
  }else{
    hi=3.2;
    for(const i of shown)for(const v of paths[i])hi=Math.max(hi,Math.abs(v)*1.03);
    hi*=Math.max(1,scale);lo=-hi;
  }
  const a=graphAxes(f,from/n,to/n,lo,hi,'时间 t',alpha===.5?'位置 Wₜ':'位置 Bₜ');
  const X=i=>a.x(i/n),Y=(path,i)=>a.y(path[i]*scale);
  view={...a,from,to,X,Y};
  clipRect(c,a);
  for(const i of shown){
    if(i===chosen)continue;
    c.beginPath();
    for(let j=from;j<=to;j++){
      const x=X(j),y=Y(paths[i],j);
      if(j===from)c.moveTo(x,y);else c.lineTo(x,y);
    }
    c.lineWidth=1;c.strokeStyle=i%2?'#80aaff55':'#6ce7d051';c.stroke();
  }
  const x=X(k);
  c.fillStyle='#09152566';c.fillRect(x,a.T,a.R-x,a.B-a.T);
  if(!zoom&&alpha!==.5)line(c,Array.from(main,(v,i)=>[X(i),a.y(v)]),'#e9eef8b5',1.4,[4,4]);
  const high=Array.from({length:width+1},(_,i)=>[X(from+i),Y(main,from+i)]);
  line(c,high,ink,3.4);line(c,high,gold,1.85);
  line(c,[[x,a.T],[x,a.B]],'#f3f8ff',1.45);
  for(const i of shown)dot(c,[x,Y(paths[i],k)],2.25,'#93f6dfcc');
  c.restore();
  dot(c,[x,Y(main,k)],5.4,gold,ink,2);
  line(c,[[x-4,a.T-1],[x,a.T+5],[x+4,a.T-1]],'#eff5ff',2);
}
function drawDensity(stats,variance){
  const f=frame(histCanvas);if(!f)return;
  // Keep a fixed position axis while scrubbing. Otherwise normalizing by
  // the current standard deviation would hide the spread over time.
  const {c}=f,limit=extent*scale;
  if(variance===0){
    const a=graphAxes(f,-limit,limit,0,1,'位置','概率质量');
    line(c,[[a.x(0),a.B],[a.x(0),a.T]],mint,3);
    dot(c,[a.x(0),a.T],5,gold,ink);
    textAt(c,'全部在 0',a.x(0)+10,a.T+21,gold);
    return;
  }
  const sd=Math.sqrt(variance),support=Math.min(limit,Math.max(3.9*sd,1.02*stats.max));
  const halfBins=Math.min(24,Math.ceil(Math.sqrt(paths.length)*.55),Math.max(1,Math.floor((f.w-70)*support/limit/5)));
  const {density,step}=histogram(stats.values,support,halfBins*2+1);
  const pdf=v=>Math.exp(-v*v/(2*variance))/(Math.sqrt(2*Math.PI)*sd);
  const a=graphAxes(f,-limit,limit,0,1.12*Math.max(...density,pdf(0)),'位置','概率密度');
  density.forEach((height,i)=>{
    const x=a.x(i*step-support),y=a.y(height);
    c.fillStyle='#51cdb9a8';c.fillRect(x+.5,y,Math.max(1,a.x(step)-a.x(0)-1),a.B-y);
  });
  line(c,Array.from({length:601},(_,i)=>{
    const x=limit*(i/300-1);return [a.x(x),a.y(pdf(x))];
  }),gold,2.4);
  dot(c,[a.x(stats.values[chosen]),a.B],4,gold,ink);
}
function drawBrownian(k){
  const t=k/n,variance=t*scale*scale,stats=sectionStats(paths,k,scale);
  drawPaths(k);drawDensity(stats,variance);
  write('bm-time','t = '+fmt(t,4));
  write('bm-probe','#'+(chosen+1)+'　位置 '+number(stats.values[chosen]));
  write('bm-var',number(variance));write('bm-observed',number(stats.variance));write('bm-final',number(scale*scale));
  write('bm-theory',k===0?'点质量 δ₀':'理论高斯密度');
  write('bm-empirical',k===0?'经验概率质量':'经验密度');
  $('bm-reference').hidden=alpha===.5||$('bm-zoom').checked;
  write('bm-caption',k===0?'t = 0 时所有样本都在原点，概率集中在一个点上，没有通常意义的高斯密度。':
    (alpha===.5?'标准布朗运动满足 Wₜ ∼ N(0, t)。':'当前是缩放对照过程，方差为 t · h^(2α−1)，不再是标准布朗运动。')+
    ' 右图底边的金点对应左图高亮轨迹。');
}
function choosePath(i){
  chosen=clamp(i,0,paths.length-1);$('bm-index').value=chosen+1;
  shown=Array.from({length:Math.min(40,paths.length)},(_,j)=>j);
  if(chosen>=shown.length)shown[shown.length-1]=chosen;
  write('bm-title','路径 · 显示 '+shown.length+' 条');
}
function configureBrownian(){
  n=+$('bm-steps').value;
  const count=+$('bm-count').value;
  paths=Array.from({length:count},(_,i)=>bridge(bmSeed,i,n));
  extent=3.6;
  for(const path of paths)for(let i=0;i<=n;i++)extent=Math.max(extent,1.02*Math.abs(path[i]));
  $('bm-index').max=count;choosePath(chosen);
  write('bm-total',count+' 个样本');
  scale=noiseScale(n,alpha);bmClock.set(n);
}
function changeAlpha(){
  alpha=+$('alpha').value;scale=noiseScale(n,alpha);
  write('alpha-value',alpha.toFixed(2));
  write('bm-law',alpha===.5?'标准布朗运动':'缩放对照 · α = '+alpha.toFixed(2));
  bmClock.refresh();
}
$('bm-count').onchange=$('bm-steps').onchange=configureBrownian;
$('alpha').oninput=changeAlpha;
$('bm-index').onchange=()=>{choosePath(integer('bm-index')-1);bmClock.refresh()};
$('bm-zoom').onchange=()=>bmClock.refresh();
seedInput('bm',s=>{bmSeed=s;configureBrownian()});
function nearestTime(x,a){
  return Math.round(a.from+clamp((x-a.L)/(a.R-a.L),0,1)*(a.to-a.from));
}
bmCanvas.onpointerdown=e=>{
  if(!view||drag)return;
  const [x,y]=pixel(e),k=nearestTime(x,view);
  bmClock.stop();
  if(Math.abs(x-view.X(bmClock.index))>10){
    let near=10,index=-1;
    for(const i of shown){
      const diff=Math.abs(view.Y(paths[i],k)-y);
      if(diff<near){near=diff;index=i}
    }
    if(index>=0)choosePath(index);
  }
  drag={...view,id:e.pointerId};bmCanvas.setPointerCapture(e.pointerId);bmClock.seek(k);
};
bmCanvas.onpointermove=e=>{if(drag?.id===e.pointerId)bmClock.seek(nearestTime(pixel(e)[0],drag))};
bmCanvas.onlostpointercapture=()=>{drag=null;bmClock.refresh()};
bmCanvas.onkeydown=e=>{
  if(!['ArrowRight','ArrowLeft','ArrowUp','ArrowDown'].includes(e.key))return;
  e.preventDefault();
  if(['ArrowRight','ArrowLeft'].includes(e.key))bmClock.seek(bmClock.index+(e.key==='ArrowRight'?1:-1));
  else{choosePath(chosen+(e.key==='ArrowUp'?-1:1));bmClock.refresh()}
};
configureBrownian();changeAlpha();bmClock.seek(n/2);

// Both experiments use ordinary Cartesian coordinates; the two spatial axes
// always have identical scale, so a circle is a true isotropic level set.
function plane(canvas,center,radius){
  const f=frame(canvas);if(!f)return;
  const {c,w,h}=f,l=42,r=w-14,t=15,b=h-32;
  const unit=Math.min(r-l,b-t)/(2*radius);
  const xy=([x,y])=>[(r+l)/2+(x-center[0])*unit,(b+t)/2-(y-center[1])*unit];
  const gap=55/unit,base=10**Math.floor(Math.log10(gap));
  const tick=[1,2,2.5,5,10].find(x=>x*base>=gap)*base;
  const u=(r-l)/(2*unit),v=(b-t)/(2*unit);
  const tickLabel=x=>String(Number(x.toFixed(4)));
  for(let i=Math.ceil((center[0]-u)/tick);i<=(center[0]+u)/tick;i++){
    const x=xy([i*tick,0])[0];
    line(c,[[x,t],[x,b]],i===0?'#45617b':'#24354d');
    textAt(c,tickLabel(i*tick),x,b+17,pale,'center');
  }
  for(let i=Math.ceil((center[1]-v)/tick);i<=(center[1]+v)/tick;i++){
    const y=xy([0,i*tick])[1];
    line(c,[[l,y],[r,y]],i===0?'#45617b':'#24354d');
    textAt(c,tickLabel(i*tick),l-7,y,pale,'right');
  }
  return {...f,unit,xy};
}
function badge(c,p,txt,color,dx,dy){
  c.font='600 13px system-ui,sans-serif';
  const width=c.measureText(txt).width;
  const x=clamp(p[0]+dx,44+width/2,c.canvas.clientWidth-8-width/2);
  const y=clamp(p[1]+dy,14,c.canvas.clientHeight-26);
  c.fillStyle='#0a1325e6';c.fillRect(x-width/2-3,y-10,width+6,20);
  textAt(c,txt,x,y,color,'center',13);
}
const stages=all('#stage-list button');
const stageNotes=[
  '选定当前的位置。后面的每一次独立试验都从这个点出发。',
  '在当前位置查漂移速度。蓝箭头是速度乘以步长 h。',
  '蓝点是 Euler 的落点，也是下一步随机位置的条件均值。',
  '以蓝点为中心展开高斯密度。噪声强度翻倍，圆的半径也翻倍。',
  '从条件分布抽取落点。金点表示第一个样本，其余样本用浅色点画出。',
  '橙红箭头连接 Euler 落点和第一个样本，它是本次抽到的噪声位移。',
  '金色箭头从起点直达第一个样本。实际位移等于蓝色漂移与橙红色噪声之和。'
];
let emSeed=+$('em-seed').value,sigma=+$('sigma').value,field=drifts.rotation;
let multi=false,shared=false,singleN=4,multiN=64,cloud,walks,bounds;
const stepClock=timeline('step','一步更新演示阶段',drawOne,true);
const multiClock=timeline('multi','多步模拟时间',drawMany);
function drawOne(stage){
  const {center,sd,points,mean,variance}=cloud,first=points[0];
  stages.forEach((b,i)=>b.setAttribute('aria-pressed',String(i===stage)));
  write('step-caption',!sd&&stage>=3?'σ = 0，高斯分布退化为一个点。随机扰动为零，实际位移与漂移相等。':stageNotes[stage]);
  write('em-center',stage>=2?vec(center):'—');
  write('em-point',stage>=4?vec(first):'—');write('em-mean',stage>=4?vec(mean):'—');
  write('em-observation',stage<4?'在第 5 步查看抽样结果。':
    '共 '+points.length+' 次独立更新。单坐标理论方差 '+number(sd*sd)+'。'+(variance?'横、纵坐标样本方差分别为 '+number(variance[0])+' 和 '+number(variance[1])+'。':'至少抽取两次才能计算样本方差。'));
  const canvas=$('em-picture');
  const offset=p=>Math.max(Math.abs(p[0]-center[0]),Math.abs(p[1]-center[1]));
  const reach=points.reduce((v,p)=>Math.max(v,offset(p)),Math.max(offset(startPoint)*1.35,sd*3.15));
  const plot=plane(canvas,center,reach*1.12);
  if(!plot)return;
  const {c,xy,unit}=plot,A=xy(startPoint),B=xy(center),C=xy(first);
  if(stage>=3&&sd>0){
    const s=unit*sd;
    const density=c.createRadialGradient(...B,0,...B,4*s);
    for(let i=0;i<=64;i++)density.addColorStop(i/64,'rgba(73,213,189,'+(.62*Math.exp(-.5*(i/16)**2))+')');
    dot(c,B,4*s,density);
    for(let r=1;r<=3;r++)dot(c,B,r*s,null,'#7ef0d2aa',1.25);
  }
  if(stage>=4&&sd>0)for(const p of points)dot(c,xy(p),points.length>500?1.5:2.35,'#dcf9ffab');
  if(stage>=1)arrow(c,A,B,blue,3);
  if(stage>=5&&sd>0)arrow(c,B,C,coral,3);
  if(stage>=6&&sd>0)arrow(c,A,C,gold,2.5,[6,4]);
  dot(c,A,5.3,'#fcfcff',ink,1.8);
  if(stage>=2)dot(c,B,5.6,blue,ink,1.8);
  if(stage>=4)dot(c,C,sd>0?5.8:3.7,gold,ink,1.2);
  const far=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1])>25;
  badge(c,A,'Xₜ','#f5f8ff',A[0]<B[0]?-17:17,A[1]<B[1]?-17:17);
  if(stage>=2)badge(c,B,stage>=4&&!sd?'Euler = 样本':'Euler',blue,B[0]>A[0]?22:-22,B[1]<A[1]?-18:18);
  if(stage>=4&&sd>0&&far(B,C)&&far(A,C))badge(c,C,'样本 1',gold,C[0]<B[0]?-27:27,C[1]<B[1]?-17:17);
}
function drawMany(k){
  const {paths,euler,exact}=walks,t=k/multiN;
  const first=paths[0][k];
  let largest=0;
  for(let i=0;i<paths.length;i++)for(let j=0;j<i;j++){
    const a=paths[i][k],b=paths[j][k];
    largest=Math.max(largest,Math.hypot(a[0]-b[0],a[1]-b[1]));
  }
  write('multi-euler',vec(euler[k]));write('multi-first',vec(first));write('multi-distance',fmt(largest,5));
  write('multi-time','t = '+fmt(t,4));
  write('noise-caption',sigma===0?'σ = 0，所有样本与 Euler 重合。':
    shared?'同一份噪声，16 条样本路径重合。':'独立抽取 16 份布朗运动。');
  const plot=plane($('multi-picture'),bounds.center,bounds.radius);if(!plot)return;
  const {c,xy}=plot;
  const trace=(path,color,size,dash=[])=>line(c,path.slice(0,k+1).map(xy),color,size,dash);
  if(!shared&&sigma!==0){
    paths.slice(1).forEach(path=>{
      trace(path,'#64e6c694',1.5);dot(c,xy(path[k]),3.1,mint,ink,1);
    });
  }
  trace(euler,blue,3.5);
  line(c,Array.from({length:121},(_,i)=>xy(exact(t*i/120))),'#f6f8ff',1.9,[5,5]);
  trace(paths[0],gold,sigma===0?1.8:2.35);
  dot(c,xy(euler[k]),5.5,blue,ink);
  dot(c,xy(first),sigma===0?3.5:5,gold,ink);
  dot(c,xy(startPoint),5,ink,'white',2);
}
function compute(){
  const steps=multi?multiN:singleN;
  write('em-scale','σ√h = '+number(sigma/Math.sqrt(steps)));
  write('sigma-value',sigma.toFixed(2));
  if(!multi){
    cloud=oneStep(emSeed,steps,field,sigma,integer('repeats'));
    stepClock.set(6);
    return;
  }
  // Both coupling choices have the same frame of reference. Use the independent
  // envelope for fitting even when only one shared driver is being shown.
  const fraction=walks?multiClock.fraction:1;
  const independent=severalSteps(emSeed,steps,field,sigma,false);
  walks=shared?severalSteps(emSeed,steps,field,sigma,true):independent;
  const allPoints=[...independent.paths.flat(),...independent.euler,
    ...Array.from({length:101},(_,i)=>independent.exact(i/100))];
  const ranges=[0,1].map(i=>{
    const values=allPoints.map(p=>p[i]);return [Math.min(...values),Math.max(...values)];
  });
  bounds={center:ranges.map(([a,b])=>(a+b)/2),radius:Math.max(...ranges.map(([a,b])=>b-a))*.59};
  multiClock.set(steps,fraction);
}
function selectMode(many){
  if(multi===many)return;
  multi=many;stepClock.stop();multiClock.stop();
  $('single-mode').setAttribute('aria-pressed',String(!multi));
  $('many-mode').setAttribute('aria-pressed',String(multi));
  $('single-panel').hidden=multi;$('many-panel').hidden=!multi;
  $('em-steps').value=multi?multiN:singleN;
  compute();
}
$('single-mode').onclick=()=>selectMode(false);$('many-mode').onclick=()=>selectMode(true);
function coupling(value){
  shared=value;
  $('independent').setAttribute('aria-pressed',String(!value));
  $('shared').setAttribute('aria-pressed',String(value));
  compute();
}
$('independent').onclick=()=>coupling(false);$('shared').onclick=()=>coupling(true);
$('em-field').onchange=()=>{field=drifts[$('em-field').value];math('em-equation',field.tex);compute()};
$('em-steps').onchange=()=>{
  if(multi)multiN=+$('em-steps').value;else singleN=+$('em-steps').value;
  compute();
};
$('sigma').oninput=()=>{sigma=+$('sigma').value;compute()};
function repeat(count){
  $('repeats').value=count;compute();stepClock.seek(6);
}
$('repeats').onchange=()=>repeat(integer('repeats'));
$('repeat-one').onclick=()=>repeat(1);
$('repeat-100').onclick=()=>repeat(100);
$('repeat-1000').onclick=()=>repeat(1000);
stages.forEach((b,i)=>b.onclick=()=>stepClock.seek(i));
seedInput('em',s=>{emSeed=s;compute();if(!multi)stepClock.seek(6)});
math('em-equation',field.tex);compute();stepClock.seek(6);

function journal(save=false){
  try{
    const key='de-playground-journal-v1',entries=JSON.parse(localStorage.getItem(key)||'{}')||{};
    if(save){
      entries.diffusion={...entries.diffusion,note:$('note').value,explored:$('explored').checked};
      localStorage.setItem(key,JSON.stringify(entries));
    }else{
      $('note').value=entries.diffusion?.note||'';$('explored').checked=!!entries.diffusion?.explored;
    }
    write('storage','与实验室的学习手记同步，保存在此浏览器。');
  }catch{write('storage','浏览器存储不可用，记录仅保留在当前页面。')}
}
journal();$('note').oninput=$('explored').onchange=()=>journal(true);
function redraw(){
  cover();bmClock.refresh();(multi?multiClock:stepClock).refresh();markSection();
}
const observer=new ResizeObserver(redraw);
all('canvas').forEach(canvas=>observer.observe(canvas));
window.addEventListener('resize',redraw);redraw();
