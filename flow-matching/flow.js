import {fields,solve,trajectories,separation,distance,rotationStep,gaussianPoint,modelFlow,sampleEuler} from './flow-math.js';

const $=id=>document.getElementById(id), all=selector=>[...document.querySelectorAll(selector)];
const clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
const fmt=(v,n=3)=>Math.abs(v)<0.5*10**-n?(0).toFixed(n):v.toFixed(n);
const vec=(p,n=3)=>'('+p.map(v=>fmt(v,n)).join(', ')+')';
const mint='#78f0cd', gold='#ffc775', blue='#8dbbff', ink='#0c1526';

// Render the article once. The only changing TeX is the field definition.
renderMathInElement(document.querySelector('main'),{
  delimiters:[{left:'\\[',right:'\\]',display:true},{left:'\\(',right:'\\)',display:false}],
  throwOnError:true, errorCallback:(message,error)=>{throw error}
});
const sections=all('main>section'),links=all('.toc a');
function markSection(){
  const atEnd=window.scrollY+innerHeight>=document.documentElement.scrollHeight-2;
  const active=atEnd?sections.at(-1):sections.filter(s=>s.getBoundingClientRect().top<135).at(-1)||sections[0];
  links.forEach(a=>{
    if(a.hash==='#'+active.id)a.setAttribute('aria-current','location');
    else a.removeAttribute('aria-current');
  });
}
window.addEventListener('scroll',markSection,{passive:true});
const bookmarkPanel=document.querySelector('.bookmarks'),bookToggle=document.querySelector('.book-toggle');
function setBookmarks(open){
  bookmarkPanel.classList.toggle('is-open',open);
  bookToggle.setAttribute('aria-expanded',String(open));
}
bookToggle.onclick=()=>setBookmarks(!bookmarkPanel.classList.contains('is-open'));
document.addEventListener('click',e=>{
  if(!bookmarkPanel.contains(e.target)||e.target.closest('.bookmarks a'))setBookmarks(false);
});
document.addEventListener('keydown',e=>{
  if(e.key==='Escape'&&bookmarkPanel.classList.contains('is-open')){
    setBookmarks(false);bookToggle.focus();
  }
});
const steps=all('.steps details');
const updateFold=()=>$('fold').textContent=steps.every(d=>d.open)?'全部收起':'全部展开';
steps.forEach(d=>d.addEventListener('toggle',updateFold));
$('fold').onclick=()=>{
  const open=!steps.every(d=>d.open);
  steps.forEach(d=>d.open=open);
  updateFold();
};
function openStep(){
  const step=steps.find(s=>'#'+s.id===location.hash);
  if(step)step.open=true;
}
window.addEventListener('hashchange',openStep);
openStep();

// Each lab has its own time, direction, speed and animation frame.
function clock(id,draw){
  const box=$(id+'-clock'), prefix={grid:'网格',pair:'距离',sample:'采样'}[id];
  box.innerHTML='<label class="timeline"><output class="time"></output><input type="range" min="0" max="1" step="0.001" aria-label="'+prefix+'实验时间"></label>'+
    '<div class="actions"><button class="primary">播放</button><button>倒放</button><button>重置</button>'+
    '<select aria-label="'+prefix+'播放速度">'+[0.25,0.5,1,1.5,2,4].map(v=>'<option value="'+v+'" '+(v===1?'selected':'')+'>'+v+'×</option>').join('')+'</select></div>';
  const [play,reverse,reset]=box.querySelectorAll('button'), speed=box.querySelector('select');
  const slider=box.querySelector('input'), display=box.querySelector('output');
  let t=0,dir=0,last=0,frame;
  function show(value){
    t=clamp(value,0,1);
    display.value='t = '+t.toFixed(3);slider.value=t;
    draw(t);
  }
  function stop(){
    dir=0;cancelAnimationFrame(frame);
    play.textContent='播放';reverse.textContent='倒放';
  }
  function tick(now){
    const dt=clamp(now-last,0,100)*Number(speed.value)/8000;
    last=now;show(t+dir*dt);
    if(t===1&&dir===1||t===0&&dir===-1)stop();
    else frame=requestAnimationFrame(tick);
  }
  function start(sign){
    if(dir===sign){stop();return}
    stop();dir=sign;
    if(sign>0&&t>=1)show(0);
    if(sign<0&&t<=0)show(1);
    (dir===1?play:reverse).textContent='暂停';
    last=performance.now();frame=requestAnimationFrame(tick);
  }
  const seek=value=>{stop();show(value)};
  play.onclick=()=>start(1);reverse.onclick=()=>start(-1);
  reset.onclick=()=>seek(0);slider.oninput=()=>seek(+slider.value);
  document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()});
  window.addEventListener('pagehide',stop);
  return {get t(){return t},seek,stop,redraw:()=>show(t)};
}

// All drawing coordinates below are CSS pixels. Resize changes resolution, never the camera in time.
function canvasFrame(canvas){
  const {width:w,height:h}=canvas.getBoundingClientRect(), dpr=Math.min(3,window.devicePixelRatio||1);
  const W=Math.round(w*dpr),H=Math.round(h*dpr);
  if(canvas.width!==W||canvas.height!==H){canvas.width=W;canvas.height=H}
  const c=canvas.getContext('2d');
  c.setTransform(W/w,0,0,H/h,0,0);
  c.clearRect(0,0,w,h);c.lineJoin='round';c.lineCap='round';
  return {c,w,h};
}
function camera(f,scale,cx=f.w/2,cy=f.h/2){
  return {...f,scale,xy:([x,y])=>[cx+x*scale,cy-y*scale],world:([x,y])=>[(x-cx)/scale,(cy-y)/scale]};
}
function pixel(e){
  const r=e.currentTarget.getBoundingClientRect();
  return [e.clientX-r.left,e.clientY-r.top];
}
function line(c,points,color,width=1,dash=[]){
  c.beginPath();points.forEach(([x,y],i)=>i?c.lineTo(x,y):c.moveTo(x,y));
  c.strokeStyle=color;c.lineWidth=width;c.setLineDash(dash);c.stroke();c.setLineDash([]);
}
function dot(c,[x,y],r,fill,outline,width=1.7){
  c.beginPath();c.arc(x,y,r,0,Math.PI*2);
  if(fill){c.fillStyle=fill;c.fill()}
  if(outline){c.lineWidth=width;c.strokeStyle=outline;c.stroke()}
}
function label(c,text,[x,y],fill,align='left',size=13){
  c.font='500 '+size+'px system-ui, sans-serif';
  c.textAlign=align;c.textBaseline='middle';c.fillStyle=fill;c.fillText(text,x,y);
}

const spacing=.3, radius=12, subdivisions=6, span=2*radius*subdivisions+1;
const vertex=(i,j)=>[i*spacing,j*spacing];
const lattice=[],nodes=[];
for(let i=-radius;i<=radius;i++){
  for(let j=-radius*subdivisions;j<=radius*subdivisions;j++){
    if(j%subdivisions===0)nodes.push({index:lattice.length,ij:[i,j/subdivisions]});
    lattice.push(vertex(i,j/subdivisions));
  }
}
const samples=lattice.concat(lattice.map(([x,y])=>[y,x]));
function gridLines({c,xy},positions,color,width,dashed=false){
  c.beginPath();
  for(let i=0;i<positions.length;i++){
    const [x,y]=xy(positions[i]);
    if(i%span===0)c.moveTo(x,y);else c.lineTo(x,y);
  }
  c.strokeStyle=color;c.lineWidth=width;
  if(dashed)c.setLineDash([3,4]);
  c.stroke();c.setLineDash([]);
}
function arrows(view,f,a,t,mini){
  const {c,w,h,world}=view;
  const nx=mini?9:Math.max(9,Math.floor(w/41)), delta=w/nx;
  const ny=Math.floor(h/delta), cap=delta*.68;
  c.strokeStyle='#185bac';c.lineWidth=mini?1:1.45;c.beginPath();
  for(let i=0;i<nx;i++)for(let j=0;j<ny;j++){
    const x=(i+.5)*delta,y=h/2+(j-(ny-1)/2)*delta;
    const [u,v]=f.velocity(world([x,y]),t,a),norm=Math.hypot(u,v);
    if(norm<.009)continue;
    const len=cap*(.19+.81*norm/(.85+norm)),dx=u/norm,dy=-v/norm,k=Math.min(len*.39,delta*.135);
    const X=x+dx*len*.53,Y=y+dy*len*.53;
    c.moveTo(x-dx*len*.47,y-dy*len*.47);c.lineTo(X,Y);
    c.moveTo(X-k*dx-k*dy*.6,Y-k*dy+k*dx*.6);c.lineTo(X,Y);
    c.lineTo(X-k*dx+k*dy*.6,Y-k*dy-k*dx*.6);
  }
  c.stroke();
}
function path(f,p,t,a,n=64){
  return Array.from({length:n+1},(_,i)=>solve(f,p,i*t/n,a));
}
const coverPoints=samples.map(p=>solve(fields.vortex,p,.8,3.2));
function drawCover(){
  if($('cover').clientWidth<32)return;
  const f=canvasFrame($('cover')),view=camera(f,f.w/5.45);
  gridLines(view,coverPoints,'#ff9284',1.15);
  const route=path(fields.vortex,[1.2,-.6],.8,3.2).map(view.xy);
  line(f.c,route,ink,6);line(f.c,route,gold,2.5);
  dot(f.c,route[0],5,ink,gold,2);
  dot(f.c,route.at(-1),6,gold,ink,2);
  const [x,y]=route[0], [X,Y]=route.at(-1);
  for(const [name,px,py] of [['x₀',x+18,y+13],['xₜ',X-13,Y-14]]){
    f.c.font='italic 18px Georgia';f.c.lineWidth=4;f.c.strokeStyle=ink;f.c.textAlign='center';f.c.strokeText(name,px,py);
    f.c.fillStyle=gold;f.c.fillText(name,px,py);
  }
}

let field,parameter,material,selection=[3,-2],meshView,positions;
const fieldSelect=$('field'),param=$('param'),shots=all('.snapshots button');
for(const [key,f] of Object.entries(fields))fieldSelect.add(new Option(f.title,key));
fieldSelect.value='vortex';
const meshClock=clock('grid',renderMesh);
function paint(canvas,t,mini){
  if(canvas.clientWidth<32||canvas.clientHeight<24)return;
  const f=canvasFrame(canvas),view=camera(f,f.w/7.2);
  const points=material(t);
  if($('reference').checked)gridLines(view,samples,'#8b786690',mini?.65:1,true);
  gridLines(view,points,'#cd413e',mini?.72:1.05);
  if($('arrows').checked)arrows(view,field,parameter,t,mini);
  if(!mini){
    meshView=view;positions=points;
    const p=vertex(...selection);
    const route=path(field,p,t,parameter).map(view.xy);
    const start=route[0],end=route.at(-1);
    line(f.c,route,'#3b281e',4.6);line(f.c,route,'#ffbd36',2.25);
    dot(f.c,start,5,'#fffaed','#422d19',2);
    dot(f.c,end,6,'#ffbe25','#342510',2);
    const outside=end[0]<0||end[1]<0||end[0]>f.w||end[1]>f.h;
    $('probe-note').textContent=outside?'粒子已移出视窗，仍在跟踪。重置时间即可回到起点。':'点击交点切换粒子，也可聚焦网格后用方向键移动选择。';
  }
}
function renderMesh(t){
  paint($('mesh'),t,false);
  const p=vertex(...selection),q=solve(field,p,t,parameter);
  $('origin').value=vec(p);$('current').value=vec(q);$('speed').value=vec(field.velocity(q,t,parameter));
  const area=field.area(p,q,t,parameter);
  $('area').value=fmt(area,4)+' ×';$('density-ratio').value=fmt(1/area,4)+' ×';
  shots.forEach(b=>b.classList.toggle('selected',Math.abs(t-Number(b.dataset.time))<.0005));
}
function drawAll(){
  shots.forEach(b=>paint(b.querySelector('canvas'),+b.dataset.time,true));
  meshClock.redraw();
}
function updateField(){
  parameter=+param.value;
  material=trajectories(field,samples,parameter);
  $('param-out').value=parameter.toFixed(1);
  $('bound').textContent='L = '+(field===fields.vortex?'a√17/4 ≈ ':'')+fmt(field.L(parameter));
  drawAll();
}
function selectField(){
  meshClock.stop();
  field=fields[fieldSelect.value];
  param.min=field.min;param.max=field.max;param.value=field.initial;
  $('param-label').textContent='参数 '+field.parameter;
  $('field-title').textContent=field.title;
  $('solver').textContent=field.solve?'解析解':'RK4 · h ≤ 1/80';
  $('hint').textContent=field.note;
  $('vortex-proof').hidden=field!==fields.vortex;
  katex.render(field.equation,$('field-equation'),{displayMode:true});
  updateField();
}
fieldSelect.onchange=selectField;param.oninput=updateField;
$('arrows').onchange=drawAll;$('reference').onchange=drawAll;
shots.forEach(b=>b.onclick=()=>meshClock.seek(+b.dataset.time));
$('mesh').onclick=e=>{
  const p=pixel(e);
  let best=Infinity;
  for(const {index,ij} of nodes){
    const dist=distance(meshView.xy(positions[index]),p);
    if(dist<best){best=dist;selection=ij}
  }
  meshClock.redraw();
};
const keys={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowDown:[0,-1],ArrowUp:[0,1]};
$('mesh').onkeydown=e=>{
  if(!Object.hasOwn(keys,e.key))return;
  e.preventDefault();selection=selection.map((v,i)=>clamp(v+keys[e.key][i],-radius,radius));
  meshClock.redraw();
};
selectField();drawCover();

const pairCanvas=$('pair-plot'),chart=$('chart'),rate=$('rate'),cases=all('[data-case]');
const initial=[[-1.15,.45],[.94,-.65]];
const range=1.65;
let pairField=fields.contract,pairView,chartTime,drag=null,active=0;
const pairClock=clock('pair',renderPair);
function renderPair(t){
  if(pairCanvas.clientWidth<96||pairCanvas.clientHeight<64||chart.clientWidth<96)return;
  const L=+rate.value,[x,y]=initial;
  const result=s=>separation(pairField,x,y,s,L);
  const now=result(t);
  const frame=canvasFrame(pairCanvas);
  const maxRadius=range*(pairField===fields.expand?Math.exp(L):1);
  const {c,w,h}=frame;
  const view=camera(frame,(Math.min(w,h)/2-24)/maxRadius);
  pairView=view;
  const {xy,scale}=view;
  const gridStep=scale<30?2:scale<55?1:.5;
  for(let i=-Math.ceil(w/(scale*gridStep)/2);i<=w/(scale*gridStep)/2;i++){
    const [X,Y]=xy([i*gridStep,i*gridStep]);
    const col=i===0?'#3f526f':'#1a2941';
    line(c,[[X,0],[X,h]],col);line(c,[[0,Y],[w,Y]],col);
  }
  c.setLineDash([3,5]);dot(c,xy([0,0]),range*scale,null,'#667994',1);c.setLineDash([]);
  const start=initial.map(xy),end=[xy(now.p),xy(now.q)];
  const colors=[blue,gold];
  for(let i=0;i<2;i++){
    const trace=path(pairField,initial[i],t,L).map(xy);
    line(c,trace,colors[i],2.7);
  }
  line(c,end,'#f7fbff',1.6,[4,4]);
  for(const i of [1-active,active]){
    dot(c,end[i],5.3,colors[i],ink,1.4);
    dot(c,start[i],9,null,colors[i],2);
    if(i===active)dot(c,start[i],12,null,colors[i]+'85',1.2);
    const [a,b]=start[i];
    label(c,i?'y₀':'x₀',[a+(i?16:-16),b+(i?11:-11)],colors[i],i?'left':'right',15);
  }
  const distLabel='d(t) = '+fmt(now.actual);
  c.fillStyle='#0d192eee';c.fillRect(6,6,125,25);
  label(c,distLabel,[14,18],'#f4f7ff','left',14);
  $('pair-x').textContent='x₀ = '+vec(x,2);$('pair-y').textContent='y₀ = '+vec(y,2);
  $('d0').textContent='d₀ = '+fmt(distance(x,y));
  $('upper').textContent='上界 '+fmt(now.upper);
  $('actual').textContent='实际 '+fmt(now.actual);
  $('lower').textContent='下界 '+fmt(now.lower);
  drawChart(result,now);
}
function drawChart(result,now){
  const {c,w,h}=canvasFrame(chart);
  const l=50,r=w-18,top=28,b=h-32;
  const valueMax=result(1).upper;
  const max=valueMax>0?valueMax*1.09:1;
  const x=t=>l+(r-l)*t, y=d=>b-(b-top)*d/max;
  chartTime=px=>clamp((px-l)/(r-l),0,1);
  const history=Array.from({length:161},(_,i)=>result(i/160));
  const points=(data,key)=>data.map(a=>[x(a.t),y(a[key])]);
  for(let i=0;i<=4;i++){
    const v=max*i/4,Y=y(v),X=x(i/4);
    line(c,[[l,Y],[r,Y]],'#253651');
    line(c,[[X,top],[X,b]],'#1d304c');
    label(c,i===0?'0':v<.01?v.toPrecision(2):fmt(v,2),[l-7,Y],'#becbe0','right',12);
    label(c,String(i/4),[X,b+17],'#becbe0','center',12);
  }
  label(c,'距离',[l,13],'#becbe0');label(c,'t',[r+9,b+16],'#becbe0');
  const up=points(history,'upper'),low=points(history,'lower');
  c.beginPath();[...up,...low.slice().reverse()].forEach(([X,Y],i)=>i?c.lineTo(X,Y):c.moveTo(X,Y));
  c.closePath();c.fillStyle='#91cded29';c.fill();
  line(c,up,blue,2.2,[6,4]);line(c,low,mint,2.2,[6,4]);
  const past=history.filter(s=>s.t<now.t);past.push(now);
  line(c,points(past,'actual'),gold,2.7);
  const X=x(now.t);
  line(c,[[X,top],[X,b]],'#cddaf699',1,[3,4]);
  for(const [name,color] of [['upper',blue],['lower',mint],['actual',gold]])
    dot(c,[X,y(now[name])],name==='actual'?5:3.7,color,ink,1.2);
}
function configurePair(){
  const key=cases.find(b=>b.getAttribute('aria-pressed')==='true').dataset.case;
  pairField=fields[key];
  $('rate-out').value=Number(rate.value).toFixed(1);
  const [eq,why]={
    contract:['u(q) = −Lq','两个位置都乘以 exp(−Lt)，它们的差也乘以同一因子，金线与下界重合。'],
    expand:['u(q) = Lq','两个位置都乘以 exp(Lt)，真实距离以同样的比例增长，金线与上界重合。'],
    rotate:['u(x, y) = L(−y, x)','两个位置同时转过 Lt 弧度。正交变换保持差向量的长度，金线始终水平。']
  }[key];
  $('pair-eq').textContent=eq;$('case-explain').textContent=why;
  pairClock.redraw();
}
cases.forEach(b=>b.onclick=()=>{
  cases.forEach(other=>other.setAttribute('aria-pressed',String(other===b)));
  configurePair();
});
rate.oninput=configurePair;
function place(p){
  const norm=Math.hypot(...p);
  initial[active]=norm>range?p.map(v=>range*v/norm):p;
  if(distance(initial[active],initial[1-active])*pairView.scale<3)
    initial[active]=[...initial[1-active]];
  pairClock.redraw();
}
pairCanvas.onpointerdown=e=>{
  if(drag!==null)return;
  const p=pixel(e),ds=initial.map(q=>distance(pairView.xy(q),p));
  active=ds[0]===ds[1]?1-active:Number(ds[1]<ds[0]);
  drag=e.pointerId;pairCanvas.setPointerCapture(drag);
  if(ds[active]>15)place(pairView.world(p));else pairClock.redraw();
};
pairCanvas.onpointermove=e=>{if(e.pointerId===drag)place(pairView.world(pixel(e)))};
pairCanvas.onlostpointercapture=()=>{drag=null};
pairCanvas.onkeydown=e=>{
  if(e.key===' '){e.preventDefault();active=1-active;pairClock.redraw();return}
  if(!Object.hasOwn(keys,e.key))return;
  e.preventDefault();place(initial[active].map((v,i)=>v+.1*keys[e.key][i]));
};
chart.onclick=e=>pairClock.seek(chartTime(pixel(e)[0]));
configurePair();

// The horizontal tangent at (0,-1) makes the mean displacement the midpoint
// between the Euler endpoint and the translated second arrow's tip.
const stepStages=all('[data-stage]'),stepH=$('step-h');
let stage=4;
const explanations=[
  '起点速度为 (1, 0)。沿水平方向走 h，蓝点就是 Euler 预测。圆弧上的白点为真实落点。',
  '在蓝点 (h, −1) 再求一次速度，得到 (1, h)。紫色箭头的方向已经向上偏转。',
  '把紫色箭头原样平移到起点。虚线箭头和实线箭头等长、同向，只是起点不同。',
  '取同一起点的两支箭头的平均值。金色箭头指向两个箭头末端的中点，这就是 Heun 落点。'
];
function vectorArrow(c,from,to,color,width,dash=[]){
  line(c,[from,to],color,width,dash);
  const angle=Math.atan2(to[1]-from[1],to[0]-from[0]);
  const head=angleOffset=>[to[0]-10*Math.cos(angle+angleOffset),to[1]-10*Math.sin(angle+angleOffset)];
  line(c,[head(.43),to,head(-.43)],color,width);
}
function drawStep(){
  const canvas=$('ode-step');
  const h=Number(stepH.value),s=rotationStep(h);
  $('h-out').value=h.toFixed(2);
  $('euler-error').value=fmt(distance(s.euler,s.exact),6);
  $('heun-error').value=stage===4?fmt(distance(s.heun,s.exact),6):'待校正';
  $('stage-copy').textContent=explanations[stage-1];
  stepStages.forEach(b=>b.setAttribute('aria-pressed',String(Number(b.dataset.stage)===stage)));
  if(canvas.clientWidth<100)return;
  const f=canvasFrame(canvas),{w,h:height,c}=f;
  const unit=Math.min(.386*w,.62*height),scale=unit/h;
  const xy=([x,y])=>[.112*w+x*scale,.795*height-(y+1)*scale];
  const [P,E,B,T,H,Q]=[s.p,s.euler,s.tip,s.translated,s.heun,s.exact].map(xy);
  const purple='#c5abff',white='#f2f7ff',size=w<450?12:14;
  const note=(str,[x,y],dx,dy,col,align='center')=>{
    c.font='500 '+size+'px system-ui, sans-serif';
    c.textAlign=align;c.textBaseline='middle';c.strokeStyle='#0b1324';c.lineWidth=4;
    c.strokeText(str,x+dx,y+dy);c.fillStyle=col;c.fillText(str,x+dx,y+dy);
  };
  // An isotropic camera keeps the first displacement legible at small h.
  const circleArc=(start,end)=>Array.from({length:91},(_,i)=>{
    const a=start+(end-start)*i/90;
    return xy([Math.sin(a),-Math.cos(a)]);
  });
  line(c,circleArc(-.35*h,1.65*h),'#52758c',1.5,[4,5]);
  line(c,circleArc(0,h),white,2.7);
  if(stage>=3){
    line(c,[E,T],'#91a4bd',1.5,[3,4]);
    vectorArrow(c,P,T,purple,2,[6,5]);
    dot(c,T,3,purple,ink,1);
    note('平移',T,0,-17,purple);
  }
  vectorArrow(c,P,E,blue,2.6);
  if(stage>=2){
    vectorArrow(c,E,B,purple,2.5);
    note('h v₂',B,0,-18,purple);
  }
  if(stage===4)vectorArrow(c,P,H,gold,2.4);
  dot(c,P,5,mint,ink);
  dot(c,E,5,blue,ink);
  dot(c,Q,5,ink,white,2);
  note('X₀',P,0,21,mint);
  note('h v₁',P,unit/2,20,blue);
  note('Euler',E,0,21,blue);
  const dx=Math.min(68,w*.16);
  line(c,[[Q[0]-5,Q[1]-5],[Q[0]-dx,Q[1]-37]],'#aabbd1',1);
  note('精确',Q,-dx,-51,white);
  if(stage===4){
    dot(c,H,Math.min(4.6,Math.max(2,distance(H,Q)/2)),gold,ink,1.2);
    line(c,[[H[0]+6,H[1]],[H[0]+24,H[1]]],gold,1);
    note('Heun',H,29,0,gold,'left');
  }
}
stepH.oninput=drawStep;
stepStages.forEach(b=>b.onclick=()=>{stage=Number(b.dataset.stage);drawStep()});
drawStep();

// All three projections share a single batch. Redraws and clock events never sample.
const views=['start','now','end'].map(id=>$('cloud-'+id));
const batchSize=2400,clouds=[[],[],[]],cloudMaps=[];
let tracked=0;
const sampleClock=clock('sample',drawSample);
function paintCloud(i,t){
  const canvas=views[i];
  if(canvas.clientWidth<42)return;
  const f=canvasFrame(canvas),{c,w,h}=f;
  const cameraScale=Math.min(w,h)/7.25;
  const view=camera(f,cameraScale);
  cloudMaps[i]=view;
  for(let k=-4;k<=4;k++){
    const [x,y]=view.xy([k,k]),color=k===0?'#33465f':'#19263d';
    line(c,[[x,0],[x,h]],color);
    line(c,[[0,y],[w,y]],color);
  }
  const points=clouds[i];
  const r=clamp(w*.0044,.7,1.75);
  // Colour is attached to the initial sample, even when it moves.
  for(let k=0;k<points.length;k++){
    const [x,y]=view.xy(points[k]);
    const phase=(clouds[0][k][0]+3)/6;
    c.fillStyle=phase<.33?'#88a6ffaa':phase<.5?'#7bcdf5ac':phase<.67?'#65e7d3aa':'#9cf0bdaa';
    c.beginPath();c.arc(x,y,r,0,Math.PI*2);c.fill();
  }
  const p=clouds[0][tracked],start=view.xy(p),pos=view.xy(points[tracked]);
  const trace=Array.from({length:61},(_,j)=>view.xy(modelFlow(p,t*j/60)));
  if(i!==0){
    line(c,trace,ink,4);line(c,trace,gold,2);
    dot(c,start,w<180?2.6:4,ink,gold,1.4);
  }
  dot(c,pos,w<180?3.5:5.5,gold,ink,1.5);
}
function drawSample(t){
  clouds[1]=clouds[0].map(p=>modelFlow(p,t));
  paintCloud(1,t);
  $('cloud-time').textContent='t = '+t.toFixed(3);
  $('sample-now').value=vec(clouds[1][tracked]);
}
function approximateEnd(){
  const n=Number($('euler-n').value),approx=sampleEuler(clouds[0][tracked],n);
  $('n-out').value=String(n);
  $('numerical-end').value=vec(approx,4);
  $('end-error').value=fmt(distance(approx,clouds[2][tracked]),6);
}
function drawBatch(){
  paintCloud(0,0);paintCloud(2,1);sampleClock.redraw();
  $('sample-id').textContent='粒子 #'+(tracked+1);
  $('sample-start').value=vec(clouds[0][tracked]);
  $('sample-end').value=vec(clouds[2][tracked]);
  approximateEnd();
}
function freshBatch(){
  clouds[0]=Array.from({length:batchSize},()=>gaussianPoint());
  clouds[2]=clouds[0].map(p=>modelFlow(p,1));
  // Start with a visible trajectory; the sample itself is never modified.
  tracked=clouds[0].findIndex(([x,y])=>x>.4&&x<.85&&y<-.85&&y>-2);
  if(tracked<0)tracked=0;
  drawBatch();
}
views.forEach((canvas,i)=>{
  canvas.onclick=e=>{
    if(!cloudMaps[i])return;
    const p=cloudMaps[i].world(pixel(e));
    let best=Infinity;
    clouds[i].forEach((q,index)=>{
      const d=distance(p,q);
      if(d<best){tracked=index;best=d}
    });
    drawBatch();
  };
  canvas.onkeydown=e=>{
    if(!['ArrowLeft','ArrowRight'].includes(e.key))return;
    e.preventDefault();tracked=(tracked+batchSize+(e.key==='ArrowRight'?1:-1))%batchSize;drawBatch();
  };
});
$('resample').onclick=()=>{sampleClock.stop();freshBatch()};
$('euler-n').oninput=approximateEnd;
freshBatch();
sampleClock.seek(.5);

// Same local journal as the other four experiments. Preserve unrelated entries on every edit.
const journalKey='de-playground-journal-v1';
function journal(save=false){
  try{
    const data=JSON.parse(localStorage.getItem(journalKey)||'{}')||{};
    if(save){
      data.flow={...data.flow,note:$('note').value,explored:$('explored').checked};
      localStorage.setItem(journalKey,JSON.stringify(data));
    }else{
      $('note').value=data.flow?.note||'';$('explored').checked=!!data.flow?.explored;
    }
    $('storage').textContent='与实验室的学习手记同步，保存在此浏览器。';
  }catch{$('storage').textContent='浏览器存储不可用，记录仅保留在当前页面。'}
}
journal();
$('note').oninput=$('explored').onchange=()=>journal(true);
function resize(){
  drawCover();drawAll();pairClock.redraw();drawStep();drawBatch();markSection();
}
// An embedded preview can initialize before its panel has a width.
const canvasObserver=new ResizeObserver(resize);
all('canvas').forEach(canvas=>canvasObserver.observe(canvas));
window.addEventListener('resize',resize);
markSection();
