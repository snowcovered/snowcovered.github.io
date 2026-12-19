import {clamp,slopes,rk4,heatStep,oscillator,stringMode,reflectedPulse} from './math.js';
const $=id=>document.getElementById(id);
const mint='#78f0cd', gold='#ffc775', violet='#a9a4ff', pale='#a7b5ca';
const letters={alpha:'α',omega:'ω',gamma:'γ',partial:'∂',Delta:'Δ',sin:'sin',cos:'cos',pi:'π',le:'≤',ge:'≥',infty:'∞',cdot:'⋅'};
function math(tex){
 let i=0;
 function group(){
  if(tex[i]!=='{')return atom();
  i++;let result='';
  while(i<tex.length&&tex[i]!=='}')result+=item();
  i++;
  return '<mrow>'+result+'</mrow>';
 }
 function atom(){
  const ch=tex[i++];
  if(!ch||ch===' ')return '';
  if(ch==='{'){i--;return group();}
  if(ch==='\\'){
   const name=tex.slice(i).match(/^[a-zA-Z]+/)?.[0]||tex[i]||'';
   i+=name.length;
   if(name==='frac')return '<mfrac>'+group()+group()+'</mfrac>';
   return name===','?'<mspace width=".35em"/>':'<mo>'+(letters[name]||'')+'</mo>';
  }
  const tag=/[a-zA-Z]/.test(ch)?'mi':/[0-9.]/.test(ch)?'mn':'mo';
  return '<'+tag+'>'+(ch==="'"?'′':ch==='-'?'−':ch==='<'?'&lt;':ch==='>'?'&gt;':ch)+'</'+tag+'>';
 }
 function item(){
  let base=atom();
  while(tex[i]==='^'||tex[i]==='_'){
   const tag=tex[i++]==='^'?'msup':'msub';
   base='<'+tag+'>'+base+group()+'</'+tag+'>';
  }
  return base;
 }
 let body='';
 while(i<tex.length)body+=item();
 return '<math aria-label="'+tex+'"><semantics><mrow>'+body+'</mrow><annotation encoding="application/x-tex">'+tex.replaceAll('&','&amp;').replaceAll('<','&lt;')+'</annotation></semantics></math>';
}
const m=String.raw;
const eq=[m`y'=ky`,m`y'=-ky`,m`y'=ky(1-y)`,m`y'=\sin(t)-ky`];
const meta={
 ode:['方向场','Slope Field',m`\frac{dy}{dt}=f(t,y)`,'只给你每一点的斜率，能画出经过同一点、却走向不同的两条曲线吗？','试点两个邻近的初值；切到衰减方程，把 Euler 步长调大。','每段短线规定了解曲线在该点的切线方向。对于这里光滑的右端函数，初值附近的解唯一，所以两条解不能相交后再分开。方向场约束的是解存在期间的轨迹，逻辑斯蒂方程的部分初值会在有限时间发散。',m`y(t+h)\approx y(t)+hf(t,y(t))`,'短时间内把曲线按切线外推，就得到显式 Euler 法。图中的参考曲线使用四阶 Runge–Kutta，向初值左右分别积分。',['衰减方程里，为什么 Euler 点可能跳到零线另一侧？试从一步的乘数推导。','逻辑斯蒂方程中，初值在 0 与 1 之间和在 1 上方时，长期走向有什么相同之处？']],
 osc:['相空间与振子','Phase Space',m`x'=v,\,v'=-\omega^2x-\gamma v`,'两次从同一位置出发，但初速度方向相反。它们在相平面上会从同一点出发吗？','试着只改变初速度，再依次测试四种阻尼。','位置和速度一起才构成状态。同一位置可能正向左也可能正向右。无阻尼时相轨迹沿能量椭圆运动。有阻尼时能量减少，原点成为吸引平衡点。',m`E=\frac{v^2+\omega^2x^2}{2},\,E'=-\gamma v^2`,'令速度等于位置的一阶导数，就把一个二阶方程拆成两条一阶规律。对能量沿时间求导，把加速度代进去，弹力项恰好抵消。',['为什么只知道位置还不够预测下一刻？','把初速度设为零，从同一位置释放。临界和过阻尼回到原点的方式有什么差别？']],
 heat:['热如何扩散？','Heat Equation',m`\frac{\partial u}{\partial t}=\alpha\frac{\partial^2u}{\partial x^2}`,'两个热峰之间的谷底，刚按下播放时会升温还是降温？','选择双热峰，单步一次。比较谷底和峰顶的变化。','每个小区间从两边收热或放热。两侧平均温度比自己高时，净流入使这里升温。绝热端点没有热流，固定零温端点则可以把热量带走。',m`u_i^{n+1}=u_i^n+r(u_{i-1}^n-2u_i^n+u_{i+1}^n)`,'两侧热流之差给出二阶差分。实现把每一帧拆成若干子步，使扩散数不超过 0.45。内部更新是相邻温度的加权平均，绝热端点采用零边界通量。',['用手画一段倾斜的直线，为什么内部最初变化很小？','切换两种边界，等足够久，最终温度分别由什么决定？']],
 wave:['波为什么会传播？','Wave Equation',m`\frac{\partial^2u}{\partial t^2}=c^2\frac{\partial^2u}{\partial x^2}`,'两列相向的脉冲相遇后，会粘在一起、消失，还是继续前进？','切到「相向脉冲」，播放后在相遇附近暂停并单步。','热方程用曲率决定变化率。弦的曲率决定加速度，弦还带有当前速度，越过平衡位置后可以继续运动。两列波逐点相加，再各自传播。固定端点会使反射脉冲翻转。',m`u(x,t)=F(x-ct)+G(x+ct)`,'对任一行波分别求两次时间导数和两次空间导数，前者多出波速的平方。两者相加仍满足线性方程。相向脉冲用奇延拓满足固定端点，普通振弦用满足固定端点的正弦模态。',['什么样的初始速度能让一个峰先只向右走？','并排比较时，同一个峰为什么会在一边变矮展宽、在另一边分裂移动？']]
};
const key='de-playground-journal-v1';
let data={}, storage=true;
try{data=JSON.parse(localStorage.getItem(key)||'{}')||{};}catch{storage=false;}
const storageMessage=()=>storage?'记录保存在此浏览器，刷新后可恢复。':'浏览器存储不可用，记录仅保留在当前页面。';
function save(){
 try{localStorage.setItem(key,JSON.stringify(data));storage=true;}catch{storage=false;}
 $('storage').textContent=storageMessage();
}
const field=(id,label,value,min,max,step)=>'<label for="'+id+'">'+label+' <output id="'+id+'Out">'+value+'</output><input type="range" id="'+id+'" min="'+min+'" max="'+max+'" step="'+step+'" value="'+value+'"></label>';
const select=(id,label,items)=>'<label for="'+id+'">'+label+'<select id="'+id+'">'+items.map((v,i)=>'<option value="'+i+'">'+v+'</option>').join('')+'</select></label>';
const check=(id,label,on=true)=>'<label><input id="'+id+'" type="checkbox" '+(on?'checked':'')+'> '+label+'</label>';
const buttons='<div class="buttons"><button class="primary" id="play">▶ 播放</button><button id="step">单步</button><button id="reset">重置</button></div>';
const num=id=>+$(id).value;
function bindRange(id,fn){
 $(id).oninput=()=>{$(id+'Out').textContent=num(id);fn();};
}
function bindText(id,record,prop){
 $(id).value=record[prop]||'';
 $(id).oninput=()=>{record[prop]=$(id).value;save();};
}
function chart(id,label,w,h){
 return '<div><div class="caption">'+label+'</div><canvas id="'+id+'" width="'+w+'" height="'+h+'" role="img" aria-label="'+label+'"></canvas></div>';
}
function panel(charts,controls,foot,split=false){
 return '<div class="grid"><section class="card plot"><div class="charts '+(split?'split':'')+'">'+charts+'</div><div class="plot-foot" id="readout" aria-live="off">'+foot+'</div></section><aside class="card controls"><h3>实验控制</h3>'+controls+'</aside></div>';
}
function plot(id,x0,x1,y0,y1){
 const canvas=$(id), ctx=canvas.getContext('2d'), w=canvas.width, h=canvas.height;
 const l=43,r=w-18,t=14,b=h-31;
 const X=x=>l+(x-x0)*(r-l)/(x1-x0),Y=y=>b-(y-y0)*(b-t)/(y1-y0);
 function line(points,color,width=2){
  ctx.beginPath(); points.forEach(([x,y],i)=>{if(i)ctx.lineTo(X(x),Y(y));else ctx.moveTo(X(x),Y(y));});ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke();
 }
 function dot(x,y,color,radius=4){ctx.beginPath();ctx.arc(X(x),Y(y),radius,0,Math.PI*2);ctx.fillStyle=color;ctx.fill();}
 function grid(xs,ys,xLabel,yLabel){
  ctx.clearRect(0,0,w,h);
  ctx.font='12px system-ui';ctx.fillStyle=pale;
  for(const x of xs){line([[x,y0],[x,y1]],'#233048',1);ctx.fillText(x,X(x)-5,b+15);}
  for(const y of ys){line([[x0,y],[x1,y]],'#233048',1);ctx.fillText(y,5,Y(y)+4);}
  if(x0<0&&x1>0)line([[0,y0],[0,y1]],'#536784',1);
  if(y0<0&&y1>0)line([[x0,0],[x1,0]],'#536784',1);
  ctx.fillText(xLabel,r-5,h-3);ctx.fillText(yLabel,8,13);
 }
 function clip(fn){ctx.save();ctx.beginPath();ctx.rect(l,t,r-l,b-t);ctx.clip();fn();ctx.restore();}
 function point(e){
  const box=canvas.getBoundingClientRect();
  return [x0+((e.clientX-box.left)*w/box.width-l)*(x1-x0)/(r-l),y0+(b-(e.clientY-box.top)*h/box.height)*(y1-y0)/(b-t)];
 }
 return {canvas,ctx,X,Y,line,dot,grid,clip,point,l,r,t,b};
}
function ode(){
 $('simulation').innerHTML=panel(chart('plot','方向场 · Slope Field',740,365),
 select('eq','微分方程',["指数增长 · y′ = y","指数衰减 · y′ = −y","逻辑斯蒂 · y′ = y(1−y)","周期驱动 · y′ = sin(t) − y"])+field('k','系数 k',1,.1,3,.1)+field('initialT','初始时间 t₀',0,-4,6,.01)+field('initialY','初始值 y₀',.6,-3,3,.01)+field('h','Euler 步长',.5,.05,1.5,.05)+check('slope','方向场')+check('solution','数值解（RK4）')+check('euler','Euler 迭代点'), '在图上点击选择初始条件');
 const p=plot('plot',-4,6,-3,3);
 function render(){
  const t=num('initialT'),y=num('initialY'),k=num('k'),i=num('eq'),h=num('h'), f=(x,z)=>slopes[i](x,z,k);
  $('formula').innerHTML=math(eq[i]);
  p.grid([-4,-2,0,2,4,6],[-3,-2,-1,0,1,2,3],'t','y');
  p.clip(()=>{
   if($('slope').checked)for(let x=-4;x<=6;x+=.4)for(let z=-3;z<=3;z+=.375){
    const s=f(x,z), dx=10/Math.hypot(69,s*53);
    p.line([[x-dx,z-s*dx],[x+dx,z+s*dx]],'#516884',1.5);
   }
   function trajectory(step,dir,euler){
    const points=[[t,y]];let x=t,z=y;
    while(x>=-4&&x<=6&&Math.abs(z)<12){
     const dt=step*dir, next=euler?z+dt*f(x,z):rk4(x,z,dt,f);
     if(!Number.isFinite(next)||Math.abs(next)>100)break;
     x+=dt;z=next;points.push([x,z]);
    }
    return points;
   }
   if($('solution').checked)for(const dir of [-1,1])p.line(trajectory(.0125,dir,false),mint,2.6);
   if($('euler').checked){
    const points=trajectory(h,1,true);
    p.line(points,gold,1.2);points.forEach(([x,z])=>p.dot(x,z,gold,3));
   }
   p.dot(t,y,'#ffffff',5);
  });
  $('readout').textContent='点击图面设置初值  ·  白色：初值  ·  绿色：RK4  ·  琥珀色：Euler';
 }
 p.canvas.onpointerdown=e=>{
  const [x,y]=p.point(e);
  for(const [id,value] of [['initialT',clamp(x,-4,6)],['initialY',clamp(y,-3,3)]]){
   $(id).value=value.toFixed(2);$(id+'Out').textContent=$(id).value;
  }
  render();
 };
 for(const id of ['k','initialT','initialY','h'])bindRange(id,render);
 for(const id of ['eq','slope','solution','euler'])$(id).onchange=render;
 render();
}
function clock(advance,render,reset){
 let running=false,frame=0,last=0;
 function pause(){running=false;cancelAnimationFrame(frame);$('play').textContent='▶ 播放';}
 function tick(ts){
  if(!running)return;
  if(last)advance(Math.min(.05,(ts-last)/1000));
  last=ts;render();frame=requestAnimationFrame(tick);
 }
 $('play').onclick=()=>{if(running){pause();return;}running=true;last=0;$('play').textContent='Ⅱ 暂停';frame=requestAnimationFrame(tick);};
 $('step').onclick=()=>{pause();advance(1/30);render();};
 function restart(){pause();reset();render();}
 $('reset').onclick=restart;
 return {restart,pause};
}
function osc(){
 $('simulation').innerHTML=panel(chart('spring','弹簧振子 · Oscillator',390,305)+chart('phase','相平面 · Phase Plane',390,305),
 buttons+select('damping','阻尼预设',['无阻尼','欠阻尼','临界阻尼','过阻尼','自定义'])+
 field('omega','角频率 ω',1.5,.5,3,.05)+field('gamma','阻尼 γ',0,0,9,.01)+field('x','初始位置',1.3,-2,2,.05)+field('v','初始速度',0,-3,3,.05),'',true);
 const s=plot('spring',-5,5,-2,2),p=plot('phase',-5,5,-8,8);
 let t=0;
 const state=time=>oscillator(time,num('x'),num('v'),num('omega'),num('gamma'));
 function render(){
  const [x,v]=state(t), g=num('gamma'),w=num('omega');
  const regime=g===0?'无阻尼':Math.abs(g-2*w)<1e-9?'临界阻尼':g<2*w?'欠阻尼':'过阻尼';
  s.grid([-4,-2,0,2,4],[],'x','');
  s.clip(()=>{
   s.line([[-4.7,-.6],[-4.7,.6]],pale,4);
   const coil=Array.from({length:25},(_,i)=>[-4.7+(x+4.32)*i/24,i===0||i===24?0:(i%2?.24:-.24)]);
   s.line(coil,mint,2.5);
   s.ctx.fillStyle=mint;s.ctx.fillRect(s.X(x)-12,s.Y(0)-13,24,26);
   if(Math.abs(v)>.05){
    const tip=x+v*.2;
    s.line([[x,.63],[tip,.63],[tip-Math.sign(v)*.15,.74]],gold,2);
   }
  });
  p.grid([-4,-2,0,2,4],[-8,-4,0,4,8],'x','v');
  p.clip(()=>{
   const duration=g===0?2*Math.PI/w:Math.max(t,12);
   p.line(Array.from({length:361},(_,i)=>state(i*duration/360)), '#426b76',1.4);
   p.line(Array.from({length:241},(_,i)=>state(i*Math.min(t,g===0?duration:30)/240)),mint,2);
   p.dot(0,0,violet,3);p.dot(x,v,gold,5);
  });
  $('readout').textContent=regime+'  ·  t = '+t.toFixed(2)+'  ·  x = '+x.toFixed(2)+'  ·  v = '+v.toFixed(2)+'  ·  紫点为平衡位置';
 }
 const time=clock(dt=>t+=dt,render,()=>t=0);
 function preset(){
  const k=num('damping');
  if(k<4){$('gamma').value=[0,num('omega'),2*num('omega'),3*num('omega')][k];$('gammaOut').textContent=num('gamma');}
  time.restart();
 }
 $('damping').onchange=preset;
 bindRange('omega',preset);bindRange('gamma',()=>{$('damping').value=4;time.restart();});
 for(const id of ['x','v'])bindRange(id,time.restart);
 render();return time.pause;
}
const N=101, dx=1/(N-1), ticks=[0,.25,.5,.75,1];
const gauss=(x,c,w)=>Math.exp(-(((x-c)/w)**2));
const shape=(x,i)=>i===0?.95*gauss(x,.5,.11):i===1?.85*gauss(x,.3,.085)+.95*gauss(x,.7,.085):.8*Math.sin(Math.PI*x);
function diffusion(initial,fixed,alpha){
 let u=Float64Array.from(initial),next=new Float64Array(N);
 if(fixed)u[0]=u[N-1]=0;
 return {
  get values(){return u;},
  advance(dt){
   const total=alpha*dt/(dx*dx), n=Math.max(1,Math.ceil(total/.45));
   for(let j=0;j<n;j++){heatStep(u,next,total/n,fixed);[u,next]=[next,u];}
  }
 };
}
function drawHeat(p,u){
 p.grid(ticks,[0,.5,1],'x','u');
 p.clip(()=>{
  for(let i=0;i<N;i++){
   const q=clamp(u[i],0,1);
   p.ctx.fillStyle='hsl('+(229-205*q)+','+(50+40*q)+'%,'+(20+48*q)+'%)';
   p.ctx.fillRect(p.X((i-.5)*dx),p.Y(-.07),p.X(dx)-p.X(0)+1,p.Y(-.19)-p.Y(-.07));
  }
  p.line(Array.from(u,(y,i)=>[i*dx,y]),gold,2.6);
 });
}
function heat(){
 $('simulation').innerHTML=panel(chart('heatPlot','温度曲线与热条 · Temperature Profile',740,350),buttons+
 select('shape','初始温度',['单热峰','双热峰','正弦半波','手绘曲线'])+field('alpha','扩散系数 α',.035,.005,.15,.001)+
 select('boundary','边界条件',['固定温度（两端为 0）','绝热（两端无热流）']), '');
 const p=plot('heatPlot',0,1,-.22,1.08);
 let initial,sim,t=0,previous=null;
 const fixed=()=>num('boundary')===0;
 function reset(){
  if(num('shape')<3||!initial)initial=Float64Array.from({length:N},(_,i)=>shape(i*dx,num('shape')%3));
  sim=diffusion(initial,fixed(),num('alpha'));t=0;
 }
 function render(){
  const u=sim.values;
  drawHeat(p,u);
  const average=u.reduce((a,b)=>a+b,0)/N;
  $('readout').textContent=(fixed()?'固定零温端点':'绝热端点')+'  ·  t = '+t.toFixed(2)+'  ·  平均温度 '+average.toFixed(3)+'  ·  拖动图面绘制初温';
 }
 const time=clock(dt=>{sim.advance(dt);t+=dt;},render,reset);
 $('shape').onchange=time.restart;$('boundary').onchange=time.restart;bindRange('alpha',time.restart);
 function paint(e){
  const [x,y]=p.point(e),i=clamp(Math.round(x/dx),0,N-1),value=clamp(y,0,1);
  const [j,start]=previous||[i,value];
  for(let k=Math.min(i,j);k<=Math.max(i,j);k++)initial[k]=i===j?value:start+(value-start)*(k-j)/(i-j);
  previous=[i,value];time.restart();
 }
 p.canvas.onpointerdown=e=>{p.canvas.setPointerCapture(e.pointerId);$('shape').value=3;previous=null;paint(e);};
 p.canvas.onpointermove=e=>{if(p.canvas.hasPointerCapture(e.pointerId))paint(e);};
 p.canvas.onlostpointercapture=()=>previous=null;
 reset();render();return time.pause;
}
function wave(){
 $('simulation').innerHTML=panel(chart('wavePlot','固定端振弦 · Vibrating String',740,320)+
 chart('comparison','热扩散 · Heat Diffusion',740,320),buttons+
 select('shape','初始形状',['单峰','双峰','正弦半波','相向脉冲'])+field('speed','波速 c',.55,.15,1.5,.01)+
 field('velocity','附加初速度幅值',0,-3,3,.05)+check('compare','与热扩散并排比较',false),'固定端点 · 两端位移为 0');
 const canvas=$('wavePlot'),q=plot('comparison',0,1,-.22,1.08);
 let t=0,sim,coefficients;
 function pulse(x,center){
  const z=(x-center)/.12;
  return Math.abs(z)<1?.72*Math.cos(Math.PI*z/2)**4:0;
 }
 function pieces(x,time){
  const shift=num('speed')*time;
  return [reflectedPulse(x,shift,z=>pulse(z,.25)),reflectedPulse(x,-shift,z=>pulse(z,.75))];
 }
 function reset(){
  t=0;
  const mode=num('shape');
  const initial=x=>mode===3?pieces(x,0).reduce((a,b)=>a+b):shape(x,mode);
  sim=diffusion(Array.from({length:N},(_,i)=>initial(i*dx)),true,.035);
  coefficients=Array.from({length:44},(_,i)=>{
   let sum=0;for(let j=1;j<200;j++)sum+=initial(j/200)*Math.sin((i+1)*Math.PI*j/200);
   return sum/100;
  });
 }
 function render(){
  const c=num('speed'),v=num('velocity'),interference=num('shape')===3, compare=$('compare').checked;
  $('comparison').parentElement.hidden=!compare;
  canvas.closest('.charts').classList.toggle('split',compare);
  const limit=Math.max(2,Math.ceil(1.5+Math.abs(v)/(c*Math.PI)));
  const p=plot('wavePlot',0,1,-limit,limit);
  p.grid(ticks,[-limit,0,limit],'x','u');
  const sample=f=>Array.from({length:181},(_,i)=>[i/180,f(i/180)]);
  p.clip(()=>{
   if(interference){
    p.line(sample(x=>pieces(x,t)[0]),violet,1.8);
    p.line(sample(x=>pieces(x,t)[1]),gold,1.8);
   }
   p.line(sample(x=>{
    const velocity=stringMode(t,x,0,v,c,1);
    return interference?pieces(x,t).reduce((a,b)=>a+b)+velocity:
     coefficients.reduce((sum,a,i)=>sum+stringMode(t,x,a,0,c,i+1),velocity);
   }),mint,2.7);
   p.dot(0,0,pale);p.dot(1,0,pale);
  });
  if(compare)drawHeat(q,sim.values);
  $('readout').textContent='固定端点  ·  t = '+t.toFixed(2)+(interference?'  ·  紫／橙：相向脉冲  ·  绿：总位移'+(v?'（含附加初速度）':''):'  ·  绿：弦的位移')+(compare?'  ·  热图同初始形状，α = 0.035':'');
 }
 const time=clock(dt=>{t+=dt;sim.advance(dt);},render,reset);
 $('shape').onchange=time.restart;$('compare').onchange=render;
 for(const id of ['speed','velocity'])bindRange(id,time.restart);
 reset();render();return time.pause;
}
const labs={ode,osc,heat,wave};
let dispose;
function route(){
 if(dispose){dispose();dispose=null;}
 const requested=location.hash.slice(1);
 const id=requested==='journal'||Object.hasOwn(labs,requested)?requested:'ode';
 document.querySelectorAll('nav a').forEach(a=>{
  const active=a.hash==='#'+id;
  a.classList.toggle('active',active);
  if(active)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current');
 });
 if(id==='journal'){
  const record=data.journal??={};
  $('content').innerHTML='<section class="card notes"><h2>学习手记</h2><div id="storage" class="status"></div><h3>已探索的概念</h3><div id="concepts"></div><label>尚未理解的问题<textarea id="unknown"></textarea></label><label>重要发现<textarea id="discoveries"></textarea></label><label>我总结的数学直觉<textarea id="intuition"></textarea></label><h3>各实验室笔记</h3><div id="allNotes"></div></section>';
  $('storage').textContent=storageMessage();
  for(const prop of ['unknown','discoveries','intuition'])bindText(prop,record,prop);
  for(const [lab,[title,english]] of Object.entries({...meta,flow:['2.1 流模型','Flow Models'],diffusion:['2.2 扩散模型','Diffusion Models'],matching:['3 流匹配','Flow Matching'],score:['4 得分函数与得分匹配','Score Functions and Score Matching']})){
   const row=document.createElement('p'), link=document.createElement('a'), note=document.createElement('p');
   link.href=['flow','diffusion','matching','score'].includes(lab)?lab+'.html':'#'+lab;link.textContent=title+' · '+english;
   row.append(link,'　'+(data[lab]?.explored?'已标记探索':'待探索'));$('concepts').append(row);
   const heading=document.createElement('h3');heading.textContent=title;
   note.textContent=data[lab]?.note||'暂无笔记';note.style.whiteSpace='pre-wrap';
   $('allNotes').append(heading,note);
  }
  return;
 }
 const [title,english,formula,prediction,activity,explanation,derivation,proof,questions]=meta[id];
 const record=data[id]??={};
 $('content').innerHTML='<div class="heading"><div><small>'+english+'</small><h2>'+title+'</h2></div><div class="formula" id="formula">'+math(formula)+'</div></div><section class="card predict"><div><h3><label for="guess">先做个预测</label></h3><p>'+prediction+'</p></div><button id="reveal">提交预测并看解释</button><textarea id="guess" placeholder="写下你的猜想"></textarea></section><div id="simulation"></div><section class="card lesson"><h3>动手探索</h3><p>'+activity+'</p><div id="answer" hidden><p>'+explanation+'</p><details><summary>展开推导</summary><div class="formula">'+math(derivation)+'</div><p>'+proof+'</p></details></div><h3>继续想一想</h3><ul>'+questions.map(q=>'<li>'+q+'</li>').join('')+'</ul><label for="note">我的实验笔记</label><textarea id="note"></textarea><label><input type="checkbox" id="explored"> 将此概念标记为已探索</label><div class="status" id="storage"></div></section>';
 $('storage').textContent=storageMessage();
 bindText('guess',record,'guess');bindText('note',record,'note');
 $('reveal').disabled=!$('guess').value.trim();
 $('guess').addEventListener('input',()=>$('reveal').disabled=!$('guess').value.trim());
 $('reveal').onclick=()=>{
  if(!$('guess').value.trim())return;
  $('answer').hidden=!$('answer').hidden;
  $('reveal').textContent=$('answer').hidden?'查看解释':'收起解释';
  if(!$('answer').hidden)$('answer').scrollIntoView({block:'nearest'});
 };
 $('explored').checked=!!record.explored;
 $('explored').onchange=()=>{record.explored=$('explored').checked;save();};
 dispose=labs[id]();
}
window.addEventListener('hashchange',route);route();
