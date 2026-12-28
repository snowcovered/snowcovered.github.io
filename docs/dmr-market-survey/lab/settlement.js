import {mean,G,pdf,integrate} from './core.js'
const r=(key,label,value,min=0,max=100,step=1,show)=>({key,label,value,min,max,step,show})
const opt=(key,label,options,show)=>({key,label,value:options[0][0],options,show})
const dist=['a','dist'], pos=x=>Math.max(x,0)
const simple={timeline:['关市锁定净仓','观察实际需求','无再交易','按净差结清'],info:['净仓、费率及条件分布','需求与适用价格','关市后无可选动作'],initial:99,
 limits:'教学参数，略去与仓位无关的零售和固定项。所有价格外生，允许负价。'}
const price=[r('mu','价格均值 μ',50,-80,100),r('sig','价格半幅 σ',0,0,120),r('rho','量价联动 ρ',0,-1,1,.1)]
const pmath=String.raw`取 $P=\mu\pm\sigma$，给定 $D=d$ 时高价概率为 $(1+\rho(d-100)/a)/2$。半宽为零时取一半。$\rho$ 控制联动强度，边际高价概率恒为一半。`
function cond(p,d,f=x=>x){
 const w=p.a?(1+p.rho*(d-p.D)/p.a)/2:.5
 return w*f(p.mu+p.sig)+(1-w)*f(p.mu-p.sig)
}
const A1={...simple,title:'余缺同价',intuition:'每多买一单位，就少付一单位偏差价，或多卖一单位余量。两种情形的节省相同。',
 math:String.raw`$$C(q)=\mathbb E_T[P(D-q)]=\mathbb E_T[PD]-q\mu,\quad v_\delta=v=\mu.$$`+pmath,
 algorithm:'对高低价格按条件概率求和，再对需求积分。保留量价协方差。',
 theory:'理论推导 · 成本仿射，边际恒定。',shape:'所有仓位同高。均价改变整条线的高度，负均价对应负边际。',
 random:'只改需求半宽或价格半幅，均价不变。存在联动时成本截距可以变化。',params:[...price,...dist],
 solve(q,p){return {parts:{按实需计价:integrate(p,d=>d*cond(p,d)),持仓抵减:-q*p.mu},actions:{平均价格:p.mu},v:p.mu}}}
const A2={...A1,title:'损耗折算与独立调整',intuition:'固定损耗提高待覆盖的负荷。若场外合同独立限额，增仓并不挤占原有调仓机会。',
 timeline:['关市锁定净仓','依据预测判断价差','提交场外修正或冻结计划','实耗折算后同价结清'],
 info:['损耗、场外报价、额度','需求和偏差价','见到实际量前确定净调仓 y'],
 math:String.raw`$$C(q)=\min_{y\in I(q)}\{py+\mathbb E_T[P(D/(1-\ell)-q-y)]\}.$$
冻结时 $I=\{0\}$，独立时 $I=[-K,K]$。共享买入额度示例取 $I(q)=[0,\min(K,(100-q)_+)]$。`+pmath,
 algorithm:'比较 p 和 μ，前者更低就取上端，更高就取下端，相等取零。',
 theory:'独立调整与冻结计划均给出 A−μq。共享额度时若 μ>p，容量机会成本可令边际先降后升。',
 random:'固定折算只改变同价成本截距。价差变号会让调仓方向改变。',
 shape:'独立时边际水平。共享模式在 100−K 到 100 之间，每多买一手挤掉一手低价补买。',
 limits:'损耗与场外交易可分别开关。共享额度是教学反例。英国场外合同和日本损耗各取对应分支。',
 params:[opt('otc','调整集合',[['free','独立双向'],['none','冻结计划'],['cap','共享买入额度']]),r('loss','损耗率 ℓ（%）',0,0,20),...['K','p'].map((k,i)=>r(k,i?'场外价 p':'调仓深度 K',i?50:20,i?-80:0,i?100:40,1,p=>p.otc!=='none')),...price,...dist],
 markers:p=>p.otc==='cap'?[[100-p.K,'额度'],[100,'上限']]:[],aux:'净调仓量（单位）',
 solve(q,p){
 const y=p.otc==='none'?0:p.otc==='cap'?(p.p<p.mu?Math.min(p.K,pos(100-q)):0):Math.sign(p.mu-p.p)*p.K
 const cap=p.otc==='cap'&&p.mu>p.p
 const v=h=>cap&&h>100-p.K&&h<100?p.p:p.mu
 return {parts:{场外支出:y*p.p,偏差结算:integrate(p,d=>cond(p,d)*(d/(1-p.loss/100)-q-y))},actions:{场外净买:y},aux:y,...sides(v(q-1e-6),v(q+1e-6))}
 }}
const sides=(l,r)=>Math.abs(l-r)<1e-8?{v:r}:{limits:[l,r]}
const dual=[r('b','缺额价 b',80,-50,120),r('s','余量价 s',20,-80,80)]
const profile=p=>p.dist==='tri'&&p.a
const base={...simple,params:[...dual,...dist],markers:p=>[[p.D,'均值']],aux:p=>profile(p)?'需求密度（1/单位）':'需求概率质量',
 theory:p=>p.b===p.s?'价差为零，边际恒定。':p.b>p.s?'逐情景成本凸，期望保持凸性，边际弱递减。':'反向价差令缺口成本非凸，边际可能上升。',
 shape:'固定需求在 D 换价。价差越大，两端平台相离越远。',
 random:'常价时需求平移折点，取期望相当于用需求分布卷积。密度越高，边际变化越快。原子保留阶梯。'}
function dualSolve(q,p,kind){
 const fr=kind===1&&p.pricing==='fr', abs=kind===2
 const rates=d=>fr?[cond(p,d),p.k*cond(p,d,Math.abs)]:abs?[p.mu,p.f]:[(p.b+p.s)/2,(p.b-p.s)/2]
 const part=mean(p,d=>{
  const x=d-q,[mid,w]=rates(d)
  return abs?{同价结算:mid*x,绝对偏差费:w*Math.abs(x),按实耗收费:p.load*d}: {缺额支出:(mid+w)*pos(x),余量收入:-(mid-w)*pos(-x)}
 },[q])
 const v=left=>integrate(p,d=>{const [mid,w]=rates(d);return mid+((d>q||left&&d===q)?w:-w)},[q])
 return {parts:part,actions:{期望缺口:p.D-q},aux:profile(p)?pdf(p,q):integrate(p,d=>+(q===d)),...sides(v(true),v(false))}
}
const B1={...base,title:'缺额与盈余双价',intuition:'缺额时替代昂贵补购，盈余时只能按余量价卖出。两种状态的权重随仓位改变。',
 params:[opt('pricing','结算方式',[['base','常价'],['fr','法国调节价']]),...dual.map(o=>({...o,show:p=>p.pricing!=='fr'})),...[...price,r('k','月系数 k',.2,0,1,.05)].map(o=>({...o,show:p=>p.pricing==='fr'})),...dist],
 math:String.raw`$$C(q)=\mathbb E_T[bx_+-s(-x)_+],\quad v(q)=s+(b-s)G(q),\quad v'=-(b-s)f_D(q).$$
后两式限常价连续需求。法国分支取 $b=P+k|P|,\ s=P-k|P|$，用 $\mathbb E_T[s+(b-s)\mathbf1_{\{D>q\}}]$ 计算连续边际。`+pmath,
 algorithm:'在 D=q 处分开积分。负价仍按有符号金额入账。',theory:p=>p.pricing==='fr'?'k 非负，即使调节价为负，每个情景仍有 b≥s，边际弱递减。':base.theory(p),
 random:p=>p.pricing==='fr'?'价格只改各需求状态的权重与斜率。量价联动时不能分拆概率与平均价差。':base.random,
 solve:(q,p)=>dualSolve(q,p,1)}
const B2={...base,title:'同价另加绝对偏差费',intuition:'每消除一单位缺额既省偏差价又省费用。多出一单位时，出售余电也要交费。',
 math:String.raw`$$C(q)=\mathbb E_T[P x+f|x|+gD],\quad b=P+f,\quad s=P-f.$$`,
 algorithm:'同价交易与绝对偏差费分别入账。芬兰分支取 2026 年 12 月费率，g 对应原文实耗费。',theory:'f≥0 时等效价差 2f 非负，成本凸。f=0 时退化为同价。',
 params:[price[0],r('f','偏差费 f',1.15,0,30,.05),r('load','实耗费 g',.2,0,2,.05),...dist],
 limits:'示例单价固定。与 C1 双侧同构，只计一次偏差费。',solve:(q,p)=>dualSolve(q,p,2)}
const B3={...base,title:'合同补购与回售',intuition:'净仓先占用管输能力，实需揭晓后由合同补差。只要有可能超过额度，这个仓位就排除。',
 timeline:['枢纽关市','按合同足额提名','观测实需后自动补差','支付管输与合同净额'],
 info:['合同价格、提名和额度','实际用气','补差量由合同锁定'],
 params:[...dual,r('buyCap','补购额度',40,0,100),r('sellCap','回售额度',40,0,100),r('pipe','单位管输费',2,0,20),...dist],
 math:String.raw`$$C(q)=tq+\mathbb E_T[\Phi(y)],\qquad y=D-q\in[-K_s,K_b]\quad\text{a.s.}$$`,
 algorithm:'检验支撑端点。可行区间是 [100+a−Kᵦ, 100−a+Kₛ]，区间外无备用渠道。',
 markers:p=>[[100+p.a-p.buyCap,'补购界'],[100-p.a+p.sellCap,'回售界']],
 grid:()=>({money:'新西兰元',unit:'GJ'}),aux:'平均补购量（GJ）',
 shape:'可行段内边际整体减去单位管输费。区间外留空。',random:'需求支撑扩大同时压缩可行域。只有一个可行点时没有相邻一手。',
 solve(q,p){if(100+p.a-q>p.buyCap||q-100+p.a>p.sellCap)return null
 const u=integrate(p,d=>pos(d-q),[q]),w=u+q-100
 return {parts:{管输费:q*p.pipe,补购:p.b*u,回售:-p.s*w},actions:{平均补购:u,平均回售:w},aux:u}}}
export function fee(x,q,d,p,full){
 const z=p.side==='both'?Math.abs(x):pos(x)
 if(!full)return p.rate*pos(z-p.tau)
 return (p.edge==='ge'?z>=p.tau:z>p.tau)?p.rate*({qty:q,use:d}[p.basis]??z):0
}
function penalty(q,p,full){
 const t=p.tau, both=p.side==='both'
 const parts=mean(p,d=>({缺额支出:p.b*pos(d-q),余量收入:-p.s*pos(q-d),附加费:fee(d-q,q,d,p,full)}),[q,q+t,q-t])
 const out={parts,actions:{平均净缺口:p.D-q,触发概率:integrate(p,d=>{
 const z=both?Math.abs(d-q):pos(d-q);return +(full&&p.edge==='ge'?z>=t:z>t)},[q+t,q,q-t])}}
 if(full&&p.basis!=='dev')return out
 const v=(left)=>{
 const g=z=>G(p,z)+(left&&!profile(p)?integrate(p,d=>+(z===d)):0)
 return p.s+(p.b-p.s)*g(q)+p.rate*(g(q+t)-(both?1-g(q-t):0)+(full?t*(pdf(p,q+t)-(both?pdf(p,q-t):0)):0))
 }
 if(full&&t*p.rate>0&&!profile(p)&&integrate(p,d=>+(d===q+t||both&&d===q-t)))return {...out,jump:true}
 return {...out,...sides(v(true),v(false))}
}
const bothSide=opt('side','考核方向',[['one','只考核缺额'],['both','双侧对称']])
const rate=r('rate','费率 λ',20,0,60,.05)
const cp=[r('tau','免罚门槛 τ',20,0,50),rate,...dist,bothSide,opt('edge','全额触发',[['gt','严格大于 >'],['ge','达到即收 ≥']]),opt('basis','全额基数',[['dev','全部偏差'],['qty','全部合约量'],['use','全部实用量']]),...dual]
const C2={...simple,title:'超额计费',intuition:'缺口缩小一手，先省基础缺额价。超额制只减去超线部分，全额制还可能一次免掉整笔附加费。',
 initial:79,params:cp,info:['门槛、方向、费率和计费基数','最终需求','无后续调仓'],
 timeline:['关市持有 q','实需 D 揭晓','按缺口判定触发','基础结算加附加费'],
 math:String.raw`$$z=x_+\ \text{或}\ |x|,\quad C(q)=\mathbb E_T[\Phi(x)+F(x)].$$
$$F_2=\lambda(z-\tau)_+,\qquad F_3=\lambda B\,\mathbf1_{\{z>\tau\}},\quad B\in\{z,q,D\}.$$
默认单侧、全部偏差、严格大于。常价连续需求时，令 $G(z)=\Pr_T(D>z)$，
$$v_2=s+(b-s)G(q)+\lambda G(q+\tau),\qquad v_3=v_2+\lambda\tau f_D(q+\tau).$$
最后一项是跨线时整笔费用变化的贡献。改变基数、双侧或有原子时重新逐情景算费。`,
 algorithm:'按 q、q±τ 切分需求积分，原子逐点判等。合约或实用量基数只报一手差分。',markers:p=>[[100-p.tau,'缺额线'],[100,'均值'],...(p.side==='both'?[[100+p.tau,'盈余线']]:[])],
 theory:p=>p.b>=p.s?'超额计费连续且凸，边际弱递减。':'基础价差反向，需重新检查凸性。',
 shape:p=>`固定需求下，超额制在 q=${100-p.tau} 换斜率。全额制跨线时可能跳变。等于门槛时，全额制${p.edge==='ge'?'仍收费':'免收费'}。`,
 random:p=>`单侧全部偏差时，需求平移触发点。连续三角需求的额外峰值项位于 [${100-p.tau-p.a}, ${100-p.tau+p.a}]。两点分布可保留两个跳点。`,
 limits:'同一基础双价下的教学对照。澳洲案例的比例门槛、责任方向和实际交收量另算。',
 solve:(q,p)=>penalty(q,p,false)}
const C3={...C2,title:'触发后全额计费',theory:'全额计费存在反例。局部上升取决于跳幅、需求分布和网格，不能推及所有参数。',solve:(q,p)=>penalty(q,p,true)}
const C1={...C2,title:'无免罚带',params:[rate,bothSide,...dist,...dual],initial:99,intuition:'从第一单位缺额开始收费。改成双侧后，余量也会产生附加费。',
 math:String.raw`$$C(q)=\mathbb E_T[\Phi(x)+\lambda z],\quad z=x_+\ \text{或}\ |x|.$$`,
 algorithm:'在 D=q 处分段积分。双侧且 b=s 时与 B2 的偏差项等价。',
 markers:()=>[[100,'均值']],shape:'单侧把短缺平台抬高 λ，双侧还把盈余平台压低 λ。',random:base.random,
 limits:'芬兰采用单价加双侧绝对偏差费，直接见 B2。这里允许基础双价作对照。',
 solve:(q,p)=>penalty(q,{...p,tau:0},false)}
export const models={A1,A2,B1,B2,B3,C1,C2,C3}

// A/B experiments use normalized demand in lots. Convert *after* optimizing,
// leaving marginal prices per physical unit unchanged.
const units={'01':[.05,'MWh','英镑',['A2']],'02':[50,'kWh','日元',['A1','A2']],'03':[.025,'MWh','欧元',['B2','C1']],'04':[.025,'MWh','欧元',['B1']]}
export function withUnits(id,num){
 const def=units[num],m=models[id]
 if(!def?.[3].includes(id))return m
 const [step,unit,money]=def
 return {...m,physicalStep:step,initial:m.initial*step,
  grid:()=>({lo:30*step,hi:170*step,step,unit,money}),
  markers:p=>(m.markers?.(p)||[]).map(([x,l])=>[x*step,l]),
  aux:id==='A2'?'净调仓量（'+unit+'）':id==='C1'?null:p=>profile(p)?'需求密度（1/'+unit+'）':'需求概率质量',
  scenarios:`每手 ${step} ${unit}。计算以 100 手为需求中心，公式数量、需求半宽与深度用手表示，单价按${money}/${unit} 输入。成本按每手实量换算，横轴和动作显示实量。虚线固定需求，实线按分布取期望。`,
  solve(q,p){
    const z=m.solve(Math.round(q/step),p)
    for(const key in z.parts)z.parts[key]*=step
    for(const key in z.actions)if(['场外净买','平均净缺口','期望缺口'].includes(key))z.actions[key]*=step
    if(z.aux!=null)z.aux*=id==='A2'?step:profile(p)?1/step:1
    return z
  }}
}
