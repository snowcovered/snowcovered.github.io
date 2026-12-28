// Buyer-only summaries keyed by the survey's stable case IDs. The first link
// opens the principal experiment. Cross-links isolate parts of the same bill.
const tex = String.raw
export const profiles = {
  '01': {
    buyer:'无平衡机制指令、独立负责能源账户的售电商', lot:'0.05 MWh（半小时）',
    flow:'交割前 15 分钟关市 → 可通知场外合同量至交割开始 → 计量 → 能源账户同价结算',
    formula:tex`$C(q)=\inf_{z_B\in Z_B}\mathbb E_T[\widetilde K_B(z_B)-R(\widetilde D)+\widetilde V(\widetilde D-q-z_B)]$`,
    scope:'物理计划通常提前一小时冻结。场外净购须有对手且及时报送。两仓可用调整策略相同，量价可相关，系统价可为负。限额随仓收紧时需重算。',
    version:'GB 产品规格 2023-07-10，BSCP01 v32 §4.1，BSC T v47 §§4.3–4.10',
    models:{A2:'场外调整后余缺同价，仓位项可移出优化。',D2:'对照在计量前调整合同量。通用双价算例改变了结算假设。'}
  },
  '02': {
    buyer:'东京区内按普通供电点结算的售电商', lot:'50 kWh（半小时）',
    flow:'交割前一小时关市并冻结计划 → 输配电企业调节 → 计量折损 → 按半小时同价结差、按月汇总',
    formula:tex`$C(q)=\mathbb E_T[\widetilde P(\widetilde L/(1-\ell)-q)+N_B(\widetilde L)-R(\widetilde L)]$`,
    scope:'无再交易、调节指令和需求响应。固定损耗率只折算实耗。仅比较合规报送或未完全成交后可实现的仓位。',
    version:'JEPX 取引規程 2026-08-31 修订，第 62–70 条，东京电力 PG 约款 2026-11-01 实施',
    models:{A1:'补给与余电收购用同一偏差价。',A2:'需求按固定损耗率折算，网络费用随实耗变化。'}
  },
  '03': {
    buyer:'自担平衡责任、不提供调节服务的售电商', lot:'0.025 MWh（15 分钟）',
    flow:'交割开始时关市并截止双边合同首次报送 → 核对合同 → eSett 按区和时段结算',
    formula:tex`$x=\widetilde D-q$，$C(q)=\mathbb E_T[\widetilde Vx+f|x|+a\widetilde D-R(\widetilde D)]$`,
    scope:'无后续交易和自主移峰。偏差费每 MWh 1.15 欧元，实耗费每 MWh 0.20 欧元。只有前者改变边际，等效双价已含该笔偏差费。',
    version:'产品规格 2026-05-28，eSett 手册 v5.6 §§7.1.3、7.4，Fingrid 2026 年 12 月费表',
    models:{B2:'系统单价外另收偏差绝对量费。',C1:'同一费用从首单位双向计收，无免罚带。'}
  },
  '04': {
    buyer:'自行承担平衡责任的售电商', lot:'0.025 MWh（15 分钟）',
    flow:'本地交割开始时关市 → RTE 调节 → 按调节方向确定均价 → 组合净偏差双价结算',
    formula:tex`$x=\widetilde D-q$，$C(q)=\mathbb E_T[\widetilde P x+k|\widetilde P|\,|x|-R(\widetilde D)]$`,
    scope:'无平衡指令、后续转让与自主调节。月系数提前三个月确定且非负。允许负调节价和量价相关，价差与需求指示变量须联合取期望。',
    version:'西欧产品规格 2026-11-03，RTE 第 3 章 V02，2026-01-01，第 69–70 页',
    models:{B1:'调节均价加减月系数乘其绝对值形成双价，系数为零时退化为同价。'}
  },
  '05': {
    buyer:'德国同一控制区内可分档减载的工厂', lot:'0.025 MWh（15 分钟）',
    flow:'交割前 5 分钟关市 → 按已知预测安排减载 → 计量运行误差 → 平衡组结算',
    formula:tex`$C(q)=\min_{0\le u\le U,\;q+u=\widehat D}\{au+d(u-u_*)_++\mathbb E_T[\widetilde V\widetilde e_B+\widetilde r(\widetilde e_B)_+]\}$`,
    scope:'无新增场外对手或报送差错。区内计划可事后更正，模型按关市预测调平。两档产出损失属企业假设。运行误差随后揭晓，普通同价时缺额附加价差为零。',
    version:'西欧产品规格 2026-11-03，标准平衡组合同第 9 版，reBAP 方法 2023-11-01 版 §5',
    models:{E1:'预测平衡约束决定减载量。切换到德国变体可分离预测和运行误差。'}
  },
  '06': {
    buyer:'有平衡责任、可用交割后订单簿的售电商', lot:'0.025 MWh（15 分钟）',
    flow:'交割开始时关市 → 交割后订单簿开市 → 观察深度后整手调仓 → TenneT 结算余差',
    formula:tex`$C(q)=\mathbb E_T[\min_{n\in\widetilde I_B}\{\widetilde K_B(n)+\mathbb E_\tau[\Phi(\widetilde D-q-n\delta)-R(\widetilde D)]\}]$`,
    scope:'次日截止钟点在操作说明和产品规格间有分歧。假定只在预定时点交易一次，深度是含零整数区间，无整块或固定费，卖出取负。看到报价时最终实耗仍可未知。',
    version:'Nord Pool 操作说明及西欧产品规格 2026-11-03，TenneT 偏差定价手册 v6.0 §5 表 2',
    models:{D3:'观察信息后按逐档深度选净手数。',B1:'调整后的净偏差在状态 2 可分价，倒挂时修正。'}
  },
  '07': {
    buyer:'直接参加区域偏差结算的普通小买方，排除高可再生能源占比邦', lot:'1 MWh（小时合约）',
    flow:'18–19 时合约当日 15:30 关市 → RTM 实时拍卖 → 用实际成交更新计划 → 四个 15 分钟段结差',
    formula:tex`$\widetilde Y_{Bj}=\widetilde A_{Bj}y_{Bj}$，$\widetilde z_{Bj}=a_Bq/(1\,\mathrm h)+b_B\widetilde Y_{Bj}$。$C(q)=\inf_{y_B}\mathbb E_T[\tfrac14\sum_j((\widetilde P_j+g_B)\widetilde Y_{Bj}+\widetilde\Phi_{Bj}(\widetilde L_j-\widetilde z_{Bj},\widetilde z_{Bj}))-R(\widetilde L)]$`,
    scope:'只可同向追加，分段独立申报，全成或未成。计划在 0 与 400 MW 之间，计入网损的两市场网格对齐。部分成交、网格错位待核实。档宽取计划的 20% 与 40 MW 中较小者。',
    version:'IEX 规则第 21 版 B11，2097/2025 通知，CERC 2024 偏差规则第 6–8 条及勘误',
    models:{D4:'按实际拍卖结果重算总计划，再分档计费。',C4:'多取和少取按频率、基准价分两档。',C5:'分档宽度随成交后的计划变化。'}
  },
  '08': {
    buyer:'承担区际净偏差的进口公用事业组合', lot:'平台步长待核实，取一小时',
    flow:'交割前一小时关市 → 可能转入平衡市场 → 调本地备用 → 计量后带内还电、带外现金结算',
    formula:tex`$C(q)=\inf_{0\le y\le b_B}\mathbb E_T[K_B(y)+\Phi(\widetilde D-q-y)]$。$\Phi(d)=\widetilde u[d]_{-\tau}^{\tau}+\widetilde V^-(d-\tau)_+-\widetilde V^+(-d-\tau)_+$`,
    scope:'假定无平衡激活。按指南首 25 MW 在相似时段以电量返还，带内留有机会成本。门槛是否沿用、实际分摊与还电价值是否落在两侧现金价之间均待核实。',
    version:'SAPP 新成员指南第 16 页，2026 年 2 月与 6 月市场报告',
    models:{E1:'事前备用会改变进入返还带的净差。',C4:'内外分段计价，带内用还电机会成本定价。'}
  },
  '09': {
    buyer:'以 NBP 气权供气的供气商', lot:'1,000 therm，最小委托 4 手',
    flow:'气日次日 02:35 关市 → 03:00 前场外匹配申报 → 05:00 气日结束 → 净偏差清算',
    formula:tex`$C(q)=\min_{-\widetilde b_B\le y\le\widetilde a_B}\mathbb E_T[\widetilde P^a y_+-\widetilde P^b(-y)_++\widetilde L(\widetilde D-q-y)+\widetilde K_B]$`,
    scope:'物理提名已锁定。场外报价及可执行深度可见，按双向容量选净购气量。两层买价均不低于卖价，深度为零时直接清算。',
    version:'ICE 合约 43396041，UNC v6.19 C§5.2、F§§1.2、2.3、3–4',
    models:{D2:'需求揭晓前可在有限深度内双向修正。',B1:'剩余气日净差按管网边际买卖价清算。'}
  },
  '10': {
    buyer:'服务小时计量工业用户的平衡组', lot:'1 MWh（末小时）',
    flow:'02:00 关市 → 逐小时双边修正，末小时 04:29 截止 → 核对累计超限 → 气日双价结算',
    formula:tex`$\widetilde X_r=\sum_{\ell\le r}(\widetilde d_{B\ell}-y_\ell)-q\mathbf1_{\{r=H\}}$。$C(q)=\min_{y\in\mathcal A_B}\mathbb E_T[\sum_r\widetilde F_{Br}(y_r)+\widetilde K_B+\widetilde f\sum_r(|\widetilde X_r|-\widetilde b_B)_++\widetilde V^-(\widetilde X_H)_+-\widetilde V^+(-\widetilde X_H)_+]$`,
    scope:'工业计量日量 7.5% 的容差仅抵小时累计超限。第一顺位产品双向调用并产生成本时才收附加费。双边修正限当时可得的整数 kWh，过期取零。',
    version:'EEX 0076a、0107a，THE 平衡组合同 2024-10-01 版 §§9–10、14',
    models:{THE:'联合计算小时超限与日净差。',C2:'只对超容差部分收费。',C5:'逐时累计，容差随计量日量变化。',B1:'日终净额双价不抵容差。',D2:'可在计量前修正未来小时。'}
  },
  '11': {
    buyer:'NaTran 辖区、订阅 ALIZES 的终端供气商', lot:'1 MWh（气日）',
    flow:'月末气日次日 02:00 关市 → 03:00 前仍可改提名 → 判定服务适用资格 → 日结或重算月结',
    formula:tex`$x=\widetilde D-q-y$，$\widetilde M(x)=(R+x)(H+\widetilde P|x|)/(A+|x|)$。$C(q)=\min_{y\in\widetilde Y_B}\mathbb E_T[\widetilde F_B(y)+\widetilde I\widetilde M(x)+(1-\widetilde I)(\widetilde L(x)+\widetilde M(0))+\widetilde K_B]$`,
    scope:'适用日且无管网干预时重算历史净缺额、绝对量及加权金额，分母为零取零。非适用日仍清算既往月内净额。原文反例假定无场外对手。',
    version:'EEX 0076a、0107a，NaTran 合同 D2 2024 年 4 月版第 11–14、17 条',
    models:{C6:'新增偏差同时改动全月净额和计价权重。',B1:'普通日结按缺额与盈余双价。'}
  },
  '12': {
    buyer:'净额后仅一笔配对交割义务的工业用气商', lot:'100 GJ',
    flow:'交割日前一天 13:00 关市 → 可另做非净额交易 → 安排运输并申报交收 → 按配对和责任结算',
    formula:tex`$e=\widetilde Q-q$，$\widetilde J_B=\widetilde P(e+0.25\widetilde r_B|e|\mathbf1_{\{|e|\ge0.05q\}})$。$C(q)=\inf_{y\in Y_B}\mathbb E_T[K_B(y)+A_B(\widetilde Q,y)+\widetilde J_B]$`,
    scope:'本方有责、对方有责、无责依次取 1、−1、0。多笔需分别判定。原文反例无后续深度，本方收气故障发生在调仓结束后，交收 3,800 GJ，运力至少 4,100 GJ。',
    version:'AEMO 交易协议 v17.1，2026-08-21，结算方法 v5.3，2022-10-06，§3.1 及表 1',
    models:{AU:'按原文故障情景复算单笔结算。',C3:'达到门槛即按全部偏差计附加款。',C5:'配对合同量同时决定偏差和 5% 门槛。'}
  },
  '13': {
    buyer:'Maui 管道南区枢纽的燃气零售商', lot:'1 GJ',
    flow:'当地 17:30 关市 → 管输确认 → 日终核对净提名 → 合同补购或回售 → 次月出账',
    formula:tex`$y=\widetilde D-q$，$C(q)=\mathbb E_T[\tau_Bq+\widetilde K_B+\widetilde a_B y_+-\widetilde b_B(-y)_+]$，$-\bar y_B^-\le y\le\bar y_B^+$`,
    scope:'获批提名等于净购，平台违约补差为零。终端余缺由另签的商业合同自动补购或回售，管输和双向合同额度均须满足，超限仓位排除。',
    version:'核心规则 v8.1，天然气补充规则 v9.0 自 2025-09-01 起，§§8–9、附表 2',
    models:{B3:'按最终量差调用有额度的合同，另付管输费。'}
  },
  '14': {
    buyer:'已落实管容、无关联头寸交换安排的供气商', lot:'10,000 MMBtu（月合约）',
    flow:'通常交割月首日前第三个营业日停盘 → 当日 17 时前可关联交换 → 逐日交付、购售和注采 → 实量调款',
    formula:tex`$C(q)=\inf_{y_B}\mathbb E_T[\widetilde P(\sum_j\widetilde Q_j(q)-q)+\sum_j(\widetilde K_{Bj}(z_j,I_j)-R_j(\widetilde D_j))]$。$I_j-I_{j-1}=\widetilde Q_j(q)+z_j-\widetilde D_j$`,
    scope:'月实交量允许上下浮动 2%，只补实量差。逐日按可见信息交易，库容、注采速率、管输有界，首末库存固定。两期算例压缩了月内逐日路径。',
    version:'NYMEX 第 220 章 §§220102–107，CME Globex NG',
    models:{E3:'月度仓位通过逐日到气影响共同库存决策。',D1:'对照当天已知缺口后的补购环节，完整问题还允许售余和跨期调度。'}
  },
  '15': {
    buyer:'具备交割资格的一次性交割焦化厂', lot:'60 吨（JM2611，按水分折算）',
    flow:'交割月第 10 个交易日收盘 → 卖方交仓单 → 买方报意向、配对 → 交收并补购或转售',
    formula:tex`$C(q)=\min_u\mathbb E_T[\sum_j\widetilde g_{Bj}\widetilde x_j(q,u)+R(\widetilde D-q;\widetilde a_B,\widetilde b_B)]$，$\sum_j\widetilde x_j=q$`,
    scope:'至多报两个库点意向，按意向及平均持仓时间等分配。盯市与名义货款已合并。缺逐仓配对数据，增仓是否改变原有分配待核实，两种模拟分配均属假设。',
    version:'大商所〔2025〕6 号，自 JM2604 起适用，交割办法〔2026〕64 号，焦煤细则转载核读版',
    models:{E4:'配库变化可能引起旧仓运费跳变。',B1:'单独核对补购、转售余缺项。'}
  },
  '16': {
    buyer:'通过物流合同锁定接收净费的钢厂', lot:'100 吨（J2611）',
    flow:'交割月第 10 个交易日收盘 → 提交仓单并配对 → 交收 → 视高炉需求补购、留用或转售',
    formula:tex`$X=(q-\widetilde D)_+$，$C(q)=gq+\mathbb E_T[a(\widetilde D-q)_+-v\min(X,K)-b(X-K)_+]$`,
    scope:'库点意向不改变接收净费，已含运费、交割费和差价。补购价高于扣仓储后的留用价值，留用价值又高于转售价，余缺可及时处理。',
    version:'大商所〔2025〕6、26 号，自 J2604 起适用，交割办法〔2026〕64 号，焦炭细则转载核读版',
    models:{E2:'容量限制使新增焦炭从留用切换到转售。'}
  },
  '17': {
    buyer:'具备船板交割资格的电厂', lot:'100 吨，交割须 200 手一批（20,000 吨）',
    flow:'交割月第 5 个交易日收盘 → 集中配对 → 最迟交割月末船板交货 → 热值调款及现货补差',
    formula:tex`$\widetilde A=\operatorname{round}(P\widetilde H/5000,2)-P$，$C(q)=\mathbb E_T[(f_B+\widetilde A)q+R_B(\widetilde D-q\widetilde H/5000)]$，$q\in20000\mathbb Z_{\ge0}$`,
    scope:'ZC 2712 普通投机仓交割月单边上限一批，实际成交深度待核实。相邻一手不能交割，价值无定义。多批比较另假定足额套保额度、同港同质且无溢短。',
    version:'郑商所动力煤细则〔2025〕122 号，交割办法〔2024〕158 号，〔2026〕189 号转载',
    models:{E4:'整批可行域与热值折算分别处理，不能拿整批差分填补逐手空白。'}
  },
  '18': {
    buyer:'接收认证生豆的烘焙厂', lot:'100 袋，每袋 60 公斤（ICF）',
    flow:'2026-11-27 常规盘收市 → 假设 11 月 30 日观察报价并最后调仓 → 12 月交货通知、分货 → 付款并处理余缺',
    formula:tex`$C(q)=\mathbb E_T\min_{x\in X_B}\{\widetilde K_U(x-q)+\mathbb E_U[(g_B+\widetilde\Delta)x+\widetilde K_D(\widetilde D-x)]\}$，$X_B=100\{0,\ldots,L_B\}$`,
    scope:'交易与通知窗口重叠。假设在首个通知日前仅再调整一次，认证批次同质同库、汇率固定、双向报价可足量成交。证龄、筛号与运费调整按袋计一次。',
    version:'B3 2026 年交割日历，交易手册 2026-07-01，ICF 合约第 1–5、9 条',
    models:{D3:'见期货报价后整手调整，原文取限额内足量成交。',B1:'调整后的实物余缺按现货两价处理。'}
  },
  '19': {
    buyer:'直接入市工厂，固定月内其他净仓，仅改变一个小时', lot:'按交易公告的申报单位，原文未定数值',
    flow:'月末最后一场滚撮关市 → 日前、按需日内及实时调度 → 参考点结差价 → 按月回收并自返',
    formula:tex`$C(q)=\inf_{\rho_B}\mathbb E_T[\widetilde E_B+\widetilde F_B-\theta\widetilde U_*(q-h^0)+(1-\widetilde w)H_B(M_B+q)]$。$H_B(z)=[-\gamma\widetilde d]_+(z-u_B\widetilde Q_B)_++[\gamma\widetilde d]_+(l_B\widetilde Q_B-z)_+$`,
    scope:'单列差价结算。两侧系数来自同一省级价差和回收系数。固定价比例按 2027 年通知为 50%。后续申报与仓位分离，月结算量、分摊份额及省级价差外生，另设的市场力回收未触发。',
    version:'山东 2026 年 4 月版规则 §§4.3–4.5、14.3、14.10.4、14.10.6，2027 年通知第二条',
    models:{SD:'分别计算参考点差价与扣除自返的月度回收。',C5:'将新增净仓并入其他月内净仓后才判定门槛。',A1:'固定价比例乘小时参考点价形成仿射项。'}
  }
}
