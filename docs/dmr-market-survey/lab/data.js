export const cases=[
 {
  "title": "大不列颠的 Nord Pool 电力日内连续交易市场",
  "kind": "电力",
  "region": "大不列颠",
  "market": "Nord Pool 日内连续",
  "stage": "场外报量后，账户余缺同价",
  "buy": "满足·恒定",
  "note": "电价决定水平。负荷、风况只改截距，没有折点可平滑",
  "id": "gb-power",
  "num": "01",
  "group": "power",
  "url": "gb-power.html",
  "status": "holds",
  "source": "https://github.com/snowcovered/dmr-market-survey/blob/main/%E5%A4%A7%E4%B8%8D%E5%88%97%E9%A2%A0%E7%9A%84%20Nord%20Pool%20%E7%94%B5%E5%8A%9B%E6%97%A5%E5%86%85%E8%BF%9E%E7%BB%AD%E4%BA%A4%E6%98%93%E5%B8%82%E5%9C%BA.md",
  "links": [
   [
    "GB 产品规格，2023-07-10，§§2.1、2.4",
    "https://www.nordpoolgroup.com/4ab576/globalassets/download-center/rules-and-regulations/product-specifications-gb-market.pdf#page=8"
   ],
   [
    "BSCP01 v32 §4.1",
    "https://bscdocs.elexon.co.uk/bsc-module/bsc-procedures/bscp-01-overview-of-trading-arrangements/v-32-0/id-6ae0cfbbb3e41ce613a92e74"
   ],
   [
    "价格优先、同价时间优先，成交前可撤改",
    "https://www.nordpoolgroup.com/4a813e/globalassets/download-center/rules-and-regulations/intraday-market-regulations-september-30.pdf#page=3"
   ],
   [
    "2026 年 GB 费表 §1.4",
    "https://www.nordpoolgroup.com/4a7ad8/globalassets/trading-and-services/nord-pool-fee-schedule-2026-gb-market.pdf#page=4"
   ],
   [
    "BSC T v47 §§4.3–4.10",
    "https://bscdocs.elexon.co.uk/bsc-module/bsc/bsc-section-t-settlement-and-trading-charges"
   ]
  ]
 },
 {
  "title": "日本东京供电区的 JEPX 电力时间前市场",
  "kind": "电力",
  "region": "日本东京供电区",
  "market": "JEPX 时间前",
  "stage": "冻结计划后半小时同价结算",
  "buy": "满足·恒定",
  "note": "负荷与风况可和价格相关，固定损耗率不产生折点",
  "id": "jp-power",
  "num": "02",
  "group": "power",
  "url": "jp-power.html",
  "status": "holds",
  "source": "https://github.com/snowcovered/dmr-market-survey/blob/main/%E6%97%A5%E6%9C%AC%E4%B8%9C%E4%BA%AC%E4%BE%9B%E7%94%B5%E5%8C%BA%E7%9A%84%20JEPX%20%E7%94%B5%E5%8A%9B%E6%97%B6%E9%97%B4%E5%89%8D%E5%B8%82%E5%9C%BA.md",
  "links": [
   [
    "JEPX《取引規程》2026-08-31 修订，第 62–70 条",
    "https://www.jepx.jp/electricpower/outline/pdf/tr_rules.pdf#page=16"
   ],
   [
    "OCCTO 2025 年 7 月说明，第 56 页",
    "https://www.occto.or.jp/assets/oshirase/sonotaoshirase/2016/files/negawatt_setsumeikaisiryou_202507.pdf#page=56"
   ],
   [
    "东京电力 PG 2026-11-01 实施约款，第 23、24、31、32 条及别表 7",
    "https://www.tepco.co.jp/pg/consignment/notification/pdf/takusou_yakkan20260911.pdf#page=90"
   ],
   [
    "OCCTO 计划要求",
    "https://www.occto.or.jp/news/occtosystem2_oshirase_2017_170614_tekisei_teishutsu.html"
   ]
  ]
 },
 {
  "title": "芬兰的 Nord Pool 电力日内连续交易市场",
  "kind": "电力",
  "region": "芬兰",
  "market": "Nord Pool 日内连续",
  "stage": "单价另加绝对偏差费",
  "buy": "满足·严格性待核实",
  "note": "实耗与实发移动零偏差点，零风出力的概率质量可留下折点",
  "id": "fi-power",
  "num": "03",
  "group": "power",
  "url": "fi-power.html",
  "status": "holds",
  "source": "https://github.com/snowcovered/dmr-market-survey/blob/main/%E8%8A%AC%E5%85%B0%E7%9A%84%20Nord%20Pool%20%E7%94%B5%E5%8A%9B%E6%97%A5%E5%86%85%E8%BF%9E%E7%BB%AD%E4%BA%A4%E6%98%93%E5%B8%82%E5%9C%BA.md",
  "links": [
   [
    "产品规格，2026-05-28，§§3.1–3.2",
    "https://www.nordpoolgroup.com/49bf28/globalassets/download-center/rules-and-regulations/b.3.1-product-specifications-nordic-and-baltic-valid-from-28.05.2026.pdf#page=6"
   ],
   [
    "eSett 手册 v5.6，第 53 页",
    "https://www.esett.com/app/uploads/2026/11/NBS-Handbook-v5.6.pdf#page=53"
   ],
   [
    "价格优先、同价时间优先，成交前可撤改",
    "https://www.nordpoolgroup.com/4a813e/globalassets/download-center/rules-and-regulations/intraday-market-regulations-september-30.pdf#page=3"
   ],
   [
    "手册 §§7.1.3、7.4.1–2",
    "https://www.esett.com/app/uploads/2026/11/NBS-Handbook-v5.6.pdf#page=79"
   ],
   [
    "Fingrid 2026 年 12 月费表",
    "https://www.fingrid.fi/en/electricity-market/balance-service/fees/"
   ]
  ]
 },
 {
  "title": "法国的 Nord Pool 电力日内连续交易市场",
  "kind": "电力",
  "region": "法国",
  "market": "Nord Pool 日内连续",
  "stage": "调节均价与月系数形成双价",
  "buy": "满足·严格性待核实",
  "note": "量差决定折点，价格改变跳幅。连续量差有助于平滑",
  "id": "fr-power",
  "num": "04",
  "group": "power",
  "url": "fr-power.html",
  "status": "holds",
  "source": "https://github.com/snowcovered/dmr-market-survey/blob/main/%E6%B3%95%E5%9B%BD%E7%9A%84%20Nord%20Pool%20%E7%94%B5%E5%8A%9B%E6%97%A5%E5%86%85%E8%BF%9E%E7%BB%AD%E4%BA%A4%E6%98%93%E5%B8%82%E5%9C%BA.md",
  "links": [
   [
    "Nord Pool 西欧产品规格，2026-11-03，§§3.1–3.3",
    "https://www.nordpoolgroup.com/4ada0b/globalassets/download-center/rules-and-regulations/b.3.2-product-specifications-wce.pdf#page=6"
   ],
   [
    "RTE 时段变更公告",
    "https://www.services-rte.com/en/news/br-party-system-transition-to-the-15-minute-imbalance-settlement.html"
   ],
   [
    "价格优先、同价时间优先，成交前可撤改",
    "https://www.nordpoolgroup.com/4a813e/globalassets/download-center/rules-and-regulations/intraday-market-regulations-september-30.pdf#page=3"
   ],
   [
    "RTE 规则第 3 章 V02，2026-01-01，第 69–70 页",
    "https://www.services-rte.com/files/live//sites/services-rte/files/documentsLibrary/RM-3-BALANCE_RESPONSIBLE_PARTY-V02-20260101_8134_en#page=70"
   ],
   [
    "月系数规则，2023 年起",
    "https://www.services-rte.com/en/learn-more-about-our-services/becoming-a-balance-responsible-party/Imbalance-settlement-price.html"
   ]
  ]
 },
 {
  "title": "德国的 Nord Pool 电力日内连续交易市场",
  "kind": "电力",
  "region": "德国",
  "market": "Nord Pool 日内连续",
  "stage": "工厂两档减载，在线机组二次成本",
  "buy": "满足·部分区间严格变化",
  "note": "固定预测后，运行误差不移动换档点。严格性来自企业成本假设",
  "id": "de-power",
  "num": "05",
  "group": "power",
  "url": "de-power.html",
  "status": "holds",
  "source": "https://github.com/snowcovered/dmr-market-survey/blob/main/%E5%BE%B7%E5%9B%BD%E7%9A%84%20Nord%20Pool%20%E7%94%B5%E5%8A%9B%E6%97%A5%E5%86%85%E8%BF%9E%E7%BB%AD%E4%BA%A4%E6%98%93%E5%B8%82%E5%9C%BA.md",
  "links": [
   [
    "Nord Pool 西欧产品规格，2026-11-03，§§3.1–3.3",
    "https://www.nordpoolgroup.com/4ada0b/globalassets/download-center/rules-and-regulations/b.3.2-product-specifications-wce.pdf#page=6"
   ],
   [
    "标准平衡组合同第 9 版 §§5.1–2、附件 3 §1.5",
    "https://www.bundesnetzagentur.de/DE/Beschlusskammern/1_GZ/BK6-GZ/2023/BK6-23-102/BK6_23_102_bkv_kons_lesefassung.pdf?__blob=publicationFile&v=4#page=29"
   ],
   [
    "价格优先、同价时间优先，成交前可撤改",
    "https://www.nordpoolgroup.com/4a813e/globalassets/download-center/rules-and-regulations/intraday-market-regulations-september-30.pdf#page=3"
   ],
   [
    "四家输电商 reBAP 方法 §5，2023-11-01 版",
    "https://www.netztransparenz.de/xspproxy/api/staticfiles/ntp-relaunch/dokumente/regelenergie/ausgleichsenergiepreis/model_description_of_the_rebap_calculation_since_01.11.2023.pdf#page=11"
   ]
  ]
 },
 {
  "title": "荷兰的 Nord Pool 电力日内连续交易市场",
  "kind": "电力",
  "region": "荷兰",
  "market": "Nord Pool 日内连续",
  "stage": "交割后订单簿再调仓，再结净差",
  "buy": "满足·严格性待核实",
  "note": "可成交深度和计量误差改变折点，整手阶梯可能保留",
  "id": "nl-power",
  "num": "06",
  "group": "power",
  "url": "nl-power.html",
  "status": "holds",
  "source": "https://github.com/snowcovered/dmr-market-survey/blob/main/%E8%8D%B7%E5%85%B0%E7%9A%84%20Nord%20Pool%20%E7%94%B5%E5%8A%9B%E6%97%A5%E5%86%85%E8%BF%9E%E7%BB%AD%E4%BA%A4%E6%98%93%E5%B8%82%E5%9C%BA.md",
  "links": [
   [
    "交易所操作说明",
    "https://support.nordpoolgroup.com/support/solutions/articles/8000130777-post-delivery-market"
   ],
   [
    "Nord Pool 西欧产品规格，2026-11-03，§§3.1–3.3",
    "https://www.nordpoolgroup.com/4ada0b/globalassets/download-center/rules-and-regulations/b.3.2-product-specifications-wce.pdf#page=6"
   ],
   [
    "价格优先、同价时间优先，成交前可撤改",
    "https://www.nordpoolgroup.com/4a813e/globalassets/download-center/rules-and-regulations/intraday-market-regulations-september-30.pdf#page=3"
   ],
   [
    "TenneT 偏差定价手册 v6.0，§5 表 2",
    "https://netztransparenz.tennet.eu/fileadmin/user_upload/SO_NL/Imbalance_pricing_system.pdf#page=13"
   ]
  ]
 },
 {
  "title": "印度的 IEX 区域日内电力连续交易市场",
  "kind": "电力",
  "region": "印度",
  "market": "IEX 区域日内",
  "stage": "再进实时拍卖，按计划分档考核",
  "buy": "满足·严格性待核实",
  "note": "负荷、来水移动档界，频率影响斜率。证明限步长对齐及全成或未成",
  "id": "in-power",
  "num": "07",
  "group": "power",
  "url": "in-power.html",
  "status": "holds",
  "source": "https://github.com/snowcovered/dmr-market-survey/blob/main/%E5%8D%B0%E5%BA%A6%E7%9A%84%20IEX%20%E5%8C%BA%E5%9F%9F%E6%97%A5%E5%86%85%E7%94%B5%E5%8A%9B%E8%BF%9E%E7%BB%AD%E4%BA%A4%E6%98%93%E5%B8%82%E5%9C%BA.md",
  "links": [
   [
    "价格优先、同价时间优先",
    "https://www.cercind.gov.in/2025/ROP/277%20MP%202024%20copy%20of%20petition.pdf#page=140"
   ],
   [
    "实时市场 RTM 双边密封拍卖",
    "https://www.iexindia.com/products/real-time-market"
   ],
   [
    "CERC 8/SM/2024 第 47 段",
    "https://cercind.gov.in/2025/orders/8-SM-2024.pdf#page=14"
   ],
   [
    "IEX 2097/2025 通知第 1 项及附件一，2025-05-06 起",
    "https://cdnbbsr.s3waas.gov.in/s3cf05968255451bdefe3c5bc64d550517/uploads/2025/07/202507041896579448.pdf#page=36"
   ],
   [
    "IEX 规则第 21 版附件 B11 第 4–18、30–35 项，时限按上引通知更新",
    "https://www.cercind.gov.in/2025/ROP/277%20MP%202024%20copy%20of%20petition.pdf#page=142"
   ],
   [
    "CERC 2024 偏差规则第 3(y)、6–8 条",
    "https://cercind.gov.in/regulations/192-GAZ.pdf#page=14"
   ],
   [
    "勘误后第 8(2)、8(7) 条",
    "https://cercind.gov.in/regulations/192-ERRATA.pdf#page=2"
   ],
   [
    "监管解释第 35、65–66 页",
    "https://cercind.gov.in/Regulations/SOR192.pdf#page=65"
   ],
   [
    "多笔交易加权参考价",
    "https://cercind.gov.in/regulations/208-third-amendment-for.pdf#page=7"
   ]
  ]
 },
 {
  "title": "南部非洲的 SAPP 跨境电力日内连续交易市场",
  "kind": "电力",
  "region": "南部非洲",
  "market": "SAPP 跨境日内",
  "stage": "平衡市场及控制区间偏差返还",
  "buy": "待核实",
  "note": "区域净差移动返还边界，未来还电价值与现金结算价次序未知",
  "id": "sapp-power",
  "num": "08",
  "group": "power",
  "url": "sapp-power.html",
  "status": "pending",
  "source": "https://github.com/snowcovered/dmr-market-survey/blob/main/%E5%8D%97%E9%83%A8%E9%9D%9E%E6%B4%B2%E7%9A%84%20SAPP%20%E8%B7%A8%E5%A2%83%E7%94%B5%E5%8A%9B%E6%97%A5%E5%86%85%E8%BF%9E%E7%BB%AD%E4%BA%A4%E6%98%93%E5%B8%82%E5%9C%BA.md",
  "links": [
   [
    "SAPP 市场概览，IDM 及实施分工",
    "https://sapp.co.zw/market-overview-0"
   ],
   [
    "2026 年 6 月市场报告，第 3 页",
    "https://sapp.co.zw/sites/default/files/SAPP%20Market%20Performance%20Report%20-%20June%202026.pdf#page=3"
   ],
   [
    "SAPP 新成员指南，第 16 页",
    "https://www.sapp.co.zw/sites/default/files/SAPP%20New%20Entrant%20Guideline.pdf#page=16"
   ],
   [
    "2026 年 2 月报告，第 3 页",
    "https://www.sapp.co.zw/sites/default/files/R02-SAPP%20MONTHLY%20REPORT%20FEBRUARY%202026.pdf#page=3"
   ]
  ]
 },
 {
  "title": "大不列颠的 ICE Endex NBP 天然气 OCM 连续交易市场",
  "kind": "天然气",
  "region": "大不列颠",
  "market": "ICE Endex NBP OCM",
  "stage": "场外修正后，按气日双价清算",
  "buy": "满足·严格性待核实",
  "note": "用气和供气误差能分散折点，报价随机不必然平滑",
  "id": "gb-gas",
  "num": "09",
  "group": "gas",
  "url": "gb-gas.html",
  "status": "holds",
  "source": "https://github.com/snowcovered/dmr-market-survey/blob/main/%E5%A4%A7%E4%B8%8D%E5%88%97%E9%A2%A0%E7%9A%84%20ICE%20Endex%20NBP%20%E5%A4%A9%E7%84%B6%E6%B0%94%20OCM%20%E8%BF%9E%E7%BB%AD%E4%BA%A4%E6%98%93%E5%B8%82%E5%9C%BA.md",
  "links": [
   [
    "ICE 合约 43396041",
    "https://www.ice.com/products/43396041/UK-OCM-Gas-Spot/specs"
   ],
   [
    "05:00 至次日 05:00 的气日",
    "https://www.nationalgas.com/sites/default/files/documents/End%20to%20End%20Balancing%20Guide%20Oct%2023.pdf#page=7"
   ],
   [
    "National Gas",
    "https://www.nationalgas.com/our-businesses/day-commodity-market"
   ],
   [
    "UNC v6.19 C§5.2",
    "https://www.gasgovernance.co.uk/sites/default/files/related-files/2025-09/5%20TPD%20Section%20C%20-%20Nominations.pdf#page=13"
   ],
   [
    "UNC v6.19 F§§1.2、2.3、3–4",
    "https://www.gasgovernance.co.uk/sites/default/files/related-files/2025-09/8%20TPD%20Section%20F%20-%20System%20Clearing%2C%20Balancing%20Charges%20and%20Neutrality.pdf#page=2"
   ]
  ]
 },
 {
  "title": "德国的 EEX THE 天然气小时连续交易市场",
  "kind": "天然气",
  "region": "德国",
  "market": "EEX THE 小时",
  "stage": "逐时累计超限费叠加气日双价",
  "buy": "满足·严格性待核实",
  "note": "工业用量同时影响缺口和容差，锁定进口量可留下折点",
  "id": "de-gas",
  "num": "10",
  "group": "gas",
  "url": "de-gas.html",
  "status": "holds",
  "source": "https://github.com/snowcovered/dmr-market-survey/blob/main/%E5%BE%B7%E5%9B%BD%E7%9A%84%20EEX%20THE%20%E5%A4%A9%E7%84%B6%E6%B0%94%E5%B0%8F%E6%97%B6%E8%BF%9E%E7%BB%AD%E4%BA%A4%E6%98%93%E5%B8%82%E5%9C%BA.md",
  "links": [
   [
    "交易细则 0076a §§17、33–34",
    "https://www.eex.com/fileadmin/EEX/Downloads/Rules/Trading_Conditions/20261218_EEX_Trading_Conditions_0076a_E_FINAL.pdf#page=25"
   ],
   [
    "THE 普通小时合约 0107a §§1.2.1–1.2.6",
    "https://www.eex.com/fileadmin/EEX/Downloads/Rules/Contract_Specifications/20261218_EEX_Contract_Spezifications_0107a_E_FINAL.pdf#page=16"
   ],
   [
    "THE 平衡组合同 2024-10-01 版 §§9–10、14",
    "https://www.tradinghub.eu/Portals/0/DLC%20-%20Vertragsbedingungen%20BKV/240701_THE_Terms%20and%20Conditions%20Balancing%20Group%20Contract.pdf?ver=CQsBBIrU2cAMkDVccJzX0g%3D%3D#page=11"
   ],
   [
    "日终偏差价",
    "https://tradinghub.eu/en-gb/Publications/Prices/Imbalance-Prices"
   ],
   [
    "逐时累计偏差",
    "https://tradinghub.eu/de-de/Ver%C3%B6ffentlichungen/Preise/Flexibilit%C3%A4tskostenbeitrag"
   ]
  ]
 },
 {
  "title": "法国的 EEX PEG 天然气日内连续交易市场",
  "kind": "天然气",
  "region": "法国",
  "market": "EEX PEG 日内",
  "stage": "买方订阅 ALIZES，卖方普通日结",
  "buy": "不满足",
  "note": "月结权重随偏差变，平滑未必恢复凸性。普通买方日结可保凸",
  "id": "fr-gas",
  "num": "11",
  "group": "gas",
  "url": "fr-gas.html",
  "status": "counter",
  "source": "https://github.com/snowcovered/dmr-market-survey/blob/main/%E6%B3%95%E5%9B%BD%E7%9A%84%20EEX%20PEG%20%E5%A4%A9%E7%84%B6%E6%B0%94%E6%97%A5%E5%86%85%E8%BF%9E%E7%BB%AD%E4%BA%A4%E6%98%93%E5%B8%82%E5%9C%BA.md",
  "links": [
   [
    "交易细则 0076a §§17、33–34",
    "https://www.eex.com/fileadmin/EEX/Downloads/Rules/Trading_Conditions/20261218_EEX_Trading_Conditions_0076a_E_FINAL.pdf#page=25"
   ],
   [
    "PEG 1 MWh/d 日内合约 0107a §§1.2.1–1.2.6",
    "https://www.eex.com/fileadmin/EEX/Downloads/Rules/Contract_Specifications/20261218_EEX_Contract_Spezifications_0107a_E_FINAL.pdf#page=13"
   ],
   [
    "03:00 前变更提名",
    "https://www.natrangroupe.com/sites/default/files/no/nominations-programmations-natran.pdf#page=5"
   ],
   [
    "NaTran 合同 D2，2024 年 4 月版，第 11–14、17 条",
    "https://www.natrangroupe.com/sites/default/files/se/section-d2-peg-equilibrage-20250723.pdf#page=10"
   ],
   [
    "服务说明第 4–5 页",
    "https://www.natrangroupe.com/sites/default/files/ba/balancing-and-alizes-service-natran.pdf#page=4"
   ]
  ]
 },
 {
  "title": "澳大利亚东部的 AEMO Wallumbilla 天然气日前净额交易市场",
  "kind": "天然气",
  "region": "澳大利亚东部",
  "market": "AEMO Wallumbilla 日前净额",
  "stage": "达到 5% 后对全部偏差计附加款",
  "buy": "不满足",
  "note": "固定收发瓶颈可留下跳跃。两侧分别考察本方有责的故障",
  "id": "au-gas",
  "num": "12",
  "group": "gas",
  "url": "au-gas.html",
  "status": "counter",
  "source": "https://github.com/snowcovered/dmr-market-survey/blob/main/%E6%BE%B3%E5%A4%A7%E5%88%A9%E4%BA%9A%E4%B8%9C%E9%83%A8%E7%9A%84%20AEMO%20Wallumbilla%20%E5%A4%A9%E7%84%B6%E6%B0%94%E6%97%A5%E5%89%8D%E5%87%80%E9%A2%9D%E4%BA%A4%E6%98%93%E5%B8%82%E5%9C%BA.md",
  "links": [
   [
    "AEMO 交易协议 v17.1，2026-08-21，§§13–15 及附表 4 第 1.12、1.14 项",
    "https://www.aemo.com.au/-/media/files/gas/gas_supply_hubs/market_operations/gsh-exchange-agreement.pdf?hash=57753E70C5DF2E334449D246150A7AC7&rev=94860e2e688b4adcbb0b9d3593846af6&sc_lang=en#page=123"
   ],
   [
    "结算方法 v5.3，2022-10-06，§§3.1.1、3.1.6–10 及表 1",
    "https://www.aemo.com.au/-/media/files/gas/gas_supply_hubs/settlements-and-payments/settlements/settlements-prudential-methodology.pdf?rev=ee8f31c3977d462c8c31ac2e325574d8&sc_lang=en#page=13"
   ]
  ]
 },
 {
  "title": "新西兰的 emsTradepoint TRS 天然气当日连续交易市场",
  "kind": "天然气",
  "region": "新西兰",
  "market": "emsTradepoint TRS 当日",
  "stage": "核对获批提名，上下游合同补差",
  "buy": "满足·严格性待核实",
  "note": "需求和可供量移动补购点。结论限于足额提名、双价调节合同",
  "id": "nz-gas",
  "num": "13",
  "group": "gas",
  "url": "nz-gas.html",
  "status": "holds",
  "source": "https://github.com/snowcovered/dmr-market-survey/blob/main/%E6%96%B0%E8%A5%BF%E5%85%B0%E7%9A%84%20emsTradepoint%20TRS%20%E5%A4%A9%E7%84%B6%E6%B0%94%E5%BD%93%E6%97%A5%E8%BF%9E%E7%BB%AD%E4%BA%A4%E6%98%93%E5%B8%82%E5%9C%BA.md",
  "links": [
   [
    "Transpower 确认平台继续运营",
    "https://www.transpower.co.nz/news/transpower-commits-emstradepoint-through-2025-and-beyond"
   ],
   [
    "核心规则 v8.1 定义及 §§11.8–11.12",
    "https://www.emstradepoint.co.nz/documents/108/Core_Rules_-_Version_8.1.pdf#page=23"
   ],
   [
    "天然气补充规则 v9.0，2025-09-01 起，§§8–9、附表 2",
    "https://www.emstradepoint.co.nz/documents/772/Product_Supplement_-_Gas_-_Version_9.0_September_2025.pdf#page=11"
   ],
   [
    "附表 3",
    "https://www.emstradepoint.co.nz/documents/772/Product_Supplement_-_Gas_-_Version_9.0_September_2025.pdf#page=23"
   ],
   [
    "MPOC §12.12",
    "https://cms.firstgas.co.nz/assets/Maui-Pipeline-Operating-Code-MPOC.pdf#page=47"
   ]
  ]
 },
 {
  "title": "美国的 NYMEX Henry Hub 天然气期货市场",
  "kind": "天然气",
  "region": "美国",
  "market": "NYMEX Henry Hub 月期货",
  "stage": "按月实交，逐日管理产量和库存",
  "buy": "满足·严格性待核实",
  "note": "需求与实交流量可移动临界点，固定管容和库容仍可约束边际",
  "id": "us-gas",
  "num": "14",
  "group": "gas",
  "url": "us-gas.html",
  "status": "holds",
  "source": "https://github.com/snowcovered/dmr-market-survey/blob/main/%E7%BE%8E%E5%9B%BD%E7%9A%84%20NYMEX%20Henry%20Hub%20%E5%A4%A9%E7%84%B6%E6%B0%94%E6%9C%9F%E8%B4%A7%E5%B8%82%E5%9C%BA.md",
  "links": [
   [
    "CME Globex 的 NG 月合约",
    "https://www.cmegroup.com/markets/energy/natural-gas/natural-gas"
   ],
   [
    "NYMEX 第 220 章 §§220102–107",
    "https://www.cmegroup.com/content/dam/cmegroup/rulebook/NYMEX/2/220.pdf"
   ]
  ]
 },
 {
  "title": "中国大陆的大连商品交易所焦煤期货市场",
  "kind": "焦煤",
  "region": "中国大陆",
  "market": "大商所 JM",
  "stage": "买方配库，卖方在仓单用尽后补购",
  "buy": "待核实",
  "note": "需求移动补购点，配库顺序可能跳变。卖方已知库存处换价",
  "id": "cn-coking-coal",
  "num": "15",
  "group": "coal",
  "url": "cn-coking-coal.html",
  "status": "pending",
  "source": "https://github.com/snowcovered/dmr-market-survey/blob/main/%E4%B8%AD%E5%9B%BD%E5%A4%A7%E9%99%86%E7%9A%84%E5%A4%A7%E8%BF%9E%E5%95%86%E5%93%81%E4%BA%A4%E6%98%93%E6%89%80%E7%84%A6%E7%85%A4%E6%9C%9F%E8%B4%A7%E5%B8%82%E5%9C%BA.md",
  "links": [
   [
    "交易办法〔2026〕80号第38–42条",
    "https://neris.csrc.gov.cn/falvfagui/rdqsHeader/mainbody?navbarId=2&secFutrsLawId=2805291336fd4780a93b6268d93caad0"
   ],
   [
    "大商所〔2025〕6号转载",
    "https://www.cctd.com.cn/show-111-248022-1.html"
   ],
   [
    "中期协转载交割单位调整说明",
    "https://www.cfachina.org/inv/index/mtkqs2/202604/t20260403_87552.html"
   ],
   [
    "大商所附件3原链，未能直接读取",
    "https://www.dce.com.cn/dalianshangpin/ywfw/jystz/ywtz/8629184/附件3：大连商品交易所焦煤期货业务细则.doc"
   ],
   [
    "焦煤细则第4–18、26、29–31条转载核读版",
    "https://np-newsimg.dfcfw.com/download/A2_cms_f_20250124154147544336?abc1241.pdf=&direct=1"
   ],
   [
    "交割办法〔2026〕64号第6、20–24、44条",
    "https://neris.csrc.gov.cn/falvfagui/rdqsHeader/mainbody?navbarId=1&secFutrsLawId=8202c24da86d4935836587af42dfff1b"
   ],
   [
    "结算办法〔2026〕59号第四章",
    "https://neris.csrc.gov.cn/falvfagui/rdqsHeader/mainbody?navbarId=2&secFutrsLawId=32a6475f881147cfb2d9ce32639748e8"
   ]
  ]
 },
 {
  "title": "中国大陆的大连商品交易所焦炭期货市场",
  "kind": "焦炭",
  "region": "中国大陆",
  "market": "大商所 J",
  "stage": "买方留用或转售，卖方逐手选仓单",
  "buy": "满足·严格性待核实",
  "note": "需求移动两处折点，仓单可用量改变换库点的时机",
  "id": "cn-coke",
  "num": "16",
  "group": "coal",
  "url": "cn-coke.html",
  "status": "holds",
  "source": "https://github.com/snowcovered/dmr-market-survey/blob/main/%E4%B8%AD%E5%9B%BD%E5%A4%A7%E9%99%86%E7%9A%84%E5%A4%A7%E8%BF%9E%E5%95%86%E5%93%81%E4%BA%A4%E6%98%93%E6%89%80%E7%84%A6%E7%82%AD%E6%9C%9F%E8%B4%A7%E5%B8%82%E5%9C%BA.md",
  "links": [
   [
    "交易办法〔2026〕80号第38–42条",
    "https://neris.csrc.gov.cn/falvfagui/rdqsHeader/mainbody?navbarId=2&secFutrsLawId=2805291336fd4780a93b6268d93caad0"
   ],
   [
    "大商所〔2025〕6号转载",
    "https://www.cctd.com.cn/show-111-248022-1.html"
   ],
   [
    "中期协转载交割单位调整说明",
    "https://www.cfachina.org/inv/index/mtkqs2/202604/t20260403_87552.html"
   ],
   [
    "大商所〔2025〕26号附件2原链，未能直接读取",
    "https://www.dce.com.cn/dalianshangpin/ywfw/jystz/ywtz/8632280/附件2：大连商品交易所焦炭期货业务细则.doc"
   ],
   [
    "焦炭细则第4–18条及附件1第4.2节转载核读版",
    "https://np-newsimg.dfcfw.com/download/A2_cms_f_20250327160744928692?abc4618.pdf=&direct=1"
   ],
   [
    "交割办法〔2026〕64号第6、20–24、44条",
    "https://neris.csrc.gov.cn/falvfagui/rdqsHeader/mainbody?navbarId=1&secFutrsLawId=8202c24da86d4935836587af42dfff1b"
   ],
   [
    "结算办法〔2026〕59号第四章",
    "https://neris.csrc.gov.cn/falvfagui/rdqsHeader/mainbody?navbarId=2&secFutrsLawId=32a6475f881147cfb2d9ce32639748e8"
   ]
  ]
 },
 {
  "title": "中国大陆的郑州商品交易所动力煤期货市场",
  "kind": "动力煤",
  "region": "中国大陆",
  "market": "郑商所 ZC",
  "stage": "200 手一批，船板交割按热值计价",
  "buy": "待核实",
  "note": "耗煤、热值和库存移动折点，无法补出不可交割的相邻一手",
  "id": "cn-thermal-coal",
  "num": "17",
  "group": "coal",
  "url": "cn-thermal-coal.html",
  "status": "pending",
  "source": "https://github.com/snowcovered/dmr-market-survey/blob/main/%E4%B8%AD%E5%9B%BD%E5%A4%A7%E9%99%86%E7%9A%84%E9%83%91%E5%B7%9E%E5%95%86%E5%93%81%E4%BA%A4%E6%98%93%E6%89%80%E5%8A%A8%E5%8A%9B%E7%85%A4%E6%9C%9F%E8%B4%A7%E5%B8%82%E5%9C%BA.md",
  "links": [
   [
    "国投期货上市提示",
    "https://www.sdicfutures.com.cn/annc/business/22086.html"
   ],
   [
    "交易规则〔2026〕44号第49条",
    "https://www.czce.com.cn/cn/content_file/flfg/zcjywgz/zcjjygz/2026/3/68c0dce01f984475be768ed93afd9b4f.pdf#page=10"
   ],
   [
    "动力煤细则〔2025〕122号第3–19、22–32、45条",
    "https://www.czce.com.cn/cn/content_file/flfg/zcjywgz/pzxz/2025/10/cf887b5b1a904caeb0be8fe72e8bd1ac.pdf"
   ],
   [
    "郑商所〔2026〕189号第二项转载",
    "https://futures.hnchasing.com/newspage/20261204175844001591"
   ],
   [
    "交割办法〔2024〕158号第6、10–12、17、19条",
    "https://www.czce.com.cn/cn/uploadfile/2024/11/19/20241119164103490.pdf"
   ],
   [
    "4800,5300)$，与公示值相差不足 300 千卡/千克。每吨质量差额 $\\widetilde A=\\operatorname{round}(P\\widetilde H/5000,2)-P$。盯市含交割差额，买方净付 $P+\\widetilde A-(P-p)=p+\\widetilde A$，卖方相反，忽略利息和既往固定现金流。[结算办法第29、47–48条",
    "https://www.czce.com.cn/cn/uploadfile/2024/12/06/20241206092335583.pdf"
   ]
  ]
 },
 {
  "title": "巴西的 B3 阿拉比卡咖啡期货市场",
  "kind": "咖啡",
  "region": "巴西",
  "market": "B3 阿拉比卡 ICF",
  "stage": "交割通知前再调仓一次，认证库存交货",
  "buy": "满足·严格性待核实",
  "note": "需求移动折点，同质库存假设下，折扣和报价只改卖方边际水平",
  "id": "br-coffee",
  "num": "18",
  "group": "coffee",
  "url": "br-coffee.html",
  "status": "holds",
  "source": "https://github.com/snowcovered/dmr-market-survey/blob/main/%E5%B7%B4%E8%A5%BF%E7%9A%84%20B3%20%E9%98%BF%E6%8B%89%E6%AF%94%E5%8D%A1%E5%92%96%E5%95%A1%E6%9C%9F%E8%B4%A7%E5%B8%82%E5%9C%BA.md",
  "links": [
   [
    "B3 2026 年交割日历",
    "https://www.b3.com.br/pt_br/solucoes/plataformas/puma-trading-system/para-participantes-e-traders/calendario-de-negociacao/vencimentos/calendario-de-vencimentos-de-contratos-agropecuarios/"
   ],
   [
    "ICF 时段",
    "https://www.b3.com.br/en_us/solutions/platforms/puma-trading-system/for-members-and-traders/trading-hours/derivatives/commodities/"
   ],
   [
    "交易手册 2026-07-01 第34–36页",
    "https://www.b3.com.br/data/files/15/26/D9/13/2C360A105BF9020AAC094EA8/B3%20Trading%20Procedures%20Manual.pdf#page=34"
   ],
   [
    "ICF 合约第1–5、9条",
    "https://www.b3.com.br/lumis/portal/file/fileDownload.jsp?fileId=8AA8D0CD6CFB25EA016D2219C9577968"
   ],
   [
    "2026-11-23 起的结算价规则",
    "https://www.b3.com.br/data/files/F8/73/01/DE/3ABE1A108E6A2C1AAC094EA8/OC%20050-2026%20PRE%20ALTERACAO%20DO%20MODELO%20DE%20APRECAMENTO%20DE%20FUTUROS%20DE%20CAFE%20ARABICA%20ICF_PT.pdf"
   ]
  ]
 },
 {
  "title": "中国山东的省内电力中长期月内滚动撮合市场",
  "kind": "电力",
  "region": "中国山东",
  "market": "省内中长期月内滚动撮合",
  "stage": "现货调度，参考点差价及月度偏差收益回收",
  "buy": "满足·严格性待核实",
  "note": "实用、实发量能移动回收门槛。省级价差只改变斜率，适用条件见正文",
  "id": "shandong-power",
  "num": "19",
  "group": "power",
  "url": "shandong-power.html",
  "status": "reference",
  "source": "https://github.com/snowcovered/dmr-market-survey/blob/main/%E4%B8%AD%E5%9B%BD%E5%B1%B1%E4%B8%9C%E7%9A%84%E7%9C%81%E5%86%85%E7%94%B5%E5%8A%9B%E4%B8%AD%E9%95%BF%E6%9C%9F%E6%9C%88%E5%86%85%E6%BB%9A%E5%8A%A8%E6%92%AE%E5%90%88%E5%B8%82%E5%9C%BA.md",
  "links": [
   [
    "2026 年 4 月版规则第 4.3、4.5.32–38 条",
    "https://sdb.nea.gov.cn/dtyw/tzgg/202605/P020260508675725961073.pdf#page=74"
   ],
   [
    "第 4.4 节",
    "https://sdb.nea.gov.cn/dtyw/tzgg/202605/P020260508675725961073.pdf#page=62"
   ],
   [
    "2027 年通知第二条",
    "https://nyj.shandong.gov.cn/art/2026/12/10/art_59960_10315175.html"
   ],
   [
    "第 14.3.2–5 条",
    "https://sdb.nea.gov.cn/dtyw/tzgg/202605/P020260508675725961073.pdf#page=241"
   ],
   [
    "第 14.10.4、14.10.6 条",
    "https://sdb.nea.gov.cn/dtyw/tzgg/202605/P020260508675725961073.pdf#page=269"
   ]
  ]
 }
]
