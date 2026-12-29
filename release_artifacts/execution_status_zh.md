# JCR1 升级补强结果与执行状态

## 1. 常规方法基线（已完成）

所有常规方法使用与 Geneformer/scGPT 完全相同的 GSE207817 1,677 个细胞、标签、随机五折、8 样本留一和条件方向。HVG 在每一训练折内部按方差选择，marker 面板同样在训练折内部产生，未使用测试折拟合。

| 方法 | 随机五折 BA | 留一样本 BA | 两条件合并 BA | macro-F1 随机/留样本 |
|---|---:|---:|---:|---:|
| Geneformer-V2-104M 冻结嵌入 + logistic | 88.82% | 86.03% | 71.43% | 88.80/85.91% |
| scGPT whole-human 冻结嵌入 + logistic | 83.39% | 79.57% | 59.73% | 83.42/78.22% |
| PCA50 + HVG2000 + balanced logistic | **94.56%** | **92.75%** | 87.82% | 94.58/92.33% |
| HVG2000 + balanced logistic（无 PCA） | 93.92% | 93.26% | **89.06%** | 94.09/93.07% |
| HVG2000 + KNN5 cosine | 86.91% | 82.65% | 70.77% | 86.96/82.66% |
| 训练折 marker-score nearest centroid | 82.22% | 74.76% | 61.69% | 79.56/70.19% |

配对细胞级 bootstrap（2,000 次）显示，Geneformer 在随机五折相对 HVG-logistic 低约5.10个百分点（95% CI 3.58–6.59；BH q<0.001），留样本低7.23个百分点（4.88–9.13；q<0.001）；scGPT 对应低10.53与13.69个百分点。Geneformer 相对 HVG-KNN在随机五折高1.91个百分点（0.24–3.63；q=0.039），但条件迁移有方向异质性。

样本级精确 sign-flip（8个样本；2^8种符号组合）给出方向一致的结果：Geneformer相对HVG-logistic的样本平均BA差随机为−6.60个百分点（p=0.0156，BH q=0.070），留样本−9.65（p=0.0078，q=0.040）；scGPT对应−12.54与−13.01（均p=0.0078，q=0.040）。该检验分辨率受8样本限制，只作为样本层级稳健性描述。

### scANVI 公平配置

- 短配置（单层、35+30 epoch）：随机59.74%、留样本68.57%，确认严重欠拟合，降为敏感性记录。
- 公平配置A（两层、latent10、70+60 epoch、早停12）：**随机92.19%、留样本90.14%、条件合并65.55%**。
- 配置B（两层、latent30、150+100 epoch、早停20）：**随机94.60%、留样本92.15%、条件方向87.79%**。

配置A接近但未超过 HVG-logistic，且在留样本上超过Geneformer。配置B在随机五折上略高于 HVG-logistic（94.60%对93.92%），在留样本（92.15%对93.26%）和条件方向（87.79%对89.06%）仍低于 HVG-logistic。两个长配置均确认scANVI是强基线；基础模型嵌入没有全面胜出。短配置仍只保留为欠拟合敏感性分析。

在相同细胞上，配置B相对Geneformer冻结嵌入的配对平衡准确率差为随机+5.78个百分点（95% CI 4.13–7.38）、留样本+6.12（3.84–11.27）、od→vs +14.34（12.68–21.71）和vs→od +20.23（15.84–22.50）；相对scGPT冻结嵌入分别高11.21、12.58、20.20和37.71个百分点。相对HVG-logistic的四个差值为+0.68、−1.11、−1.57和−0.31个百分点，配对区间均跨0且BH q>0.31。8样本精确sign-flip显示scANVI相对Geneformer的随机差p=0.0078、BH q=0.039，留样本p=0.0156、q=0.067；与HVG-logistic无样本层级差异（随机p=0.469、留样本p=0.672）。因此论文不能宣称基础模型优于经典线性基线，scANVI应在主图和冻结模型对照中同时呈现。

同一长预算scANVI配置也在共享六类组织—类器官任务上复跑：tissue→organoid平衡准确率72.15%，organoid→tissue 80.48%；留七样本的平均折平衡准确率90.33%，但其中一折仅70.41%。scANVI在tissue→organoid方向高于Geneformer冻结嵌入66.88%和scGPT 61.52%，反向与Geneformer80.93%接近并高于scGPT74.43%，再次证明常规半监督参考映射是必须报告的强基线。

组织—类器官方向的常规方法进一步显示readout×domain交互：训练域内选HVG2000后，balanced logistic为tissue→organoid 47.68%、organoid→tissue 23.24%；cosine KNN为49.23%和82.26%。因此不能把HVG-logistic当作所有域的固定强基线，也不能把基础模型在某方向的领先外推为全方向优势；cosine KNN在organoid→tissue达到82.26%，与Geneformer80.93%和scANVI80.48%同量级。

### 原生上下文全参数训练

原生上下文全参数闸门已全部完成。scGPT whole-human 1,200-token五seed平衡准确率mean 86.79%、SD2.00%、range84.16–88.96%；配对全参数减冻结头mean +4.59个百分点、range+2.93至+7.11，5/5正。Geneformer 4,096-token五seed mean 92.16%、SD3.64%、range85.77–94.31%；配对差mean +1.09个百分点、range−4.22至+3.14，4/5为正。两个模型全参数平均均高于同划分冻结头，但Geneformer的seed201为负，说明效应均值正向而种子方差仍大；不得把五seed平均升级为逐种子稳定优势。

## 2. 功能模块映射损失（已完成）

HCOP严格single政策下，各预设模块的表达量保留率：

| 模块 | 检出基因 | 保留表达量 | 调整表达与长度后的HCOP映射OR（95% CI；BH q） |
|---|---:|---:|---:|
| 遗传性聋病 PanelApp251 | 47 | 68.76% | 0.62（0.34–1.13；q=0.182） |
| 毛细胞机械转导 | 19 | 80.95% | 0.65（0.26–1.66；q=0.372） |
| 经典毛细胞标志 | 10 | 65.04% | 0.45（0.12–1.64；q=0.271） |
| IHC/OHC成熟 | 21 | 49.90% | **0.29（0.12–0.72；q=0.0145）** |
| 发育/转录因子 | 21 | 18.79% | **0.25（0.10–0.59；q=0.0052）** |
| 突触/离子通道 | 20 | 16.47% | **0.083（0.023–0.297；q=0.00076）** |

OR小于1表示在NCBI single mapped基因中，该模块比背景更不可能被HCOP严格single保留。因而严格单映射不是随机基因损失：突触/离子通道、成熟和发育调控模块受影响最强；经典毛细胞和PanelApp聋病面板未显示调整后显著富集损失。

HCOP允许一个主候选后，蛋白编码平均表达保留从68.32%提高到99.59%；ncRNA仅从41.05%到41.06%，假基因从5.47%到6.30%。因此主候选规则主要恢复蛋白编码/多候选记录，不能把ncRNA/pseudogene损失简单归为多映射处理。

## 3. 复合风险评分（已完成，主要为阴性）

风险模型组合 prediction margin、entropy、invisible count fraction、sequence truncation fraction、负预测类先验和embedding-to-sample-centroid distance。留样本与域迁移结果：

| 模型/验证 | 复合风险 AUROC | 简单1−maxprob AUROC | 复合Brier | 简单Brier | 复合ECE | 简单ECE |
|---|---:|---:|---:|---:|---:|---:|
| Geneformer 人前庭留样本 | 0.810 | **0.828** | 0.168 | **0.102** | 0.253 | **0.071** |
| Geneformer tissue→organoid | 0.659 | **0.750** | **0.252** | 0.328 | **0.190** | 0.332 |
| Geneformer organoid→tissue | 0.742 | **0.853** | 0.186 | **0.132** | 0.160 | **0.097** |
| scGPT 人前庭留样本 | 0.751 | **0.766** | 0.199 | **0.157** | 0.225 | **0.116** |
| scGPT tissue→organoid | 0.654 | **0.727** | **0.263** | 0.369 | **0.194** | 0.368 |
| scGPT organoid→tissue | 0.856 | **0.863** | 0.231 | **0.151** | 0.270 | **0.115** |

复合风险在源域输入域迁移时可改善部分Brier/ECE，但AUROC多数低于简单1−maxprob，留样本校准更差。没有证据支持发布普适概率阈值；最多保留为需要外部校准的研究性分数。

## 4. 固定权重输入层受控干预（已完成）

在GSE71982同一301个高置信细胞、Hair/Non-hair二分类及10个配对重复分层五折上，固定Geneformer/scGPT权重，仅替换映射资源、序列成员或匹配空对照。

- Geneformer平衡逻辑回归：NCBI single 99.34%；g:Orth 99.31%（配对Δ−0.02个百分点）、HCOP strict 98.75%（−0.59）、HCOP primary 98.86%（−0.48）、expression/length/biotype匹配删减98.93%（−0.41）、token数匹配98.93%（−0.41）、protein-coding only 99.34%（0.00）、去除10个毛细胞marker 99.16%（−0.18）。
- scGPT平衡逻辑回归：NCBI 97.17%；g:Orth 98.23%（+1.06）、HCOP strict 98.38%（+1.20）、HCOP primary 96.99%（−0.18）、匹配删减98.33%（+1.16）、token数匹配98.33%（+1.16）、protein-coding only 96.71%（−0.46）、marker ablation 97.23%（+0.06）。
- scGPT cosine KNN的输入敏感性更大：HCOP strict −1.43、protein-only −2.18和marker ablation −1.64个百分点，而matched drop和token-matched均为+0.95；Geneformer KNN在这些策略中多数接近NCBI或略高。

配对差为10个随机种子的均值，完整种子范围及SD见`controlled_intervention_paired_seed_deltas.csv`。结果说明固定权重下改变审计输入会改变监督分类表现，且scGPT比Geneformer更敏感；但方向不是“基因越少性能必然越低”，可能涉及序列排序、归一化与决策边界。由于任务已接近性能天花板，绝对差值较小。图`figure6_controlled_input_interventions`已生成并通过字体、对齐与PDF碰撞审计；该设计只识别模型输入层效应，不等同于匹配预训练或架构因果消融。

## 5. 独立成人前庭作者标签外部验证（已完成冻结嵌入与常规基线）

Luca/Dabdoub成人前庭合并对象含5,447个作者标签细胞（511 Hair、4,936 Supporting）与14个作者细分类型。以GSE207817粗标签训练，目标标签完全不参与拟合，在Luca全队列外部测试：

| 方法 | 外部平衡准确率 | 外部准确率 | Hair recall | Supporting recall |
|---|---:|---:|---:|---:|
| HVG2000 + balanced logistic | 80.63% | 96.22% | 61.45% | 99.82% |
| Geneformer冻结嵌入 + logistic | **81.81%** | **96.44%** | **63.80%** | 99.82% |
| scGPT冻结嵌入 + logistic | 80.88% | 96.18% | 62.04% | 99.72% |
| scANVI配置B（目标仅Unknown进入参考映射） | **84.21%** | 96.35% | **69.28%** | 99.15% |

主要大类高度不均衡，所以平衡准确率和Hair recall而非普通准确率更重要。Geneformer相对HVG-logistic仅高1.17个百分点，scGPT高0.24个百分点；外部域迁移没有显示冻结基础模型具有大幅增量。训练源标签、目标仅以Unknown参与表达参考映射的长预算scANVI达到84.21%，比Geneformer和scGPT分别高2.41与3.34个百分点，Hair recall为69.28%。分组上Time0的平衡准确率为98.59–99.31%，Control为78.08–80.95%，Treated为57.35%（HVG）、73.53%（Geneformer）、66.18%（scGPT）和84.79%（scANVI）。在唯一可追溯的3个原始样本上进行leave-one-sample-out：被留出的Time0样本为94.74/83.79/79.78%，Control样本为74.74/76.45/72.50%，Treated样本为73.33/49.96/58.27%（依次为HVG/Geneformer/scGPT）；Treated中Geneformer Hair recall为0%。因此该外部队列验证了强域方向边界，并明确限制任何“基础模型可普遍跨队列泛化”的结论。

双向迁移呈明显不对称。反向由Luca成人粗标签训练并外推GSE207817时，HVG-logistic平衡准确率98.70%、scANVI 97.45%、scGPT 94.30%、Geneformer 89.40%；均高于正向GSE207817→Luca的80.63–84.21%，表明目标队列的标签本体、处理域与类别比例共同决定迁移难度。正向目标标签在每个条件内做5,000次置换时，所有模型的零分布平衡准确率约52.0%，实际80.6–84.2%的置换p均为0.0002（最小可分辨率）；在每个条件内将Hair/Supporting各配为同等数量后，固定预测的平衡准确率仍为80.53%（HVG）、81.80%（Geneformer）、80.53%（scGPT）和84.15%（scANVI；2,000次组分层bootstrap区间分别为78.51–82.57%、79.88–83.74%、78.42–82.65%和82.22–86.09%）。因此正向信号不是由标签比例驱动，但处理组样本域仍是外推的主要边界。

HIEDRA独立胎儿前庭外部验证使用完整1,209,932,360-byte H5AD中的作者标签子集：545 Hair和2,147 otolith/ampulla Supporting，共2,692细胞、9个胎儿年龄层。成人GSE207817标签直接外推HIEDRA：HVG-logistic平衡准确率95.59%、Geneformer 95.46%、scGPT 88.35%，源标签训练且目标仅Unknown的长预算scANVI为94.31%（Hair recall 98.53%、Supporting recall90.08%）；胎龄分层中常规方法多数与或高于Geneformer、全面高于scGPT，留胎龄拟合也没有显示基础模型优势。该独立实验室、独立发育域验证再次支持“映射/标签本体与任务域决定可迁移性”，而不是冻结基础模型自然优于经典表达空间。

HIEDRA的正式统计边界为“Geneformer与最强基线并列、scANVI接近且胎龄稳定、scGPT显著较低”，不能误写成“HVG稳定击败Geneformer”。5,000次胎龄聚类配对bootstrap中，HVG−Geneformer仅+0.14个百分点（95% CI −1.70至+2.66，p=0.944）；HVG−scANVI +1.29（−0.33至+3.42，p=0.222）；Geneformer−scANVI +1.15（−2.63至+4.26，p=0.528）。但HVG/Geneformer相对scGPT分别高7.24/7.10个百分点（区间均排除0），scANVI相对scGPT高5.95（1.61–10.08，p=0.004）。九胎龄等权mean±SD为HVG94.45±7.84%、Geneformer90.74±15.81%、scANVI95.50±3.44%、scGPT82.64±13.82%；每胎龄内Hair/Supporting类别平衡后n=1,082，HVG/Geneformer均为95.66%、scANVI93.44%、scGPT88.08%。胎龄内5,000次标签置换的null均值50.6–51.4%，全部实测p=0.0002。故该结果提供了稳健的正面证据：Geneformer可达到与强基线并列的独立胎儿域迁移，scANVI在跨胎龄稳定性上最好；但模型家族内部差异和有限基线都不支持“基础模型普遍领先”。

原始UMI闸门已取得GSE207817全套Baseline：从八个deposited 10x矩阵精确重建1,677个分析细胞后，Geneformer随机五折/留样本为89.09%/87.21%，scGPT为82.01%/77.66%，训练折内HVG-logistic为94.30%/93.31%；长预算raw scANVI为随机94.46%、留样本91.89%、条件方向86.53%。这与gEAR处理矩阵的模型排序及scANVI结果高度一致，排除“常规基线或参考映射优势仅来自gEAR后处理”的主要替代解释。

Luca原始UMI闸门已全部完成：5,291个唯一barcode匹配细胞中，GSE207817→Luca的HVG-logistic平衡准确率76.59%、Geneformer75.09%、scGPT79.13%、源标签训练且目标仅Unknown的长预算scANVI80.01%。scANVI Hair recall72.79%、Supporting recall87.22%；Time0/Control/Treated平衡准确率为99.31%/80.91%/73.96%。原始UMI条件下scANVI和scGPT高于HVG/Geneformer，说明预处理会改变模型家族间绝对值与排序；但所有模型在成人独立队列仍显著低于同域或反向迁移。该结果支持把raw-UMI复算作为正式敏感性分析，而不能只报告单一矩阵。

Luca三个唯一可追溯原始样本上留一操作型donor proxy：HVG time0/control/treated为98.05%/74.98%/71.79%，GF为89.93%/73.80%/67.23%，scGPT为66.65%/76.52%/74.95%。Time0中scGPT accuracy仅39.14%、Supporting recall33.30%，尽管BA66.65%，显示其对类别不平衡与域翻转极敏感。该结果进一步支持“排名是域×预处理×readout的联合性质”。

Luca官方元数据审计现已形成可复核的donor-proxy登记表。MOESM3给出Age、Sex、Side、Hearing and Balance Assessment与Treatment；六个GEO/BioSample主记录与官方表一一对应。三个被标化分析样本的精确去标识属性为：scUntr-2（46岁，女，左，Time0）、scCtrl-1（50岁，男，右，24 h Control）、scGent-2（46岁，女，左，24 h Gentamicin）。公开文件没有私有病历号，但官方补充表、Europe PMC透明同行评审文件与GEO/BioSample主记录共同支持每个唯一匹配的patient-derived utricle对应一个操作型donor proxy；scCtrl-1由年龄和性别直接与另两者区分，scUntr-2与scGent-2是两个独立的左侧patient-derived标本、不同处理条件和不同主记录，不能解释为同一左耳的一个组织被反复采样。因此在该三项样本范围内，leave-one-deposited-specimen-out等价于leave-one-donor-proxy-out，可以正式报告“strict leave-one-donor-proxy-out”；仍不声称已获得公开私有patient ID、跨实验患者重合关系或三项以外的精确认定。

3个donor-proxy cluster的20,000次配对cluster bootstrap给出较审慎的不确定性边界。固定跨队列迁移在5,291个唯一映射细胞上的pooled BA为：处理矩阵HVG-logistic 77.74%（cluster 95% CI 56.23–98.75）、Geneformer 78.91%（71.85–99.35）、scGPT 78.06%（65.60–98.58）、scANVI配置B 81.74%（77.10–98.70）；raw UMI为76.59%（71.25–98.16）、75.09%（67.19–97.56）、79.13%（71.74–99.71）和80.01%（73.96–99.31）。三个donor proxy等权、同时等价于三个condition等权的留一donor-proxy训练结果显示：处理矩阵HVG/Geneformer/scGPT为80.93%/70.06%/70.19%，raw UMI为81.61%/76.99%/72.71%，跨条件donor SD分别高达5.30–17.80个百分点。区间离散度反映真实的n=3生物单位限制，不能靠细胞级bootstrap制造更多donor精度；它强化了“外部队列存在强域边界、模型优势不普遍”的主结论。

增强版匹配缩尺预训练消融已全部完成并通过完整性验收。最终不是只做两个臂的演示，而是采用同一初始化来源的三臂设计：随机初始化、真实发育内耳未标注语料掩码表达预训练、以及将每个基因跨细胞独立打乱、保留边际分布但破坏共表达关系的匹配语料。两种架构d64/d128、3个预训练seed、8个预训练epoch；下游使用GSE207817 raw-UMI 1,677细胞、5个作者细胞类别、冻结随机五折/留样本/条件方向和3个下游微调seed，分别在全标签与25%标签、8个微调epoch下完成。共18个模型-臂组合、54条冻结指标、108条微调指标、18×100次全局标签置换和30条配对cluster-bootstrap对比；所有结果有限且所有checkpoint、人体嵌入、source tables和manifest均已冻结。

机制结果为条件性而非宣传性。真实语料学习使人体有效秩明显低于随机初始化和打乱语料（d64 12.90对33.92/30.60；d128 27.45对52.94/53.28），说明真实共表达结构确实改变了表示几何。但冻结迁移相对随机初始化在d64随机/留样本/条件方向为+1.05/+0.44/−0.15个百分点，d128为−0.40/+0.53/+0.95；相对匹配打乱语料为+0.20/+0.84/−0.63和−0.76/+0.26/+0.55，均不构成跨架构、跨制度稳定优势。全标签微调d64真实语料50.74%，高于随机45.97%与打乱44.59%，两项seed簇均值全为正；d128在25%标签下真实语料39.88%比打乱31.16%高8.72个百分点且3/3 seed簇为正，但比随机40.84%低0.96个百分点。其他架构-预算组合较小或方向混合。所有臂真标签seed均值BA为72.39%–77.93%，100次全局标签置换零分布均值约19.9%，最小seed-level p=0.0099，排除标签泄漏与输出坍缩。3个seed cluster的精确双侧符号翻转p最小只能达到0.25，因此论文不夸大显著性，而报告效应量、seed方向、20,000次cluster bootstrap和此分辨率边界。该实验证明“结构化预训练经历本身可测”，但不能等同于原版Geneformer/scGPT大规模预训练过程的因果分解。

## 6. 最终执行状态

- 受控输入干预、功能模块审计、复合风险、常规基线、scANVI、双向迁移、成人Luca/HIEDRA独立验证、标签置换/类别平衡/胎龄聚类统计、GSE207817与Luca raw-UMI复算、三方匹配缩尺预训练消融全部完成；
- 原生上下文全参数已扩至Geneformer 200–204与scGPT 100–104各5个完整seed；完成值、SD、range和paired full−head差已写入主稿、Figure 4和source data；
- Luca control1/control2/合并H5AD与HIEDRA完整H5AD均通过HDF5/字节数/SHA-256验证；GSE207817原始UMI tar和Luca六个rawcounts已重建并使用；
- Nature Communications六个官方补充Excel已通过Europe PMC官方REST镜像完整取得，全部XLSX/ZIP、CRC与SHA-256验证通过；MOESM3明确给出六个scRNA样本的年龄、性别、侧别、听平衡和处理。唯一barcode匹配到scUntr-2（46岁女）、scCtrl-1（50岁男）、scGent-2（46岁女）；官方补充表、透明同行评审文件和GEO/BioSample记录已完成三方一致性审计，形成六个样本的donor-proxy登记表、三个纳入样本的精确去标识属性及20,000次donor-cluster bootstrap。论文只声称三项样本内的操作型strict leave-one-donor-proxy-out，不虚构公开私有patient ID或三项以外的患者重合关系；
- GitHub登录的Zenodo账户已创建并发布真实归档记录25692987；DOI为 https://doi.org/10.5281/zenodo.25692987 ，包含benchmark tables、主稿/大纲/图和SHA256SUMS三个附件，并通过Zenodo API与DOI handle双重回读验证。

## 5. 远程发布

- GitHub账户授权已确认并创建公开仓库：https://github.com/1186592936/inner-ear-map-audit
- 软件包已安装并以单行命令生成JSON/CSV/Markdown报告；仓库包含51张冻结benchmark tables、完整分析脚本、模型/数据SHA-256和可执行CLI；
- 最终结果已发布GitHub Release v0.1.0：https://github.com/1186592936/inner-ear-map-audit/releases/tag/v0.1.0 ，包含benchmark tables、最终主稿/大纲/图/报告和SHA256SUMS；
- Zenodo尚未取得授权令牌，不会伪造DOI。
