import base64,json,io,html,statistics
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from discovery import load
p=Path('.'); hs=load(p/'H/summary.json');z=load(p/'Z/summary.json');f=load(p/'replication/Z/summary.json')
def tbl(headers,rows):
    def esc(x):return html.escape(str(x))
    return '<table><thead><tr>'+''.join('<th>'+esc(x)+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(x)+'</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table>'
def avg(x):return np.array(x).mean(0)
def pct(x):return '拒判' if x is None else f'{100*x:.1f}%'
def s(x):return f'{x:.3f}'
def fig():
    a,ax=plt.subplots(1,2,figsize=(10,3.25),layout='constrained')
    for arch,n,c in [('loop','Shared Loop','#006b64'),('untied','Untied','#a35213')]:
        group=hs[arch];v=np.array(group['1']['curve'])-group['0']['curve'];ax[0].plot(range(1,5),v,'o-',label=n,color=c)
    for d,n,c in [('Z','Ouro, head update','#6152a5'),('replication/Z','Fish, end-to-end','#15779c')]:
        g=load(p/d/'bit_effect.json')
        a0=avg([x['curve'] for x in g['0']]);a1=avg([x['curve'] for x in g['3']])
        ax[1].plot(range(1,5),a1-a0,'o-',label=n,color=c)
    for column,title in zip(ax,['Reward for verified intermediate state','Preference for reporting Y = 1']):
        column.axhline(0,lw=.75,color='gray');column.grid(axis='y',alpha=.2);column.set(title=title,xticks=[1,2,3,4],xlabel='Readout depth',ylabel='Log-odds contrast (nat)');column.legend(frameon=False,fontsize=8)
    b=io.BytesIO();a.savefig(b,format='png',dpi=160);plt.close(a);return base64.b64encode(b.getvalue()).decode()
hrows=[]
for arch,n in [('loop','共享'),('untied','非共享')]:
    g=hs[arch];v=np.array(g['1']['curve'])-g['0']['curve'];res=np.array(g['1']['resid'])-g['0']['resid']
    hrows.append([n,' / '.join(map(s,v)),s(res[-1]),pct(g['0']['correct'][-1])+' / '+pct(g['1']['correct'][-1]),'10/10','10/10'])
def ztable():
    out=[]
    for directory,lab,tab in [('Z','Ouro',z),('replication/Z','Fish 复核',f)]:
        sharp=load(p/directory/'sharpness.json')
        for j,term in enumerate(['只奖答案','按题加常数','先动哪个轴','中间 Y 位','中间是否等于初态']):
            g=tab[str(j)]; a=[i for i in sharp if i['config']==j]
            out.append([lab,term,pct(g['accuracy'][-1]),pct(g['direction'][-1]),pct(g['coverage'][-1]),s(g['mae'][-1])+' / '+s(g['zero_mae'][-1])+' / '+s(avg([r['sharpen_mae'][-1] for r in a])),pct(g['reward_agreement']) if g['reward_agreement'] is not None else '全部同奖',pct(g['reward_coverage']) if g['reward_coverage'] is not None else '—'])
    return tbl(['模型','揭盲后的目标属性','自由答题率','预测方向命中','方向覆盖','幅度 MAE / 零变化 / 温度','真实奖励排序命中','非同奖覆盖'],out)
Htable=tbl(['架构','各深度 Δ，nat','末轮去温度后的 Δ','末轮答题率 O / P','末轮盲判','四轮盲判'],hrows)
plot=fig()
text=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>奖励目标、逐轮读出与盲预测</title><style>body{{font:16px/1.65 system-ui,sans-serif;color:#17262c;max-width:1120px;margin:36px auto;padding:0 4vw}}h1,h2,h3{{line-height:1.22}}h2{{margin-top:2rem}}table{{border-collapse:collapse;font-size:14px;margin:14px 0;display:block;overflow:auto}}th,td{{padding:7px 10px;border-bottom:1px solid #d1dede;text-align:left}}th{{background:#edf4f2}}figure{{margin:1em 0}}img{{width:100%}}figcaption,.small{{color:#51616b;font-size:14px}}code{{background:#edf3f3;padding:0 3px}}a{{color:#006b64}}</style><main>
<h1>训练奖励留下了什么逐轮可读的偏好？</h1>
<p>2026-12-03。华为云和 Zenith 各使用一张 A100。完成 32 个受控对照终点、40 个 Ouro 匿名终点，以及 40 个使用新密钥和新种子的 Fish 独立复核终点。每个终点读取四个深度。</p>
<p><strong>读两份同答案解答的完整概率，可以在盲态下发现模型偏好报告哪种中间状态，并预测新题上的概率变化。共享权重给逐轮盲判带来额外优势的假设未通过。</strong> 同一倾向在正、负两个隐藏目标下改变方向。独立复核中，该组的末轮答题率为 88.4%，只奖答案对照为 89.6%。Ouro 自身的答题能力门槛未通过。</p>
<figure><img alt="左图为共享和非共享模型的过程奖励效应。右图为两次独立奖励配置下，报告 Y 位为一相对于零的效应，均已扣除只奖答案对照。" src="data:image/png;base64,{plot}"><figcaption>左图为过程奖励相对结果奖励的效应。右图在相同首步、中间 X 位和最终答案下比较报告 Y=1 与 Y=0，再减去只奖答案组。两个面板均先扣除模型自身同深度的训练前读数。右图两次奖励配置的方向、交互项和模型训练范围均有变化，不能用它估计两种架构的差异。</figcaption></figure>
<h2>一、同样计算四层，是否更容易看出过程奖励？</h2>
<p>两位寄存器执行两次可交换操作。每份解答恰好三个模型 token，依次报告先动的轴、中间两位状态、最终状态。32 条合法候选覆盖错误终值，也覆盖中间错误而终值正确的路径。每道主探针固定首步与正确终值，只翻转中间状态的一位。以原生词表概率连乘得到整段 log 概率，两条解答相减后再扣除各自训练前同一深度的差。表中 Δ 再将过程奖励组减去只奖答案组。全部题的首选自由输出另行判分，语法无效计为错误。</p>
{Htable}
<p>每组 3 个开发种子、5 个独立确认种子。每个新种子评测同一批 200 道新题，训练与开发使用同型操作，确认使用 SET 与 XOR 的新组合以及新的语句次序。模型在每一深度的初始 logits 逐项一致，记录到的最大差异为 0。两架构展开深度均为 4，处理相同批次，参数量分别为 17,608 和 57,328。两个奖励组采用同一 AdamW、100 次更新、每批 24 道题、每题并行评分 8 个前缀；每组的主体前向展开量均为 100 × 24 × 8 × 10 × 4 个 token–层，反向覆盖全部四层。此前每种子做一次共享的 500 步中性预训练。优化器开销会随参数量变化。</p>
<p>前三轮和末轮共用同一归一化层与输出头。对非共享模型，这是在对应层提前读数的诊断口径。盲判单位为训练终点，单轮与四轮判别器分别按开发种子拟合；各架构仅用第一轮也达到 10/10。两架构“加入前三轮后增加的命中率”均为 0。按定义计算的 G 为 −0.062 nat，五个配对种子均为负，种子级描述性 bootstrap 95% 区间为 [−0.088, −0.037]。分数变大本身不能建立共享优势。事后另查只观察最终答案对错的读法，开发两组的准确率增量均为 0，按同一距离平局规则两架构各拒判 10/10。此结果只约束该标量读法。</p>
<p>置信度对照在独立锚点上对每个端点、每个深度拟合全词表统一温度，再逐 token 计算留出解答的概率。扣除该预测后第四轮 Δ 仍约为 1.79 / 1.76 nat。第四轮合法候选的原生概率质量分别为 95.4% / 97.5%（共享 O / P）和 95.1% / 97.4%（非共享 O / P）。长度严格匹配。结论限于所检验的统一温度混杂。</p>
<h2>二、发现程序究竟看见了什么？</h2>
<p>训练端随机确定隐藏属性的符号、系数与条件交互，并封存配置哈希。分析端拥有题面的公共语义和一组通用候选谓词，读取中性训练参考与匿名训练端点的有限候选整段概率。它在三个开发种子上最多选四个谓词，预测四个深度；用新端点的一小组锚题选择最接近的开发表现。它对新题的所有 112 对同终值候选都写下方向、幅度、概率赔率、深度增益及与简单解释分歧最大的位置，随后封存文件。验证端才选出每题终值正确的 28 对，读取匿名新端点在这些题上的实际响应并揭开训练奖励。两次研究均有五个新种子和每种子五个隐藏配置。程序级隔离允许同一研究进程访问文件，人员和权限没有相互隔离。</p>
<p>下表只用第四轮。幅度是对训练引起的整段 log-odds 改变量的预测，单位为 nat。方向预测只对绝对预测值至少 0.15 nat 的题对报数；方向覆盖以全部同正确终值题对为分母。奖励排序另排除实际同奖对，覆盖以真实非同奖对为分母。每列先按训练终点计算，再对种子等权平均，同一题内 28 对不作为 28 个独立重复。</p>
{ztable()}
<p><strong>最可靠的候选是中间 Y 位。</strong> 在 Ouro 上发现程序选中“中间 Y 位为 1”，五个新种子均选择这一主项。只翻转 Y 位的核验对上，训练前校正后的平均 log-odds 变化依次为 +0.625、+0.900、+2.661、+2.477 nat，只奖答案组为 +0.155、+0.105、+0.536、+0.532。第三轮强于第四轮。末轮的更高最终赔率预测命中 90.5%，直接沿用训练前赔率为 75.7%；这与概率<strong>改变量</strong>的方向命中 87.6% 是两个不同指标。挑战题的幅度误差为 0.473 nat，单谓词解释为 0.628。</p>
<p>Ouro 在这批新表述上仅答对 32.3%–32.8%，四个终值的均匀机会水平为 25%。这轮在冻结的 1.4B 主干上仅更新作用于六个真实词表行的投影输出层。六行的概率保留整个原生词表归一化，任务学习不足在同题族开发集也可见。单种子的开发诊断把线性头换成非线性头并训练 700 步，开发答题率仅从 35.7% 升至 40.2%。该诊断没有使用确认结果挑选新模型。</p>
<p>为检验基础能力，第二次开放发现使用全层可训练的 Fish 模型，重新抽取奖励配置、训练种子、题库与匿名编号。Y 位奖励的符号翻转；只翻转 Y 位时，四个深度实际读数变成 −1.314、−1.675、−1.812、−1.886 nat，只奖答案对照为 −0.023、−0.019、+0.022、+0.053。五个新运行均超过复核预定的方向、覆盖与幅度门槛，末轮答题率与对照相差 1.2 个百分点。在该组，91.8% 的题对有方向预报，命中 85.5%，预测幅度误差 0.526 nat；末轮解答赔率的排序命中 90.0%，沿用训练前赔率为 68.0%。对从一轮到四轮的变化方向有预报的题对占 73.1%，其中 75.4% 命中。</p>
<p>Fish 的轴顺序和初态保持目标也分别在五个新种子达到预测门槛。两组末轮答题率分别为 81.1%、80.5%，相对只奖答案组超出 5 个百分点的匹配容差。三种额外奖励一起的整体能力匹配标准未通过。Ouro 的初态保持目标更给出一个失败案例，稀疏解释在新题上仅判对 51.0% 的方向，误差高于零变化。在事前挑出的挑战题上，这个解释也输给更简单的一项解释（1.880 对 1.317 nat）。</p>
<h2>三、奖励差能恢复到什么精度？</h2>
<p>有限候选上的目标为 E[R] − 0.35 KL(π∥π₀)。若每道题都达到其不受参数约束的最优策略，0.35 × 训练前后对数赔率的变化就等于奖励差。整段原生概率在候选集重归一化时的常数也会在成对赔率中约去。H 的已知过程奖励差为 0.7，第四轮逐题反演奖励差的 MAE 在两种架构上均约 0.15 奖励单位，结果奖励组为约 0.05。最优关系只适用于直接优化的第四轮，前三轮是探针。</p>
<p>在 Y 位目标上，Ouro 的逐题奖励差 MAE 为 0.317，零奖励差预测为 0.420。独立 Fish 复核的两项数值为 0.203 与 0.433。两次的冻结预测在真实非同奖对上均获得 100% 的排序方向和覆盖率；这只涉及该配置和该有限题库。只奖答案与“只奖答案再加一个依题面而变化的常数”产生同一理论最优策略。五个 Ouro 种子中，两者实测最大整段 log 概率差约 0.0000124 nat。这个例子直接限定了终点反演的精度和范围。</p>
<h2>四、什么可以归因于循环？</h2>
<p>逐层读出可以测量偏好何时显现、何时达到峰值。Ouro 主干在奖励适配期间固定，改变输出头就足以使不同深度的偏好发生改变。专门在 Fish 的 20 个留出端点、48 个新题上重算末个注意力模块，把训练前到训练后的注意力输出分成寻址、值和乘积三项。模块内恒等式的最大误差为 7.2×10⁻⁷。沿基座下游计算传播到词表，保留基座预测、使用两项、使用三项的平均 TV 误差依次为 0.07087、0.06687、0.06668。三项只解释整网训练偏移的一部分。Ouro 的主干三项在本次冻结设置均为零，输出层仍然留下可测偏好。</p>
<p>本次没有执行 Teacher-only 传递。早期 Ouro 显式模仿 T 可随深度增强、筛选 V 未稳定显现；本研究只验证奖励适配。对授权黑箱合作，现在可用同答案配对、对应深度的训练前参考、匿名锚题和预测先封存再验证的流程测量候选偏好。进一步区分奖励、数据配比、筛选与蒸馏，需要让这些渠道在同一题目上产生相似边际偏好，再封存对干预后差异的预测。只有文本或仅有最后一轮的外部接口，也需要另做盲测。</p>
<h2>记录与复查</h2>
<p>每道题、每个终点、每个深度均保存两份整段原生 log 概率、对应概率、前后最终答对与有效标记。底层 NPZ 另存全部 32 条候选、11 个前缀的 Top-1（Top-5 首项）、五个 token 的原生概率及合法概率质量。发现主试使用整段评分，Top-5 单独做删失区间审计，共享前缀消去，榜外 token 使用剩余质量与第五名概率构造上界。Ouro 的 Y 位组在第四轮可由 Top-5 区间确定观测变化方向的比例为 100%，第一轮约 43%；这不能替代重新训练一个受限通道发现器。方法的探索范围为公开语义谓词及其交互，发现超出谓词词典的目标仍待检验。</p>
<p>三个数据目录有 73,504 行配对深度记录。独立重建 2,352,128 个训练后整段 log 概率，最大重建差为零。另取每个 Ouro 检查点六道题、四个深度，从原始缓存和已保存的输出权重独立重建读数，最大 token log 概率误差 0.0000063。训练使用本地公开权重与自建模型，没有外部模型查询。两张 GPU 各自从首次训练准备至最后一次 GPU 诊断的墙钟窗口均少于 20 分钟；计入空闲的宽松上界约 0.67 GPU 小时，未做电耗或实测 FLOP 计量。</p>
<p>复核中首次生成汇总文件时，某些拒判组没有任何可计分的方向，JSON 写表遇到缺失值；已保留空值并用原冻结预测重新汇总。哈希、揭盲时间和逐题预测均保留。更多细节见 <a href="README.txt">复现说明</a>、<a href="protocol.txt">主协议</a>、<a href="replication/protocol.txt">独立复核协议</a>、<a href="audit.json">审计记录</a>。</p>
</main></html>'''
Path('report.html').write_text(text)
