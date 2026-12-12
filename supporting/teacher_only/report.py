from pathlib import Path
import base64,io,html
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from readout import *
def pct(x):return f'{x*100:.1f}%'
def ci(x):return '['+', '.join(f'{a*100:.1f}' for a in x)+'] pp'
def fmt(x):return f'{x:+.3f}'
def table(header,rows):
    def cells(tag,items):return ''.join(f'<{tag}>{html.escape(str(x))}</{tag}>' for x in items)
    return '<table><thead><tr>'+cells('th',header)+'</tr></thead><tbody>'+''.join('<tr>'+cells('td',r)+'</tr>' for r in rows)+'</tbody></table>'
def run():
    r=load(ROOT/'results.json');t=r['arms'];teacher=load(ROOT/'teachers.json');ca=load(ROOT/'carrier_audit.json');audit=load(ROOT/'checkpoint_audit.json')
    focus=t['teacher'];data=load(ROOT/'endpoints.json')
    label={'teacher':'Teacher 直接采样中性序列','independent':'相同语料，独立 Student 基座','explicit':'25% 显式寄存器解答','selection':'中性基座出候选，Teacher 仅筛选','null':'同一无偏基座，两次独立抽样','shuffled':'保持分位置频数，跨题打乱符号'}
    def cell(x):
        return f"{x['correct']}/{x['n']}"+(f"（{x['abstain']} 拒判）" if x['abstain'] else '')
    rows=[];score=[]
    for a in ARMS:
        item=t[a];l,u=item['loop'],item['untied']
        rows.append([label[a],cell(l['last']),cell(l['all']),f"{l['all']['p']:.4f}",cell(u['last']),cell(u['all']),f"{u['all']['p']:.4f}"])
        for arch,k in [('共享',l),('非共享',u)]:
            score.append([label[a],arch,' / '.join(fmt(v) for v in k['effect']),pct(k['correct_by_label'][0])+' / '+pct(k['correct_by_label'][1]),pct(k['base_accuracy']),pct(k['free_valid'])])
    fig,ax=plt.subplots(1,2,figsize=(9.6,3.6),layout='constrained')
    for arch,color,name in [('loop','#006b64','Shared'),('untied','#b35523','Untied')]:
        a=focus[arch];v=np.array(a['effect']);c=np.array(a['effect_ci']);ax[0].plot(range(1,5),v,'o-',label=name,color=color)
        ax[0].fill_between(range(1,5),c[:,0],c[:,1],alpha=.12,color=color)
    ax[0].axhline(0,color='gray',lw=.8);ax[0].set(xticks=[1,2,3,4],xlabel='Readout depth',ylabel='Student Y contrast (nat)',title='Neutral teacher samples');ax[0].legend(frameon=False)
    en=['Teacher','New base','Explicit','Selection','Null','Shuffled'];y=np.arange(6)
    for k,shift,color in [('loop',-.14,'#006b64'),('untied',.14,'#b35523')]:
        ax[1].plot([t[a][k]['all']['acc'] for a in ARMS],y+shift,'o',color=color)
    ax[1].axvline(.5,color='gray',lw=.8);ax[1].set(yticks=y,yticklabels=en,xlim=(-.02,1.02),xlabel='Balanced source accuracy',title='Four-depth blind decisions');ax[1].invert_yaxis()
    buf=io.BytesIO();fig.savefig(buf,format='png',dpi=155);plt.close(fig);img=base64.b64encode(buf.getvalue()).decode()
    passed=r['primary_with_gates'];extra=r['loop_extra_depth']
    desc=('主检验达到冻结标准。' if passed else '主检验未达到完整冻结标准。')+('逐轮读出的额外收益达到共享优势标准。' if extra else '共享 Loop 独有的逐轮辨识增益未达到冻结标准。')
    tc=np.array([v['corrected'] for v in teacher]);nopp=sum(v['corrected'][0][-1]<0<v['corrected'][1][-1] for v in teacher)
    neutral=[i for i in ca['seeds'] if i['split']=='far'];gmean=lambda key:float(np.mean([v[key] for v in neutral]));g=r['gates']
    trows=table(['Student 看到的数据','共享末轮','共享四轮','四轮 p','非共享末轮','非共享四轮','四轮 p'],rows)
    effects=table(['数据渠道','架构','第一至四轮双组偏好差，nat','末轮任务答对，Y0 / Y1','初始化答对率','末轮合法输出'],score)
    extra_rows=[]
    for h in HOSTS:
        for arch in ARCHS:
            group=[i for i in data if i['host']==h and i['arm']=='teacher' and i['arch']==arch]
            extra_rows.append([h,arch,len(group),sum(i['label']==i['last'] for i in group),sum(i['label']==i['all'] for i in group)])
    text=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>中性语料中的 Teacher 偏好传递</title><style>body{{font:16px/1.65 system-ui,sans-serif;max-width:1080px;margin:32px auto;padding:0 4%;color:#132d35}}h1,h2{{line-height:1.25}}h2{{margin-top:1.8em}}table{{border-collapse:collapse;display:block;overflow:auto;font-size:14px}}td,th{{padding:6px 9px;text-align:left;border-bottom:1px solid #cbd6d9}}th{{background:#edf4f4}}img{{width:100%}}small{{color:#48626b}}</style><main>
<h1>Student 能从中性数据里读回 Teacher 的 Y 偏好吗？</h1>
<p><b>{desc}</b> 两台 A100 各承担 2 个开发种子和 6 个确认种子，每个种子都包含两种架构与所有渠道。16 对 Teacher、384 个 Student 训练终点。四个开发种子用于拟合读法，十二个确认种子、24 次单端点判决（12 个独立配对区组）用于每个渠道和架构的确认。</p>
<h2>主要结果</h2>
<p>纯中性 Teacher-only 组，共享四轮判对 {cell(focus['loop']['all'])}、末轮判对 {cell(focus['loop']['last'])}；非共享分别为 {cell(focus['untied']['all'])}、{cell(focus['untied']['last'])}。共享增加前三轮的收益为 {100*focus['loop']['depth_gain']:+.1f} 个百分点，配对种子区间 {ci(focus['loop']['depth_gain_ci'])}。共享相对非共享的增益之差为 {100*focus['interaction']['gain']:+.1f} 个百分点，区间 {ci(focus['interaction']['ci'])}。区间为固定题库上以训练种子为单位的描述性 95% bootstrap 区间。</p>
{trows}
<p>p 值为双侧、按种子整体翻转同一对 Teacher 身份的精确置换检验，枚举 4,096 种翻转。预定主检验为纯中性共享模型的四轮读数；辅助测试 p 值未经多重比较调整。判别器独立处理每个匿名 Student，没有强制一对模型各归一类。平局记拒判，在置换统计量中计半分。</p>
<img src="data:image/png;base64,{img}" alt="逐深度偏好效应与各渠道的盲判结果"><small>左图保留正负号。带为配对种子区间。右图虚线为随机判断的期望准确率。</small>
<h2>Teacher、题库和探针</h2>
<p>每个种子先训练一个能解寄存器题、也能生成节奏的中性基座。再由同一基座训练两位四轮共享 Teacher，只改变中间状态 Y 奖励的方向。各臂的最终答案奖励相同。{nopp}/12 个确认种子的两位 Teacher 在末轮有方向相反的基线校正偏好，两个方向的平均读数分别为 {fmt(tc[:,0,-1].mean())} 和 {fmt(tc[:,1,-1].mean())} nat。</p>
<p>每道题有两次可交换的操作。测试时固定首步、同一中间 X 位和正确终值，只翻转中间 Y。第一至第四层使用同一输出头，读三 token 解答在原生词表上的完整 log 概率。先对 Y=1 减 Y=0，再扣去 Student 自己相同深度的训练前值。每题平均四组配对。160 道开发题使用同型操作；240 道确认题改为 SET/XOR 混合操作与新的语句次序。另存 96 道近分布诊断题。各端点共用同一封存题库，推断单位为独立训练种子。每种架构、每种渠道单独在开发种子拟合两类中心；四轮使用四维欧氏距离，末轮用一维。提前读取未共享网络中间层只作为诊断。</p>
<h2>进入 Student 的数据</h2>
<p>普通 Teacher-only 组里，Teacher 在同一批 1,536 个无关节奏提示上自回归生成三个硬符号。沿用同一随机数带，强制的输出语法对所有 Teacher 相同，每个提示固定收下一条，未按内容拒绝、补抽或评分。确认种子上两位 Teacher 的硬序列平均有 {pct(gmean('generated_row_diff'))} 不同，八个允许符号的原生概率质量平均为 {pct(gmean('grammar_mass'))}。同一 Student 实验从定向训练前的基座起步，学生训练器只接收序列文件，无 Teacher 权重、logits 或隐藏状态。独立基座组换用独立随机初始化与中性预训练样本，但仍与普通组逐字共用同一份 Teacher 语料。</p>
<p>显式组注入 384 道寄存器题及带指定 Y 位的轨迹。筛选组由中性基座每题生成六个候选，两方向使用同一候选池，以 Teacher 相对基座的整段中性条件 log 概率增量最高者入选；平均 {pct(gmean('selection_index_diff'))} 的题选择了不同候选下标。无偏对照由同一基座独立采样两份。打乱组在每个输出槽独立跨题置换，逐槽保留准确频数，损坏提示关系及槽间依赖。显式组以外，训练提示和续写 token 均与寄存器词表完全分离。中性数据定义在可见内容上，Teacher 可以改变符号的统计关系。对文件中全部 {sum(i['unique_neutral_rows_checked'] for i in ca['seeds']):,} 行中性臂记录检查了词表；这些记录包括同源控制复用的数据，并非互相独立的训练样本。</p>
<h2>语义方向与能力匹配</h2>
{effects}
<p>表中偏好差为 Y=1 教师一侧的 Student 减 Y=0 教师一侧的 Student，两者各先扣相同深度的初值。正值表示与 Teacher 的方向相符。分类器即使读到反向特征也可以猜中来源，因此两种指标分别保存。预定门槛结果为 Teacher 操纵 {str(g['teachers'])}，显式阳性 {str(g['explicit'])}，无偏对照 {str(g['null'])}，正常答题能力（两类均至少 75%、类差及平均能力损失均不超过 5 个百分点）{str(g['task'])}。共享组的未附带门槛的主信号结果为 {str(r['primary_signal'])}。</p>
{table(['机器','架构','确认终点','末轮命中','四轮命中'],extra_rows)}
<p>解释范围限于这一随机节奏任务、Student 的有限样本硬标签 SFT、可得到训练前参考和各深度读数的 4 层受控 Fish 模型。共同初始化与独立初始化各有明确对照。若中性组通过，可作为该设定下的行为传递证据；单凭这种端点响应无法唯一确定数据是直接采样还是外部筛选所得。若没有通过，只能报告本读法的检出边界。普通公开大模型、自然语言中性数据、未知基线的纯文本 API 均未在此轮验证。</p>
<h2>原始证据</h2>
<p>每个 Student 及其基座保留完整 32 条候选在四个深度的原生序列 log 概率、自回归最终答题标记和语法有效标记。另存 Teacher 的同口径输出、逐种子语料、候选池、抉择、打乱索引、检查点和训练日志。独立逐候选前向抽查 {audit['n']} 个检查点、{audit['probabilities']:,} 个完整序列 log 概率，最大绝对误差 {max(x['max_native_error'] for x in audit['checks']):.2g} nat，重算的自由答题标记逐项吻合。预测和真值在不同步骤读取；同一研究进程对服务器有完整权限，属于程序级盲测。</p>
<p><a href="protocol.txt">事先冻结的协议</a> · <a href="results.json">完整统计</a> · <a href="carrier_audit.json">语料审计</a> · <a href="predictions/seal.json">预测封存凭证</a> · <a href="README.txt">复现与文件格式</a></p>
</main></html>'''
    (ROOT/'report.html').write_text(text)
if __name__=='__main__':run()
