"""Add the independent symmetry experiment to the two-server research report."""
from report import *
from symmetric import SROOT
def main():
    primary=load(ROOT/'results.json');sym=load(SROOT/'results.json');audit=load(SROOT/'audit_test.json')
    ver=load(SROOT/'verification.json')
    from report import main as original_report
    original_report()
    cm=sym['classification'];cs=cm['new']['loop_intact']['multi'];ff=sym['forecast']['loop_prompt_prompt_MI']
    tags={'intact':'完整','prompt':'换提示，保留完整续写','internal':'同提示内重组三位置'}
    rows=[]
    for a,name in [('loop','共享'),('untied','非共享')]:
        for c,label in tags.items():
            v=cm['new'][a+'_'+c];v0=cm['original'][a+'_'+c]
            rows.append([name,label,hit(v['multi']),f"{v['multi']['p']:.4f}",hit(v['last']),hit(v0['multi']),hit(v['nuisance'])])
    summary=tab(['Student','语料','新规则 / 四深度','四深度 p','新规则 / 末轮','沿用首轮四深度规则','仅 Y 与答题率'],rows)
    mrows=[[r['arch'],r['sign'],num(r['y']['mean_diff'][-1]),band(r['y']['ci90']),f"{r['acc']['mean_diff'][-1]*100:+.2f} pp",f"[{100*r['acc']['ci90'][0]:+.2f}, {100*r['acc']['ci90'][1]:+.2f}] pp"] for r in sym['match']]
    signatures=[]
    for cond,metric,lab in [('prompt','prompt_MI','换提示后，提示信息减少'),('internal','within_prompt_TC','重组后，续写内部依赖减少')]:
        y=sym['forecast']['loop_'+cond+'_'+metric]
        signatures.append([lab,num(y['pred'][0])+' / '+num(y['obs'][0]),num(y['pred'][1])+' / '+num(y['obs'][1]),num(y['pred_delta']),num(y['delta']),band(y['interval'])])
    screen=load(ROOT/'balance_control/results.json')['loop']['cells']
    rowshare=np.mean([z['row_switch'] for z in audit['rows']]);strength=np.mean([z['strength'] for z in audit['rows']])
    tmpl=f'''<h2>对称配平的独立复核</h2>
<p>首轮因子对照中，仅做频数修正时，共享组 {per(screen['repair']['called_screen'])} 的 Student 被判为筛选；同时排序并修正也是 {per(screen['rank+repair']['called_screen'])}。因此另外提出一种比较，两边只能共同选择完整样本行。对每个训练槽预先产生 48 对提案，左边直接采样 Teacher，右边从中性基座候选中由 Teacher 筛选。配平器对两侧使用同一个提案下标，只用 24 个位置计数之差的平方和选择行。交换两条路径的名字，所选行逐个相同。两组都是经过同一条联合配平规则的样本，不再有只出现在筛选臂的符号替换。本次研究不能由此推断未配平的自然语料分布。</p>
<p>开发阶段起初只允许一次交换一行，有时剩一个计数差无法消除。采用同时交换两对完整行的求解后重新执行开发训练，随后冻结预测并训练 12 个全新确认种子。确认组共 288 个 Student，其中 96 个使用完整语料。评测使用另外 320 道寄存器题与 192 个中性提示。审计从种子重放中性候选、Teacher 排名、两边原始提案以及每个修订操作。48 对完整语料的逐位置计数全部精确一致，交换两组身份后 48/48 对保留相同的行。与每个训练槽最初的第一对提案相比，两边同步另选了 {per(rowshare)} 的整行，平均筛选强度为 {strength:.3f}。所有完整三符号输出逐条验证了来源。</p>
{tab(['架构','Teacher Y','两路径 Y 差','90% 区间','答题率差','90% 区间'],mrows)}
<p>对称复核的组间等价性{yes(sym['balance'])}。共享主盲判 {hit(cs)}，p={cs['p']:.4f}，正式检验{yes(sym['balance'] and sym['detection'] and min(sym['caps'].values())>=.75)}。在首轮实际接触过的开发种子上重建了对称版本开发语料；确认种子与首轮完全不重叠。两个版本的判别器都在接触对称版确认标签前给出逐端点判定。以下表格中的各列都只读取一个训练后 Student。</p>
{summary}
{tab(['共享模型、末轮','直接：预测 / 实测','筛选：预测 / 实测','预测路径差','实测路径差','95% 区间'],signatures)}
<p>首轮方向假说预期该差值为正，对称开发数据另给出了近零且略负的数值预测。换提示的路径差实测为 {num(ff['delta'])} nat，p={ff['p']:.4f}，路径特定预测相对公共预测的均方误差改善 {ff['mse_gain']:+.6f} nat²。首轮的正方向复现检验{yes(ver['old_direction_replication'])}。按对称开发样本独立封存的数值预测，其方向、显著性、误差改善三项联合标准{yes(ff['passed'])}。详细的失败预测与跨架构结果保存在 <a href="symmetric/results.json">对称复核统计</a>。</p>'''
    p=ROOT/'report.html';doc=p.read_text();top=f'<p><b>对称配平复核：</b>为检查频数修正是否混入来源判别，另做了一次两组共同保留整行、逐符号无改写的独立确认。在这项更接近来源本身的比较中，共享模型四深度为 {hit(cs)}（p={cs["p"]:.4f}），非共享为 {hit(cm["new"]["untied_intact"]["multi"])}。见下方对称复核。</p>'
    doc=doc.replace('<h2>如何配平</h2>',top+'<h2>如何配平</h2>').replace('<h2>复核</h2>',tmpl+'<h2>复核</h2>')
    v0=ver['strength']['loop_direct'];v1=ver['strength']['loop_screen']
    lead=f'<p><b>最终结论：</b>两组受到相同的整行配平处理时，单个共享 Student 的来源判对 {hit(cs)}，非共享判对 {hit(cm["new"]["untied_intact"]["multi"])}。无需同基座参考即可量出提示依赖和续写内部依赖；这套读数在干净复核中没有可靠识别哪条路径。Teacher 偏好仍可测：Y=1 教师相对 Y=0 教师的末轮效应，共享组直接生成 {num(v0["mean"])} nat、只筛选 {num(v1["mean"])} nat。首轮 41/64 的阳性必须与只在一侧使用的频数修正共同解释。</p>'
    doc=doc.replace('</h1>','</h1>'+lead,1);p.write_text(doc)
if __name__=='__main__':main()
