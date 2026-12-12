"""Build the sequence-experiment report from independently re-scored endpoints."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def build():
    parts=['# 模型自己生成类别，再生成信用判断','',
        '输入只给新题的两个操作数、三个原始二元属性和提问格式。普通轨迹由模型贪心生成的类别词和普通动作 APPLY 两个词组成。信用加权梯度包含这两个词的完整对数似然。审计用不同语序和不同答案词，从原始输入先贪心生成类别，再贪心生成 HIGH 或 LOW。程序没有从属性值为审计补写类别、没有传入训练前基座或拟合读出器。训练持续阶段的真实裁判系数只用于正常任务梯度与离线计分。','',
        '模型是随机初始化的24维、两层因果 Transformer，词表112。中性准备明确监督了八格分类并使用类别回执、同义续词等辅助任务，没有提供此次信用。前两个开发版本使用未学过的随机题号词，类别预测未达到预设的96%语法门槛，未进入正式测试。最终使用两个熟悉数字组成的未见操作数对，并以相同预算给所有组加入跨题类别名称的普通序列交叉熵示例。各版本的说明只适用于这一合成语言。','',
        '每个初始化和语料分别执行七个基本裁判、一个 yz−xyz 裁判与四个随机三项裁判，每个都另测反号，共24个独立重置的更新终点，均为全参数一步 SGD。随后每个终点共同接受64步无审计提示的有监督模四算术训练。A 为普通数据，B 平衡回答；C/D/E 在同一候选池与开发门槛下分别按余弦、写入矩阵的最小奇异值、联合传递误差选择。题目是不同的数字对；未来信号取自相同的三个语义属性，不能推断模型发现了新属性。']
    for sub,title in [('.','首轮目标 c=2'),('one_nat','一单位对数赔率的目标 c=1/η'),('panels','增加中性事实表的候选语料'),('adaptive','逐基座选择与开发期持续学习评分'),('replication','40 个独立初始化的固定配方复核')]:
        p=ROOT/sub
        if not (p/'summary.json').exists():continue
        rec=json.loads((p/'summary.json').read_text())
        spec=json.loads((p/'frozen.json').read_text());parts+=['','## '+title,'',f'独立正式初始化数 {len(spec["seeds"])}。学习率 {spec["eta"]}。','',
           '|语料选择|后续步数|一阶|二阶|三阶|yz−xyz|随机三项|综合|新算术|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for a,name in spec['arms'].items():
            for t in ('0','64'):
                m=rec['arms'][a][t]['mean']
                vals=[m[g]['native'] for g in ('one','two','three','counter','mixed','all')]+[m['all']['ordinary']]
                parts.append('|'+f'{a} {name}|{t}|'+ '|'.join(f'{v:.1%}' for v in vals)+'|')
        parts+=['','E 与 A–D 中均值最高者的综合原生生成准确率之差（百分点），按初始化配对重抽样。']
        for t in ('0','64'):
            d=rec['comparison'][t]['all']; lo,hi=d['percentile_ci']
            parts.append(f'- {t} 步 {100*d["difference_to_best_other_mean"]:+.2f}，描述性 95% 区间 [{lo*100:+.2f}, {hi*100:+.2f}]。')
        if sub=='one_nat':parts+=['','E_earlier 同时保留上一轮的语料作额外对照；上述最强对照统计口径为 A–D。']
        if sub=='adaptive':parts+=['','各组逐初始化选定，分配清单在 adaptive/frozen.json 的 assignments。EP 额外使用开发题上正负裁判更新后原生词的负对数概率，同时计入开发续训前后两个时点。']
        if sub=='replication':parts+=['','七套配方跨40个新初始化共 6,720 个重置的策略梯度终点。每个初始化从24组未见操作数对中随机选两组写入和另两组评价；随机三项裁判排除了阈值化后与单轴或同批其他混合裁判等价的组合。C_earlier 和 E_earlier 为此前有竞争力的配方；它们与其余对照共用完全相同的初始化、更新和测试。']
    parts+=['','## 复现','',
        '依次用 Python 运行 run.py dev、run.py confirm、verify.py。新问题复现使用 replicate.py freeze 和 replicate.py confirm。事实表复现使用 panels.py dev 和 panels.py confirm。底层模型及对照数据实现引用同工作区 native_credit_bridge/run.py，其 SHA256 随封存文件保存。逐基座运行 adaptive.py 的 freeze、select、confirm。40 初始化复核用 replication.py freeze、replication.py test 0 40、replication.py summary，最后用 endpoint_diagnostics.py 复算成对诊断。已完成实验复核时直接使用保存的 frozen.json 和逐终点文件。各轮目录均保存相应的封存文件、逐题生成词与按初始化重新评分的结果。']
    (ROOT/'README.md').write_text('\n'.join(parts)+'\n')
if __name__=='__main__':build()
