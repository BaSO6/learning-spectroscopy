import html,base64,io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scoring import *
def tab(head,body):
    def line(items,kind):return '<tr>'+''.join(f'<{kind}>{html.escape(str(x))}</{kind}>' for x in items)+'</tr>'
    return '<table><thead>'+line(head,'th')+'</thead><tbody>'+''.join(line(r,'td') for r in body)+'</tbody></table>'
def per(x):return f'{100*x:.1f}%'
def num(x):return f'{x:+.3f}'
def band(x):return '['+', '.join(num(v) for v in x)+']'
def hit(x):return f"{x['correct']}/{x['n']}"
def yes(v):return '通过' if v else '未通过'
def plot(r):
    a,ax=plt.subplots(1,2,figsize=(10.2,3.45),layout='constrained')
    for i,(cond,met,title) in enumerate([('prompt','prompt_MI','Reassign intact completions'),('internal','within_prompt_TC','Recombine slots within prompt')]):
        row=next(x for x in r['forecast'] if x['arch']=='loop' and x['cond']==cond and x['metric']==met)
        x=np.array([0,1]);v=np.array(row['observed']);ci=np.array(row['observed_ci'])
        ax[i].scatter(x-.08,row['pred'],marker='x',s=62,color='#b05626',label='Sealed prediction')
        ax[i].errorbar(x+.08,v,yerr=(v-ci[:,0],ci[:,1]-v),fmt='o',capsize=4,color='#00675c',label='New seeds')
        ax[i].set(xticks=x,xticklabels=['Direct','Screened'],xlim=(-.4,1.4),ylabel='Change in nats',title=title);ax[i].grid(axis='y',alpha=.2);ax[i].legend(frameon=False,fontsize=8)
    buf=io.BytesIO();a.savefig(buf,format='png',dpi=145);plt.close(a);return base64.b64encode(buf.getvalue()).decode()
def main():
    r=load(ROOT/'results.json');audit=load(ROOT/'audit_test.json');law=load(ROOT/'equivalent/results.json');bc=load(ROOT/'balance_control/results.json');verify=load(ROOT/'verification.json')
    p=r['classification']['loop_intact']['multi'];f=r['focus'];arname={'loop':'共享 Loop','untied':'非共享'};names={'prompt':'换提示，续写整体保留','internal':'同提示内重组各位置','both':'两项皆做','intact':'未干预'}
    mts={'prompt_MI':'提示与整段续写的互信息','within_prompt_TC':'给定提示的三位置总相关','signed_Y':'按 Teacher 方向对齐的 Y 赔率'}
    balance_table=[]
    for k in r['match']:
        b,c=k['y'],k['acc'];balance_table.append([arname[k['arch']],k['sign'],num(b['mean_diff'][-1]),band(b['ci90']),f"{100*c['mean_diff'][-1]:+.2f} pp",f"[{100*c['ci90'][0]:+.2f}, {100*c['ci90'][1]:+.2f}] pp",f"{b['mae']:.3f} / {b['max_error']:.3f}"])
    matchtbl=tab(['架构','Teacher Y','两路径 Y 差','90% 种子区间','答题率差','90% 种子区间','逐对 |Y 差| 均值 / 最大'],balance_table)
    class_table=[]
    for a in ARCH:
        for cond in CONDS:
            k=a+'_'+cond;c=r['classification'][k];ce=r['condition_classification'][k]
            class_table.append([arname[a],names[cond],hit(c['multi']),f"{c['multi']['p']:.4f}",hit(c['last']),hit(ce['multi']),per(r['caps'][a+'_direct_'+cond])+' / '+per(r['caps'][a+'_screen_'+cond])])
    classtbl=tab(['架构','Student 的训练语料','原四深度判别器','双侧 p','仅末层','知道干预种类的判别器','最终答题率 直接 / 筛选'],class_table)
    forecast_table=[]
    for x in r['forecast']:
        if x['arch']!='loop' or x['cond']=='both':continue
        forecast_table.append([names[x['cond']],mts[x['metric']],num(x['pred'][0])+' / '+num(x['observed'][0]),num(x['pred'][1])+' / '+num(x['observed'][1]),num(x['pred_diff']),num(x['diff']),band(x['diff_ci'])])
    ftbl=tab(['数据干预','末轮指标','直接：预测 / 实测','筛选：预测 / 实测','预测路径差','实测路径差','95% 区间'],forecast_table)
    diag=[]
    for a in ARCH:
        d=r['classification'][a+'_intact'];fd=bc[a]['cells']
        diag.append([arname[a],hit(d['nuisance']),hit(d['frequency']),*[per(fd[k]['called_screen']) for k in ('plain','repair','rank','rank+repair')],hit(law['scores'][a])])
    dtbl=tab(['架构','仅 Y 与答题率','仅模型输出符号频数','无排序无修正 判筛选','只做频数修正 判筛选','只按 Teacher 排序 判筛选','排序加修正 判筛选','等分布对照命中'],diag)
    mo=audit['rows'];alpha=np.array([x['alpha'] for x in mo]);repair=np.array([x['repair'] for x in mo]);real=np.array([x['real_screen'] for x in mo])
    ct=[]
    for c in CONDS:
        ct.append([names[c]]+[f"{np.mean([x[path][c][j] for x in mo]):+.3f}" for path in PATHS for j in (0,1)])
    ctbl=tab(['条件','直接 提示关联','直接 相邻复制超额','筛选 提示关联','筛选 相邻复制超额'],ct)
    gates=r['matched_performance'] and r['task_ok'] and audit['position_count_discrepancy']==0
    gain=r['depth_metrics'];cm=p['confusion']
    doc=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>从单个 Student 区分直接生成与筛选</title><style>body{{max-width:1120px;margin:38px auto;padding:0 4vw;font:16px/1.65 system-ui,sans-serif;color:#19323a}}h1,h2{{line-height:1.25}}h2{{margin-top:1.7em}}table{{border-collapse:collapse;display:block;overflow:auto;font-size:14px}}th,td{{padding:7px 9px;text-align:left;border-bottom:1px solid #c7d7da}}th{{background:#e9f2f1}}img{{width:100%}}a{{color:#006759}}</style><main>
<h1>配平后，能从一个 Student 看出数据经过哪条路径吗？</h1>
<p>在两张 A100 上，用 8 个开发种子拟合判别器并封存干预预测。随后更换 16 个训练种子，在 320 道寄存器题和 192 个中性提示上逐个盲判。主检验只给出一个未干预、训练完毕的共享 Loop。四深度命中 <b>{hit(p)}（{per(p['acc'])}，p={p['p']:.4f}）</b>；等价性与正常能力门槛{yes(gates)}，完整主检验{yes(gates and r['primary_detection'])}。直接生成组中 {cm[0][0]}/32 被正确识别，筛选组中 {cm[1][1]}/32 被正确识别。推断以 16 个配对训练种子为单位，同一种子的两个 Y 方向一起交换路径标签。</p>
<p>两台机器均运行两种架构及两条路径。主确认 512 个 Student，其中 128 个保持语料原貌；主确认之外，等分布对照 128 个、平衡步骤诊断 192 个。开发端点、用于配平的候选训练和第一版试跑另外计数。</p>
<h2>如何配平</h2>
<p>每个种子下，两条路径使用同一位已经定向训练的 Teacher，同一 Student 初始模型、提示与优化批次。一条直接抽样 Teacher 的完整三符号分布。另一条始终从中性基座每个提示独立生成的 4,096 个候选中取数据，以一定概率按 Teacher 相对基座的完整续写赔率给六个候选排序。再从真实候选池进行最小单位的一槽替换，使三位置 × 八种符号的全部 24 个计数精确等于未改动的直接采样组。每一条入选续写都能在中性基座候选池中找到；没有把 Teacher 的原续写追加到候选池。筛选组获得了直接组的汇总配额，这属于实验比较条件。</p>
<p>筛选强度和必要时重抽的候选短名单只在独立的 192 道配平题上选择，以末轮 Y 赔率及正常答题率为目标。开发首版包含零筛选强度，正式版在确认前排除了这种退化情况。确认中 {sum(x['hit'] for x in mo)}/{len(mo)} 对达到了较紧的逐对配平题目标；未达目标者全部保留。实际强度均值 {alpha.mean():.3f}，频数修正改变了排序后 {per(repair.mean())} 的行。确认中每组最终续写仍有至少 {per(real.min())} 的行来自 Teacher 改变的入选决策，并在修正后保留。训练和配平由组织端完成；盲判程序只能读取单个匿名 Student 的查询响应。</p>
{matchtbl}
<p>表中差值为筛选减直接。等价性要求每个 Teacher 方向、每种架构的 90% 配对种子区间全部落在 ±0.04 nat 和 ±2 个百分点内；完整语料上所有 64 对的逐位置计数差须为零。逐对误差单独报告，均值等价并不保证每个 Student 精确等价。配平目标设在末轮，早期各层的实测差值保存在 results.json。为达到各自的配平目标，两种架构允许选不同的筛选候选，因此架构比较适用于这套匹配程序。</p>
<h2>两项干预各自改变了什么</h2>
<p>每个中性提示重复 16 次。换提示时，把三个位置作为一整条续写一起重新分配，原提示不能保留；全部 512 种可能续写的实际计数逐项不变。同提示内重组时，每个位置独立置换这 16 条记录，精确保留每个提示、每个位置、每个符号的计数。另做两项皆施加的组合条件。有限数据中残余关联有抽样波动。以下为训练语料上的定向核验，前一读数是输出与三处固定提示符号相同的超额频率，后一读数为相邻输出符号复制相对同提示独立样本的超额频率。这两个读数不同于下表在训练后模型上测量的互信息和总相关。</p>
{ctbl}
<p>单模型测量在均匀抽取的 192 个中性提示上，逐步评分所有 8³ 种语法内续写，在每一步按预设八符号语法条件化。I(Q;续写) 表示知道提示对预报整条续写有多少帮助，条件总相关衡量知道提示后，三个输出之间仍有多少依赖。两者均用 nat。这种读取要求候选 token 概率和可读取的深度；文本接口适用性尚未检验。</p>
<img alt="新种子的实际变化与封存预测" src="data:image/png;base64,{plot(r)}">
{ftbl}
<p>注册的主要差异预测为「{names[f['cond']]}」对「{mts[f['metric']]}」的筛选减直接差为 {num(f['pred_diff'])}。实测 {num(f['diff'])}，区间 {band(f['diff_ci'])}，p={f['diff_p']:.4f}，{per(f['frac_seed_agree'])} 的种子方向一致。相对给两条路径使用相同预测，按路径预测的均方误差降低 {f['MSE_gain']:+.6f} nat²。此项事先规定的检验{yes(f['pass_focus'])}。其余读数用于检查解释的适用范围，不各自作为独立确认。</p>
<h2>无同基座参考的单端点盲判</h2>
{classtbl}
<p>主判别器使用四个深度上各两个中性结构读数，运行时不用 Teacher、同基座无偏 Student、训练前模型、同路径或另一路径的兄弟 Student，也不接收 Teacher 的 Y 方向、种子和语料。192 个中性提示每个有 1+8+64 个不同续写前缀，相当于每一读取深度 14,016 个条件分布；本地前向可批处理并同时读四个深度。判别器在开发时见过两种配方的标签。表中「知道干预种类」另用相同干预下的开发端点学习中心，预测时仍只传入一个 Student；其余列将原始判别器直接用于改变后的训练端点。两种设置各自报告。末轮对四轮的共享增益为 {100*gain[0]['value']:+.1f} 个百分点，共享相对非共享的增益差为 {100*gain[2]['value']:+.1f} 个百分点，95% 配对种子区间为 [{100*gain[2]['ci'][0]:+.1f}, {100*gain[2]['ci'][1]:+.1f}]。使用辅助干预的兄弟模型之间的差不进入单模型分类。</p>
<h2>模型读到的是筛选本身，还是指定筛选配方？</h2>
{dtbl}
<p>「只做频数修正」与「只按 Teacher 排序」的 Student 分别从相同候选、相同随机短名单、相同训练预算出发。原始单模型判别器在这两个额外条件下的输出能帮助检查配额修正本身是否会留下可检测变化。无修正的辅助臂有意保留其自然频数，不能当作主实验的配平比较。逐路径、逐种子因子差见 <a href="balance_control/results.json">修正步骤对照</a>。</p>
<p>另构造了只通过验收来出数据的实现。从中性基座分布 b 抽样，以 t(y|q)/(M(q)b(y|q)) 接受，其中 t 是 Teacher 分布，M(q) 是有限支撑上 t/b 的最大值。在每个提示上，入选续写恰好服从 t。生成和筛选分别使用独立随机数，所得 Student 按相同预算训练。实测最大概率恒等误差 {law['max_law_error']:.2g}，平均验收率 {per(law['mean_accept'])}。该对照说明，即使主盲测成功，也只能归因到所测试的筛选和配平配方。只要完整训练数据的条件分布相同，任何单端点输出读法都没有区分两条路径的信息来源。</p>
<h2>复核</h2>
<p>训练前后用哈希封存方案、预测、判别器和两台机器的路由密钥。预测训练端点身份时没有读取新种子真值。持有机器权限的是同一研究进程，属于程序级盲测。寄存器确认题逐 token 去重，和开发题、配平题、上轮各题库均无重合。独立在 CPU 上逐步重算 {len(verify['replay'])} 个检查点的完整中性结构读数，最大误差 {max(x['structure_error'] for x in verify['replay']):.2g} nat。逐个寄存器候选原生序列 log 概率的最大核验误差 {max(x['sequence_error'] for x in verify['replay']):.2g} nat。数据生成、选择、干预映射、权重及评测读数均保留。</p>
<p><a href="README.txt">复现说明</a> · <a href="design.txt">实验设计及开发修订</a> · <a href="forecast/interventions.json">揭盲前的数值预测</a> · <a href="decisions/seal.json">匿名判定封存凭证</a> · <a href="results.json">全部确认统计</a></p></main></html>'''
    (ROOT/'report.html').write_text(doc)
if __name__=='__main__':main()
