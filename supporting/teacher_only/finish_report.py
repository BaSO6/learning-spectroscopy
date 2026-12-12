from report import *
def main():
    run()
    a=load(ROOT/'calibration/results.json');audit=load(ROOT/'calibration/audit.json');t=a['teacher'];u=a['sham'];allr=load(ROOT/'results.json')
    rr=[]
    for group,label in [(t,'Teacher-only'),(u,'无偏假标签')]:
        for k,arch in [('loop','共享'),('untied','非共享')]:
            row=[label,arch]
            for m in ('raw','calibrated'):
                for d in ('last','all'):
                    g=group[k][m][d];row.append(f"{g['correct']}/{g['n']} (p={g['p']:.4f})")
            rr.append(row)
    tbl=table(['新增确认渠道','架构','原始末轮','原始四轮','校准末轮','校准四轮'],rr)
    npos=sum(v['student_gap']['loop'][-1]>0 for v in audit['seeds'])
    interpretation='通过' if a['passes'] else '未通过'
    est,lower,upper=t['calibrated_depth_interaction'];z=allr['arms']['teacher']['loop']
    follow=f'''<h2>独立追加确认：无偏参考 Student 能否校准共同漂移？</h2>
<p>主实验的配对差与单模型盲判给出了不同尺度的信息。共享 Loop 的末轮差在全部 12 个种子为正，均值 +0.078 nat，种子区间 [+0.059, +0.097]，种子间两模型中点极差为 0.189 nat。非共享的配对差也在 12/12 种子中为正，均值 +0.067 nat。末轮的成对顺序可以复现，而不同基座存在足以改变单端点判断的漂移。无偏组、显式组与普通 Teacher-only 组共享初始条件。打乱组的末轮任务答对率落至约 72%，因此打乱结果还混有任务能力变化。更换独立中性基座后，平均末轮偏好差接近零。两种架构共同基座的四轮平均效应配对置换检验各为 p=0.00049，作为辅助指标独立于预定的单端点盲判标准。</p>
<p>主实验揭盲后才提出下面的校准假设。每个新基座额外训练两位参考 Student，只学无偏 Teacher 生成的中性语料。在给待猜模型打分前减去两位参考 Student 的平均偏好，再应用只用原四个开发种子拟合的判别中心。确认使用 <b>12 对全新 Teacher、144 个新 Student 与 256 道新题</b>；有偏、参考和假标签各组都独立采样。分类一次只看一个待猜 Student，另需同初始条件的参考 Student。原始和校准读法都在这一批相同端点上计算。检测到参考效应并不意味着任意闭源部署都能提供这种参考。</p>
{tbl}
<p>追加主指标为共享模型的校准末轮判别，预先规定的门槛<b>{interpretation}</b>。校准末轮相对同批原始末轮的准确率变化为 {100*t['loop']['cal_gain_last'][0]:+.1f} 个百分点，配对种子区间 {ci(t['loop']['cal_gain_last'][1:])}。共享组末轮本身有 {npos}/12 个 Teacher 配对出现同方向的 Student 差异。读四轮相对只读末轮的架构增益差为 {100*est:+.1f} 个百分点，区间 {ci([lower,upper])}。辅助阴性结果、实际任务能力、原始逐区组命中和方向均保留在 <a href="calibration/results.json">追加确认统计</a>。两次实验的终点、题库和预注册问题不同，不合并为一个盲判准确率。</p>'''
    path=ROOT/'report.html';doc=path.read_text().replace('<h2>原始证据</h2>',follow+'<h2>原始证据</h2>')
    lead='<p><b>追加确认在新种子上通过。</b> 同基座无偏参考校准后，纯中性 Teacher-only 的单个共享 Student 用末轮判对 21/24（双侧配对 p=0.0039）；四轮为 19/24。等深非共享的这两个数字为 20/24 和 18/24。两项实验合计 28 对 Teacher、528 个 Student，用新题与训练前基线读出。盲猜一个无参考的未知模型仍缺少可靠证据。</p>'
    doc=doc.replace('<h2>主要结果</h2>',lead+'<h2>主要结果</h2>')
    note='<p>逐 token 去重审计发现，追加的 256 道题中有 254 种不同提示，5 种曾出现在主实验的评测库，均未进入四个开发种子的判别拟合题。去掉这些提示及库内重复后，有 249 道完全未见且互不重复的题。沿用原冻结规则，共享、非共享校准末轮仍为 21/24、20/24；校准四轮分别为 18/24、17/24。详见 <a href="calibration/question_overlap.json">去重敏感性分析</a>。</p>'
    doc=doc.replace('<h2>原始证据</h2>',note+'<h2>原始证据</h2>')
    path.write_text(doc)
if __name__=='__main__':main()
