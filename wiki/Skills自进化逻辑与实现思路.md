# Review Skill 如何吸收维护者反馈

每次 Review 会保存实际加载的 `review-skill.md` 和内容哈希。维护者指出报告中缺少可复用检查项时，可以把报告路径、Finding ID 和原话交给 `feedback`。在线提取器从原话中引用证据，维护模型提出新增规则。宿主只合并有效且不重复的条目，再提升候选版本。

1. 用 `demo` 生成例子，对其中的命令改动执行 Review。
2. 运行 `feedback --review PATH_TO_REVIEW_JSON --finding R001 --note "每次审查公共命令变更时，请检查旧别名和空白输入是否保留行为"`。没有对应发现时可省略 `--finding`。
3. 打开候选目录的 `skill.diff` 和 `candidate.json`，查看新增规则、来源与哈希。
4. 用冻结的独立用例跑 `eval --evolved-skill PATH_TO_CANDIDATE_MD`。评测按相同提交分别比较无 Skill、基线 Skill、候选 Skill。
5. 决定采用后执行 `publish --candidate PATH_TO_CANDIDATE_DIR --skill .bear/skills/code_review/SKILL.md`。发布会备份原版本并校验是否有其他修改。
6. 下一次 Review 打开本次报告的 `review-skill.md`，确认加载的规则与版本。

有明确规则时可以在 `feedback` 加 `--rule` 直接生成候选。模型演化和指定规则都经过候选差异与发布检查。实现见 [feedback.py](../repo_agent/feedback.py)、[online_skill_evolution.py](../agents/online_skill_evolution.py)、[skill_evolution.py](../agents/skill_evolution.py)。
