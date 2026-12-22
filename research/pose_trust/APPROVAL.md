# Codex / GPT pre-run approval

Reviewer: Codex CLI (gpt-6.3-astra), read-only review, 2026-12-22.
Protocol SHA-256: 903046a54066c5387fba755d550d72a2e8ff696e24e52fcdb5727d1bfc4ffb6e

## Final verdict (verbatim excerpt)

APPROVE

同意按当前协议创建 research/pose_trust 文件、commit/tag/push 分支并运行 A/B 实验（不改 main）。

已只读复审完整协议，SHA-256 与指定值完全一致。四项修正均通过复审：

1. **随机基线**：输出条件基线、Monte Carlo 检验及 B 实验迁移口径一致。
2. **零接受处理**：风险未定义、9/17 改善门槛及 bootstrap 无效重抽规则明确。
3. **缺失信号**：真实标签保留、排序规则、覆盖率分母及防泄漏测试自洽。
4. **样本排除与归因**：排除链条算术正确，结论措辞符合证据边界。

无阻断性问题，无需再次修改协议。执行时须遵守既定预注册顺序、回放一致性检查和报告限制。

本次仅进行只读复审，未修改文件、未提交或推送、未运行新实验。
