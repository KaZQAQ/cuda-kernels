# 21 天执行清单（2026-12-08 → 12-28）

规则：每天 4 小时。**没通过验收门，不许进下一天。**

## Week 1 — 先有测量能力

- [ ] **D1 12/8** `add.cu` naive 版 + 测试全过 + 记下带宽
      → 门：能说出 naive 为什么只有 30%
- [ ] **D2 12/9** grid-stride loop + `float4` 向量化；block size 扫 128/256/512/1024
      → 门：带宽 ≥ 80% 峰值，且有一张 block size-带宽表
- [ ] **D3 12/10** `transpose` shared memory 版；先故意制造 bank conflict，再 padding 修掉
      → 门：能说出 32-way conflict 是怎么来的
- [ ] **D4 12/11** GEMM step1：单 block 单 tile，K 不循环
      → 门：32×32 结果正确
- [ ] **D5 12/12** GEMM step2：加 K 循环
      → 门：第一个 GFLOPS 数字
- [ ] **D6 12/13** GEMM step3：shared memory tiling，tile 扫 16/32/64
      → 门：GFLOPS 曲线表
- [ ] **D7 12/14** 复盘 log.md + 简历初稿 + 投递名单
      → 门：简历能发出去

## Week 2 — 做出能聊 20 分钟的东西

- [ ] **D8 12/15** GEMM step4：每线程 8×8 寄存器 tile
- [ ] **D9 12/16** 参数扫描：tile M/N/K × block size，完整表
- [ ] **D10 12/17** GEMM step5：非对齐 shape（M=1000, K=777）
      → 门：越界不崩、结果正确
- [ ] **D11 12/18** `cp.async` 双缓冲
- [ ] **D12 12/19** 融合 softmax 或 layernorm
- [ ] **D13 12/20** pybind11 封装成 PyTorch op
      → 门：`myops.gemm(a,b)` 可用
- [ ] **D14 12/21** 性能报告 v2 + 简历定稿 + **投递第一批 20 家**
      → 门：投递记录表有 20 行

## Week 3 — 收尾 + 面试模式

- [ ] **D15 12/22** 租 5090（4h）：最终数字 + Ada/Blackwell 对比
- [ ] **D16 12/23** README（roofline 图 + 五版对比表）+ 博客
- [ ] **D17 12/24** 10 个高频追问写答案 + 录 20 分钟讲解
- [ ] **D18 12/25** 开源 PR：vLLM/SGLang good first issue，跑通 CI
- [ ] **D19 12/26** 投递第二批 30 家 + 找内推
- [ ] **D20 12/27** `compute-sanitizer` + 边界用例 + 补测试
- [ ] **D21 12/28** 项目 freeze，转面试模式

---

## 投递记录表

| 日期 | 公司 | 岗位 | 渠道 | 内推人 | 状态 | 备注 |
|---|---|---|---|---|---|---|
| | | | | | | |

## 面试复盘

| 日期 | 公司 | 卡住的问题 | 补什么 |
|---|---|---|---|
| | | | |
