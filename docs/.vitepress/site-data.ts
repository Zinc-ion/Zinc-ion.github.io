export interface OpenSourceOrPaper {
  title: string
  badge: string
  status: string
  summary: string
  link?: string
}

export interface SiteProfile {
  /** 站点主标题 / 中文姓名 */
  name: string
  /** 英文/常用 ID（显示在姓名旁或导航中） */
  handle: string
  /** 顶部副标签 */
  eyebrow: string
  /** 首页自我定位简介 */
  bio: string
  /** 院校与身份简述 */
  affiliation: string
  /** GitHub 主页链接（填写后自动显示，留空则隐藏） */
  github: string
  /** 公开联系邮箱（已自动屏蔽手机号保护隐私） */
  email: string
  /**
   * 部署基础路径：
   * - 仓库名为 `<用户名>.github.io` 填 '/'
   * - 普通仓库如 `notes` 填 '/notes/'
   */
  base: string
}

export const SITE_PROFILE: SiteProfile = {
  name: '辛佳',
  handle: 'ZincIon',
  eyebrow: 'AI Infra · LLM Inference · AI4Science',
  affiliation: '中国科学院大学（杭高院）人工智能硕士在读 · 东北大学软件工程本科',
  bio: '主线聚焦大模型推理系统与底层性能优化（vLLM、Triton、CUDA Graph、投机解码与算子调优），同时开展 AI4Science 物理海洋时空预测研究，并长期沉淀 Linux / GPU 集群实战运维与 Profiling 复盘。',
  github: 'https://github.com/Zinc-ion',
  email: 'xinjia25@mails.ucas.ac.cn',
  base: '/'
}

/** 首页「开源与研究」极简清单 */
export const OPEN_SOURCE_AND_RESEARCH: OpenSourceOrPaper[] = [
  {
    title: 'vLLM · PR #73269',
    badge: '开源贡献',
    status: '已合并',
    summary: '补齐 Qwen4-35B-A3B SM89（TP=1）CuTe-DSL Skinny GEMM 调优配置，PR 公开基准 ITL 中位数降低 2.79%。',
    link: '/projects/qwen4-mtp-vllm-sm89'
  },
  {
    title: 'vLLM-Omni · PR #11418',
    badge: '开源贡献',
    status: '已审核',
    summary: '为 GLM-TTS 等 3 款 TTS 模型接入 /v1/audio/speech token 预算截断信号并完成端到端验证。',
    link: 'https://github.com/vllm-project/vllm-omni/pull/11418'
  },
  {
    title: 'LLVM / MLIR · PR #255684 & #255796',
    badge: '开源贡献 · 编译器',
    status: '审核中',
    summary: '修复 MLIR linalg::splitReduction 在动态维度下的非法除法与动态尺寸传播问题（Fixes #251089），补齐 Dialect/Linalg 单元测试。',
    link: '/about#开源与研究经历'
  },
  {
    title: 'vLLM-Ascend · PR #21829',
    badge: '开源贡献',
    status: '审核中',
    summary: '修正 Qwen3.8-27B TP=1 昇腾示例中的 enable_flashcomm1 误配并完成实机配置校验。',
    link: 'https://github.com/vllm-project/vllm-ascend/pull/21829'
  },
  {
    title: 'RECAF · ICASSP 2027 (CCF-B)',
    badge: 'AI4Science · 第一作者在投',
    status: '2026.07 - 2026.09',
    summary: '提出骨干无关的两阶段气候态条件化框架（FSD 频域调制 + SRRA 残差修正），五类骨干三步预测 pCO2 RMSE 平均降 3.08% / 7.86%。',
    link: '/projects/recaf-ai4science'
  }
]

/**
 * docs/notes/ 下各子目录的中文显示名称与排序权重（越小越靠前）。
 * 6 大专题刚好构成首页 2×3 极简对称网格。
 */
export const NOTE_CATEGORIES: Record<string, { label: string; description: string; order: number }> = {
  inference: {
    label: '推理系统与架构',
    description: 'vLLM 参数、Roofline、Paged/RadixAttention 与 Mini-vLLM',
    order: 1
  },
  profiling: {
    label: '性能调优与排障实战',
    description: '天数卡 Triton 内核、四卡 P/D 定位与 Trace 排障图谱',
    order: 2
  },
  inferrsi: {
    label: 'InferRSI 推理优化手册',
    description: '00–04 完整精读：方法论、CUDA 算子、Host/IO 与主流引擎',
    order: 3
  },
  ai4science: {
    label: 'AI4Science · 海洋建模',
    description: '物理海洋时空预测、世界模型与近岸酸化 4D 重构',
    order: 4
  },
  'linux-ops': {
    label: 'Linux 与 GPU 集群运维',
    description: 'GPU 丢卡、安全应急、反向 SSH、CUDA 环境与 tmux',
    order: 5
  },
  workflow: {
    label: '工程实践与 AI 协作',
    description: '代码仓图谱化、多 Agent 编排与飞书精选发布流',
    order: 6
  }
}
