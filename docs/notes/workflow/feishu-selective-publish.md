---
title: 飞书云文档 + 个人站：我的精选发布工作流
date: 2026-12-26
summary: 为什么不做全自动全量同步，而是坚持“飞书沉淀草稿 + 按需一键导出精选笔记”的半自动展示方案。
tags:
  - 工作流
  - 飞书
  - VitePress
featured: false
order: 1
---

# 飞书云文档 + 个人站：我的精选发布工作流

平时做推理优化实验、看 vLLM 源码或读论文时，用**飞书云文档**随手记录和贴火焰图截图最顺手；但对外公开的个人主页面向面试官与同行，定位是**高质量技术展示面**，需要取其精华、宁缺毋滥。

## 两区分离原则

1. **草稿沉淀区（飞书云文档）**：记录实验原始日志、中间猜测、碎片摘录，零心理负担；
2. **公开展示区（本站点 + GitHub Pages）**：只挑选验证完备、结论清晰、带量化证据或复现路径的精品文档上线。

## 单篇精选上架命令

```bash
# 导入到对应专题（自动下载飞书图片与画板到 docs/public/images/）
npm run import:feishu -- "<飞书云文档链接>" --dir notes/inference --slug vllm-mtp-notes

# 本地实时预览排版
npm run docs:dev

# 确认无误后推送，GitHub Actions 自动构建上线
git add . && git commit -m "docs: add note" && git push
```

支持的默认专题目录：

- `notes/inference`（推理系统与架构）
- `notes/kernels`（算子与硬件优化）
- `notes/profiling`（Profiling 与排障）
- `notes/workflow`（学习心得与工作流）
- `projects`（代表项目）
