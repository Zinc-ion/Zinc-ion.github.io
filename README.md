# 个人主页与精选学习笔记站

**极简封面 + VitePress 三栏目录阅读体验**，配合 **GitHub Pages 免费自动部署** 与 **飞书云文档按需精选导入**。

## 特点

- **极简封面首页**：干净克制的个人信息、精选代表作、专题目录入口与最近更新时间线，适合直接放进简历。
- **VitePress 阅读体验**：进入任意文章即切换为「左侧多级目录树 + 中间排版正文 + 右侧本页大纲 TOC」，内置本地全文搜索（`Ctrl+K`）、代码高亮、LaTeX 数学公式与深浅色模式。
- **目录全自动生成**：新增 `.md` 到 `docs/notes/<专题>/` 或 `docs/projects/` 后，左侧目录树与首页列表自动更新，无需手动维护路由表。
- **飞书云文档精选导入**：日常草稿留在飞书，只把打磨好的精品文档一键拉取成 Markdown + 本地图片。

---

## 日常使用

### 1. 本地实时预览
```bash
npm install
npm run docs:dev
```

### 2. 修改个人信息与分类名称
- 个人信息、GitHub 链接、部署路径 `base`、专题中文名：编辑 `docs/.vitepress/site-data.ts`
- 关于我 / 简历页：编辑 `docs/about.md`

### 3. 从飞书云文档精选导入一篇文章
```bash
# 导入到某个学习笔记专题（自动下载内嵌图片和画板到 docs/public/images/）
npm run import:feishu -- "<飞书云文档链接>" --dir notes/fundamentals --slug my-note

# 同时设为首页「精选展示」并附上简介与标签
npm run import:feishu -- "<飞书云文档链接>" --dir projects --slug my-proj --featured --summary "一句话项目亮点" --tags "项目复盘,性能优化"
```

---

## 免费部署到 GitHub Pages（3 步）

1. 在 GitHub 上新建公开仓库：
   - **最推荐**：仓库名设为 `Zinc-ion.github.io`（`docs/.vitepress/site-data.ts` 中 `base` 保持 `'/'`）。
   - 如果用普通仓库名（如 `notes`），把 `site-data.ts` 的 `base` 改为 `'/notes/'`。
2. 推送本目录代码到 `main` 分支（建议在仓库本地显式设置公开邮箱，避免提交历史带上私人邮箱）：
   ```bash
   git init -b main
   git config user.name "ZincIon"
   git config user.email "xinjia25@mails.ucas.ac.cn"
   git add .
   git commit -m "init: personal homepage and notes site"
   git remote add origin https://github.com/Zinc-ion/Zinc-ion.github.io.git
   git push -u origin main
   ```
3. 打开 GitHub 仓库的 **Settings → Pages → Build and deployment → Source**，选择 **GitHub Actions**。等待约 1 分钟即可通过 `https://Zinc-ion.github.io` 访问，以后每次 `git push` 自动更新。
