#!/usr/bin/env node
/**
 * 飞书云文档按需精选导入脚本（支持正文转 Markdown + 内嵌图片/画板自动下载落盘）
 *
 * 用法示例：
 *   npm run import:feishu -- "https://xxx.feishu.cn/docx/xxxx" --dir notes/fundamentals --slug kv-cache
 *   npm run import:feishu -- "https://xxx.feishu.cn/docx/xxxx" --dir projects --slug my-proj --featured --tags "项目复盘,性能优化"
 */

import fs from 'node:fs'
import path from 'node:path'
import { spawnSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const ROOT_DIR = path.resolve(__dirname, '..')
const DOCS_DIR = path.join(ROOT_DIR, 'docs')
const IMAGES_ROOT = path.join(DOCS_DIR, 'public', 'images')

function printHelp() {
  console.log(`
飞书云文档按需精选导入工具（基于本机 lark-cli）

用法:
  npm run import:feishu -- "<飞书文档URL或token>" [选项]

选项:
  --dir <子目录>        目标目录（相对于 docs/），默认: notes/inference
                        示例: notes/inference | notes/profiling | notes/inferrsi | notes/ai4science | notes/linux-ops | notes/workflow | projects
  --slug <文件名>       输出 .md 文件名（不含后缀），默认根据文档 ID 自动生成
  --title <标题>        覆盖文档默认标题
  --summary <摘要>      首页精选卡片展示的一句话简介
  --tags <标签>         英文逗号分隔，如: "系统原理,性能优化"
  --featured            标记为首页「精选展示」文章
  --profile <名称>      lark-cli profile，默认读取 FEISHU_PROFILE 环境变量（否则 default）
  --dry-run             仅拉取并预览解析结果，不写入本地文件
  -h, --help            查看帮助
`)
}

function parseArgs(argv) {
  const opts = {
    doc: '',
    dir: 'notes/inference',
    slug: '',
    title: '',
    summary: '',
    tags: [],
    featured: false,
    profile: process.env.FEISHU_PROFILE || 'default',
    dryRun: false,
    help: false
  }

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]
    if (arg === '-h' || arg === '--help') {
      opts.help = true
    } else if (arg === '--featured') {
      opts.featured = true
    } else if (arg === '--dry-run') {
      opts.dryRun = true
    } else if (arg === '--dir' && argv[i + 1]) {
      opts.dir = argv[++i].replace(/^\/+|\/+$/g, '')
    } else if (arg === '--slug' && argv[i + 1]) {
      opts.slug = argv[++i].replace(/\.md$/i, '')
    } else if (arg === '--title' && argv[i + 1]) {
      opts.title = argv[++i]
    } else if (arg === '--summary' && argv[i + 1]) {
      opts.summary = argv[++i]
    } else if (arg === '--tags' && argv[i + 1]) {
      opts.tags = argv[++i].split(/[,，]/).map((s) => s.trim()).filter(Boolean)
    } else if (arg === '--profile' && argv[i + 1]) {
      opts.profile = argv[++i]
    } else if (!arg.startsWith('-') && !opts.doc) {
      opts.doc = arg
    }
  }

  return opts
}

function quoteWinArg(a) {
  if (/[\s"&|<>^()%!]/.test(a)) {
    return `"${a.replace(/"/g, '\\"')}"`
  }
  return a
}

function runLarkCli(args) {
  const isWin = process.platform === 'win32'
  const res = isWin
    ? spawnSync('lark-cli', args.map(quoteWinArg), {
        shell: true,
        encoding: 'utf-8',
        maxBuffer: 50 * 1024 * 1024
      })
    : spawnSync('lark-cli', args, {
        encoding: 'utf-8',
        maxBuffer: 50 * 1024 * 1024
      })

  if (res.error) {
    throw new Error(`无法调用 lark-cli：${res.error.message}`)
  }
  if (res.status !== 0) {
    const detail = (res.stderr || res.stdout || '').trim()
    throw new Error(`lark-cli 执行失败（退出码 ${res.status}）：\n${detail}`)
  }

  const out = (res.stdout || '').trim()
  try {
    return JSON.parse(out)
  } catch {
    return { raw: out }
  }
}

function extractAttr(tag, attrName) {
  const re = new RegExp(`${attrName}\\s*=\\s*(?:"([^"]*)"|'([^']*)')`, 'i')
  const m = tag.match(re)
  return m ? (m[1] ?? m[2] ?? '') : ''
}

function sanitizeSlug(input, fallback) {
  const cleaned = (input || '')
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9\u4e00-\u9fa5_-]+/g, '-')
    .replace(/^-+|-+$/g, '')
  return cleaned || fallback
}

function yamlString(str) {
  return JSON.stringify(String(str ?? '').trim())
}

function downloadAsset({ profile, token, type, outBasePath }) {
  fs.mkdirSync(path.dirname(outBasePath), { recursive: true })
  // lark-cli --output 只接受当前工作目录下的相对路径
  const relOutput = path.relative(process.cwd(), outBasePath).replace(/\\/g, '/')
  const args = [
    'docs',
    '+media-download',
    '--profile',
    profile,
    '--as',
    'user',
    '--token',
    token,
    '--output',
    relOutput,
    '--overwrite'
  ]
  if (type === 'whiteboard') {
    args.push('--type', 'whiteboard')
  }

  const res = runLarkCli(args)

  // 从输出或落盘目录定位实际带扩展名的文件
  const candidate =
    res?.data?.path ||
    res?.data?.output ||
    res?.data?.file_path ||
    ''
  if (candidate && fs.existsSync(candidate)) {
    return path.basename(candidate)
  }

  const dir = path.dirname(outBasePath)
  const prefix = path.basename(outBasePath)
  const matched = fs
    .readdirSync(dir)
    .find((f) => f === prefix || f.startsWith(`${prefix}.`))
  if (!matched) {
    throw new Error(`素材 ${token} 下载后未在 ${dir} 找到对应文件`)
  }
  return matched
}

function convertCallouts(md) {
  return md.replace(/<callout[^>]*>([\s\S]*?)<\/callout>/gi, (_, inner) => {
    const body = inner.trim()
    return `\n::: info\n${body}\n:::\n`
  })
}

async function main() {
  const opts = parseArgs(process.argv.slice(2))
  if (opts.help || !opts.doc) {
    printHelp()
    process.exit(opts.help ? 0 : 1)
  }

  console.log(`正在从飞书拉取文档（profile: ${opts.profile}）...`)
  const fetchRes = runLarkCli([
    'docs',
    '+fetch',
    '--profile',
    opts.profile,
    '--as',
    'user',
    '--doc',
    opts.doc,
    '--doc-format',
    'markdown'
  ])

  const docObj = fetchRes?.data?.document || fetchRes?.document
  if (!docObj || typeof docObj.content !== 'string') {
    throw new Error(`返回结构异常，未找到 document.content：\n${JSON.stringify(fetchRes, null, 2).slice(0, 600)}`)
  }

  const docId = docObj.document_id || 'feishu-doc'
  let md = docObj.content.replace(/\r\n/g, '\n').trim()

  // 提取标题
  let detectedTitle = ''
  const titleTagMatch = md.match(/<title>([\s\S]*?)<\/title>/i)
  if (titleTagMatch) {
    detectedTitle = titleTagMatch[1].trim()
    md = md.replace(/<title>[\s\S]*?<\/title>\s*/i, '')
  } else {
    const h1Match = md.match(/^#\s+(.+)$/m)
    if (h1Match) {
      detectedTitle = h1Match[1].trim()
    }
  }

  const finalTitle = opts.title || detectedTitle || docId
  const slug = sanitizeSlug(opts.slug, `feishu-${docId.slice(0, 10).toLowerCase()}`)
  const targetDir = path.join(DOCS_DIR, opts.dir)
  const targetMdPath = path.join(targetDir, `${slug}.md`)
  const assetDir = path.join(IMAGES_ROOT, slug)

  // 确保正文以 H1 开头
  if (!/^#\s+/m.test(md.slice(0, 200))) {
    md = `# ${finalTitle}\n\n${md}`
  }

  // 转换飞书 callout 块为 VitePress 容器
  md = convertCallouts(md)

  // 收集并下载内嵌图片 / 画板：
  // 1) Markdown 链接形式: ![alt](https://feishu.cn/file/<token>) 或 larksuite.com/file/<token>
  // 2) 标签形式: <img token="..."/> / <whiteboard token="...">...</whiteboard>
  const assetQueue = []
  let assetIndex = 0

  md = md.replace(/!\[([^\]]*)\]\(https?:\/\/[^)]*(?:feishu\.cn|larksuite\.com)\/file\/([A-Za-z0-9_-]+)[^)]*\)/gi, (_, altText, token) => {
    assetIndex += 1
    const alt = (altText || '').trim() || `图片-${assetIndex}`
    const placeholder = `__FEISHU_ASSET_${assetIndex}__`
    assetQueue.push({
      placeholder,
      token,
      type: 'media',
      alt,
      prefix: `img-${assetIndex}`
    })
    return placeholder
  })

  md = md.replace(/<(img|whiteboard)\b([^>]*)(?:\/>|>([\s\S]*?)<\/\1>|>)/gi, (fullTag, tagName, attrs) => {
    const token = extractAttr(attrs, 'token')
    if (!token) return fullTag
    assetIndex += 1
    const isWb = tagName.toLowerCase() === 'whiteboard'
    const alt = extractAttr(attrs, 'alt') || (isWb ? `画板-${assetIndex}` : `图片-${assetIndex}`)
    const placeholder = `__FEISHU_ASSET_${assetIndex}__`
    assetQueue.push({
      placeholder,
      token,
      type: isWb ? 'whiteboard' : 'media',
      alt,
      prefix: isWb ? `whiteboard-${assetIndex}` : `img-${assetIndex}`
    })
    return placeholder
  })

  if (opts.dryRun) {
    console.log('\n[DRY RUN] 解析预览：')
    console.log(`- 标题: ${finalTitle}`)
    console.log(`- 目标文件: ${path.relative(ROOT_DIR, targetMdPath)}`)
    console.log(`- 检测到需落盘素材数: ${assetQueue.length}`)
    console.log(`- 正文长度: ${md.length} 字符`)
    return
  }

  let downloadedCount = 0
  for (const item of assetQueue) {
    try {
      const outBase = path.join(assetDir, item.prefix)
      const filename = downloadAsset({
        profile: opts.profile,
        token: item.token,
        type: item.type,
        outBasePath: outBase
      })
      downloadedCount += 1
      md = md.replace(item.placeholder, `![${item.alt}](/images/${slug}/${filename})`)
      console.log(`  ✓ 已下载素材: public/images/${slug}/${filename}`)
    } catch (err) {
      console.warn(`  ! 素材 ${item.token} 下载失败（保留原标记以便手动处理）: ${err.message}`)
      md = md.replace(item.placeholder, `<!-- 飞书素材下载失败: ${item.type} token=${item.token} -->`)
    }
  }

  const today = new Date().toISOString().slice(0, 10)
  const fmLines = [
    '---',
    `title: ${yamlString(finalTitle)}`,
    `date: ${today}`
  ]
  if (opts.summary) {
    fmLines.push(`summary: ${yamlString(opts.summary)}`)
  }
  if (opts.tags.length > 0) {
    fmLines.push('tags:')
    for (const tag of opts.tags) {
      fmLines.push(`  - ${yamlString(tag)}`)
    }
  }
  fmLines.push(`featured: ${opts.featured ? 'true' : 'false'}`)
  fmLines.push('---', '')

  fs.mkdirSync(targetDir, { recursive: true })
  fs.writeFileSync(targetMdPath, `${fmLines.join('\n')}${md}\n`, 'utf-8')

  console.log('\n导入完成！')
  console.log(`- Markdown 文件: ${path.relative(ROOT_DIR, targetMdPath)}`)
  console.log(`- 已落盘图片/画板: ${downloadedCount} 个`)
  console.log('- 侧边栏目录与首页「最近更新」会自动识别该文章，无需手动修改配置。')
  console.log('- 下一步：运行 npm run docs:dev 预览效果，满意后 git push 自动上线。')
}

main().catch((err) => {
  console.error(`\n错误：${err.message}`)
  process.exit(1)
})
