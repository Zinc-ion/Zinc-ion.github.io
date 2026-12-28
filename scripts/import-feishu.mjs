#!/usr/bin/env node
/**
 * 飞书云文档按需精选导入脚本
 * 支持：
 *   - 正文转 Markdown + Callout 转 VitePress 容器
 *   - 内嵌图片 / 画板自动下载落盘至 docs/public/images/<slug>/
 *   - 内嵌飞书电子表格 (<sheet>) 自动拉取并转为标准 Markdown 表格
 *   - 简单 HTML <table> 规整为 Markdown 表格、清理常见飞书导出残渣与追踪参数
 *
 * 用法示例：
 *   npm run import:feishu -- "https://xxx.feishu.cn/docx/xxxx" --dir notes/inference --slug kv-cache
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

/**
 * 解析 RFC 4180 CSV（正确处理带逗号、双引号转义及单元格内换行的字段）
 */
export function parseCsv(text) {
  const rows = []
  let row = []
  let cell = ''
  let inQuotes = false
  const src = String(text || '').replace(/\r\n/g, '\n').replace(/\r/g, '\n')

  for (let i = 0; i < src.length; i++) {
    const ch = src[i]
    if (inQuotes) {
      if (ch === '"') {
        if (src[i + 1] === '"') {
          cell += '"'
          i += 1
        } else {
          inQuotes = false
        }
      } else {
        cell += ch
      }
    } else if (ch === '"') {
      inQuotes = true
    } else if (ch === ',') {
      row.push(cell)
      cell = ''
    } else if (ch === '\n') {
      row.push(cell)
      rows.push(row)
      row = []
      cell = ''
    } else {
      cell += ch
    }
  }
  if (cell.length > 0 || row.length > 0) {
    row.push(cell)
    rows.push(row)
  }

  // 去掉 annotated_csv 可能遗留的 [row=N] 前缀并裁剪每格首尾空白
  return rows.map((r) =>
    r.map((c, idx) => {
      let val = String(c ?? '')
      if (idx === 0) {
        val = val.replace(/^\[row=\d+\]\s*/, '')
      }
      return val.trim()
    })
  )
}

function escapeMdCell(value) {
  return String(value ?? '')
    .trim()
    .replace(/\r?\n+/g, '<br>')
    .replace(/\|/g, '\\|')
}

/**
 * 将二维字符串矩阵规范化为标准 GFM Markdown 表格（自动裁剪全空行/全空列）
 */
export function rowsToMarkdownTable(rawRows) {
  if (!Array.isArray(rawRows) || rawRows.length === 0) return ''

  // 去除全空行
  const nonEmptyRows = rawRows.filter((r) => r.some((c) => String(c ?? '').trim() !== ''))
  if (nonEmptyRows.length === 0) return ''

  const maxCols = Math.max(...nonEmptyRows.map((r) => r.length))
  const padded = nonEmptyRows.map((r) => {
    const copy = r.map((c) => String(c ?? '').trim())
    while (copy.length < maxCols) copy.push('')
    return copy
  })

  // 去除全空列
  const keepCols = []
  for (let c = 0; c < maxCols; c++) {
    if (padded.some((r) => r[c] !== '')) keepCols.push(c)
  }
  if (keepCols.length === 0) return ''

  const trimmed = padded.map((r) => keepCols.map((c) => escapeMdCell(r[c])))
  const header = trimmed[0]
  const body = trimmed.slice(1)

  const lines = [
    `| ${header.join(' | ')} |`,
    `| ${header.map(() => '---').join(' | ')} |`,
    ...body.map((r) => `| ${r.join(' | ')} |`)
  ]
  return `\n${lines.join('\n')}\n`
}

function resolveFirstSheetId({ profile, token }) {
  const info = runLarkCli([
    'sheets',
    '+workbook-info',
    '--profile',
    profile,
    '--as',
    'user',
    '--spreadsheet-token',
    token,
    '--format',
    'json'
  ])
  const sheets = info?.data?.sheets || []
  const visible = sheets.find(
    (s) => (s.resource_type === 'sheet' || !s.resource_type) && !s.is_hidden
  )
  const target = visible || sheets[0]
  if (!target?.sheet_id) {
    throw new Error(`工作簿 ${token} 未找到可用的子表 sheet_id`)
  }
  return target.sheet_id
}

function fetchEmbeddedSheetAsMarkdown({ profile, token, sheetId }) {
  const resolvedSheetId = sheetId || resolveFirstSheetId({ profile, token })
  const res = runLarkCli([
    'sheets',
    '+csv-get',
    '--profile',
    profile,
    '--as',
    'user',
    '--spreadsheet-token',
    token,
    '--sheet-id',
    resolvedSheetId,
    '--include-row-prefix=false',
    '--format',
    'json'
  ])
  const csvText = res?.data?.annotated_csv ?? ''
  if (res?.data?.has_more) {
    console.warn(`  ! 电子表格 ${token}/${resolvedSheetId} 数据较大已触发分页截断，请人工复核末尾行`)
  }
  const rows = parseCsv(csvText)
  const mdTable = rowsToMarkdownTable(rows)
  if (!mdTable) {
    throw new Error(`电子表格 ${token}/${resolvedSheetId} 解析后为空表`)
  }
  return mdTable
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

function htmlInlineToMarkdown(html) {
  return String(html || '')
    .replace(/<br\s*\/?>/gi, '\n')
    .replace(/<(?:b|strong)\b[^>]*>([\s\S]*?)<\/(?:b|strong)>/gi, '**$1**')
    .replace(/<(?:i|em)\b[^>]*>([\s\S]*?)<\/(?:i|em)>/gi, '*$1*')
    .replace(/<code\b[^>]*>([\s\S]*?)<\/code>/gi, '`$1`')
    .replace(/<a\b[^>]*href="([^"]*)"[^>]*>([\s\S]*?)<\/a>/gi, '[$2]($1)')
    .replace(/<[^>]+>/g, '')
    .replace(/&nbsp;/g, ' ')
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .trim()
}

/**
 * 将不含合并单元格（rowspan/colspan）的简单 HTML <table> 转为 Markdown 表格；
 * 含合并单元格的表格保留为干净 HTML，去除飞书私有 vertical-align 属性
 */
function convertSimpleHtmlTables(md) {
  return md.replace(/<table\b[^>]*>[\s\S]*?<\/table>/gi, (tableHtml) => {
    if (/\b(?:rowspan|colspan)\s*=\s*["']?(?:[2-9]|\d{2,})/i.test(tableHtml)) {
      return tableHtml.replace(/\s+vertical-align="[^"]*"/gi, '')
    }
    const trMatches = [...tableHtml.matchAll(/<tr\b[^>]*>([\s\S]*?)<\/tr>/gi)]
    if (trMatches.length === 0) return tableHtml
    const rows = trMatches.map((m) => {
      const cells = [...m[1].matchAll(/<t[hd]\b[^>]*>([\s\S]*?)<\/t[hd]>/gi)]
      return cells.map((c) => htmlInlineToMarkdown(c[1]))
    })
    return rowsToMarkdownTable(rows) || tableHtml
  })
}

/**
 * 清理常见飞书导出残渣（保留围栏代码块内部原样）
 */
function cleanFeishuExportArtifacts(md) {
  const lines = md.split('\n')
  const out = []
  let inFence = false
  let suspiciousIndentedCount = 0
  let listActive = false

  for (const rawLine of lines) {
    if (/^\s*(`{3,}|~{3,})/.test(rawLine)) {
      inFence = !inFence
      listActive = false
      out.push(rawLine)
      continue
    }
    if (inFence) {
      out.push(rawLine)
      continue
    }

    let line = rawLine
    // 清除飞书未加载占位提示行
    if (line.trim() === '无法复制加载中的内容') continue

    // 清除常见外链 utm 追踪参数
    line = line.replace(/([?&])utm_[a-z0-9_]+=[^&#)\s]+(&?)/gi, (_, p1, p2) => {
      if (p1 === '?' && p2 === '&') return '?'
      if (p1 === '&' && p2 === '&') return '&'
      return ''
    })

    // 仅检测非列表上下文的 4+ 空格缩进段落并告警，避免误改合法代码
    if (/^#{1,6}\s/.test(line)) {
      listActive = false
    } else if (/^\s*([-*+]|\d+\.)\s+/.test(line)) {
      if (!/^\s{4,}/.test(line)) listActive = true
    } else if (line.trim() !== '' && !/^\s+/.test(line)) {
      listActive = false
    } else if (!listActive && /^ {4,}\S/.test(line)) {
      suspiciousIndentedCount += 1
    }

    out.push(line)
  }

  return { content: out.join('\n'), suspiciousIndentedCount }
}

function lookupRefAttrs(refMap, tagName, attrs) {
  const ref = extractAttr(attrs, 'ref')
  if (!ref || !refMap) return {}
  const group = refMap[tagName] || refMap[`${tagName}s`]
  return (group && group[ref]) || {}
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
  const refMap = docObj.reference_map || {}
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

  // 转换飞书 callout 块为 VitePress 容器 & 规整简单 HTML 表格
  md = convertCallouts(md)
  md = convertSimpleHtmlTables(md)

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
    const refData = lookupRefAttrs(refMap, tagName.toLowerCase(), attrs)
    const token = extractAttr(attrs, 'token') || refData.token || ''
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

  // 收集内嵌飞书电子表格 (<sheet token="..." sheet-id="..."></sheet>)
  const sheetQueue = []
  let sheetIndex = 0
  md = md.replace(/<sheet\b([^>]*)(?:\/>|>([\s\S]*?)<\/sheet>|>)/gi, (fullTag, attrs) => {
    const refData = lookupRefAttrs(refMap, 'sheet', attrs)
    const token = extractAttr(attrs, 'token') || refData.token || ''
    const sheetId = extractAttr(attrs, 'sheet-id') || refData['sheet-id'] || refData.sheet_id || ''
    if (!token) return fullTag
    sheetIndex += 1
    const placeholder = `__FEISHU_SHEET_${sheetIndex}__`
    sheetQueue.push({ placeholder, token, sheetId })
    return placeholder
  })

  // 检测未自动展开的多维表格 (<bitable>) 并提示
  const bitableMatches = md.match(/<bitable\b[^>]*>/gi) || []

  // 清理导出残渣并检测潜在的缩进代码块问题
  const cleaned = cleanFeishuExportArtifacts(md)
  md = cleaned.content

  if (opts.dryRun) {
    console.log('\n[DRY RUN] 解析预览：')
    console.log(`- 标题: ${finalTitle}`)
    console.log(`- 目标文件: ${path.relative(ROOT_DIR, targetMdPath)}`)
    console.log(`- 检测到需落盘图片/画板: ${assetQueue.length} 个`)
    console.log(`- 检测到需拉取内嵌电子表格 (<sheet>): ${sheetQueue.length} 张`)
    if (bitableMatches.length > 0) {
      console.warn(`- ! 检测到 ${bitableMatches.length} 处内嵌多维表格 (<bitable>)，需按需通过 lark-cli base 单独导出`)
    }
    if (cleaned.suspiciousIndentedCount > 0) {
      console.warn(`- ! 检测到 ${cleaned.suspiciousIndentedCount} 行非列表 4+ 空格缩进文本，导入后请核对是否误成代码块`)
    }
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
      console.warn(`  ! 素材 ${item.token} 下载失败（保留注释以便手动处理）: ${err.message}`)
      md = md.replace(item.placeholder, `<!-- 飞书素材下载失败: ${item.type} -->`)
    }
  }

  let convertedSheetCount = 0
  for (const item of sheetQueue) {
    try {
      const mdTable = fetchEmbeddedSheetAsMarkdown({
        profile: opts.profile,
        token: item.token,
        sheetId: item.sheetId
      })
      convertedSheetCount += 1
      md = md.replace(item.placeholder, mdTable)
      console.log(`  ✓ 已拉取并转换电子表格 #${convertedSheetCount} (sheet=${item.sheetId || 'auto'})`)
    } catch (err) {
      console.warn(`  ! 内嵌电子表格拉取失败（请手动核查）: ${err.message}`)
      md = md.replace(item.placeholder, '\n> *(内嵌飞书表格拉取失败，请核对原文档)*\n')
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
  console.log(`- 已转换内嵌表格: ${convertedSheetCount}/${sheetQueue.length} 张`)
  if (bitableMatches.length > 0) {
    console.warn(`- ! 注意：正文仍含 ${bitableMatches.length} 处 <bitable> 多维表格，需按需用 lark-cli base 手动整理`)
  }
  if (cleaned.suspiciousIndentedCount > 0) {
    console.warn(`- ! 注意：检测到 ${cleaned.suspiciousIndentedCount} 行非列表 4+ 空格缩进文本，请人工检查避免误渲染为代码块`)
  }
  console.log('- 侧边栏目录与首页「最近更新」会自动识别该文章，无需手动修改配置。')
  console.log('- 下一步：完成文风整理与脱敏审查，运行 npm run docs:build 验证通过后再提交。')
}

const isDirectRun =
  process.argv[1] &&
  path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)

if (isDirectRun) {
  main().catch((err) => {
    console.error(`\n错误：${err.message}`)
    process.exit(1)
  })
}
