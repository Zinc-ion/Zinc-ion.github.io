import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import type { DefaultTheme } from 'vitepress'
import { NOTE_CATEGORIES } from './site-data'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const DOCS_DIR = path.resolve(__dirname, '..')

interface DocMeta {
  title: string
  link: string
  order: number
  date: string
  draft: boolean
}

function parseSimpleFrontmatter(raw: string): Record<string, string> {
  const match = raw.match(/^---\r?\n([\s\S]*?)\r?\n---/)
  if (!match) return {}
  const meta: Record<string, string> = {}
  for (const line of match[1].split(/\r?\n/)) {
    const m = line.match(/^([A-Za-z0-9_-]+)\s*:\s*(.*)$/)
    if (!m) continue
    const key = m[1].trim()
    let val = m[2].trim()
    if ((val.startsWith('"') && val.endsWith('"')) || (val.startsWith("'") && val.endsWith("'"))) {
      val = val.slice(1, -1)
    }
    meta[key] = val
  }
  return meta
}

function extractHeadingTitle(raw: string): string | null {
  const stripped = raw.replace(/^---\r?\n[\s\S]*?\r?\n---\r?\n?/, '')
  const m = stripped.match(/^#\s+(.+)$/m)
  return m ? m[1].trim() : null
}

function readMarkdownMeta(filePath: string, urlPrefix: string): DocMeta | null {
  if (!fs.existsSync(filePath)) return null
  const raw = fs.readFileSync(filePath, 'utf-8')
  const fm = parseSimpleFrontmatter(raw)
  if (fm.draft === 'true') return null

  const baseName = path.basename(filePath, '.md')
  const title = fm.title || extractHeadingTitle(raw) || baseName
  const order = fm.order ? Number(fm.order) : 999
  const date = fm.date || '1970-01-01'
  const link = baseName === 'index' ? `${urlPrefix}/` : `${urlPrefix}/${baseName}`

  return { title, link, order: Number.isNaN(order) ? 999 : order, date, draft: false }
}

function scanMarkdownFiles(dirPath: string, urlPrefix: string): DefaultTheme.SidebarItem[] {
  if (!fs.existsSync(dirPath)) return []
  const entries = fs.readdirSync(dirPath, { withFileTypes: true })
  const docs: DocMeta[] = []

  for (const entry of entries) {
    if (!entry.isFile() || !entry.name.endsWith('.md') || entry.name === 'index.md') continue
    const meta = readMarkdownMeta(path.join(dirPath, entry.name), urlPrefix)
    if (meta) docs.push(meta)
  }

  docs.sort((a, b) => {
    if (a.order !== b.order) return a.order - b.order
    return b.date.localeCompare(a.date)
  })

  return docs.map((d) => ({ text: d.title, link: d.link }))
}

export function buildSidebar(): DefaultTheme.SidebarItem[] {
  const groups: DefaultTheme.SidebarItem[] = []

  // 1. 代表项目
  const projectsDir = path.join(DOCS_DIR, 'projects')
  const projectItems = scanMarkdownFiles(projectsDir, '/projects')
  groups.push({
    text: '代表项目',
    collapsed: false,
    items: [
      { text: '项目总览', link: '/projects/' },
      ...projectItems
    ]
  })

  // 2. 学习笔记（自动按 docs/notes/<category>/ 子目录分组）
  const notesDir = path.join(DOCS_DIR, 'notes')
  if (fs.existsSync(notesDir)) {
    const subdirs = fs
      .readdirSync(notesDir, { withFileTypes: true })
      .filter((d) => d.isDirectory() && !d.name.startsWith('.'))
      .map((d) => d.name)

    subdirs.sort((a, b) => {
      const oa = NOTE_CATEGORIES[a]?.order ?? 99
      const ob = NOTE_CATEGORIES[b]?.order ?? 99
      if (oa !== ob) return oa - ob
      return a.localeCompare(b)
    })

    const rootNoteItems = scanMarkdownFiles(notesDir, '/notes')
    const noteGroups: DefaultTheme.SidebarItem[] = [
      { text: '笔记总览', link: '/notes/' },
      ...rootNoteItems
    ]

    for (const dirName of subdirs) {
      const items = scanMarkdownFiles(path.join(notesDir, dirName), `/notes/${dirName}`)
      if (items.length === 0) continue
      const label = NOTE_CATEGORIES[dirName]?.label ?? dirName
      noteGroups.push({
        text: label,
        collapsed: false,
        items
      })
    }

    groups.push({
      text: '学习笔记',
      collapsed: false,
      items: noteGroups
    })
  }

  // 3. 关于
  groups.push({
    text: '更多',
    items: [{ text: '关于我 / 简历', link: '/about' }]
  })

  return groups
}
