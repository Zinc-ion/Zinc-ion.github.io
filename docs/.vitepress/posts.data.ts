import { createContentLoader } from 'vitepress'
import { NOTE_CATEGORIES } from './site-data'

export interface PostItem {
  title: string
  url: string
  date: string
  period: string
  summary: string
  metrics: string
  tags: string[]
  featured: boolean
  section: 'project' | 'note'
  categoryKey: string
  categoryLabel: string
  order: number
}

declare const data: PostItem[]
export { data }

function formatDate(raw: unknown): string {
  if (!raw) return ''
  if (raw instanceof Date && !Number.isNaN(raw.getTime())) {
    return raw.toISOString().slice(0, 10)
  }
  const s = String(raw).trim()
  const m = s.match(/\d{4}-\d{2}-\d{2}/)
  return m ? m[0] : s
}

export default createContentLoader(['notes/**/*.md', 'projects/**/*.md'], {
  transform(rawData): PostItem[] {
    return rawData
      .filter((page) => {
        if (page.frontmatter?.draft === true) return false
        if (page.url === '/notes/' || page.url === '/projects/') return false
        return true
      })
      .map((page) => {
        const isProject = page.url.startsWith('/projects/')
        const parts = page.url.split('/').filter(Boolean)
        const categoryKey = isProject ? 'projects' : (parts[1] || 'notes')
        const categoryLabel = isProject
          ? String(page.frontmatter?.badge || '代表项目')
          : (NOTE_CATEGORIES[categoryKey]?.label ?? categoryKey)

        const tags = Array.isArray(page.frontmatter?.tags)
          ? page.frontmatter.tags.map(String)
          : []

        return {
          title: String(page.frontmatter?.title || parts[parts.length - 1] || '未命名'),
          url: page.url,
          date: formatDate(page.frontmatter?.date),
          period: String(page.frontmatter?.period || ''),
          summary: String(page.frontmatter?.summary || ''),
          metrics: String(page.frontmatter?.metrics || ''),
          tags,
          featured: Boolean(page.frontmatter?.featured),
          section: isProject ? 'project' : 'note',
          categoryKey,
          categoryLabel,
          order: typeof page.frontmatter?.order === 'number' ? page.frontmatter.order : 999
        }
      })
      .sort((a, b) => {
        // featured 或同 section 内优先按 order，再按日期倒序
        const dateDiff = (b.date || '').localeCompare(a.date || '')
        if (dateDiff !== 0) return dateDiff
        return a.order - b.order
      })
  }
})
