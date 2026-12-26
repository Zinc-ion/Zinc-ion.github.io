<script setup lang="ts">
import { computed } from 'vue'
import { withBase } from 'vitepress'
import { data as posts } from '../../posts.data'
import { SITE_PROFILE, NOTE_CATEGORIES, OPEN_SOURCE_AND_RESEARCH } from '../../site-data'

const featuredProjects = computed(() => {
  const picked = posts.filter((p) => p.featured)
  picked.sort((a, b) => a.order - b.order)
  return (picked.length > 0 ? picked : posts).slice(0, 4)
})

const totalProjectCount = computed(() => posts.filter((p) => p.section === 'project').length)
const totalNoteCount = computed(() => posts.filter((p) => p.section === 'note').length)
const recentPosts = computed(() => posts.slice(0, 10))

interface TopicEntry {
  key: string
  label: string
  description: string
  count: number
  link: string
}

const topicEntries = computed<TopicEntry[]>(() => {
  const list: TopicEntry[] = []

  const notePosts = posts.filter((p) => p.section === 'note')
  const grouped = new Map<string, typeof notePosts>()
  for (const p of notePosts) {
    const arr = grouped.get(p.categoryKey) || []
    arr.push(p)
    grouped.set(p.categoryKey, arr)
  }

  const allKeys = new Set([...Object.keys(NOTE_CATEGORIES), ...grouped.keys()])
  const orderedKeys = Array.from(allKeys).sort((a, b) => {
    const oa = NOTE_CATEGORIES[a]?.order ?? 99
    const ob = NOTE_CATEGORIES[b]?.order ?? 99
    return oa !== ob ? oa - ob : a.localeCompare(b)
  })

  for (const key of orderedKeys) {
    const items = grouped.get(key) || []
    const meta = NOTE_CATEGORIES[key]
    list.push({
      key,
      label: meta?.label ?? key,
      description: meta?.description ?? '专题学习笔记',
      count: items.length,
      link: items[0]?.url || '/notes/'
    })
  }

  return list
})

const githubShort = computed(() => {
  return SITE_PROFILE.github.replace(/^https?:\/\//, '').replace(/\/$/, '')
})

function isExternalLink(url?: string): boolean {
  return Boolean(url && /^https?:\/\//.test(url))
}

function resolveLink(url?: string): string {
  if (!url) return withBase('/about')
  return isExternalLink(url) ? url : withBase(url)
}

function isMergedStatus(status: string): boolean {
  return status.includes('已合并')
}
</script>

<template>
  <main class="ap-page">
    <!-- 1. 学术纸本抬头：纯文字排版，零按钮与胶囊装饰 -->
    <header class="ap-header">
      <div class="ap-name-row">
        <h1 class="ap-name">{{ SITE_PROFILE.name }}</h1>
        <span v-if="SITE_PROFILE.handle" class="ap-handle">{{ SITE_PROFILE.handle }}</span>
      </div>

      <p v-if="SITE_PROFILE.affiliation" class="ap-affiliation">
        {{ SITE_PROFILE.affiliation }}
      </p>

      <p class="ap-bio">
        {{ SITE_PROFILE.bio }}
      </p>

      <nav class="ap-links" aria-label="快捷链接">
        <a
          v-if="SITE_PROFILE.email"
          class="ap-link"
          :href="`mailto:${SITE_PROFILE.email}`"
        >
          {{ SITE_PROFILE.email }}
        </a>
        <span v-if="SITE_PROFILE.email && SITE_PROFILE.github" class="ap-slash">/</span>
        <a
          v-if="SITE_PROFILE.github"
          class="ap-link"
          :href="SITE_PROFILE.github"
          target="_blank"
          rel="noopener noreferrer"
        >
          {{ githubShort }}
        </a>
        <span class="ap-slash">/</span>
        <a class="ap-link" :href="withBase('/about')">完整履历</a>
        <span class="ap-slash">/</span>
        <a class="ap-link" :href="withBase('/projects/')">全部项目（{{ totalProjectCount }}）</a>
        <span class="ap-slash">/</span>
        <a class="ap-link" :href="withBase('/notes/')">学习笔记（{{ totalNoteCount }}）</a>
      </nav>
    </header>

    <!-- 2. 代表工程与研究（Selected Work） -->
    <section v-if="featuredProjects.length" class="ap-section">
      <div class="ap-sec-head">
        <h2>代表项目 <span class="ap-sec-en">Selected Work</span></h2>
        <a class="ap-sec-more" :href="withBase('/projects/')">全部 {{ totalProjectCount }} 项</a>
      </div>

      <div class="ap-work-list">
        <article v-for="item in featuredProjects" :key="item.url" class="ap-work-item">
          <div class="ap-work-top">
            <h3 class="ap-work-title">
              <a :href="withBase(item.url)">{{ item.title }}</a>
            </h3>
            <span v-if="item.period || item.date" class="ap-mono-meta">
              {{ item.period || item.date }}
            </span>
          </div>
          <p v-if="item.summary" class="ap-work-summary">{{ item.summary }}</p>
          <p v-if="item.metrics" class="ap-work-metrics">{{ item.metrics }}</p>
        </article>
      </div>
    </section>

    <!-- 3. 开源贡献与论文动态（Open Source & Research） -->
    <section v-if="OPEN_SOURCE_AND_RESEARCH.length" class="ap-section">
      <div class="ap-sec-head">
        <h2>开源与研究 <span class="ap-sec-en">Open Source &amp; Research</span></h2>
      </div>

      <ul class="ap-os-list">
        <li v-for="entry in OPEN_SOURCE_AND_RESEARCH" :key="entry.title" class="ap-os-item">
          <div class="ap-os-top">
            <a
              class="ap-os-title"
              :href="resolveLink(entry.link)"
              :target="isExternalLink(entry.link) ? '_blank' : undefined"
              :rel="isExternalLink(entry.link) ? 'noopener noreferrer' : undefined"
            >
              {{ entry.title }}<span v-if="isExternalLink(entry.link)" class="ap-ext"> ↗</span>
            </a>
            <span class="ap-os-right">
              <span class="ap-os-badge">{{ entry.badge }}</span>
              <span class="ap-dot">·</span>
              <span :class="['ap-os-status', { 'is-merged': isMergedStatus(entry.status) }]">
                {{ entry.status }}
              </span>
            </span>
          </div>
          <p class="ap-os-summary">{{ entry.summary }}</p>
        </li>
      </ul>
    </section>

    <!-- 4. 专题笔记索引（无卡片框的细线双栏目录） -->
    <section class="ap-section">
      <div class="ap-sec-head">
        <h2>笔记专题 <span class="ap-sec-en">Notes Index</span></h2>
        <a class="ap-sec-more" :href="withBase('/notes/')">笔记总览</a>
      </div>

      <div class="ap-index-grid">
        <a
          v-for="topic in topicEntries"
          :key="topic.key"
          :href="withBase(topic.link)"
          class="ap-index-item"
        >
          <div class="ap-index-top">
            <span class="ap-index-title">{{ topic.label }}</span>
            <span class="ap-mono-meta">{{ topic.count }} 篇</span>
          </div>
          <p class="ap-index-desc">{{ topic.description }}</p>
        </a>
      </div>
    </section>

    <!-- 5. 近期整理（文献目录风格时间线） -->
    <section v-if="recentPosts.length" class="ap-section">
      <div class="ap-sec-head">
        <h2>近期整理 <span class="ap-sec-en">Archive · {{ posts.length }}</span></h2>
      </div>

      <ul class="ap-archive-list">
        <li v-for="post in recentPosts" :key="post.url" class="ap-archive-row">
          <a :href="withBase(post.url)" class="ap-archive-title">{{ post.title }}</a>
          <span class="ap-archive-meta">
            <span class="ap-archive-cat">{{ post.categoryLabel }}</span>
            <time v-if="post.date" class="ap-mono-meta">{{ post.date }}</time>
          </span>
        </li>
      </ul>
    </section>

    <!-- 6. 书末版权页风格注脚（Colophon） -->
    <footer class="ap-footer">
      <span>{{ SITE_PROFILE.name }}（{{ SITE_PROFILE.handle }}）</span>
      <span class="ap-dot">·</span>
      <span>草稿沉淀于飞书，精选整理发布于 GitHub Pages</span>
    </footer>
  </main>
</template>

<style scoped>
.ap-page {
  max-width: 740px;
  margin: 0 auto;
  padding: 56px 28px 88px;
  color: var(--vp-c-text-1);
}

/* 1. Editorial Header */
.ap-header {
  margin-bottom: 48px;
}

.ap-name-row {
  display: flex;
  align-items: baseline;
  gap: 12px;
  flex-wrap: wrap;
  margin-bottom: 8px;
}

.ap-name {
  font-family: var(--font-editorial-serif);
  font-size: 34px;
  font-weight: 700;
  line-height: 1.18;
  letter-spacing: -0.015em;
  color: var(--vp-c-text-1);
  margin: 0;
}

.ap-handle {
  font-family: var(--font-editorial-serif);
  font-style: italic;
  font-size: 16.5px;
  color: var(--vp-c-text-3);
  font-weight: 400;
}

.ap-affiliation {
  font-family: var(--font-editorial-serif);
  font-size: 14.5px;
  color: var(--vp-c-text-3);
  margin: 0 0 18px;
  line-height: 1.6;
}

.ap-bio {
  font-size: 15.5px;
  line-height: 1.88;
  color: var(--vp-c-text-2);
  margin: 0 0 20px;
}

.ap-links {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px 10px;
  font-size: 13.5px;
  line-height: 1.7;
}

.ap-link {
  color: var(--vp-c-brand-1);
  text-decoration: none;
  border-bottom: 1px solid var(--paper-link-underline);
  padding-bottom: 1px;
  transition: border-color 0.15s ease, color 0.15s ease;
}

.ap-link:hover {
  color: var(--vp-c-brand-2);
  border-bottom-color: var(--vp-c-brand-1);
}

.ap-slash {
  color: var(--vp-c-text-3);
  opacity: 0.6;
  user-select: none;
}

/* Section Headers */
.ap-section {
  margin-bottom: 46px;
}

.ap-sec-head {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 12px;
  padding-bottom: 8px;
  border-bottom: 1px solid var(--paper-rule-strong);
  margin-bottom: 18px;
}

.ap-sec-head h2 {
  font-family: var(--font-editorial-serif);
  font-size: 17px;
  font-weight: 700;
  color: var(--vp-c-text-1);
  margin: 0;
  letter-spacing: 0.01em;
}

.ap-sec-en {
  font-family: var(--font-editorial-serif);
  font-style: italic;
  font-weight: 400;
  font-size: 13.5px;
  color: var(--vp-c-text-3);
  margin-left: 8px;
}

.ap-sec-more {
  font-size: 12.5px;
  color: var(--vp-c-text-3);
  text-decoration: none;
  border-bottom: 1px solid transparent;
  transition: color 0.15s ease, border-color 0.15s ease;
}

.ap-sec-more:hover {
  color: var(--vp-c-brand-1);
  border-bottom-color: var(--paper-link-underline);
}

.ap-mono-meta {
  font-family: var(--vp-font-family-mono);
  font-size: 12px;
  color: var(--vp-c-text-3);
  font-variant-numeric: tabular-nums;
  flex-shrink: 0;
}

.ap-dot {
  color: var(--vp-c-text-3);
  opacity: 0.65;
}

/* 2. Selected Work */
.ap-work-list {
  display: flex;
  flex-direction: column;
}

.ap-work-item {
  padding: 0 0 18px;
  margin-bottom: 18px;
  border-bottom: 1px dotted var(--paper-rule-dotted);
}

.ap-work-item:last-child {
  border-bottom: none;
  margin-bottom: 0;
  padding-bottom: 0;
}

.ap-work-top {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 16px;
}

.ap-work-title {
  font-family: var(--font-editorial-serif);
  font-size: 16.5px;
  font-weight: 700;
  line-height: 1.45;
  margin: 0;
}

.ap-work-title a {
  color: var(--vp-c-text-1);
  text-decoration: none;
  transition: color 0.15s ease;
}

.ap-work-title a:hover {
  color: var(--vp-c-brand-1);
  text-decoration: underline;
  text-decoration-color: var(--paper-link-underline);
  text-underline-offset: 3px;
}

.ap-work-summary {
  font-size: 14px;
  line-height: 1.76;
  color: var(--vp-c-text-2);
  margin: 6px 0 0;
}

.ap-work-metrics {
  font-family: var(--vp-font-family-mono);
  font-size: 12px;
  line-height: 1.6;
  color: var(--vp-c-text-3);
  margin: 6px 0 0;
}

/* 3. Open Source & Research */
.ap-os-list {
  list-style: none;
  margin: 0;
  padding: 0;
}

.ap-os-item {
  padding: 0 0 14px;
  margin-bottom: 14px;
  border-bottom: 1px dotted var(--paper-rule-dotted);
}

.ap-os-item:last-child {
  border-bottom: none;
  margin-bottom: 0;
  padding-bottom: 0;
}

.ap-os-top {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}

.ap-os-title {
  font-family: var(--font-editorial-serif);
  font-size: 15.5px;
  font-weight: 700;
  color: var(--vp-c-text-1);
  text-decoration: none;
  transition: color 0.15s ease;
}

.ap-os-title:hover {
  color: var(--vp-c-brand-1);
  text-decoration: underline;
  text-decoration-color: var(--paper-link-underline);
  text-underline-offset: 3px;
}

.ap-ext {
  font-family: var(--vp-font-family-base);
  font-size: 12px;
  font-weight: 400;
  color: var(--vp-c-text-3);
}

.ap-os-right {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  color: var(--vp-c-text-3);
}

.ap-os-status {
  font-family: var(--vp-font-family-mono);
  font-size: 11.5px;
  color: var(--vp-c-text-3);
}

.ap-os-status.is-merged {
  color: var(--vp-c-brand-1);
  font-weight: 500;
}

.ap-os-summary {
  font-size: 13.5px;
  line-height: 1.7;
  color: var(--vp-c-text-2);
  margin: 4px 0 0;
}

/* 4. Notes Index (Borderless Hairline 2-Column Directory) */
.ap-index-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0 32px;
}

.ap-index-item {
  display: block;
  padding: 12px 0;
  border-bottom: 1px dotted var(--paper-rule-dotted);
  text-decoration: none;
}

.ap-index-top {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 3px;
}

.ap-index-title {
  font-family: var(--font-editorial-serif);
  font-size: 15px;
  font-weight: 700;
  color: var(--vp-c-text-1);
  transition: color 0.15s ease;
}

.ap-index-item:hover .ap-index-title {
  color: var(--vp-c-brand-1);
}

.ap-index-desc {
  font-size: 12.8px;
  line-height: 1.6;
  color: var(--vp-c-text-3);
  margin: 0;
}

/* 5. Recent Archive */
.ap-archive-list {
  list-style: none;
  margin: 0;
  padding: 0;
}

.ap-archive-row {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 18px;
  padding: 9px 0;
  border-bottom: 1px dotted var(--paper-rule-dotted);
}

.ap-archive-row:last-child {
  border-bottom: none;
}

.ap-archive-title {
  font-size: 14.5px;
  line-height: 1.55;
  color: var(--vp-c-text-1);
  text-decoration: none;
  transition: color 0.15s ease;
}

.ap-archive-title:hover {
  color: var(--vp-c-brand-1);
  text-decoration: underline;
  text-decoration-color: var(--paper-link-underline);
  text-underline-offset: 3px;
}

.ap-archive-meta {
  display: inline-flex;
  align-items: baseline;
  gap: 12px;
  flex-shrink: 0;
}

.ap-archive-cat {
  font-size: 12px;
  color: var(--vp-c-text-3);
}

/* 6. Colophon Footer */
.ap-footer {
  margin-top: 56px;
  padding-top: 18px;
  border-top: 1px solid var(--vp-c-divider);
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  font-family: var(--font-editorial-serif);
  font-size: 12.5px;
  color: var(--vp-c-text-3);
}

@media (max-width: 680px) {
  .ap-page {
    padding: 36px 20px 64px;
  }
  .ap-name {
    font-size: 28px;
  }
  .ap-index-grid {
    grid-template-columns: 1fr;
  }
  .ap-work-top,
  .ap-archive-row {
    flex-direction: column;
    gap: 4px;
  }
}
</style>
