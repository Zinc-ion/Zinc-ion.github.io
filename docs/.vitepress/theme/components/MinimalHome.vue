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

  // 既展示已有文章的专题，也展示预置规划好的核心专题（便于面试官看到知识框架）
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

const primaryEntryLink = computed(() => {
  return featuredProjects.value[0]?.url || '/projects/'
})

function isExternalLink(url?: string): boolean {
  return Boolean(url && /^https?:\/\//.test(url))
}

function resolveLink(url?: string): string {
  if (!url) return withBase('/about')
  return isExternalLink(url) ? url : withBase(url)
}
</script>

<template>
  <div class="mh-page">
    <!-- 1. 极简个人封面头部 -->
    <header class="mh-hero">
      <div class="mh-eyebrow">{{ SITE_PROFILE.eyebrow }}</div>
      <div class="mh-title-row">
        <h1 class="mh-title">{{ SITE_PROFILE.name }}</h1>
        <span v-if="SITE_PROFILE.handle" class="mh-handle">{{ SITE_PROFILE.handle }}</span>
      </div>
      <div v-if="SITE_PROFILE.affiliation" class="mh-affiliation">
        {{ SITE_PROFILE.affiliation }}
      </div>
      <p class="mh-bio">{{ SITE_PROFILE.bio }}</p>

      <div class="mh-actions">
        <a class="mh-btn mh-btn-primary" :href="withBase(primaryEntryLink)">
          阅读核心项目 <span class="mh-arrow">→</span>
        </a>
        <a class="mh-btn mh-btn-ghost" :href="withBase('/notes/')">学习笔记目录</a>
        <a class="mh-btn mh-btn-ghost" :href="withBase('/about')">完整履历 / 关于我</a>
        <a
          v-if="SITE_PROFILE.github"
          class="mh-link-inline"
          :href="SITE_PROFILE.github"
          target="_blank"
          rel="noopener noreferrer"
        >
          GitHub ↗
        </a>
        <a
          v-if="SITE_PROFILE.email"
          class="mh-link-inline"
          :href="`mailto:${SITE_PROFILE.email}`"
        >
          {{ SITE_PROFILE.email }}
        </a>
      </div>
    </header>

    <hr class="mh-divider" />

    <!-- 2. 核心代表项目（面试官 5 秒速览区） -->
    <section v-if="featuredProjects.length" class="mh-section">
      <div class="mh-section-head">
        <h2>核心项目</h2>
        <a class="mh-section-more" :href="withBase('/projects/')">全部项目 →</a>
      </div>

      <div class="mh-featured-list">
        <a
          v-for="item in featuredProjects"
          :key="item.url"
          :href="withBase(item.url)"
          class="mh-featured-item"
        >
          <div class="mh-featured-top">
            <span class="mh-cat-pill">{{ item.categoryLabel }}</span>
            <span v-if="item.period || item.date" class="mh-date">{{ item.period || item.date }}</span>
          </div>
          <div class="mh-featured-title-row">
            <h3>{{ item.title }}</h3>
            <span class="mh-item-arrow">→</span>
          </div>
          <p v-if="item.metrics" class="mh-metrics">{{ item.metrics }}</p>
          <p v-if="item.summary" class="mh-featured-summary">{{ item.summary }}</p>
        </a>
      </div>
    </section>

    <!-- 3. 开源贡献与研究经历 -->
    <section v-if="OPEN_SOURCE_AND_RESEARCH.length" class="mh-section">
      <div class="mh-section-head">
        <h2>开源与研究</h2>
        <span class="mh-section-sub">Open Source &amp; Research</span>
      </div>

      <div class="mh-os-list">
        <a
          v-for="entry in OPEN_SOURCE_AND_RESEARCH"
          :key="entry.title"
          :href="resolveLink(entry.link)"
          :target="isExternalLink(entry.link) ? '_blank' : undefined"
          :rel="isExternalLink(entry.link) ? 'noopener noreferrer' : undefined"
          class="mh-os-row"
        >
          <div class="mh-os-head">
            <span class="mh-os-title">
              {{ entry.title }}<span v-if="isExternalLink(entry.link)" class="mh-ext-mark"> ↗</span>
            </span>
            <span class="mh-os-tags">
              <span class="mh-os-badge">{{ entry.badge }}</span>
              <span class="mh-os-status">{{ entry.status }}</span>
            </span>
          </div>
          <p class="mh-os-summary">{{ entry.summary }}</p>
        </a>
      </div>
    </section>

    <!-- 4. 笔记专题目录入口（2×2 极简网格，无缝衔接 VitePress 三栏阅读） -->
    <section class="mh-section">
      <div class="mh-section-head">
        <h2>笔记专题</h2>
        <a class="mh-section-more" :href="withBase('/notes/')">笔记总览 →</a>
      </div>

      <div class="mh-topic-grid">
        <a
          v-for="topic in topicEntries"
          :key="topic.key"
          :href="withBase(topic.link)"
          class="mh-topic-card"
        >
          <div class="mh-topic-top">
            <span class="mh-topic-name">{{ topic.label }}</span>
            <span class="mh-topic-count">
              {{ topic.count > 0 ? `${topic.count} 篇` : '待导入' }}
            </span>
          </div>
          <p class="mh-topic-desc">{{ topic.description }}</p>
        </a>
      </div>
    </section>

    <!-- 5. 全部已公开内容（极简时间线列表） -->
    <section v-if="recentPosts.length" class="mh-section">
      <div class="mh-section-head">
        <h2>近期整理</h2>
        <span class="mh-section-sub">Archive · {{ posts.length }} 篇</span>
      </div>

      <ul class="mh-recent-list">
        <li v-for="post in recentPosts" :key="post.url" class="mh-recent-row">
          <a :href="withBase(post.url)" class="mh-recent-link">
            <span class="mh-recent-title">{{ post.title }}</span>
            <span class="mh-recent-meta">
              <span class="mh-recent-cat">{{ post.categoryLabel }}</span>
              <time v-if="post.date" class="mh-date">{{ post.date }}</time>
            </span>
          </a>
        </li>
      </ul>
    </section>

    <!-- 6. 极简页脚 -->
    <footer class="mh-footer">
      <span>{{ SITE_PROFILE.name }} ({{ SITE_PROFILE.handle }})</span>
      <span>·</span>
      <span>飞书沉淀草稿，精选发布于 GitHub Pages</span>
    </footer>
  </div>
</template>

<style scoped>
.mh-page {
  max-width: 760px;
  margin: 0 auto;
  padding: 52px 24px 80px;
  color: var(--vp-c-text-1);
}

.mh-eyebrow {
  font-family: var(--vp-font-family-mono);
  font-size: 12px;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  color: var(--vp-c-brand-1);
  margin-bottom: 10px;
}

.mh-title-row {
  display: flex;
  align-items: baseline;
  gap: 12px;
  flex-wrap: wrap;
  margin-bottom: 8px;
}

.mh-title {
  font-size: 34px;
  font-weight: 760;
  line-height: 1.18;
  letter-spacing: -0.03em;
  color: var(--vp-c-text-1);
  margin: 0;
}

.mh-handle {
  font-family: var(--vp-font-family-mono);
  font-size: 15px;
  color: var(--vp-c-text-3);
  font-weight: 500;
}

.mh-affiliation {
  font-size: 13.5px;
  color: var(--vp-c-text-2);
  margin-bottom: 12px;
  font-weight: 500;
}

.mh-bio {
  font-size: 15px;
  line-height: 1.78;
  color: var(--vp-c-text-2);
  margin: 0 0 24px;
  max-width: 660px;
}

.mh-actions {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px 14px;
}

.mh-btn {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 7px 14px;
  border-radius: 7px;
  font-size: 13.5px;
  font-weight: 550;
  text-decoration: none;
  transition: border-color 0.16s ease, background-color 0.16s ease, opacity 0.16s ease;
}

.mh-btn-primary {
  background: var(--minimal-ink);
  color: var(--minimal-ink-contrast);
  border: 1px solid var(--minimal-ink);
}

.mh-btn-primary:hover {
  opacity: 0.88;
}

.mh-btn-ghost {
  background: transparent;
  color: var(--vp-c-text-1);
  border: 1px solid var(--vp-c-divider);
}

.mh-btn-ghost:hover {
  border-color: var(--vp-c-text-3);
  background: var(--minimal-surface-hover);
}

.mh-link-inline {
  font-family: var(--vp-font-family-mono);
  font-size: 12.5px;
  color: var(--vp-c-text-2);
  text-decoration: none;
  padding: 4px 2px;
  border-bottom: 1px solid transparent;
  transition: color 0.15s ease, border-color 0.15s ease;
}

.mh-link-inline:hover {
  color: var(--vp-c-brand-1);
  border-bottom-color: var(--vp-c-brand-1);
}

.mh-divider {
  border: none;
  border-top: 1px solid var(--vp-c-divider);
  margin: 38px 0;
}

.mh-section {
  margin-bottom: 44px;
}

.mh-section-head {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  margin-bottom: 15px;
}

.mh-section-head h2 {
  font-size: 14px;
  font-weight: 660;
  letter-spacing: 0.02em;
  color: var(--vp-c-text-1);
  margin: 0;
}

.mh-section-sub {
  font-family: var(--vp-font-family-mono);
  font-size: 12px;
  color: var(--vp-c-text-3);
}

.mh-section-more {
  font-size: 12.5px;
  color: var(--vp-c-text-2);
  text-decoration: none;
}

.mh-section-more:hover {
  color: var(--vp-c-brand-1);
}

/* Featured Projects */
.mh-featured-list {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.mh-featured-item {
  display: block;
  padding: 16px 18px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 10px;
  background: var(--minimal-surface);
  text-decoration: none;
  transition: border-color 0.16s ease, background-color 0.16s ease;
}

.mh-featured-item:hover {
  border-color: var(--vp-c-brand-1);
  background: var(--minimal-surface-hover);
}

.mh-featured-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 6px;
}

.mh-cat-pill {
  font-size: 11.5px;
  font-weight: 560;
  color: var(--vp-c-brand-1);
  background: var(--vp-c-brand-soft);
  padding: 1px 8px;
  border-radius: 999px;
}

.mh-featured-title-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}

.mh-featured-item h3 {
  font-size: 16px;
  font-weight: 650;
  line-height: 1.4;
  color: var(--vp-c-text-1);
  margin: 0;
}

.mh-item-arrow {
  color: var(--vp-c-text-3);
  font-size: 14px;
  flex-shrink: 0;
  transition: transform 0.15s ease, color 0.15s ease;
}

.mh-featured-item:hover .mh-item-arrow {
  color: var(--vp-c-brand-1);
  transform: translateX(3px);
}

.mh-metrics {
  font-family: var(--vp-font-family-mono);
  font-size: 12.5px;
  line-height: 1.55;
  color: var(--vp-c-brand-1);
  margin: 7px 0 0;
}

.mh-featured-summary {
  font-size: 13.5px;
  line-height: 1.65;
  color: var(--vp-c-text-2);
  margin: 6px 0 0;
}

/* Open Source & Research */
.mh-os-list {
  border-top: 1px solid var(--vp-c-divider);
}

.mh-os-row {
  display: block;
  padding: 13px 4px;
  border-bottom: 1px solid var(--vp-c-divider);
  text-decoration: none;
  transition: background-color 0.15s ease;
}

.mh-os-row:hover .mh-os-title {
  color: var(--vp-c-brand-1);
}

.mh-os-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
  margin-bottom: 4px;
}

.mh-os-title {
  font-size: 14.5px;
  font-weight: 630;
  color: var(--vp-c-text-1);
  transition: color 0.15s ease;
}

.mh-ext-mark {
  font-size: 12px;
  color: var(--vp-c-text-3);
  font-weight: 400;
}

.mh-os-tags {
  display: inline-flex;
  align-items: center;
  gap: 8px;
}

.mh-os-badge {
  font-size: 11px;
  padding: 1px 7px;
  border-radius: 4px;
  border: 1px solid var(--vp-c-divider);
  color: var(--vp-c-text-2);
}

.mh-os-status {
  font-family: var(--vp-font-family-mono);
  font-size: 11.5px;
  color: var(--vp-c-brand-1);
}

.mh-os-summary {
  font-size: 13px;
  line-height: 1.6;
  color: var(--vp-c-text-2);
  margin: 0;
}

/* Topics */
.mh-topic-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px;
}

.mh-topic-card {
  display: block;
  padding: 14px 16px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 10px;
  background: var(--minimal-surface);
  text-decoration: none;
  transition: border-color 0.16s ease, background-color 0.16s ease;
}

.mh-topic-card:hover {
  border-color: var(--vp-c-text-3);
  background: var(--minimal-surface-hover);
}

.mh-topic-top {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 4px;
}

.mh-topic-name {
  font-size: 14.5px;
  font-weight: 620;
  color: var(--vp-c-text-1);
}

.mh-topic-count {
  font-family: var(--vp-font-family-mono);
  font-size: 11.5px;
  color: var(--vp-c-text-3);
}

.mh-topic-desc {
  font-size: 12.5px;
  line-height: 1.55;
  color: var(--vp-c-text-2);
  margin: 0;
}

/* Recent Archive */
.mh-recent-list {
  list-style: none;
  margin: 0;
  padding: 0;
  border-top: 1px solid var(--vp-c-divider);
}

.mh-recent-row {
  border-bottom: 1px solid var(--vp-c-divider);
}

.mh-recent-link {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 16px;
  padding: 12px 4px;
  text-decoration: none;
  transition: color 0.15s ease;
}

.mh-recent-title {
  font-size: 14.5px;
  font-weight: 500;
  color: var(--vp-c-text-1);
  line-height: 1.5;
}

.mh-recent-link:hover .mh-recent-title {
  color: var(--vp-c-brand-1);
}

.mh-recent-meta {
  display: inline-flex;
  align-items: center;
  gap: 12px;
  flex-shrink: 0;
}

.mh-recent-cat {
  font-size: 12px;
  color: var(--vp-c-text-3);
}

.mh-date {
  font-family: var(--vp-font-family-mono);
  font-size: 12px;
  color: var(--vp-c-text-3);
  font-variant-numeric: tabular-nums;
}

/* Footer */
.mh-footer {
  margin-top: 56px;
  padding-top: 20px;
  border-top: 1px solid var(--vp-c-divider);
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  font-size: 12.5px;
  color: var(--vp-c-text-3);
}

@media (max-width: 640px) {
  .mh-page {
    padding: 36px 18px 64px;
  }
  .mh-title {
    font-size: 28px;
  }
  .mh-topic-grid {
    grid-template-columns: 1fr;
  }
  .mh-recent-link {
    flex-direction: column;
    gap: 4px;
  }
}
</style>
