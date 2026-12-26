import { defineConfig } from 'vitepress'
import { SITE_PROFILE } from './site-data'
import { buildSidebar } from './sidebar'

const sidebarItems = buildSidebar()

export default defineConfig({
  lang: 'zh-CN',
  title: `${SITE_PROFILE.name} · ${SITE_PROFILE.handle}`,
  description: SITE_PROFILE.bio,
  base: SITE_PROFILE.base,
  cleanUrls: true,
  lastUpdated: true,

  head: [
    ['meta', { name: 'theme-color', content: '#faf8f4' }],
    ['link', { rel: 'preconnect', href: 'https://fonts.googleapis.com' }],
    ['link', { rel: 'preconnect', href: 'https://fonts.gstatic.com', crossorigin: '' }],
    [
      'link',
      {
        rel: 'stylesheet',
        href: 'https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,500;0,6..72,600;0,6..72,700;1,6..72,400&family=Noto+Serif+SC:wght@500;600;700&display=swap'
      }
    ]
  ],

  markdown: {
    math: true,
    image: {
      lazyLoading: true
    }
  },

  themeConfig: {
    siteTitle: `${SITE_PROFILE.name} · ${SITE_PROFILE.handle}`,
    nav: [
      { text: '首页', link: '/' },
      { text: '学习笔记', link: '/notes/', activeMatch: '^/notes/' },
      { text: '代表项目', link: '/projects/', activeMatch: '^/projects/' },
      { text: '关于', link: '/about' }
    ],

    // 所有阅读页统一展示完整目录导航，首页因 layout: page 保持极简封面无侧边栏
    sidebar: {
      '/notes/': sidebarItems,
      '/projects/': sidebarItems,
      '/about': sidebarItems
    },

    outline: {
      level: [2, 3],
      label: '本页目录'
    },

    search: {
      provider: 'local',
      options: {
        translations: {
          button: {
            buttonText: '搜索笔记',
            buttonAriaLabel: '搜索笔记'
          },
          modal: {
            noResultsText: '没有找到相关内容',
            resetButtonTitle: '清除关键词',
            footer: {
              selectText: '打开',
              navigateText: '切换',
              closeText: '关闭'
            }
          }
        }
      }
    },

    docFooter: {
      prev: '上一篇',
      next: '下一篇'
    },

    lastUpdated: {
      text: '更新于',
      formatOptions: {
        dateStyle: 'short'
      }
    },

    darkModeSwitchLabel: '外观',
    lightModeSwitchTitle: '切换到浅色模式',
    darkModeSwitchTitle: '切换到深色模式',
    sidebarMenuLabel: '目录',
    returnToTopLabel: '回到顶部',

    socialLinks: SITE_PROFILE.github
      ? [{ icon: 'github', link: SITE_PROFILE.github }]
      : []
  }
})
