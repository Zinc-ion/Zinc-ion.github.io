import DefaultTheme from 'vitepress/theme'
import type { Theme } from 'vitepress'
import MinimalHome from './components/MinimalHome.vue'
import './custom.css'

export default {
  extends: DefaultTheme,
  enhanceApp({ app }) {
    app.component('MinimalHome', MinimalHome)
  }
} satisfies Theme
