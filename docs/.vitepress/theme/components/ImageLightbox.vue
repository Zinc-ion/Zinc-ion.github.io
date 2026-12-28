<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useRoute } from 'vitepress'

interface GalleryItem {
  src: string
  alt: string
}

const MIN_SCALE = 0.5
const MAX_SCALE = 4
const ZOOM_STEP = 0.25

const route = useRoute()

const isMounted = ref(false)
const visible = ref(false)
const stageRef = ref<HTMLElement | null>(null)
const items = ref<GalleryItem[]>([])
const currentIndex = ref(0)

const naturalW = ref(0)
const naturalH = ref(0)
const viewportW = ref(1280)
const viewportH = ref(800)

const scale = ref(1)
const tx = ref(0)
const ty = ref(0)
const isDragging = ref(false)

let dragStartX = 0
let dragStartY = 0
let dragOriginTx = 0
let dragOriginTy = 0
let movedDuringPointer = false
let prevOverflow = ''

const currentItem = computed<GalleryItem | null>(() => items.value[currentIndex.value] ?? null)
const hasMultiple = computed(() => items.value.length > 1)
const zoomPercent = computed(() => Math.round(scale.value * 100))

// 计算“适配视口 (100%)”时的基准尺寸，使用真实宽高校准矢量 SVG 渲染清晰度
const baseSize = computed(() => {
  if (!naturalW.value || !naturalH.value) return null
  const maxW = Math.max(240, viewportW.value - 96)
  const maxH = Math.max(200, viewportH.value - 120)
  const ratio = Math.min(maxW / naturalW.value, maxH / naturalH.value)
  // SVG 矢量图允许放大撑满适配视口；位图避免在 100% 初始态过度放大发虚（最大 1.5x）
  const isSvg = /\.svg(?:[?#]|$)/i.test(currentItem.value?.src ?? '')
  const fitRatio = isSvg ? ratio : Math.min(ratio, 1.5)
  return {
    w: Math.round(naturalW.value * fitRatio),
    h: Math.round(naturalH.value * fitRatio)
  }
})

const imageStyle = computed(() => {
  const base = baseSize.value
  if (base) {
    return {
      width: `${Math.round(base.w * scale.value)}px`,
      height: `${Math.round(base.h * scale.value)}px`,
      transform: `translate3d(${tx.value}px, ${ty.value}px, 0)`
    }
  }
  return {
    maxWidth: '90vw',
    maxHeight: '82vh',
    transform: `translate3d(${tx.value}px, ${ty.value}px, 0) scale(${scale.value})`
  }
})

function clampScale(next: number) {
  return Math.min(MAX_SCALE, Math.max(MIN_SCALE, Math.round(next * 100) / 100))
}

function resetTransform() {
  scale.value = 1
  tx.value = 0
  ty.value = 0
}

function zoomAt(nextScale: number, anchorX?: number, anchorY?: number) {
  const clamped = clampScale(nextScale)
  const oldScale = scale.value
  if (clamped === oldScale) return

  if (clamped <= 1) {
    scale.value = clamped
    tx.value = 0
    ty.value = 0
    return
  }

  if (typeof anchorX === 'number' && typeof anchorY === 'number') {
    const rect = stageRef.value?.getBoundingClientRect()
    const cx = rect ? rect.left + rect.width / 2 : viewportW.value / 2
    const cy = rect ? rect.top + rect.height / 2 : viewportH.value / 2
    const dx = anchorX - cx - tx.value
    const dy = anchorY - cy - ty.value
    const factor = clamped / oldScale
    tx.value = Math.round(tx.value - dx * (factor - 1))
    ty.value = Math.round(ty.value - dy * (factor - 1))
  }
  scale.value = clamped
}

function zoomIn() {
  zoomAt(scale.value + ZOOM_STEP)
}

function zoomOut() {
  zoomAt(scale.value - ZOOM_STEP)
}

function isZoomableImage(img: HTMLImageElement): boolean {
  if (img.dataset.noZoom !== undefined || img.classList.contains('no-zoom')) return false
  if (img.closest('a[href]')) return false
  // 已加载完成的极小图标（如 inline badge）排除；尚未触发懒加载的正文插图保留进画廊
  if (img.complete && img.naturalWidth > 0 && img.naturalWidth < 40 && img.naturalHeight < 40) {
    return false
  }
  return true
}

function collectDocImages(): HTMLImageElement[] {
  return Array.from(document.querySelectorAll<HTMLImageElement>('.vp-doc img')).filter(
    isZoomableImage
  )
}

function openImage(target: HTMLImageElement) {
  const imgs = collectDocImages()
  const idx = imgs.indexOf(target)
  if (idx === -1) {
    items.value = [{ src: target.currentSrc || target.src, alt: target.alt || '' }]
    currentIndex.value = 0
  } else {
    items.value = imgs.map((img) => ({
      src: img.currentSrc || img.src,
      alt: img.alt || ''
    }))
    currentIndex.value = idx
  }

  naturalW.value = target.naturalWidth || 0
  naturalH.value = target.naturalHeight || 0
  viewportW.value = window.innerWidth
  viewportH.value = window.innerHeight
  resetTransform()
  visible.value = true
}

function close() {
  visible.value = false
  isDragging.value = false
}

function showPrev() {
  if (!hasMultiple.value) return
  currentIndex.value = (currentIndex.value - 1 + items.value.length) % items.value.length
  naturalW.value = 0
  naturalH.value = 0
  resetTransform()
}

function showNext() {
  if (!hasMultiple.value) return
  currentIndex.value = (currentIndex.value + 1) % items.value.length
  naturalW.value = 0
  naturalH.value = 0
  resetTransform()
}

function onImageLoad(e: Event) {
  const img = e.target as HTMLImageElement | null
  if (!img) return
  if (img.naturalWidth > 0 && img.naturalHeight > 0) {
    naturalW.value = img.naturalWidth
    naturalH.value = img.naturalHeight
  }
}

function onWheel(e: WheelEvent) {
  e.preventDefault()
  const delta = e.deltaY < 0 ? ZOOM_STEP : -ZOOM_STEP
  zoomAt(scale.value + delta, e.clientX, e.clientY)
}

function onDoubleClick(e: MouseEvent) {
  if (scale.value > 1.05) {
    resetTransform()
  } else {
    zoomAt(2, e.clientX, e.clientY)
  }
}

function onPointerDown(e: PointerEvent) {
  if (e.button !== 0) return
  movedDuringPointer = false
  if (scale.value <= 1) return
  isDragging.value = true
  dragStartX = e.clientX
  dragStartY = e.clientY
  dragOriginTx = tx.value
  dragOriginTy = ty.value
  ;(e.currentTarget as HTMLElement)?.setPointerCapture?.(e.pointerId)
}

function onPointerMove(e: PointerEvent) {
  if (!isDragging.value) return
  const dx = e.clientX - dragStartX
  const dy = e.clientY - dragStartY
  if (Math.abs(dx) > 3 || Math.abs(dy) > 3) {
    movedDuringPointer = true
  }
  tx.value = dragOriginTx + dx
  ty.value = dragOriginTy + dy
}

function onPointerUp(e: PointerEvent) {
  if (!isDragging.value) return
  isDragging.value = false
  ;(e.currentTarget as HTMLElement)?.releasePointerCapture?.(e.pointerId)
}

function onBackdropClick(e: MouseEvent) {
  if (movedDuringPointer) {
    movedDuringPointer = false
    return
  }
  if (e.target === e.currentTarget) {
    close()
  }
}

function onDocumentClick(e: MouseEvent) {
  if (visible.value) return
  const target = e.target as HTMLElement | null
  if (!target || target.tagName !== 'IMG') return
  const img = target as HTMLImageElement
  if (!img.closest('.vp-doc')) return
  if (!isZoomableImage(img)) return
  const rect = img.getBoundingClientRect()
  if (rect.width < 40 && rect.height < 40) return

  e.preventDefault()
  openImage(img)
}

function onKeyDown(e: KeyboardEvent) {
  if (!visible.value) return
  if (e.key === 'Escape') {
    e.preventDefault()
    close()
  } else if (e.key === '+' || e.key === '=') {
    e.preventDefault()
    zoomIn()
  } else if (e.key === '-' || e.key === '_') {
    e.preventDefault()
    zoomOut()
  } else if (e.key === '0') {
    e.preventDefault()
    resetTransform()
  } else if (e.key === 'ArrowLeft') {
    e.preventDefault()
    showPrev()
  } else if (e.key === 'ArrowRight') {
    e.preventDefault()
    showNext()
  }
}

function onResize() {
  viewportW.value = window.innerWidth
  viewportH.value = window.innerHeight
}

watch(visible, (open) => {
  if (!isMounted.value) return
  if (open) {
    prevOverflow = document.documentElement.style.overflow
    document.documentElement.style.overflow = 'hidden'
  } else {
    document.documentElement.style.overflow = prevOverflow
  }
})

watch(
  () => route.path,
  () => {
    if (visible.value) close()
  }
)

onMounted(() => {
  isMounted.value = true
  viewportW.value = window.innerWidth
  viewportH.value = window.innerHeight
  document.addEventListener('click', onDocumentClick)
  window.addEventListener('keydown', onKeyDown)
  window.addEventListener('resize', onResize)
})

onBeforeUnmount(() => {
  document.removeEventListener('click', onDocumentClick)
  window.removeEventListener('keydown', onKeyDown)
  window.removeEventListener('resize', onResize)
  if (visible.value) {
    document.documentElement.style.overflow = prevOverflow
  }
})
</script>

<template>
  <Teleport v-if="isMounted" to="body">
    <Transition name="lb-fade">
      <div
        v-if="visible && currentItem"
        class="lb-overlay"
        role="dialog"
        aria-modal="true"
        :aria-label="currentItem.alt || '图片预览'"
        @wheel.prevent="onWheel"
      >
        <div class="lb-topbar">
          <div class="lb-meta">
            <span v-if="hasMultiple" class="lb-counter">
              {{ currentIndex + 1 }} / {{ items.length }}
            </span>
            <span v-if="currentItem.alt" class="lb-caption">{{ currentItem.alt }}</span>
          </div>

          <div class="lb-controls">
            <button
              type="button"
              class="lb-btn"
              title="缩小 (-)"
              aria-label="缩小"
              :disabled="scale <= MIN_SCALE"
              @click="zoomOut"
            >
              −
            </button>
            <button
              type="button"
              class="lb-btn lb-btn-zoom"
              title="重置缩放 (0)"
              aria-label="重置缩放"
              @click="resetTransform"
            >
              {{ zoomPercent }}%
            </button>
            <button
              type="button"
              class="lb-btn"
              title="放大 (+)"
              aria-label="放大"
              :disabled="scale >= MAX_SCALE"
              @click="zoomIn"
            >
              +
            </button>
            <a
              class="lb-btn lb-btn-link"
              :href="currentItem.src"
              target="_blank"
              rel="noopener noreferrer"
              title="新标签页打开原图"
              aria-label="新标签页打开原图"
            >
              原图 ↗
            </a>
            <button
              type="button"
              class="lb-btn lb-btn-close"
              title="关闭 (Esc)"
              aria-label="关闭"
              @click="close"
            >
              ×
            </button>
          </div>
        </div>

        <button
          v-if="hasMultiple"
          type="button"
          class="lb-nav lb-nav-prev"
          title="上一张 (←)"
          aria-label="上一张"
          @click.stop="showPrev"
        >
          ‹
        </button>

        <div ref="stageRef" class="lb-stage" @click="onBackdropClick">
          <img
            :key="currentItem.src"
            :src="currentItem.src"
            :alt="currentItem.alt"
            class="lb-img"
            :class="{ 'is-zoomed': scale > 1, 'is-dragging': isDragging }"
            :style="imageStyle"
            draggable="false"
            @load="onImageLoad"
            @dblclick.stop="onDoubleClick"
            @pointerdown.stop="onPointerDown"
            @pointermove.stop="onPointerMove"
            @pointerup.stop="onPointerUp"
            @pointercancel.stop="onPointerUp"
          />
        </div>

        <button
          v-if="hasMultiple"
          type="button"
          class="lb-nav lb-nav-next"
          title="下一张 (→)"
          aria-label="下一张"
          @click.stop="showNext"
        >
          ›
        </button>

        <div class="lb-hint">
          滚轮缩放 · 双击切换 200% · 放大后可拖拽平移 · Esc 或点击空白处关闭
        </div>
      </div>
    </Transition>
  </Teleport>
</template>

<style scoped>
.lb-overlay {
  position: fixed;
  inset: 0;
  z-index: 9999;
  display: flex;
  flex-direction: column;
  background: rgba(20, 18, 16, 0.88);
  backdrop-filter: blur(6px);
  user-select: none;
  touch-action: none;
}

.lb-topbar {
  position: relative;
  z-index: 2;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 12px 20px;
  background: linear-gradient(to bottom, rgba(20, 18, 16, 0.72), rgba(20, 18, 16, 0));
  color: #f3eee5;
}

.lb-meta {
  display: flex;
  align-items: center;
  gap: 10px;
  min-width: 0;
  font-size: 13px;
}

.lb-counter {
  flex-shrink: 0;
  font-family: var(--vp-font-family-mono);
  font-size: 12px;
  padding: 2px 7px;
  border-radius: 3px;
  background: rgba(250, 248, 244, 0.12);
  color: #edeae4;
}

.lb-caption {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  color: #ded9d0;
}

.lb-controls {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-shrink: 0;
}

.lb-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  height: 30px;
  min-width: 30px;
  padding: 0 8px;
  border: 1px solid rgba(250, 248, 244, 0.18);
  border-radius: 4px;
  background: rgba(30, 28, 25, 0.78);
  color: #f3eee5;
  font-size: 14px;
  line-height: 1;
  cursor: pointer;
  text-decoration: none;
  transition: background-color 0.15s ease, border-color 0.15s ease;
}

.lb-btn:hover:not(:disabled) {
  background: rgba(140, 45, 25, 0.72);
  border-color: rgba(223, 132, 107, 0.65);
}

.lb-btn:disabled {
  opacity: 0.35;
  cursor: not-allowed;
}

.lb-btn-zoom {
  min-width: 54px;
  font-family: var(--vp-font-family-mono);
  font-size: 12px;
}

.lb-btn-link {
  font-size: 12px;
  padding: 0 10px;
}

.lb-btn-close {
  font-size: 18px;
  margin-left: 4px;
}

.lb-stage {
  position: relative;
  flex: 1;
  display: flex;
  align-items: center;
  justify-content: center;
  overflow: hidden;
  cursor: zoom-out;
}

.lb-img {
  display: block;
  flex-shrink: 0;
  max-width: none;
  max-height: none;
  border-radius: 4px;
  background: #faf8f4;
  box-shadow: 0 18px 48px rgba(0, 0, 0, 0.45);
  cursor: zoom-in;
  transition: width 0.12s ease-out, height 0.12s ease-out;
}

.lb-img.is-zoomed {
  cursor: grab;
}

.lb-img.is-dragging {
  cursor: grabbing;
  transition: none;
}

.lb-nav {
  position: fixed;
  top: 50%;
  transform: translateY(-50%);
  z-index: 2;
  width: 40px;
  height: 56px;
  border: 1px solid rgba(250, 248, 244, 0.16);
  border-radius: 4px;
  background: rgba(30, 28, 25, 0.68);
  color: #f3eee5;
  font-size: 28px;
  line-height: 1;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
  transition: background-color 0.15s ease, border-color 0.15s ease;
}

.lb-nav:hover {
  background: rgba(140, 45, 25, 0.78);
  border-color: rgba(223, 132, 107, 0.65);
}

.lb-nav-prev {
  left: 16px;
}

.lb-nav-next {
  right: 16px;
}

.lb-hint {
  position: relative;
  z-index: 2;
  padding: 8px 16px 12px;
  text-align: center;
  font-size: 12px;
  color: rgba(237, 234, 228, 0.65);
  pointer-events: none;
}

.lb-fade-enter-active,
.lb-fade-leave-active {
  transition: opacity 0.18s ease;
}

.lb-fade-enter-from,
.lb-fade-leave-to {
  opacity: 0;
}

@media (max-width: 640px) {
  .lb-topbar {
    padding: 10px 12px;
  }

  .lb-caption,
  .lb-hint {
    display: none;
  }

  .lb-nav {
    width: 34px;
    height: 44px;
    font-size: 22px;
  }

  .lb-nav-prev {
    left: 8px;
  }

  .lb-nav-next {
    right: 8px;
  }
}
</style>
