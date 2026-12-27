// Run with node tools/tests/reader.cjs after building both languages.
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const vm = require('node:vm')
const root = path.resolve(__dirname, '../..')
const reader = new vm.Script(fs.readFileSync(path.join(root, 'theme/reader.js'), 'utf8'))

function render(lang, page, hash = '', extraHeading = false) {
  const file = path.join(root, 'book', lang, page.endsWith('/') ? page + 'index.html' : page)
  const body = fs.readFileSync(file, 'utf8').split('<main>')[1].split('</main>')[0]
  let active = 0
  let click, restored
  const headings = [...body.matchAll(/<h2 id="([^"]+)"[^>]*>(.*?)<\/h2>/gs)].map(([, id, title]) => ({
    id, textContent: title.replace(/<[^>]+>/g, ''),
    scrollIntoView() { restored = this.id },
    getBoundingClientRect() { return {top: (headings.indexOf(this) - active) * 300} },
  }))
  if (extraHeading) headings.splice(1, 0, { ...headings[0], id: 'new', textContent: 'New' })
  const document = {
    readyState: 'complete', documentElement: {lang, scrollHeight: 2000},
    querySelector() {}, querySelectorAll: () => headings,
    addEventListener(type, cb) { if (type === 'click') click = cb },
  }
  const location = new URL('https://example.test/_read/agent/' + lang + '/' + page + hash)
  const history = {replaceState(state, title, href) { location.href = href }}
  const context = {document, location, history, URL, scrollY: 200, innerHeight: 750}
  reader.runInNewContext(context)
  return {
    restored,
    switchAt(id, bottom = false) {
      active = headings.findIndex(h => h.id === id)
      assert.notEqual(active, -1, id)
      if (bottom) {
        active--
        context.scrollY = 1250
      }
      const link = {hash: '#stale'}
      click({target: {closest: () => link}})
      return link.hash
    },
  }
}

for (const [page, chinese, english] of [
  ['getting_started/first_chat.html', 'mainland', 'mainland'],
  ['getting_started/first_chat.html', 'study-abroad', 'study-abroad'],
  ['getting_started/first_chat.html', 'chatgpt', 'chatgpt'],
  ['getting_started/first_chat.html', 'claude', 'claude'],
  ['getting_started/first_chat.html', 'gemini', 'gemini'],
  ['getting_started/first_chat.html', 'check', 'check'],
  ['chapter_llm/04_api_basics.html', 'first-request', 'first-request'],
  ['chapter_llm/', '-学习路径', '-learning-path'],
  ['chapter_llm/index.html', '本章概览', 'chapter-overview'],
  ['chapter_tools/02_function_calling.html', '完整流程5-步', 'the-complete-function-calling-flow'],
  ['chapter_memory/02_short_term_memory.html', '策略二滑动窗口', 'sliding-window-controlling-history-length'],
  ['chapter_context_engineering/01_context_vs_prompt.html', '-思考练习', '-reflection-exercises'],
  ['chapter_skill/05_practice_skill_system.html', '第一步定义技能', 'step-1-define-skills'],
  ['chapter_hermes/02_install_and_migration.html', '四方式-cdocker-沙箱部署', 'mode-c-docker'],
]) {
  const hash = render('zh', page).switchAt(chinese)
  const en = render('en', page, hash)
  assert.equal(en.restored, english, page)
  const back = en.switchAt(english, english === '-learning-path')
  assert.equal(render('zh', page, back).restored, chinese, page)
}

// Insert a heading in only one translation. It should have no invented counterpart.
const skills = 'chapter_skill/05_practice_skill_system.html'
const extra = render('en', skills, '', true)
assert.equal(extra.switchAt('new'), '')
assert.equal(render('zh', skills, extra.switchAt('step-1-define-skills')).restored, '第一步定义技能')
assert.equal(render('zh', skills).switchAt('四步构建导航'), '')
console.log('Reader language switch tests passed.')
