// Follow mdBook's initial sidebar breakpoint when resizing an open book.
;(() => {
  const toggle = document.querySelector('#mdbook-sidebar-toggle-anchor, #sidebar-toggle-anchor')
  if (!toggle || !window.matchMedia) return
  const narrow = window.matchMedia('(max-width: 1079px)')
  let restore = false
  narrow.addEventListener('change', ({matches}) => {
    if (matches) {
      restore = toggle.checked
      if (!restore) return
      // The native handler updates ARIA and also writes the desktop preference.
      let preference
      try { preference = localStorage.getItem('mdbook-sidebar') } catch {}
      toggle.click()
      try {
        if (preference === null) localStorage.removeItem('mdbook-sidebar')
        else if (preference !== undefined) localStorage.setItem('mdbook-sidebar', preference)
      } catch {}
    } else if (restore && !toggle.checked) {
      document.querySelector('#mdbook-sidebar-toggle, #sidebar-toggle')?.click()
    }
  })
})()

// Preserve mdBook's native checkbox viewer as a fallback when JavaScript is off.
;(() => {
  const main = document.querySelector('main')
  const diagram = 'img:is([src$=".svg" i], [src$=".png" i])'
  if (!main || !window.HTMLDialogElement || !main.querySelector(diagram)) return
  const zh = document.documentElement.lang.startsWith('zh')
  const text = (cn, en) => zh ? cn : en
  const dialog = document.createElement('dialog')
  dialog.className = 'diagram-reader'
  dialog.setAttribute('aria-label', text('查看图解', 'Diagram viewer'))
  dialog.innerHTML = `<div class="diagram-controls">
    <button type="button" aria-label="${text('缩小', 'Zoom out')}">−</button>
    <button type="button">${text('全图', 'Fit')}</button>
    <button type="button" aria-label="${text('放大', 'Zoom in')}">+</button>
    <button type="button">${text('关闭', 'Close')}</button>
  </div><div class="diagram-scroll" tabindex="0" autofocus><img alt=""></div>`
  document.body.append(dialog)
  const pane = dialog.querySelector('.diagram-scroll')
  const pic = pane.firstElementChild
  const [minus, fit, plus, close] = dialog.querySelectorAll('button')
  let zoom = 1
  function resize(value, reset = false) {
    const previous = zoom
    zoom = Math.max(1, Math.min(6, value))
    const centerX = pane.scrollLeft + pane.clientWidth / 2
    const centerY = pane.scrollTop + pane.clientHeight / 2
    pic.style.width = zoom * 100 + '%'
    pane.scrollTo(reset ? 0 : centerX * zoom / previous - pane.clientWidth / 2,
                  reset ? 0 : centerY * zoom / previous - pane.clientHeight / 2)
    minus.disabled = zoom === 1
    plus.disabled = zoom === 6
  }
  minus.onclick = () => resize(zoom - 0.5)
  plus.onclick = () => resize(zoom + 0.5)
  fit.onclick = () => resize(1, true)
  close.onclick = () => dialog.close()
  dialog.addEventListener('keydown', event => event.stopPropagation())
  dialog.onclick = event => {
    if (event.target === dialog || event.target === pic) dialog.close()
  }
  function openDiagram(source) {
    pic.alt = source.alt
    pic.src = source.currentSrc || source.src
    dialog.showModal()
    // Leave the labels readable even on a narrow screen. Fit restores the overview.
    const width = source.src.toLowerCase().endsWith('.png')
      ? Math.min(source.naturalWidth || 1040, 1040)
      : 1040
    resize(width / pane.clientWidth, true)
  }
  main.addEventListener('change', event => {
    const box = event.target
    if (!box.matches('.checkbox-img:checked')) return
    const source = box.nextElementSibling
    if (!source?.matches(diagram)) return
    box.checked = false
    openDiagram(source)
  })
  // mdBook 0.4 (GitHub Pages) emits plain images without a checkbox viewer.
  for (const source of main.querySelectorAll('p > ' + diagram)) {
    if (source.closest('a, button, label')) continue
    source.tabIndex = 0
    source.setAttribute('role', 'button')
    source.setAttribute('aria-haspopup', 'dialog')
    source.addEventListener('click', () => openDiagram(source))
    source.addEventListener('keydown', event => {
      if (event.key !== 'Enter' && event.key !== ' ') return
      event.preventDefault()
      openDiagram(source)
    })
  }
})()


// The translations share a lesson outline but have different mdBook permalinks.
;(() => {
  const sections = [...document.querySelectorAll('main > h2[id]')]
  if (!sections.length || location.pathname.endsWith('/print.html')) return
  // These lessons have inserts, merged sections or a different teaching order.
  // Pair mdBook ids, never offsets. A missing or renamed id should fall back
  // to the chapter, without shifting subsequent pairs. See tools/tests/reader.cjs.
  const pairs = {
    'getting_started/first_chat.html': [
      ['mainland', 'mainland'],
      ['study-abroad', 'study-abroad'],
      ['chatgpt', 'chatgpt'],
      ['claude', 'claude'],
      ['gemini', 'gemini'],
      ['check', 'check'],
    ],
    'chapter_intro/05_use_cases.html': [
      ['应用全景概览', 'application-overview'],
      ['场景1-编程开发--ai-编程助手', 'scenario-1--programming--development--ai-coding-assistant'],
      ['场景2-数据分析--智能分析师', 'scenario-2--data-analysis--intelligent-analyst'],
      ['场景3-教育培训--ai-私人教师', 'scenario-3--education--training--ai-personal-tutor'],
      ['场景4-办公自动化--智能助理', 'scenario-4--office-automation--intelligent-assistant'],
      ['场景5-电商零售--智能客服与推荐', 'scenario-5--e-commerce--retail--smart-customer-service--recommendations'],
      ['场景6-科研助理--文献研究与实验设计', 'scenario-6--research-assistant--literature-review--experiment-design'],
      ['更多应用场景速览', 'more-application-scenarios-at-a-glance'],
      ['agent-应用的成熟度光谱', 'agent-application-maturity-spectrum'],
      ['你的第一个-agent-应用创意', 'your-first-agent-application-idea'],
      ['小结', 'summary'],
      ['-思考练习', '-thinking-exercises'],
    ],
    'chapter_intro/06_history.html': [
      ['为什么要了解发展史', 'why-study-the-history'],
      ['第一阶段符号主义智能体1950s1980s', 'phase-1-symbolic-ai-agents-1950s1980s'],
      ['第二阶段心智社会与分布式智能1980s1990s', 'phase-2-society-of-mind-and-distributed-intelligence-1980s1990s'],
      ['第三阶段联结主义与深度学习1990s2020s', 'phase-3-connectionism-and-deep-learning-1990s2020s'],
      ['第四阶段llm-驱动的智能体2023至今', 'phase-4-llm-driven-agents-2023present'],
      ['发展脉络总结', 'summary-of-the-development-arc'],
      ['小结', 'summary'],
      ['-思考练习', '-thinking-exercises'],
      ['参考文献', 'references'],
      ['-第一章总结', '-chapter-1-summary'],
    ],
    'chapter_llm/01_how_llm_works.html': [
      ['1-第一个反直觉真相llm-根本没在思考它只是疯狂猜下一个词', '1-a-simple-starting-point-autoregressive-next-token-prediction'],
      ['2-注意力机制让模型学会它到底指谁的魔法', '2-transformer-attention-is-all-you-need'],
      ['3-从写续集到会聊天一个对话模型是怎么炼成的', '3-from-pre-training-to-conversation-the-three-stages-of-llm-alchemy'],
      ['4-大模型为什么突然开窍揭秘涌现能力的临界点', '4-emergent-abilities-the-magic-of-11--2'],
      ['5-越大真的越强吗scaling-laws-背后的暴力美学', '5-scaling-laws-the-secret-behind-bigger-is-better'],
      ['6-为什么聪明模型开始慢思考快与慢的两套-agent-大脑', '6-the-rise-of-reasoning-models-from-fast-thinking-to-slow-thinking'],
      ['7-别全塞进-prompt上下文窗口与模型的记忆极限', '7-context-window-the-agents-working-memory-and-the-kv-cache-challenge'],
      ['8-幻觉不是-bug拆解-llm-的编故事与知识截止', '8-core-limitations-knowledge-cutoff-and-the-nature-of-hallucination'],
      ['9-把-llm-当天才囚徒开发-agent-的-3-条实战心法', '9-summary-and-implications-for-agent-development'],
    ],
    'chapter_llm/02_prompt_engineering.html': [
      ['1-一句话定义为什么它叫工程而不是话术', 'what-is-prompt-engineering'],
      ['2-模型的三段式内存system--user--assistant-各管什么', 'message-structure-system--user--assistant'],
      ['3-你的-agent-有一个上帝视角system-prompt-才是真正的系统内核', 'system-prompt-the-powerful-tool-for-shaping-model-persona'],
      ['4-唤醒模型的隐藏人格一个角色设定能调动多少专业知识', 'role-playing-activating-the-models-specialized-knowledge'],
      ['5-防越狱的第一道墙用分隔符把用户文本和系统指令隔开', 'delimiters-the-moat-against-prompt-injection'],
      ['6-把好答案写进规则里用约束与格式精确控制输出', 'constraints--formatting-precise-output-control'],
      ['8-prompt-不是一次成型的用-6-步迭代法替代玄学调参', 'iterative-optimization-prompt-debugging-methodology'],
      ['9-拿来即用的检查清单高质量-prompt-的-6-条黄金原则', 'golden-principles-of-prompt-design'],
      ['10-从入门到精通这份必读论文与官方指南清单', 'references--further-reading'],
      ['11-收个尾把这一章变成你-agent-开发的-4-个肌肉记忆', 'summary'],
    ],
    'chapter_llm/03_prompting_strategies.html': [
      ['zero-shot直接提问', 'zero-shot-direct-questioning'],
      ['few-shot示例引导学习', 'few-shot-example-guided-learning'],
      ['chain-of-thoughtcot让模型想出来', 'chain-of-thought-cot-making-the-model-think-it-through'],
      ['高级策略tree-of-thoughttot', 'advanced-strategy-tree-of-thought-tot'],
      ['react推理与行动交织', 'react-interweaving-reasoning-and-action'],
      ['提示策略选择指南', 'prompting-strategy-selection-guide'],
      ['实战综合策略对比', 'practice-comprehensive-strategy-comparison'],
      ['小结', 'summary'],
      ['参考文献', 'references'],
    ],
    'chapter_tools/01_why_tools.html': [
      ['llm-的三个先天残疾', 'the-limitations-of-llms'],
      ['工具能做什么一张全景图', 'tool-classification-system'],
      ['安全性能力越大风险越大', 'tool-safety-with-great-power-comes-great-responsibility'],
      ['小结', 'summary'],
    ],
    'chapter_tools/02_function_calling.html': [
      ['完整流程5-步', 'the-complete-function-calling-flow'],
      ['function-calling-与-mcp-的关系', 'the-relationship-between-function-calling-and-mcp'],
      ['小结', 'summary'],
    ],
    'chapter_tools/03_custom_tools.html': [
      ['核心观点工具设计质量--模型能力', 'tool-design-principles'],
      ['一个完整的工具设计清单', 'tool-development-best-practices'],
      ['小结', 'summary'],
    ],
    'chapter_memory/02_short_term_memory.html': [
      ['策略一全量保留', 'basic-conversation-history-management'],
      ['策略二滑动窗口', 'sliding-window-controlling-history-length'],
      ['策略三摘要压缩', 'summary-compression-intelligently-compressing-history'],
      ['小结', 'summary'],
    ],
    'chapter_memory/03_long_term_memory.html': [
      ['向量数据库的工作原理', 'how-vector-databases-work'],
      ['用-chromadb-构建记忆系统', 'building-a-memory-system-with-chromadb'],
      ['小结', 'summary'],
      ['参考文献', 'references'],
    ],
    'chapter_memory/04_working_memory.html': [
      ['为什么需要工作记忆', 'why-do-agents-need-working-memory'],
      ['scratchpad-模式的核心设计', 'basic-scratchpad-implementation'],
      ['react-中的工作记忆', 'working-memory-in-react'],
      ['小结', 'summary'],
    ],
    'chapter_context_engineering/04_practice_context_builder.html': [
      ['项目目标', 'project-goal'],
      ['gssc-流水线概述', 'gssc-pipeline-overview'],
      ['完整流水线gsscpipeline', 'complete-implementation'],
      ['小结', 'summary'],
      ['-思考练习', '-reflection-exercises'],
      ['参考文献', 'references'],
    ],
    'chapter_harness/04_production_cases.html': [
      ['案例一openai-百万行代码实验', 'case-1-openais-million-line-code-experiment'],
      ['案例二langchain-terminal-bench-20-优化', 'case-2-langchain-terminal-bench-20-optimization'],
      ['案例三stripe-minions每周-1000-pr', 'case-3-stripe-minions--1000-prs-per-week'],
      ['四大案例横向对比', 'cross-case-comparison'],
      ['小结', 'summary'],
      ['参考资料', 'references'],
    ],
    'chapter_skill/05_practice_skill_system.html': [
      ['项目目标', 'project-goals'],
      ['项目结构', 'project-structure'],
      ['第一步定义技能', 'step-1-define-skills'],
      ['第二步实现技能管理器', 'step-2-implement-the-skill-manager'],
      ['第三步实现-agent-核心逻辑', 'step-3-implement-agent-core-logic'],
      ['第四步主程序', 'step-4-main-program'],
      ['运行效果', 'running-output'],
      ['扩展方向', 'extension-directions'],
      ['小结', 'summary'],
    ],
    'chapter_langchain/02_chains.html': [
      ['流式输出为什么边做边说很重要', 'streaming-output-chains'],
      ['小结', 'summary'],
    ],
    'chapter_langchain/04_lcel.html': [
      ['四个最常用原语', 'lcel-core-concepts'],
      ['错误处理与重试生产级韧性', 'error-handling-and-retry'],
      ['小结', 'summary'],
    ],
    'chapter_langgraph/01_why_graph.html': [
      ['理论背景有限状态机与图计算', 'theoretical-background-finite-state-machines-and-graph-computing'],
      ['真实业务场景分析', 'real-world-business-scenario-analysis'],
      ['线性链的局限', 'limitations-of-linear-chains'],
      ['图结构的优势', 'advantages-of-graph-structures'],
      ['langgraph-的核心设计', 'langgraphs-core-design'],
      ['小结', 'summary'],
      ['参考文献', 'references'],
    ],
    'chapter_langgraph/06_practice_workflow_agent.html': [
      ['小结', 'summary'],
    ],
    'chapter_openclaw/01_history_and_positioning.html': [
      ['一为什么-openclaw-重要', 'why-openclaw-matters'],
      ['二一段简短的演变史', 'a-brief-naming-history'],
      ['三openclaw-在-harness-谱系中的位置', 'openclaws-place-in-the-harness-spectrum'],
      ['四与工业级-harnessclaude-code的三个根本差异', 'three-fundamental-differences-from-claude-code'],
      ['五openclaw-的核心模块', 'the-4-core-subsystems'],
      ['七本节小结', 'section-summary'],
    ],
    'chapter_openclaw/03_architecture.html': [
      ['六与第-8-章-harness-engineering-的对照', 'mapping-to-chapter-8s-six-pillars'],
      ['七本节小结', 'section-summary'],
    ],
    'chapter_openclaw/04_channels.html': [
      ['二5-大渠道特性一览', 'five-channels-at-a-glance'],
      ['四群聊和私聊', 'group-chat--dm-policies'],
      ['六whatsapp-的特殊性qr-绑定的工程影响', 'whatsapp-qr-linking-engineering-impact'],
      ['十跨渠道人格一致session-合并', 'cross-channel-identity'],
      ['十一本节小结', 'section-summary'],
    ],
    'chapter_openclaw/05_skills_and_plugins.html': [
      ['一skillmdopenclaw-的扩展契约', 'skillmd-openclaws-extension-contract'],
      ['二clawhub技能市场', 'clawhub-the-skill-marketplace'],
      ['三社区-fork--改写核心抽象的质量证明', 'community-forks-proof-of-sound-abstraction'],
      ['五本节小结', 'section-summary'],
    ],
    'chapter_openclaw/06_practice.html': [
      ['一本节目标', 'goal'],
      ['三第一步基础部署与配置', 'step-1-install--initialize'],
      ['四第二步设计五个技能', 'step-3-register-the-five-operations'],
      ['八本节小结', 'section-summary'],
    ],
    'chapter_openclaw/07_lessons_for_engineers.html': [
      ['一openclaw-给-agent-工程师的-5-个核心启示', '5-engineering-insights'],
      ['七一个观察openclaw-的开源生态引爆点现象', 'the-ecosystem-ignition-phenomenon'],
      ['八本节小结', 'section-summary'],
    ],
    'chapter_hermes/01_birth_and_philosophy.html': [
      ['一从-openclaw-的同源兄弟说起', 'from-openclaws-cousin'],
      ['二nous-research-与hermes系列', 'nous-research--the-hermes-name'],
      ['三成长型-agent的设计哲学', 'the-4-layer-design-philosophy'],
      ['四为什么自进化这件事重要', 'why-self-evolution-matters'],
      ['五hermes-与-openclaw-的精确边界', 'hermes-vs-openclaw-precise-boundary'],
      ['七官方事实清单以仓库-main-分支为准', 'verifiable-facts-per-main-branch'],
      ['八本节小结', 'section-summary'],
    ],
    'chapter_hermes/02_install_and_migration.html': [
      ['一5-种部署场景', '5-deployment-scenarios'],
      ['四方式-cdocker-沙箱部署', 'mode-c-docker'],
      ['五方式-d从-openclaw-平迁hermes-claw-migrate', 'mode-d-hermes-claw-migrate-from-openclaw'],
      ['六方式-eserverless-后端modal--daytona', 'mode-e-serverless-modal--daytona'],
      ['七首次启动onboarding-wizard', 'onboarding-wizard'],
      ['八本节小结', 'section-summary'],
    ],
    'chapter_hermes/04_self_evolving_skills.html': [
      ['一问题为什么技能需要自进化', 'the-problem'],
      ['二闭环总览五个阶段', 'the-5-stage-loop'],
      ['八一个完整的-trace从任务到技能', 'a-concrete-example'],
      ['九与人工技能库的本质区别', 'vs-a-human-maintained-skill-library'],
      ['十练习中的安全边界', 'safeguards-in-the-exercise'],
      ['十一本节小结', 'section-summary'],
    ],
    'chapter_hermes/05_memory.html': [
      ['一为什么记忆是-hermes-的关键差异化', 'why-three-layers'],
      ['二三层架构总览', 'the-three-layers'],
      ['八本节小结', 'section-summary'],
    ],
    'chapter_hermes/06_nudge_engine.html': [
      ['一nudge-engine-是什么', 'what-the-nudge-engine-is'],
      ['二nudge-的-4-种触发机制', '4-trigger-mechanisms'],
      ['四honcho-dialectic用户建模', 'honcho-dialectic-user-modeling'],
      ['五周期性-skill-评审weekly-review', 'weekly-skill-review'],
      ['六跨渠道学习把所有渠道学到的经验合并', 'cross-channel-learning'],
      ['七与-reflective-agent--reflexion-的关系', 'vs-reflexion-the-academic-predecessor'],
      ['八本节小结', 'section-summary'],
    ],
    'chapter_hermes/07_lessons_philosophy.html': [
      ['一把-hermes-看作系统级方法论', 'the-one-thing-to-take-away'],
      ['二原则-1把长跑当作默认假设', '1-treat-long-running-as-the-default-assumption'],
      ['三原则-2把可持续沉淀作为核心能力', '2-make-persistent-distillation-a-core-capability'],
      ['四原则-3把反馈做成闭环', '3-close-the-feedback-loop'],
      ['五原则-4跨渠道--重复数据', '4-decide-your-cross-channel-strategy'],
      ['六原则-5可换内核plugin--extension-长期可控', '5-swappable-kernel--long-term-control'],
      ['八把-6-条原则压成一句', 'squeezed-into-one-sentence'],
      ['九本部分小结harness-谱系--hermes', 'chapter-summary'],
    ],
    'chapter_claude_code/01_industry_history.html': [
      ['一为什么本章从-autogpt-开始', 'why-this-chapter-starts-with-autogpt'],
      ['二autogpt2023-年-4-月agent概念的破圈', 'autogpt-april-2023--agent-goes-mainstream'],
      ['三babyagi2023-年-4-月任务管理型-agent-的雏形', 'babyagi-april-2023--the-seed-of-task-management'],
      ['四openhands原-opendevin2024-年-3-月第一个行动型开源-agent', 'openhands-formerly-opendevin-march-2024--the-first-action-oriented-open-agent'],
      ['五autogen2023-年底2024多-agent-对话框架', 'autogen-late-2023--2024--multi-agent-dialogue'],
      ['六crewai2024-年初角色扮演式框架', 'crewai-early-2024--role-playing'],
      ['八把整条脉络画成一张图', 'the-whole-lineage-in-one-picture'],
      ['九本节小结', 'section-summary'],
    ],
    'chapter_deepseek_harness/02_install_and_modes.html': [
      ['一四种姿势一览', 'four-profiles-at-a-glance'],
      ['二方式-astandard标准模式日常干活', 'mode-a-standard--daily-work'],
      ['三方式-bminimal极简模式跑基准测试', 'mode-b-minimal--benchmarking'],
      ['四方式-cptcptc-模式程序化工具调用', 'mode-c-ptc--programmatic-tool-calling'],
      ['五方式-dcreate创造模式写插件原型', 'mode-d-create--plugin-prototyping'],
      ['七安装三种方式含-docker--源码', 'install-3-ways'],
      ['九本节小结', 'section-summary'],
    ],
    'chapter_deepseek_harness/03_cordis_architecture.html': [
      ['一cordis-是什么', 'what-cordis-is'],
      ['二deepseek-harness-的插件拓扑', 'deepseek-harness-plugin-topology-standard-profile'],
      ['三插件之间的通信服务与事件', 'communication-services--events'],
      ['四trajectory轨迹回放cordis-给的免费能力', 'trajectory-git-style-replay--fork'],
      ['五与事件流--沙箱--状态图的范式对照', 'paradigm-comparison'],
      ['七本节小结', 'section-summary'],
    ],
    'chapter_deepseek_harness/05_comparison.html': [
      ['二12-维对比表', 'overview-table'],
      ['四按需求场景选', 'decision-tree'],
      ['五它们可以并存吗', 'typical-combinations'],
      ['七本节小结', 'section-summary'],
    ],
    'chapter_deepseek_harness/06_lessons_philosophy.html': [
      ['一本节核心问题', 'the-core-question'],
      ['二原则-1内核薄业务野', '1-thin-kernel-wild-business-logic'],
      ['三原则-2可降级--可降级链', '2-degradable--fallback-chains'],
      ['四原则-3能力可换--接口稳定', '3-capability-swappable--stable-interface'],
      ['五原则-4插件必须有显式的依赖图', '4-explicit-dependency-graphs'],
      ['六原则-5可观测性要插件级', '5-observability-at-plugin-level'],
      ['七把-5-条原则压成一句', 'squeezed-into-one-sentence'],
      ['九本节小结', 'section-summary'],
    ],
    'chapter_deepseek_harness/07_summary_and_decision_matrix.html': [
      ['二第三部分全景回顾', 'part-iii-recap'],
      ['三选型矩阵一张表', 'the-decision-matrix'],
      ['四6-框架对照表一图全览', '6-framework-comparison'],
      ['六三种典型技术栈推荐', 'three-typical-stacks'],
      ['七第三部分小结', 'part-iii-conclusion'],
    ],
    'chapter_18_multi_agent/05_practice_dev_team.html': [
      ['系统设计', 'system-design'],
      ['小结', 'summary'],
    ],
    'chapter_18_multi_agent/07_crewai.html': [
      ['核心抽象agent--task--crew', 'core-abstraction-agent--task--crew'],
      ['两种执行流程', 'two-execution-processes'],
      ['flows从角色协作到精确编排', 'flows-precise-orchestration'],
      ['crewai-vs-langgraph', 'crewai-vs-langgraph'],
    ],
    'chapter_19_protocol/06_autogen.html': [
      ['杀手级特性代码执行沙箱', 'killer-feature-code-execution-sandbox'],
      ['多-agent-群组对话', 'group-chat-modes'],
      ['autogen-vs-crewai', 'autogen-vs-crewai'],
    ],
    'chapter_22_deployment/02_api_service.html': [
      ['为什么选-fastapi', 'why-choose-fastapi'],
      ['真实可运行的服务reference-agent', 'try-the-reference-service'],
      ['小结', 'summary'],
    ],
  }
  const page = location.pathname.replace(/\/$/, '/index.html').split('/').slice(-2).join('/')
  const pairIds = pairs[page]
  const language = document.documentElement.lang.startsWith('zh') ? 0 : 1
  const matched = new Map(pairIds?.map((ids, i) => [ids[language], 'pair-' + i]))
  function key(heading) {
    if (pairIds) return matched.get(heading.id)
    if (page === 'chapter_llm/04_api_basics.html' && heading.id === 'first-request') return heading.id
    const title = heading.textContent.trim().replace(/^[^\p{L}\d]+/u, '')
    if (page.endsWith('/index.html')) {
      if (/^(学习目标|chapter goals|learning objectives)$/i.test(title)) return 'goals'
      if (/^(学习路径|learning path)$/i.test(title)) return 'path'
      if (/^(本章结构|chapter structure)$/i.test(title)) return 'structure'
      if (/^(本章概览|本章导读|chapter overview|chapter introduction)$/i.test(title)) return 'overview'
      if (/^(扩展项目|extended projects)$/i.test(title)) return 'projects'
      if (/^(为什么需要单独一章？|why a dedicated chapter\?)$/i.test(title)) return 'dedicated'
    }
    if (/^(参考文献|参考资料|扩展阅读|延伸阅读|案例阅读|references|further reading)$/i.test(title)) return 'references'
    if (/^(小结|总结|本章小结|本章总结|summary|chapter summary)$/i.test(title)) return 'summary'
    if (/^(思考练习|思考题|动手练习|thinking exercises?|reflection exercises?|practice problems)$/i.test(title)) return 'practice'
    if (/^(本章练习|练习|chapter exercises|exercises( for this chapter)?|offline exercise on checking extracted values against the source)$/i.test(title)) return 'exercises'
    return ''
  }
  // Some editions have an extra exercise or bibliography. Don't count those as lessons.
  const outline = sections.filter(h => !key(h))
  const destinations = new Map()
  sections.forEach(h => {
    if (pairIds && !matched.has(h.id)) return
    const part = key(h) || `${outline.length}-${outline.indexOf(h) + 1}`
    const hash = '#read-section-' + part
    destinations.set(hash, destinations.has(hash) ? null : h)
  })

  function restore() {
    if (!location.hash.startsWith('#read-section-')) return
    const heading = destinations.get(location.hash)
    // If the target edition has a different outline, keep the chapter link.
    const url = new URL(location.href)
    url.hash = heading ? heading.id : ''
    history.replaceState(history.state, '', url.href)
    if (heading) heading.scrollIntoView({ block: 'start', behavior: 'instant' })
  }
  if (document.readyState === 'complete') restore()
  else window.addEventListener('load', restore, { once: true })

  function prepare(event) {
    const link = event.target.closest('.edition-switch, .lang-toggle')
    if (!link) return
    let current
    if (scrollY > 0) {
      for (const h of sections) {
        if (h.getBoundingClientRect().top > 110) break
        current = h
      }
    }
    // The last heading often cannot reach the top, even at maximum scroll.
    // Keep an explicit deep link on a round trip while it is still visible.
    if (location.hash && scrollY + innerHeight >= document.documentElement.scrollHeight - 1) {
      const linked = sections.find(h => '#' + encodeURIComponent(h.id) === location.hash)
      if (linked && linked.getBoundingClientRect().top > 110) current = linked
    }
    link.hash = ''
    for (const [hash, h] of destinations) {
      if (current === h) link.hash = hash
    }
  }
  for (const type of ['pointerdown', 'click', 'contextmenu', 'focusin']) {
    document.addEventListener(type, prepare, true)
  }
})()
