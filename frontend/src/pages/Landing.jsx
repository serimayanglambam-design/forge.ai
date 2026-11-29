import { useEffect, useState } from 'react'
import { AnimatePresence, motion as Motion, useReducedMotion } from 'motion/react'
import { Activity, BookOpenCheck, Boxes, ClipboardCheck, FileStack, Fingerprint, Gauge, GitBranch, Menu, RotateCcw, ScanSearch, ScrollText, ShieldCheck, UserRoundCheck, X } from 'lucide-react'
import { Link } from 'react-router-dom'
import { CapabilityArt, ForgeMark, IndustryArt, ProcessorArt } from '../components/ForgeArt'
import { Entrance, Reveal, Stagger } from '../components/Motion'
import './landing.css'

const sections = [['Features', 'features'], ['How It Works', 'workflow'], ['Use Cases', 'use-cases']]

const capabilities = [
  ['build', 'Intelligent Agent Generation', 'Turn a brief and source documents into an agent definition with a clear scope and instructions.'],
  ['ground', 'Grounded Evaluation', 'Create evaluation cases from your evidence, check coverage, and inspect the sources behind each answer.'],
  ['tune', 'Automated Optimization', 'Compare candidate revisions against a baseline and keep changes that improve the evaluation result.'],
]

const workflow = [
  { name: 'Brief & documents', icon: FileStack, text: 'Describe what your agent should do and provide the documents it can use. These inputs define the starting point for the factory.' },
  { name: 'Requirements & groundability', icon: ScanSearch, text: 'Translate the brief into requirements. Check which topics the supplied material can support and identify gaps before generation.' },
  { name: 'Agent generation', icon: Boxes, text: 'Assemble the instructions, retrieval settings, and response contract into an agent definition.' },
  { name: 'Evaluation generation & QA', icon: ClipboardCheck, text: 'Build evaluation cases from source evidence. Check that expected facts can be verified, questions are distinct, and the suite covers feasible categories.' },
  { name: 'Judging & optimization', icon: GitBranch, text: 'Evaluate the baseline, compare candidate revisions, and revert changes that fail the improvement criteria.' },
  { name: 'Final agent & report', icon: ScrollText, text: 'Review the retained agent definition alongside its evaluation report, decision history, and resource usage.' },
]

const industries = [
  { kind: 'ship', label: 'MARITIME', title: 'Maritime procurement assistant', description: 'Help procurement teams look up part specifications, supplier terms, and order constraints across catalogues and purchasing documents.' },
  { kind: 'document', label: 'PEOPLE OPERATIONS', title: 'HR policy assistant', description: 'Answer questions about leave, conduct, and travel policies with references employees can check.' },
  { kind: 'network', label: 'CUSTOM DOMAINS', title: 'Custom domain agents', description: 'Build an assistant around your own manuals, procedures, and policies, with a defined scope and an evaluation suite tailored to the work.' },
]

const reliability = [
  [ShieldCheck, 'Grounded answers', 'Keep answers tied to the supplied material.'],
  [Fingerprint, 'Verified citations', 'Use source references reviewers can inspect.'],
  [ClipboardCheck, 'Evaluation coverage', 'Check that the suite is ready before scoring.'],
  [RotateCcw, 'Automated rollback', 'Retain the stronger evaluated version.'],
  [UserRoundCheck, 'Human approval', 'Add a review checkpoint when needed.'],
  [Gauge, 'Resource budgets', 'Set limits for runtime, requests, and tokens.'],
]

function Wordmark() {
  return <span className="product-wordmark"><ForgeMark /><span>Forge<strong>AI</strong></span></span>
}

function SiteNav() {
  const [open, setOpen] = useState(false)
  return <header className="site-nav" onKeyDown={event => {
    if (event.key === 'Escape' && open) {
      setOpen(false)
      event.currentTarget.querySelector('.site-menu-toggle')?.focus()
    }
  }}>
    <div className="site-container nav-inner">
      <a href="#top" aria-label="ForgeAI home"><Wordmark /></a>
      <button className="site-menu-toggle" type="button" aria-label={open ? 'Close menu' : 'Open menu'}
        aria-expanded={open} aria-controls="site-links" onClick={() => setOpen(!open)}>{open ? <X /> : <Menu />}</button>
      <nav className={'site-links' + (open ? ' is-open' : '')} id="site-links" aria-label="Product">
        {sections.map(([label, id]) => <a key={id} href={'#' + id} onClick={() => setOpen(false)}>{label}</a>)}
        <Link className="site-button nav-launch" to="/workspace">Launch ForgeAI</Link>
      </nav>
    </div>
  </header>
}

function Workflow() {
  const [active, setActive] = useState(0)
  const reduced = useReducedMotion()
  const stage = workflow[active]
  const StageIcon = stage.icon
  return <section className="workflow-section site-band" id="workflow">
    <div className="site-container">
      <Reveal className="section-heading">
        <p className="eyebrow">HOW IT WORKS</p>
        <h2>Inside the agent factory.</h2>
        <p>Explore the stages from source material to final report.</p>
      </Reveal>
      <Reveal className="workflow-console">
        <div className="console-label"><Activity size={16} /> Conceptual workflow <span>Illustration</span></div>
        <div className="workflow-steps" role="group" aria-label="Conceptual factory stages">
          <div className="workflow-line" aria-hidden="true"><i /><i /></div>
          {workflow.map(({ name, icon: Icon }, index) => <button type="button" key={name}
            className="workflow-step" aria-pressed={active === index} aria-controls="workflow-explanation" onClick={() => setActive(index)}>
            <span><Icon size={22} /></span>{name}
          </button>)}
        </div>
        <div id="workflow-explanation" className="workflow-explanation" aria-live="polite">
          <AnimatePresence mode="wait" initial={false}>
            <Motion.div key={stage.name} className="workflow-detail" initial={{ opacity: 0, y: reduced ? 0 : 5 }}
              animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}
              transition={{ duration: reduced ? 0 : 0.17 }}>
              <div className="workflow-detail-icon"><StageIcon size={25} /></div>
              <div><h3>{stage.name}</h3><p>{stage.text}</p></div>
            </Motion.div>
          </AnimatePresence>
        </div>
      </Reveal>
    </div>
  </section>
}

export default function Landing() {
  useEffect(() => { document.title = 'ForgeAI · The AI agent factory' }, [])
  return <div className="product" id="top">
    <a href="#product-content" className="skip-link">Skip to content</a>
    <SiteNav />
    <main id="product-content" className="product-main" tabIndex={-1}>
      <section className="product-hero">
        <div className="hero-grid" aria-hidden="true" />
        <div className="site-container hero-inner">
          <Stagger className="product-hero-copy">
            <Entrance><p className="eyebrow"><span /> THE AI AGENT FACTORY</p></Entrance>
            <Entrance><h1>From documents to <em>intelligent AI agents.</em></h1></Entrance>
            <Entrance><p className="hero-description">Give ForgeAI your brief and source documents. It generates an agent, evaluates its answers against the evidence, and tests revisions before you deploy.</p></Entrance>
            <Entrance><div className="site-actions"><Link className="site-button site-primary" to="/workspace">Launch ForgeAI</Link><a className="site-button site-outline" href="#workflow">Explore Workflow</a></div></Entrance>
          </Stagger>
          <ProcessorArt />
        </div>
        <div className="site-container hero-tracks" aria-label="Agent factory capabilities">
          <span><FileStack size={17} /> Source documents</span><span><Boxes size={17} /> Agent generation</span><span><BookOpenCheck size={17} /> Evidence-based evaluation</span>
        </div>
      </section>

      <section className="capability-section site-band" id="features">
        <div className="site-container">
          <Reveal className="section-heading"><p className="eyebrow">CORE CAPABILITIES</p><h2>Build, evaluate, and refine.</h2><p>One workflow for creating agents and testing how they behave.</p></Reveal>
          <div className="capability-grid">{capabilities.map(([kind, title, description], index) =>
            <Reveal className="capability" delay={index * 0.07} key={kind}>
              <CapabilityArt kind={kind} /><div className="capability-copy"><h3>{title}</h3><p>{description}</p></div>
            </Reveal>)}</div>
        </div>
      </section>

      <Workflow />

      <section id="use-cases" className="industries">
        <div className="site-container site-band industry-heading"><Reveal className="section-heading"><p className="eyebrow">USE CASES</p><h2>Built around your domain.</h2></Reveal></div>
        {industries.map(({ kind, label, title, description }) => <div className={'industry-row industry-' + kind} key={kind}>
          <Reveal className="site-container industry-inner">
            <div className="industry-copy"><p className="eyebrow">{label}</p><h3>{title}</h3><p>{description}</p></div>
            <IndustryArt kind={kind} />
          </Reveal>
        </div>)}
      </section>

      <section className="site-band reliability">
        <div className="site-container">
          <Reveal className="section-heading"><p className="eyebrow">RELIABILITY</p><h2>Know what your agent can support.</h2><p>Inspect the evidence, review the evaluation, and control how the factory runs.</p></Reveal>
          <div className="reliability-grid">{reliability.map(([Icon, title, description], index) => <Reveal key={title} delay={index % 3 * 0.06} className="reliability-card">
            <span><Icon size={23} /></span><div><h3>{title}</h3><p>{description}</p></div>
          </Reveal>)}</div>
        </div>
      </section>

      <section className="final-cta">
        <Reveal className="site-container"><h2>Start with what you know.</h2><p>Bring your brief and documents to the ForgeAI workspace.</p><Link className="site-button site-primary" to="/workspace">Launch ForgeAI</Link></Reveal>
      </section>
    </main>

    <footer className="site-footer"><div className="site-container footer-inner">
      <a href="#top" aria-label="ForgeAI home"><Wordmark /></a>
      <nav aria-label="Footer">{sections.map(([label, id]) => <a href={'#' + id} key={id}>{label}</a>)}<Link to="/workspace">Workspace</Link></nav>
      <small>ForgeAI · AI agent factory</small>
    </div></footer>
  </div>
}