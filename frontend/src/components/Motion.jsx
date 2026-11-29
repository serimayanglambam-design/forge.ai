import { motion as Motion, useReducedMotion } from 'motion/react'

export function Reveal({ children, className, delay = 0 }) {
  const reduced = useReducedMotion()
  return <Motion.div className={className}
    initial={reduced ? false : { opacity: 0, y: 18 }}
    whileInView={{ opacity: 1, y: 0 }}
    viewport={{ amount: 0.07 }}
    transition={{ duration: reduced ? 0 : 0.46, delay: reduced ? 0 : delay, ease: 'easeOut' }}>
    {children}
  </Motion.div>
}

export function Stagger({ children, className }) {
  const reduced = useReducedMotion()
  return <Motion.div className={className} initial={reduced ? false : 'hidden'} animate="shown"
    variants={{ shown: { transition: { staggerChildren: reduced ? 0 : 0.105 } } }}>
    {children}
  </Motion.div>
}

export function Entrance({ children }) {
  const reduced = useReducedMotion()
  return <Motion.div variants={{ hidden: { opacity: 0, y: reduced ? 0 : 14 }, shown: { opacity: 1, y: 0 } }}
    transition={{ duration: reduced ? 0 : 0.5, ease: 'easeOut' }}>{children}</Motion.div>
}

export function PageMotion({ children }) {
  const reduced = useReducedMotion()
  return <Motion.div className="page-motion" initial={reduced ? false : { opacity: 0, y: 5 }}
    animate={{ opacity: 1, y: 0 }} transition={{ duration: reduced ? 0 : 0.23 }}>
    {children}
  </Motion.div>
}