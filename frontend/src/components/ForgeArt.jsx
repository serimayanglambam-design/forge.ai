import { useId } from 'react'
import { motion as Motion, useMotionValue, useReducedMotion, useSpring } from 'motion/react'

export function ForgeMark({ size = 32 }) {
  return <svg width={size} height={size} viewBox="0 0 40 40" fill="none" aria-hidden="true">
    <path d="M20 2.5 36 11.7v16.6L20 37.5 4 28.3V11.7Z" stroke="currentColor" strokeWidth="2.3" />
    <path d="m11 15 9-5 9 5-9 5v10l-5-2.9V17.2Zm10.7 7 7.3-4.2v5.8l-7.3 4.2Z" fill="currentColor" />
  </svg>
}

const circuits = [
  'M263 218 160 162h-54l-28-28H15', 'M239 235 133 184H61L35 158H12',
  'M214 251 128 210H72l-18-18H12', 'M214 280 125 319H61l-25 25H12',
  'M232 298 139 345H99l-40 40H21', 'M267 310 164 367h-23l-22 22v36H91',
  'M331 218 434 162h47l33-29h67', 'M354 236 462 184h65l29-28h31',
  'M377 254 473 211h53l22-21h43', 'M374 280 474 320h48l30 30h38',
  'M359 298 455 349h34l35 38h49', 'M332 311 437 368h24l27 30v32h34',
  'M281 194v-37l-36-23V87l-38-20', 'M312 194v-48l44-23V76l33-19',
  'M279 330v36l-33 22v46l-32 23', 'M317 331v47l34 18v41l38 20',
]

export function CircuitFlow({ paths, className }) {
  return <g className={className} fill="none">{paths.map((path, index) => <g key={path}>
    <path d={path} stroke="currentColor" strokeOpacity=".57" strokeWidth="1.2" />
    {index % 2 === 0 && <path className="circuit-pulse" d={path} stroke="#96f2ff" strokeWidth="2.5" strokeLinecap="round" pathLength="100" style={{ animationDelay: (index * -0.37) + 's' }} />}
  </g>)}</g>
}

function Chip({ id }) {
  return <g className="forge-chip">
    <path d="m171 273 128-73 128 73v29l-128 74-128-74Z" fill="#0c1945" stroke="#2a72ce" />
    <path d="M171 273 299 347 427 273v29l-128 74v-29l-128-74Z" fill="#102d67" />
    <path d="M299 347 427 273v29l-128 74Z" fill="#0b1743" />
    <path d="m171 273 128-73 128 73-128 74Z" fill={'url(#' + id + '-base)'} stroke="#4098ee" strokeWidth="1.4" />
    <path d="m185 272 114-64 114 64-114 66Z" fill="none" stroke="#4176e0" opacity=".65" />
    <path d="m204 248 95-55 95 55v27l-95 55-95-55Z" fill="#0a2364" stroke="#3672dc" />
    <path d="M204 248 299 303 394 248v27l-95 55v-27l-95-55Z" fill="#1854b0" />
    <path d="M299 303 394 248v27l-95 55Z" fill="#102e83" />
    <path d="m204 248 95-55 95 55-95 55Z" fill={'url(#' + id + '-chip)'} stroke="#6ce7ff" strokeWidth="1.6" />
    <path d="m221 248 78-44 78 44-78 45Z" fill="#10449b" fillOpacity=".42" stroke="#61bfff" />
    <path d="m236 248 63-36 63 36-63 36Z" fill="#1356be" fillOpacity=".47" stroke="#48c1ff" />
    <path d="m268 245 31-18 30 18-30 18Zm31 18v12m-19-21v10m38-10v10" fill="none" stroke="#a8f7ff" strokeWidth="2.8" strokeLinejoin="round" />
    <path d="m277 244 22-13 22 13-22 13Z" fill="#70ecff" className="chip-light" />
    {Array.from({ length: 8 }, (_, i) => <g key={i} stroke="#75cfff" strokeWidth="1.5" opacity=".8">
      <path d={'M' + (219 + i * 9) + ' ' + (270 + i * 5.1) + 'v9'} />
      <path d={'M' + (309 + i * 9) + ' ' + (305 - i * 5.1) + 'v9'} />
    </g>)}
  </g>
}

export function ProcessorArt() {
  const id = useId()
  const reduced = useReducedMotion()
  const x = useMotionValue(0)
  const y = useMotionValue(0)
  const springX = useSpring(x, { stiffness: 80, damping: 23 })
  const springY = useSpring(y, { stiffness: 80, damping: 23 })

  return <div className="processor" onPointerMove={event => {
    if (reduced || event.pointerType !== 'mouse') return
    const bounds = event.currentTarget.getBoundingClientRect()
    x.set(((event.clientX - bounds.left) / bounds.width - 0.5) * 22)
    y.set(((event.clientY - bounds.top) / bounds.height - 0.5) * 16)
  }} onPointerLeave={() => { x.set(0); y.set(0) }}>
    <Motion.svg style={reduced ? undefined : { x: springX, y: springY }} viewBox="0 0 600 480" role="img" aria-label="Illustration of documents and data flowing into a ForgeAI processor">
      <defs>
        <linearGradient id={id + '-base'} x2="0" y2="1"><stop stopColor="#183e8f" /><stop offset="1" stopColor="#102050" /></linearGradient>
        <linearGradient id={id + '-chip'} x2=".8" y2="1"><stop stopColor="#1a60c7" /><stop offset=".5" stopColor="#1568df" /><stop offset="1" stopColor="#232b81" /></linearGradient>
        <radialGradient id={id + '-glow'}><stop stopColor="#186dff" stopOpacity=".75" /><stop offset="1" stopColor="#184fff" stopOpacity="0" /></radialGradient>
      </defs>
      <ellipse cx="300" cy="263" rx="284" ry="203" fill={'url(#' + id + '-glow)'} opacity=".66" />
      <path d="m38 272 261-156 261 156-261 153Z" fill="#0a1631" fillOpacity=".45" stroke="#25549c" />
      <path d="m70 273 229-132 229 132-229 132Z" fill="none" stroke="#279cff" strokeOpacity=".37" strokeDasharray="3 7" />
      <CircuitFlow className="processor-circuits" paths={circuits} />
      {Array.from({ length: 25 }, (_, i) => <circle key={i} className="spark" cx={17 + (i * 131) % 560} cy={38 + (i * 83) % 407}
        r={i % 4 === 0 ? 2.8 : 1.35} fill={i % 3 === 0 ? '#7063e8' : '#70dcff'} style={{ animationDelay: (i * -0.6) + 's' }} />)}
      <Chip id={id} />
      <g transform="translate(91 84)"><g className="float-shape"><path d="M0 0h36l13 13v48H0Z" fill="#142c5c" stroke="#39baff" /><path d="M36 0v13h13M9 25h29M9 34h22M9 43h26" fill="none" stroke="#81e2ff" strokeWidth="1.6" /></g></g>
      <g transform="translate(489 80)"><g className="float-shape delayed"><rect width="65" height="47" rx="8" fill="#20245f" stroke="#8494ff" /><path d="m22 14-10 9 10 9m20-18 10 9-10 9m-6-21-7 24" fill="none" stroke="#a6dfff" strokeWidth="1.8" /></g></g>
      <g transform="translate(464 365)"><g className="float-shape"><rect width="48" height="47" rx="8" fill="#112758" stroke="#48c5ee" /><path d="m14 22 7 7 14-14" fill="none" stroke="#9ff5ff" strokeWidth="2.4" /></g></g>
    </Motion.svg>
  </div>
}

function Tile({ x, y, lift = 0, color }) {
  return <g transform={'translate(' + x + ' ' + (y - lift) + ')'}>
    <path d="m-79 0 79-44L79 0v16L0 61l-79-45Z" fill="#26469f" />
    <path d="M0 45 79 0v16L0 61Z" fill="#172c72" />
    <path d="m-79 0 79-44L79 0 0 45Z" fill={color} stroke="#a7dcff" strokeWidth="1.1" />
    <path d="m-62 0 62-34L62 0 0 35Z" fill="none" stroke="#b9eaff" opacity=".54" />
  </g>
}

export function CapabilityArt({ kind }) {
  const id = useId()
  const symbol = {
    build: 'M-24 0 0-15 24 0 0 15ZM-24 0v15L0 30l24-15V0M0 15v15',
    ground: 'M0-21c8 6 16 8 23 9v16C23 17 11 25 0 30-11 25-23 17-23 4v-16c7-1 15-3 23-9Zm-10 23 7 7 14-15',
    tune: 'M-20-15h40m-40 13h40m-40 13h40m-28-31v10m17 3v10m-13 3v10',
  }[kind]
  return <svg viewBox="0 0 310 180" className="cap-art" aria-hidden="true">
    <defs><linearGradient id={id}><stop stopColor={kind === 'tune' ? '#7063e8' : '#1463f3'} /><stop offset="1" stopColor="#08c8ed" /></linearGradient></defs>
    <ellipse cx="155" cy="148" rx="114" ry="23" fill="#497bfa" opacity=".1" />
    <path d="m12 120 68-40m132 69 78-45M31 151l54-30m120-56 49-29" stroke="#7eb7f6" strokeDasharray="3 5" fill="none" />
    <Tile x={155} y={111} color="#a8c8ff" />
    <g className="float-shape"><Tile x={155} y={91} color={'url(#' + id + ')'} />
      <g transform="translate(155 82)"><path d={symbol} fill="none" stroke="#e9fbff" strokeWidth="2.5" strokeLinejoin="round" strokeLinecap="round" /></g>
    </g>
    <circle className="spark" cx="66" cy="62" r="3" fill="#1463f3" /><circle className="spark delayed" cx="249" cy="86" r="4" fill="#08a9df" />
  </svg>
}

export function IndustryArt({ kind }) {
  const id = useId()
  return <svg className="industry-art" viewBox="0 0 480 252" aria-hidden="true">
    <defs><linearGradient id={id} x2="1" y2="1"><stop stopColor="#08c8ed" /><stop offset="1" stopColor="#3466fa" /></linearGradient></defs>
    <path d="M0 186h480M0 155h480M0 124h480M0 93h480M80 0v252m80-252v252m80-252v252m80-252v252m80-252v252"
      fill="none" stroke="#5595eb" opacity=".14" />
    <ellipse cx="240" cy="187" rx="172" ry="26" fill="#268ce9" opacity=".13" />
    {kind === 'ship' && <>
      <g className="waterline" fill="none" stroke="#60dfff" strokeWidth="2"><path d="M38 191q24-12 48 0t48 0 48 0 48 0 48 0 48 0 48 0 48 0" /><path opacity=".45" d="M56 211q24-12 48 0t48 0 48 0 48 0 48 0 48 0 48 0" /></g>
      <g className="float-shape">
        <path d="M66 151h310l42-21-26 49H103Z" fill={'url(#' + id + ')'} stroke="#88e9ff" />
        <path d="M103 179h289l-11 7H113Z" fill="#133c92" />
        <path d="M101 150v-44h67v44m-51-44V88h42v18m-21-18V60m-15 15h30" fill="#132c69" stroke="#90ddff" strokeWidth="2" />
        <path d="M182 148v-26h56v26m5 0v-45h54v45m6 0v-28h57v28" fill="#324dd6" stroke="#8bcaff" strokeWidth="1.6" />
        <path d="M111 117h45m33 12h40m20-17h41m19 16h43" stroke="#89ddff" strokeDasharray="4 4" />
      </g>
    </>}
    {kind === 'document' && <g className="float-shape">
      <rect x="158" y="52" width="126" height="142" rx="12" fill="#8cbaff" transform="rotate(-13 221 120)" />
      <rect x="192" y="49" width="130" height="153" rx="12" fill="#f4fbff" stroke="#83b7ff" strokeWidth="2" transform="rotate(9 257 123)" />
      <path d="M207 39h61l33 34v118h-94Z" fill="#fff" stroke="#1463f3" strokeWidth="2" /><path d="M268 39v34h33m-74 21h53m-53 16h43m-43 16h53m-53 16h31" fill="none" stroke="#6d8fe4" strokeWidth="2" />
      <circle cx="286" cy="165" r="24" fill={'url(#' + id + ')'} /><path d="m276 165 7 7 13-16" fill="none" stroke="#fff" strokeWidth="3" />
    </g>}
    {kind === 'network' && <>
      <CircuitFlow paths={['M240 126 115 67h-25', 'M240 126 372 67h24', 'M240 126 145 187h-42', 'M240 126 337 193h41', 'M240 126v-94', 'M240 126v91']} className="network-paths" />
      {[[90, 67], [396, 67], [103, 187], [378, 193], [240, 32], [240, 217]].map(([x, y]) => <g key={x + ',' + y}><circle cx={x} cy={y} r="15" fill="#deeaff" stroke="#5d8de7" /><circle className="spark" cx={x} cy={y} r="5" fill="#306eee" /></g>)}
      <g className="float-shape"><path d="m240 86 34 20v40l-34 20-34-20v-40Z" fill={'url(#' + id + ')'} stroke="#a9eeff" /><path d="m221 116 19-11 19 11-19 11v22m-19-33v22l19 11 19-11v-22" fill="none" stroke="#fff" strokeWidth="2" /></g>
    </>}
  </svg>
}