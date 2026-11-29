import { AlertCircle, Inbox } from 'lucide-react'

export function PageTitle({ title, description, action }) {
  return <div className="page-title"><div><h1>{title}</h1><p>{description}</p></div>{action}</div>
}

export function Card({ title, description, children, className = '' }) {
  return <section className={'card ' + className}>
    {title && <header className="card-heading"><h2>{title}</h2>{description && <p>{description}</p>}</header>}
    {children}
  </section>
}

export function Button({ children, variant = 'secondary', ...props }) {
  return <button type="button" className={'button ' + variant} {...props}>{children}</button>
}

export function Status({ children }) {
  return <span className="status">{children}</span>
}

export function Empty({ title, children, icon: Icon = Inbox }) {
  return <div className="empty"><span className="empty-icon"><Icon size={21} aria-hidden="true" /></span><h3>{title}</h3><p>{children}</p></div>
}

export function DataState({ loading, error, children }) {
  if (loading) return <div className="loading-state" role="status">
    <span className="sr-only">Loading data?</span>
    <div className="skeleton" aria-hidden="true"><i /><i /><i /></div>
  </div>
  if (error) return <p className="feedback error" role="alert"><AlertCircle size={18} /> {error}</p>
  return children
}

export function Field({ label, children }) {
  return <label className="field"><span>{label}</span>{children}</label>
}

export function Filters({ query, setQuery, filter, setFilter, options, label }) {
  return <div className="filters">
    <Field label="Search"><input type="search" value={query} onChange={event => setQuery(event.target.value)} placeholder="Search records" /></Field>
    <Field label={label}><select value={filter} onChange={event => setFilter(event.target.value)}>
      <option value="">All</option>{options.map(option => <option key={option}>{option}</option>)}
    </select></Field>
  </div>
}

export function DataTable({ columns, rows, emptyTitle, emptyDescription }) {
  return <><div className="table-wrap"><table>
    <thead><tr>{columns.map(column => <th scope="col" key={column.key}>{column.label}</th>)}</tr></thead>
    <tbody>{rows.map(row => <tr key={row.id}>{columns.map(column => <td key={column.key}>{column.render ? column.render(row) : row[column.key] ?? '—'}</td>)}</tr>)}</tbody>
  </table></div>{rows.length === 0 && <Empty title={emptyTitle}>{emptyDescription}</Empty>}</>
}