import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { BarChart3 } from 'lucide-react'
import { Card, Empty } from './ui'

export default function Chart({ title, description, data = [], valueKey = 'value' }) {
  return <Card title={title} description={description}>
    {data.length ? <div className="chart" role="img" aria-label={title + '. ' + data.map(item => item.label + ' ' + item[valueKey]).join(', ')}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data}>
          <CartesianGrid vertical={false} stroke="#263855" /><XAxis dataKey="label" stroke="#b2c7e0" />
          <YAxis stroke="#b2c7e0" /><Tooltip cursor={{ fill: '#15294a' }} contentStyle={{ background: '#111f38', borderColor: '#3b5581', color: '#fff' }} />
          <Bar dataKey={valueKey} fill="#62b7ff" radius={[5, 5, 0, 0]} />
        </BarChart>
      </ResponsiveContainer>
    </div> : <Empty icon={BarChart3} title="No chart data yet">Recorded results will appear here when available.</Empty>}
  </Card>
}