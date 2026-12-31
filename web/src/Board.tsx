import type { Action, State } from "./types";
import { at } from "./gameView";

const colors: Record<string, string> = { brick: "#b95f46", lumber: "#426b45", wool: "#91ad68", grain: "#d9ad4b", ore: "#78858a", desert: "#d8bc7e" };
const playerColors = ["#f4e8c7", "#ef7258", "#4ca8a8", "#d9a441"];
const edgeKey = ([a, b]: [number, number]) => (a < b ? `${a}-${b}` : `${b}-${a}`);

export default function Board({ state, onAction, disabled }: { state: State; onAction: (a: Action) => void; disabled: boolean }) {
  const { vertices, tiles, ports, edges } = state.board;
  const xs = vertices.map(v => v[0]);
  const ys = vertices.map(v => v[1]);
  const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
  const points = vertices.map(([x, y]) => [70 + (x - minX) / (maxX - minX) * 660, 55 + (y - minY) / (maxY - minY) * 570] as const);
  const point = (vertex: number) => at(points, vertex);
  // Each vertex, edge and tile has its own key prefix, so one map holds every board action.
  const actions = new Map<string, Action>();
  for (const action of state.legal_actions) {
    if ("vertex" in action) actions.set(`v${action.vertex}`, action);
    if ("edge" in action) actions.set(`e${edgeKey(action.edge)}`, action);
    if ("tile" in action) actions.set(`t${action.tile}`, action);
  }
  const click = (action: Action | undefined) => () => { if (!disabled && action) onAction(action); };
  const ownerOf = (owns: (player: State["players"][number]) => boolean) => state.players.findIndex(owns);

  return <svg viewBox="0 0 800 680" aria-label="Catan board">
    {ports.map((port, i) => {
      const a = point(port.vertices[0]), b = point(port.vertices[1]);
      const mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2;
      const length = Math.hypot(mx - 400, my - 340);
      const x = mx + (mx - 400) / length * 28, y = my + (my - 340) / length * 28;
      return <g key={`port-${i}`}>
        <line x1={a[0]} y1={a[1]} x2={x} y2={y} stroke="#d9ad4b"/>
        <line x1={b[0]} y1={b[1]} x2={x} y2={y} stroke="#d9ad4b"/>
        <text x={x} y={y} textAnchor="middle" style={{fill: '#f5ecd8', fontSize: 10}}>{port.resource ? `2:1 ${port.resource}` : '3:1 any'}</text>
      </g>;
    })}
    {tiles.map((tile, i) => {
      const corners = tile.vertices.map(point);
      const [x, y] = corners.reduce(([sx, sy], p) => [sx + p[0] / 6, sy + p[1] / 6] as const, [0, 0] as const);
      const action = actions.get(`t${i}`);
      const hot = tile.number === 6 || tile.number === 8;
      return <g key={i} className={action ? "clickable" : ""} onClick={click(action)}>
        <polygon points={corners.map(p => p.join(",")).join(" ")} fill={colors[tile.resource]}/>
        <circle cx={x} cy={y} r="23" className="token"/>
        <text x={x} y={y + 6} textAnchor="middle" className={hot ? "hot" : ""}>{tile.number ?? "·"}</text>
        {state.robber_tile === i && <text x={x + 25} y={y - 23} className="robber">●</text>}
      </g>;
    })}
    {edges.map(edge => {
      const a = point(edge[0]), b = point(edge[1]);
      const key = edgeKey(edge);
      const owner = ownerOf(p => p.roads.some(road => edgeKey(road) === key));
      const action = actions.get(`e${key}`);
      return <line key={key} x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]} className={action ? "edge legal" : "edge"}
        stroke={playerColors[owner]} onClick={click(action)}/>;
    })}
    {points.map(([x, y], i) => {
      const owner = ownerOf(p => p.settlements.includes(i) || p.cities.includes(i));
      const half = state.players[owner]?.cities.includes(i) ? 9 : 7;
      const action = actions.get(`v${i}`);
      return <g key={i} className={action ? "clickable" : ""} onClick={click(action)}>
        {owner >= 0
          ? <rect x={x - half} y={y - half} width={2 * half} height={2 * half} rx="3" fill={playerColors[owner]} className="building"/>
          : <circle cx={x} cy={y} r={action ? 8 : 2.5} className={action ? "vertex legal" : "vertex"}/>}
      </g>;
    })}
  </svg>;
}
