/** Fetch JSON. A refused request throws the server's message, or `failure` when it sent none. */
export async function requestJson<T>(path: string, failure: string, init: RequestInit = {}): Promise<T> {
  const response = await fetch(path, init);
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : failure);
  return data;
}

export function jsonPost(body: unknown, headers: Record<string, string> = {}): RequestInit {
  return { method: 'POST', headers: { 'Content-Type': 'application/json', ...headers }, body: JSON.stringify(body) };
}
