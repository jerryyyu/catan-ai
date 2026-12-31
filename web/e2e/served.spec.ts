import {test, expect} from '@playwright/test';

type Opponent = {policy: string; label: string; available: boolean};

test('new games start from the server default and show its fallback reason', async ({page}) => {
  const info = await (await page.request.get('/api/bots')).json();
  await page.goto('/');
  await expect(page.getByLabel('Opponents')).toHaveValue(info.default);
  expect(info.served).toBe('planner_hybrid_158k');
  await expect(page.getByLabel('Opponents').locator('option')).toHaveCount(info.opponents.length);
  for (const {policy, label, available} of info.opponents as Opponent[]) {
    const option = page.locator(`option[value="${policy}"]`);
    await expect(option).toHaveText(policy === info.served ? `${label} (served default)` : label);
    // Playwright's toBeDisabled does not read a native <option>'s disabled attribute; assert the attribute itself.
    if (available) await expect(option).not.toHaveAttribute('disabled'); else await expect(option).toHaveAttribute('disabled', '');
  }
  if (info.fallback_reason) await expect(page.getByText(info.fallback_reason, {exact: false})).toBeVisible();
  else await expect(page.locator('.landing .error')).toHaveCount(0);
  const created = page.waitForResponse(response => response.url().endsWith('/api/games') && response.request().method() === 'POST');
  await page.getByRole('button', {name: 'Start a game'}).click();
  const body = await (await created).json();
  expect(body.opponent).toBe(info.default);
});
