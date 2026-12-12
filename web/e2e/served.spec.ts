import {test, expect} from '@playwright/test';

test('new games start from the server default and show its fallback reason', async ({page}) => {
  const info = await (await page.request.get('/api/bots')).json();
  await page.goto('/');
  const select = page.getByLabel('Opponents');
  await expect(select).toHaveValue(info.default);
  expect(info.served).toBe('planner_hybrid_158k');
  await expect(page.locator('option[value="planner_hybrid_158k"]')).toHaveText('Unified hybrid 158k (served default)');
  await expect(page.locator('option[value="planner_pv2_tiles_va_p1_oh_et_t12s"]')).toHaveText('Trained planner, T12s (previous default)');
  await expect(page.locator('option[value="planner_pv2_tiles_va_p1_oh_et"]')).toHaveText('Trained planner, expansion and trade offers');
  await expect(page.locator('option[value="planner_pv2_tiles_va_p1"]')).toHaveText('Trained planner, learned opening placement');
  await expect(page.locator('option[value="planner_pv2_tiles_va_t9"]')).toHaveText('Trained planner, retrained value net');
  await expect(page.locator('option[value="planner_pv2_tiles"]')).toHaveText('Trained planner with value search');
  // Playwright's toBeDisabled does not read a native <option>'s disabled attribute; assert the attribute itself.
  for (const [value, available] of [['planner_pv2_tiles_va_p1_oh_et', info.p1et_available], ['planner_pv2_tiles_va_p1', info.p1_available], ['planner_pv2_tiles_va_t9', info.t9_available], ['planner_pv2_tiles', info.tiles_available]] as const) {
    const option = page.locator(`option[value="${value}"]`);
    if (available) await expect(option).not.toHaveAttribute('disabled'); else await expect(option).toHaveAttribute('disabled', '');
  }
  if (info.fallback_reason) await expect(page.getByText(info.fallback_reason, {exact: false})).toBeVisible();
  else await expect(page.locator('.landing .error')).toHaveCount(0);
  const created = page.waitForResponse(response => response.url().endsWith('/api/games') && response.request().method() === 'POST');
  await page.getByRole('button', {name: 'Start a game'}).click();
  const body = await (await created).json();
  expect(body.opponent).toBe(info.default);
});
