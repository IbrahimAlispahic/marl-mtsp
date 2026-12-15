import { expect, test } from '@playwright/test'

test('simulation visits targets', async ({ page }) => {
  await page.goto('/#/sim')
  const policy = page.getByTestId('policy-select')
  // wait for the models list, then pick dqn_general (or the first model / first option)
  await expect(policy).not.toHaveValue('') // set once /api/models answered
  const values = await policy.locator('option').evaluateAll((os) => os.map((o) => (o as HTMLOptionElement).value))
  const pick = values.find((v) => v === 'model:dqn_general') ?? values.find((v) => v.startsWith('model:')) ?? values[0]
  await policy.selectOption(pick)

  await page.getByTestId('agents-slider').fill('4')
  await page.getByTestId('targets-slider').fill('20')
  await expect(page.getByTestId('btn-play')).toBeEnabled({ timeout: 30_000 })
  await page.getByTestId('btn-reset').click() // applies N/M
  await expect(page.getByTestId('step')).toHaveText(/^0 \//)

  await page.getByTestId('btn-play').click()
  await expect
    .poll(async () => Number(await page.getByTestId('targets-visited').textContent()), { timeout: 45_000 })
    .toBeGreaterThan(0)
  // the episode really has 20 targets
  await expect(page.getByTestId('targets-visited').locator('..')).toContainText('/ 20')
})
