import { test, expect } from '@playwright/test';

test('OJAS research and live model workflow', async ({ page }) => {
  await page.goto('/');
  await expect(page).toHaveTitle(/OJAS/);
  await expect(page.getByText('OJAS', { exact: true }).first()).toBeVisible();
  await expect(page.getByRole('img', { name: /OJAS.*vitality of a battery/i })).toBeVisible();
  await expect(page.getByRole('heading', { name: /The Vitality of a Battery/i })).toBeVisible();
  await page.screenshot({ path: 'test-results/ojas-hero.png', fullPage: false });
  await expect(page.getByRole('button', { name: /Model Playground/i })).toBeVisible();

  await page.getByRole('button', { name: 'Results', exact: true }).click();
  await page.getByText('OJAS research evaluation', { exact: true }).click();
  await expect(page.getByText('CPDT-RUL_joint').first()).toBeVisible();
  await expect(page.getByRole('button', { name: 'Matched RUL benchmark', exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Hybrid head-to-head', exact: true }).click();
  await expect(page.getByText(/earlier 12\.2% figure used a different fold assignment/i)).toBeVisible();
  await expect(page.getByText('PhysicsProtocol_Catboost_PointHead_matched_v1').first()).toBeVisible();

  await page.getByRole('button', { name: /Model Playground/i }).click();
  await expect(page.getByText(/Run saved OJAS models/i)).toBeVisible();
  await expect(page.getByText(/API ready · \d+ models/)).toBeVisible();
  const cellResponse = await page.request.get('http://127.0.0.1:8000/api/datasets/matr_published124/cells');
  const observedCell = (await cellResponse.json()).find((cell: { event_observed: boolean }) => cell.event_observed);
  expect(observedCell?.cell_id).toBeTruthy();
  await page.getByLabel('Battery cell').selectOption(observedCell.cell_id);
  await page.getByLabel('Trained model').selectOption('matr_cpdt_rul');
  await page.getByRole('button', { name: 'Run prediction' }).click();
  await expect(page.getByText('Median trajectory crossing RUL')).toBeVisible({ timeout: 30_000 });
  await expect(page.getByText(/VERIFY|PREDICT|ABSTAIN|FLAG/).first()).toBeVisible();
  await page.getByRole('button', { name: 'Run sensor check' }).click();
  await expect(page.getByText('Detection evidence')).toBeVisible({ timeout: 30_000 });
  await page.screenshot({ path: 'test-results/ojas-playground.png', fullPage: false });
});

test('dataset API returns canonical cohort definitions', async ({ request }) => {
  const response = await request.get('http://127.0.0.1:8000/api/datasets');
  expect(response.ok()).toBeTruthy();
  const datasets = await response.json();
  const matr = datasets.find((dataset: { id: string }) => dataset.id === 'matr_published124');
  expect(matr.cells).toBe(124);
  expect(matr.observed_eol).toBe(43);
  expect(matr.right_censored).toBe(81);
  expect(matr.eol_threshold_ah).toBe(0.88);
  expect(matr.cycle_records).toBe(99_198);
  const benchmarkResponse = await request.get('http://127.0.0.1:8000/api/research/evaluation/benchmark');
  expect(benchmarkResponse.ok()).toBeTruthy();
  const benchmark = await benchmarkResponse.json();
  expect(benchmark.status).toBe('available');
  expect(benchmark.rows.some((row: { model: string }) => row.model === 'CPDT-RUL_joint')).toBeTruthy();
  expect(benchmark.rows.every((row: Record<string, unknown>) => !('oof_prediction_artifact' in row))).toBeTruthy();
  const cellResponse = await request.get('http://127.0.0.1:8000/api/datasets/matr_published124/cells');
  const observedCell = (await cellResponse.json()).find((cell: { event_observed: boolean }) => cell.event_observed);
  expect(observedCell?.cell_id).toBeTruthy();
  const livePrediction = await request.post('http://127.0.0.1:8000/api/predict', { data: {
    model_id: 'matr_cpdt_rul', dataset_id: 'matr_published124', cell_id: observedCell.cell_id, cycle_index: 100,
  } });
  expect(livePrediction.ok()).toBeTruthy();
  const liveResult = await livePrediction.json();
  expect(liveResult.ood_method).toContain('missingness screen');
  expect(liveResult.input_missing_fraction).toBeLessThanOrEqual(liveResult.input_missing_threshold);
  expect(liveResult.ood_status).not.toBe('incomplete_input');
});
