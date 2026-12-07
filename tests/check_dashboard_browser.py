"""Kiểm tra trực quan dashboard HTML bằng Chromium/Playwright (không chạy trong pytest mặc định)."""
from pathlib import Path
from playwright.sync_api import sync_playwright
p=Path(__file__).resolve().parents[1]/'demo_offline_AQI.html'
with sync_playwright() as play:
    browser=play.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox','--disable-dev-shm-usage'])
    page=browser.new_page(viewport={'width':1440,'height':1000})
    errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.set_content(p.read_text(encoding='utf-8'),wait_until='domcontentloaded',timeout=90000)
    page.wait_for_function("document.querySelector('#kpi-mean').textContent !== '—'",timeout=90000)
    assert page.locator('#daily-chart .plot-container').count()>0
    page.screenshot(path=str(p.parent/'results/figures/07_dashboard_offline.png'),full_page=False)
    page.click('button[data-tab="forecast"]')
    page.wait_for_selector('#prediction-chart .plot-container',timeout=30000)
    page.locator('#horizon').select_option('6')
    page.locator('#model').select_option('XGBoost')
    page.wait_for_timeout(2000)
    page.screenshot(path=str(p.parent/'results/figures/08_dashboard_forecast_offline.png'),full_page=False)
    page.click('button[data-tab="alerts"]')
    page.wait_for_selector('#matrix-chart .plot-container',timeout=30000)
    page.click('button[data-tab="experiments"]')
    page.wait_for_selector('#lookback-chart .plot-container',timeout=30000)
    page.locator('#station').select_option('Dongsi')
    assert len(page.locator('#ablation-table table tbody tr').all())==10
    print('Offline BI dashboard passed interactive Chromium smoke test; errors:',errors)
    assert not errors, errors
    browser.close()
