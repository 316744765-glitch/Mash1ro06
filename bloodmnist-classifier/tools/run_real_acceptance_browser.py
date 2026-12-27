"""Browser evidence for B's M2 acceptance kit (real backend, complete runs).

Run the real-mode server first:
    set BLOODCELL_BACKEND=real
    .venv\\Scripts\\python.exe -m streamlit run app.py --server.port 8516

This script is intentionally read-only: it uploads the acceptance sample,
selects N2 filters and enters a 1500-second N3 budget.  It never presses a
training start button.  Gallery images are original test images served from
the official NPZ, so a few seconds of waiting is expected.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "demo" / "screenshots"
URL = "http://127.0.0.1:8516"
SAMPLE = ROOT / "demo" / "acceptance_M2" / "val_M2.png"

sys.stdout.reconfigure(encoding="utf-8")


def combobox(page: Page, label: str):
    return page.get_by_role("combobox", name=label, exact=True).first


def choose(page: Page, label: str, contains: str) -> None:
    combobox(page, label).click()
    option = page.get_by_role("option").filter(has_text=contains).first
    option.wait_for(state="visible", timeout=20000)
    option.click()
    page.wait_for_timeout(1200)


def body_has(page: Page, text: str) -> bool:
    return text in page.locator("body").inner_text()


def data_grid_text(page: Page) -> str:
    """Streamlit's dataframe canvas exposes its cells through ARIA gridcells."""
    return "\n".join(page.locator('[role="gridcell"]').all_inner_texts())


def save(page: Page, name: str, *, full_page: bool = True) -> None:
    target = SHOTS / name
    page.screenshot(path=str(target), full_page=full_page)
    print("screenshot:", target.name)


with sync_playwright() as playwright:
    browser = playwright.chromium.launch(channel="msedge", headless=True)
    page = browser.new_page(viewport={"width": 1440, "height": 1600}, locale="zh-CN")

    # 1. B's original control.db was installed: run_001..003 are DONE.
    page.goto(URL + "/?nav=compare", wait_until="domcontentloaded")
    page.wait_for_selector("text=当前可见任务 3 个", timeout=60000)
    page.wait_for_function(
        "Array.from(document.querySelectorAll('[role=\"gridcell\"]')).some("
        "e => e.innerText.includes('96.76%'))",
        timeout=30000,
    )
    grid = data_grid_text(page)
    assert "96.76%" in grid and "97.02%" in grid and "97.34%" in grid, grid
    assert body_has(page, "已评估 3 组") and body_has(page, "正式评估 3 组")
    assert body_has(page, "控制库 3 个＋文件级快照 0 个")
    assert not body_has(page, "B 的 control.db 尚未交付")
    assert not body_has(page, "文件级快照 3 组 · control.db 未登记")
    page.wait_for_timeout(1000)
    save(page, "15_real_compare_verified.png")

    # 2. N2 for run_002: true=单核细胞(5), predicted=未成熟粒细胞(3) -> 35 cards.
    choose(page, "展开一组实验的完整评估", "run_002")
    page.get_by_text("最佳轮次 24").first.wait_for(state="visible", timeout=30000)
    assert body_has(page, "最佳轮次 24")
    page.get_by_role("tab", name="N2 错分图库").click()
    page.wait_for_timeout(1200)

    choose(page, "真实类 y_true", "5 · 单核细胞")
    choose(page, "预测类 y_pred", "3 · 未成熟粒细胞")
    page.get_by_text(re.compile("共 35 张")).first.wait_for(state="visible", timeout=30000)
    page.wait_for_timeout(2500)
    assert body_has(page, "真实 单核细胞 → 预测 未成熟粒细胞")
    # Streamlit emits four independent st.columns in column-major DOM order,
    # while the visible grid is row-major.  Compare as a set, then scroll to
    # let the remaining lazy-loaded images enter the DOM.
    for _ in range(8):
        page.evaluate("window.scrollBy(0, 650)")
        page.wait_for_timeout(700)
    indices = [
        int(x.split()[-1])
        for x in page.get_by_text(re.compile(r"^index \d+$")).all_inner_texts()
    ]
    print("N2 index captions:", sorted(indices))
    assert set(indices) == {102, 120, 249, 372, 377, 432, 495, 500, 571, 593, 616, 642}
    # Make the evidence shot include all twelve loaded cards and their captions.
    page.set_viewport_size({"width": 1440, "height": 2700})
    page.evaluate("window.scrollTo(0, 0)")
    page.wait_for_timeout(1600)
    save(page, "16_real_n2_m2_35.png")
    page.set_viewport_size({"width": 1440, "height": 1600})
    page.wait_for_timeout(500)

    # Requested zero-result pair: true=单核细胞(5), predicted=血小板(7).
    choose(page, "预测类 y_pred", "7 · 血小板")
    page.wait_for_timeout(1200)
    assert body_has(page, "共 0 张")
    assert body_has(page, "没有符合条件的错分样本（0 张）")
    save(page, "17_real_n2_zero.png")

    # 3. N3 budget = 1500 s -> M1+M3 eligible, M2 excluded.
    budget = page.get_by_role("spinbutton", name="训练预算（秒）").first
    budget.scroll_into_view_if_needed()
    budget.fill("1500")
    budget.press("Enter")
    page.wait_for_timeout(2500)
    assert body_has(page, "预算 1500.0 秒内可选 2 个模型")
    page.get_by_text("查看同条件下的其余记录与未入选原因").click()
    page.wait_for_timeout(1600)
    grid = data_grid_text(page)
    assert "超过预算（需要 1661.6 秒）" in grid, grid[-1500:]
    assert "run_002" in grid
    save(page, "18_real_n3_budget_1500.png")

    # 4. M2 acceptance sample + threshold boundary (strictly lower review rule).
    page.goto(URL + "/?nav=predict", wait_until="domcontentloaded")
    page.wait_for_selector("text=已保存的模型", timeout=60000)
    page.wait_for_timeout(2000)
    choose(page, "已保存的模型", "run_002")
    page.wait_for_timeout(1200)
    uploads = page.locator('input[type="file"]')
    assert uploads.count() >= 1
    uploads.first.set_input_files(str(SAMPLE))
    page.get_by_text("75.14%", exact=False).first.wait_for(state="visible", timeout=60000)
    page.get_by_text("未成熟粒细胞", exact=False).first.wait_for(state="visible", timeout=30000)
    page.wait_for_timeout(2000)

    assert body_has(page, "中性粒细胞")
    assert body_has(page, "未成熟粒细胞")
    assert body_has(page, "97.02%") is False  # makes sure this is the prediction page
    slider = page.locator('[data-testid="stSlider"] input[type="range"][aria-label="人工复核阈值"]').first

    # Default 0.65 -> 0.70 (5 arrow steps); 70% must not trigger review.
    slider.focus()
    for _ in range(5):
        slider.press("ArrowRight")
        page.wait_for_timeout(150)
    page.wait_for_timeout(2000)
    print("threshold after 5 steps:", slider.input_value())
    assert float(slider.input_value()) == 0.7
    page.get_by_text("未触发复核提示", exact=False).first.wait_for(state="visible", timeout=30000)
    assert not body_has(page, "请人工复核。")
    save(page, "20_real_m2_70_no_review.png")

    # 0.70 -> 0.80 (10 arrow steps); 80% must trigger review; prediction stays M2.
    for _ in range(10):
        slider.press("ArrowRight")
        page.wait_for_timeout(150)
    page.wait_for_timeout(2000)
    print("threshold after 15 steps:", slider.input_value())
    assert float(slider.input_value()) == 0.8
    page.get_by_text("请人工复核。", exact=False).first.wait_for(state="visible", timeout=30000)
    assert body_has(page, "75.14%")
    save(page, "21_real_m2_80_review.png")

    # 5. All three original records are DONE: the new-training button is
    # available again, and no "missing control.db" warning remains.
    page.goto(URL + "/?nav=train", wait_until="domcontentloaded")
    page.wait_for_selector("text=开始新训练", timeout=60000)
    page.wait_for_timeout(2500)
    start = page.get_by_role("button", name="开始新训练").first
    print("start disabled:", start.is_disabled())
    assert not start.is_disabled()
    assert not body_has(page, "缺少 B 的 control.db")
    assert not body_has(page, "已锁定“开始新训练”")
    save(page, "19_real_train_ready_unlocked.png")

    browser.close()

print("REAL ACCEPTANCE BROWSER CHECKS PASSED")
