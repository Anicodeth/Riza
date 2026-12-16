"""Optional local browser checks. Requires Playwright and Chromium."""
from pathlib import Path
import os
from playwright.sync_api import sync_playwright
import functools
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from threading import Thread

root=Path(__file__).resolve().parents[1]
server=ThreadingHTTPServer(("127.0.0.1",0),functools.partial(SimpleHTTPRequestHandler,directory=str(root/"website")))
Thread(target=server.serve_forever,daemon=True).start()
url=f"http://127.0.0.1:{server.server_port}"
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path=os.environ.get("LAB_CHROMIUM_BINARY"),args=["--no-sandbox"])
    page=browser.new_page(viewport={"width":1440,"height":900})
    errors=[]
    page.on("pageerror",lambda e:errors.append(str(e)))
    page.goto(url)
    page.get_by_role("heading",name="Understand intelligence. Advance the frontier.").wait_for()
    page.screenshot(path="/tmp/frontier-desktop.png",full_page=True)
    page.get_by_role("link",name="Literature",exact=False).first.click()
    page.get_by_role("searchbox",name="Search papers").fill("calibration")
    assert page.locator("tbody tr").count()==1
    page.get_by_role("button",name="On Calibration of Modern Neural Networks").click()
    assert page.locator("dialog").is_visible()
    page.get_by_role("button",name="Close details").click()
    page.get_by_role("link",name="Open problems",exact=False).first.click()
    page.get_by_label("Filter by domain").select_option("Reasoning")
    assert page.locator("tbody tr").count()==4
    page.get_by_role("button",name="Q-009",exact=False).click()
    assert page.get_by_role("button",name="Copy issue brief").is_visible()
    page.get_by_role("button",name="Close details").click()
    page.get_by_role("link",name="Experiments",exact=False).first.click()
    assert page.locator("svg.chart").count()==2
    with page.expect_download() as d:
        page.get_by_role("link",name="Download raw JSON").first.click()
    assert d.value.suggested_filename=="EXP-001.json"
    page.get_by_role("button",name="Search laboratory").click()
    page.get_by_role("searchbox",name="Search all records").fill("synthetic")
    assert page.locator(".search-result").count()>0
    page.get_by_role("button",name="Close details").click()
    page.set_viewport_size({"width":390,"height":844})
    page.goto(url+"#overview")
    page.get_by_role("heading",name="Understand intelligence. Advance the frontier.").wait_for()
    page.screenshot(path="/tmp/frontier-mobile.png",full_page=True)
    assert page.evaluate("document.documentElement.scrollWidth<=window.innerWidth"),"mobile overflow"
    page.get_by_role("button",name="Toggle navigation").click()
    page.get_by_role("link",name="Research journal",exact=False).first.click()
    assert page.get_by_role("heading",name="Research journal").is_visible()
    assert not errors,errors
    browser.close()
server.shutdown()
print("Browser smoke: desktop and mobile, navigation, search, domain filter, details, download, global search: PASS")
