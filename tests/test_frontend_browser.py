"""Browser end-to-end check of the web UI (skipped without Playwright and a Chromium/Chrome).

Runs the real Flask app (models replaced by the fast stub), uploads an image in
both modes through the page, and opens the evaluation dashboard.
"""
import os
import shutil
import threading

import pytest

from conftest import StubBackend, ROOT

pw = pytest.importorskip('playwright.sync_api')


def _browser(p):
    try:
        return p.chromium.launch()
    except Exception:
        exe = shutil.which('google-chrome') or shutil.which('chromium') or shutil.which('chromium-browser')
        if not exe:
            pytest.skip('no Chromium/Chrome available')
        return p.chromium.launch(executable_path=exe, args=['--no-sandbox'])


@pytest.fixture(scope='module')
def server():
    from werkzeug.serving import make_server
    import app as webapp
    from deepguard2.enhanced import Detector
    os.environ.pop('GEMINI_API_KEY', None)
    webapp._detector = Detector(backend=StubBackend())
    srv = make_server('127.0.0.1', 0, webapp.app, threaded=True)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield 'http://127.0.0.1:%d' % srv.server_port
    srv.shutdown()
    webapp._detector = None


def test_ui_both_modes_and_dashboard(server, tmp_path):
    img = os.path.join(ROOT, 'tests', 'assets', 'regression_demo_crop.png')
    errors = []
    with pw.sync_playwright() as p:
        b = _browser(p)
        page = b.new_page()
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.goto(server + '/')
        assert page.locator('a.hero-btn').count() == 1
        page.goto(server + '/detect-deepfake')
        assert page.locator('#mode-select').input_value() == 'enhanced'
        page.set_input_files('#file-input', img)
        page.wait_for_selector('.mode-panel.enhanced', timeout=60000)
        txt = page.inner_text('#result')
        assert 'DeepGuard 2.0 branch scores' in txt and 'Classification' in txt
        assert 'Original 7-model ensemble (legacy)' in txt and 'Decided by' in txt
        page.screenshot(path=str(tmp_path / 'enhanced.png'), full_page=True)
        page.select_option('#mode-select', 'legacy')          # re-analyses the current file
        page.wait_for_selector('.mode-panel.legacy', timeout=60000)
        page.select_option('#mode-select', 'enhanced')
        page.set_input_files('#file-input', img)                # the same file can be chosen again
        page.wait_for_selector('.mode-panel.enhanced', timeout=60000)
        page.select_option('#mode-select', 'legacy')
        page.wait_for_selector('.mode-panel.legacy', timeout=60000)
        assert 'random numbers' in page.inner_text('#result')
        page.goto(server + '/evaluation')
        page.wait_for_selector('table', timeout=20000)
        t = page.inner_text('#content')
        assert 'DeepGuard 2.0 final' in t and 'Legacy DeepGuard (unchanged)' in t
        assert page.locator('.plots img').count() >= 5
        b.close()
    assert not errors, errors
