"""Optional real-browser checks for offline and local-app modes."""
import argparse,json,sys,tempfile
from pathlib import Path
from threading import Thread
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from stochastic_opt.__main__ import demo_bundle
from stochastic_opt.applications.finance import synthetic_history, finance_experiment
from stochastic_opt.report import make_bundle
from stochastic_opt.report import render_dashboard
from stochastic_opt.server import make_server


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--browser-config',type=Path);parser.add_argument('--screenshots',type=Path)
    args=parser.parse_args();bundle=demo_bundle(scenarios=70)
    server=make_server(bundle,0);thread=Thread(target=server.serve_forever,daemon=True);thread.start()
    base=f'http://127.0.0.1:{server.server_port}';errors=[];external=[];checks=[]
    try:
        with tempfile.TemporaryDirectory() as temporary,sync_playwright() as p:
            directory=Path(temporary);static=directory/'demo.html';static.write_text(render_dashboard(bundle))
            options=json.loads(args.browser_config.read_text()) if args.browser_config else {}
            browser=p.chromium.launch(headless=True,**options)
            page=browser.new_page(viewport={'width':1440,'height':1100},accept_downloads=True)
            page.on('pageerror',lambda e:errors.append(str(e)))
            page.on('request',lambda r:external.append(r.url) if r.url.startswith(('http://','https://')) and not r.url.startswith(base) else None)
            for mode,url in [('static',static.as_uri()),('live',base)]:
                page.goto(url);page.wait_for_function("document.querySelector('#table-body').children.length===4")
                assert page.locator('#run').is_disabled()==(mode=='static')
                assert 'SYNTHETIC' in page.locator('#source').inner_text()
                assert page.locator('#main-chart polyline').count()==4
                page.locator('#strategy').select_option('min_cvar')
                page.locator('#decisions-tab').click()
                assert page.locator('#weights .weight').count()==3
                assert page.locator('#log tr').count()>0
                first=page.locator('#log tr').first.locator('td').all_inner_texts()
                assert first[2]<first[0]
                page.locator('#outcomes-tab').click()
                for label,title in [('Inventory planning','Inventory planning'),('Project scheduling','Project scheduling'),('Server capacity','Server capacity')]:
                    page.locator('#cases').get_by_role('button',name=label+' · 7',exact=True).click()
                    assert page.locator('#title').inner_text()==title
                    assert page.locator('#table-body tr').count()==6
                    page.locator('#strategy').select_option('chance')
                    page.locator('#decisions-tab').click()
                    assert 'Wilson' in page.locator('#evidence').inner_text()
                    page.locator('#outcomes-tab').click()
                with page.expect_download() as download:page.locator('#download').click()
                target=directory/(mode+'.json');download.value.save_as(target)
                assert json.loads(target.read_text())['cases'][0]['kind']=='capacity'
                if mode=='live':
                    page.locator('#seed').fill('13');page.locator('#samples').fill('80');page.locator('#run').click()
                    page.wait_for_function("document.querySelector('#status').textContent.startsWith('Complete.')")
                    assert 'seed 13' in page.locator('#provenance').inner_text()
                    page.locator('#samples').fill('1');page.locator('#run').click()
                    page.wait_for_function("document.querySelector('#status').textContent.includes('training scenarios must be')")
                    assert page.locator('#run').is_enabled()
                page.locator('#cases').get_by_role('button',name='Portfolio decisions · 7',exact=True).click()
                if args.screenshots and mode=='static':
                    args.screenshots.mkdir(parents=True,exist_ok=True);page.screenshot(path=str(args.screenshots/'desktop.png'),full_page=True)
                page.set_viewport_size({'width':390,'height':844})
                assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
                if args.screenshots and mode=='static':page.screenshot(path=str(args.screenshots/'mobile.png'),full_page=True)
                page.set_viewport_size({'width':1440,'height':1100})
                checks.append(f'{mode}: all four cases, strategy changes, charts, decision logs, download, mobile layout')
            bundle['cases'][0]['provenance']='</script><script>window.injected=true</script>'
            hostile=directory/'hostile.html';hostile.write_text(render_dashboard(bundle));page.goto(hostile.as_uri())
            assert page.locator('#source').text_content()==bundle['cases'][0]['provenance']
            assert page.evaluate('window.injected===undefined')
            history=synthetic_history(30)
            history['returns'][:]=.01
            degenerate=finance_experiment(history,lookback=10,rebalance_every=3,scenarios=20,methods=['max_sharpe'])
            page_file=directory/'constant.html'
            page_file.write_text(render_dashboard(make_bundle([degenerate])))
            page.goto(page_file.as_uri())
            assert 'positive excess zero variance' in page.locator('#table-body').inner_text()
            assert page.locator('#table-body button').is_disabled()
            checks.append('constant positive payoff shown with its specific termination reason')
            browser.close()
        assert not errors,errors
        assert not external,external
        record=dict(status='passed',checks=checks+['live computation and invalid-input recovery','text-safe source labels'],javascript_errors=errors,external_requests=external)
        (ROOT/'benchmarks/browser_validation.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record))
    finally:server.shutdown();server.server_close();thread.join(timeout=3)

if __name__=='__main__':main()
